/*
 * Parallel block-Lanczos kernels for lanczos.c, enabled by PSIQS.
 * This is not a separate compilation unit.  The recurrence, random seeds,
 * CSR row-packed matrices, and dependency verification stay in the serial
 * solver.  Column-major parallel solves share deferred post rows (post_bits)
 * and dynamic 64-row packed dense slabs (dense_bits) with the serial solver.
 *
 * A pool lives for the whole solve, including retries.  The calling thread
 * is worker zero.  Forward multiplication accumulates the packed dense slabs
 * over equal column slices into each worker's private dense_product and either
 * scatters sparse rows into private row buffers (followed by a row-partitioned
 * reduction) or, on wider pools where private row buffers would spill L3,
 * gathers sparse rows directly from a transposed CSR copy without a reduce
 * phase.  At the forward barrier the coordinator XOR-reduces those dense words
 * and builds the per-slab transpose lookup tables before the transpose phase.
 * Every other kernel writes disjoint ranges or private partial products.
 * No atomics or floating-point reductions change the serial result.
 *
 * Copyright (c) 2026 Dana Jacobsen.  See LICENSE for redistribution terms.
 */

#include <pthread.h>

/* Sparse gathers/scatters soon become bandwidth limited.  Bound the initial
 * pool and its per-worker row storage independently of the sieve threads. */
#ifndef NLA_MAX_THREADS
/* Allocation limit; the measured size policy selects at most 64 workers. */
#define NLA_MAX_THREADS 64U
#endif
#if NLA_MAX_THREADS < 1
#error "NLA_MAX_THREADS must be positive"
#endif

/* Switch forward SpMV from per-worker scatter + reduce to row-partitioned
 * CSR gather once private row buffers would exceed L3 / bandwidth break-even.
 * Set NLA_USE_CSR=0 to disable the extra CSR copy (lower memory at the cost
 * of slower large solves), or NLA_CSR_MAX_BYTES to cap its size. */
#ifndef NLA_USE_CSR
#define NLA_USE_CSR 1
#endif
#ifndef NLA_CSR_MIN_THREADS
#define NLA_CSR_MIN_THREADS 2U
#endif
#ifndef NLA_CSR_MIN_ROW_BYTES
#define NLA_CSR_MIN_ROW_BYTES (UINT64_C(8) * 1024U * 1024U)
#endif
#ifndef NLA_CSR_MAX_BYTES
#define NLA_CSR_MAX_BYTES UINT64_C(0)
#endif
/* Hybrid CSR: rows with degree >= NLA_U16_CSR_MIN_SLAB_ENTRIES * col_slabs
 * use NLA_U16_SLAB_SIZE-column u16 slabs (~512 KiB L2-resident input slice);
 * lower-degree sparse tail rows stay in u32 CSR to avoid scanning empty slabs. */
#ifndef NLA_U16_CSR_MIN_SLAB_ENTRIES
#define NLA_U16_CSR_MIN_SLAB_ENTRIES 16U
#endif
/* Per-(row, slab/stripe) overhead weight when partitioning CSR rows across
 * workers, balancing light tail rows' output RMW & branch overhead against
 * heavy rows' nonzero gathers. */
#ifndef NLA_CSR_U16_ROW_COST
#define NLA_CSR_U16_ROW_COST 3U
#endif
#ifndef NLA_CSR_U32_ROW_COST
#define NLA_CSR_U32_ROW_COST 4U
#endif

typedef enum {
  NLA_JOB_FORWARD, NLA_JOB_REDUCE, NLA_JOB_TRANSPOSE,
  NLA_JOB_INNER, NLA_JOB_VECTOR
} nla_job_t;

typedef struct {
  nla_pool_t *pool;
  pthread_t thread;
  unsigned long col_begin, col_end;
  unsigned long row_begin, row_end;
  unsigned long csr_u16_r0, csr_u16_r1;
  unsigned long csr_row_begin, csr_row_end;
  unsigned long vector_begin, vector_end;
  size_t *csc_slab_off;
  size_t *csc_u32_off;
  size_t *csr_u16_off;
  size_t *csr_u32_off;
  nla_vec_t *rows;
  nla_vec_t *dense_product;
  nla_vec_t bins[8U * 256U];
  nla_vec_t product[NLA_VBITS];
} nla_worker_t;

struct nla_pool_t {
  const nla_matrix_t *matrix;
  nla_worker_t *workers;
  nla_vec_t *dense_products;
  size_t *csc_worker_off;
  size_t *csc_u32_worker_off;
  int has_csr;
  unsigned long csr_nslabs;
  unsigned long csr_split_row;
  uint16_t *csr_u16_counts;
  uint16_t *csr_u16_cols;
  size_t *csr_u16_worker_off;
  unsigned long csr_u32_nstripes;
  unsigned long csr_u32_rows;
  uint32_t *csr_u32_counts;
  size_t *csr_u32_worker_off;
  uint32_t *csr_cols;
  uint32_t nthreads, created, pending;
  pthread_mutex_t mutex;
  pthread_cond_t work, done;
  uint64_t generation;
  int stop;
  nla_job_t job;
  const nla_vec_t *left, *right, *table;
  nla_vec_t *output;
  nla_vec_t mask;
};

/* Execute one phase; all job inputs remain immutable until every worker ends. */
static void nla_pool_execute(nla_worker_t *worker) {
  nla_pool_t *pool = worker->pool;
  const nla_matrix_t *matrix = pool->matrix;
  unsigned long i, column;

  switch (pool->job) {
    case NLA_JOB_FORWARD: {
      const nla_vec_t *RESTRICT input = pool->left;
      if (matrix->dense_bits != NULL) {
        unsigned long dbegin = pool->has_csr ? worker->vector_begin
                                             : worker->col_begin;
        unsigned long dend = pool->has_csr ? worker->vector_end
                                           : worker->col_end;
        unsigned long dlen = dend - dbegin;
        unsigned int slab;
        if (dlen != 0) {
          for (slab = 0; slab < matrix->dense_slabs; slab++)
            nla_dense_inner_product(
                matrix->dense_bits + (size_t)slab * (size_t)matrix->ncols + dbegin,
                input + dbegin,
                worker->dense_product + (size_t)slab * 64U,
                dlen, worker->bins);
        } else {
          memset(worker->dense_product, 0,
                 (size_t)matrix->dense_slabs * 64U * sizeof(*worker->dense_product));
        }
        if (pool->has_csr) {
          nla_vec_t *RESTRICT output = pool->output;
          unsigned long r0 = worker->csr_u16_r0, r1 = worker->csr_u16_r1;
          unsigned long nr = r1 - r0;
          if (nr != 0) {
            unsigned long s, r;
            unsigned long split = pool->csr_split_row;
            memset(output + r0, 0, (size_t)nr * sizeof(*output));
            for (s = 0; s < pool->csr_nslabs; s++) {
              const nla_vec_t *RESTRICT in_s =
                  input + (size_t)s * NLA_U16_SLAB_SIZE;
              const uint16_t *RESTRICT cnt =
                  pool->csr_u16_counts + (size_t)s * (size_t)split + r0;
              const uint16_t *RESTRICT p =
                  pool->csr_u16_cols + worker->csr_u16_off[s];
              for (r = 0; r < nr; r++) {
                uint32_t w = cnt[r];
                if (w != 0) {
                  nla_vec_t value = nla_vec_zero();
                  const uint16_t *RESTRICT end = p + w;
                  for (; (size_t)(end - p) >= 4U; p += 4U) {
                    value = nla_vec_xor(value,
                        nla_vec_xor(nla_vec_xor(in_s[p[0]], in_s[p[1]]),
                                    nla_vec_xor(in_s[p[2]], in_s[p[3]])));
                  }
                  for (; p < end; p++)
                    value = nla_vec_xor(value, in_s[*p]);
                  output[r0 + r] = nla_vec_xor(output[r0 + r], value);
                }
              }
            }
          }
          if (worker->csr_row_begin < worker->csr_row_end) {
            unsigned long r0 = worker->csr_row_begin, r1 = worker->csr_row_end;
            unsigned long nr = r1 - r0;
            unsigned long split = pool->csr_split_row;
            unsigned long u32_rows = pool->csr_u32_rows;
            unsigned long st;
            for (st = 0; st < pool->csr_u32_nstripes; st++) {
              const uint32_t *RESTRICT cnt =
                  pool->csr_u32_counts + (size_t)st * (size_t)u32_rows + (r0 - split);
              const uint32_t *RESTRICT p =
                  pool->csr_cols + worker->csr_u32_off[st];
              unsigned long r;
              if (st == 0) {
                for (r = 0; r < nr; r++) {
                  uint32_t w = cnt[r];
                  nla_vec_t value = nla_vec_zero();
                  if (w != 0) {
                    const uint32_t *RESTRICT end = p + w;
                    for (; (size_t)(end - p) >= 4U; p += 4U) {
                      value = nla_vec_xor(value,
                          nla_vec_xor(nla_vec_xor(input[p[0]], input[p[1]]),
                                      nla_vec_xor(input[p[2]], input[p[3]])));
                    }
                    for (; p < end; p++)
                      value = nla_vec_xor(value, input[*p]);
                  }
                  output[r0 + r] = value;
                }
              } else {
                for (r = 0; r < nr; r++) {
                  uint32_t w = cnt[r];
                  if (w != 0) {
                    nla_vec_t value = nla_vec_zero();
                    const uint32_t *RESTRICT end = p + w;
                    for (; (size_t)(end - p) >= 4U; p += 4U) {
                      value = nla_vec_xor(value,
                          nla_vec_xor(nla_vec_xor(input[p[0]], input[p[1]]),
                                      nla_vec_xor(input[p[2]], input[p[3]])));
                    }
                    for (; p < end; p++)
                      value = nla_vec_xor(value, input[*p]);
                    output[r0 + r] = nla_vec_xor(output[r0 + r], value);
                  }
                }
              }
            }
          }
        } else if (matrix->csc_rows != NULL) {
          nla_vec_t *RESTRICT rows = worker->rows;
          unsigned long cb = worker->col_begin, wc = worker->col_end - cb;
          unsigned long sl;
          memset(rows, 0, (size_t)matrix->sparse_rows * sizeof(*rows));
          for (sl = 0; sl < matrix->csc_nslabs; sl++) {
            nla_vec_t *RESTRICT out_s = rows + (size_t)sl * NLA_U16_SLAB_SIZE;
            const uint16_t *RESTRICT cnt =
                matrix->csc_counts + (size_t)sl * (size_t)matrix->ncols + cb;
            const uint16_t *RESTRICT p =
                matrix->csc_rows + worker->csc_slab_off[sl];
            for (i = 0; i < wc; i++) {
              uint32_t w = cnt[i];
              if (w != 0) {
                nla_vec_t value = input[cb + i];
                const uint16_t *RESTRICT end = p + w;
                for (; (size_t)(end - p) >= 4U; p += 4U) {
                  out_s[p[0]] = nla_vec_xor(out_s[p[0]], value);
                  out_s[p[1]] = nla_vec_xor(out_s[p[1]], value);
                  out_s[p[2]] = nla_vec_xor(out_s[p[2]], value);
                  out_s[p[3]] = nla_vec_xor(out_s[p[3]], value);
                }
                for (; p < end; p++)
                  out_s[*p] = nla_vec_xor(out_s[*p], value);
              }
            }
          }
          if (matrix->csc_u32_rows != NULL) {
            unsigned long st;
            for (st = 0; st < matrix->csc_u32_nstripes; st++) {
              const uint32_t *RESTRICT cnt =
                  matrix->csc_u32_counts + (size_t)st * (size_t)matrix->ncols + cb;
              const uint32_t *RESTRICT p =
                  matrix->csc_u32_rows + worker->csc_u32_off[st];
              for (i = 0; i < wc; i++) {
                uint32_t w = cnt[i];
                if (w != 0) {
                  nla_vec_t value = input[cb + i];
                  const uint32_t *RESTRICT end = p + w;
                  for (; (size_t)(end - p) >= 4U; p += 4U) {
                    rows[p[0]] = nla_vec_xor(rows[p[0]], value);
                    rows[p[1]] = nla_vec_xor(rows[p[1]], value);
                    rows[p[2]] = nla_vec_xor(rows[p[2]], value);
                    rows[p[3]] = nla_vec_xor(rows[p[3]], value);
                  }
                  for (; p < end; p++)
                    rows[*p] = nla_vec_xor(rows[*p], value);
                }
              }
            }
          }
        } else {
          const la_col_t *cols = matrix->owned_cols;
          nla_vec_t *RESTRICT rows = worker->rows;
          memset(rows, 0, (size_t)matrix->sparse_rows * sizeof(*rows));
          for (column = worker->col_begin; column < worker->col_end; column++) {
            const la_col_t *c = cols + column;
            const uint32_t *data = c->data;
            unsigned long weight = c->weight;
            nla_vec_t value = input[column];
            for (i = 0; weight - i >= 4U; i += 4U) {
              rows[data[i]] = nla_vec_xor(rows[data[i]], value);
              rows[data[i + 1U]] = nla_vec_xor(rows[data[i + 1U]], value);
              rows[data[i + 2U]] = nla_vec_xor(rows[data[i + 2U]], value);
              rows[data[i + 3U]] = nla_vec_xor(rows[data[i + 3U]], value);
            }
            for (; i < weight; i++)
              rows[data[i]] = nla_vec_xor(rows[data[i]], value);
          }
        }
      } else {
        nla_vec_t *RESTRICT rows = worker->rows;
        memset(rows, 0, (size_t)matrix->input_rows * sizeof(*rows));
        for (column = worker->col_begin; column < worker->col_end; column++) {
          const la_col_t *c = matrix->cols + column;
          const uint32_t *data = c->data;
          unsigned long weight = c->weight;
          const uint32_t *dense = matrix->input_dense_rows != 0 ?
                                   data + weight : NULL;
          nla_vec_t value = input[column];
          for (i = 0; weight - i >= 4U; i += 4U) {
            rows[data[i]] = nla_vec_xor(rows[data[i]], value);
            rows[data[i + 1U]] = nla_vec_xor(rows[data[i + 1U]], value);
            rows[data[i + 2U]] = nla_vec_xor(rows[data[i + 2U]], value);
            rows[data[i + 3U]] = nla_vec_xor(rows[data[i + 3U]], value);
          }
          for (; i < weight; i++)
            rows[data[i]] = nla_vec_xor(rows[data[i]], value);
          for (i = 0; i < matrix->input_dense_rows; i++)
            if (dense[i >> 5] & ((uint32_t)1U << (i & 31UL)))
              rows[i] = nla_vec_xor(rows[i], value);
        }
      }
      break;
    }
    case NLA_JOB_REDUCE: {
      nla_vec_t *RESTRICT output = pool->output;
      for (i = worker->row_begin; i < worker->row_end; i++) {
        uint32_t t;
        nla_vec_t value = pool->workers[0].rows[i];
        for (t = 1; t < pool->nthreads; t++)
          value = nla_vec_xor(value, pool->workers[t].rows[i]);
        output[i] = value;
      }
      break;
    }
    case NLA_JOB_TRANSPOSE: {
      const nla_vec_t *RESTRICT input = pool->left;
      nla_vec_t *RESTRICT output = pool->output;
      if (matrix->dense_bits != NULL) {
        const uint64_t *RESTRICT dense_bits = matrix->dense_bits;
        const nla_vec_t *RESTRICT table = pool->table;
        unsigned int slab;
        if (matrix->csc_rows != NULL) {
          unsigned long cb = worker->col_begin, wc = worker->col_end - cb;
          nla_vec_t *RESTRICT out_s = output + cb;
          const uint64_t *RESTRICT db0 = dense_bits + cb;
          unsigned long sl;
          for (i = 0; i < wc; i++)
            out_s[i] = nla_apply_u64(db0[i], table);
          for (slab = 1U; slab < matrix->dense_slabs; slab++) {
            const uint64_t *RESTRICT slab_bits =
                dense_bits + (size_t)slab * (size_t)matrix->ncols + cb;
            const nla_vec_t *RESTRICT slab_table =
                table + (size_t)slab * (8U * 256U);
            for (i = 0; i < wc; i++)
              out_s[i] = nla_vec_xor(out_s[i],
                                     nla_apply_u64(slab_bits[i], slab_table));
          }
          for (sl = 0; sl < matrix->csc_nslabs; sl++) {
            const nla_vec_t *RESTRICT in_s =
                input + (size_t)sl * NLA_U16_SLAB_SIZE;
            const uint16_t *RESTRICT cnt =
                matrix->csc_counts + (size_t)sl * (size_t)matrix->ncols + cb;
            const uint16_t *RESTRICT p =
                matrix->csc_rows + worker->csc_slab_off[sl];
            for (i = 0; i < wc; i++) {
              uint32_t w = cnt[i];
              if (w != 0) {
                nla_vec_t value = nla_vec_zero();
                const uint16_t *RESTRICT end = p + w;
                for (; (size_t)(end - p) >= 4U; p += 4U) {
                  value = nla_vec_xor(value,
                      nla_vec_xor(nla_vec_xor(in_s[p[0]], in_s[p[1]]),
                                  nla_vec_xor(in_s[p[2]], in_s[p[3]])));
                }
                for (; p < end; p++)
                  value = nla_vec_xor(value, in_s[*p]);
                out_s[i] = nla_vec_xor(out_s[i], value);
              }
            }
          }
          if (matrix->csc_u32_rows != NULL) {
            unsigned long st;
            for (st = 0; st < matrix->csc_u32_nstripes; st++) {
              const uint32_t *RESTRICT cnt =
                  matrix->csc_u32_counts + (size_t)st * (size_t)matrix->ncols + cb;
              const uint32_t *RESTRICT p =
                  matrix->csc_u32_rows + worker->csc_u32_off[st];
              for (i = 0; i < wc; i++) {
                uint32_t w = cnt[i];
                if (w != 0) {
                  nla_vec_t value = nla_vec_zero();
                  const uint32_t *RESTRICT end = p + w;
                  for (; (size_t)(end - p) >= 4U; p += 4U) {
                    value = nla_vec_xor(value,
                        nla_vec_xor(nla_vec_xor(input[p[0]], input[p[1]]),
                                    nla_vec_xor(input[p[2]], input[p[3]])));
                  }
                  for (; p < end; p++)
                    value = nla_vec_xor(value, input[*p]);
                  out_s[i] = nla_vec_xor(out_s[i], value);
                }
              }
            }
          }
        } else {
          const la_col_t *cols = matrix->owned_cols;
          for (column = worker->col_begin; column < worker->col_end; column++) {
            const la_col_t *c = cols + column;
            const uint32_t *data = c->data;
            unsigned long weight = c->weight;
            nla_vec_t value = nla_apply_u64(dense_bits[column], table);
            for (i = 0; weight - i >= 4U; i += 4U) {
              value = nla_vec_xor(value,
                  nla_vec_xor(nla_vec_xor(input[data[i]], input[data[i + 1U]]),
                              nla_vec_xor(input[data[i + 2U]], input[data[i + 3U]])));
            }
            for (; i < weight; i++)
              value = nla_vec_xor(value, input[data[i]]);
            output[column] = value;
          }
          for (slab = 1U; slab < matrix->dense_slabs; slab++) {
            const uint64_t *RESTRICT slab_bits =
                dense_bits + (size_t)slab * (size_t)matrix->ncols;
            const nla_vec_t *RESTRICT slab_table =
                table + (size_t)slab * (8U * 256U);
            for (column = worker->col_begin; column < worker->col_end; column++)
              output[column] = nla_vec_xor(
                  output[column], nla_apply_u64(slab_bits[column], slab_table));
          }
        }
      } else {
        for (column = worker->col_begin; column < worker->col_end; column++) {
          const la_col_t *c = matrix->cols + column;
          const uint32_t *data = c->data;
          unsigned long weight = c->weight;
          const uint32_t *dense = matrix->input_dense_rows != 0 ?
                                   data + weight : NULL;
          nla_vec_t value = nla_vec_zero();
          for (i = 0; weight - i >= 4U; i += 4U) {
            value = nla_vec_xor(value,
                nla_vec_xor(nla_vec_xor(input[data[i]], input[data[i + 1U]]),
                            nla_vec_xor(input[data[i + 2U]], input[data[i + 3U]])));
          }
          for (; i < weight; i++)
            value = nla_vec_xor(value, input[data[i]]);
          for (i = 0; i < matrix->input_dense_rows; i++)
            if (dense[i >> 5] & ((uint32_t)1U << (i & 31UL)))
              value = nla_vec_xor(value, input[i]);
          output[column] = value;
        }
      }
      break;
    }
    case NLA_JOB_INNER:
      nla_inner_product(pool->left + worker->vector_begin,
                         pool->right + worker->vector_begin,
                         worker->product,
                         worker->vector_end - worker->vector_begin,
                         worker->bins);
      break;
    case NLA_JOB_VECTOR:
      nla_vector_table_mask_acc(pool->left + worker->vector_begin,
                                 pool->output + worker->vector_begin,
                                 worker->vector_end - worker->vector_begin,
                                 pool->mask, pool->table);
      break;
  }
}

/* Generation predicates handle both spurious wakeups and fast successive jobs. */
static void *nla_pool_worker(void *argument) {
  nla_worker_t *worker = (nla_worker_t *)argument;
  nla_pool_t *pool = worker->pool;
  uint64_t generation = 0;
  pthread_mutex_lock(&pool->mutex);
  for (;;) {
    while (!pool->stop && generation == pool->generation)
      pthread_cond_wait(&pool->work, &pool->mutex);
    if (pool->stop)
      break;
    generation = pool->generation;
    pthread_mutex_unlock(&pool->mutex);
    nla_pool_execute(worker);
    pthread_mutex_lock(&pool->mutex);
    if (--pool->pending == 0)
      pthread_cond_signal(&pool->done);
  }
  pthread_mutex_unlock(&pool->mutex);
  return NULL;
}

/* Join every created worker before freeing buffers, including setup failures. */
static void nla_pool_destroy(nla_pool_t *pool) {
  uint32_t t;
  if (pool == NULL)
    return;
  pthread_mutex_lock(&pool->mutex);
  pool->stop = 1;
  pthread_cond_broadcast(&pool->work);
  pthread_mutex_unlock(&pool->mutex);
  for (t = 1; t <= pool->created; t++)
    pthread_join(pool->workers[t].thread, NULL);
  pthread_cond_destroy(&pool->done);
  pthread_cond_destroy(&pool->work);
  pthread_mutex_destroy(&pool->mutex);
  for (t = 0; t < pool->nthreads; t++)
    free(pool->workers[t].rows);
  free(pool->csc_u32_worker_off);
  free(pool->csc_worker_off);
  free(pool->dense_products);
  free(pool->csr_u16_worker_off);
  free(pool->csr_u16_cols);
  free(pool->csr_u16_counts);
  free(pool->csr_u32_worker_off);
  free(pool->csr_cols);
  free(pool->csr_u32_counts);
  free(pool->workers);
  free(pool);
}

#if NLA_USE_CSR
/* Build a transposed hybrid u16/u32 CSR view of the sparse matrix so forward
 * SpMV gathers disjoint output rows without private per-thread row buffers.
 * High-degree rows (deg >= NLA_U16_CSR_MIN_SLAB_ENTRIES * col_slabs) use
 * NLA_U16_SLAB_SIZE-column u16 slabs (~512 KiB L2-resident input slice);
 * lower-degree tail rows use u32 CSR.  Returns 1 on success, 0 on OOM/limits
 * (caller falls back to scatter + reduce). */
static int nla_pool_build_csr(nla_pool_t *pool, const nla_matrix_t *matrix) {
  unsigned long row_count = matrix->sparse_rows;
  unsigned long ncols = matrix->ncols;
  unsigned long csr_nslabs, split_row = 0, u32_rows, u32_nstripes = 0UL;
  unsigned long column, row, cs, cst;
  uint32_t *row_deg = NULL;
  uint16_t *u16_counts = NULL, *u16_cols = NULL;
  size_t *u16_worker_off = NULL, *u16_cursor = NULL, *rs_pos = NULL;
  size_t *csc_u32_pos = NULL;
  uint32_t *u32_counts = NULL, *u32_cols = NULL;
  size_t *u32_worker_off = NULL, *u32_cursor = NULL;
  size_t total = 0, u16_nnz = 0, u32_nnz = 0;
  uint64_t max_bytes = (uint64_t)(NLA_CSR_MAX_BYTES);
  uint32_t t;

  if (matrix->dense_bits == NULL ||
      (matrix->csc_rows == NULL && matrix->owned_cols == NULL) ||
      row_count == 0 || ncols == 0 ||
      (uint64_t)(ncols - 1UL) > (uint64_t)UINT32_MAX ||
      row_count >= (size_t)-1 / sizeof(size_t))
    return 0;

  if (max_bytes != 0 && matrix->csc_rows != NULL &&
      ((uint64_t)matrix->csc_slab_off[matrix->csc_nslabs] >
         max_bytes / (uint64_t)sizeof(uint16_t) ||
       (uint64_t)matrix->csc_u32_nnz >
         max_bytes / (uint64_t)sizeof(uint16_t) -
         (uint64_t)matrix->csc_slab_off[matrix->csc_nslabs]))
    return 0;

  row_deg = (uint32_t *)calloc((size_t)row_count, sizeof(*row_deg));
  if (row_deg == NULL)
    return 0;

  /* Pass 1: count exact per-row sparse degrees. */
  if (matrix->csc_rows != NULL) {
    unsigned long sl;
    total = matrix->csc_slab_off[matrix->csc_nslabs];
    if (matrix->csc_u32_nnz > (size_t)-1 - total)
      goto fail;
    total += matrix->csc_u32_nnz;
    for (sl = 0; sl < matrix->csc_nslabs; sl++) {
      unsigned long rbase = sl * NLA_U16_SLAB_SIZE;
      size_t pos = matrix->csc_slab_off[sl];
      size_t end = matrix->csc_slab_off[sl + 1U];
      const uint16_t *RESTRICT csc_rows = matrix->csc_rows;
      for (; pos < end; pos++)
        row_deg[rbase + csc_rows[pos]]++;
    }
    if (matrix->csc_u32_rows != NULL) {
      size_t pos, end = matrix->csc_u32_nnz;
      const uint32_t *RESTRICT u32_r = matrix->csc_u32_rows;
      for (pos = 0; pos < end; pos++)
        row_deg[u32_r[pos]]++;
    }
  } else {
    const la_col_t *cols = matrix->owned_cols;
    for (column = 0; column < ncols; column++) {
      const uint32_t *data = cols[column].data;
      unsigned long i, weight = cols[column].weight;
      if (weight > (size_t)-1 - total)
        goto fail;
      total += (size_t)weight;
      for (i = 0; i < weight; i++)
        row_deg[data[i]]++;
    }
  }
  if (total == 0)
    goto fail;

  csr_nslabs = (ncols - 1UL) / NLA_U16_SLAB_SIZE + 1UL;
#if NLA_USE_U16_SLABS
  if (ncols > NLA_U16_SLAB_SIZE &&
      (uint64_t)NLA_U16_CSR_MIN_SLAB_ENTRIES <= UINT64_MAX / (uint64_t)csr_nslabs) {
    uint64_t min_deg = (uint64_t)NLA_U16_CSR_MIN_SLAB_ENTRIES *
                       (uint64_t)csr_nslabs;
    while (split_row < row_count && (uint64_t)row_deg[split_row] >= min_deg)
      split_row++;
    if (split_row != 0 &&
        ((size_t)csr_nslabs > ((size_t)-1 / sizeof(uint16_t)) / (size_t)split_row ||
         (size_t)csr_nslabs > ((size_t)-1 / sizeof(size_t)) / (size_t)pool->nthreads))
      split_row = 0;
  }
#endif

  for (row = 0; row < split_row; row++)
    u16_nnz += (size_t)row_deg[row];
  u32_nnz = total - u16_nnz;
  u32_rows = row_count - split_row;
  if (u32_rows != 0) {
    u32_nstripes = 1UL;
#if NLA_U32_STRIPE_ELEMS > 0
    if (ncols > (unsigned long)NLA_U32_STRIPE_MIN_ELEMS &&
        ncols > (unsigned long)NLA_U32_STRIPE_ELEMS) {
      unsigned long ns =
          (ncols - 1UL) / (unsigned long)NLA_U32_STRIPE_ELEMS + 1UL;
#if NLA_U32_STRIPE_MIN_AVG > 0
      if ((uint64_t)NLA_U32_STRIPE_MIN_AVG <= UINT64_MAX / (uint64_t)u32_rows) {
        uint64_t min_per_stripe =
            (uint64_t)NLA_U32_STRIPE_MIN_AVG * (uint64_t)u32_rows;
        uint64_t max_ns = (uint64_t)u32_nnz / min_per_stripe;
        if (max_ns < 1U) max_ns = 1U;
        if ((uint64_t)ns > max_ns) ns = (unsigned long)max_ns;
      }
#endif
      if (ns > 1UL &&
          (size_t)ns <= ((size_t)-1 / sizeof(uint32_t)) / (size_t)u32_rows &&
          (size_t)ns <= ((size_t)-1 / sizeof(size_t)) / (size_t)pool->nthreads)
        u32_nstripes = ns;
    }
#endif
  }

  /* Check size_t overflows and optional NLA_CSR_MAX_BYTES before allocating. */
  if ((u16_nnz != 0 && u16_nnz > (size_t)-1 / sizeof(*u16_cols)) ||
      (u32_nnz != 0 && u32_nnz > (size_t)-1 / sizeof(*u32_cols)))
    goto fail;
  if (max_bytes != 0) {
    uint64_t bytes = 0;
    if (split_row != 0) {
      uint64_t b1 = (uint64_t)csr_nslabs * (uint64_t)split_row * sizeof(*u16_counts);
      uint64_t b2 = (uint64_t)u16_nnz * sizeof(*u16_cols);
      uint64_t b3 = (uint64_t)pool->nthreads * (uint64_t)csr_nslabs * sizeof(*u16_worker_off);
      if (b1 > max_bytes || b2 > max_bytes - b1 || b3 > max_bytes - b1 - b2)
        goto fail;
      bytes = b1 + b2 + b3;
    }
    if (u32_rows != 0) {
      uint64_t b4 = (uint64_t)u32_nstripes * (uint64_t)u32_rows * sizeof(*u32_counts);
      uint64_t b5 = (uint64_t)u32_nnz * sizeof(*u32_cols);
      uint64_t b6 = (uint64_t)pool->nthreads * (uint64_t)u32_nstripes * sizeof(*u32_worker_off);
      if (b4 > max_bytes - bytes || b5 > max_bytes - bytes - b4 ||
          b6 > max_bytes - bytes - b4 - b5)
        goto fail;
    }
  }

  if (split_row != 0) {
    u16_counts = (uint16_t *)calloc((size_t)csr_nslabs * (size_t)split_row,
                                    sizeof(*u16_counts));
    u16_cols = (uint16_t *)malloc((u16_nnz != 0 ? u16_nnz : 1U) * sizeof(*u16_cols));
    u16_worker_off = (size_t *)calloc((size_t)pool->nthreads * (size_t)csr_nslabs,
                                      sizeof(*u16_worker_off));
    u16_cursor = (size_t *)malloc((size_t)split_row * sizeof(*u16_cursor));
    if (u16_counts == NULL || u16_cols == NULL ||
        u16_worker_off == NULL || u16_cursor == NULL)
      goto fail;
  }
  if (u32_rows != 0) {
    u32_counts = (uint32_t *)calloc((size_t)u32_nstripes * (size_t)u32_rows,
                                    sizeof(*u32_counts));
    u32_worker_off = (size_t *)calloc((size_t)pool->nthreads * (size_t)u32_nstripes,
                                      sizeof(*u32_worker_off));
    u32_cursor = (size_t *)malloc((size_t)u32_rows * sizeof(*u32_cursor));
    if (u32_counts == NULL || u32_worker_off == NULL || u32_cursor == NULL)
      goto fail;
    u32_cols = (uint32_t *)malloc((u32_nnz != 0 ? u32_nnz : 1U) * sizeof(*u32_cols));
    if (u32_cols == NULL)
      goto fail;
  }

  /* Populate u16 slab CSR (rows < split_row). */
  if (split_row != 0) {
    size_t slab_pos = 0;
    if (matrix->csc_rows != NULL) {
      unsigned long rs_max = (split_row - 1UL) / NLA_U16_SLAB_SIZE + 1UL;
      unsigned long rs, st;
      int u32_in_split = (matrix->csc_u32_rows != NULL &&
                          split_row > matrix->csc_split_row);
      if (rs_max > matrix->csc_nslabs)
        rs_max = matrix->csc_nslabs;
      if (rs_max != 0) {
        rs_pos = (size_t *)malloc((size_t)rs_max * sizeof(*rs_pos));
        if (rs_pos == NULL)
          goto fail;
        memcpy(rs_pos, matrix->csc_slab_off, (size_t)rs_max * sizeof(*rs_pos));
      }
      if (u32_in_split) {
        csc_u32_pos = (size_t *)malloc((size_t)matrix->csc_u32_nstripes *
                                       sizeof(*csc_u32_pos));
        if (csc_u32_pos == NULL)
          goto fail;
        memcpy(csc_u32_pos, matrix->csc_u32_stripe_off,
               (size_t)matrix->csc_u32_nstripes * sizeof(*csc_u32_pos));
      }
      for (cs = 0; cs < csr_nslabs; cs++) {
        unsigned long c_begin = cs * NLA_U16_SLAB_SIZE;
        unsigned long c_end = (ncols - c_begin > NLA_U16_SLAB_SIZE)
                                ? c_begin + NLA_U16_SLAB_SIZE : ncols;
        uint16_t *cnt_row = u16_counts + (size_t)cs * (size_t)split_row;
        for (rs = 0; rs < rs_max; rs++) {
          unsigned long rbase = rs * NLA_U16_SLAB_SIZE;
          size_t pos = rs_pos[rs];
          const uint16_t *csc_cnt =
              matrix->csc_counts + (size_t)rs * (size_t)ncols;
          const uint16_t *csc_rows = matrix->csc_rows;
          for (column = c_begin; column < c_end; column++) {
            uint32_t k, w = csc_cnt[column];
            for (k = 0; k < w; k++) {
              unsigned long r = rbase + csc_rows[pos++];
              if (r < split_row) {
                if (cnt_row[r] == 65535U)
                  goto fail;
                cnt_row[r]++;
              }
            }
          }
        }
        if (u32_in_split) {
          for (st = 0; st < matrix->csc_u32_nstripes; st++) {
            size_t pos = csc_u32_pos[st];
            const uint32_t *csc_cnt =
                matrix->csc_u32_counts + (size_t)st * (size_t)ncols;
            const uint32_t *csc_r = matrix->csc_u32_rows;
            for (column = c_begin; column < c_end; column++) {
              uint32_t k, w = csc_cnt[column];
              for (k = 0; k < w; k++) {
                unsigned long r = csc_r[pos++];
                if (r < split_row) {
                  if (cnt_row[r] == 65535U)
                    goto fail;
                  cnt_row[r]++;
                }
              }
            }
          }
        }
        for (row = 0; row < split_row; row++) {
          u16_cursor[row] = slab_pos;
          slab_pos += (size_t)cnt_row[row];
        }
        for (rs = 0; rs < rs_max; rs++) {
          unsigned long rbase = rs * NLA_U16_SLAB_SIZE;
          size_t pos = rs_pos[rs];
          const uint16_t *csc_cnt =
              matrix->csc_counts + (size_t)rs * (size_t)ncols;
          const uint16_t *csc_rows = matrix->csc_rows;
          for (column = c_begin; column < c_end; column++) {
            uint32_t k, w = csc_cnt[column];
            uint16_t col_lo = (uint16_t)(column - c_begin);
            for (k = 0; k < w; k++) {
              unsigned long r = rbase + csc_rows[pos++];
              if (r < split_row)
                u16_cols[u16_cursor[r]++] = col_lo;
            }
          }
          rs_pos[rs] = pos;
        }
        if (u32_in_split) {
          for (st = 0; st < matrix->csc_u32_nstripes; st++) {
            size_t pos = csc_u32_pos[st];
            const uint32_t *csc_cnt =
                matrix->csc_u32_counts + (size_t)st * (size_t)ncols;
            const uint32_t *csc_r = matrix->csc_u32_rows;
            for (column = c_begin; column < c_end; column++) {
              uint32_t k, w = csc_cnt[column];
              uint16_t col_lo = (uint16_t)(column - c_begin);
              for (k = 0; k < w; k++) {
                unsigned long r = csc_r[pos++];
                if (r < split_row)
                  u16_cols[u16_cursor[r]++] = col_lo;
              }
            }
            csc_u32_pos[st] = pos;
          }
        }
      }
      free(csc_u32_pos);
      csc_u32_pos = NULL;
      free(rs_pos);
      rs_pos = NULL;
    } else {
      const la_col_t *cols = matrix->owned_cols;
      for (cs = 0; cs < csr_nslabs; cs++) {
        unsigned long c_begin = cs * NLA_U16_SLAB_SIZE;
        unsigned long c_end = (ncols - c_begin > NLA_U16_SLAB_SIZE)
                                ? c_begin + NLA_U16_SLAB_SIZE : ncols;
        uint16_t *cnt_row = u16_counts + (size_t)cs * (size_t)split_row;
        for (column = c_begin; column < c_end; column++) {
          const uint32_t *data = cols[column].data;
          unsigned long i, weight = cols[column].weight;
          for (i = 0; i < weight; i++) {
            unsigned long r = data[i];
            if (r < split_row) {
              if (cnt_row[r] == 65535U)
                goto fail;
              cnt_row[r]++;
            }
          }
        }
        for (row = 0; row < split_row; row++) {
          u16_cursor[row] = slab_pos;
          slab_pos += (size_t)cnt_row[row];
        }
        for (column = c_begin; column < c_end; column++) {
          const uint32_t *data = cols[column].data;
          unsigned long i, weight = cols[column].weight;
          uint16_t col_lo = (uint16_t)(column - c_begin);
          for (i = 0; i < weight; i++) {
            unsigned long r = data[i];
            if (r < split_row)
              u16_cols[u16_cursor[r]++] = col_lo;
          }
        }
      }
    }
  }

  /* Populate u32 striped CSR (rows >= split_row). */
  if (u32_rows != 0) {
    size_t stripe_pos = 0;
    if (matrix->csc_rows != NULL) {
      unsigned long rs_min = split_row / NLA_U16_SLAB_SIZE;
      unsigned long rs, st;
      if (rs_min < matrix->csc_nslabs) {
        rs_pos = (size_t *)malloc((size_t)matrix->csc_nslabs * sizeof(*rs_pos));
        if (rs_pos == NULL)
          goto fail;
        memcpy(rs_pos, matrix->csc_slab_off,
               (size_t)matrix->csc_nslabs * sizeof(*rs_pos));
      }
      if (matrix->csc_u32_rows != NULL) {
        csc_u32_pos = (size_t *)malloc((size_t)matrix->csc_u32_nstripes *
                                       sizeof(*csc_u32_pos));
        if (csc_u32_pos == NULL)
          goto fail;
        memcpy(csc_u32_pos, matrix->csc_u32_stripe_off,
               (size_t)matrix->csc_u32_nstripes * sizeof(*csc_u32_pos));
      }
      for (cst = 0; cst < u32_nstripes; cst++) {
        unsigned long c_begin =
            (unsigned long)(((uint64_t)ncols * cst) / u32_nstripes);
        unsigned long c_end =
            (unsigned long)(((uint64_t)ncols * (cst + 1UL)) / u32_nstripes);
        uint32_t *cnt_row = u32_counts + (size_t)cst * (size_t)u32_rows;
        if (u32_nstripes == 1UL) {
          for (row = 0; row < u32_rows; row++)
            cnt_row[row] = row_deg[split_row + row];
        } else {
          for (rs = rs_min; rs < matrix->csc_nslabs; rs++) {
            unsigned long rbase = rs * NLA_U16_SLAB_SIZE;
            size_t pos = rs_pos[rs];
            const uint16_t *csc_cnt =
                matrix->csc_counts + (size_t)rs * (size_t)ncols;
            const uint16_t *csc_rows = matrix->csc_rows;
            for (column = c_begin; column < c_end; column++) {
              uint32_t k, w = csc_cnt[column];
              for (k = 0; k < w; k++) {
                unsigned long r = rbase + csc_rows[pos++];
                if (r >= split_row)
                  cnt_row[r - split_row]++;
              }
            }
          }
          if (matrix->csc_u32_rows != NULL) {
            for (st = 0; st < matrix->csc_u32_nstripes; st++) {
              size_t pos = csc_u32_pos[st];
              const uint32_t *csc_cnt =
                  matrix->csc_u32_counts + (size_t)st * (size_t)ncols;
              const uint32_t *csc_r = matrix->csc_u32_rows;
              for (column = c_begin; column < c_end; column++) {
                uint32_t k, w = csc_cnt[column];
                for (k = 0; k < w; k++) {
                  unsigned long r = csc_r[pos++];
                  if (r >= split_row)
                    cnt_row[r - split_row]++;
                }
              }
            }
          }
        }
        for (row = 0; row < u32_rows; row++) {
          u32_cursor[row] = stripe_pos;
          stripe_pos += (size_t)cnt_row[row];
        }
        for (rs = rs_min; rs < matrix->csc_nslabs; rs++) {
          unsigned long rbase = rs * NLA_U16_SLAB_SIZE;
          size_t pos = rs_pos[rs];
          const uint16_t *csc_cnt =
              matrix->csc_counts + (size_t)rs * (size_t)ncols;
          const uint16_t *csc_rows = matrix->csc_rows;
          for (column = c_begin; column < c_end; column++) {
            uint32_t k, w = csc_cnt[column];
            uint32_t col32 = (uint32_t)column;
            for (k = 0; k < w; k++) {
              unsigned long r = rbase + csc_rows[pos++];
              if (r >= split_row)
                u32_cols[u32_cursor[r - split_row]++] = col32;
            }
          }
          rs_pos[rs] = pos;
        }
        if (matrix->csc_u32_rows != NULL) {
          for (st = 0; st < matrix->csc_u32_nstripes; st++) {
            size_t pos = csc_u32_pos[st];
            const uint32_t *csc_cnt =
                matrix->csc_u32_counts + (size_t)st * (size_t)ncols;
            const uint32_t *csc_r = matrix->csc_u32_rows;
            for (column = c_begin; column < c_end; column++) {
              uint32_t k, w = csc_cnt[column];
              uint32_t col32 = (uint32_t)column;
              for (k = 0; k < w; k++) {
                unsigned long r = csc_r[pos++];
                if (r >= split_row)
                  u32_cols[u32_cursor[r - split_row]++] = col32;
              }
            }
            csc_u32_pos[st] = pos;
          }
        }
      }
      free(csc_u32_pos);
      csc_u32_pos = NULL;
      free(rs_pos);
      rs_pos = NULL;
    } else {
      const la_col_t *cols = matrix->owned_cols;
      for (cst = 0; cst < u32_nstripes; cst++) {
        unsigned long c_begin =
            (unsigned long)(((uint64_t)ncols * cst) / u32_nstripes);
        unsigned long c_end =
            (unsigned long)(((uint64_t)ncols * (cst + 1UL)) / u32_nstripes);
        uint32_t *cnt_row = u32_counts + (size_t)cst * (size_t)u32_rows;
        if (u32_nstripes == 1UL) {
          for (row = 0; row < u32_rows; row++)
            cnt_row[row] = row_deg[split_row + row];
        } else {
          for (column = c_begin; column < c_end; column++) {
            const uint32_t *data = cols[column].data;
            unsigned long i, weight = cols[column].weight;
            for (i = 0; i < weight; i++) {
              unsigned long r = data[i];
              if (r >= split_row)
                cnt_row[r - split_row]++;
            }
          }
        }
        for (row = 0; row < u32_rows; row++) {
          u32_cursor[row] = stripe_pos;
          stripe_pos += (size_t)cnt_row[row];
        }
        for (column = c_begin; column < c_end; column++) {
          const uint32_t *data = cols[column].data;
          unsigned long i, weight = cols[column].weight;
          uint32_t col32 = (uint32_t)column;
          for (i = 0; i < weight; i++) {
            unsigned long r = data[i];
            if (r >= split_row)
              u32_cols[u32_cursor[r - split_row]++] = col32;
          }
        }
      }
    }
  }

  /* Partition workers across u16 rows and u32 rows by balanced work cost. */
  if (split_row != 0) {
    uint64_t u16_row_w =
        (uint64_t)(csr_nslabs > 1UL ? (unsigned long)NLA_CSR_U16_ROW_COST : 1UL) *
        (uint64_t)csr_nslabs;
    uint64_t u16_cost = (uint64_t)u16_nnz + (uint64_t)split_row * u16_row_w;
    uint64_t cum = 0;
    size_t pos = 0;
    row = 0;
    for (t = 0; t < pool->nthreads; t++) {
      nla_worker_t *worker = pool->workers + t;
      uint64_t target = (u16_cost / pool->nthreads) * (t + 1U) +
                        ((u16_cost % pool->nthreads) * (t + 1U)) /
                        pool->nthreads;
      worker->csr_u16_r0 = row;
      worker->csr_u16_off = u16_worker_off + (size_t)t * (size_t)csr_nslabs;
      while (row < split_row && cum < target) {
        cum += (uint64_t)row_deg[row] + u16_row_w;
        row++;
      }
      if (t + 1U == pool->nthreads)
        row = split_row;
      worker->csr_u16_r1 = row;
    }
    for (cs = 0; cs < csr_nslabs; cs++) {
      const uint16_t *cnt_row = u16_counts + (size_t)cs * (size_t)split_row;
      for (t = 0; t < pool->nthreads; t++) {
        nla_worker_t *worker = pool->workers + t;
        worker->csr_u16_off[cs] = pos;
        for (row = worker->csr_u16_r0; row < worker->csr_u16_r1; row++)
          pos += (size_t)cnt_row[row];
      }
    }
  }
  if (u32_rows != 0) {
    uint64_t u32_row_w =
        (uint64_t)(u32_nstripes > 1UL ? (unsigned long)NLA_CSR_U32_ROW_COST : 1UL) *
        (uint64_t)u32_nstripes;
    uint64_t u32_cost = (uint64_t)u32_nnz + (uint64_t)u32_rows * u32_row_w;
    uint64_t cum = 0;
    size_t pos = 0;
    row = split_row;
    for (t = 0; t < pool->nthreads; t++) {
      nla_worker_t *worker = pool->workers + t;
      uint64_t target = (u32_cost / pool->nthreads) * (t + 1U) +
                        ((u32_cost % pool->nthreads) * (t + 1U)) /
                        pool->nthreads;
      worker->csr_row_begin = row;
      worker->csr_u32_off = u32_worker_off + (size_t)t * (size_t)u32_nstripes;
      while (row < row_count && cum < target) {
        cum += (uint64_t)row_deg[row] + u32_row_w;
        row++;
      }
      if (t + 1U == pool->nthreads)
        row = row_count;
      worker->csr_row_end = row;
    }
    for (cst = 0; cst < u32_nstripes; cst++) {
      const uint32_t *cnt_row = u32_counts + (size_t)cst * (size_t)u32_rows;
      for (t = 0; t < pool->nthreads; t++) {
        nla_worker_t *worker = pool->workers + t;
        worker->csr_u32_off[cst] = pos;
        for (row = worker->csr_row_begin; row < worker->csr_row_end; row++)
          pos += (size_t)cnt_row[row - split_row];
      }
    }
  }

  free(u32_cursor);
  free(u16_cursor);
  free(row_deg);
  pool->csr_nslabs = csr_nslabs;
  pool->csr_split_row = split_row;
  pool->csr_u16_counts = u16_counts;
  pool->csr_u16_cols = u16_cols;
  pool->csr_u16_worker_off = u16_worker_off;
  pool->csr_u32_nstripes = u32_nstripes;
  pool->csr_u32_rows = u32_rows;
  pool->csr_u32_counts = u32_counts;
  pool->csr_u32_worker_off = u32_worker_off;
  pool->csr_cols = u32_cols;
  pool->has_csr = 1;
  return 1;

fail:
  free(csc_u32_pos);
  free(rs_pos);
  free(u32_cursor);
  free(u16_cursor);
  free(u32_worker_off);
  free(u16_worker_off);
  free(u16_cols);
  free(u16_counts);
  free(u32_cols);
  free(u32_counts);
  free(row_deg);
  return 0;
}
#endif

/* Optional resources must fail back to serial, not abort an otherwise valid solve. */
static nla_pool_t *nla_pool_create(const nla_matrix_t *matrix, uint32_t nthreads) {
  nla_pool_t *pool;
  const la_col_t *cols;
  unsigned long row_count;
  uint64_t dense_cost, total = 0, cumulative = 0;
  unsigned long column = 0;
  uint32_t t;
  if (nthreads < 2U || matrix->packed)
    return NULL;
  row_count = matrix->dense_bits != NULL ? matrix->sparse_rows
                                         : matrix->input_rows;
  if (row_count == 0)
    return NULL;
  if (nthreads > NLA_MAX_THREADS)
    nthreads = NLA_MAX_THREADS;
  if (nthreads < 2U || row_count > (size_t)-1 / sizeof(nla_vec_t) ||
      sizeof(nla_worker_t) > (size_t)-1 / nthreads)
    return NULL;

  cols = matrix->dense_bits != NULL ? matrix->owned_cols : matrix->cols;
  dense_cost = matrix->dense_bits != NULL
                 ? (uint64_t)matrix->dense_slabs * UINT64_C(8)
                 : matrix->input_dense_rows;
  for (column = 0; column < matrix->ncols; column++) {
    uint64_t w = matrix->csc_rows != NULL
                   ? (uint64_t)matrix->col_weights[column]
                   : (uint64_t)cols[column].weight;
    uint64_t cost = w + dense_cost + 1U;
    if (cost > UINT64_MAX - total)
      return NULL;
    total += cost;
  }
  pool = (nla_pool_t *)calloc(1, sizeof(*pool));
  if (pool == NULL)
    return NULL;
  pool->workers = (nla_worker_t *)calloc(nthreads, sizeof(*pool->workers));
  if (pool->workers == NULL) {
    free(pool);
    return NULL;
  }
  if (pthread_mutex_init(&pool->mutex, NULL) != 0)
    goto fail_mutex;
  if (pthread_cond_init(&pool->work, NULL) != 0)
    goto fail_work;
  if (pthread_cond_init(&pool->done, NULL) != 0)
    goto fail_done;
  pool->matrix = matrix;
  pool->nthreads = nthreads;

#if NLA_USE_CSR
  if (matrix->dense_bits != NULL && nthreads >= NLA_CSR_MIN_THREADS) {
    uint64_t bytes_per_row = (uint64_t)nthreads * (uint64_t)sizeof(nla_vec_t);
    uint64_t min_rows = (NLA_CSR_MIN_ROW_BYTES + bytes_per_row - 1U) /
                        bytes_per_row;
    if ((uint64_t)row_count >= min_rows && !nla_pool_build_csr(pool, matrix) &&
        nthreads > 24U) {
      /* Scatter + reduce becomes bandwidth- and memory-bound past 24 threads. */
      nthreads = 24U;
      pool->nthreads = nthreads;
    }
  }
#endif

  if (matrix->csc_rows != NULL) {
    if ((size_t)matrix->csc_nslabs > ((size_t)-1 / sizeof(size_t)) / nthreads) {
      nla_pool_destroy(pool);
      return NULL;
    }
    pool->csc_worker_off = (size_t *)calloc(
        (size_t)nthreads * (size_t)matrix->csc_nslabs, sizeof(size_t));
    if (pool->csc_worker_off == NULL) {
      nla_pool_destroy(pool);
      return NULL;
    }
    if (matrix->csc_u32_rows != NULL) {
      if ((size_t)matrix->csc_u32_nstripes >
          ((size_t)-1 / sizeof(size_t)) / nthreads) {
        nla_pool_destroy(pool);
        return NULL;
      }
      pool->csc_u32_worker_off = (size_t *)calloc(
          (size_t)nthreads * (size_t)matrix->csc_u32_nstripes, sizeof(size_t));
      if (pool->csc_u32_worker_off == NULL) {
        nla_pool_destroy(pool);
        return NULL;
      }
    }
  }

  if (matrix->dense_bits != NULL && matrix->dense_slabs > 1U) {
    size_t per_worker = (size_t)matrix->dense_slabs * 64U;
    if (per_worker > ((size_t)-1 / sizeof(nla_vec_t)) / nthreads) {
      nla_pool_destroy(pool);
      return NULL;
    }
    pool->dense_products = (nla_vec_t *)calloc((size_t)nthreads * per_worker,
                                               sizeof(nla_vec_t));
    if (pool->dense_products == NULL) {
      nla_pool_destroy(pool);
      return NULL;
    }
  }

  /* Reduction sorts columns by weight.  Equal column counts would leave the
   * last worker most of the sparse entries; balance cumulative work instead. */
  column = 0;
  for (t = 0; t < nthreads; t++) {
    nla_worker_t *worker = pool->workers + t;
    uint64_t target = (total / nthreads) * (t + 1U) +
                       ((total % nthreads) * (t + 1U)) / nthreads;
    worker->pool = pool;
    worker->dense_product = pool->dense_products != NULL
                              ? pool->dense_products +
                                (size_t)t * (size_t)matrix->dense_slabs * 64U
                              : worker->product;
    worker->col_begin = column;
    while (column < matrix->ncols && cumulative < target) {
      uint64_t w = matrix->csc_rows != NULL
                     ? (uint64_t)matrix->col_weights[column]
                     : (uint64_t)cols[column].weight;
      cumulative += w + dense_cost + 1U;
      column++;
    }
    if (t + 1U == nthreads)
      column = matrix->ncols;
    worker->col_end = column;
    worker->row_begin = (row_count / nthreads) * t +
                         ((row_count % nthreads) * t) / nthreads;
    worker->row_end = (row_count / nthreads) * (t + 1U) +
                       ((row_count % nthreads) * (t + 1U)) / nthreads;
    worker->vector_begin = (matrix->ncols / nthreads) * t +
                            ((matrix->ncols % nthreads) * t) / nthreads;
    worker->vector_end = (matrix->ncols / nthreads) * (t + 1U) +
                          ((matrix->ncols % nthreads) * (t + 1U)) / nthreads;
    if (!pool->has_csr) {
      worker->rows = (nla_vec_t *)malloc((size_t)row_count * sizeof(nla_vec_t));
      if (worker->rows == NULL) {
        nla_pool_destroy(pool);
        return NULL;
      }
    }
  }
  if (matrix->csc_rows != NULL) {
    unsigned long sl;
    for (t = 0; t < nthreads; t++)
      pool->workers[t].csc_slab_off =
          pool->csc_worker_off + (size_t)t * (size_t)matrix->csc_nslabs;
    for (sl = 0; sl < matrix->csc_nslabs; sl++) {
      const uint16_t *cnt =
          matrix->csc_counts + (size_t)sl * (size_t)matrix->ncols;
      size_t pos = matrix->csc_slab_off[sl];
      for (t = 0; t < nthreads; t++) {
        nla_worker_t *worker = pool->workers + t;
        worker->csc_slab_off[sl] = pos;
        for (column = worker->col_begin; column < worker->col_end; column++)
          pos += (size_t)cnt[column];
      }
    }
    if (matrix->csc_u32_rows != NULL) {
      unsigned long st;
      for (t = 0; t < nthreads; t++)
        pool->workers[t].csc_u32_off =
            pool->csc_u32_worker_off +
            (size_t)t * (size_t)matrix->csc_u32_nstripes;
      for (st = 0; st < matrix->csc_u32_nstripes; st++) {
        const uint32_t *cnt =
            matrix->csc_u32_counts + (size_t)st * (size_t)matrix->ncols;
        size_t pos = matrix->csc_u32_stripe_off[st];
        for (t = 0; t < nthreads; t++) {
          nla_worker_t *worker = pool->workers + t;
          worker->csc_u32_off[st] = pos;
          for (column = worker->col_begin; column < worker->col_end; column++)
            pos += (size_t)cnt[column];
        }
      }
    }
  }
  for (t = 1; t < nthreads; t++) {
    if (pthread_create(&pool->workers[t].thread, NULL, nla_pool_worker,
                        pool->workers + t) != 0) {
      nla_pool_destroy(pool);
      return NULL;
    }
    pool->created++;
  }
  return pool;

fail_done:
  pthread_cond_destroy(&pool->work);
fail_work:
  pthread_mutex_destroy(&pool->mutex);
fail_mutex:
  free(pool->workers);
  free(pool);
  return NULL;
}

/* The caller participates, then waits for all private results to be published. */
static void nla_pool_dispatch(nla_pool_t *pool, nla_job_t job) {
  pthread_mutex_lock(&pool->mutex);
  pool->job = job;
  pool->pending = pool->nthreads - 1U;
  pool->generation++;
  pthread_cond_broadcast(&pool->work);
  pthread_mutex_unlock(&pool->mutex);
  nla_pool_execute(pool->workers);
  pthread_mutex_lock(&pool->mutex);
  while (pool->pending != 0)
    pthread_cond_wait(&pool->done, &pool->mutex);
  pthread_mutex_unlock(&pool->mutex);
}

static void nla_pool_mul_symmetric(nla_pool_t *pool,
                                    const nla_vec_t *RESTRICT input,
                                    nla_vec_t *RESTRICT output,
                                    nla_vec_t *RESTRICT row_scratch,
                                    nla_vec_t *RESTRICT table) {
  const nla_matrix_t *matrix = pool->matrix;
  unsigned int dense_rows = matrix->packed_dense_rows;
  pool->left = input;
  pool->output = row_scratch + dense_rows;
  nla_pool_dispatch(pool, NLA_JOB_FORWARD);
  if (dense_rows != 0) {
    unsigned int bit, slab;
    uint32_t t;
    for (bit = 0; bit < dense_rows; bit++) {
      nla_vec_t value = pool->workers[0].dense_product[bit];
      for (t = 1; t < pool->nthreads; t++)
        value = nla_vec_xor(value, pool->workers[t].dense_product[bit]);
      row_scratch[bit] = value;
    }
    for (slab = 0; slab < matrix->dense_slabs; slab++)
      nla_precompute_u64(row_scratch + (size_t)slab * 64U,
                         table + (size_t)slab * (8U * 256U));
    pool->table = table;
  }
  if (!pool->has_csr)
    nla_pool_dispatch(pool, NLA_JOB_REDUCE);
  pool->left = row_scratch + dense_rows;
  pool->output = output;
  nla_pool_dispatch(pool, NLA_JOB_TRANSPOSE);
}

static void nla_pool_inner_product(nla_pool_t *pool, const nla_vec_t *left,
                                    const nla_vec_t *right,
                                    nla_vec_t *RESTRICT product) {
  unsigned int bit;
  uint32_t t;
  pool->left = left;
  pool->right = right;
  nla_pool_dispatch(pool, NLA_JOB_INNER);
  for (bit = 0; bit < NLA_VBITS; bit++) {
    nla_vec_t value = pool->workers[0].product[bit];
    for (t = 1; t < pool->nthreads; t++)
      value = nla_vec_xor(value, pool->workers[t].product[bit]);
    product[bit] = value;
  }
}

static void nla_pool_vector_acc(nla_pool_t *pool,
                                 const nla_vec_t *RESTRICT vector,
                                 nla_vec_t *RESTRICT output, nla_vec_t mask,
                                 const nla_vec_t *RESTRICT table) {
  pool->left = vector;
  pool->output = output;
  pool->mask = mask;
  pool->table = table;
  nla_pool_dispatch(pool, NLA_JOB_VECTOR);
}
