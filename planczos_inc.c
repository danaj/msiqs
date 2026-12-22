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
#define NLA_CSR_MIN_THREADS 8U
#endif
#ifndef NLA_CSR_MIN_ROW_BYTES
#define NLA_CSR_MIN_ROW_BYTES (UINT64_C(16) * 1024U * 1024U)
#endif
#ifndef NLA_CSR_MAX_BYTES
#define NLA_CSR_MAX_BYTES UINT64_C(0)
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
  unsigned long csr_row_begin, csr_row_end;
  unsigned long vector_begin, vector_end;
  uint64_t *rows;
  uint64_t *dense_product;
  uint64_t bins[8U * 256U];
  uint64_t product[64];
} nla_worker_t;

struct nla_pool_t {
  const nla_matrix_t *matrix;
  nla_worker_t *workers;
  uint64_t *dense_products;
  size_t *csr_off;
  uint32_t *csr_cols;
  uint32_t nthreads, created, pending;
  pthread_mutex_t mutex;
  pthread_cond_t work, done;
  uint64_t generation;
  int stop;
  nla_job_t job;
  const uint64_t *left, *right, *table;
  uint64_t *output;
  uint64_t mask;
};

/* Execute one phase; all job inputs remain immutable until every worker ends. */
static void nla_pool_execute(nla_worker_t *worker) {
  nla_pool_t *pool = worker->pool;
  const nla_matrix_t *matrix = pool->matrix;
  unsigned long i, column;

  switch (pool->job) {
    case NLA_JOB_FORWARD: {
      const uint64_t *RESTRICT input = pool->left;
      if (matrix->dense_bits != NULL) {
        unsigned long dbegin = (pool->csr_cols != NULL) ? worker->vector_begin
                                                        : worker->col_begin;
        unsigned long dend = (pool->csr_cols != NULL) ? worker->vector_end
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
                 (size_t)matrix->dense_slabs * 64U * sizeof(uint64_t));
        }
        if (pool->csr_cols != NULL) {
          const size_t *RESTRICT csr_off = pool->csr_off;
          const uint32_t *RESTRICT csr_cols = pool->csr_cols;
          uint64_t *RESTRICT output = pool->output;
          unsigned long row;
          for (row = worker->csr_row_begin; row < worker->csr_row_end; row++) {
            size_t pos = csr_off[row], end = csr_off[row + 1U];
            uint64_t value = 0;
            for (; end - pos >= 4U; pos += 4U) {
              value ^= input[csr_cols[pos]] ^ input[csr_cols[pos + 1U]] ^
                       input[csr_cols[pos + 2U]] ^ input[csr_cols[pos + 3U]];
            }
            for (; pos < end; pos++)
              value ^= input[csr_cols[pos]];
            output[row] = value;
          }
        } else {
          const la_col_t *cols = matrix->owned_cols;
          uint64_t *RESTRICT rows = worker->rows;
          memset(rows, 0, (size_t)matrix->sparse_rows * sizeof(*rows));
          for (column = worker->col_begin; column < worker->col_end; column++) {
            const la_col_t *c = cols + column;
            const uint32_t *data = c->data;
            unsigned long weight = c->weight;
            uint64_t value = input[column];
            for (i = 0; weight - i >= 4U; i += 4U) {
              rows[data[i]] ^= value;
              rows[data[i + 1U]] ^= value;
              rows[data[i + 2U]] ^= value;
              rows[data[i + 3U]] ^= value;
            }
            for (; i < weight; i++)
              rows[data[i]] ^= value;
          }
        }
      } else {
        uint64_t *RESTRICT rows = worker->rows;
        memset(rows, 0, (size_t)matrix->input_rows * sizeof(*rows));
        for (column = worker->col_begin; column < worker->col_end; column++) {
          const la_col_t *c = matrix->cols + column;
          const uint32_t *data = c->data;
          unsigned long weight = c->weight;
          const uint32_t *dense = matrix->input_dense_rows != 0 ?
                                   data + weight : NULL;
          uint64_t value = input[column];
          for (i = 0; weight - i >= 4U; i += 4U) {
            rows[data[i]] ^= value;
            rows[data[i + 1U]] ^= value;
            rows[data[i + 2U]] ^= value;
            rows[data[i + 3U]] ^= value;
          }
          for (; i < weight; i++)
            rows[data[i]] ^= value;
          for (i = 0; i < matrix->input_dense_rows; i++)
            if (dense[i >> 5] & ((uint32_t)1U << (i & 31UL)))
              rows[i] ^= value;
        }
      }
      break;
    }
    case NLA_JOB_REDUCE: {
      uint64_t *RESTRICT output = pool->output;
      for (i = worker->row_begin; i < worker->row_end; i++) {
        uint32_t t;
        uint64_t value = pool->workers[0].rows[i];
        for (t = 1; t < pool->nthreads; t++)
          value ^= pool->workers[t].rows[i];
        output[i] = value;
      }
      break;
    }
    case NLA_JOB_TRANSPOSE: {
      const uint64_t *RESTRICT input = pool->left;
      uint64_t *RESTRICT output = pool->output;
      if (matrix->dense_bits != NULL) {
        const la_col_t *cols = matrix->owned_cols;
        const uint64_t *RESTRICT dense_bits = matrix->dense_bits;
        const uint64_t *RESTRICT table = pool->table;
        unsigned int slab;
        for (column = worker->col_begin; column < worker->col_end; column++) {
          const la_col_t *c = cols + column;
          const uint32_t *data = c->data;
          unsigned long weight = c->weight;
          uint64_t value = nla_apply_small(dense_bits[column], table);
          for (i = 0; weight - i >= 4U; i += 4U) {
            value ^= input[data[i]] ^ input[data[i + 1U]] ^
                     input[data[i + 2U]] ^ input[data[i + 3U]];
          }
          for (; i < weight; i++)
            value ^= input[data[i]];
          output[column] = value;
        }
        for (slab = 1U; slab < matrix->dense_slabs; slab++) {
          const uint64_t *RESTRICT slab_bits =
              dense_bits + (size_t)slab * (size_t)matrix->ncols;
          const uint64_t *RESTRICT slab_table = table + (size_t)slab * (8U * 256U);
          for (column = worker->col_begin; column < worker->col_end; column++)
            output[column] ^= nla_apply_small(slab_bits[column], slab_table);
        }
      } else {
        for (column = worker->col_begin; column < worker->col_end; column++) {
          const la_col_t *c = matrix->cols + column;
          const uint32_t *data = c->data;
          unsigned long weight = c->weight;
          const uint32_t *dense = matrix->input_dense_rows != 0 ?
                                   data + weight : NULL;
          uint64_t value = 0;
          for (i = 0; weight - i >= 4U; i += 4U) {
            value ^= input[data[i]] ^ input[data[i + 1U]] ^
                     input[data[i + 2U]] ^ input[data[i + 3U]];
          }
          for (; i < weight; i++)
            value ^= input[data[i]];
          for (i = 0; i < matrix->input_dense_rows; i++)
            if (dense[i >> 5] & ((uint32_t)1U << (i & 31UL)))
              value ^= input[i];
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
  free(pool->dense_products);
  free(pool->csr_cols);
  free(pool->csr_off);
  free(pool->workers);
  free(pool);
}

#if NLA_USE_CSR
/* Build a transposed CSR view of the sparse column-major matrix so forward
 * SpMV gathers disjoint output rows instead of scattering into private
 * per-thread row buffers.  Returns 1 on success, 0 on OOM/limits (caller
 * falls back to scatter + reduce). */
static int nla_pool_build_csr(nla_pool_t *pool, const nla_matrix_t *matrix) {
  const la_col_t *cols = matrix->owned_cols;
  unsigned long row_count = matrix->sparse_rows;
  unsigned long ncols = matrix->ncols;
  unsigned long column, row;
  size_t *off;
  uint32_t *csr_cols;
  size_t total = 0, acc = 0;
  uint64_t max_bytes = (uint64_t)(NLA_CSR_MAX_BYTES);
  uint64_t total_cost, cumulative = 0;
  uint32_t t;

  if (matrix->dense_bits == NULL || cols == NULL ||
      row_count == 0 || ncols == 0 ||
      (uint64_t)(ncols - 1UL) > (uint64_t)UINT32_MAX ||
      row_count >= (size_t)-1 / sizeof(*off))
    return 0;

  if (max_bytes != 0) {
    uint64_t off_bytes = ((uint64_t)row_count + 1U) * (uint64_t)sizeof(*off);
    uint64_t est_total = 0;
    if (off_bytes > max_bytes)
      return 0;
    for (column = 0; column < ncols; column++) {
      uint64_t w = (uint64_t)cols[column].weight;
      if (w > UINT64_MAX - est_total)
        return 0;
      est_total += w;
    }
    if (est_total > (max_bytes - off_bytes) / (uint64_t)sizeof(*csr_cols))
      return 0;
  }

  off = (size_t *)calloc((size_t)row_count + 1U, sizeof(*off));
  if (off == NULL)
    return 0;

  for (column = 0; column < ncols; column++) {
    const uint32_t *data = cols[column].data;
    unsigned long i, weight = cols[column].weight;
    if (weight > (size_t)-1 - total) {
      free(off);
      return 0;
    }
    total += (size_t)weight;
    for (i = 0; i < weight; i++)
      off[data[i] + 1U]++;
  }
  if (total == 0 || total > (size_t)-1 / sizeof(*csr_cols) ||
      (uint64_t)row_count > UINT64_MAX - (uint64_t)total) {
    free(off);
    return 0;
  }

  csr_cols = (uint32_t *)malloc(total * sizeof(*csr_cols));
  if (csr_cols == NULL) {
    free(off);
    return 0;
  }

  /* Shift prefix sums by one slot so pass 2 advances off[r + 1] in place into
   * the final CSR offsets without allocating a separate write-cursor array. */
  for (row = 0; row < row_count; row++) {
    size_t deg = off[row + 1U];
    off[row + 1U] = acc;
    acc += deg;
  }
  for (column = 0; column < ncols; column++) {
    const uint32_t *data = cols[column].data;
    unsigned long i, weight = cols[column].weight;
    uint32_t col32 = (uint32_t)column;
    for (i = 0; i < weight; i++)
      csr_cols[off[data[i] + 1U]++] = col32;
  }

  total_cost = (uint64_t)total + (uint64_t)row_count;
  row = 0;
  for (t = 0; t < pool->nthreads; t++) {
    nla_worker_t *worker = pool->workers + t;
    uint64_t target = (total_cost / pool->nthreads) * (t + 1U) +
                       ((total_cost % pool->nthreads) * (t + 1U)) /
                       pool->nthreads;
    worker->csr_row_begin = row;
    while (row < row_count && cumulative < target) {
      cumulative += (uint64_t)(off[row + 1U] - off[row]) + 1U;
      row++;
    }
    worker->csr_row_end = row;
  }
  pool->csr_off = off;
  pool->csr_cols = csr_cols;
  return 1;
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
  if (nthreads < 2U || row_count > (size_t)-1 / sizeof(uint64_t) ||
      sizeof(nla_worker_t) > (size_t)-1 / nthreads)
    return NULL;

  cols = matrix->dense_bits != NULL ? matrix->owned_cols : matrix->cols;
  dense_cost = matrix->dense_bits != NULL
                 ? (uint64_t)matrix->dense_slabs * UINT64_C(8)
                 : matrix->input_dense_rows;
  for (column = 0; column < matrix->ncols; column++) {
    uint64_t cost = (uint64_t)cols[column].weight + dense_cost + 1U;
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
    uint64_t bytes_per_row = (uint64_t)nthreads * (uint64_t)sizeof(uint64_t);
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

  if (matrix->dense_bits != NULL && matrix->dense_slabs > 1U) {
    size_t per_worker = (size_t)matrix->dense_slabs * 64U;
    if (per_worker > ((size_t)-1 / sizeof(uint64_t)) / nthreads) {
      nla_pool_destroy(pool);
      return NULL;
    }
    pool->dense_products = (uint64_t *)calloc((size_t)nthreads * per_worker,
                                              sizeof(uint64_t));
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
      cumulative += (uint64_t)cols[column].weight + dense_cost + 1U;
      column++;
    }
    worker->col_end = column;
    worker->row_begin = (row_count / nthreads) * t +
                         ((row_count % nthreads) * t) / nthreads;
    worker->row_end = (row_count / nthreads) * (t + 1U) +
                       ((row_count % nthreads) * (t + 1U)) / nthreads;
    worker->vector_begin = (matrix->ncols / nthreads) * t +
                            ((matrix->ncols % nthreads) * t) / nthreads;
    worker->vector_end = (matrix->ncols / nthreads) * (t + 1U) +
                          ((matrix->ncols % nthreads) * (t + 1U)) / nthreads;
    if (pool->csr_cols == NULL) {
      worker->rows = (uint64_t *)malloc((size_t)row_count * sizeof(uint64_t));
      if (worker->rows == NULL) {
        nla_pool_destroy(pool);
        return NULL;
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
                                    const uint64_t *RESTRICT input,
                                    uint64_t *RESTRICT output,
                                    uint64_t *RESTRICT row_scratch,
                                    uint64_t *RESTRICT table) {
  const nla_matrix_t *matrix = pool->matrix;
  unsigned int dense_rows = matrix->packed_dense_rows;
  pool->left = input;
  pool->output = row_scratch + dense_rows;
  nla_pool_dispatch(pool, NLA_JOB_FORWARD);
  if (dense_rows != 0) {
    unsigned int bit, slab;
    uint32_t t;
    for (bit = 0; bit < dense_rows; bit++) {
      uint64_t value = pool->workers[0].dense_product[bit];
      for (t = 1; t < pool->nthreads; t++)
        value ^= pool->workers[t].dense_product[bit];
      row_scratch[bit] = value;
    }
    for (slab = 0; slab < matrix->dense_slabs; slab++)
      nla_precompute_small(row_scratch + (size_t)slab * 64U,
                           table + (size_t)slab * (8U * 256U));
    pool->table = table;
  }
  if (pool->csr_cols == NULL)
    nla_pool_dispatch(pool, NLA_JOB_REDUCE);
  pool->left = row_scratch + dense_rows;
  pool->output = output;
  nla_pool_dispatch(pool, NLA_JOB_TRANSPOSE);
}

static void nla_pool_inner_product(nla_pool_t *pool, const uint64_t *left,
                                    const uint64_t *right,
                                    uint64_t *RESTRICT product) {
  unsigned int bit;
  uint32_t t;
  pool->left = left;
  pool->right = right;
  nla_pool_dispatch(pool, NLA_JOB_INNER);
  for (bit = 0; bit < 64U; bit++) {
    uint64_t value = pool->workers[0].product[bit];
    for (t = 1; t < pool->nthreads; t++)
      value ^= pool->workers[t].product[bit];
    product[bit] = value;
  }
}

static void nla_pool_vector_acc(nla_pool_t *pool,
                                 const uint64_t *RESTRICT vector,
                                 uint64_t *RESTRICT output, uint64_t mask,
                                 const uint64_t *RESTRICT table) {
  pool->left = vector;
  pool->output = output;
  pool->mask = mask;
  pool->table = table;
  nla_pool_dispatch(pool, NLA_JOB_VECTOR);
}
