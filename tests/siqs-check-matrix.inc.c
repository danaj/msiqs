/* Matrix suite, included by siqs-check.c; not a separate compilation unit.
 * Including Lanczos exposes packing/kernels without production test hooks.
 * References operate on immutable original columns, not packed storage. */
#ifndef SIQS_CHECK_LANCZOS_SOURCE
# define SIQS_CHECK_LANCZOS_SOURCE "../lanczos.c"
#endif
#include "siqs-check-thread-seams.h"
#include SIQS_CHECK_LANCZOS_SOURCE
#undef malloc
#undef calloc
#undef pthread_create
#undef pthread_join
#undef pthread_mutex_init
#undef pthread_mutex_destroy
#undef pthread_cond_init
#undef pthread_cond_destroy
#undef pthread_mutex_unlock
#undef pthread_cond_signal
#undef fprintf
#undef exit

static uint32_t matrix_random_state = UINT32_C(0x183a97bd);
static uint32_t matrix_random(void) {
  uint32_t x = matrix_random_state;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  matrix_random_state = x;
  return x;
}
static uint64_t matrix_random64(void) {
  uint64_t high = matrix_random();
  return (high << 32) | matrix_random();
}

static nla_vec_t matrix_random_vec(void) {
#if NLA_VBITS == 64
  return matrix_random64();
#else
  uint64_t lo = matrix_random64();
  uint64_t hi = matrix_random64();
  return nla_vec_make(lo, hi);
#endif
}

static nla_vec_t matrix_vec_u64(uint64_t x) {
#if NLA_VBITS == 64
  return x;
#else
  return nla_vec_make(x, UINT64_C(0));
#endif
}

static int matrix_vec_eq(nla_vec_t a, nla_vec_t b) {
  return nla_vec_is_zero(nla_vec_xor(a, b));
}

static size_t matrix_table_slabs(unsigned int dense_slabs) {
  size_t s = dense_slabs != 0 ? (size_t)dense_slabs : 1U;
  return s < (size_t)NLA_VWORDS ? (size_t)NLA_VWORDS : s;
}

static void matrix_free(la_col_t *cols, unsigned long count) {
  unsigned long i;
  for (i = 0; i < count; i++) free(cols[i].data);
  free(cols);
}

static la_col_t *matrix_clone(const la_col_t *cols, unsigned long count) {
  unsigned long i;
  la_col_t *copy = (la_col_t *)check_allocate(count, sizeof(*copy));
  for (i = 0; i < count; i++) {
    copy[i] = cols[i];
    copy[i].data = (uint32_t *)check_allocate(cols[i].weight, sizeof(uint32_t));
    memcpy(copy[i].data, cols[i].data, (size_t)cols[i].weight * sizeof(uint32_t));
  }
  return copy;
}

static la_col_t *matrix_fixture(unsigned long rows, unsigned long count,
                                unsigned long dense) {
  unsigned long c, j;
  la_col_t *cols = (la_col_t *)check_allocate(count, sizeof(*cols));
  CHECK(rows > dense && rows <= UINT32_MAX && count <= UINT32_MAX);
  for (c = 0; c < count; c++) {
    uint32_t weight = 1U + matrix_random() % 9U;
    if (weight > rows - dense) weight = (uint32_t)(rows - dense);
    /* Uneven weights, plus zero-weight columns, exercise pool partitioning. */
    if (c >= rows && c % 17U == 0) weight = 0;
    if (c + 1U == count && rows > 100) weight = (uint32_t)(rows - dense);
    cols[c].orig = (uint32_t)c;
    cols[c].weight = weight;
    cols[c].data = (uint32_t *)check_allocate(weight + (dense + 31U) / 32U,
                                               sizeof(uint32_t));
    for (j = 0; j < weight; j++) {
      uint32_t row;
      unsigned long k;
      do {
        row = weight == rows - dense ? (uint32_t)(dense + j)
            : j == 0 && c >= dense && c < rows ? (uint32_t)c
            : (uint32_t)(dense + matrix_random() % (rows - dense));
        for (k = 0; k < j && cols[c].data[k] != row; k++) {}
      } while (k < j);
      cols[c].data[j] = row;
    }
    for (j = 0; j < dense; j++)
      if (c == j || matrix_random() % 5U == 0)
        cols[c].data[weight + j / 32U] |= UINT32_C(1) << (j % 32U);
  }
  return cols;
}

/* Simple scalar column traversal, also handles appended dense input words. */
static void matrix_reference_mul(unsigned long rows, unsigned long count,
    unsigned long dense, const la_col_t *cols, const uint64_t *input,
    uint64_t *output) {
  unsigned long c, i;
  memset(output, 0, (size_t)rows * sizeof(*output));
  for (c = 0; c < count; c++) {
    for (i = 0; i < cols[c].weight; i++) {
      CHECK(cols[c].data[i] >= dense && cols[c].data[i] < rows);
      output[cols[c].data[i]] ^= input[c];
    }
    for (i = 0; i < dense; i++)
      if (cols[c].data[cols[c].weight + i / 32U] & (UINT32_C(1) << (i % 32U)))
        output[i] ^= input[c];
  }
}

static void matrix_reference_mul_vec(unsigned long rows, unsigned long count,
    unsigned long dense, const la_col_t *cols, const nla_vec_t *input,
    nla_vec_t *output) {
  unsigned long c, i;
  memset(output, 0, (size_t)rows * sizeof(*output));
  for (c = 0; c < count; c++) {
    for (i = 0; i < cols[c].weight; i++) {
      CHECK(cols[c].data[i] >= dense && cols[c].data[i] < rows);
      output[cols[c].data[i]] = nla_vec_xor(output[cols[c].data[i]], input[c]);
    }
    for (i = 0; i < dense; i++)
      if (cols[c].data[cols[c].weight + i / 32U] & (UINT32_C(1) << (i % 32U)))
        output[i] = nla_vec_xor(output[i], input[c]);
  }
}

static void matrix_reference_transpose_vec(unsigned long count, unsigned long dense,
    const la_col_t *cols, const nla_vec_t *input, nla_vec_t *output) {
  unsigned long c, i;
  for (c = 0; c < count; c++) {
    nla_vec_t value = nla_vec_zero();
    for (i = 0; i < cols[c].weight; i++)
      value = nla_vec_xor(value, input[cols[c].data[i]]);
    for (i = 0; i < dense; i++)
      if (cols[c].data[cols[c].weight + i / 32U] & (UINT32_C(1) << (i % 32U)))
        value = nla_vec_xor(value, input[i]);
    output[c] = value;
  }
}

/* Packing's documented order: decreasing incidence, ties by original row.
 * Use an independent selection sort, not nla_compare_rows or the packed map. */
static uint32_t *matrix_reference_order(unsigned long rows, unsigned long count,
    unsigned long dense, const la_col_t *cols, unsigned long *active) {
  unsigned long c, i, j;
  uint32_t *counts = (uint32_t *)check_allocate(rows, sizeof(uint32_t));
  uint32_t *order = (uint32_t *)check_allocate(rows, sizeof(uint32_t));
  for (c = 0; c < count; c++) {
    for (i = 0; i < cols[c].weight; i++) counts[cols[c].data[i]]++;
    for (i = 0; i < dense; i++)
      if (cols[c].data[cols[c].weight + i / 32U] & (UINT32_C(1) << (i % 32U)))
        counts[i]++;
  }
  for (i = *active = 0; i < rows; i++) if (counts[i]) order[(*active)++] = (uint32_t)i;
  for (i = 0; i < *active; i++) {
    unsigned long best = i;
    for (j = i + 1U; j < *active; j++)
      if (counts[order[j]] > counts[order[best]] ||
          (counts[order[j]] == counts[order[best]] && order[j] < order[best])) best = j;
    { uint32_t swap = order[i]; order[i] = order[best]; order[best] = swap; }
  }
  free(counts);
  return order;
}

static void matrix_verify_dependencies(unsigned long rows, unsigned long count,
    unsigned long dense, const la_col_t *original, const uint64_t *nullrows,
    uint64_t mask) {
  unsigned long c, row;
  uint64_t used = 0, basis[64] = {0};
  uint64_t *parity = (uint64_t *)check_allocate(rows, sizeof(uint64_t));
  CHECK(nullrows != NULL && mask != 0);
  for (c = 0; c < count; c++) {
    uint64_t bits = nullrows[c];
    CHECK((bits & ~mask) == 0);
    used |= bits;
    /* Check lane independence as well as nonempty kernel vectors. */
    for (row = 0; row < 64 && bits; row++)
      if (bits & (UINT64_C(1) << row)) {
        if (basis[row]) bits ^= basis[row];
        else { basis[row] = bits; break; }
      }
  }
  CHECK(used == mask);
  for (row = 0; row < 64; row++) CHECK((basis[row] != 0) == ((mask >> row) & 1U));
  matrix_reference_mul(rows, count, dense, original, nullrows, parity);
  for (row = 0; row < rows; row++) CHECK(parity[row] == 0);
  free(parity);
}

#ifdef PSIQS
static void matrix_thread_policy(void) {
  static const struct {
    unsigned long columns;
    uint64_t entries;
    uint32_t cap;
  } cases[] = {
    {4096UL, UINT64_C(600000), 1U},
    {6143UL, UINT64_C(600000), 1U},
    {6144UL, UINT64_C(600000), 4U},
#if NLA_X86_DEFAULTS
    {8191UL, UINT64_C(900000), 4U},
    {8192UL, UINT64_C(899999), 4U},
    {8192UL, UINT64_C(900000), 8U},
    {12287UL, UINT64_C(600000), 4U},
    {12287UL, UINT64_C(900000), 8U},
    {12288UL, UINT64_C(600000), 8U},
#else
    {6144UL, UINT64_C(450000), 1U},
    {6144UL, UINT64_C(450001), 4U},
    {12288UL, UINT64_C(600000), 4U},
    {24575UL, UINT64_C(600000), 4U},
    {24576UL, UINT64_C(600000), 8U},
    {524288UL, UINT64_C(450000), 1U},
#endif
    {49151UL, UINT64_C(600000), 8U},
    {49152UL, UINT64_C(600000), 16U},
    {131071UL, UINT64_C(600000), 16U},
    {131072UL, UINT64_C(600000), 32U},
    {327679UL, UINT64_C(600000), 32U},
    {327680UL, UINT64_C(600000), 48U},
    {524287UL, UINT64_C(600000), 48U},
    {524288UL, UINT64_C(600000), 64U},
    {UINT32_MAX, UINT64_MAX, 64U}
  };
  static const uint32_t budgets[] = {0U, 1U, 2U, 3U, 4U, 8U, 16U, 24U,
                                      32U, 48U, 64U, UINT32_MAX};
  uint32_t dense0[] = {37U, 99U, UINT32_C(0x80000001), UINT32_C(0xffffffe3)};
  uint32_t dense1[] = {UINT32_MAX, UINT32_MAX};
  la_col_t cols[2];
  unsigned int i, j;
  case_name = "lanczos-thread-policy-boundaries-and-request-clamps";
  for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    for (j = 0; j < sizeof(budgets) / sizeof(budgets[0]); j++) {
      uint32_t expected = cases[i].cap;
      if (budgets[j] == 0U) expected = 1U;
      else if (expected > budgets[j]) expected = budgets[j];
#if !NLA_USE_CSR
      if (expected > 24U) expected = 24U;
#endif
      if (expected > NLA_MAX_THREADS) expected = NLA_MAX_THREADS;
      CHECK(nla_max_threads_for_size(cases[i].columns, cases[i].entries,
                                    budgets[j]) == expected);
    }
  }
  case_name = "lanczos-policy-counts-original-sparse-and-dense-nonzeros";
  memset(cols, 0, sizeof(cols));
  cols[0].weight = 2U; cols[0].data = dense0;
  cols[1].weight = 0U; cols[1].data = dense1;
  CHECK(nla_input_entries(2UL, 37UL, cols) == UINT64_C(43));
  CHECK(nla_input_entries(2UL, 0UL, cols) == UINT64_C(2));
  CHECK(nla_input_entries(0UL, 37UL, NULL) == UINT64_C(0));
  puts("PASS matrix: Lanczos policy boundaries, requested-thread caps and original nonzero accounting");
}
#endif

static void matrix_kernel_case(unsigned long rows, unsigned long count,
                                unsigned long dense, unsigned int post,
                                uint32_t setup_threads) {
  la_col_t *cols = matrix_fixture(rows, count, dense);
  nla_matrix_t matrix;
  unsigned long active, i, c, trial;
  uint32_t *order = matrix_reference_order(rows, count, dense, cols, &active);
  nla_vec_t *input = (nla_vec_t *)check_allocate(count, sizeof(nla_vec_t));
  nla_vec_t *want = (nla_vec_t *)check_allocate(count, sizeof(nla_vec_t));
  nla_vec_t *got = (nla_vec_t *)check_allocate(count, sizeof(nla_vec_t));
  nla_vec_t *row_values = (nla_vec_t *)check_allocate(rows, sizeof(nla_vec_t));
  nla_vec_t *row_actual = (nla_vec_t *)check_allocate(rows, sizeof(nla_vec_t));
  nla_vec_t *row_input = (nla_vec_t *)check_allocate(rows, sizeof(nla_vec_t));
  nla_vec_t *table;
  int row_split;
  case_name = "original-matrix-kernels";
  nla_matrix_init(&matrix, rows, dense, count, cols, post, setup_threads, 0);
  table = (nla_vec_t *)check_allocate(
      matrix_table_slabs(matrix.dense_slabs) * (8U * 256U),
      sizeof(nla_vec_t));
  row_split = (active >= NLA_PACK_MIN_ROWS && active > post + 64U);
  CHECK(matrix.packed == (setup_threads <= 1U && row_split &&
                         count <= NLA_PACK_MAX_COLS));
  CHECK((matrix.dense_bits != NULL) == row_split);
  CHECK(matrix.post_rows == (row_split ? post : 0U));
  CHECK(row_split ? (matrix.dense_slabs >= 1U &&
                     matrix.packed_dense_rows == matrix.dense_slabs * 64U)
                  : (matrix.dense_slabs == 0U && matrix.packed_dense_rows == 0U));
  CHECK(matrix.active_rows == active);
  if (detailed) printf("  matrix %lu x %lu, dense=%lu post=%u packed=%d dense_bits=%d (%u slabs)\n",
                       rows, count, dense, matrix.post_rows, matrix.packed,
                       matrix.dense_bits != NULL, matrix.dense_slabs);
  /* Independently check post-row and packed-dense bitmaps across all slabs. */
  if (row_split) {
    uint32_t *rank = (uint32_t *)check_allocate(rows, sizeof(uint32_t));
    uint64_t *dbits = (uint64_t *)check_allocate(matrix.dense_slabs, sizeof(uint64_t));
    unsigned int dense_end = post + matrix.packed_dense_rows;
    unsigned int slab;
    for (i = 0; i < active; i++) rank[order[i]] = (uint32_t)i;
    for (c = 0; c < count; c++) {
      uint64_t pbits = 0;
      memset(dbits, 0, (size_t)matrix.dense_slabs * sizeof(uint64_t));
      for (i = 0; i < cols[c].weight; i++) {
        uint32_t r = rank[cols[c].data[i]];
        if (r < post) pbits ^= UINT64_C(1) << r;
        else if (r < dense_end) {
          unsigned int dr = r - post;
          dbits[dr >> 6] ^= UINT64_C(1) << (dr & 63U);
        }
      }
      for (i = 0; i < dense; i++) {
        if (cols[c].data[cols[c].weight + i / 32U] & (UINT32_C(1) << (i % 32U))) {
          uint32_t r = rank[i];
          if (r < post) pbits ^= UINT64_C(1) << r;
          else if (r < dense_end) {
            unsigned int dr = r - post;
            dbits[dr >> 6] ^= UINT64_C(1) << (dr & 63U);
          }
        }
      }
      CHECK(matrix.post_bits[c] == pbits);
      for (slab = 0; slab < matrix.dense_slabs; slab++)
        CHECK(matrix.dense_bits[(size_t)slab * (size_t)count + c] == dbits[slab]);
    }
    free(dbits);
    free(rank);
  }
  for (trial = 0; trial < (extended ? 5U : 2U); trial++) {
    for (c = 0; c < count; c++) input[c] = matrix_random_vec();
    matrix_reference_mul_vec(rows, count, dense, cols, input, row_values);
    nla_matrix_mul(&matrix, input, row_actual, table);
    for (i = 0; i < matrix.iteration_rows; i++)
      CHECK(matrix_vec_eq(row_actual[i], row_values[row_split ? order[i + post] : i]));
    for (i = 0; i < rows; i++) row_values[i] = matrix_random_vec();
    if (row_split) {
      for (i = 0; i < post; i++) row_values[order[i]] = nla_vec_zero();
      for (i = 0; i < matrix.iteration_rows; i++) row_input[i] = row_values[order[i + post]];
    } else memcpy(row_input, row_values, (size_t)rows * sizeof(nla_vec_t));
    matrix_reference_transpose_vec(count, dense, cols, row_values, want);
    nla_matrix_mul_transpose(&matrix, row_input, got, table);
    CHECK(memcmp(want, got, (size_t)count * sizeof(nla_vec_t)) == 0);
    matrix_reference_mul_vec(rows, count, dense, cols, input, row_values);
    if (row_split) for (i = 0; i < post; i++) row_values[order[i]] = nla_vec_zero();
    matrix_reference_transpose_vec(count, dense, cols, row_values, want);
    nla_matrix_mul_symmetric(&matrix, input, got, row_actual, table);
    CHECK(memcmp(want, got, (size_t)count * sizeof(nla_vec_t)) == 0);
#ifdef PSIQS
    if (!matrix.packed) {
      uint32_t threads;
      for (threads = 2; threads <= 4; threads++) {
        nla_vec_t small[NLA_VBITS], inner[NLA_VBITS], actual_inner[NLA_VBITS];
        nla_vec_t keep = threads == 2 ? nla_vec_zero()
                       : threads == 3 ? nla_vec_ones()
                                      : matrix_random_vec();
        unsigned int bit;
        memset(inner, 0, sizeof(inner));
        matrix.pool = nla_pool_create(&matrix, threads);
        CHECK(matrix.pool != NULL && matrix.pool->nthreads == threads);
        nla_matrix_mul_symmetric(&matrix, input, got, row_actual, table);
        CHECK(memcmp(want, got, (size_t)count * sizeof(nla_vec_t)) == 0);
        for (bit = 0; bit < NLA_VBITS; bit++) small[bit] = matrix_random_vec();
        for (c = 0; c < count; c++) {
          nla_vec_t value = nla_vec_zero();
          for (bit = 0; bit < NLA_VBITS; bit++) {
            if (nla_vec_test_bit(input[c], bit)) {
              value = nla_vec_xor(value, small[bit]);
              inner[bit] = nla_vec_xor(inner[bit], want[c]);
            }
          }
          got[c] = nla_vec_xor(nla_vec_and(input[c], keep), value);
        }
        nla_solver_inner_product(&matrix, input, want, actual_inner, table);
        CHECK(memcmp(inner, actual_inner, sizeof(inner)) == 0);
        /* Seed the distinct destination before masked accumulation. */
        memcpy(want, input, (size_t)count * sizeof(nla_vec_t));
        nla_solver_vector_acc(&matrix, input, small, want, keep, table);
        CHECK(memcmp(want, got, (size_t)count * sizeof(nla_vec_t)) == 0);
        nla_pool_destroy(matrix.pool); matrix.pool = NULL;
        /* Restore the symmetric reference for the next thread count. */
        matrix_reference_transpose_vec(count, dense, cols, row_values, want);
      }
    }
#endif
  }
  nla_matrix_clear(&matrix);
  free(order); free(input); free(want); free(got); free(row_values);
  free(row_actual); free(row_input); free(table); matrix_free(cols, count);
}

/* Slow fixed-point pruning oracle. No incidence lists, queue, or production
 * sorting/pruning helpers; ties discard the largest original column first. */
static unsigned char *matrix_reference_reduce(unsigned long rows,
    unsigned long count, const la_col_t *cols) {
  unsigned long c, row, i, live, active;
  unsigned char *alive = (unsigned char *)check_allocate(count, 1);
  uint32_t *counts = (uint32_t *)check_allocate(rows, sizeof(uint32_t));
  memset(alive, 1, (size_t)count);
  for (;;) {
    int peeled = 0;
    memset(counts, 0, (size_t)rows * sizeof(uint32_t));
    for (c = live = 0; c < count; c++) if (alive[c]) {
      live++;
      for (i = 0; i < cols[c].weight; i++) counts[cols[c].data[i]]++;
    }
    for (row = active = 0; row < rows; row++) {
      if (counts[row]) active++;
      if (counts[row] == 1) {
        for (c = 0; c < count; c++) if (alive[c]) {
          for (i = 0; i < cols[c].weight; i++) if (cols[c].data[i] == row) break;
          if (i < cols[c].weight) { alive[c] = 0; peeled = 1; break; }
        }
        break; /* Recount before another peel. */
      }
    }
    if (peeled) continue;
    if (live <= active + 64U) break;
    for (i = live - active - 64U; i != 0; i--) {
      unsigned long worst = count;
      for (c = 0; c < count; c++) if (alive[c] &&
          (worst == count || cols[c].weight > cols[worst].weight ||
           (cols[c].weight == cols[worst].weight && cols[c].orig > cols[worst].orig))) worst = c;
      CHECK(worst < count); alive[worst] = 0;
    }
  }
  free(counts);
  return alive;
}

static void matrix_reduction(void) {
  unsigned long c, i, rows = 9, count = 100, reduced_rows = rows, reduced_cols = count;
  la_col_t *original = (la_col_t *)check_allocate(count, sizeof(*original)), *copy;
  unsigned char *alive;
  uint64_t mask, *nullrows, *mapped;
  case_name = "singleton-trim-and-original-mapping";
  for (c = 0; c < count; c++) {
    original[c].orig = (uint32_t)c;
    original[c].weight = c < 3 ? (c == 2 ? 1U : 2U) : c % 11U == 0 ? 0U : 2U;
    original[c].data = (uint32_t *)check_allocate(original[c].weight, sizeof(uint32_t));
    if (c < 3) {
      original[c].data[0] = (uint32_t)c;
      if (c < 2) original[c].data[1] = (uint32_t)c + 1U;
    } else if (original[c].weight) {
      original[c].data[0] = 3U + (uint32_t)c % 4U;
      original[c].data[1] = 3U + ((uint32_t)c + 1U) % 4U;
    }
  }
  alive = matrix_reference_reduce(rows, count, original);
  copy = matrix_clone(original, count);
  la_reduce_matrix(&reduced_rows, &reduced_cols, copy, 0);
  CHECK(reduced_rows == rows && reduced_cols < count);
  for (c = i = 0; c < count; c++) if (alive[c]) i++;
  CHECK(i == reduced_cols && !alive[0] && !alive[1] && !alive[2]);
  for (c = 0; c < reduced_cols; c++) {
    uint32_t orig = copy[c].orig;
    CHECK(orig < count && alive[orig]); alive[orig] = 0;
    CHECK(copy[c].weight == original[orig].weight);
    CHECK(memcmp(copy[c].data, original[orig].data,
                 (size_t)copy[c].weight * sizeof(uint32_t)) == 0);
  }
  nullrows = la_dense_nullspace(rows, reduced_cols, copy, &mask);
  mapped = (uint64_t *)check_allocate(count, sizeof(uint64_t));
  CHECK(nullrows != NULL);
  for (c = 0; c < reduced_cols; c++) mapped[copy[c].orig] = nullrows[c];
  matrix_verify_dependencies(rows, count, 0, original, mapped, mask);
  for (c = reduced_cols; c < count; c++) CHECK(copy[c].data == NULL);
  free(alive); free(nullrows); free(mapped);
  matrix_free(copy, count); matrix_free(original, count);
}

static void matrix_from_relations(void) {
  siqs_ctx_t ctx;
  siqs_factor_array_t result;
  unsigned long rows, count, c, i;
  la_col_t *cols;
  siqs_factor_t odd[3] = {{0, 1}, {1, 3}, {2, 5}}, even[1] = {{1, 2}};
  uint64_t mask, *nullrows;
  case_name = "relation-parity-to-column-mapping";
  relation_context(&ctx, &result, 1);
  siqs_materialize_smooth_relation(&ctx, relation_raw(&ctx, 1, 1, odd, 3));
  siqs_materialize_smooth_relation(&ctx, relation_raw(&ctx, 1, 1, even, 1));
  siqs_materialize_smooth_relation(&ctx, relation_raw(&ctx, 1, 1, odd, 3));
  cols = siqs_build_matrix(&ctx, &rows, &count);
  CHECK(rows == 3 && count == 3);
  for (c = 0; c < count; c++) {
    CHECK(cols[c].orig == c && cols[c].weight == (c == 1 ? 0U : 3U));
    for (i = 0; i < cols[c].weight; i++) CHECK(cols[c].data[i] == i);
  }
  nullrows = la_dense_nullspace(rows, count, cols, &mask);
  CHECK(mask == UINT64_C(3)); /* rank 1, nullity 2 */
  matrix_verify_dependencies(rows, count, 0, cols, nullrows, mask);
  free(nullrows); matrix_free(cols, count); relation_finish(&ctx, &result);
}

/* These square relations have only trivial roots modulo 35.  Inspect the
 * Lanczos RNG to detect retries without changing either solver interface. */
static void matrix_complete_basis_retry(void) {
  const uint32_t q_values[] = {1, 2, 3, SIQS_MAX_A_PRIMES};
  const uint32_t counts[] = {32, 63, 64};
  uint32_t q, c, i;
  uint64_t seed = UINT64_C(0x19c3e74b62a85d0f);
  case_name = "complete-basis-retry";
  for (q = 0; q < sizeof(q_values) / sizeof(*q_values); q++) {
    for (c = 0; c < sizeof(counts) / sizeof(*counts); c++) {
      siqs_ctx_t ctx;
      siqs_factor_array_t result;
      uint32_t count = counts[c];
      relation_context(&ctx, &result, 1);
      ctx.params.q_count = q_values[q];
      ctx.la_rng.state = seed;
      for (i = 0; i < count; i++)
        (void)relation_full_power(&ctx, 1, 2U * (i + 1U));
      CHECK(!siqs_solve(&ctx));
      CHECK(result.count == 1);
      /* At 64 dependencies the dense result may be truncated: retain the
       * fallback. Below 64 it is complete, for every q. */
      CHECK((ctx.la_rng.state == seed) == (count < 64));
      if (count < 64) {
        /* Fresh information can split the input on the next solve. */
        mpz_set_ui(relation_full_power(&ctx, 2, 2)->y, 18);
        CHECK(siqs_solve(&ctx));
        CHECK(ctx.la_rng.state == seed && siqs_all_factors_prime(&result));
      }
      relation_finish(&ctx, &result);
    }
  }
  {
    siqs_ctx_t ctx;
    siqs_factor_array_t result;
    siqs_factor_t factors[3] = {{0, 1}, {1, UINT32_C(2147483649)}, {2, 1}};
    case_name = "skipped-basis-dependency-retry";
    relation_context(&ctx, &result, 1);
    ctx.params.q_count = 2;
    ctx.la_rng.state = seed;
    /* Each column has the same nonzero parity. Every dependency combines
     * at least two columns and overflows the factor-2 exponent sum. */
    for (i = 0; i < 32; i++)
      siqs_materialize_smooth_relation(&ctx,
          relation_raw(&ctx, 1, 1, factors, 3));
    CHECK(!siqs_solve(&ctx));
    CHECK(result.count == 1 && ctx.la_rng.state != seed);
    relation_finish(&ctx, &result);
  }
  puts("PASS matrix: q-independent retry guard, new relations, 64-vector and exponent-overflow fallbacks");
}

static void matrix_rng(void) {
  static const struct {
    uint64_t seed;
    uint64_t output[4];
  } vectors[] = {
    { UINT64_C(0), {
      UINT64_C(0xe220a8397b1dcdaf), UINT64_C(0x6e789e6aa1b965f4),
      UINT64_C(0x06c45d188009454f), UINT64_C(0xf88bb8a8724c81ec) } },
    { UINT64_C(0x83d2e5b79a4c610f), {
      UINT64_C(0xbfb8539d14b5da28), UINT64_C(0xa44562599cc2f0c2),
      UINT64_C(0x8842d535ffbed2c4), UINT64_C(0xd644e10e3fd85c53) } },
    { UINT64_MAX, {
      UINT64_C(0xe4d971771b652c20), UINT64_C(0xe99ff867dbf682c9),
      UINT64_C(0x382ff84cb27281e9), UINT64_C(0x6d1db36ccba982d2) } }
  };
  const uint64_t increment = UINT64_C(0x9e3779b97f4a7c15);
  unsigned int i, j;
  uint64_t state;
  nla_matrix_t matrix;
  la_col_t *cols;

  case_name = "splitmix64-known-answers-and-wraparound";
  for (i = 0; i < sizeof(vectors) / sizeof(vectors[0]); i++) {
    state = vectors[i].seed;
    for (j = 0; j < 4; j++) {
      CHECK(nla_rand64(&state) == vectors[i].output[j]);
      CHECK(state == vectors[i].seed + (uint64_t)(j + 1U) * increment);
    }
  }
  state = UINT64_C(0x61c8864680b583eb);
  CHECK(nla_rand64(&state) == 0 && state == 0);
  CHECK(nla_rand64(&state) == vectors[0].output[0]);

  case_name = "splitmix64-state-continues-across-solver-attempts";
  cols = matrix_fixture(101, 165, 0);
  nla_matrix_init(&matrix, 101, 0, 165, cols, NLA_POST_ROWS, 1U, 0);
  for (i = 0; i < sizeof(vectors) / sizeof(vectors[0]); i++) {
    state = vectors[i].seed;
    for (j = 0; j < 2; j++) {
      uint64_t mask, *deps = nla_block_lanczos_once(&matrix, &state, &mask, 0, NULL);
      CHECK(state == vectors[i].seed +
            (uint64_t)(j + 1U) * (uint64_t)NLA_VWORDS * matrix.ncols * increment);
      if (deps != NULL)
        matrix_verify_dependencies(101, 165, 0, cols, deps, mask);
      free(deps);
    }
  }
  nla_matrix_clear(&matrix);
  matrix_free(cols, 165);
  puts("PASS matrix: SplitMix64 known answers, zero/wrapping seeds, and state across retries");
}

static void matrix_solver_case(unsigned long rows, unsigned long count,
                                unsigned long dense) {
  la_col_t *cols = matrix_fixture(rows, count, dense);
  uint64_t *nullrows, mask;
  unsigned int wide;
  case_name = "solver-dependencies-in-original-matrix";
  if (detailed) printf("  solve %lu x %lu, dense=%lu\n", rows, count, dense);
  if (dense == 0 && count <= 1537) {
    nullrows = la_dense_nullspace(rows, count, cols, &mask);
    matrix_verify_dependencies(rows, count, dense, cols, nullrows, mask);
    free(nullrows);
  }
  for (wide = 0; wide < 2; wide++) {
    nullrows = wide ? la_block_lanczos_wide(rows, dense, count, cols,
                                          UINT64_C(0x83d2e5b79a4c610f), &mask, 0)
                   : la_block_lanczos(rows, dense, count, cols,
                                     UINT64_C(0x83d2e5b79a4c610f), &mask, 0);
    matrix_verify_dependencies(rows, count, dense, cols, nullrows, mask);
#ifdef PSIQS
    {
      uint32_t threads;
      for (threads = 2; threads <= 4; threads++) {
        uint64_t threaded_mask, *threaded = la_block_lanczos_threaded(
            rows, dense, count, cols, UINT64_C(0x83d2e5b79a4c610f),
            &threaded_mask, wide, 0, threads);
        matrix_verify_dependencies(rows, count, dense, cols, threaded, threaded_mask);
        CHECK(threaded_mask == mask);
        CHECK(memcmp(threaded, nullrows, (size_t)count * sizeof(uint64_t)) == 0);
        free(threaded);
      }
    }
#endif
    free(nullrows);
  }
  matrix_free(cols, count);
}

static void matrix_degenerate(void) {
  la_col_t cols[3];
  uint32_t row = 0;
  uint64_t mask = UINT64_MAX, *nullrows;
  case_name = "zero-rank-and-no-kernel";
  memset(cols, 0, sizeof(cols));
  nullrows = la_dense_nullspace(0, 0, cols, &mask);
  CHECK(nullrows == NULL && mask == 0);
  nullrows = la_block_lanczos(0, 0, 0, cols, 0, &mask, 0);
  CHECK(nullrows == NULL && mask == 0);
  nullrows = la_dense_nullspace(0, 3, cols, &mask);
  CHECK(mask == UINT64_C(7));
  matrix_verify_dependencies(0, 3, 0, cols, nullrows, mask); free(nullrows);
  cols[0].weight = 1; cols[0].data = &row;
  nullrows = la_dense_nullspace(1, 1, cols, &mask);
  CHECK(nullrows == NULL && mask == 0);
  nullrows = la_block_lanczos(1, 0, 1, cols, 0, &mask, 0);
  CHECK(nullrows == NULL && mask == 0);
  cols[0].weight = 0; cols[0].data = NULL;
  nullrows = la_block_lanczos(0, 0, 3, cols, 0, &mask, 0);
  CHECK(mask == UINT64_C(7));
  matrix_verify_dependencies(0, 3, 0, cols, nullrows, mask); free(nullrows);

  /* Uncompacted sparse matrix (active < NLA_PACK_MIN_ROWS with nrows, ncols > active):
   * rank_bound must use active_rows - post_rows, not uncompacted iteration_rows. */
  {
    const unsigned long nrows = 2000UL, active = 129UL, ncols = 300UL;
    la_col_t *ucols = (la_col_t *)check_allocate(ncols, sizeof(*ucols));
    la_lanczos_stats_t stats;
    unsigned long c, k;
    case_name = "uncompacted-active-rank-bound";
    for (c = 0; c < ncols; c++) {
      uint32_t buf[6], w = 0, r;
      buf[w++] = (uint32_t)((c % active) * 15UL);
      for (k = 0; k < 5UL; k++) {
        uint32_t cand = (uint32_t)((matrix_random() % active) * 15UL);
        int dup = 0;
        for (r = 0; r < w; r++) if (buf[r] == cand) { dup = 1; break; }
        if (!dup) buf[w++] = cand;
      }
      ucols[c].orig = (uint32_t)c;
      ucols[c].weight = w;
      ucols[c].data = (uint32_t *)check_allocate(w, sizeof(uint32_t));
      memcpy(ucols[c].data, buf, (size_t)w * sizeof(uint32_t));
    }
    nullrows = la_block_lanczos_report(nrows, 0, ncols, ucols,
                                       UINT64_C(0x13579bdf2468ace0), &mask,
                                       0, 0, 1U, &stats);
    matrix_verify_dependencies(nrows, ncols, 0, ucols, nullrows, mask);
    CHECK(stats.attempts == 1U);
    free(nullrows);
    matrix_free(ucols, ncols);
  }

  /* Tall matrix (ncols < active_rows) with dependent columns in the kernel. */
  {
    const unsigned long nrows = 200UL, ncols = 140UL, basis_cols = 120UL;
    la_col_t *tcols = (la_col_t *)check_allocate(ncols, sizeof(*tcols));
    unsigned long c, k;
    case_name = "tall-matrix-dependent-columns";
    for (c = 0; c < basis_cols; c++) {
      uint32_t buf[8], w = 0, r;
      buf[w++] = (uint32_t)c;
      if (c < nrows - basis_cols)
        buf[w++] = (uint32_t)(basis_cols + c);
      for (k = 0; k < 5UL; k++) {
        uint32_t cand = (uint32_t)(matrix_random() % nrows);
        int dup = 0;
        for (r = 0; r < w; r++) if (buf[r] == cand) { dup = 1; break; }
        if (!dup) buf[w++] = cand;
      }
      tcols[c].orig = (uint32_t)c;
      tcols[c].weight = w;
      tcols[c].data = (uint32_t *)check_allocate(w, sizeof(uint32_t));
      memcpy(tcols[c].data, buf, (size_t)w * sizeof(uint32_t));
    }
    for (c = basis_cols; c < ncols; c++) {
      unsigned long src = c - basis_cols;
      tcols[c].orig = (uint32_t)c;
      tcols[c].weight = tcols[src].weight;
      tcols[c].data = (uint32_t *)check_allocate(tcols[c].weight, sizeof(uint32_t));
      memcpy(tcols[c].data, tcols[src].data, tcols[c].weight * sizeof(uint32_t));
    }
    nullrows = la_block_lanczos(nrows, 0, ncols, tcols,
                                UINT64_C(0x2468ace013579bdf), &mask, 0);
    matrix_verify_dependencies(nrows, ncols, 0, tcols, nullrows, mask);
    free(nullrows);
    matrix_free(tcols, ncols);
  }
}

/* Thin matrices exercise real wide indices without allocating an FB-sized
 * square matrix or running the solver.  Column IDs above UINT16_MAX must
 * survive the original-column fallback, including the threaded kernels. */
static void matrix_index_limits(void) {
  const unsigned long columns = 65538UL, rows = 1024UL;
  const uint32_t first_tail = 1021U;
  uint32_t prefix[1021], tail[3] = {1021U, 1022U, 1023U};
  la_col_t *cols = (la_col_t *)check_allocate(columns, sizeof(*cols));
  nla_vec_t *input = (nla_vec_t *)check_allocate(columns, sizeof(*input));
  nla_vec_t *output = (nla_vec_t *)check_allocate(columns, sizeof(*output));
  nla_vec_t *scratch = (nla_vec_t *)check_allocate(rows, sizeof(*scratch));
  nla_vec_t *table;
  nla_matrix_t matrix;
  unsigned long i;
  case_name = "wide-column-and-22-bit-row-indices";
  for (i = 0; i < first_tail; i++) prefix[i] = (uint32_t)i;
  cols[0].data = prefix; cols[0].weight = first_tail; input[0] = matrix_vec_u64(8U);
  for (i = 0; i < 3UL; i++) {
    unsigned long column = 65535UL + i;
    cols[column].orig = (uint32_t)column;
    cols[column].weight = 1; cols[column].data = tail + i;
    input[column] = matrix_vec_u64(UINT64_C(1) << i);
  }
  nla_matrix_init(&matrix, rows, 0, columns, cols, 48, 1U, 0);
  table = (nla_vec_t *)check_allocate(
      matrix_table_slabs(matrix.dense_slabs) * (8U * 256U),
      sizeof(*table));
  CHECK(matrix.active_rows == rows && !matrix.packed);
  CHECK(matrix.row_columns == NULL && matrix.post_rows == 48U);
  CHECK(matrix.packed_dense_rows == NLA_PACKED_DENSE_ROWS);
  CHECK(matrix.sparse_rows == rows - 48UL - NLA_PACKED_DENSE_ROWS);
  CHECK(matrix.post_bits[0] == ((UINT64_C(1) << 48) - 1U));
  CHECK(matrix.dense_bits[0] == UINT64_MAX);
  for (i = 0; i < 3UL; i++) {
    CHECK(matrix.post_bits[65535UL + i] == 0);
    CHECK(matrix.dense_bits[65535UL + i] == 0);
  }
  nla_matrix_mul(&matrix, input, scratch, table);
  for (i = 0; i < matrix.iteration_rows; i++)
    CHECK(matrix_vec_eq(scratch[i],
                        matrix_vec_u64(i < first_tail - 48U ? 8U
                           : UINT64_C(1) << (i - (first_tail - 48U)))));
  nla_matrix_mul_transpose(&matrix, scratch, output, table);
  CHECK(memcmp(input, output, columns * sizeof(*output)) == 0);
  nla_matrix_mul_symmetric(&matrix, input, output, scratch, table);
  CHECK(memcmp(input, output, columns * sizeof(*output)) == 0);
#ifdef PSIQS
  matrix.pool = nla_pool_create(&matrix, 3U);
  CHECK(matrix.pool != NULL && matrix.pool->nthreads == 3U);
  nla_matrix_mul_symmetric(&matrix, input, output, scratch, table);
  CHECK(memcmp(input, output, columns * sizeof(*output)) == 0);
  nla_pool_destroy(matrix.pool); matrix.pool = NULL;
#endif
  nla_matrix_clear(&matrix);
  free(cols); free(input); free(output); free(scratch);
  {
    const unsigned long maximum_rows =
        (unsigned long)SIQS_PACKED_FACTOR_ROW_MASK + 1UL;
    uint32_t indices[3] = {0U, 65536U, SIQS_PACKED_FACTOR_ROW_MASK};
    la_col_t thin[3];
    nla_vec_t values[3], actual[3];
    values[0] = matrix_vec_u64(1U);
    values[1] = matrix_vec_u64(2U);
    values[2] = matrix_vec_u64(4U);
    memset(thin, 0, sizeof(thin));
    scratch = (nla_vec_t *)check_allocate(maximum_rows, sizeof(*scratch));
    for (i = 0; i < 3UL; i++) {
      thin[i].orig = (uint32_t)i;
      thin[i].weight = 1; thin[i].data = indices + i;
    }
    nla_matrix_init(&matrix, maximum_rows, 0, 3UL, thin, 48, 1U, 0);
    CHECK(matrix.input_rows == maximum_rows && matrix.active_rows == 3UL);
    CHECK(!matrix.packed && matrix.iteration_rows == maximum_rows);
    nla_matrix_mul(&matrix, values, scratch, table);
    for (i = 0; i < maximum_rows; i++)
      CHECK(matrix_vec_eq(scratch[i],
                          i == indices[0] ? values[0]
                          : i == indices[1] ? values[1]
                          : i == indices[2] ? values[2] : nla_vec_zero()));
    nla_matrix_mul_transpose(&matrix, scratch, actual, table);
    CHECK(memcmp(values, actual, sizeof(actual)) == 0);
    nla_matrix_mul_symmetric(&matrix, values, actual, scratch, table);
    CHECK(memcmp(values, actual, sizeof(actual)) == 0);
    nla_matrix_clear(&matrix);
    free(scratch);
  }
  free(table);
  puts("PASS matrix: column IDs 65535/65536/65537 and highest 22-bit factor-base row");
}

static void matrix_final_batch(void) {
  siqs_ctx_t ctx;
  siqs_factor_array_t result;
  uint32_t i, j, rows, columns;
  const uint32_t count = 2048U;
  case_name = "exhausted-unready-sparse-batch";
  memset(&ctx, 0, sizeof(ctx));
  ctx.params.fb_size = count + count / 2U - 1U;
  ctx.params.max_large_primes = 2;
  ctx.full_count = count;
  ctx.full = (siqs_full_relation_t **)check_allocate(count, sizeof(*ctx.full));
  /* I+S+S^2 is nonsingular at size 2048 (not divisible by 3). Extra pair
   * rows leave a full-rank, underfull core with no singletons and no kernel.
   * Only parity is modeled: this fixture must never enter a solver. */
  for (i = 0; i < count; i++) {
    siqs_full_relation_t *r = (siqs_full_relation_t *)check_allocate(1, sizeof(*r));
    r->nfactors = 4;
    r->factors = (siqs_factor_t *)check_allocate(4, sizeof(*r->factors));
    r->factors[0].row = i;
    r->factors[1].row = (i + 1U) % count;
    r->factors[2].row = (i + 2U) % count;
    r->factors[3].row = count + i / 2U;
    for (j = 0; j < 4; j++) r->factors[j].exponent = 1;
    ctx.full[i] = r;
  }
  CHECK(!siqs_matrix_ready(&ctx, &rows, &columns));
  CHECK(rows == count + count / 2U && columns == count);
  siqs_solve_final_batch(&ctx);
  CHECK(ctx.matrix_last_count == 0 && ctx.la_rng.state == 0);
  /* If everything peels away, skip even construction of an empty matrix. */
  for (i = 0; i < count; i++) ctx.full[i]->nfactors = 1;
  siqs_solve_final_batch(&ctx);
  CHECK(ctx.matrix_last_count == 0 && ctx.la_rng.state == 0);
  for (i = 0; i < count; i++) {
    free(ctx.full[i]->factors);
    free(ctx.full[i]);
  }
  free(ctx.full);
  free(ctx.matrix_ready_incidence);

  case_name = "exhausted-dense-batch-still-salvaged";
  relation_context(&ctx, &result, 1);
  for (i = 0; i < 31; i++) (void)relation_full_power(&ctx, 1, 2);
  mpz_set_ui(relation_full_power(&ctx, 2, 2)->y, 18);
  ctx.use_bids = 1;
  siqs_solve_final_batch(&ctx);
  CHECK(ctx.matrix_last_count == 0 && result.count == 1);
  ctx.use_bids = 0;
  ctx.matrix_last_count = ctx.full_count;
  siqs_solve_final_batch(&ctx);
  CHECK(!ctx.factor_found && result.count == 1);
  ctx.matrix_last_count = 0;
  siqs_solve_final_batch(&ctx);
  CHECK(ctx.matrix_last_count == ctx.full_count && ctx.factor_found);
  CHECK(siqs_all_factors_prime(&result));
  relation_finish(&ctx, &result);
  puts("PASS matrix: exhausted sparse batch requires readiness; dense salvage, BIDS and unchanged-batch guards");
}

#ifdef PSIQS
static void matrix_threaded_dense_solver_case(unsigned long rows,
                                              unsigned long count,
                                              unsigned long dense) {
  la_col_t *cols = matrix_fixture(rows, count, dense);
  unsigned int wide;
  case_name = "pthread-post-and-dense-solver-parity";
  for (wide = 0; wide < 2; wide++) {
    unsigned int post = wide ? 0U : NLA_POST_ROWS;
    uint64_t serial_mask, *serial;
    uint32_t threads;
    serial = wide ? la_block_lanczos_wide(rows, dense, count, cols,
                                          UINT64_C(0x83d2e5b79a4c610f),
                                          &serial_mask, 0)
                  : la_block_lanczos(rows, dense, count, cols,
                                     UINT64_C(0x83d2e5b79a4c610f),
                                     &serial_mask, 0);
    matrix_verify_dependencies(rows, count, dense, cols, serial, serial_mask);
    for (threads = 2; threads <= 4; threads++) {
      nla_matrix_t matrix;
      uint64_t rng_state = UINT64_C(0x83d2e5b79a4c610f);
      uint64_t pool_mask = 0, *pool_deps = NULL;
      unsigned int attempt;
      nla_matrix_init(&matrix, rows, dense, count, cols, post, threads, 0);
      CHECK(!matrix.packed && matrix.dense_bits != NULL);
      CHECK(matrix.post_rows == post &&
            matrix.packed_dense_rows == NLA_PACKED_DENSE_ROWS);
      matrix.pool = nla_pool_create(&matrix, threads);
      CHECK(matrix.pool != NULL && matrix.pool->nthreads == threads);
      for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
        pool_deps = nla_block_lanczos_once(&matrix, &rng_state, &pool_mask, 0, NULL);
        if (pool_deps != NULL && pool_mask != 0)
          break;
        free(pool_deps);
        pool_deps = NULL;
      }
      nla_pool_destroy(matrix.pool);
      nla_matrix_clear(&matrix);
      matrix_verify_dependencies(rows, count, dense, cols, pool_deps, pool_mask);
      CHECK(pool_mask == serial_mask);
      CHECK(memcmp(pool_deps, serial, (size_t)count * sizeof(uint64_t)) == 0);
      free(pool_deps);
    }
    /* Exercise the gather-only CSR forward path explicitly as well. */
#if NLA_USE_CSR
    if ((uint64_t)(NLA_CSR_MAX_BYTES) == 0) {
      nla_matrix_t matrix;
      uint64_t rng_state = UINT64_C(0x83d2e5b79a4c610f);
      uint64_t pool_mask = 0, *pool_deps = NULL;
      unsigned int attempt;
      uint32_t t;
      nla_matrix_init(&matrix, rows, dense, count, cols, post, 8U, 0);
      matrix.pool = nla_pool_create(&matrix, 8U);
      CHECK(matrix.pool != NULL && matrix.pool->nthreads == 8U);
      if (!matrix.pool->has_csr) {
        CHECK(nla_pool_build_csr(matrix.pool, &matrix));
        for (t = 0; t < matrix.pool->nthreads; t++) {
          free(matrix.pool->workers[t].rows);
          matrix.pool->workers[t].rows = NULL;
        }
      }
      CHECK(matrix.pool->has_csr);
      for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
        pool_deps = nla_block_lanczos_once(&matrix, &rng_state, &pool_mask, 0, NULL);
        if (pool_deps != NULL && pool_mask != 0)
          break;
        free(pool_deps);
        pool_deps = NULL;
      }
      nla_pool_destroy(matrix.pool);
      nla_matrix_clear(&matrix);
      matrix_verify_dependencies(rows, count, dense, cols, pool_deps, pool_mask);
      CHECK(pool_mask == serial_mask);
      CHECK(memcmp(pool_deps, serial, (size_t)count * sizeof(uint64_t)) == 0);
      free(pool_deps);
    }
#endif
    free(serial);
  }
  matrix_free(cols, count);
}
#endif

/* Explicitly exercise dynamic multi-slab dense packing (>1 slab = >64 rows)
 * across serial unpacked, pthread scatter, and pthread CSR gather solves. */
static void matrix_multislab_dense_case(void) {
  const unsigned long rows = 1088UL;   /* >= NLA_PACK_MIN_ROWS (1024) */
  const unsigned long count = 24640UL; /* > NLA_PACK_MAX_COLS (18432), cap >= 3 at 8192/slab */
  const unsigned long dense_head = (unsigned long)NLA_POST_ROWS + 192UL;
  la_col_t *cols = (la_col_t *)check_allocate(count, sizeof(la_col_t));
  uint32_t *scratch = (uint32_t *)check_allocate(rows, sizeof(uint32_t));
  unsigned long c, r;
  uint64_t serial_mask = 0, *serial;
  unsigned int expected_slabs = 1U;
#if NLA_DENSE_MIN_OCC_DENOM > 0 && NLA_DENSE_COLS_PER_SLAB > 0
  {
    unsigned long cap = count / (unsigned long)NLA_DENSE_COLS_PER_SLAB;
    if (cap >= 2UL)
      expected_slabs = (cap < 3UL) ? (unsigned int)cap : 3U;
  }
#endif
  case_name = "multislab-dense-packing";
  for (c = 0; c < count; c++) {
    uint32_t w = 0;
    /* Rows 0..dense_head-1 (~25% occupancy) -> post rows + 3*64 = 192 packed dense rows. */
    for (r = 0; r < dense_head; r++)
      if ((matrix_random64() & 3U) == 0U)
        scratch[w++] = (uint32_t)r;
    /* Sparse tail rows dense_head..1087 (~1.5% occupancy + 1 coverage hit). */
    scratch[w++] = (uint32_t)(dense_head + (c % (rows - dense_head)));
    for (r = 0; r < 12UL; r++) {
      uint32_t sr = (uint32_t)(dense_head + (matrix_random64() % (rows - dense_head)));
      if (sr != (uint32_t)(dense_head + (c % (rows - dense_head)))) {
        uint32_t k, dup = 0;
        for (k = 0; k < w; k++)
          if (scratch[k] == sr) { dup = 1; break; }
        if (!dup) scratch[w++] = sr;
      }
    }
    cols[c].orig = (uint32_t)c;
    cols[c].weight = w;
    cols[c].data = (uint32_t *)check_allocate(w, sizeof(uint32_t));
    memcpy(cols[c].data, scratch, (size_t)w * sizeof(uint32_t));
  }
  free(scratch);
  {
    nla_matrix_t smat;
    nla_matrix_init(&smat, rows, 0, count, cols, NLA_POST_ROWS, 1U, 0);
    if (!smat.packed) {
      CHECK(smat.dense_bits != NULL);
      CHECK(smat.dense_slabs == expected_slabs);
      CHECK(smat.packed_dense_rows == expected_slabs * 64U);
      CHECK(smat.sparse_rows == rows - NLA_POST_ROWS - (unsigned long)smat.packed_dense_rows);
    }
    nla_matrix_clear(&smat);
  }
  serial = la_block_lanczos(rows, 0, count, cols,
                            UINT64_C(0x517cc1b727220a95), &serial_mask, 0);
  matrix_verify_dependencies(rows, count, 0, cols, serial, serial_mask);
#ifdef PSIQS
  {
    nla_matrix_t matrix;
    uint64_t rng_state = UINT64_C(0x517cc1b727220a95);
    uint64_t pool_mask = 0, *pool_deps = NULL;
    unsigned int attempt;
    nla_matrix_init(&matrix, rows, 0, count, cols, NLA_POST_ROWS, 4U, 0);
    CHECK(!matrix.packed && matrix.dense_bits != NULL);
    CHECK(matrix.dense_slabs == expected_slabs &&
          matrix.packed_dense_rows == expected_slabs * 64U);
    CHECK(matrix.sparse_rows == rows - NLA_POST_ROWS - (unsigned long)matrix.packed_dense_rows);
    matrix.pool = nla_pool_create(&matrix, 4U);
    CHECK(matrix.pool != NULL && matrix.pool->nthreads == 4U);
    CHECK((expected_slabs > 1U) ? (matrix.pool->dense_products != NULL)
                                : (matrix.pool->dense_products == NULL));
    for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
      pool_deps = nla_block_lanczos_once(&matrix, &rng_state, &pool_mask, 0, NULL);
      if (pool_deps != NULL && pool_mask != 0)
        break;
      free(pool_deps);
      pool_deps = NULL;
    }
    nla_pool_destroy(matrix.pool);
    nla_matrix_clear(&matrix);
    matrix_verify_dependencies(rows, count, 0, cols, pool_deps, pool_mask);
    CHECK(pool_mask == serial_mask);
    CHECK(memcmp(pool_deps, serial, (size_t)count * sizeof(uint64_t)) == 0);
    free(pool_deps);
  }
#if NLA_USE_CSR
  if ((uint64_t)(NLA_CSR_MAX_BYTES) == 0) {
    nla_matrix_t matrix;
    uint64_t rng_state = UINT64_C(0x517cc1b727220a95);
    uint64_t pool_mask = 0, *pool_deps = NULL;
    unsigned int attempt;
    uint32_t t;
    nla_matrix_init(&matrix, rows, 0, count, cols, NLA_POST_ROWS, 8U, 0);
    CHECK(matrix.dense_slabs == expected_slabs &&
          matrix.packed_dense_rows == expected_slabs * 64U);
    matrix.pool = nla_pool_create(&matrix, 8U);
    CHECK(matrix.pool != NULL && matrix.pool->nthreads == 8U);
    if (!matrix.pool->has_csr) {
      CHECK(nla_pool_build_csr(matrix.pool, &matrix));
      for (t = 0; t < matrix.pool->nthreads; t++) {
        free(matrix.pool->workers[t].rows);
        matrix.pool->workers[t].rows = NULL;
      }
    }
    CHECK(matrix.pool->has_csr);
    for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
      pool_deps = nla_block_lanczos_once(&matrix, &rng_state, &pool_mask, 0, NULL);
      if (pool_deps != NULL && pool_mask != 0)
        break;
      free(pool_deps);
      pool_deps = NULL;
    }
    nla_pool_destroy(matrix.pool);
    nla_matrix_clear(&matrix);
    matrix_verify_dependencies(rows, count, 0, cols, pool_deps, pool_mask);
    CHECK(pool_mask == serial_mask);
    CHECK(memcmp(pool_deps, serial, (size_t)count * sizeof(uint64_t)) == 0);
    free(pool_deps);
  }
#endif
#endif
#if NLA_USE_METAL
  /* Exercise Metal on multi-slab dense_bits (dense_slabs > 1), owned_cols
   * upload path (csc_rows == NULL), and srows <= 65536 (empty u32 tail). */
  {
    nla_matrix_t matrix;
    nla_metal_ctx_t mctx;
    nla_matrix_init(&matrix, rows, 0, count, cols, NLA_POST_ROWS, 2U, 0);
    CHECK(!matrix.packed && matrix.dense_slabs == expected_slabs &&
          matrix.csc_rows == NULL && matrix.sparse_rows <= 65536UL);
    if (nla_metal_init_device(&mctx, 0)) {
      int hw_err = 0;
      uint64_t m_rng = UINT64_C(0x517cc1b727220a95), m_mask = 0;
      uint64_t *m_deps = NULL;
      unsigned int attempt;
      CHECK(nla_metal_upload_matrix(&mctx, &matrix, 0));
      for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
        m_deps = nla_metal_lanczos_once(&matrix, &mctx, &m_rng, &m_mask, 0, NULL, &hw_err);
        CHECK(!hw_err);
        if (m_deps != NULL && m_mask != 0)
          break;
        free(m_deps);
        m_deps = NULL;
      }
      matrix_verify_dependencies(rows, count, 0, cols, m_deps, m_mask);
      CHECK(m_mask == serial_mask);
      CHECK(memcmp(m_deps, serial, (size_t)count * sizeof(uint64_t)) == 0);
      free(m_deps);
      nla_metal_ctx_destroy(&mctx);
    }
    nla_matrix_clear(&matrix);
  }
#endif
  free(serial);
  matrix_free(cols, count);
}

/* Explicitly exercise u16 slab CSC and hybrid u16/u32 CSR across serial,
 * pthread scatter, and pthread hybrid CSR gather kernels. */
static void matrix_u16_slab_case(void) {
  const unsigned long rows = 70000UL;      /* > 65535 (2 slabs at 64-bit, 3 at 128-bit) */
  const unsigned long count = rows + 64UL; /* 70064 -> 2 or 3 col slabs */
  la_col_t *cols = (la_col_t *)check_allocate(count, sizeof(la_col_t));
  uint32_t *scratch = (uint32_t *)check_allocate(64U, sizeof(uint32_t));
  uint32_t *rcounts = (uint32_t *)check_allocate(rows, sizeof(uint32_t));
  uint32_t *rmap = (uint32_t *)check_allocate(rows, sizeof(uint32_t));
  nla_row_info_t *rinfo = (nla_row_info_t *)check_allocate(rows, sizeof(*rinfo));
  unsigned long active = 0, c, r;
  nla_vec_t *input = (nla_vec_t *)check_allocate(count, sizeof(nla_vec_t));
  nla_vec_t *ref_y, *ref_out, *got_y, *got_out, *table;
  nla_matrix_t matrix;

  case_name = "u16-slab-csc-and-hybrid-csr";
  for (c = 0; c < count; c++) {
    uint32_t w = 0, k;
    /* Top-128 highest-incidence head rows 0..127 -> post + dense slabs. */
    for (r = 0; r < 4U; r++)
      scratch[w++] = (uint32_t)((c * 7UL + r * 23UL) % 128UL);
    /* 1200 high-degree sparse rows 128..1327 (~16 entries/col -> deg ~930 -> u16 CSR + u16 CSC slab 0). */
    for (r = 0; r < 16U; r++)
      scratch[w++] = (uint32_t)(128UL + ((c * 13UL + r * 73UL) % 1200UL));
    /* Tail sparse rows 1328..rows-1 (~6 entries/col -> deg ~6 -> u32 CSR). */
    scratch[w++] = (uint32_t)(1328UL + (c % (rows - 1328UL)));
    for (r = 0; r < 5U; r++)
      scratch[w++] = (uint32_t)(1328UL + ((c * 17UL + r * 9973UL + 1U) % (rows - 1328UL)));
    /* Deduplicate scratch[0..w-1]. */
    for (r = 0; r < w; r++) {
      for (k = r + 1U; k < w; k++) {
        if (scratch[k] == scratch[r]) {
          scratch[k] = scratch[--w];
          k--;
        }
      }
    }
    cols[c].orig = (uint32_t)c;
    cols[c].weight = w;
    cols[c].data = (uint32_t *)check_allocate(w, sizeof(uint32_t));
    memcpy(cols[c].data, scratch, (size_t)w * sizeof(uint32_t));
    for (k = 0; k < w; k++) rcounts[scratch[k]]++;
    input[c] = matrix_random_vec();
  }
  free(scratch);

  for (r = 0; r < rows; r++) {
    if (rcounts[r] != 0) {
      rinfo[active].row = (uint32_t)r;
      rinfo[active].count = rcounts[r];
      active++;
    }
  }
  CHECK(active == rows);
  qsort(rinfo, (size_t)active, sizeof(*rinfo), nla_compare_rows);
  for (r = 0; r < active; r++) rmap[rinfo[r].row] = (uint32_t)r;
  free(rinfo);
  free(rcounts);

  nla_matrix_init(&matrix, rows, 0, count, cols, NLA_POST_ROWS, 1U, 0);
  CHECK(!matrix.packed && matrix.dense_bits != NULL);
#if NLA_USE_U16_SLABS && NLA_U16_CSC_SLAB_MIN_AVG >= 4U && NLA_U16_CSC_SLAB_MIN_AVG <= 16U
  CHECK(matrix.csc_rows != NULL && matrix.csc_nslabs == 1UL &&
        matrix.csc_u32_rows != NULL && matrix.csc_u32_nnz > 0);
  CHECK(matrix.owned_cols == NULL && matrix.owned_entries == NULL);
#elif NLA_USE_U16_SLABS && NLA_U16_CSC_SLAB_MIN_AVG == 0 && NLA_U16_SLAB_SIZE == 65535UL && NLA_U16_CSC_MIN_AVG <= 4U
  CHECK(matrix.csc_rows != NULL && matrix.csc_nslabs == 2UL && matrix.csc_u32_rows == NULL);
  CHECK(matrix.owned_cols == NULL && matrix.owned_entries == NULL);
#elif NLA_USE_U16_SLABS && NLA_U16_CSC_SLAB_MIN_AVG == 0 && NLA_U16_SLAB_SIZE == 32768UL && NLA_U16_CSC_MIN_AVG <= 2U
  CHECK(matrix.csc_rows != NULL && matrix.csc_nslabs == 3UL && matrix.csc_u32_rows == NULL);
  CHECK(matrix.owned_cols == NULL && matrix.owned_entries == NULL);
#elif !NLA_USE_U16_SLABS
  CHECK(matrix.csc_rows == NULL && matrix.owned_cols != NULL);
#endif
  ref_y = (nla_vec_t *)check_allocate(matrix.iteration_rows, sizeof(nla_vec_t));
  got_y = (nla_vec_t *)check_allocate(matrix.iteration_rows, sizeof(nla_vec_t));
  ref_out = (nla_vec_t *)check_allocate(count, sizeof(nla_vec_t));
  got_out = (nla_vec_t *)check_allocate(count, sizeof(nla_vec_t));
  table = (nla_vec_t *)check_allocate(
      matrix_table_slabs(matrix.dense_slabs) * (8U * 256U),
      sizeof(nla_vec_t));

  /* Reference B_iter * input and B_iter^T * ref_y directly from original cols. */
  for (c = 0; c < count; c++) {
    uint32_t k;
    for (k = 0; k < cols[c].weight; k++) {
      uint32_t mapped = rmap[cols[c].data[k]];
      if (mapped >= matrix.post_rows)
        ref_y[mapped - matrix.post_rows] =
            nla_vec_xor(ref_y[mapped - matrix.post_rows], input[c]);
    }
  }
  for (c = 0; c < count; c++) {
    uint32_t k;
    nla_vec_t acc = nla_vec_zero();
    for (k = 0; k < cols[c].weight; k++) {
      uint32_t mapped = rmap[cols[c].data[k]];
      if (mapped >= matrix.post_rows)
        acc = nla_vec_xor(acc, ref_y[mapped - matrix.post_rows]);
    }
    ref_out[c] = acc;
  }

  /* Serial u16 slab CSC forward, transpose, and symmetric checks. */
  nla_matrix_mul(&matrix, input, got_y, table);
  CHECK(memcmp(got_y, ref_y, (size_t)matrix.iteration_rows * sizeof(nla_vec_t)) == 0);
  nla_matrix_mul_transpose(&matrix, ref_y, got_out, table);
  CHECK(memcmp(got_out, ref_out, (size_t)count * sizeof(nla_vec_t)) == 0);
  memset(got_out, 0, (size_t)count * sizeof(nla_vec_t));
  nla_matrix_mul_symmetric(&matrix, input, got_out, got_y, table);
  CHECK(memcmp(got_out, ref_out, (size_t)count * sizeof(nla_vec_t)) == 0);

#ifdef PSIQS
  /* Pthread 4T scatter on u16 slab CSC. */
  matrix.pool = nla_pool_create(&matrix, 4U);
  CHECK(matrix.pool != NULL && matrix.pool->nthreads == 4U);
#if !NLA_USE_CSR
  CHECK(!matrix.pool->has_csr);
#else
  if (4U < NLA_CSR_MIN_THREADS ||
      (uint64_t)matrix.sparse_rows * 4U * sizeof(nla_vec_t) <
        (uint64_t)(NLA_CSR_MIN_ROW_BYTES))
    CHECK(!matrix.pool->has_csr);
#endif
  memset(got_out, 0, (size_t)count * sizeof(nla_vec_t));
  nla_pool_mul_symmetric(matrix.pool, input, got_out, got_y, table);
  CHECK(memcmp(got_out, ref_out, (size_t)count * sizeof(nla_vec_t)) == 0);
  nla_pool_destroy(matrix.pool);
  matrix.pool = NULL;

#if NLA_USE_CSR
  if ((uint64_t)(NLA_CSR_MAX_BYTES) == 0) {
    uint32_t t;
    /* Pthread 8T hybrid u16/u32 CSR gather + u16 slab CSC transpose. */
    matrix.pool = nla_pool_create(&matrix, 8U);
    CHECK(matrix.pool != NULL && matrix.pool->nthreads == 8U);
    if (!matrix.pool->has_csr) {
      CHECK(nla_pool_build_csr(matrix.pool, &matrix));
      for (t = 0; t < matrix.pool->nthreads; t++) {
        free(matrix.pool->workers[t].rows);
        matrix.pool->workers[t].rows = NULL;
      }
    }
    CHECK(matrix.pool->has_csr);
#if NLA_USE_U16_SLABS && (NLA_U16_SLAB_SIZE == 65535UL || NLA_U16_SLAB_SIZE == 32768UL)
    CHECK(matrix.pool->csr_nslabs == (NLA_U16_SLAB_SIZE == 65535UL ? 2UL : 3UL));
#if NLA_U16_CSR_MIN_SLAB_ENTRIES == 0
    CHECK(matrix.pool->csr_split_row == matrix.sparse_rows);
    CHECK(matrix.pool->csr_u16_cols != NULL && matrix.pool->csr_cols == NULL);
#elif NLA_U16_CSR_MIN_SLAB_ENTRIES == 16U
    CHECK(matrix.pool->csr_split_row > 0UL &&
          matrix.pool->csr_split_row < matrix.sparse_rows);
    CHECK(matrix.pool->csr_u16_cols != NULL && matrix.pool->csr_cols != NULL);
#endif
#endif
    memset(got_out, 0, (size_t)count * sizeof(nla_vec_t));
    nla_pool_mul_symmetric(matrix.pool, input, got_out, got_y, table);
    CHECK(memcmp(got_out, ref_out, (size_t)count * sizeof(nla_vec_t)) == 0);
    nla_pool_destroy(matrix.pool);
    matrix.pool = NULL;
  }
  /* Also exercise (owned_cols != NULL, split_row > 0): rows <= slab_size with
   * ncols > slab_size builds hybrid u16/u32 CSR directly from u32 owned_cols. */
  if ((uint64_t)(NLA_CSR_MAX_BYTES) == 0) {
    const unsigned long srows = 1200UL;
    const unsigned long scols = 66000UL;
    la_col_t *sc = (la_col_t *)check_allocate(scols, sizeof(la_col_t));
    nla_vec_t *sin = (nla_vec_t *)check_allocate(scols, sizeof(nla_vec_t));
    nla_vec_t *sref = (nla_vec_t *)check_allocate(scols, sizeof(nla_vec_t));
    nla_vec_t *sgot = (nla_vec_t *)check_allocate(scols, sizeof(nla_vec_t));
    nla_vec_t *sy, *stbl;
    nla_matrix_t sm;
    uint32_t t;
    for (c = 0; c < scols; c++) {
      uint32_t buf[10], w = 0, j, k;
      /* Dense head 0..127 + 200 high-deg rows 128..327 (deg ~660 -> u16 CSR)
       * + sparse tail 328..1199 (deg <= 16 -> u32 CSR). */
      buf[w++] = (uint32_t)(c % 128UL);
      buf[w++] = (uint32_t)((c * 5UL + 17UL) % 128UL);
      buf[w++] = (uint32_t)(128UL + (c % 200UL));
      buf[w++] = (uint32_t)(128UL + ((c * 11UL + 7UL) % 200UL));
      if ((c & 7UL) == 0)
        buf[w++] = (uint32_t)(328UL + ((c >> 3) % (srows - 328UL)));
      for (j = 0; j < w; j++)
        for (k = j + 1U; k < w; k++)
          if (buf[k] == buf[j]) { buf[k] = buf[--w]; k--; }
      sc[c].orig = (uint32_t)c;
      sc[c].weight = w;
      sc[c].data = (uint32_t *)check_allocate(w, sizeof(uint32_t));
      memcpy(sc[c].data, buf, (size_t)w * sizeof(uint32_t));
      sin[c] = matrix_random_vec();
    }
    nla_matrix_init(&sm, srows, 0, scols, sc, NLA_POST_ROWS, 8U, 0);
    CHECK(!sm.packed && sm.dense_bits != NULL && sm.owned_cols != NULL);
#if NLA_U16_SLAB_SIZE == 65535UL || NLA_U16_SLAB_SIZE == 32768UL
    CHECK(sm.csc_rows == NULL);
#endif
    sy = (nla_vec_t *)check_allocate(sm.iteration_rows, sizeof(nla_vec_t));
    stbl = (nla_vec_t *)check_allocate(
        matrix_table_slabs(sm.dense_slabs) * (8U * 256U),
        sizeof(nla_vec_t));
    nla_matrix_mul_symmetric(&sm, sin, sref, sy, stbl);
    sm.pool = nla_pool_create(&sm, 8U);
    CHECK(sm.pool != NULL && sm.pool->nthreads == 8U);
    if (!sm.pool->has_csr) {
      CHECK(nla_pool_build_csr(sm.pool, &sm));
      for (t = 0; t < sm.pool->nthreads; t++) {
        free(sm.pool->workers[t].rows);
        sm.pool->workers[t].rows = NULL;
      }
    }
    CHECK(sm.pool->has_csr);
#if NLA_USE_U16_SLABS && (NLA_U16_SLAB_SIZE == 65535UL || NLA_U16_SLAB_SIZE == 32768UL) && NLA_U16_CSR_MIN_SLAB_ENTRIES == 16U
    CHECK(sm.pool->csr_nslabs == (NLA_U16_SLAB_SIZE == 65535UL ? 2UL : 3UL));
    CHECK(sm.pool->csr_split_row > 0UL && sm.pool->csr_split_row < sm.sparse_rows);
    CHECK(sm.pool->csr_u16_cols != NULL && sm.pool->csr_cols != NULL);
#endif
    nla_pool_mul_symmetric(sm.pool, sin, sgot, sy, stbl);
    CHECK(memcmp(sgot, sref, (size_t)scols * sizeof(nla_vec_t)) == 0);
    nla_pool_destroy(sm.pool);
    nla_matrix_clear(&sm);
    free(stbl); free(sy); free(sgot); free(sref); free(sin);
    matrix_free(sc, scols);
  }
  /* Exercise u32_in_split == 1 (csr_split_row > csc_split_row) in
   * nla_pool_build_csr: slab 0 averages >= 16/col, first 256 rows of slab 1
   * exceed CSR degree cutoff (32) while slab 1 averages < 16/col. */
  if ((uint64_t)(NLA_CSR_MAX_BYTES) == 0) {
    const unsigned long head_rows = (unsigned long)(NLA_POST_ROWS + NLA_PACKED_DENSE_ROWS);
    const unsigned long u16_span = NLA_U16_SLAB_SIZE + 256UL;
    const unsigned long tail_rows = 1024UL;
    const unsigned long srows = head_rows + u16_span + tail_rows;
    const unsigned long scols = NLA_U16_SLAB_SIZE + 512UL;
    la_col_t *sc = (la_col_t *)check_allocate(scols, sizeof(la_col_t));
    nla_vec_t *sin = (nla_vec_t *)check_allocate(scols, sizeof(nla_vec_t));
    nla_vec_t *sref = (nla_vec_t *)check_allocate(scols, sizeof(nla_vec_t));
    nla_vec_t *sgot = (nla_vec_t *)check_allocate(scols, sizeof(nla_vec_t));
    nla_vec_t *sy, *stbl;
    nla_matrix_t sm;
    uint32_t t;
    for (c = 0; c < scols; c++) {
      uint32_t buf[40], w = 0, k;
      buf[w++] = (uint32_t)(c % head_rows);
      for (k = 0; k < 36U; k++)
        buf[w++] = (uint32_t)(head_rows + ((c + (unsigned long)k * 919UL) % u16_span));
      if (c < 2UL * tail_rows)
        buf[w++] = (uint32_t)(head_rows + u16_span + (c % tail_rows));
      sc[c].orig = (uint32_t)c;
      sc[c].weight = w;
      sc[c].data = (uint32_t *)check_allocate(w, sizeof(uint32_t));
      memcpy(sc[c].data, buf, (size_t)w * sizeof(uint32_t));
      sin[c] = matrix_random_vec();
    }
    nla_matrix_init(&sm, srows, 0, scols, sc, NLA_POST_ROWS, 4U, 0);
    CHECK(!sm.packed && sm.dense_bits != NULL);
#if NLA_USE_U16_SLABS && NLA_U16_CSC_SLAB_MIN_AVG >= 4U && NLA_U16_CSC_SLAB_MIN_AVG <= 16U
    CHECK(sm.csc_rows != NULL && sm.csc_nslabs == 1UL && sm.csc_u32_rows != NULL);
#endif
    sy = (nla_vec_t *)check_allocate(sm.iteration_rows, sizeof(nla_vec_t));
    stbl = (nla_vec_t *)check_allocate(
        matrix_table_slabs(sm.dense_slabs) * (8U * 256U),
        sizeof(nla_vec_t));
    nla_matrix_mul_symmetric(&sm, sin, sref, sy, stbl);
    sm.pool = nla_pool_create(&sm, 4U);
    CHECK(sm.pool != NULL && sm.pool->nthreads == 4U);
    if (!sm.pool->has_csr) {
      CHECK(nla_pool_build_csr(sm.pool, &sm));
      for (t = 0; t < sm.pool->nthreads; t++) {
        free(sm.pool->workers[t].rows);
        sm.pool->workers[t].rows = NULL;
      }
    }
    CHECK(sm.pool->has_csr);
#if NLA_USE_U16_SLABS && NLA_U16_CSC_SLAB_MIN_AVG >= 4U && NLA_U16_CSC_SLAB_MIN_AVG <= 16U && NLA_U16_CSR_MIN_SLAB_ENTRIES == 16U
    CHECK(sm.pool->csr_split_row > sm.csc_split_row &&
          sm.pool->csr_split_row < sm.sparse_rows);
#endif
    nla_pool_mul_symmetric(sm.pool, sin, sgot, sy, stbl);
    CHECK(memcmp(sgot, sref, (size_t)scols * sizeof(nla_vec_t)) == 0);
    nla_pool_destroy(sm.pool);
    nla_matrix_clear(&sm);
    free(stbl); free(sy); free(sgot); free(sref); free(sin);
    matrix_free(sc, scols);
  }
  /* Exercise all-u16 CSC (csc_nslabs == 2, csc_u32_rows == NULL) and
   * rs_max == 0 < csc_nslabs in nla_pool_build_csr under default macros. */
  if ((uint64_t)(NLA_CSR_MAX_BYTES) == 0) {
    const unsigned long head_rows = (unsigned long)(NLA_POST_ROWS + NLA_PACKED_DENSE_ROWS);
    const unsigned long slab1_rows = 2176UL;
    const unsigned long sparse_span = NLA_U16_SLAB_SIZE + slab1_rows;
    const unsigned long srows = head_rows + sparse_span;
    const unsigned long scols = 2176UL; /* 17 * 128 <= NLA_U16_SLAB_SIZE */
    const unsigned long max_w = 2UL + (sparse_span + 127UL) / 128UL;
    la_col_t *sc = (la_col_t *)check_allocate(scols, sizeof(la_col_t));
    uint32_t *buf = (uint32_t *)check_allocate(max_w, sizeof(uint32_t));
    nla_vec_t *sin = (nla_vec_t *)check_allocate(scols, sizeof(nla_vec_t));
    nla_vec_t *sref = (nla_vec_t *)check_allocate(scols, sizeof(nla_vec_t));
    nla_vec_t *sgot = (nla_vec_t *)check_allocate(scols, sizeof(nla_vec_t));
    nla_vec_t *sy, *stbl;
    nla_matrix_t sm;
    uint32_t t;
    for (c = 0; c < scols; c++) {
      uint32_t w = 0;
      unsigned long sr;
      buf[w++] = (uint32_t)(c % head_rows);
      buf[w++] = (uint32_t)((c + 1UL) % head_rows);
      for (sr = c & 127UL; sr < sparse_span; sr += 128UL)
        buf[w++] = (uint32_t)(head_rows + sr);
      sc[c].orig = (uint32_t)c;
      sc[c].weight = w;
      sc[c].data = (uint32_t *)check_allocate(w, sizeof(uint32_t));
      memcpy(sc[c].data, buf, (size_t)w * sizeof(uint32_t));
      sin[c] = matrix_random_vec();
    }
    free(buf);
    nla_matrix_init(&sm, srows, 0, scols, sc, NLA_POST_ROWS, 4U, 0);
    CHECK(!sm.packed && sm.dense_bits != NULL);
#if NLA_USE_U16_SLABS && NLA_U16_CSC_SLAB_MIN_AVG <= 16U
    CHECK(sm.csc_rows != NULL && sm.csc_nslabs == 2UL && sm.csc_u32_rows == NULL);
#endif
    sy = (nla_vec_t *)check_allocate(sm.iteration_rows, sizeof(nla_vec_t));
    stbl = (nla_vec_t *)check_allocate(
        matrix_table_slabs(sm.dense_slabs) * (8U * 256U),
        sizeof(nla_vec_t));
    nla_matrix_mul_symmetric(&sm, sin, sref, sy, stbl);
    sm.pool = nla_pool_create(&sm, 4U);
    CHECK(sm.pool != NULL && sm.pool->nthreads == 4U);
    if (!sm.pool->has_csr) {
      CHECK(nla_pool_build_csr(sm.pool, &sm));
      for (t = 0; t < sm.pool->nthreads; t++) {
        free(sm.pool->workers[t].rows);
        sm.pool->workers[t].rows = NULL;
      }
    }
    CHECK(sm.pool->has_csr && sm.pool->csr_split_row == 0UL);
    nla_pool_mul_symmetric(sm.pool, sin, sgot, sy, stbl);
    CHECK(memcmp(sgot, sref, (size_t)scols * sizeof(nla_vec_t)) == 0);
    nla_pool_destroy(sm.pool);
    nla_matrix_clear(&sm);
    free(stbl); free(sy); free(sgot); free(sref); free(sin);
    matrix_free(sc, scols);
  }
#endif
#endif

#if NLA_USE_METAL
  /* When a Metal GPU is available (non-sandboxed Apple Silicon), verify
   * bit-for-bit equality between the pure-C Metal backend and CPU solver. */
  if (!matrix.packed && matrix.dense_bits != NULL) {
    nla_metal_ctx_t mctx;
    if (nla_metal_init_device(&mctx, 0)) {
      int hw_err = 0;
      uint64_t m_rng = UINT64_C(0x1122334455667788), m_mask = 0;
      uint64_t c_rng = UINT64_C(0x1122334455667788), c_mask = 0;
      uint64_t *m_res = NULL, *c_res = NULL;
      CHECK(nla_metal_upload_matrix(&mctx, &matrix, 0));
      m_res = nla_metal_lanczos_once(&matrix, &mctx, &m_rng, &m_mask, 0, NULL, &hw_err);
      c_res = nla_block_lanczos_once(&matrix, &c_rng, &c_mask, 0, NULL);
      CHECK(!hw_err);
      CHECK(m_res != NULL && c_res != NULL && m_mask != 0 && m_mask == c_mask);
      CHECK(memcmp(m_res, c_res, (size_t)count * sizeof(uint64_t)) == 0);
      free(m_res);
      free(c_res);
      nla_metal_ctx_destroy(&mctx);
    }
  }
#endif

  nla_matrix_clear(&matrix);
  free(table); free(got_out); free(ref_out); free(got_y); free(ref_y);
  free(input); free(rmap);
  matrix_free(cols, count);
}

static void suite_matrix(void) {
#ifdef PSIQS
  matrix_thread_policy();
#endif
  matrix_rng();
  matrix_index_limits();
  matrix_from_relations();
  matrix_complete_basis_retry();
  matrix_final_batch();
  matrix_reduction();
  matrix_degenerate();
  CHECK(siqs_use_dense_solver(1536) && !siqs_use_dense_solver(1537));
  matrix_kernel_case(1023, 1087, 0, 48, 1U);
  matrix_kernel_case(1024, 1088, 0, 48, 1U);
  matrix_kernel_case(1100, 1164, 37, 0, 1U);
  matrix_kernel_case(1100, 1164, 37, 48, 1U);
  matrix_kernel_case(1024, 32768, 0, 48, 1U);
  matrix_kernel_case(1024, 32769, 37, 48, 1U);
#ifdef PSIQS
  matrix_kernel_case(1024, 8192, 37, NLA_POST_ROWS, 4U);
  matrix_kernel_case(1024, 8192, 160, NLA_POST_ROWS, 4U);
  matrix_kernel_case(1024, 8192, 37, 48, 4U);
  matrix_kernel_case(1024, 8192, 37, 0, 4U);
  matrix_threaded_dense_solver_case(1100, 1164, 37);
#endif
  matrix_multislab_dense_case();
  matrix_u16_slab_case();
  matrix_solver_case(101, 165, 0);
  matrix_solver_case(1023, 1087, 0);
  matrix_solver_case(1024, 1088, 0);
  matrix_solver_case(1100, 1164, 37);
  matrix_solver_case(1472, 1536, 0);
  matrix_solver_case(1473, 1537, 0);
  if (extended) {
    matrix_kernel_case(7, 32769, 0, 48, 1U);
    matrix_solver_case(129, 32769, 37);
    matrix_solver_case(2050, 2114, 0);
  }
#ifdef PSIQS
  puts("PASS matrix: serial/pthread kernels and fixed-seed solver results agree (2/3/4 threads)");
#else
  puts("PASS matrix: serial kernels/solvers (checker built without pthread support)");
#endif
  puts("PASS matrix: parity mapping, singleton/trim mapping, dense/packed boundaries, original-matrix dependencies");
  fflush(stdout);
}
