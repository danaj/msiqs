/*
 * GF(2) linear-algebra solvers for msiqs.
 *
 * The block-Lanczos algorithm is due to Peter Montgomery.
 * This is a new implementation that follows Montgomery's published algorithm,
 * with implementation choices also influenced by Papadopoulos's work in msieve.
 *
 * Initial random blocks use standard fixed-increment SplitMix64, with
 * a caller-owned seed and a local state carried across solver retries.
 *
 * MPU-specific work includes matrix storage and reduction, dense
 * elimination, dependency verification, and pthread parallel kernels.
 *
 * Copyright (c) 2026 Dana Jacobsen.  See LICENSE for redistribution terms.
 */

/*
 * Peter L. Montgomery, "A Block Lanczos Algorithm for Finding Dependencies
 * over GF(2)", EUROCRYPT '95, LNCS 921, pp. 106-120 (1995).
 * DOI: 10.1007/3-540-49264-X_9
 * Readable paper mirror:
 * https://scispace.com/pdf/a-block-lanczos-algorithm-for-finding-dependencies-over-gf-2-ezdu2qt0pp.pdf
 *
 * selector:    Section 8, Figure 1
 * recurrence:  Section 6, equations (18)-(19)
 * solution:    Section 7, equation (20)
 * candidates:  Section 7, final recovery discussion using Z and BZ
 *
 * In particular, Papadopoulos's msieve implementation influenced the
 * byte-indexed lookup-table approach in the multiplication kernels and
 * the handling of dense rows deferred until dependency recovery.
 */

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "lanczos.h"

#ifndef UINT32_MAX
#define UINT32_MAX ((uint32_t)-1)
#endif
#ifndef UINT64_MAX
#define UINT64_MAX ((uint64_t)-1)
#endif
#ifndef UINT64_C
#define UINT64_C(value) ((uint64_t)(value))
#endif

#define NLA_EXTRA_COLUMNS 64UL
#define NLA_MAX_ATTEMPTS 100U
#ifndef NLA_PROGRESS_SECONDS
#define NLA_PROGRESS_SECONDS 60.0
#endif

/* Measured serial defaults: unpacked columns generally win on x86, while
 * packing helps ARM through roughly 18K columns.  Match the sieve-block
 * architecture split, with a build override for other machines. */
#if !defined(_M_ARM64EC) && (defined(__i386__) || defined(__x86_64__) || \
                            defined(_M_IX86) || defined(_M_X64))
#define NLA_X86_DEFAULTS 1
#else
#define NLA_X86_DEFAULTS 0
#endif
#define NLA_PACK_MIN_ROWS 1024UL
#ifndef NLA_PACK_MAX_COLS
#if NLA_X86_DEFAULTS
#define NLA_PACK_MAX_COLS 0UL
#else
#define NLA_PACK_MAX_COLS 18432UL
#endif
#endif
#ifndef NLA_VBITS
#define NLA_VBITS 128U
#endif
#if NLA_VBITS != 64 && NLA_VBITS != 128
#error "NLA_VBITS must be 64 or 128"
#endif
#define NLA_VWORDS (NLA_VBITS / 64U)
#ifndef NLA_POST_ROWS
#if NLA_VBITS == 128
#define NLA_POST_ROWS 64U
#else
#define NLA_POST_ROWS 32U
#endif
#endif
#define NLA_PACKED_DENSE_ROWS 64U
/* Dynamic multi-slab dense packing beyond the initial 64 rows: pack each
 * additional 64-row slab whose average occupancy is >= 1/NLA_DENSE_MIN_OCC_DENOM
 * (~11.1% for 9), up to ncols / NLA_DENSE_COLS_PER_SLAB slabs (keeping
 * transpose lookup tables <= 4 * ncols bytes at any matrix size). */
#ifndef NLA_DENSE_MIN_OCC_DENOM
#define NLA_DENSE_MIN_OCC_DENOM 9U
#endif
#ifndef NLA_DENSE_COLS_PER_SLAB
#if NLA_VBITS == 128
#define NLA_DENSE_COLS_PER_SLAB 8192UL
#else
#define NLA_DENSE_COLS_PER_SLAB 4096UL
#endif
#endif
/* u16 slab CSC and hybrid u16/u32 CSR for large unpacked matrices:
 * halves sparse index bandwidth and keeps each vector slice (~512 KiB)
 * L2-resident (65535 rows for 64-bit vectors, 32768 for 128-bit vectors).
 * Set -DNLA_USE_U16_SLABS=0 to keep plain uint32_t storage. */
#ifndef NLA_USE_U16_SLABS
#define NLA_USE_U16_SLABS 1
#endif
#ifndef NLA_U16_SLAB_SIZE
#if NLA_VBITS == 128
#define NLA_U16_SLAB_SIZE 32768UL
#else
#define NLA_U16_SLAB_SIZE 65535UL
#endif
#endif
#if NLA_U16_SLAB_SIZE < 256 || NLA_U16_SLAB_SIZE > 65535
#error "NLA_U16_SLAB_SIZE must be between 256 and 65535"
#endif
#ifndef NLA_U16_CSC_MIN_AVG
#if NLA_U16_SLAB_SIZE <= 32768UL
#define NLA_U16_CSC_MIN_AVG 2U
#else
#define NLA_U16_CSC_MIN_AVG 4U
#endif
#endif
/* Hybrid u16-head / u32-tail CSC: keep leading u16 slabs whose average
 * entries/column is at least NLA_U16_CSC_SLAB_MIN_AVG; collapse sparser
 * trailing slabs into one flat uint32_t CSC pass so neither serial nor
 * parallel transpose scans many near-empty slabs.  Set to 0 for all-u16. */
#ifndef NLA_U16_CSC_SLAB_MIN_AVG
#define NLA_U16_CSC_SLAB_MIN_AVG 16U
#endif
/* 1D cache-striping for large u32 CSC/CSR tails: once the tail exceeds
 * NLA_U32_STRIPE_MIN_ELEMS, partition trailing rows (CSC) and columns (CSR)
 * into equal-width stripes of at most NLA_U32_STRIPE_ELEMS elements (capped
 * so each stripe averages at least NLA_U32_STRIPE_MIN_AVG entries per
 * column/row) so random vector gathers stay L2/L3-resident on multi-million-
 * row matrices.  Set NLA_U32_STRIPE_ELEMS=0 to disable striping. */
#ifndef NLA_U32_STRIPE_ELEMS
#define NLA_U32_STRIPE_ELEMS 524288UL
#endif
#ifndef NLA_U32_STRIPE_MIN_ELEMS
#define NLA_U32_STRIPE_MIN_ELEMS 1048576UL
#endif
#ifndef NLA_U32_STRIPE_MIN_AVG
#define NLA_U32_STRIPE_MIN_AVG 2U
#endif
/* Optional Apple Silicon Metal GPU acceleration (macOS arm64, VBITS=128).
 * Loads Metal at runtime via dlopen with zero extra linker flags or Xcode
 * dependencies, and falls back silently to CPU if unavailable.  Disable at
 * compile time with -DNLA_USE_METAL=0 or at runtime with
 * SIQS_LANCZOS_NO_METAL=1. */
#ifndef NLA_USE_METAL
#if defined(__APPLE__) && defined(__aarch64__) && NLA_VBITS == 128
#define NLA_USE_METAL 1
#else
#define NLA_USE_METAL 0
#endif
#endif
#if NLA_USE_METAL && NLA_VBITS != 128
#error "NLA_USE_METAL requires NLA_VBITS=128"
#endif
#ifndef NLA_METAL_MIN_COLS
#define NLA_METAL_MIN_COLS 49152UL
#endif
#ifndef NLA_METAL_MIN_COLS_PRO
#define NLA_METAL_MIN_COLS_PRO 98304UL
#endif
/* Optional Linux Vulkan Compute GPU acceleration (VBITS=128).
 * Compiled in by default on 64-bit little-endian Linux (glibc >= 2.34 or musl,
 * where dlopen needs no -ldl) with zero Vulkan headers or linker flags, and
 * opt-in at runtime via SIQS_LANCZOS_VULKAN=1 / SIQS_LANCZOS_GPU=1 (or --gpu
 * in bench-lanczos) so Linux systems with weak integrated GPUs stay on CPU by
 * default.  Falls back silently to CPU if unavailable.  Disable at compile
 * time with -DNLA_USE_VULKAN=0. */
#ifndef NLA_USE_VULKAN
#if defined(__linux__) && defined(__LP64__) && !defined(__ANDROID__) && \
    (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) && \
    NLA_VBITS == 128 && !NLA_USE_METAL && \
    (!defined(__GLIBC__) || __GLIBC__ > 2 || \
     (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
#define NLA_USE_VULKAN 1
#else
#define NLA_USE_VULKAN 0
#endif
#endif
#if NLA_USE_VULKAN && NLA_VBITS != 128
#error "NLA_USE_VULKAN requires NLA_VBITS=128"
#endif
#if NLA_USE_VULKAN && (!defined(__LP64__) || \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__))
#error "NLA_USE_VULKAN requires 64-bit LP64 little-endian"
#endif
#if NLA_USE_VULKAN && NLA_USE_METAL
#error "NLA_USE_VULKAN and NLA_USE_METAL cannot both be enabled"
#endif
#ifndef NLA_VULKAN_MIN_COLS
#define NLA_VULKAN_MIN_COLS 65536UL
#endif
#define NLA_DENSE_PANEL_BITS 8U
#if NLA_DENSE_PANEL_BITS < 2 || NLA_DENSE_PANEL_BITS > 8
#error "NLA_DENSE_PANEL_BITS must be between 2 and 8"
#endif
#define NLA_DENSE_PANEL_COMBINATIONS (1U << NLA_DENSE_PANEL_BITS)
#define NLA_BIT(i) (UINT64_C(1) << (i))

typedef struct {
  uint32_t row;
  uint32_t count;
} nla_row_info_t;

#ifdef PSIQS
typedef struct nla_pool_t nla_pool_t;
#endif

typedef struct {
  const la_col_t *cols;
  la_col_t *owned_cols;
  uint32_t *owned_entries;
  uint32_t *col_weights;
  unsigned long csc_nslabs;
  unsigned long csc_split_row;
  uint16_t *csc_counts;
  uint16_t *csc_rows;
  size_t *csc_slab_off;
  uint32_t *csc_u32_counts;
  uint32_t *csc_u32_rows;
  size_t *csc_u32_stripe_off;
  unsigned long csc_u32_nstripes;
  unsigned long csc_u32_stripe_w;
  size_t csc_u32_nnz;
  unsigned long input_rows;
  unsigned long input_dense_rows;
  unsigned long ncols;
  unsigned long active_rows;
  unsigned long iteration_rows;
  unsigned long image_rows;
  unsigned int post_rows;
  unsigned int packed_dense_rows;
  unsigned int dense_slabs;
  unsigned long sparse_rows;
  int packed;
  uint64_t *post_bits;
  uint64_t *dense_bits;
  size_t *row_offsets;
  uint16_t *row_columns;
#ifdef PSIQS
  nla_pool_t *pool;
#endif
} nla_matrix_t;

static size_t nla_array_bytes(size_t count, size_t item_size) {
  if (item_size != 0 && count > (size_t)-1 / item_size)
    croak("lanczos: allocation size overflow");
  return count * item_size;
}

static unsigned long nla_ceil_div(unsigned long value,
                                  unsigned long divisor) {
  return value / divisor + (value % divisor != 0);
}

static void *nla_malloc(size_t count, size_t item_size) {
  size_t bytes = nla_array_bytes(count, item_size);
  size_t alloc = bytes != 0 ? bytes : (item_size != 0 ? item_size : 1U);
  void *p = malloc(alloc);
  if (p == NULL)
    croak("lanczos: unable to allocate memory");
  return p;
}

static void *nla_calloc(size_t count, size_t item_size) {
  void *p;
  (void)nla_array_bytes(count, item_size);
  p = calloc(count != 0 ? count : 1, item_size);
  if (p == NULL)
    croak("lanczos: unable to allocate memory");
  return p;
}

static unsigned int nla_ctz64(uint64_t value) {
#if defined(__GNUC__) || defined(__clang__)
  return (unsigned int)__builtin_ctzll(value);
#else
  unsigned int bit = 0;
  while ((value & UINT64_C(1)) == 0) {
    value >>= 1;
    bit++;
  }
  return bit;
#endif
}

static uint64_t nla_low_mask(unsigned int bits) {
  return bits >= 64U ? UINT64_MAX : (NLA_BIT(bits) - UINT64_C(1));
}

/* Fixed-increment SplitMix64 with Stafford's Mix13 finalizer.
 * Unsigned wraparound is intentional; zero state and output are valid.
 * Reference: https://prng.di.unimi.it/splitmix64.c */
static uint64_t nla_rand64(uint64_t *state) {
  uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31);
}

#if NLA_VBITS == 64
typedef uint64_t nla_vec_t;

static INLINE nla_vec_t nla_vec_zero(void) { return UINT64_C(0); }
static INLINE nla_vec_t nla_vec_ones(void) { return UINT64_MAX; }
static INLINE nla_vec_t nla_vec_xor(nla_vec_t a, nla_vec_t b) { return a ^ b; }
static INLINE nla_vec_t nla_vec_and(nla_vec_t a, nla_vec_t b) { return a & b; }
static INLINE nla_vec_t nla_vec_or(nla_vec_t a, nla_vec_t b) { return a | b; }
static INLINE int nla_vec_is_zero(nla_vec_t a) { return a == UINT64_C(0); }
static INLINE int nla_vec_is_ones(nla_vec_t a) { return a == UINT64_MAX; }
static INLINE nla_vec_t nla_vec_bit(unsigned int bit) { return NLA_BIT(bit); }
static INLINE int nla_vec_test_bit(nla_vec_t a, unsigned int bit) {
  return (a & NLA_BIT(bit)) != UINT64_C(0);
}
static INLINE nla_vec_t nla_vec_set_bit(nla_vec_t a, unsigned int bit) {
  return a | NLA_BIT(bit);
}
static INLINE nla_vec_t nla_vec_flip_bit(nla_vec_t a, unsigned int bit) {
  return a ^ NLA_BIT(bit);
}
static INLINE nla_vec_t nla_vec_rand(uint64_t *state) {
  return nla_rand64(state);
}
#else
/* On Apple Silicon, 16-byte alignment keeps Apple Clang on scalar
 * ldp/eor/stp instead of slower NEON ldr q/eor.16b/str q in random-access
 * SpMV/binning loops (~34% faster on large 3LP matrices).  Scoped to
 * macOS arm64 where libmalloc guarantees 16-byte alignment for >=16 B
 * allocations, avoiding over-alignment hazards on other platforms. */
#if defined(__APPLE__) && defined(__aarch64__) && \
    (defined(__GNUC__) || defined(__clang__))
typedef struct __attribute__((__aligned__(16))) {
  uint64_t w[2];
} nla_vec_t;
#else
typedef struct {
  uint64_t w[2];
} nla_vec_t;
#endif

static INLINE nla_vec_t nla_vec_make(uint64_t w0, uint64_t w1) {
  nla_vec_t r;
  r.w[0] = w0;
  r.w[1] = w1;
  return r;
}
static INLINE nla_vec_t nla_vec_zero(void) {
  return nla_vec_make(UINT64_C(0), UINT64_C(0));
}
static INLINE nla_vec_t nla_vec_ones(void) {
  return nla_vec_make(UINT64_MAX, UINT64_MAX);
}
static INLINE nla_vec_t nla_vec_xor(nla_vec_t a, nla_vec_t b) {
  return nla_vec_make(a.w[0] ^ b.w[0], a.w[1] ^ b.w[1]);
}
static INLINE nla_vec_t nla_vec_and(nla_vec_t a, nla_vec_t b) {
  return nla_vec_make(a.w[0] & b.w[0], a.w[1] & b.w[1]);
}
static INLINE nla_vec_t nla_vec_or(nla_vec_t a, nla_vec_t b) {
  return nla_vec_make(a.w[0] | b.w[0], a.w[1] | b.w[1]);
}
static INLINE int nla_vec_is_zero(nla_vec_t a) {
  return (a.w[0] | a.w[1]) == UINT64_C(0);
}
static INLINE int nla_vec_is_ones(nla_vec_t a) {
  return (a.w[0] & a.w[1]) == UINT64_MAX;
}
static INLINE nla_vec_t nla_vec_bit(unsigned int bit) {
  return bit < 64U ? nla_vec_make(NLA_BIT(bit), UINT64_C(0))
                   : nla_vec_make(UINT64_C(0), NLA_BIT(bit - 64U));
}
static INLINE int nla_vec_test_bit(nla_vec_t a, unsigned int bit) {
  return (bit < 64U ? (a.w[0] & NLA_BIT(bit))
                    : (a.w[1] & NLA_BIT(bit - 64U))) != UINT64_C(0);
}
static INLINE nla_vec_t nla_vec_set_bit(nla_vec_t a, unsigned int bit) {
  if (bit < 64U) a.w[0] |= NLA_BIT(bit);
  else           a.w[1] |= NLA_BIT(bit - 64U);
  return a;
}
static INLINE nla_vec_t nla_vec_flip_bit(nla_vec_t a, unsigned int bit) {
  if (bit < 64U) a.w[0] ^= NLA_BIT(bit);
  else           a.w[1] ^= NLA_BIT(bit - 64U);
  return a;
}
static INLINE nla_vec_t nla_vec_rand(uint64_t *state) {
  uint64_t lo = nla_rand64(state);
  uint64_t hi = nla_rand64(state);
  return nla_vec_make(lo, hi);
}
#endif

static int nla_compare_columns(const void *a, const void *b) {
  const la_col_t *x = (const la_col_t *)a;
  const la_col_t *y = (const la_col_t *)b;
  if (x->weight < y->weight) return -1;
  if (x->weight > y->weight) return 1;
  if (x->orig < y->orig) return -1;
  if (x->orig > y->orig) return 1;
  return 0;
}

typedef struct {
  unsigned long nrows;
  unsigned long ncols;
  la_col_t *cols;
  uint32_t *counts;
  size_t *offsets;
  uint32_t *incidence;
  uint32_t *queue;
  uint32_t queue_head;
  uint32_t queue_tail;
  unsigned char *alive;
  uint32_t live_cols;
} nla_prune_t;

static void nla_prune_column(nla_prune_t *p, unsigned long column) {
  unsigned long i;
  la_col_t *c;
  if (!p->alive[column])
    return;
  p->alive[column] = 0;
  p->live_cols--;
  c = p->cols + column;
  for (i = 0; i < c->weight; i++) {
    unsigned long row = c->data[i];
    if (p->counts[row] == 0)
      croak("lanczos: inconsistent matrix row count");
    p->counts[row]--;
    if (p->counts[row] == 1) {
      if (p->queue_tail >= p->nrows)
        croak("lanczos: singleton queue overflow");
      p->queue[p->queue_tail++] = (uint32_t)row;
    }
  }
}

static void nla_prune_singletons(nla_prune_t *p) {
  while (p->queue_head < p->queue_tail) {
    uint32_t row = p->queue[p->queue_head++];
    size_t i;
    if (p->counts[row] != 1)
      continue;
    for (i = p->offsets[row]; i < p->offsets[row + 1]; i++) {
      uint32_t column = p->incidence[i];
      if (p->alive[column]) {
        nla_prune_column(p, column);
        break;
      }
    }
  }
}

/*
 * Peel singleton rows, then discard the heaviest excess columns until the
 * remaining 2-core has at most 64 more columns than active rows.  Row numbers
 * are intentionally left unchanged: SIQS debug checks still refer to factor-
 * base row numbers.  The solver builds its own compact row map later.
 */
void la_reduce_matrix(unsigned long *nrows, unsigned long *ncols,
                      la_col_t *cols, int verbose) {
  nla_prune_t p;
  unsigned long row, column, i;
  unsigned long live_rows;
  size_t entries = 0;
  size_t *next;

  if (verbose < 0)
    verbose = 0;
  if (*ncols == 0)
    return;
  if (*nrows > UINT32_MAX || *ncols > UINT32_MAX)
    croak("lanczos: matrix dimensions exceed internal index range");
  qsort(cols, (size_t)*ncols, sizeof(*cols), nla_compare_columns);

  memset(&p, 0, sizeof(p));
  p.nrows = *nrows;
  p.ncols = *ncols;
  p.cols = cols;
  p.live_cols = (uint32_t)*ncols;
  p.counts = (uint32_t *)nla_calloc((size_t)*nrows,
                                    sizeof(*p.counts));
  p.offsets = (size_t *)nla_calloc((size_t)*nrows + 1,
                                    sizeof(*p.offsets));
  p.queue = (uint32_t *)nla_malloc((size_t)*nrows,
                                   sizeof(*p.queue));
  p.alive = (unsigned char *)nla_malloc((size_t)*ncols,
                                        sizeof(*p.alive));
  memset(p.alive, 1, (size_t)*ncols);

  for (column = 0; column < *ncols; column++) {
    const la_col_t *c = cols + column;
    if ((size_t)c->weight > (size_t)-1 - entries)
      croak("lanczos: matrix weight overflow");
    entries += (size_t)c->weight;
    for (i = 0; i < c->weight; i++) {
      row = c->data[i];
      if (row >= *nrows)
        croak("lanczos: matrix row is out of range");
      p.counts[row]++;
    }
  }

  for (row = 0; row < *nrows; row++)
    p.offsets[row + 1] = p.offsets[row] + (size_t)p.counts[row];
  p.incidence = (uint32_t *)nla_malloc(entries, sizeof(*p.incidence));
  next = (size_t *)nla_malloc((size_t)*nrows, sizeof(*next));
  if (*nrows != 0)
    memcpy(next, p.offsets, (size_t)*nrows * sizeof(*next));
  for (column = 0; column < *ncols; column++) {
    const la_col_t *c = cols + column;
    for (i = 0; i < c->weight; i++) {
      row = c->data[i];
      p.incidence[next[row]++] = (uint32_t)column;
    }
  }
  free(next);

  for (row = 0; row < *nrows; row++)
    if (p.counts[row] == 1)
      p.queue[p.queue_tail++] = (uint32_t)row;

  for (;;) {
    unsigned long remove_count;
    nla_prune_singletons(&p);
    live_rows = 0;
    for (row = 0; row < *nrows; row++)
      if (p.counts[row] != 0)
        live_rows++;

    if (p.live_cols <= live_rows ||
        p.live_cols - live_rows <= NLA_EXTRA_COLUMNS)
      break;

    remove_count = p.live_cols - live_rows - NLA_EXTRA_COLUMNS;
    for (column = *ncols; column-- > 0 && remove_count != 0;) {
      if (p.alive[column]) {
        nla_prune_column(&p, column);
        remove_count--;
      }
    }
  }

  for (column = i = 0; column < *ncols; column++) {
    if (!p.alive[column]) {
      free(cols[column].data);
      cols[column].data = NULL;
      continue;
    }
    if (i != column) {
      cols[i] = cols[column];
      cols[column].data = NULL;
    }
    i++;
  }
  *ncols = i;

  if (verbose > 2) {
    printf("# siqs matrix reduced to %lu active rows x %lu columns\n",
           live_rows, *ncols);
    fflush(stdout);
  }

  free(p.alive);
  free(p.queue);
  free(p.incidence);
  free(p.offsets);
  free(p.counts);
}

static int nla_verify_sparse(unsigned long nrows, unsigned long ncols,
                             const la_col_t *cols,
                             const uint64_t *dependencies) {
  uint64_t *parity = (uint64_t *)calloc(nrows != 0 ? (size_t)nrows : 1,
                                        sizeof(*parity));
  unsigned long column, i;
  int valid = 1;
  if (parity == NULL)
    return 0;
  for (column = 0; column < ncols; column++) {
    uint64_t bits = dependencies[column];
    if (bits == 0)
      continue;
    for (i = 0; i < cols[column].weight; i++)
      parity[cols[column].data[i]] ^= bits;
  }
  for (i = 0; i < nrows; i++) {
    if (parity[i] != 0) {
      valid = 0;
      break;
    }
  }
  free(parity);
  return valid;
}

/*
 * Exact elimination for small matrices.  A row-major echelon form has two
 * useful properties here: elimination can start at the pivot word, and all
 * selected dependencies can be back-substituted together in uint64_t lanes.
 */
uint64_t *la_dense_nullspace(unsigned long nrows,
                             unsigned long ncols,
                             const la_col_t *cols,
                             uint64_t *mask) {
  unsigned char *row_used = NULL;
  unsigned long *row_map = NULL, *pivot_columns = NULL;
  uint64_t *matrix = NULL, *result = NULL, *back_tables = NULL;
  uint64_t *panel_table = NULL;
  unsigned long active_rows = 0, column_words;
  unsigned long rank = 0, column, row, word, other;
  unsigned int dependency_count = 0;
  size_t matrix_words;

  *mask = 0;
  if (ncols == 0)
    return NULL;

  if (nrows > (unsigned long)((size_t)-1 / sizeof(*row_used)) ||
      nrows > (unsigned long)((size_t)-1 / sizeof(*row_map)) ||
      ncols > (unsigned long)((size_t)-1 / sizeof(*pivot_columns)) ||
      ncols > (unsigned long)((size_t)-1 / sizeof(*result)))
    return NULL;
  row_used = (unsigned char *)calloc(nrows != 0 ? (size_t)nrows : 1,
                                     sizeof(*row_used));
  row_map = (unsigned long *)malloc(
      nrows != 0 ? (size_t)nrows * sizeof(*row_map) : 1);
  pivot_columns = (unsigned long *)malloc(
      ncols != 0 ? (size_t)ncols * sizeof(*pivot_columns) : 1);
  result = (uint64_t *)calloc(ncols != 0 ? (size_t)ncols : 1,
                              sizeof(*result));
  if (row_used == NULL || row_map == NULL ||
      pivot_columns == NULL || result == NULL)
    goto allocation_failure;

  for (column = 0; column < ncols; column++) {
    for (row = 0; row < cols[column].weight; row++) {
      unsigned long index = cols[column].data[row];
      if (index >= nrows)
        croak("lanczos: dense solver matrix row is out of range");
      row_used[index] = 1;
    }
  }
  for (row = 0; row < nrows; row++)
    if (row_used[row])
      row_map[row] = active_rows++;

  column_words = nla_ceil_div(ncols, 64UL);
  if (column_words != 0 &&
      (size_t)active_rows > (size_t)-1 / (size_t)column_words)
    goto allocation_failure;
  matrix_words = (size_t)active_rows * (size_t)column_words;
  if (matrix_words > (size_t)-1 / sizeof(*matrix))
    goto allocation_failure;
  matrix = (uint64_t *)calloc(matrix_words != 0 ? matrix_words : 1,
                              sizeof(*matrix));
  if (matrix == NULL)
    goto allocation_failure;
  if ((size_t)column_words >
      (size_t)-1 / NLA_DENSE_PANEL_COMBINATIONS / sizeof(*panel_table))
    goto allocation_failure;
  panel_table = (uint64_t *)calloc(
      (size_t)column_words * NLA_DENSE_PANEL_COMBINATIONS,
      sizeof(*panel_table));
  if (panel_table == NULL)
    goto allocation_failure;

  for (column = 0; column < ncols; column++)
    for (row = 0; row < cols[column].weight; row++) {
      unsigned long mapped = row_map[cols[column].data[row]];
      matrix[(size_t)mapped * column_words + (column >> 6)] ^=
          NLA_BIT(column & 63UL);
    }

  for (column = 0; column < ncols && rank < active_rows;) {
    uint64_t pivot_bits[NLA_DENSE_PANEL_BITS];
    unsigned int panel_count = 0;
    unsigned long panel_word = column >> 6;
    unsigned long word_end = (panel_word + 1U) << 6;
    unsigned int entry;

    if (word_end > ncols)
      word_end = ncols;
    for (; column < word_end && rank + panel_count < active_rows &&
           panel_count < NLA_DENSE_PANEL_BITS; column++) {
      unsigned long selected = active_rows;
      uint64_t pivot_bit = NLA_BIT(column & 63UL);
      for (row = rank + panel_count; row < active_rows; row++) {
        const uint64_t *candidate = matrix + (size_t)row * column_words;
        uint64_t reduced = candidate[panel_word];
        unsigned int pivot;
        for (pivot = 0; pivot < panel_count; pivot++)
          if (reduced & pivot_bits[pivot])
            reduced ^= matrix[(size_t)(rank + pivot) * column_words +
                              panel_word];
        if (reduced & pivot_bit) {
          selected = row;
          break;
        }
      }
      if (selected != active_rows) {
        uint64_t *pivot_row =
            matrix + (size_t)(rank + panel_count) * column_words;
        unsigned int pivot;
        if (selected != rank + panel_count) {
          uint64_t *selected_row =
              matrix + (size_t)selected * column_words;
          for (word = panel_word; word < column_words; word++) {
            uint64_t temporary = pivot_row[word];
            pivot_row[word] = selected_row[word];
            selected_row[word] = temporary;
          }
        }
        for (pivot = 0; pivot < panel_count; pivot++) {
          const uint64_t *earlier =
              matrix + (size_t)(rank + pivot) * column_words;
          if (pivot_row[panel_word] & pivot_bits[pivot])
            for (word = panel_word; word < column_words; word++)
              pivot_row[word] ^= earlier[word];
        }
        pivot_columns[rank + panel_count] = column;
        pivot_bits[panel_count++] = pivot_bit;
      }
    }
    if (panel_count == 0)
      continue;

    /* Make the small pivot block an identity.  The remaining rows can then
     * select a precomputed pivot-row combination directly from their bits. */
    for (entry = panel_count; entry-- > 0;) {
      const uint64_t *later =
          matrix + (size_t)(rank + entry) * column_words;
      unsigned int earlier;
      for (earlier = 0; earlier < entry; earlier++) {
        uint64_t *earlier_row =
            matrix + (size_t)(rank + earlier) * column_words;
        if (earlier_row[panel_word] & pivot_bits[entry])
          for (word = panel_word; word < column_words; word++)
            earlier_row[word] ^= later[word];
      }
    }

    for (entry = 1; entry < (1U << panel_count); entry++) {
      unsigned int pivot = nla_ctz64(entry);
      unsigned int previous = entry & (entry - 1U);
      const uint64_t *pivot_row =
          matrix + (size_t)(rank + pivot) * column_words;
      uint64_t *combination =
          panel_table + (size_t)entry * column_words;
      const uint64_t *previous_combination =
          panel_table + (size_t)previous * column_words;
      for (word = panel_word; word < column_words; word++)
        combination[word] = previous_combination[word] ^ pivot_row[word];
    }

    for (other = rank + panel_count; other < active_rows; other++) {
      uint64_t *candidate = matrix + (size_t)other * column_words;
      unsigned int selected = 0;
      for (entry = 0; entry < panel_count; entry++)
        if (candidate[panel_word] & pivot_bits[entry])
          selected |= 1U << entry;
      if (selected != 0) {
        const uint64_t *combination =
            panel_table + (size_t)selected * column_words;
        for (word = panel_word; word < column_words; word++)
          candidate[word] ^= combination[word];
      }
    }
    rank += panel_count;
  }

  for (column = 0, other = 0;
       column < ncols && dependency_count < 64U; column++) {
    if (other < rank && pivot_columns[other] == column) {
      other++;
      continue;
    }
    result[column] = NLA_BIT(dependency_count);
    dependency_count++;
  }

  /* Each row says pivot + later columns = 0.  Solve all selected free
   * variables together, from the last column toward the first.  Four-column
   * tables replace the many indexed result loads in the dense tail. */
  if (dependency_count != 0) {
    unsigned long group_count = nla_ceil_div(ncols, 4UL);
    if ((size_t)group_count > (size_t)-1 / 16U / sizeof(*back_tables))
      goto allocation_failure;
    back_tables = (uint64_t *)calloc((size_t)group_count * 16U,
                                     sizeof(*back_tables));
    if (back_tables == NULL)
      goto allocation_failure;

    for (column = ncols; column-- > 0;) {
      unsigned long group = column >> 2;
      unsigned long base = group << 2;
      if (rank != 0 && pivot_columns[rank - 1U] == column) {
        const uint64_t *pivot_row;
        uint64_t dependencies = 0;
        unsigned long limit = base + 4UL;
        unsigned long scan_group;
        rank--;
        if (limit > ncols)
          limit = ncols;
        pivot_row = matrix + (size_t)rank * column_words;
        for (other = column + 1U; other < limit; other++)
          if (pivot_row[other >> 6] & NLA_BIT(other & 63UL))
            dependencies ^= result[other];
        for (scan_group = group + 1U;
             scan_group < group_count; scan_group++) {
          unsigned long group_base = scan_group << 2;
          unsigned int nibble = (unsigned int)
              ((pivot_row[group_base >> 6] >> (group_base & 63UL)) & 0xfU);
          dependencies ^= back_tables[scan_group * 16UL + nibble];
        }
        result[column] = dependencies;
      }

      if ((column & 3UL) == 0) {
        uint64_t *one_table = back_tables + group * 16UL;
        unsigned int value;
        for (value = 1; value < 16U; value++) {
          unsigned int bit = nla_ctz64(value);
          unsigned long result_column = base + bit;
          one_table[value] = one_table[value & (value - 1U)];
          if (result_column < ncols)
            one_table[value] ^= result[result_column];
        }
      }
    }
  }

  free(back_tables);
  free(panel_table);
  free(matrix);
  free(pivot_columns);
  free(row_map);
  free(row_used);

  if (dependency_count == 0 ||
      !nla_verify_sparse(nrows, ncols, cols, result)) {
    free(result);
    return NULL;
  }
  *mask = nla_low_mask(dependency_count);
  return result;

allocation_failure:
  free(back_tables);
  free(panel_table);
  free(matrix);
  free(result);
  free(pivot_columns);
  free(row_map);
  free(row_used);
  return NULL;
}

static int nla_compare_rows(const void *a, const void *b) {
  const nla_row_info_t *x = (const nla_row_info_t *)a;
  const nla_row_info_t *y = (const nla_row_info_t *)b;
  if (x->count > y->count) return -1;
  if (x->count < y->count) return 1;
  if (x->row < y->row) return -1;
  if (x->row > y->row) return 1;
  return 0;
}

static void nla_matrix_append_mapped(nla_matrix_t *matrix,
                                     size_t *row_cursor,
                                     unsigned long column,
                                     uint32_t mapped) {
  unsigned int dense_end = matrix->post_rows + matrix->packed_dense_rows;

  if (mapped < matrix->post_rows) {
    matrix->post_bits[column] ^= NLA_BIT(mapped);
  } else if (mapped < dense_end) {
    matrix->dense_bits[column] ^=
        NLA_BIT(mapped - matrix->post_rows);
  } else {
    size_t row = (size_t)(mapped - dense_end);
    size_t position = row_cursor[row]++;
    if (position >= matrix->row_offsets[row + 1U])
      croak("lanczos: packed matrix count mismatch");
    matrix->row_columns[position] = (uint16_t)column;
  }
}

static void nla_matrix_append_column_mapped(nla_matrix_t *matrix,
                                            size_t *position,
                                            size_t limit,
                                            unsigned long column,
                                            uint32_t mapped) {
  unsigned int dense_end = matrix->post_rows + matrix->packed_dense_rows;

  if (mapped < matrix->post_rows) {
    matrix->post_bits[column] ^= NLA_BIT(mapped);
  } else if (mapped < dense_end) {
    unsigned int dr = mapped - matrix->post_rows;
    matrix->dense_bits[(size_t)(dr >> 6) * (size_t)matrix->ncols + column] ^=
        NLA_BIT(dr & 63U);
  } else {
    if (*position >= limit)
      croak("lanczos: column matrix count mismatch");
    matrix->owned_entries[(*position)++] = mapped - dense_end;
  }
}

#if NLA_USE_U16_SLABS
static void nla_matrix_append_u16_mapped(nla_matrix_t *matrix,
                                         size_t *slab_cursor,
                                         size_t *u32_cursor,
                                         unsigned long column,
                                         uint32_t mapped) {
  unsigned int dense_end = matrix->post_rows + matrix->packed_dense_rows;

  if (mapped < matrix->post_rows) {
    matrix->post_bits[column] ^= NLA_BIT(mapped);
  } else if (mapped < dense_end) {
    unsigned int dr = mapped - matrix->post_rows;
    matrix->dense_bits[(size_t)(dr >> 6) * (size_t)matrix->ncols + column] ^=
        NLA_BIT(dr & 63U);
  } else {
    unsigned long sr = (unsigned long)(mapped - dense_end);
    if (sr < matrix->csc_split_row) {
      unsigned long sl = sr / NLA_U16_SLAB_SIZE;
      size_t pos = slab_cursor[sl]++;
      size_t cnt_idx = (size_t)sl * (size_t)matrix->ncols + (size_t)column;
      if (pos >= matrix->csc_slab_off[sl + 1U])
        croak("lanczos: u16 slab matrix count mismatch");
      if (matrix->csc_counts[cnt_idx] == 65535U)
        croak("lanczos: u16 slab column count overflow");
      matrix->csc_rows[pos] = (uint16_t)(sr - sl * NLA_U16_SLAB_SIZE);
      matrix->csc_counts[cnt_idx]++;
    } else {
      unsigned long st = 0UL;
      size_t pos, cnt_idx;
#if NLA_U32_STRIPE_ELEMS > 0
      if (matrix->csc_u32_nstripes > 1UL)
        st = (sr - matrix->csc_split_row) / matrix->csc_u32_stripe_w;
#endif
      pos = u32_cursor[st]++;
      cnt_idx = (size_t)st * (size_t)matrix->ncols + (size_t)column;
      if (pos >= matrix->csc_u32_stripe_off[st + 1U])
        croak("lanczos: u32 tail matrix count mismatch");
      matrix->csc_u32_rows[pos] = (uint32_t)sr;
      matrix->csc_u32_counts[cnt_idx]++;
    }
    if (matrix->col_weights[column] == UINT32_MAX)
      croak("lanczos: column weight overflow");
    matrix->col_weights[column]++;
  }
}
#endif

static int nla_input_dense_bit(const la_col_t *column,
                               unsigned long row) {
  const uint32_t *words = column->data + column->weight;
  return (words[row >> 5] & ((uint32_t)1U << (row & 31UL))) != 0;
}

/* Column sorting can leave separately allocated payloads scattered through
 * the heap.  Copy them into traversal order once, retaining the caller's
 * immutable columns and the existing numerical kernels. */
static void nla_compact_columns(nla_matrix_t *matrix) {
  size_t entries = 0, position = 0;
  size_t dense_words = matrix->input_dense_rows / 32U +
                       (matrix->input_dense_rows % 32U != 0);
  unsigned long column;

  for (column = 0; column < matrix->ncols; column++) {
    size_t words;
    if ((size_t)matrix->cols[column].weight > (size_t)-1 - dense_words)
      croak("lanczos: compact column size overflow");
    words = (size_t)matrix->cols[column].weight + dense_words;
    if (entries > (size_t)-1 - words)
      croak("lanczos: compact matrix size overflow");
    entries += words;
  }
  matrix->owned_cols = (la_col_t *)nla_malloc(matrix->ncols,
                                             sizeof(*matrix->owned_cols));
  matrix->owned_entries = (uint32_t *)nla_malloc(entries,
                                               sizeof(*matrix->owned_entries));
  for (column = 0; column < matrix->ncols; column++) {
    const la_col_t *original = matrix->cols + column;
    size_t words = (size_t)original->weight + dense_words;
    matrix->owned_cols[column] = *original;
    matrix->owned_cols[column].data = matrix->owned_entries + position;
    if (words != 0)
      memcpy(matrix->owned_entries + position, original->data,
             words * sizeof(*matrix->owned_entries));
    position += words;
  }
  matrix->cols = matrix->owned_cols;
}

static void nla_matrix_init(nla_matrix_t *matrix,
                            unsigned long nrows,
                            unsigned long dense_rows,
                            unsigned long ncols,
                            const la_col_t *cols,
                            unsigned int post_rows, uint32_t nthreads,
                            int verbose) {
  uint32_t *counts;
  uint32_t *row_map;
  nla_row_info_t *row_info;
  size_t *row_cursor = NULL;
  size_t offset = 0;
  unsigned long row, column, i, active = 0;

  memset(matrix, 0, sizeof(*matrix));
  matrix->cols = cols;
  matrix->input_rows = nrows;
  matrix->input_dense_rows = dense_rows;
  matrix->ncols = ncols;
  matrix->iteration_rows = nrows;
  matrix->image_rows = nrows;

  if (dense_rows > nrows)
    croak("lanczos: dense row count exceeds matrix row count");
  if (post_rows > 64U)
    croak("lanczos: post row count exceeds uint64_t width");
  if (nrows > UINT32_MAX || ncols > UINT32_MAX)
    croak("lanczos: matrix dimensions exceed internal index range");

  counts = (uint32_t *)nla_calloc((size_t)nrows, sizeof(*counts));
  for (column = 0; column < ncols; column++) {
    const la_col_t *c = cols + column;
    for (i = 0; i < c->weight; i++) {
      row = c->data[i];
      if (row >= nrows)
        croak("lanczos: matrix row is out of range");
      counts[row]++;
    }
    for (row = 0; row < dense_rows; row++)
      if (nla_input_dense_bit(c, row))
        counts[row]++;
  }
  for (row = 0; row < nrows; row++)
    if (counts[row] != 0)
      active++;
  matrix->active_rows = active;

  /* Small matrices avoid row-ranking and conversion overhead.  The active-row
   * test guarantees at least 64 dense rows plus at least one sparse row so
   * fixed-size 64-word dense operations and sparse row buffers stay nonempty. */
  if (active < NLA_PACK_MIN_ROWS || active <= post_rows + 64U) {
    nla_compact_columns(matrix);
    free(counts);
    return;
  }

#if NLA_PACK_MAX_COLS > 65536UL
#error "NLA_PACK_MAX_COLS must fit uint16_t column indexes"
#endif
#if NLA_POST_ROWS > 64 || NLA_PACKED_DENSE_ROWS > 64
#error "packed and post-Lanczos row groups must fit in uint64_t"
#endif

  /* Extract the densest post_rows (deferred until recovery) and one or more
   * 64-row packed-dense slabs (slab-major uint64_t per column).  Packed serial
   * CSR uses a single 64-row slab; unpacked column-major matrices dynamically
   * pack additional 64-row slabs while slab occupancy stays >= 1/9 (~11.1%). */
  matrix->packed = (nthreads <= 1U && ncols <= NLA_PACK_MAX_COLS);
  matrix->post_rows = post_rows;
  matrix->iteration_rows = active - matrix->post_rows;
  matrix->image_rows = active;
  matrix->packed_dense_rows = NLA_PACKED_DENSE_ROWS;
  if (matrix->packed_dense_rows > matrix->iteration_rows)
    matrix->packed_dense_rows = (unsigned int)matrix->iteration_rows;
  matrix->dense_slabs = (matrix->packed_dense_rows + 63U) / 64U;

  row_info = (nla_row_info_t *)nla_malloc((size_t)active,
                                           sizeof(*row_info));
  for (row = i = 0; row < nrows; row++) {
    if (counts[row] != 0) {
      row_info[i].row = (uint32_t)row;
      row_info[i].count = counts[row];
      i++;
    }
  }
  qsort(row_info, (size_t)active, sizeof(*row_info), nla_compare_rows);
  row_map = (uint32_t *)nla_malloc((size_t)nrows, sizeof(*row_map));
  for (i = 0; i < active; i++)
    row_map[row_info[i].row] = (uint32_t)i;

#if NLA_DENSE_MIN_OCC_DENOM > 0 && NLA_DENSE_COLS_PER_SLAB > 0
  if (!matrix->packed && matrix->iteration_rows > 128UL) {
    unsigned long max_slabs = ncols / (unsigned long)NLA_DENSE_COLS_PER_SLAB;
    if (max_slabs >= 2UL) {
      unsigned long row_limit = (matrix->iteration_rows - 1UL) / 64UL;
      size_t mem_limit = ((size_t)-1 / sizeof(uint64_t)) / (size_t)ncols;
      size_t tbl_limit = ((size_t)-1 / sizeof(nla_vec_t)) / (8U * 256U);
      unsigned long s;
      if (max_slabs > row_limit) max_slabs = row_limit;
      if (max_slabs > (unsigned long)(UINT32_MAX / 64U))
        max_slabs = (unsigned long)(UINT32_MAX / 64U);
      if ((size_t)max_slabs > mem_limit) max_slabs = (unsigned long)mem_limit;
      if ((size_t)max_slabs > tbl_limit) max_slabs = (unsigned long)tbl_limit;
      for (s = 1UL; s < max_slabs; s++) {
        uint64_t slab_entries = 0;
        unsigned long base = (unsigned long)matrix->post_rows + s * 64UL;
        unsigned int j;
        for (j = 0; j < 64U; j++)
          slab_entries += (uint64_t)row_info[base + j].count;
        if (slab_entries > UINT64_MAX / (uint64_t)NLA_DENSE_MIN_OCC_DENOM ||
            slab_entries * (uint64_t)NLA_DENSE_MIN_OCC_DENOM >=
              UINT64_C(64) * (uint64_t)ncols)
          matrix->dense_slabs = (unsigned int)(s + 1UL);
        else
          break;
      }
      matrix->packed_dense_rows = matrix->dense_slabs * 64U;
    }
  }
#endif
  matrix->sparse_rows = matrix->iteration_rows - matrix->packed_dense_rows;

  matrix->post_bits = (uint64_t *)nla_calloc((size_t)ncols,
                                              sizeof(*matrix->post_bits));
  matrix->dense_bits = (uint64_t *)nla_calloc(
      (size_t)matrix->dense_slabs * (size_t)ncols, sizeof(*matrix->dense_bits));

  if (matrix->packed) {
    matrix->row_offsets = (size_t *)nla_malloc(
        (size_t)matrix->sparse_rows + 1U, sizeof(*matrix->row_offsets));
    matrix->row_offsets[0] = 0;
    for (row = 0; row < matrix->sparse_rows; row++) {
      size_t count = (size_t)row_info[matrix->post_rows +
                                          matrix->packed_dense_rows + row].count;
      if (count > (size_t)-1 - offset)
        croak("lanczos: packed matrix weight overflow");
      offset += count;
      matrix->row_offsets[row + 1U] = offset;
    }
    matrix->row_columns = (uint16_t *)nla_malloc(
        offset, sizeof(*matrix->row_columns));
    row_cursor = (size_t *)nla_malloc((size_t)matrix->sparse_rows,
                                      sizeof(*row_cursor));
    if (matrix->sparse_rows != 0)
      memcpy(row_cursor, matrix->row_offsets,
             (size_t)matrix->sparse_rows * sizeof(*row_cursor));

    for (column = 0; column < ncols; column++) {
      const la_col_t *c = cols + column;
      for (i = 0; i < c->weight; i++)
        nla_matrix_append_mapped(matrix, row_cursor, column,
                                 row_map[c->data[i]]);
      for (row = 0; row < dense_rows; row++)
        if (nla_input_dense_bit(c, row))
          nla_matrix_append_mapped(matrix, row_cursor,
                                   column, row_map[row]);
    }
    for (row = 0; row < matrix->sparse_rows; row++)
      if (row_cursor[row] != matrix->row_offsets[row + 1U])
        croak("lanczos: packed matrix count mismatch");

    if (verbose > 2) {
      double mb = ((double)offset * sizeof(*matrix->row_columns) +
                   ((double)matrix->sparse_rows + 1.0) *
                       sizeof(*matrix->row_offsets) +
                   2.0 * (double)ncols * sizeof(uint64_t)) / 1048576.0;
      printf("# siqs Lanczos packed %lu x %lu matrix: %u post rows, "
             "%u packed-dense rows, %lu sparse rows and %lu entries "
             "(%.1f MiB)\n",
             matrix->iteration_rows, ncols, matrix->post_rows,
             matrix->packed_dense_rows, matrix->sparse_rows,
             (unsigned long)offset, mb);
      fflush(stdout);
    }
  } else {
    size_t position = 0;
    int use_u16_csc = 0;
#if NLA_USE_U16_SLABS
    unsigned long csc_nslabs = 0;
    unsigned long total_slabs = 0;
#endif
    for (row = 0; row < matrix->sparse_rows; row++) {
      size_t count = (size_t)row_info[matrix->post_rows +
                                          matrix->packed_dense_rows + row].count;
      if (count > (size_t)-1 - offset)
        croak("lanczos: packed matrix weight overflow");
      offset += count;
    }
#if NLA_USE_U16_SLABS
    if (matrix->sparse_rows > NLA_U16_SLAB_SIZE && offset > 0) {
      total_slabs = (matrix->sparse_rows - 1UL) / NLA_U16_SLAB_SIZE + 1UL;
#if NLA_U16_CSC_SLAB_MIN_AVG > 0
      if ((uint64_t)NLA_U16_CSC_SLAB_MIN_AVG <= UINT64_MAX / (uint64_t)ncols) {
        uint64_t min_slab_nnz =
            (uint64_t)NLA_U16_CSC_SLAB_MIN_AVG * (uint64_t)ncols;
        unsigned long s;
        for (s = 0; s < total_slabs; s++) {
          unsigned long r0 = s * NLA_U16_SLAB_SIZE;
          unsigned long r1 = (matrix->sparse_rows - r0 > NLA_U16_SLAB_SIZE)
                               ? r0 + NLA_U16_SLAB_SIZE : matrix->sparse_rows;
          uint64_t snnz = 0;
          for (row = r0; row < r1; row++)
            snnz += (uint64_t)row_info[matrix->post_rows +
                                       matrix->packed_dense_rows + row].count;
          if (snnz < min_slab_nnz)
            break;
          csc_nslabs++;
        }
      }
      if (csc_nslabs > 0 &&
          (size_t)csc_nslabs <= ((size_t)-1 / sizeof(uint16_t)) / (size_t)ncols &&
          (uint64_t)csc_nslabs <= UINT64_MAX / (uint64_t)ncols)
        use_u16_csc = 1;
#else
      csc_nslabs = total_slabs;
      if ((size_t)csc_nslabs <= ((size_t)-1 / sizeof(uint16_t)) / (size_t)ncols &&
          (uint64_t)csc_nslabs <= UINT64_MAX / (uint64_t)ncols) {
        uint64_t slab_cols = (uint64_t)csc_nslabs * (uint64_t)ncols;
#if NLA_U16_CSC_MIN_AVG > 0
        if ((uint64_t)NLA_U16_CSC_MIN_AVG <= UINT64_MAX / slab_cols &&
            (uint64_t)offset >= (uint64_t)NLA_U16_CSC_MIN_AVG * slab_cols)
          use_u16_csc = 1;
#else
        (void)slab_cols;
        use_u16_csc = 1;
#endif
      }
#endif
    }
#endif
    if (use_u16_csc) {
#if NLA_USE_U16_SLABS
      unsigned long sl, st;
      unsigned long split_row, u32_nstripes = 0UL;
      size_t u16_nnz, u32_nnz;
      size_t *slab_cursor, *u32_cursor = NULL;
      split_row = csc_nslabs < total_slabs
                    ? csc_nslabs * NLA_U16_SLAB_SIZE : matrix->sparse_rows;
      matrix->csc_nslabs = csc_nslabs;
      matrix->csc_split_row = split_row;
      matrix->csc_slab_off = (size_t *)nla_calloc(
          (size_t)csc_nslabs + 1U, sizeof(*matrix->csc_slab_off));
      for (row = 0; row < split_row; row++) {
        unsigned long s = row / NLA_U16_SLAB_SIZE;
        matrix->csc_slab_off[s + 1U] +=
            (size_t)row_info[matrix->post_rows +
                             matrix->packed_dense_rows + row].count;
      }
      for (sl = 0; sl < csc_nslabs; sl++)
        matrix->csc_slab_off[sl + 1U] += matrix->csc_slab_off[sl];
      u16_nnz = matrix->csc_slab_off[csc_nslabs];
      if (u16_nnz > offset)
        croak("lanczos: u16 slab matrix total mismatch");
      u32_nnz = offset - u16_nnz;
      matrix->csc_u32_nnz = u32_nnz;
      matrix->col_weights = (uint32_t *)nla_calloc(
          (size_t)ncols, sizeof(*matrix->col_weights));
      matrix->csc_counts = (uint16_t *)nla_calloc(
          (size_t)csc_nslabs * (size_t)ncols, sizeof(*matrix->csc_counts));
      matrix->csc_rows = (uint16_t *)nla_malloc(
          u16_nnz, sizeof(*matrix->csc_rows));
      if (u32_nnz != 0) {
        unsigned long u32_stripe_w = matrix->sparse_rows - split_row;
        u32_nstripes = 1UL;
#if NLA_U32_STRIPE_ELEMS > 0
        {
          unsigned long tail_rows = matrix->sparse_rows - split_row;
          if (tail_rows > (unsigned long)NLA_U32_STRIPE_MIN_ELEMS &&
              tail_rows > (unsigned long)NLA_U32_STRIPE_ELEMS) {
            unsigned long ns =
                (tail_rows - 1UL) / (unsigned long)NLA_U32_STRIPE_ELEMS + 1UL;
#if NLA_U32_STRIPE_MIN_AVG > 0
            if ((uint64_t)NLA_U32_STRIPE_MIN_AVG <= UINT64_MAX / (uint64_t)ncols) {
              uint64_t min_per_stripe =
                  (uint64_t)NLA_U32_STRIPE_MIN_AVG * (uint64_t)ncols;
              uint64_t max_ns = (uint64_t)u32_nnz / min_per_stripe;
              if (max_ns < 1U) max_ns = 1U;
              if ((uint64_t)ns > max_ns) ns = (unsigned long)max_ns;
            }
#endif
            if (ns > 1UL &&
                (size_t)ns <= ((size_t)-1 / sizeof(uint32_t)) / (size_t)ncols) {
              u32_nstripes = ns;
              u32_stripe_w = (tail_rows - 1UL) / ns + 1UL;
            }
          }
        }
#endif
        matrix->csc_u32_nstripes = u32_nstripes;
        matrix->csc_u32_stripe_w = u32_stripe_w;
        matrix->csc_u32_stripe_off = (size_t *)nla_calloc(
            (size_t)u32_nstripes + 1U, sizeof(*matrix->csc_u32_stripe_off));
        for (row = split_row; row < matrix->sparse_rows; row++) {
          unsigned long s = 0UL;
#if NLA_U32_STRIPE_ELEMS > 0
          if (u32_nstripes > 1UL)
            s = (row - split_row) / u32_stripe_w;
#endif
          matrix->csc_u32_stripe_off[s + 1U] +=
              (size_t)row_info[matrix->post_rows +
                               matrix->packed_dense_rows + row].count;
        }
        for (st = 0; st < u32_nstripes; st++)
          matrix->csc_u32_stripe_off[st + 1U] += matrix->csc_u32_stripe_off[st];
        if (matrix->csc_u32_stripe_off[u32_nstripes] != u32_nnz)
          croak("lanczos: u32 stripe matrix total mismatch");
        matrix->csc_u32_counts = (uint32_t *)nla_calloc(
            (size_t)u32_nstripes * (size_t)ncols,
            sizeof(*matrix->csc_u32_counts));
        matrix->csc_u32_rows = (uint32_t *)nla_malloc(
            u32_nnz, sizeof(*matrix->csc_u32_rows));
        u32_cursor = (size_t *)nla_malloc(
            (size_t)u32_nstripes, sizeof(*u32_cursor));
        memcpy(u32_cursor, matrix->csc_u32_stripe_off,
               (size_t)u32_nstripes * sizeof(*u32_cursor));
      }
      slab_cursor = (size_t *)nla_malloc(
          (size_t)csc_nslabs, sizeof(*slab_cursor));
      memcpy(slab_cursor, matrix->csc_slab_off,
             (size_t)csc_nslabs * sizeof(*slab_cursor));

      for (column = 0; column < ncols; column++) {
        const la_col_t *c = cols + column;
        for (i = 0; i < c->weight; i++)
          nla_matrix_append_u16_mapped(matrix, slab_cursor, u32_cursor, column,
                                       row_map[c->data[i]]);
        for (row = 0; row < dense_rows; row++)
          if (nla_input_dense_bit(c, row))
            nla_matrix_append_u16_mapped(matrix, slab_cursor, u32_cursor, column,
                                         row_map[row]);
      }
      for (sl = 0; sl < csc_nslabs; sl++)
        if (slab_cursor[sl] != matrix->csc_slab_off[sl + 1U])
          croak("lanczos: u16 slab matrix count mismatch");
      for (st = 0; st < u32_nstripes; st++)
        if (u32_cursor[st] != matrix->csc_u32_stripe_off[st + 1U])
          croak("lanczos: u32 tail matrix count mismatch");
      free(u32_cursor);
      free(slab_cursor);

      if (verbose > 2) {
        double mb = ((double)u16_nnz * sizeof(*matrix->csc_rows) +
                     (double)csc_nslabs * (double)ncols * sizeof(*matrix->csc_counts) +
                     (double)u32_nnz * sizeof(*matrix->csc_u32_rows) +
                     (double)u32_nstripes * (double)ncols * sizeof(*matrix->csc_u32_counts) +
                     (double)ncols * sizeof(*matrix->col_weights) +
                     (1.0 + (double)matrix->dense_slabs) *
                         (double)ncols * sizeof(uint64_t)) / 1048576.0;
        printf("# siqs Lanczos u16-slab %lu x %lu matrix: %u post rows, "
               "%u packed-dense rows (%u slabs), %lu sparse rows (%lu u16 slabs",
               matrix->iteration_rows, ncols, matrix->post_rows,
               matrix->packed_dense_rows, matrix->dense_slabs,
               matrix->sparse_rows, csc_nslabs);
        if (u32_nstripes > 1UL)
          printf(" + %lu u32 stripes", u32_nstripes);
        else if (u32_nnz != 0)
          printf(" + u32 tail");
        printf(") and %lu entries (%.1f MiB)\n", (unsigned long)offset, mb);
        fflush(stdout);
      }
#endif
    } else {
      matrix->owned_cols = (la_col_t *)nla_malloc(
          (size_t)ncols, sizeof(*matrix->owned_cols));
      matrix->owned_entries = (uint32_t *)nla_malloc(
          offset, sizeof(*matrix->owned_entries));

      for (column = 0; column < ncols; column++) {
        const la_col_t *c = cols + column;
        size_t start = position;
        for (i = 0; i < c->weight; i++)
          nla_matrix_append_column_mapped(matrix, &position, offset, column,
                                          row_map[c->data[i]]);
        for (row = 0; row < dense_rows; row++)
          if (nla_input_dense_bit(c, row))
            nla_matrix_append_column_mapped(matrix, &position, offset, column,
                                            row_map[row]);
        if (position - start > UINT32_MAX)
          croak("lanczos: column weight overflow");
        matrix->owned_cols[column].data = matrix->owned_entries + start;
        matrix->owned_cols[column].weight = (uint32_t)(position - start);
        matrix->owned_cols[column].orig = c->orig;
      }
      if (position != offset)
        croak("lanczos: column matrix count mismatch");

      if (verbose > 2) {
        double mb = ((double)offset * sizeof(*matrix->owned_entries) +
                     (double)ncols * sizeof(*matrix->owned_cols) +
                     (1.0 + (double)matrix->dense_slabs) *
                         (double)ncols * sizeof(uint64_t)) / 1048576.0;
        printf("# siqs Lanczos column %lu x %lu matrix: %u post rows, "
               "%u packed-dense rows (%u slabs), %lu sparse rows and %lu entries "
               "(%.1f MiB)\n",
               matrix->iteration_rows, ncols, matrix->post_rows,
               matrix->packed_dense_rows, matrix->dense_slabs,
               matrix->sparse_rows, (unsigned long)offset, mb);
        fflush(stdout);
      }
    }
  }

  free(row_cursor);
  free(row_map);
  free(row_info);
  free(counts);
}

static void nla_matrix_clear(nla_matrix_t *matrix) {
  free(matrix->csc_u32_stripe_off);
  free(matrix->csc_u32_rows);
  free(matrix->csc_u32_counts);
  free(matrix->csc_slab_off);
  free(matrix->csc_rows);
  free(matrix->csc_counts);
  free(matrix->col_weights);
  free(matrix->owned_entries);
  free(matrix->owned_cols);
  free(matrix->row_columns);
  free(matrix->row_offsets);
  free(matrix->dense_bits);
  free(matrix->post_bits);
  memset(matrix, 0, sizeof(*matrix));
}

/* Numerical kernels require distinct input, output and scratch arrays unless
 * explicitly noted otherwise. Read-only operands may coincide. */

/* Build contiguous table halves: each new half adds one basis row.
 * This retains 255 XORs per byte while allowing SIMD across independent entries. */
static void nla_precompute_u64(const nla_vec_t *RESTRICT matrix,
                               nla_vec_t *RESTRICT table) {
  unsigned int byte;
  for (byte = 0; byte < 8U; byte++) {
    nla_vec_t *byte_table = table + byte * 256U;
    unsigned int bit;
    byte_table[0] = nla_vec_zero();
    for (bit = 0; bit < 8U; bit++) {
      unsigned int half = 1U << bit;
      nla_vec_t value = matrix[byte * 8U + bit];
      unsigned int i;
      for (i = 0; i < half; i++)
        byte_table[half + i] = nla_vec_xor(byte_table[i], value);
    }
  }
}

static INLINE nla_vec_t nla_apply_u64(uint64_t row, const nla_vec_t *table) {
  nla_vec_t a = nla_vec_xor(
      nla_vec_xor(table[0U * 256U + (unsigned int)( row        & 0xffU)],
                  table[1U * 256U + (unsigned int)((row >>  8) & 0xffU)]),
      nla_vec_xor(table[2U * 256U + (unsigned int)((row >> 16) & 0xffU)],
                  table[3U * 256U + (unsigned int)((row >> 24) & 0xffU)]));
  nla_vec_t b = nla_vec_xor(
      nla_vec_xor(table[4U * 256U + (unsigned int)((row >> 32) & 0xffU)],
                  table[5U * 256U + (unsigned int)((row >> 40) & 0xffU)]),
      nla_vec_xor(table[6U * 256U + (unsigned int)((row >> 48) & 0xffU)],
                  table[7U * 256U + (unsigned int)( row >> 56)]));
  return nla_vec_xor(a, b);
}

/* Fixed small-block products do not amortize the larger byte tables. */
static void nla_precompute_nibbles_u64(const nla_vec_t *RESTRICT matrix,
                                       nla_vec_t *RESTRICT table) {
  unsigned int nibble;
  for (nibble = 0; nibble < 16U; nibble++) {
    nla_vec_t accum = nla_vec_zero();
    unsigned int previous = 0;
    unsigned int i;
    table[nibble * 16U] = nla_vec_zero();
    for (i = 1; i < 16U; i++) {
      unsigned int gray = i ^ (i >> 1);
      unsigned int changed = gray ^ previous;
      accum = nla_vec_xor(accum, matrix[nibble * 4U + nla_ctz64(changed)]);
      table[nibble * 16U + gray] = accum;
      previous = gray;
    }
  }
}

static INLINE nla_vec_t nla_apply_nibbles_u64(uint64_t row,
                                              const nla_vec_t *table) {
  nla_vec_t a = nla_vec_xor(
      nla_vec_xor(
          nla_vec_xor(table[ 0U * 16U + (unsigned int)( row        & 0xfU)],
                      table[ 1U * 16U + (unsigned int)((row >>  4) & 0xfU)]),
          nla_vec_xor(table[ 2U * 16U + (unsigned int)((row >>  8) & 0xfU)],
                      table[ 3U * 16U + (unsigned int)((row >> 12) & 0xfU)])),
      nla_vec_xor(
          nla_vec_xor(table[ 4U * 16U + (unsigned int)((row >> 16) & 0xfU)],
                      table[ 5U * 16U + (unsigned int)((row >> 20) & 0xfU)]),
          nla_vec_xor(table[ 6U * 16U + (unsigned int)((row >> 24) & 0xfU)],
                      table[ 7U * 16U + (unsigned int)((row >> 28) & 0xfU)])));
  nla_vec_t b = nla_vec_xor(
      nla_vec_xor(
          nla_vec_xor(table[ 8U * 16U + (unsigned int)((row >> 32) & 0xfU)],
                      table[ 9U * 16U + (unsigned int)((row >> 36) & 0xfU)]),
          nla_vec_xor(table[10U * 16U + (unsigned int)((row >> 40) & 0xfU)],
                      table[11U * 16U + (unsigned int)((row >> 44) & 0xfU)])),
      nla_vec_xor(
          nla_vec_xor(table[12U * 16U + (unsigned int)((row >> 48) & 0xfU)],
                      table[13U * 16U + (unsigned int)((row >> 52) & 0xfU)]),
          nla_vec_xor(table[14U * 16U + (unsigned int)((row >> 56) & 0xfU)],
                      table[15U * 16U + (unsigned int)( row >> 60)])));
  return nla_vec_xor(a, b);
}

/* Input and output must not alias. */
static void nla_transpose_64x64(const uint64_t *RESTRICT input,
                                uint64_t *RESTRICT output) {
  static const uint64_t masks[6] = {
    UINT64_C(0x00000000ffffffff), UINT64_C(0x0000ffff0000ffff),
    UINT64_C(0x00ff00ff00ff00ff), UINT64_C(0x0f0f0f0f0f0f0f0f),
    UINT64_C(0x3333333333333333), UINT64_C(0x5555555555555555)
  };
  unsigned int stage;
  memcpy(output, input, 64U * sizeof(*output));
  for (stage = 0; stage < 6U; stage++) {
    unsigned int shift = 32U >> stage;
    unsigned int row;
    uint64_t mask = masks[stage];
    for (row = 0; row < 64U; row = (row + shift + 1U) & ~shift) {
      uint64_t low = output[row];
      uint64_t high = output[row + shift];
      uint64_t swap = ((low >> shift) ^ high) & mask;
      output[row] = low ^ (swap << shift);
      output[row + shift] = high ^ swap;
    }
  }
}

static void nla_fold_bins(nla_vec_t *RESTRICT bins,
                          nla_vec_t *RESTRICT product) {
  unsigned int byte;
  for (byte = 0; byte < 8U; byte++) {
    nla_vec_t *byte_bins = bins + byte * 256U;
    unsigned int bit;
    for (bit = 8U; bit-- > 1U;) {
      nla_vec_t accum = nla_vec_zero();
      unsigned int half = 1U << bit;
      unsigned int value;
      for (value = 0; value < half; value++) {
        nla_vec_t high = byte_bins[half + value];
        accum = nla_vec_xor(accum, high);
        byte_bins[value] = nla_vec_xor(byte_bins[value], high);
      }
      product[byte * 8U + bit] = accum;
    }
    product[byte * 8U] = byte_bins[1];
  }
}

/* Compute transpose(left) * right for 64-bit left rows and NLA_VBITS right rows. */
static void nla_u64_inner_product(const uint64_t *left,
                                  const nla_vec_t *right,
                                  nla_vec_t *RESTRICT product,
                                  unsigned long length,
                                  nla_vec_t *RESTRICT bins) {
  unsigned long i;
  memset(bins, 0, 8U * 256U * sizeof(*bins));
  for (i = 0; i < length; i++) {
    uint64_t x = left[i];
    nla_vec_t y = right[i];
    unsigned int b0 = (unsigned int)( x        & 0xffU);
    unsigned int b1 = (unsigned int)((x >>  8) & 0xffU);
    unsigned int b2 = (unsigned int)((x >> 16) & 0xffU);
    unsigned int b3 = (unsigned int)((x >> 24) & 0xffU);
    unsigned int b4 = (unsigned int)((x >> 32) & 0xffU);
    unsigned int b5 = (unsigned int)((x >> 40) & 0xffU);
    unsigned int b6 = (unsigned int)((x >> 48) & 0xffU);
    unsigned int b7 = (unsigned int)( x >> 56);
    bins[0U * 256U + b0] = nla_vec_xor(bins[0U * 256U + b0], y);
    bins[1U * 256U + b1] = nla_vec_xor(bins[1U * 256U + b1], y);
    bins[2U * 256U + b2] = nla_vec_xor(bins[2U * 256U + b2], y);
    bins[3U * 256U + b3] = nla_vec_xor(bins[3U * 256U + b3], y);
    bins[4U * 256U + b4] = nla_vec_xor(bins[4U * 256U + b4], y);
    bins[5U * 256U + b5] = nla_vec_xor(bins[5U * 256U + b5], y);
    bins[6U * 256U + b6] = nla_vec_xor(bins[6U * 256U + b6], y);
    bins[7U * 256U + b7] = nla_vec_xor(bins[7U * 256U + b7], y);
  }
  nla_fold_bins(bins, product);
}

#if NLA_VBITS == 64
static void nla_precompute_small(const nla_vec_t *RESTRICT matrix,
                                 nla_vec_t *RESTRICT table) {
  nla_precompute_u64(matrix, table);
}

static INLINE nla_vec_t nla_apply_small(nla_vec_t row, const nla_vec_t *table) {
  return nla_apply_u64(row, table);
}

/* The recurrence requires product to be allowed to alias either input.
 * Compute the full result before copying back; table must remain separate. */
static void nla_small_multiply(const nla_vec_t *left,
                               const nla_vec_t *right,
                               nla_vec_t *product,
                               nla_vec_t *RESTRICT table) {
  nla_vec_t temporary[64];
  unsigned int i;
  nla_precompute_nibbles_u64(right, table);
  for (i = 0; i < 64U; i++)
    temporary[i] = nla_apply_nibbles_u64(left[i], table);
  memcpy(product, temporary, sizeof(temporary));
}

static void nla_small_transpose(const nla_vec_t *RESTRICT input,
                                nla_vec_t *RESTRICT output) {
  nla_transpose_64x64(input, output);
}

/* Compute transpose(left) * right for two length-n arrays of NLA_VBITS rows.
 * left and right may coincide for a Gram product; neither is modified. */
static void nla_inner_product(const nla_vec_t *left,
                              const nla_vec_t *right,
                              nla_vec_t *RESTRICT product,
                              unsigned long length,
                              nla_vec_t *RESTRICT bins) {
  nla_u64_inner_product(left, right, product, length, bins);
}
#else
static void nla_precompute_small(const nla_vec_t *RESTRICT matrix,
                                 nla_vec_t *RESTRICT table) {
  nla_precompute_u64(matrix, table);
  nla_precompute_u64(matrix + 64U, table + 8U * 256U);
}

static INLINE nla_vec_t nla_apply_small(nla_vec_t row, const nla_vec_t *table) {
  return nla_vec_xor(nla_apply_u64(row.w[0], table),
                     nla_apply_u64(row.w[1], table + 8U * 256U));
}

/* The recurrence requires product to be allowed to alias either input.
 * Compute the full result before copying back; table must remain separate. */
static void nla_small_multiply(const nla_vec_t *left,
                               const nla_vec_t *right,
                               nla_vec_t *product,
                               nla_vec_t *RESTRICT table) {
  nla_vec_t temporary[128];
  unsigned int i;
  nla_precompute_nibbles_u64(right, table);
  nla_precompute_nibbles_u64(right + 64U, table + 16U * 16U);
  for (i = 0; i < 128U; i++)
    temporary[i] = nla_vec_xor(
        nla_apply_nibbles_u64(left[i].w[0], table),
        nla_apply_nibbles_u64(left[i].w[1], table + 16U * 16U));
  memcpy(product, temporary, sizeof(temporary));
}

static void nla_small_transpose(const nla_vec_t *RESTRICT input,
                                nla_vec_t *RESTRICT output) {
  uint64_t a00[64], a01[64], a10[64], a11[64];
  uint64_t t00[64], t01[64], t10[64], t11[64];
  unsigned int i;
  for (i = 0; i < 64U; i++) {
    a00[i] = input[i].w[0];
    a01[i] = input[i].w[1];
    a10[i] = input[64U + i].w[0];
    a11[i] = input[64U + i].w[1];
  }
  nla_transpose_64x64(a00, t00);
  nla_transpose_64x64(a01, t01);
  nla_transpose_64x64(a10, t10);
  nla_transpose_64x64(a11, t11);
  for (i = 0; i < 64U; i++) {
    output[i] = nla_vec_make(t00[i], t10[i]);
    output[64U + i] = nla_vec_make(t01[i], t11[i]);
  }
}

/* Two 8-byte passes reuse the same 32 KiB L1D-resident bins[8 * 256] buffer. */
static void nla_inner_product(const nla_vec_t *left,
                              const nla_vec_t *right,
                              nla_vec_t *RESTRICT product,
                              unsigned long length,
                              nla_vec_t *RESTRICT bins) {
  unsigned int word;
  for (word = 0; word < 2U; word++) {
    unsigned long i;
    memset(bins, 0, 8U * 256U * sizeof(*bins));
    for (i = 0; i < length; i++) {
      uint64_t x = left[i].w[word];
      nla_vec_t y = right[i];
      unsigned int b0 = (unsigned int)( x        & 0xffU);
      unsigned int b1 = (unsigned int)((x >>  8) & 0xffU);
      unsigned int b2 = (unsigned int)((x >> 16) & 0xffU);
      unsigned int b3 = (unsigned int)((x >> 24) & 0xffU);
      unsigned int b4 = (unsigned int)((x >> 32) & 0xffU);
      unsigned int b5 = (unsigned int)((x >> 40) & 0xffU);
      unsigned int b6 = (unsigned int)((x >> 48) & 0xffU);
      unsigned int b7 = (unsigned int)( x >> 56);
      bins[0U * 256U + b0] = nla_vec_xor(bins[0U * 256U + b0], y);
      bins[1U * 256U + b1] = nla_vec_xor(bins[1U * 256U + b1], y);
      bins[2U * 256U + b2] = nla_vec_xor(bins[2U * 256U + b2], y);
      bins[3U * 256U + b3] = nla_vec_xor(bins[3U * 256U + b3], y);
      bins[4U * 256U + b4] = nla_vec_xor(bins[4U * 256U + b4], y);
      bins[5U * 256U + b5] = nla_vec_xor(bins[5U * 256U + b5], y);
      bins[6U * 256U + b6] = nla_vec_xor(bins[6U * 256U + b6], y);
      bins[7U * 256U + b7] = nla_vec_xor(bins[7U * 256U + b7], y);
    }
    nla_fold_bins(bins, product + word * 64U);
  }
}
#endif

/* Share the no-alias application loop with the pthread kernel: qualifications
 * on the coordinator's arguments do not reach pointers stored in the pool. */
static void nla_vector_table_mask_acc(const nla_vec_t *RESTRICT vector,
                                      nla_vec_t *RESTRICT output,
                                      unsigned long length,
                                      nla_vec_t mask,
                                      const nla_vec_t *RESTRICT table) {
  unsigned long i;
  for (i = 0; i < length; i++)
    output[i] = nla_vec_xor(nla_vec_and(output[i], mask),
                            nla_apply_small(vector[i], table));
}

static void nla_vector_small_mask_acc(const nla_vec_t *RESTRICT vector,
                                      const nla_vec_t *RESTRICT small,
                                      nla_vec_t *RESTRICT output,
                                      unsigned long length,
                                      nla_vec_t mask,
                                      nla_vec_t *RESTRICT table) {
  nla_precompute_small(small, table);
  nla_vector_table_mask_acc(vector, output, length, mask, table);
}

/* Dense-row inner product: sparse bitmasks have many 0x00 bytes, whose unused
 * bucket 0 would otherwise cause back-to-back store-to-load forwarding stalls
 * on bins[b * 256].  Redirect 0x00 bytes branchlessly into a rotating stack
 * sink so consecutive iterations target distinct addresses. */
static void nla_dense_inner_product(const uint64_t *RESTRICT left,
                                    const nla_vec_t *RESTRICT right,
                                    nla_vec_t *RESTRICT product,
                                    unsigned long length,
                                    nla_vec_t *RESTRICT bins) {
  nla_vec_t sink[64];
  unsigned long i;
  memset(bins, 0, 8U * 256U * sizeof(*bins));
  memset(sink, 0, sizeof(sink));
  for (i = 0; i < length; i++) {
    uint64_t x = left[i];
    nla_vec_t y = right[i];
    nla_vec_t *s = sink + ((i & 7UL) << 3);
    unsigned int b0 = (unsigned int)( x        & 0xffU);
    unsigned int b1 = (unsigned int)((x >>  8) & 0xffU);
    unsigned int b2 = (unsigned int)((x >> 16) & 0xffU);
    unsigned int b3 = (unsigned int)((x >> 24) & 0xffU);
    unsigned int b4 = (unsigned int)((x >> 32) & 0xffU);
    unsigned int b5 = (unsigned int)((x >> 40) & 0xffU);
    unsigned int b6 = (unsigned int)((x >> 48) & 0xffU);
    unsigned int b7 = (unsigned int)( x >> 56);
    nla_vec_t *d0 = b0 ? &bins[0U * 256U + b0] : &s[0];
    nla_vec_t *d1 = b1 ? &bins[1U * 256U + b1] : &s[1];
    nla_vec_t *d2 = b2 ? &bins[2U * 256U + b2] : &s[2];
    nla_vec_t *d3 = b3 ? &bins[3U * 256U + b3] : &s[3];
    nla_vec_t *d4 = b4 ? &bins[4U * 256U + b4] : &s[4];
    nla_vec_t *d5 = b5 ? &bins[5U * 256U + b5] : &s[5];
    nla_vec_t *d6 = b6 ? &bins[6U * 256U + b6] : &s[6];
    nla_vec_t *d7 = b7 ? &bins[7U * 256U + b7] : &s[7];
    *d0 = nla_vec_xor(*d0, y);
    *d1 = nla_vec_xor(*d1, y);
    *d2 = nla_vec_xor(*d2, y);
    *d3 = nla_vec_xor(*d3, y);
    *d4 = nla_vec_xor(*d4, y);
    *d5 = nla_vec_xor(*d5, y);
    *d6 = nla_vec_xor(*d6, y);
    *d7 = nla_vec_xor(*d7, y);
  }
  nla_fold_bins(bins, product);
  /* Ensure sink isn't removed, so first loop remains branchless. */
  (void)*(volatile const nla_vec_t *)&sink[0];
}

static void nla_matrix_mul(const nla_matrix_t *matrix,
                           const nla_vec_t *RESTRICT input,
                           nla_vec_t *RESTRICT output,
                           nla_vec_t *RESTRICT table) {
  unsigned long column, sparse_row, sparse_rows;
  unsigned int dense_rows;
  const size_t *row_offsets;
  const uint16_t *row_columns;

  if (!matrix->packed) {
    if (matrix->dense_bits != NULL) {
      nla_vec_t *RESTRICT sparse_out = output + matrix->packed_dense_rows;
      unsigned long ncols = matrix->ncols;
      unsigned int slab;
      for (slab = 0; slab < matrix->dense_slabs; slab++)
        nla_dense_inner_product(
            matrix->dense_bits + (size_t)slab * (size_t)ncols,
            input, output + (size_t)slab * 64U, ncols, table);
      memset(sparse_out, 0, (size_t)matrix->sparse_rows * sizeof(*sparse_out));
      if (matrix->csc_rows != NULL) {
        unsigned long sl;
        for (sl = 0; sl < matrix->csc_nslabs; sl++) {
          nla_vec_t *RESTRICT out_s = sparse_out + (size_t)sl * NLA_U16_SLAB_SIZE;
          const uint16_t *RESTRICT cnt =
              matrix->csc_counts + (size_t)sl * (size_t)ncols;
          const uint16_t *RESTRICT p =
              matrix->csc_rows + matrix->csc_slab_off[sl];
          for (column = 0; column < ncols; column++) {
            uint32_t w = cnt[column];
            if (w != 0) {
              nla_vec_t value = input[column];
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
                matrix->csc_u32_counts + (size_t)st * (size_t)ncols;
            const uint32_t *RESTRICT p =
                matrix->csc_u32_rows + matrix->csc_u32_stripe_off[st];
            for (column = 0; column < ncols; column++) {
              uint32_t w = cnt[column];
              if (w != 0) {
                nla_vec_t value = input[column];
                const uint32_t *RESTRICT end = p + w;
                for (; (size_t)(end - p) >= 4U; p += 4U) {
                  sparse_out[p[0]] = nla_vec_xor(sparse_out[p[0]], value);
                  sparse_out[p[1]] = nla_vec_xor(sparse_out[p[1]], value);
                  sparse_out[p[2]] = nla_vec_xor(sparse_out[p[2]], value);
                  sparse_out[p[3]] = nla_vec_xor(sparse_out[p[3]], value);
                }
                for (; p < end; p++)
                  sparse_out[*p] = nla_vec_xor(sparse_out[*p], value);
              }
            }
          }
        }
      } else {
        const la_col_t *cols = matrix->owned_cols;
        for (column = 0; column < ncols; column++) {
          const la_col_t *c = cols + column;
          const uint32_t *data = c->data;
          unsigned long weight = c->weight;
          nla_vec_t value = input[column];
          unsigned long i;
          for (i = 0; weight - i >= 4U; i += 4U) {
            sparse_out[data[i]] = nla_vec_xor(sparse_out[data[i]], value);
            sparse_out[data[i + 1U]] = nla_vec_xor(sparse_out[data[i + 1U]], value);
            sparse_out[data[i + 2U]] = nla_vec_xor(sparse_out[data[i + 2U]], value);
            sparse_out[data[i + 3U]] = nla_vec_xor(sparse_out[data[i + 3U]], value);
          }
          for (; i < weight; i++)
            sparse_out[data[i]] = nla_vec_xor(sparse_out[data[i]], value);
        }
      }
      return;
    }
    {
      const la_col_t *cols = matrix->cols;
      unsigned long input_rows = matrix->input_rows;
      unsigned long input_dense_rows = matrix->input_dense_rows;
      unsigned long ncols = matrix->ncols;
      memset(output, 0, (size_t)input_rows * sizeof(*output));
      for (column = 0; column < ncols; column++) {
        const la_col_t *c = cols + column;
        const uint32_t *data = c->data;
        unsigned long weight = c->weight;
        const uint32_t *dense = input_dense_rows != 0 ?
                                data + weight : NULL;
        nla_vec_t value = input[column];
        unsigned long i, row;
        for (i = 0; weight - i >= 4U; i += 4U) {
          output[data[i]] = nla_vec_xor(output[data[i]], value);
          output[data[i + 1U]] = nla_vec_xor(output[data[i + 1U]], value);
          output[data[i + 2U]] = nla_vec_xor(output[data[i + 2U]], value);
          output[data[i + 3U]] = nla_vec_xor(output[data[i + 3U]], value);
        }
        for (; i < weight; i++)
          output[data[i]] = nla_vec_xor(output[data[i]], value);
        for (row = 0; row < input_dense_rows; row++)
          if (dense[row >> 5] & ((uint32_t)1U << (row & 31UL)))
            output[row] = nla_vec_xor(output[row], value);
      }
    }
    return;
  }

  if (matrix->packed_dense_rows != 0)
    nla_dense_inner_product(matrix->dense_bits, input, output,
                            matrix->ncols, table);

  dense_rows = matrix->packed_dense_rows;
  sparse_rows = matrix->sparse_rows;
  row_offsets = matrix->row_offsets;
  row_columns = matrix->row_columns;
  for (sparse_row = 0; sparse_row < sparse_rows; sparse_row++) {
    size_t i = row_offsets[sparse_row];
    size_t end = row_offsets[sparse_row + 1U];
    nla_vec_t accum = nla_vec_zero();
    for (; i < end; i++)
      accum = nla_vec_xor(accum, input[row_columns[i]]);
    output[dense_rows + sparse_row] = accum;
  }
}

static void nla_matrix_mul_transpose(const nla_matrix_t *matrix,
                                     const nla_vec_t *RESTRICT input,
                                     nla_vec_t *RESTRICT output,
                                     nla_vec_t *RESTRICT table) {
  unsigned long column, sparse_row, sparse_rows;
  unsigned int dense_rows;
  const size_t *row_offsets;
  const uint16_t *row_columns;

  if (!matrix->packed) {
    if (matrix->dense_bits != NULL) {
      const uint64_t *RESTRICT dense_bits = matrix->dense_bits;
      const nla_vec_t *RESTRICT sparse_in = input + matrix->packed_dense_rows;
      unsigned long ncols = matrix->ncols;
      unsigned int slab;
      nla_precompute_u64(input, table);
      if (matrix->csc_rows != NULL) {
        unsigned long sl;
        for (column = 0; column < ncols; column++)
          output[column] = nla_apply_u64(dense_bits[column], table);
        for (slab = 1U; slab < matrix->dense_slabs; slab++) {
          const uint64_t *RESTRICT slab_bits =
              dense_bits + (size_t)slab * (size_t)ncols;
          nla_precompute_u64(input + (size_t)slab * 64U, table);
          for (column = 0; column < ncols; column++)
            output[column] = nla_vec_xor(
                output[column], nla_apply_u64(slab_bits[column], table));
        }
        for (sl = 0; sl < matrix->csc_nslabs; sl++) {
          const nla_vec_t *RESTRICT in_s = sparse_in + (size_t)sl * NLA_U16_SLAB_SIZE;
          const uint16_t *RESTRICT cnt =
              matrix->csc_counts + (size_t)sl * (size_t)ncols;
          const uint16_t *RESTRICT p =
              matrix->csc_rows + matrix->csc_slab_off[sl];
          for (column = 0; column < ncols; column++) {
            uint32_t w = cnt[column];
            if (w != 0) {
              nla_vec_t accum = nla_vec_zero();
              const uint16_t *RESTRICT end = p + w;
              for (; (size_t)(end - p) >= 4U; p += 4U)
                accum = nla_vec_xor(accum,
                    nla_vec_xor(nla_vec_xor(in_s[p[0]], in_s[p[1]]),
                                nla_vec_xor(in_s[p[2]], in_s[p[3]])));
              for (; p < end; p++)
                accum = nla_vec_xor(accum, in_s[*p]);
              output[column] = nla_vec_xor(output[column], accum);
            }
          }
        }
        if (matrix->csc_u32_rows != NULL) {
          unsigned long st;
          for (st = 0; st < matrix->csc_u32_nstripes; st++) {
            const uint32_t *RESTRICT cnt =
                matrix->csc_u32_counts + (size_t)st * (size_t)ncols;
            const uint32_t *RESTRICT p =
                matrix->csc_u32_rows + matrix->csc_u32_stripe_off[st];
            for (column = 0; column < ncols; column++) {
              uint32_t w = cnt[column];
              if (w != 0) {
                nla_vec_t accum = nla_vec_zero();
                const uint32_t *RESTRICT end = p + w;
                for (; (size_t)(end - p) >= 4U; p += 4U)
                  accum = nla_vec_xor(accum,
                      nla_vec_xor(nla_vec_xor(sparse_in[p[0]], sparse_in[p[1]]),
                                  nla_vec_xor(sparse_in[p[2]], sparse_in[p[3]])));
                for (; p < end; p++)
                  accum = nla_vec_xor(accum, sparse_in[*p]);
                output[column] = nla_vec_xor(output[column], accum);
              }
            }
          }
        }
      } else {
        const la_col_t *cols = matrix->owned_cols;
        for (column = 0; column < ncols; column++) {
          const la_col_t *c = cols + column;
          const uint32_t *data = c->data;
          unsigned long weight = c->weight;
          nla_vec_t accum = nla_apply_u64(dense_bits[column], table);
          unsigned long i;
          for (i = 0; weight - i >= 4U; i += 4U) {
            accum = nla_vec_xor(accum,
                nla_vec_xor(nla_vec_xor(sparse_in[data[i]], sparse_in[data[i + 1U]]),
                            nla_vec_xor(sparse_in[data[i + 2U]], sparse_in[data[i + 3U]])));
          }
          for (; i < weight; i++)
            accum = nla_vec_xor(accum, sparse_in[data[i]]);
          output[column] = accum;
        }
        for (slab = 1U; slab < matrix->dense_slabs; slab++) {
          const uint64_t *RESTRICT slab_bits =
              dense_bits + (size_t)slab * (size_t)ncols;
          nla_precompute_u64(input + (size_t)slab * 64U, table);
          for (column = 0; column < ncols; column++)
            output[column] = nla_vec_xor(
                output[column], nla_apply_u64(slab_bits[column], table));
        }
      }
      return;
    }
    {
      const la_col_t *cols = matrix->cols;
      unsigned long input_dense_rows = matrix->input_dense_rows;
      unsigned long ncols = matrix->ncols;
      for (column = 0; column < ncols; column++) {
        const la_col_t *c = cols + column;
        const uint32_t *data = c->data;
        unsigned long weight = c->weight;
        const uint32_t *dense = input_dense_rows != 0 ?
                                data + weight : NULL;
        nla_vec_t accum = nla_vec_zero();
        unsigned long i, row;
        for (i = 0; weight - i >= 4U; i += 4U) {
          accum = nla_vec_xor(accum,
              nla_vec_xor(nla_vec_xor(input[data[i]], input[data[i + 1U]]),
                          nla_vec_xor(input[data[i + 2U]], input[data[i + 3U]])));
        }
        for (; i < weight; i++)
          accum = nla_vec_xor(accum, input[data[i]]);
        for (row = 0; row < input_dense_rows; row++)
          if (dense[row >> 5] & ((uint32_t)1U << (row & 31UL)))
            accum = nla_vec_xor(accum, input[row]);
        output[column] = accum;
      }
    }
    return;
  }

  if (matrix->packed_dense_rows != 0) {
    nla_precompute_u64(input, table);
    for (column = 0; column < matrix->ncols; column++)
      output[column] = nla_apply_u64(matrix->dense_bits[column], table);
  } else {
    memset(output, 0, (size_t)matrix->ncols * sizeof(*output));
  }

  dense_rows = matrix->packed_dense_rows;
  sparse_rows = matrix->sparse_rows;
  row_offsets = matrix->row_offsets;
  row_columns = matrix->row_columns;
  for (sparse_row = 0; sparse_row < sparse_rows; sparse_row++) {
    size_t i = row_offsets[sparse_row];
    size_t end = row_offsets[sparse_row + 1U];
    nla_vec_t value = input[dense_rows + sparse_row];
    for (; end - i >= 4U; i += 4U) {
      output[row_columns[i]] = nla_vec_xor(output[row_columns[i]], value);
      output[row_columns[i + 1U]] = nla_vec_xor(output[row_columns[i + 1U]], value);
      output[row_columns[i + 2U]] = nla_vec_xor(output[row_columns[i + 2U]], value);
      output[row_columns[i + 3U]] = nla_vec_xor(output[row_columns[i + 3U]], value);
    }
    for (; i < end; i++)
      output[row_columns[i]] = nla_vec_xor(output[row_columns[i]], value);
  }
}

#ifdef PSIQS
#include "planczos_inc.c"

/* Count original nonzeros, including dense-head bits, for the size policy.
 * Packed/deferred weights and pool partition costs measure different work. */
static uint64_t nla_input_entries(unsigned long ncols,
                                   unsigned long dense_rows,
                                   const la_col_t *cols) {
  uint64_t total = 0;
  unsigned long column, row;
  for (column = 0; column < ncols; column++) {
    uint64_t weight = cols[column].weight;
    for (row = 0; row < dense_rows; row++)
      weight += nla_input_dense_bit(cols + column, row);
    if (weight > UINT64_MAX - total)
      croak("lanczos: matrix weight overflow");
    total += weight;
  }
  return total;
}

/* Full-solve wall-time defaults from ARM (up to 64 cores) and 48-core AMD
 * measurements.  The 16/32/48/64-worker tail is shared.
 * These are coarse crossovers, independent of the serial packing cutoff. */
static uint32_t nla_max_threads_for_size(unsigned long ncols, uint64_t entries,
                                          uint32_t requested) {
  uint32_t cap;
  if (requested < 2U || ncols < 6144UL)
    return 1U;
#if !NLA_X86_DEFAULTS
  if (entries <= UINT64_C(450000))
    return 1U;
#endif
  if      (ncols >= 524288UL)
    cap = 64U;
  else if (ncols >= 327680UL)
    cap = 48U;
  else if (ncols >= 131072UL)
    cap = 32U;
  else if (ncols >= 49152UL)
    cap = 16U;
#if NLA_X86_DEFAULTS
  else if (ncols >= 12288UL ||
           (ncols >= 8192UL && entries >= UINT64_C(900000)))
#else
  else if (ncols >= 24576UL)
#endif
    cap = 8U;
  else
    cap = 4U;
#if !NLA_USE_CSR
  if (cap > 24U)
    cap = 24U;
#endif
  if (cap > NLA_MAX_THREADS)
    cap = NLA_MAX_THREADS;
  return requested < cap ? requested : cap;
}
#endif

/* The serial kernels also serve packed matrices and serial-only builds. */
static void nla_solver_inner_product(const nla_matrix_t *matrix,
                                      const nla_vec_t *left,
                                      const nla_vec_t *right,
                                      nla_vec_t *RESTRICT product,
                                      nla_vec_t *RESTRICT table) {
#ifdef PSIQS
  if (matrix->pool != NULL) {
    nla_pool_inner_product(matrix->pool, left, right, product);
    return;
  }
#endif
  nla_inner_product(left, right, product, matrix->ncols, table);
}

static void nla_solver_vector_acc(const nla_matrix_t *matrix,
                                   const nla_vec_t *RESTRICT vector,
                                   const nla_vec_t *RESTRICT small,
                                   nla_vec_t *RESTRICT output,
                                   nla_vec_t mask,
                                   nla_vec_t *RESTRICT table) {
#ifdef PSIQS
  if (matrix->pool != NULL) {
    nla_precompute_small(small, table);
    nla_pool_vector_acc(matrix->pool, vector, output, mask, table);
    return;
  }
#endif
  nla_vector_small_mask_acc(vector, small, output, matrix->ncols, mask, table);
}

static void nla_matrix_mul_symmetric(const nla_matrix_t *matrix,
                                     const nla_vec_t *RESTRICT input,
                                     nla_vec_t *RESTRICT output,
                                     nla_vec_t *RESTRICT row_scratch,
                                     nla_vec_t *RESTRICT table) {
#ifdef PSIQS
  if (matrix->pool != NULL) {
    nla_pool_mul_symmetric(matrix->pool, input, output, row_scratch, table);
    return;
  }
#endif
  nla_matrix_mul(matrix, input, row_scratch, table);
  nla_matrix_mul_transpose(matrix, row_scratch, output, table);
}

/* Montgomery, Section 8, Figure 1: select a maximal nonsingular submatrix.
 * Previously selected columns go last, prioritizing those omitted before.
 * Return the selected submatrix's inverse embedded in an NLA_VBITS square
 * matrix, with zeros elsewhere; the full input matrix need not be invertible. */
static unsigned int nla_find_nonsingular(const nla_vec_t *input,
                                         unsigned int *selected,
                                         const unsigned int *previous,
                                         unsigned int previous_count,
                                         nla_vec_t *inverse) {
  nla_vec_t augmented[NLA_VBITS][2];
  unsigned int order[NLA_VBITS];
  unsigned char used[NLA_VBITS];
  unsigned int i, j, count = 0;

  if (previous_count > NLA_VBITS)
    return 0;
  memset(used, 0, sizeof(used));
  for (i = 0; i < NLA_VBITS; i++) {
    augmented[i][0] = input[i];
    augmented[i][1] = nla_vec_bit(i);
  }
  for (i = 0; i < previous_count; i++) {
    order[(NLA_VBITS - 1U) - i] = previous[i];
    used[previous[i]] = 1;
  }
  for (i = j = 0; i < NLA_VBITS; i++)
    if (!used[i])
      order[j++] = i;

  for (i = 0; i < NLA_VBITS; i++) {
    unsigned int pivot_column = order[i];
    nla_vec_t *pivot_row = augmented[pivot_column];

    for (j = i; j < NLA_VBITS; j++) {
      nla_vec_t *candidate = augmented[order[j]];
      if (nla_vec_test_bit(candidate[0], pivot_column)) {
        nla_vec_t a = candidate[0], b = candidate[1];
        candidate[0] = pivot_row[0];
        candidate[1] = pivot_row[1];
        pivot_row[0] = a;
        pivot_row[1] = b;
        break;
      }
    }

    if (j < NLA_VBITS) {
      for (j = 0; j < NLA_VBITS; j++) {
        nla_vec_t *candidate = augmented[order[j]];
        if (candidate != pivot_row &&
            nla_vec_test_bit(candidate[0], pivot_column)) {
          candidate[0] = nla_vec_xor(candidate[0], pivot_row[0]);
          candidate[1] = nla_vec_xor(candidate[1], pivot_row[1]);
        }
      }
      selected[count++] = pivot_column;
      continue;
    }

    /* Figure 1's dependent-column case: pivot in the identity half, then
     * zero the row excluded from the embedded inverse. */
    for (j = i; j < NLA_VBITS; j++) {
      nla_vec_t *candidate = augmented[order[j]];
      if (nla_vec_test_bit(candidate[1], pivot_column)) {
        nla_vec_t a = candidate[0], b = candidate[1];
        candidate[0] = pivot_row[0];
        candidate[1] = pivot_row[1];
        pivot_row[0] = a;
        pivot_row[1] = b;
        break;
      }
    }
    if (j == NLA_VBITS)
      return 0;
    for (j = 0; j < NLA_VBITS; j++) {
      nla_vec_t *candidate = augmented[order[j]];
      if (candidate != pivot_row &&
          nla_vec_test_bit(candidate[1], pivot_column)) {
        candidate[0] = nla_vec_xor(candidate[0], pivot_row[0]);
        candidate[1] = nla_vec_xor(candidate[1], pivot_row[1]);
      }
    }
    pivot_row[0] = nla_vec_zero();
    pivot_row[1] = nla_vec_zero();
  }

  for (i = 0; i < NLA_VBITS; i++)
    inverse[i] = augmented[i][1];
  return count;
}

static void nla_transpose_candidates(unsigned long rows,
                                     const nla_vec_t *input,
                                     uint64_t **output) {
  unsigned long row;
  for (row = 0; row < rows; row++) {
    unsigned long word = row >> 6;
    uint64_t mask = NLA_BIT(row & 63UL);
#if NLA_VBITS == 64
    uint64_t bits = input[row];
    while (bits != 0) {
      unsigned int candidate = nla_ctz64(bits);
      output[candidate][word] |= mask;
      bits &= bits - 1;
    }
#else
    uint64_t bits0 = input[row].w[0];
    uint64_t bits1 = input[row].w[1];
    while (bits0 != 0) {
      unsigned int candidate = nla_ctz64(bits0);
      output[candidate][word] |= mask;
      bits0 &= bits0 - 1;
    }
    while (bits1 != 0) {
      unsigned int candidate = nla_ctz64(bits1);
      output[64U + candidate][word] |= mask;
      bits1 &= bits1 - 1;
    }
#endif
  }
}

/*
 * Eliminate the images of 2*NLA_VBITS candidate vectors, applying the same row
 * operations to the candidates themselves.  Every zero-image, nonzero
 * candidate after elimination is an exact dependency of the represented
 * matrix.  Return up to 64 of them in low packed bits of result.
 */
static unsigned int nla_combine_candidates(unsigned long ncols,
                                            unsigned long image_rows,
                                            const nla_vec_t *x,
                                            const nla_vec_t *v,
                                            const nla_vec_t *bx,
                                            const nla_vec_t *bv,
                                            uint64_t *result) {
  const unsigned int candidate_count = 2U * NLA_VBITS;
  unsigned long vector_words = nla_ceil_div(ncols, 64UL);
  unsigned long image_words = nla_ceil_div(image_rows, 64UL);
  uint64_t *vector_store, *image_store;
  uint64_t *vectors[2U * NLA_VBITS], *images[2U * NLA_VBITS];
  uint64_t *dependencies[64];
  unsigned long dependency_pivots[64];
  unsigned int rank = 0, dependency_count = 0;
  unsigned int i, j;
  unsigned long bit_position, column, word;

  if (vector_words != 0 &&
      candidate_count > (size_t)-1 / sizeof(uint64_t) / vector_words)
    croak("lanczos: candidate vector size overflow");
  if (image_words != 0 &&
      candidate_count > (size_t)-1 / sizeof(uint64_t) / image_words)
    croak("lanczos: candidate image size overflow");
  vector_store = (uint64_t *)nla_calloc(
      (size_t)candidate_count * vector_words, sizeof(*vector_store));
  image_store = (uint64_t *)nla_calloc(
      (size_t)candidate_count * image_words, sizeof(*image_store));
  for (i = 0; i < candidate_count; i++) {
    vectors[i] = vector_store + (size_t)i * vector_words;
    images[i] = image_store + (size_t)i * image_words;
  }

  nla_transpose_candidates(ncols, x, vectors);
  nla_transpose_candidates(ncols, v, vectors + NLA_VBITS);
  nla_transpose_candidates(image_rows, bx, images);
  nla_transpose_candidates(image_rows, bv, images + NLA_VBITS);

  for (bit_position = 0;
       bit_position < image_rows && rank < candidate_count;
       bit_position++) {
    unsigned long pivot_word = bit_position >> 6;
    uint64_t pivot_bit = NLA_BIT(bit_position & 63UL);
    for (j = rank; j < candidate_count; j++)
      if (images[j][pivot_word] & pivot_bit)
        break;
    if (j == candidate_count)
      continue;
    if (j != rank) {
      uint64_t *temporary = images[rank];
      images[rank] = images[j];
      images[j] = temporary;
      temporary = vectors[rank];
      vectors[rank] = vectors[j];
      vectors[j] = temporary;
    }
    for (j = rank + 1U; j < candidate_count; j++) {
      if (images[j][pivot_word] & pivot_bit) {
        for (word = 0; word < image_words; word++)
          images[j][word] ^= images[rank][word];
        for (word = 0; word < vector_words; word++)
          vectors[j][word] ^= vectors[rank][word];
      }
    }
    rank++;
  }

  /* The zero-image candidates need not themselves be independent.  Reduce
   * them once more so all returned bits represent a useful basis vector. */
  for (i = rank; i < candidate_count && dependency_count < 64U; i++) {
    for (j = 0; j < dependency_count; j++) {
      unsigned long pivot = dependency_pivots[j];
      if (vectors[i][pivot >> 6] & NLA_BIT(pivot & 63UL))
        for (word = 0; word < vector_words; word++)
          vectors[i][word] ^= dependencies[j][word];
    }
    for (word = 0; word < vector_words; word++) {
      if (vectors[i][word] != 0) {
        dependency_pivots[dependency_count] =
            word * 64UL + nla_ctz64(vectors[i][word]);
        break;
      }
    }
    if (word == vector_words)
      continue;
    dependencies[dependency_count] = vectors[i];
    dependency_count++;
  }

  memset(result, 0, (size_t)ncols * sizeof(*result));
  for (i = 0; i < dependency_count; i++) {
    for (column = 0; column < ncols; column++) {
      if (dependencies[i][column >> 6] & NLA_BIT(column & 63UL))
        result[column] |= NLA_BIT(i);
    }
  }

  free(image_store);
  free(vector_store);
  return dependency_count;
}

static int nla_verify_input_matrix(const nla_matrix_t *matrix,
                                   const uint64_t *dependencies) {
  uint64_t *parity = (uint64_t *)nla_calloc((size_t)matrix->input_rows,
                                             sizeof(*parity));
  unsigned long column, row, i;
  int valid = 1;
  for (column = 0; column < matrix->ncols; column++) {
    const la_col_t *c = matrix->cols + column;
    uint64_t bits = dependencies[column];
    if (bits == 0)
      continue;
    for (i = 0; i < c->weight; i++)
      parity[c->data[i]] ^= bits;
    for (row = 0; row < matrix->input_dense_rows; row++)
      if (nla_input_dense_bit(c, row))
        parity[row] ^= bits;
  }
  for (row = 0; row < matrix->input_rows; row++) {
    if (parity[row] != 0) {
      valid = 0;
      break;
    }
  }
  free(parity);
  return valid;
}

static int nla_all_zero(const nla_vec_t *matrix) {
  unsigned int i;
  for (i = 0; i < NLA_VBITS; i++)
    if (!nla_vec_is_zero(matrix[i]))
      return 0;
  return 1;
}

static double nla_wall_now(void) {
#ifdef CLOCK_MONOTONIC
  struct timespec now;
  if (clock_gettime(CLOCK_MONOTONIC, &now) == 0)
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
  return -1.0;
#else
  time_t now = time(NULL);
  return now == (time_t)-1 ? -1.0 : (double)now;
#endif
}

typedef struct {
  double started;
  double next_report;
  double prev_time;
  double rate;
  unsigned long prev_dim;
  unsigned long target;
  const char *label;
} nla_progress_t;

static void nla_progress_init(nla_progress_t *p, const char *label,
                              unsigned long target, int verbose) {
  double now = verbose > 1 ? nla_wall_now() : -1.0;
  p->started = now;
  p->next_report = now >= 0.0 ? now + NLA_PROGRESS_SECONDS : -1.0;
  p->prev_time = now;
  p->rate = 0.0;
  p->prev_dim = 0UL;
  p->target = target;
  p->label = label;
}

static void nla_progress_report(nla_progress_t *p, unsigned long iteration,
                                unsigned long dim) {
  double now, elapsed, dt, pct;
  unsigned long ddim;
  char eta_buf[48];

  if (p->started < 0.0 || (iteration & 7UL) != 0)
    return;
  now = nla_wall_now();
  if (now < p->next_report)
    return;

  elapsed = now - p->started;
  dt = now - p->prev_time;
  ddim = dim >= p->prev_dim ? dim - p->prev_dim : 0UL;
  if (dt > 0.0 && ddim > 0UL) {
    double inst = (double)ddim / dt;
    /* Half-life EWMA over 60s windows: smooths single-minute jitter while
     * tracking thermal throttling within ~2-3 intervals. */
    p->rate = p->rate > 0.0 ? (0.5 * inst + 0.5 * p->rate) : inst;
  }
  p->prev_time = now;
  p->prev_dim = dim;
  p->next_report = now + NLA_PROGRESS_SECONDS;

  pct = p->target > 0UL ? 100.0 * (double)dim / (double)p->target : 0.0;
  if (pct > 100.0)
    pct = 100.0;

  eta_buf[0] = '\0';
  if (p->rate > 0.0 && p->target > dim) {
    double rem = (double)(p->target - dim) / p->rate;
    if (rem > 0.0 && rem < 1e12) {
      unsigned long eta_s = (unsigned long)(rem + 0.5);
      if (eta_s >= 3600UL) {
        unsigned long eta_m = (eta_s + 30UL) / 60UL;
        sprintf(eta_buf, ", ETA %luh %02lum", eta_m / 60UL, eta_m % 60UL);
      } else if (eta_s >= 60UL) {
        sprintf(eta_buf, ", ETA %lum %02lus", eta_s / 60UL, eta_s % 60UL);
      } else {
        sprintf(eta_buf, ", ETA %lus", eta_s);
      }
    }
  }

  printf("# siqs Lanczos%s %.0f s: %lu/%lu dims (%.1f%%, %lu iters%s)\n",
         p->label, elapsed, dim, p->target, pct, iteration, eta_buf);
  fflush(stdout);
}

static uint64_t *nla_block_lanczos_once(const nla_matrix_t *matrix,
                                        uint64_t *rng_state,
                                        uint64_t *result_mask, int verbose,
                                        la_lanczos_stats_t *stats) {
  nla_vec_t *v[3], *vnext, *x, *initial;
  nla_vec_t *row_scratch, *table;
  nla_vec_t winv_store[3][NLA_VBITS], vt_a_v_store[2][NLA_VBITS];
  nla_vec_t vt_a2_v_store[2][NLA_VBITS], vt_v0_store[4][NLA_VBITS];
  nla_vec_t *winv[3], *vt_a_v[2], *vt_a2_v[2], *vt_v0[3], *vt_v0_next;
  nla_vec_t d[NLA_VBITS], e[NLA_VBITS], f[NLA_VBITS], temporary[NLA_VBITS];
  unsigned int selected[2][NLA_VBITS];
  unsigned int dim0 = 0, dim1 = NLA_VBITS;
  nla_vec_t mask0 = nla_vec_zero(), mask1 = nla_vec_ones();
  unsigned long i, iteration = 0, dimensions_solved = 0;
  unsigned long active_iter_rows = matrix->active_rows - matrix->post_rows;
  unsigned long rank_bound = active_iter_rows < matrix->ncols
                               ? active_iter_rows : matrix->ncols;
  nla_progress_t prog;
  int failed = 0;

  *result_mask = 0;
  winv[0] = winv_store[0]; winv[1] = winv_store[1];
  winv[2] = winv_store[2];
  vt_a_v[0] = vt_a_v_store[0]; vt_a_v[1] = vt_a_v_store[1];
  vt_a2_v[0] = vt_a2_v_store[0]; vt_a2_v[1] = vt_a2_v_store[1];
  vt_v0[0] = vt_v0_store[0]; vt_v0[1] = vt_v0_store[1];
  vt_v0[2] = vt_v0_store[2]; vt_v0_next = vt_v0_store[3];
  memset(winv_store, 0, sizeof(winv_store));
  memset(vt_a_v_store, 0, sizeof(vt_a_v_store));
  memset(vt_a2_v_store, 0, sizeof(vt_a2_v_store));
  memset(vt_v0_store, 0, sizeof(vt_v0_store));
  for (i = 0; i < (unsigned long)NLA_VBITS; i++)
    selected[1][i] = (unsigned int)i;

  v[0] = (nla_vec_t *)nla_malloc((size_t)matrix->ncols, sizeof(*v[0]));
  v[1] = (nla_vec_t *)nla_calloc((size_t)matrix->ncols, sizeof(*v[1]));
  v[2] = (nla_vec_t *)nla_calloc((size_t)matrix->ncols, sizeof(*v[2]));
  vnext = (nla_vec_t *)nla_malloc((size_t)matrix->ncols, sizeof(*vnext));
  x = (nla_vec_t *)nla_malloc((size_t)matrix->ncols, sizeof(*x));
  initial = (nla_vec_t *)nla_malloc((size_t)matrix->ncols, sizeof(*initial));
  row_scratch = (nla_vec_t *)nla_malloc((size_t)matrix->iteration_rows,
                                        sizeof(*row_scratch));
  {
    size_t table_slabs = matrix->dense_slabs != 0 ? (size_t)matrix->dense_slabs
                                                  : 1U;
    if (table_slabs < (size_t)NLA_VWORDS)
      table_slabs = (size_t)NLA_VWORDS;
    if (table_slabs > (size_t)-1 / (8U * 256U))
      croak("lanczos: table size overflow");
    table = (nla_vec_t *)nla_malloc(table_slabs * (8U * 256U), sizeof(*table));
  }

  /* Store X-Y directly: start with random Y and XOR in equation (20)'s terms.
   * With A = B^T B, v[0] and initial start as V_0 = AY (Section 7). */
  for (i = 0; i < matrix->ncols; i++)
    x[i] = nla_vec_rand(rng_state);
  nla_matrix_mul_symmetric(matrix, x, v[0], row_scratch, table);
  memcpy(initial, v[0], (size_t)matrix->ncols * sizeof(*initial));

  nla_progress_init(&prog, "", rank_bound, verbose);
  for (;;) {
    nla_vec_t *swap;
    nla_progress_report(&prog, iteration, dimensions_solved);
    iteration++;
    nla_matrix_mul_symmetric(matrix, v[0], vnext, row_scratch, table);
    nla_solver_inner_product(matrix, v[0], vnext, vt_a_v[0], table);
    if (nla_all_zero(vt_a_v[0]))
      break;
    nla_solver_inner_product(matrix, vnext, vnext, vt_a2_v[0], table);

    dim0 = nla_find_nonsingular(vt_a_v[0], selected[0], selected[1],
                                dim1, winv[0]);
    if (dim0 == 0) {
      failed = 1;
      break;
    }
    mask0 = nla_vec_zero();
    for (i = 0; i < dim0; i++)
      mask0 = nla_vec_set_bit(mask0, selected[0][i]);

    /* Heuristic also used by msieve: relax full-column coverage once the
     * accumulated dimension reaches the rank bound minus one block.
     * Recovered dependencies are verified against the original matrix. */
    if (rank_bound > (unsigned long)NLA_VBITS &&
        dimensions_solved < rank_bound - (unsigned long)NLA_VBITS &&
        !nla_vec_is_ones(nla_vec_or(mask0, mask1))) {
      failed = 1;
      break;
    }
    dimensions_solved += dim0;

    /* Section 9 replaces V_i^T V_0 inner products with a small-matrix
     * recurrence after the first three iterations. */
    if (iteration <= 3)
      nla_solver_inner_product(matrix, v[0], initial, vt_v0[0], table);

    /* Equations (18)-(19): form D/E/F and advance V_{i+1}.  Over GF(2),
     * subtraction is XOR; mask0 represents the diagonal S_i S_i^T. */
    for (i = 0; i < (unsigned long)NLA_VBITS; i++)
      d[i] = nla_vec_xor(vt_a_v[0][i], nla_vec_and(vt_a2_v[0][i], mask0));
    nla_small_multiply(winv[0], d, d, table);
    for (i = 0; i < (unsigned long)NLA_VBITS; i++)
      d[i] = nla_vec_flip_bit(d[i], (unsigned int)i);
    nla_solver_vector_acc(matrix, v[0], d, vnext, mask0, table);
    nla_small_transpose(d, temporary);
    nla_small_multiply(temporary, vt_v0[0], vt_v0_next, table);

    nla_small_multiply(winv[1], vt_a_v[0], e, table);
    for (i = 0; i < (unsigned long)NLA_VBITS; i++)
      e[i] = nla_vec_and(e[i], mask0);
    nla_solver_vector_acc(matrix, v[1], e, vnext, nla_vec_ones(), table);
    nla_small_transpose(e, temporary);
    nla_small_multiply(temporary, vt_v0[1], e, table);
    for (i = 0; i < (unsigned long)NLA_VBITS; i++)
      vt_v0_next[i] = nla_vec_xor(vt_v0_next[i], e[i]);

    if (!nla_vec_is_ones(mask1)) {
      nla_small_multiply(vt_a_v[1], winv[1], f, table);
      for (i = 0; i < (unsigned long)NLA_VBITS; i++)
        f[i] = nla_vec_flip_bit(f[i], (unsigned int)i);
      nla_small_multiply(winv[2], f, f, table);
      for (i = 0; i < (unsigned long)NLA_VBITS; i++)
        temporary[i] = nla_vec_and(mask0,
            nla_vec_xor(vt_a_v[1][i], nla_vec_and(vt_a2_v[1][i], mask1)));
      nla_small_multiply(f, temporary, f, table);
      nla_solver_vector_acc(matrix, v[2], f, vnext, nla_vec_ones(), table);
      nla_small_transpose(f, temporary);
      nla_small_multiply(temporary, vt_v0[2], f, table);
      for (i = 0; i < (unsigned long)NLA_VBITS; i++)
        vt_v0_next[i] = nla_vec_xor(vt_v0_next[i], f[i]);
    }

    /* Accumulate equation (20)'s next term into X-Y. */
    nla_small_multiply(winv[0], vt_v0[0], d, table);
    nla_solver_vector_acc(matrix, v[0], d, x, nla_vec_ones(), table);

    swap = v[2]; v[2] = v[1]; v[1] = v[0]; v[0] = vnext; vnext = swap;
    swap = winv[2]; winv[2] = winv[1]; winv[1] = winv[0]; winv[0] = swap;
    swap = vt_v0[2]; vt_v0[2] = vt_v0[1]; vt_v0[1] = vt_v0[0];
    vt_v0[0] = vt_v0_next; vt_v0_next = swap;
    swap = vt_a_v[1]; vt_a_v[1] = vt_a_v[0]; vt_a_v[0] = swap;
    swap = vt_a2_v[1]; vt_a2_v[1] = vt_a2_v[0]; vt_a2_v[0] = swap;
    memcpy(selected[1], selected[0], sizeof(selected[0]));
    dim1 = dim0;
    mask1 = mask0;

    if (iteration == 3) {
      free(initial);
      initial = NULL;
    }
    if (iteration > matrix->ncols + (unsigned long)NLA_VBITS) {
      failed = 1;
      break;
    }
  }

  if (stats != NULL) {
    stats->iterations += (uint64_t)iteration;
    ++stats->attempts;
  }
  if (verbose > 2) {
    printf("# siqs Lanczos attempt %s after %lu iterations (dimension %lu)\n",
           failed ? "failed" : "completed", iteration, dimensions_solved);
    fflush(stdout);
  }

  free(initial);
  free(row_scratch);
  free(vnext);
  free(v[1]);
  free(v[2]);
  if (failed) {
    free(table);
    free(x);
    free(v[0]);
    return NULL;
  }

  {
    nla_vec_t *bx = (nla_vec_t *)nla_calloc((size_t)matrix->image_rows,
                                            sizeof(*bx));
    nla_vec_t *bv = (nla_vec_t *)nla_calloc((size_t)matrix->image_rows,
                                            sizeof(*bv));
    nla_vec_t post_x[64], post_v[64];
    uint64_t *result;
    unsigned int dependencies;
    uint64_t actual_mask = 0;

    /* Section 7 recovery: Z = [X-Y, V_m], with images BZ = [bx, bv]. */
    nla_matrix_mul(matrix, x, bx, table);
    nla_matrix_mul(matrix, v[0], bv, table);
    /* Restore the deferred row constraints before eliminating BZ. */
    if (matrix->post_rows != 0) {
      nla_u64_inner_product(matrix->post_bits, x, post_x,
                            matrix->ncols, table);
      nla_u64_inner_product(matrix->post_bits, v[0], post_v,
                            matrix->ncols, table);
      memcpy(bx + matrix->iteration_rows, post_x,
             matrix->post_rows * sizeof(*post_x));
      memcpy(bv + matrix->iteration_rows, post_v,
             matrix->post_rows * sizeof(*post_v));
    }
    free(table);
#if NLA_VBITS == 64
    result = x;
#else
    result = (uint64_t *)nla_malloc((size_t)matrix->ncols, sizeof(*result));
#endif
    dependencies = nla_combine_candidates(matrix->ncols,
                                           matrix->image_rows,
                                           x, v[0], bx, bv, result);
    free(bv);
    free(bx);
    free(v[0]);
#if NLA_VBITS != 64
    free(x);
#endif

    if (dependencies == 0) {
      free(result);
      return NULL;
    }
    for (i = 0; i < matrix->ncols; i++)
      actual_mask |= result[i];
    if (actual_mask == 0) {
      free(result);
      return NULL;
    }
    if (!nla_verify_input_matrix(matrix, result))
      croak("lanczos: computed dependencies failed verification");
    *result_mask = actual_mask;
    return result;
  }
}

#if NLA_USE_METAL
#include "mlanczos_inc.c"
#elif NLA_USE_VULKAN
#include "vlanczos_inc.c"
#endif

static uint64_t *nla_block_lanczos(unsigned long nrows,
                                  unsigned long dense_rows,
                                  unsigned long ncols,
                                  const la_col_t *cols,
                                  uint64_t seed,
                                  uint64_t *mask,
                                  unsigned int post_rows,
                                  int verbose, uint32_t nthreads,
                                  la_lanczos_stats_t *stats) {
  nla_matrix_t matrix;
  uint64_t *result = NULL;
  uint64_t rng_state = seed;
  uint32_t actual_threads = 1U;
  unsigned int attempt;

  if (verbose < 0)
    verbose = 0;
  if (stats != NULL)
    memset(stats, 0, sizeof(*stats));
  *mask = 0;
  if (ncols == 0)
    return NULL;
  if (dense_rows > nrows)
    croak("lanczos: dense row count exceeds matrix row count");
  if (nrows > UINT32_MAX || ncols > UINT32_MAX)
    croak("lanczos: matrix dimensions exceed internal index range");
#ifdef PSIQS
  if (nthreads > 1U && NLA_MAX_THREADS > 1U)
    nthreads = nla_max_threads_for_size(ncols,
                  nla_input_entries(ncols, dense_rows, cols), nthreads);
  else
    nthreads = 1U;
#else
  nthreads = 1U;
#endif
#if NLA_USE_METAL
  {
    int want_metal = nla_metal_want_auto(ncols, nthreads);
    nla_matrix_init(&matrix, nrows, dense_rows, ncols, cols, post_rows,
                    (want_metal && nthreads <= 1U) ? 2U : nthreads, verbose);
    if (want_metal && !matrix.packed && matrix.dense_bits != NULL) {
      nla_metal_ctx_t mctx;
      if (nla_metal_init_device(&mctx, verbose)) {
        if (nla_metal_upload_matrix(&mctx, &matrix, verbose)) {
          int hw_error = 0;
          if (stats != NULL)
            stats->threads = 1U;
          if (verbose > 0) {
            printf("# siqs Lanczos%s using Metal GPU\n",
                   post_rows == 0 ? " with all rows" : "");
            fflush(stdout);
          }
          for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
            result = nla_metal_lanczos_once(&matrix, &mctx, &rng_state, mask,
                                            verbose, stats, &hw_error);
            if (result != NULL && *mask != 0)
              break;
            free(result);
            result = NULL;
            if (hw_error)
              break;
            if (verbose > 0) {
              if (attempt + 1U < NLA_MAX_ATTEMPTS)
                printf("# siqs Lanczos retrying after attempt %u\n", attempt + 1U);
              else
                printf("# siqs Lanczos exhausted %u attempts\n", NLA_MAX_ATTEMPTS);
              fflush(stdout);
            }
          }
          nla_metal_ctx_destroy(&mctx);
          if (!hw_error) {
            nla_matrix_clear(&matrix);
            return result;
          }
          if (verbose > 0) {
            printf("# siqs Lanczos Metal GPU error; falling back to CPU\n");
            fflush(stdout);
          }
          rng_state = seed;
          if (stats != NULL)
            memset(stats, 0, sizeof(*stats));
        } else {
          nla_metal_ctx_destroy(&mctx);
        }
      }
    }
  }
#elif NLA_USE_VULKAN
  {
    int want_vk = nla_vk_want_auto(ncols, nthreads);
    nla_matrix_init(&matrix, nrows, dense_rows, ncols, cols, post_rows,
                    (want_vk && nthreads <= 1U) ? 2U : nthreads, verbose);
    if (want_vk && !matrix.packed && matrix.dense_bits != NULL) {
      nla_vk_ctx_t vctx;
      if (nla_vk_init_device(&vctx, verbose)) {
        if (nla_vk_upload_matrix(&vctx, &matrix, verbose)) {
          int hw_error = 0;
          if (stats != NULL)
            stats->threads = 1U;
          if (verbose > 0) {
            printf("# siqs Lanczos%s using Vulkan GPU\n",
                   post_rows == 0 ? " with all rows" : "");
            fflush(stdout);
          }
          for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
            result = nla_vk_lanczos_once(&matrix, &vctx, &rng_state, mask,
                                         verbose, stats, &hw_error);
            if (result != NULL && *mask != 0)
              break;
            free(result);
            result = NULL;
            if (hw_error)
              break;
            if (verbose > 0) {
              if (attempt + 1U < NLA_MAX_ATTEMPTS)
                printf("# siqs Lanczos retrying after attempt %u\n", attempt + 1U);
              else
                printf("# siqs Lanczos exhausted %u attempts\n", NLA_MAX_ATTEMPTS);
              fflush(stdout);
            }
          }
          nla_vk_ctx_destroy(&vctx);
          if (!hw_error) {
            nla_matrix_clear(&matrix);
            return result;
          }
          if (verbose > 0) {
            printf("# siqs Lanczos Vulkan GPU error; falling back to CPU\n");
            fflush(stdout);
          }
          rng_state = seed;
          if (stats != NULL)
            memset(stats, 0, sizeof(*stats));
        } else {
          nla_vk_ctx_destroy(&vctx);
        }
      }
    }
  }
#else
  nla_matrix_init(&matrix, nrows, dense_rows, ncols, cols, post_rows,
                    nthreads, verbose);
#endif
#ifdef PSIQS
  matrix.pool = nla_pool_create(&matrix, nthreads);
  if (matrix.pool != NULL)
    actual_threads = matrix.pool->nthreads;
#endif
  if (stats != NULL)
    stats->threads = actual_threads;
  if (verbose > 0) {
    printf("# siqs Lanczos%s using %u thread%s\n",
           post_rows == 0 ? " with all rows" : "", actual_threads,
           actual_threads == 1U ? "" : "s");
    fflush(stdout);
  }
  for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
    result = nla_block_lanczos_once(&matrix, &rng_state, mask, verbose, stats);
    if (result != NULL && *mask != 0)
      break;
    free(result);
    result = NULL;
    if (verbose > 0) {
      if (attempt + 1U < NLA_MAX_ATTEMPTS)
        printf("# siqs Lanczos retrying after attempt %u\n", attempt + 1U);
      else
        printf("# siqs Lanczos exhausted %u attempts\n", NLA_MAX_ATTEMPTS);
      fflush(stdout);
    }
  }
#ifdef PSIQS
  nla_pool_destroy(matrix.pool);
#endif
  nla_matrix_clear(&matrix);
  return result;
}

uint64_t *la_block_lanczos_report(unsigned long nrows,
                                  unsigned long dense_rows,
                                  unsigned long ncols,
                                  const la_col_t *cols,
                                  uint64_t seed, uint64_t *mask,
                                  int retain_all_rows, int verbose,
                                  uint32_t nthreads,
                                  la_lanczos_stats_t *stats) {
  return nla_block_lanczos(nrows, dense_rows, ncols, cols, seed, mask,
                           retain_all_rows ? 0U : NLA_POST_ROWS, verbose,
                           nthreads, stats);
}

uint64_t *la_block_lanczos(unsigned long nrows,
                           unsigned long dense_rows,
                           unsigned long ncols,
                           la_col_t *cols,
                           uint64_t seed,
                           uint64_t *mask, int verbose) {
  return la_block_lanczos_report(nrows, dense_rows, ncols, cols, seed, mask,
                                  0, verbose, 1U, NULL);
}

uint64_t *la_block_lanczos_wide(unsigned long nrows,
                                unsigned long dense_rows,
                                unsigned long ncols,
                                la_col_t *cols,
                                uint64_t seed,
                                uint64_t *mask, int verbose) {
  return la_block_lanczos_report(nrows, dense_rows, ncols, cols, seed, mask,
                                  1, verbose, 1U, NULL);
}

#ifdef PSIQS
uint64_t *la_block_lanczos_threaded(unsigned long nrows,
                                    unsigned long dense_rows,
                                    unsigned long ncols,
                                    la_col_t *cols,
                                    uint64_t seed,
                                    uint64_t *mask,
                                    int retain_all_rows, int verbose,
                                    uint32_t nthreads) {
  return la_block_lanczos_report(nrows, dense_rows, ncols, cols, seed, mask,
                                  retain_all_rows, verbose, nthreads, NULL);
}
#endif
