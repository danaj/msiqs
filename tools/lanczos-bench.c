/*
 * Standalone block-Lanczos scaling benchmark.  See README-lanczos-bench.txt.
 * Uses synthetic QS-like columns (generator v3) or a supplied reduced matrix
 * file.  Including the solver exposes its actual pool size and unchanged
 * recurrence; no instrumentation or benchmark hooks are needed in production
 * sources.
 *
 * cc -O3 -march=native -falign-loops=32 -DPSIQS -pthread \
 *    -o bench-lanczos tools/lanczos-bench.c -lm
 * Copyright (c) 2026 Dana Jacobsen. See LICENSE for redistribution terms.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifdef __APPLE__
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#endif
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#if !defined(PSIQS)
#error "Build bench-lanczos with -DPSIQS -pthread"
#endif
/* --force-threads may explore beyond the production policy and pool cap.
 * This does not change the solver cap in the SIQS and parallel builds. */
#ifndef NLA_MAX_THREADS
#define NLA_MAX_THREADS 256U
#endif
#include "../lanczos.c"

#include "lanczos-bench-matrix.h"

#define BENCH_MAX_THREAD_LIST 64U
#define BENCH_METAL_THREADS 0U

static int bench_verbose;
static int bench_force_threads;

typedef struct {
  uint32_t requested, effective, attempts, dependencies;
  int packed, metal;
  double wall, cpu;
} bench_result_t;

typedef struct {
  const char *name;
  uint32_t rows;
  uint32_t weight;
} bench_preset_t;

/* Observed reduced-matrix dimensions and mean total entries/column from real
 * SIQS captures (rsa100..rsa140) and a 3LP rsa150 run. */
static const bench_preset_t bench_presets[] = {
  { "rsa100",   81930U,  72U },
  { "rsa110",  154629U, 306U },
  { "rsa120",  376283U, 360U },
  { "rsa130",  678868U, 502U },
  { "rsa140", 1090491U, 661U },
  { "rsa150", 1440000U, 870U }
};

static uint64_t bench_splitmix64(uint64_t *state) {
  uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31);
}

static double bench_u01(uint64_t *state) {
  return ((double)(bench_splitmix64(state) >> 11) + 0.5) *
         (1.0 / 9007199254740992.0);
}

static int bench_compare_u32(const void *a, const void *b) {
  uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
  return x < y ? -1 : x != y;
}
static int bench_compare_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return x < y ? -1 : x != y;
}
static double bench_median(double *values, uint32_t count) {
  qsort(values, count, sizeof(*values), bench_compare_double);
  return count % 2U ? values[count / 2U]
       : 0.5 * (values[count / 2U - 1U] + values[count / 2U]);
}
static double bench_wall(void) {
  struct timespec now;
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
    croak("bench-lanczos: clock_gettime failed: %s", strerror(errno));
  return (double)now.tv_sec + (double)now.tv_nsec / 1e9;
}
static double bench_cpu(void) {
  struct rusage usage;
  if (getrusage(RUSAGE_SELF, &usage) != 0)
    croak("bench-lanczos: getrusage failed: %s", strerror(errno));
  return (double)usage.ru_utime.tv_sec + (double)usage.ru_stime.tv_sec
       + ((double)usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6;
}

static unsigned int bench_log2(uint32_t value) {
  unsigned int bit = 0;
  while ((value >>= 1) != 0) bit++;
  return bit;
}

/* Approximate mean total entries/column as a function of matrix rows,
 * piecewise-linearly fitted to captured 2LP (d80, RSA-100) and 3LP
 * (RSA-110 through RSA-150) SIQS reduced matrices. */
static uint32_t bench_default_weight(uint32_t rows) {
  static const uint32_t anchor_rows[] = {
    10000U, 33000U, 81930U, 154629U, 376283U, 678868U, 1090491U, 1440000U
  };
  static const double anchor_weight[] = {
    40.0,   58.0,   72.0,   306.0,   360.0,   502.0,   661.0,   870.0
  };
  const size_t n = sizeof(anchor_rows) / sizeof(anchor_rows[0]);
  double w;
  size_t i;
  uint32_t result, max_w;
  if (rows <= anchor_rows[0]) {
    w = anchor_weight[0];
  } else if (rows >= anchor_rows[n - 1U]) {
    w = anchor_weight[n - 1U] +
        60.0 * log((double)rows / (double)anchor_rows[n - 1U]) / log(2.0);
  } else {
    w = anchor_weight[0];
    for (i = 1; i < n; i++) {
      if (rows <= anchor_rows[i]) {
        double t = (double)(rows - anchor_rows[i - 1U]) /
                   (double)(anchor_rows[i] - anchor_rows[i - 1U]);
        w = anchor_weight[i - 1U] +
            t * (anchor_weight[i] - anchor_weight[i - 1U]);
        break;
      }
    }
  }
  result = (uint32_t)(w + 0.5);
  max_w = rows / 2U;
  if (result > max_w) result = max_w;
  if (result < 4U) result = 4U;
  return result;
}

/* Default dense head + SIQS A-factor plateau width (~1.7 * sqrt(rows),
 * matching the measured ~488/678/1025/1362/1736 cliffs on RSA-100..140). */
static uint32_t bench_default_head(uint32_t rows) {
  uint32_t limit = rows / 4U;
  uint32_t h = (uint32_t)(1.7 * sqrt((double)rows) + 0.5);
  if (h < 64U) h = 64U;
  if (h > limit) h = limit;
  return h;
}

/* Column-weight intensity multiplier: blends 2LP skew (sd/mean ~0.57 at
 * weight <= 100) into heavy-tailed 3LP cycle skew (sd/mean ~1.15 at
 * weight >= 250). */
static double bench_col_multiplier(uint64_t *rng, double alpha) {
  double u1 = bench_u01(rng);
  double u2 = bench_u01(rng);
  double m2 = 0.35 + 2.6 * u1 * u2;
  double m3;
  if (alpha <= 0.0) return m2;
  m3 = 0.07 + 0.93 * (-log(u1)) * (0.25 + 1.5 * u2 * u2) / 0.75;
  if (m3 > 10.0) m3 = 10.0;
  if (alpha >= 1.0) return m3;
  return (1.0 - alpha) * m2 + alpha * m3;
}

static double bench_head48_prob(uint32_t row, double mult, double scale) {
  double p = row < 4U  ? 0.50 :
             row < 16U ? (0.25 + 0.14 * mult) :
             row < 32U ? (0.10 + 0.17 * mult) :
                         (0.05 + 0.16 * mult);
  p *= scale;
  return p > 0.50 ? 0.50 : p;
}

typedef struct {
  uint32_t rows, count, head, tail, head48, plat_span, seed;
  unsigned int low_bit, levels;
  double alpha, head48_scale, plat_lambda, tail_coeff;
  la_col_t *cols;
} bench_gen_cfg_t;

typedef struct {
  const bench_gen_cfg_t *cfg;
  pthread_t thread;
  uint32_t col_begin, col_end;
  uint32_t *counts;
  size_t entries;
  uint32_t min_weight, max_weight;
  double weight_squares;
  int oom;
} bench_gen_worker_t;

static void bench_gen_run_worker(bench_gen_worker_t *w) {
  const bench_gen_cfg_t *cfg = w->cfg;
  uint32_t rows = cfg->rows, head = cfg->head, tail = cfg->tail;
  uint32_t head48 = cfg->head48, plat_span = cfg->plat_span;
  uint32_t c, row;
  uint32_t *data = (uint32_t *)malloc((size_t)rows * sizeof(*data));
  uint16_t *marks = (uint16_t *)calloc((size_t)rows, sizeof(*marks));
  uint32_t *counts = (uint32_t *)calloc((size_t)rows, sizeof(*counts));
  uint16_t token = 0;

  w->counts = counts;
  w->entries = 0;
  w->min_weight = UINT32_MAX;
  w->max_weight = 0;
  w->weight_squares = 0.0;
  w->oom = 0;
  if (data == NULL || marks == NULL || counts == NULL) {
    free(data);
    free(marks);
    w->oom = 1;
    return;
  }

  for (c = w->col_begin; c < w->col_end; c++) {
    uint64_t rng = ((uint64_t)cfg->seed * UINT64_C(0x9e3779b97f4a7c15)) ^
                   (((uint64_t)c + UINT64_C(1)) * UINT64_C(0xbf58476d1ce4e5b9));
    double mult = bench_col_multiplier(&rng, cfg->alpha);
    uint32_t n = 0, i;
    uint32_t target_tail, goal;
    uint32_t *col_data;

    if (++token == 0) {
      memset(marks, 0, (size_t)rows * sizeof(*marks));
      token = 1U;
    }

    /* 1. Sparse tail [head..rows): two deterministic coverage hits prevent
     *    empty/singleton rows, followed by 1/r log-bucket + 1/16 uniform. */
    {
      double scaled = cfg->tail_coeff * mult + bench_u01(&rng);
      if (scaled < 2.0) target_tail = 2U;
      else if (scaled >= (double)tail) target_tail = tail;
      else target_tail = (uint32_t)scaled;
    }
    data[n++] = head + c % tail;
    if (tail > 1U) {
      row = head + (uint32_t)(((uint64_t)c + tail / 2U) % tail);
      if (row == data[0]) row = head + (c + 1U) % tail;
      data[n++] = row;
      marks[data[1]] = token;
    }
    marks[data[0]] = token;
    while (n < target_tail) {
      if ((bench_splitmix64(&rng) & 15U) == 0 || tail < rows / 4U) {
        row = head + (uint32_t)(bench_splitmix64(&rng) % tail);
      } else {
        uint32_t sample;
        do {
          uint64_t r64 = bench_splitmix64(&rng);
          unsigned int bit = cfg->low_bit + (unsigned int)(r64 % cfg->levels);
          uint32_t base = (uint32_t)1U << bit;
          sample = base + ((uint32_t)(r64 >> 32) & (base - 1U));
        } while (sample <= head || sample > rows);
        row = sample - 1U;
      }
      if (marks[row] != token) {
        marks[row] = token;
        data[n++] = row;
      }
    }

    /* 2. Ultra-dense head rows [0..head48). */
    for (row = 0; row < head48; row++) {
      if (bench_u01(&rng) < bench_head48_prob(row, mult, cfg->head48_scale))
        data[n++] = row;
    }

    /* 3. SIQS A-factor plateau [48..head): physical mod-2 parity saturation
     *    p(mult) = 0.5 * (1 - exp(-lambda * mult)) sampled uniformly. */
    if (plat_span > 0 && cfg->plat_lambda > 0.0) {
      double p = 0.5 * (1.0 - exp(-cfg->plat_lambda * mult));
      uint32_t k = (uint32_t)((double)plat_span * p + bench_u01(&rng));
      if (k > plat_span / 2U) k = plat_span / 2U;
      goal = n + k;
      while (n < goal) {
        row = 48U + (uint32_t)(bench_splitmix64(&rng) % plat_span);
        if (marks[row] != token) {
          marks[row] = token;
          data[n++] = row;
        }
      }
    }

    qsort(data, n, sizeof(*data), bench_compare_u32);
    col_data = (uint32_t *)malloc((size_t)n * sizeof(*col_data));
    if (col_data == NULL) {
      w->oom = 1;
      break;
    }
    memcpy(col_data, data, (size_t)n * sizeof(*col_data));
    cfg->cols[c].orig = c;
    cfg->cols[c].weight = n;
    cfg->cols[c].data = col_data;
    if (n < w->min_weight) w->min_weight = n;
    if (n > w->max_weight) w->max_weight = n;
    w->weight_squares += (double)n * (double)n;
    w->entries += n;
    for (i = 0; i < n; i++) counts[data[i]]++;
  }

  free(data);
  free(marks);
}

static void *bench_gen_thread_main(void *arg) {
  bench_gen_run_worker((bench_gen_worker_t *)arg);
  return NULL;
}

static uint32_t bench_gen_thread_count(uint32_t count, uint32_t max_req) {
  uint32_t n = max_req;
#ifdef _SC_NPROCESSORS_ONLN
  long online = sysconf(_SC_NPROCESSORS_ONLN);
  if (online > 0 && (uint32_t)online < n) n = (uint32_t)online;
  if (online > 0 && n < (uint32_t)online && max_req == 1U) n = (uint32_t)online;
#endif
  if (count < 16384U) return 1U;
  if (n > 32U) n = 32U;
  if (n < 1U) n = 1U;
  return n;
}

/* Generator v3: models real SIQS reduced matrices across 2LP and 3LP regimes:
 *   - Ultra-dense head [0..48) tapering from 50% down to the plateau level,
 *   - Flat A-factor prime plateau [48..head) (~1.7*sqrt(rows)) with mod-2
 *     parity saturation 0.5*(1 - exp(-lambda * mult)),
 *   - 1/r Zipf sparse tail [head..rows) with 2 deterministic coverage hits,
 *   - Blended 2LP/3LP heavy-tailed column-weight distribution,
 *   - Parallel, per-column deterministic SplitMix64 generation (identical
 *     output regardless of generation thread count). */
static la_col_t *bench_matrix(uint32_t rows, uint32_t count, uint32_t weight,
                              uint32_t head, uint32_t seed,
                              uint32_t gen_threads, size_t *entries) {
  bench_gen_cfg_t cfg;
  bench_gen_worker_t *workers;
  uint32_t *counts;
  uint32_t min_count = UINT32_MAX, max_count = 0, inactive = 0;
  uint32_t min_weight = UINT32_MAX, max_weight = 0;
  uint64_t post_entries = 0, dense_entries = 0, plateau_entries = 0;
  double weight_squares = 0.0;
  double mult_sample[4096];
  double head_budget, raw_head48, actual_head48, actual_plat, tail_target;
  double t0 = bench_wall();
  uint32_t row, t;

  memset(&cfg, 0, sizeof(cfg));
  cfg.rows = rows;
  cfg.count = count;
  cfg.head = head;
  cfg.tail = rows - head;
  cfg.head48 = head < 48U ? head : 48U;
  cfg.plat_span = head > 48U ? head - 48U : 0U;
  cfg.seed = seed;
  cfg.low_bit = bench_log2(head + 1U);
  cfg.levels = bench_log2(rows) - cfg.low_bit + 1U;
  cfg.alpha = weight <= 100U ? 0.0 :
              weight >= 250U ? 1.0 :
              (double)(weight - 100U) / 150.0;

  /* Calibrate head48_scale, plat_lambda, and tail_coeff on 4096 deterministic
   * multiplier samples so actual mean entries/col matches --weight closely. */
  {
    uint64_t cal_rng = UINT64_C(0x243f6a8885a308d3) ^ (uint64_t)seed;
    unsigned int s;
    for (s = 0; s < 4096U; s++)
      mult_sample[s] = bench_col_multiplier(&cal_rng, cfg.alpha);
  }

  head_budget = 0.0;
  if (head > 0U && weight > 4U) {
    /* 2LP (~72/col) places ~62% of entries in [0..head); 3LP (~306..661/col)
     * places ~48% in [0..head), matching multi-slab dense packing shares. */
    double head_frac = 0.62 - 0.14 * cfg.alpha;
    head_budget = head_frac * (double)weight;
    if (head_budget > 0.21 * (double)head + 10.0)
      head_budget = 0.21 * (double)head + 10.0;
    if (head_budget > 0.45 * (double)head)
      head_budget = 0.45 * (double)head;
    if (head_budget > (double)weight - 4.0)
      head_budget = (double)weight - 4.0;
  }

  raw_head48 = 0.0;
  for (row = 0; row < cfg.head48; row++) {
    unsigned int s;
    for (s = 0; s < 4096U; s++)
      raw_head48 += bench_head48_prob(row, mult_sample[s], 1.0);
  }
  raw_head48 /= 4096.0;
  cfg.head48_scale = (raw_head48 > 0.0 && head_budget < raw_head48)
                       ? head_budget / raw_head48 : 1.0;

  actual_head48 = 0.0;
  for (row = 0; row < cfg.head48; row++) {
    unsigned int s;
    for (s = 0; s < 4096U; s++)
      actual_head48 += bench_head48_prob(row, mult_sample[s], cfg.head48_scale);
  }
  actual_head48 /= 4096.0;

  actual_plat = 0.0;
  if (cfg.plat_span > 0U && head_budget > actual_head48) {
    double target_occ = (head_budget - actual_head48) / (double)cfg.plat_span;
    double lo = 0.0, hi = 40.0;
    int iter;
    if (target_occ > 0.45) target_occ = 0.45;
    for (iter = 0; iter < 28; iter++) {
      double mid = 0.5 * (lo + hi);
      double occ = 0.0;
      unsigned int s;
      for (s = 0; s < 4096U; s++)
        occ += 0.5 * (1.0 - exp(-mid * mult_sample[s]));
      occ /= 4096.0;
      if (occ < target_occ) lo = mid; else hi = mid;
    }
    cfg.plat_lambda = 0.5 * (lo + hi);
    for (iter = 0; iter < 4096; iter++)
      actual_plat += 0.5 * (1.0 - exp(-cfg.plat_lambda * mult_sample[iter]));
    actual_plat = (actual_plat / 4096.0) * (double)cfg.plat_span;
  }

  tail_target = (double)weight - actual_head48 - actual_plat;
  if (tail_target < 2.0) tail_target = 2.0;
  if (tail_target > (double)cfg.tail) tail_target = (double)cfg.tail;
  {
    double lo = 0.0, hi = (double)cfg.tail * 4.0;
    int iter;
    for (iter = 0; iter < 28; iter++) {
      double mid = 0.5 * (lo + hi);
      double mean_t = 0.0;
      unsigned int s;
      for (s = 0; s < 4096U; s++) {
        double v = mid * mult_sample[s];
        if (v < 2.0) v = 2.0;
        else if (v > (double)cfg.tail) v = (double)cfg.tail;
        mean_t += v;
      }
      mean_t /= 4096.0;
      if (mean_t < tail_target) lo = mid; else hi = mid;
    }
    cfg.tail_coeff = 0.5 * (lo + hi);
  }

  cfg.cols = (la_col_t *)nla_calloc(count, sizeof(*cfg.cols));
  if (gen_threads > count) gen_threads = count;
  if (gen_threads < 1U) gen_threads = 1U;
  workers = (bench_gen_worker_t *)nla_calloc(gen_threads, sizeof(*workers));
  for (t = 0; t < gen_threads; t++) {
    workers[t].cfg = &cfg;
    workers[t].col_begin = (uint32_t)(((uint64_t)count * t) / gen_threads);
    workers[t].col_end = (uint32_t)(((uint64_t)count * (t + 1U)) / gen_threads);
  }
  for (t = 1; t < gen_threads; t++) {
    if (pthread_create(&workers[t].thread, NULL, bench_gen_thread_main,
                       workers + t) != 0)
      croak("bench-lanczos: failed to create generator thread");
  }
  bench_gen_run_worker(workers);
  for (t = 1; t < gen_threads; t++)
    pthread_join(workers[t].thread, NULL);

  counts = (uint32_t *)nla_calloc(rows, sizeof(*counts));
  *entries = 0;
  for (t = 0; t < gen_threads; t++) {
    if (workers[t].oom)
      croak("bench-lanczos: out of memory generating synthetic matrix");
    if (workers[t].entries > (size_t)-1 - *entries)
      croak("bench-lanczos: matrix weight overflow");
    *entries += workers[t].entries;
    if (workers[t].min_weight < min_weight) min_weight = workers[t].min_weight;
    if (workers[t].max_weight > max_weight) max_weight = workers[t].max_weight;
    weight_squares += workers[t].weight_squares;
    for (row = 0; row < rows; row++) counts[row] += workers[t].counts[row];
    free(workers[t].counts);
  }
  free(workers);

  for (row = 0; row < rows; row++) {
    if (counts[row] == 0) inactive++;
    if (counts[row] < min_count) min_count = counts[row];
    if (counts[row] > max_count) max_count = counts[row];
  }
  printf("Synthetic matrix: %u rows x %u columns, %lu entries (%.2f/column; generated in %.2fs with %uT)\n",
         rows, count, (unsigned long)*entries, (double)*entries / count,
         bench_wall() - t0, gen_threads);
  printf("Row incidence: min %u, max %u, unused %u; head+plateau %u rows; seed %u\n",
         min_count, max_count, inactive, head, seed);
  qsort(counts, rows, sizeof(*counts), bench_compare_u32);
  {
    uint32_t report_end = head > 112U ? head : 112U;
    for (row = 0; row < rows && row < report_end; row++) {
      uint32_t deg = counts[rows - 1U - row];
      if (row < 48U) post_entries += deg;
      else if (row < 112U) dense_entries += deg;
      if (row >= 48U && row < head) plateau_entries += deg;
    }
  }
  {
    double mean = (double)*entries / count;
    double variance = weight_squares / count - mean * mean;
    if (head > 48U) {
      printf("Generator v3: column weights %u..%u, SD %.2f (SD/mean %.2f); ranked rows 0..47 %.2f/col, 48..111 %.2f/col, 48..%u %.2f/col\n",
             min_weight, max_weight, sqrt(variance > 0 ? variance : 0),
             mean > 0 ? sqrt(variance > 0 ? variance : 0) / mean : 0.0,
             (double)post_entries / count, (double)dense_entries / count,
             head - 1U, (double)plateau_entries / count);
    } else {
      printf("Generator v3: column weights %u..%u, SD %.2f (SD/mean %.2f); ranked rows 0..47 %.2f/col, 48..111 %.2f/col\n",
             min_weight, max_weight, sqrt(variance > 0 ? variance : 0),
             mean > 0 ? sqrt(variance > 0 ? variance : 0) / mean : 0.0,
             (double)post_entries / count, (double)dense_entries / count);
    }
  }
  /* This is the column ordering passed to Lanczos after la_reduce_matrix. */
  qsort(cfg.cols, count, sizeof(*cfg.cols), nla_compare_columns);
  free(counts);
  return cfg.cols;
}

/* Mirrors only the public entry point's setup/retry/cleanup.  The matrix
 * conversion, pool, kernels, iteration, and dependency extraction are the
 * actual solver.  Private access lets us report serial fallback, rather than
 * silently labelling a capped or failed pool as the requested thread count. */
static uint64_t *bench_solve(uint32_t rows, uint32_t count, la_col_t *cols,
                             uint32_t threads, bench_result_t *run,
                             uint64_t *mask) {
  nla_matrix_t matrix;
  uint64_t *result = NULL;
  uint64_t rng_state = UINT64_C(0x83d2e5b79a4c610f);
  uint32_t attempt;
  double wall = bench_wall(), cpu = bench_cpu();
  memset(run, 0, sizeof(*run));
  run->requested = threads;
  run->effective = 1U;
  *mask = 0;
  if (threads == BENCH_METAL_THREADS) {
#if NLA_USE_METAL
    nla_metal_ctx_t mctx;
    int hw_error = 0;
    run->metal = 1;
    run->effective = 0U;
    nla_matrix_init(&matrix, rows, 0, count, cols, NLA_POST_ROWS, 2U, bench_verbose ? 3 : 0);
    run->packed = matrix.packed;
    if (matrix.packed || matrix.dense_bits == NULL)
      croak("bench-lanczos: matrix too small for Metal GPU solver");
    if (!nla_metal_init_device(&mctx, bench_verbose ? 3 : 0))
      croak("bench-lanczos: Metal GPU unavailable");
    if (!nla_metal_upload_matrix(&mctx, &matrix, bench_verbose ? 3 : 0)) {
      nla_metal_ctx_destroy(&mctx);
      croak("bench-lanczos: Metal matrix upload failed");
    }
    for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
      run->attempts++;
      result = nla_metal_lanczos_once(&matrix, &mctx, &rng_state, mask,
                                      bench_verbose ? 3 : 0, NULL, &hw_error);
      if (result != NULL && *mask != 0) break;
      free(result);
      result = NULL;
      if (hw_error) break;
    }
    nla_metal_ctx_destroy(&mctx);
    nla_matrix_clear(&matrix);
    if (hw_error)
      croak("bench-lanczos: Metal GPU execution failed");
    run->cpu = bench_cpu() - cpu;
    run->wall = bench_wall() - wall;
    return result;
#elif NLA_USE_VULKAN
    nla_vk_ctx_t vctx;
    int hw_error = 0;
    run->metal = 1;
    run->effective = 0U;
    nla_matrix_init(&matrix, rows, 0, count, cols, NLA_POST_ROWS, 2U, bench_verbose ? 3 : 0);
    run->packed = matrix.packed;
    if (matrix.packed || matrix.dense_bits == NULL)
      croak("bench-lanczos: matrix too small for Vulkan GPU solver");
    if (!nla_vk_init_device(&vctx, bench_verbose ? 3 : 0))
      croak("bench-lanczos: Vulkan GPU unavailable");
    if (!nla_vk_upload_matrix(&vctx, &matrix, bench_verbose ? 3 : 0)) {
      nla_vk_ctx_destroy(&vctx);
      croak("bench-lanczos: Vulkan matrix upload failed");
    }
    for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
      run->attempts++;
      result = nla_vk_lanczos_once(&matrix, &vctx, &rng_state, mask,
                                   bench_verbose ? 3 : 0, NULL, &hw_error);
      if (result != NULL && *mask != 0) break;
      free(result);
      result = NULL;
      if (hw_error) break;
    }
    nla_vk_ctx_destroy(&vctx);
    nla_matrix_clear(&matrix);
    if (hw_error)
      croak("bench-lanczos: Vulkan GPU execution failed");
    run->cpu = bench_cpu() - cpu;
    run->wall = bench_wall() - wall;
    return result;
#else
    croak("bench-lanczos: built without GPU support (Metal on macOS arm64, or -DNLA_USE_VULKAN=1)");
#endif
  }
  if (!bench_force_threads && threads > 1U && NLA_MAX_THREADS > 1U)
    threads = nla_max_threads_for_size(count, nla_input_entries(count, 0, cols), threads);
  nla_matrix_init(&matrix, rows, 0, count, cols, NLA_POST_ROWS, threads, bench_verbose ? 3 : 0);
  run->packed = matrix.packed;
  matrix.pool = nla_pool_create(&matrix, threads);
  if (matrix.pool != NULL) run->effective = matrix.pool->nthreads;
  for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
    run->attempts++;
    result = nla_block_lanczos_once(&matrix, &rng_state, mask, bench_verbose ? 3 : 0, NULL);
    if (result != NULL && *mask != 0) break;
    free(result);
    result = NULL;
  }
  nla_pool_destroy(matrix.pool);
  nla_matrix_clear(&matrix);
  run->cpu = bench_cpu() - cpu;
  run->wall = bench_wall() - wall;
  return result;
}

/* Independent scalar check, outside the timer.  Check A*X=0, nonempty lanes,
 * and lane independence; main also compares solves using the same format. */
static uint32_t bench_verify(uint32_t rows, uint32_t count, const la_col_t *cols,
                             const uint64_t *result, uint64_t mask) {
  uint32_t c, i, dependencies = 0;
  uint32_t col_counts[64] = {0};
  uint64_t used = 0, basis[64] = {0};
  uint64_t *parity = (uint64_t *)nla_calloc(rows, sizeof(*parity));
  if (result == NULL || mask == 0)
    croak("bench-lanczos: solver returned no dependencies");
  for (c = 0; c < count; c++) {
    uint64_t bits = result[c];
    if ((bits & ~mask) != 0) croak("bench-lanczos: dependency mask mismatch");
    used |= bits;
    if (bench_verbose) {
      for (i = 0; i < 64U; i++)
        col_counts[i] += (uint32_t)((bits >> i) & UINT64_C(1));
    }
    for (i = 0; i < cols[c].weight; i++) parity[cols[c].data[i]] ^= bits;
    for (i = 0; i < 64U && bits != 0; i++) {
      if (bits & (UINT64_C(1) << i)) {
        if (basis[i]) bits ^= basis[i];
        else { basis[i] = bits; break; }
      }
    }
  }
  for (i = 0; i < rows; i++)
    if (parity[i] != 0) croak("bench-lanczos: invalid dependency");
  if (used != mask) croak("bench-lanczos: empty dependency");
  for (i = 0; i < 64U; i++) {
    if ((basis[i] != 0) != ((mask & (UINT64_C(1) << i)) != 0))
      croak("bench-lanczos: dependent dependency lanes");
    if (basis[i]) dependencies++;
  }
  if (bench_verbose) {
    uint32_t min_cols = UINT32_MAX, max_cols = 0;
    for (i = 0; i < 64U; i++) {
      if (mask & (UINT64_C(1) << i)) {
        if (col_counts[i] < min_cols) min_cols = col_counts[i];
        if (col_counts[i] > max_cols) max_cols = col_counts[i];
      }
    }
    printf("# verified %u independent null vectors (%u..%u cols/dep)\n",
           dependencies, min_cols, max_cols);
  }
  free(parity);
  return dependencies;
}

/* Write verified dependencies in msieve .dep format: count little-endian
 * uint64_t values, one per column, no header (bit k of entry c is set iff
 * column c belongs to dependency k). */
static void bench_write_dep(FILE *file, const char *path,
                            const uint64_t *result, uint32_t count) {
  unsigned char buf[4096U * 8U];
  uint32_t c = 0;
  while (c < count) {
    uint32_t chunk = count - c;
    uint32_t i;
    if (chunk > 4096U) chunk = 4096U;
    for (i = 0; i < chunk; i++) {
      uint64_t v = result[c + i];
      unsigned char *p = buf + (size_t)i * 8U;
      p[0] = (unsigned char)(v & UINT64_C(0xff));
      p[1] = (unsigned char)((v >> 8) & UINT64_C(0xff));
      p[2] = (unsigned char)((v >> 16) & UINT64_C(0xff));
      p[3] = (unsigned char)((v >> 24) & UINT64_C(0xff));
      p[4] = (unsigned char)((v >> 32) & UINT64_C(0xff));
      p[5] = (unsigned char)((v >> 40) & UINT64_C(0xff));
      p[6] = (unsigned char)((v >> 48) & UINT64_C(0xff));
      p[7] = (unsigned char)((v >> 56) & UINT64_C(0xff));
    }
    if (fwrite(buf, 8U, (size_t)chunk, file) != (size_t)chunk)
      croak("bench-lanczos: write failed for %s: %s", path, strerror(errno));
    c += chunk;
  }
  if (fclose(file) != 0)
    croak("bench-lanczos: close failed for %s: %s", path, strerror(errno));
}

static uint32_t bench_number(const char *text) {
  char *end;
  unsigned long value;
  if (text[0] < '0' || text[0] > '9')
    croak("bench-lanczos: invalid number: %s", text);
  errno = 0;
  value = strtoul(text, &end, 10);
  if (errno != 0 || *end != '\0' || value > UINT32_MAX)
    croak("bench-lanczos: invalid number: %s", text);
  return (uint32_t)value;
}

static uint32_t bench_parse_threads(const char *text, uint32_t *counts,
                                    uint32_t cap) {
  const char *p = text;
  uint32_t n = 0;
  if (text[0] == '\0')
    croak("bench-lanczos: empty --threads list");
  while (*p != '\0') {
    char *end;
    unsigned long value;
    uint32_t i;
    if (*p < '0' || *p > '9')
      croak("bench-lanczos: invalid --threads entry: %s", text);
    errno = 0;
    value = strtoul(p, &end, 10);
    if (errno != 0 || value == 0 || value > NLA_MAX_THREADS ||
        (*end != '\0' && *end != ','))
      croak("bench-lanczos: thread count must be 1..%u in %s",
            (unsigned int)NLA_MAX_THREADS, text);
    for (i = 0; i < n; i++)
      if (counts[i] == (uint32_t)value)
        croak("bench-lanczos: duplicate thread count %lu", value);
    if (n >= cap)
      croak("bench-lanczos: too many --threads entries (max %u)", (unsigned int)cap);
    counts[n++] = (uint32_t)value;
    if (*end == '\0') break;
    p = end + 1;
    if (*p == '\0')
      croak("bench-lanczos: trailing comma in --threads: %s", text);
  }
  return n;
}

static const bench_preset_t *bench_find_preset(const char *name) {
  size_t i;
  for (i = 0; i < sizeof(bench_presets) / sizeof(bench_presets[0]); i++)
    if (strcmp(name, bench_presets[i].name) == 0)
      return bench_presets + i;
  return NULL;
}

static void bench_usage(void) {
  printf("Usage: bench-lanczos [options]\n"
    "  --max-threads N  Sweep 1,2,4,8,...,N (default 8; includes exact N).\n"
    "  --threads LIST   Run exact comma-separated thread counts (e.g. 16 or 8,16).\n"
    "  --gpu            Benchmark GPU solver (Metal on macOS arm64, Vulkan on Linux;\n"
    "                   aliases: --metal, --vulkan; alone or alongside CPU).\n"
    "  --nogpu          Disable GPU benchmarking (aliases: --nometal, --novulkan).\n");
  printf("  --force-threads  Bypass the production thread policy for scaling tests.\n"
    "  --repeat N       Runs per count (default 1; alternate sweep direction).\n"
    "  --preset NAME    Synthetic size preset: rsa100, rsa110, rsa120, rsa130,\n"
    "                   rsa140, rsa150 (sets rows and realistic mean weight).\n"
    "  --matrix FILE    Load an exact LCMAT001 reduced matrix instead of generating.\n");
  printf("  --rows N         Matrix rows (default 183590; weight auto-fits if omitted).\n"
    "  --weight N       Mean total entries per column (default: fitted to --rows).\n"
    "  --head N         Dense head + plateau rows (default ~1.7*sqrt(rows)).\n"
    "  --seed N         Nonzero matrix seed (default 1).\n");
  printf("  --output FILE    Write per-solve TSV; refuses to overwrite a file.\n"
    "  --write-dep FILE Write verified dependencies in msieve .dep format.\n"
    "  --verbose        Also print the solver's iteration diagnostics.\n"
    "Build thread cap: %u (production policy normally selects at most 64).\n",
    (unsigned int)NLA_MAX_THREADS);
}

int main(int argc, char **argv) {
  uint32_t rows = 183590U, weight = 0U, head = 0U, seed = 1U;
  uint32_t maximum = 8U, repeats = 1U, counts[BENCH_MAX_THREAD_LIST + 1U], ncounts = 0, count;
  uint32_t repeat, point, c, max_req = 1U;
  size_t entries;
  const char *output = NULL, *dep_path = NULL, *matrix_path = NULL, *threads_arg = NULL;
  const bench_preset_t *preset = NULL;
  uint64_t matrix_hash = 0;
  FILE *tsv = NULL, *dep_file = NULL;
  la_col_t *cols;
  bench_result_t *runs;
  uint64_t *reference[2] = {NULL, NULL}, reference_mask[2] = {0, 0};
  double *times, serial_median = 0.0;
  int arg, shape_given = 0, rows_given = 0, weight_given = 0, head_given = 0;
  int max_threads_given = 0, use_metal = 0, serial_index = -1;

  for (arg = 1; arg < argc; arg++) {
    const char *option = argv[arg];
    uint32_t value;
    if (strcmp(option, "--help") == 0) { bench_usage(); return 0; }
    if (strcmp(option, "--verbose") == 0) { bench_verbose = 1; continue; }
    if (strcmp(option, "--force-threads") == 0) { bench_force_threads = 1; continue; }
    if (strcmp(option, "--metal") == 0 || strcmp(option, "--vulkan") == 0 || strcmp(option, "--gpu") == 0) { use_metal = 1; continue; }
    if (strcmp(option, "--nogpu") == 0 || strcmp(option, "--nometal") == 0 || strcmp(option, "--novulkan") == 0) { use_metal = 0; continue; }
    if (++arg == argc) croak("bench-lanczos: missing value for %s", option);
    if (strcmp(option, "--output") == 0) { output = argv[arg]; continue; }
    if (strcmp(option, "--write-dep") == 0) { dep_path = argv[arg]; continue; }
    if (strcmp(option, "--matrix") == 0) { matrix_path = argv[arg]; continue; }
    if (strcmp(option, "--threads") == 0) { threads_arg = argv[arg]; continue; }
    if (strcmp(option, "--preset") == 0) {
      preset = bench_find_preset(argv[arg]);
      if (preset == NULL)
        croak("bench-lanczos: unknown preset: %s (expected rsa100..rsa150)", argv[arg]);
      shape_given = 1;
      continue;
    }
    if (strcmp(option, "--rows") == 0 || strcmp(option, "--weight") == 0 ||
        strcmp(option, "--head") == 0 || strcmp(option, "--seed") == 0)
      shape_given = 1;
    value = bench_number(argv[arg]);
    if      (strcmp(option, "--max-threads") == 0) { maximum = value; max_threads_given = 1; }
    else if (strcmp(option, "--repeat") == 0) repeats = value;
    else if (strcmp(option, "--rows") == 0) { rows = value; rows_given = 1; }
    else if (strcmp(option, "--weight") == 0) { weight = value; weight_given = 1; }
    else if (strcmp(option, "--head") == 0) { head = value; head_given = 1; }
    else if (strcmp(option, "--seed") == 0) seed = value;
    else croak("bench-lanczos: unknown option: %s", option);
  }
  if (threads_arg != NULL && max_threads_given)
    croak("bench-lanczos: --threads cannot be combined with --max-threads");
  if (repeats == 0) croak("bench-lanczos: repeat count must be nonzero");
  if (matrix_path != NULL && shape_given)
    croak("bench-lanczos: --matrix cannot be combined with --preset, --rows, --weight, --head, or --seed");

  if (preset != NULL) {
    if (!rows_given) rows = preset->rows;
    if (!weight_given) weight = preset->weight;
  }
  if (matrix_path == NULL) {
    if (!weight_given && preset == NULL)
      weight = bench_default_weight(rows);
    if (!head_given)
      head = bench_default_head(rows);
    if (seed == 0 || rows < 128U || rows > UINT32_MAX - 64U ||
        head >= rows || weight < 4U || weight >= rows)
      croak("bench-lanczos: invalid size, weight, head, or seed");
  }

  if (threads_arg != NULL) {
    ncounts = bench_parse_threads(threads_arg, counts, BENCH_MAX_THREAD_LIST);
  } else if (!use_metal || max_threads_given) {
    if (maximum == 0 || maximum > NLA_MAX_THREADS)
      croak("bench-lanczos: max threads must be 1..%u", (unsigned int)NLA_MAX_THREADS);
    counts[ncounts++] = 1U;
    for (c = 2U; c <= maximum; c *= 2U) {
      counts[ncounts++] = c;
      if (c > maximum / 2U) break;
    }
    if (counts[ncounts - 1U] != maximum) counts[ncounts++] = maximum;
  }
  if (use_metal)
    counts[ncounts++] = BENCH_METAL_THREADS;
  for (point = 0; point < ncounts; point++) {
    if (counts[point] > max_req) max_req = counts[point];
    if (counts[point] == 1U) serial_index = (int)point;
  }
  if ((size_t)repeats > (size_t)-1 / ncounts)
    croak("bench-lanczos: repeat count exceeds allocation range");

  count = matrix_path == NULL ? rows + 64U : 0;
  if (matrix_path != NULL) {
    cols = bench_load_matrix(matrix_path, &rows, &count, &entries, &matrix_hash);
    weight = head = seed = 0;
  }
  if (output != NULL) {
    int descriptor = open(output, O_WRONLY | O_CREAT | O_EXCL, 0666);
    if (descriptor < 0) croak("bench-lanczos: cannot create %s: %s", output, strerror(errno));
    tsv = fdopen(descriptor, "w");
    if (tsv == NULL) {
      close(descriptor);
      croak("bench-lanczos: fdopen failed: %s", strerror(errno));
    }
    fprintf(tsv, "rows\tcolumns\tentries\ttarget_weight\thead\tseed\trepeat\trequested_threads\teffective_threads\tpacked\twall_s\tcpu_s\tdependencies\tattempts\tverified\n");
    fflush(tsv);
  }
  if (dep_path != NULL) {
    dep_file = fopen(dep_path, "wb");
    if (dep_file == NULL)
      croak("bench-lanczos: cannot open %s: %s", dep_path, strerror(errno));
  }
  setvbuf(stdout, NULL, _IOLBF, 0);
  if (matrix_path == NULL) {
    uint32_t gen_threads = bench_gen_thread_count(count, max_req);
    cols = bench_matrix(rows, count, weight, head, seed, gen_threads, &entries);
  } else {
    printf("Matrix input: %s; %u rows x %u columns, %lu entries; FNV-1a64 %08lx%08lx\n",
           matrix_path, rows, count, (unsigned long)entries,
           (unsigned long)(matrix_hash >> 32), (unsigned long)(matrix_hash & UINT64_C(0xffffffff)));
  }
  printf("Full solves, excluding input generation/loading and independent verification; build cap %u; %s.\n",
         (unsigned int)NLA_MAX_THREADS,
         bench_force_threads ? "forced thread counts" : "production thread policy");
  runs = (bench_result_t *)nla_calloc((size_t)ncounts * repeats, sizeof(*runs));
  times = (double *)nla_malloc(repeats, sizeof(*times));
  for (repeat = 0; repeat < repeats; repeat++) {
    for (point = 0; point < ncounts; point++) {
      uint32_t index = repeat % 2U ? ncounts - 1U - point : point;
      bench_result_t *run = runs + (size_t)index * repeats + repeat;
      uint64_t mask, *result;
      unsigned int format;
      if (counts[index] == BENCH_METAL_THREADS)
        printf("BEGIN repeat %u/%u, %s GPU\n", repeat + 1U, repeats,
               NLA_USE_VULKAN ? "vulkan" : "metal");
      else
        printf("BEGIN repeat %u/%u, threads %u\n", repeat + 1U, repeats, counts[index]);
      result = bench_solve(rows, count, cols, counts[index], run, &mask);
      run->dependencies = bench_verify(rows, count, cols, result, mask);
      if (dep_file != NULL) {
        bench_write_dep(dep_file, dep_path, result, count);
        dep_file = NULL;
      }
      format = run->packed ? 1U : 0U;
      if (reference[format] == NULL) {
        reference[format] = result;
        reference_mask[format] = mask;
      } else {
        if (mask != reference_mask[format] ||
            memcmp(result, reference[format], (size_t)count * sizeof(*result)) != 0)
          croak("bench-lanczos: solve differs from the same-format reference");
        free(result);
      }
      if (run->metal) {
        printf("DONE  %s GPU: %.3f wall, %.3f CPU, %u dependencies, %u attempt(s) [%s]\n",
          NLA_USE_VULKAN ? "vulkan" : "metal",
          run->wall, run->cpu, run->dependencies, run->attempts,
          NLA_USE_VULKAN ? "VULKAN" : "METAL");
      } else {
        printf("DONE  threads %u (actual %u): %.3f wall, %.3f CPU, %u dependencies, %u attempt(s)%s\n",
          run->requested, run->effective, run->wall, run->cpu,
          run->dependencies, run->attempts,
          run->effective == run->requested ? "" : run->effective == 1U ? " [SERIAL]" : " [CAPPED]");
      }
      if (tsv != NULL) {
        fprintf(tsv, "%u\t%u\t%lu\t%u\t%u\t%u\t%u\t%u\t%u\t%d\t%.9f\t%.9f\t%u\t%u\t1\n",
          rows, count, (unsigned long)entries, weight, head, seed, repeat + 1U,
          run->requested, run->effective, run->packed, run->wall, run->cpu,
          run->dependencies, run->attempts);
        if (fflush(tsv) != 0) croak("bench-lanczos: TSV write failed");
      }
    }
  }
  if (serial_index >= 0) {
    for (repeat = 0; repeat < repeats; repeat++)
      times[repeat] = runs[(size_t)serial_index * repeats + repeat].wall;
    serial_median = bench_median(times, repeats);
  }
  printf("\n threads  actual   median wall   min..max wall      speedup   median CPU\n");
  for (point = 0; point < ncounts; point++) {
    double median, low, high, cpu;
    uint32_t effective = runs[(size_t)point * repeats].effective;
    for (repeat = 0; repeat < repeats; repeat++)
      times[repeat] = runs[(size_t)point * repeats + repeat].wall;
    median = bench_median(times, repeats);
    low = times[0]; high = times[repeats - 1U];
    for (repeat = 0; repeat < repeats; repeat++) {
      bench_result_t *run = runs + (size_t)point * repeats + repeat;
      times[repeat] = run->cpu;
      if (run->effective != effective) effective = 0U;
    }
    cpu = bench_median(times, repeats);
    if (counts[point] == BENCH_METAL_THREADS) {
      const char *glabel = NLA_USE_VULKAN ? "vulkan" : "metal";
      if (serial_index >= 0) {
        printf(" %7s     GPU  %10.3fs  %7.3f..%-7.3f  %7.2fx  %10.3fs\n",
          glabel, median, low, high, serial_median / median, cpu);
      } else {
        printf(" %7s     GPU  %10.3fs  %7.3f..%-7.3f         -  %10.3fs\n",
          glabel, median, low, high, cpu);
      }
    } else if (serial_index >= 0) {
      printf(" %7u  %6u  %10.3fs  %7.3f..%-7.3f  %7.2fx  %10.3fs\n",
        counts[point], effective, median, low, high, serial_median / median, cpu);
    } else {
      printf(" %7u  %6u  %10.3fs  %7.3f..%-7.3f         -  %10.3fs\n",
        counts[point], effective, median, low, high, cpu);
    }
  }
  if (tsv != NULL && fclose(tsv) != 0) croak("bench-lanczos: TSV close failed");
  free(reference[0]); free(reference[1]); free(runs); free(times);
  for (c = 0; c < count; c++) free(cols[c].data);
  free(cols);
  return 0;
}
