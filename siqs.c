/*============================================================================

  Self-initializing quadratic sieve

  This is an independent implementation for msiqs.  Its
  polynomial, sieve, relation graph, and matrix interfaces are private.
  A-family selection lives in siqs_choose_inc.c and sieve kernels in
  siqs_sieve_kernel_inc.c. Linear algebra is supplied by lanczos.c.

  For a polynomial family we choose square-free a, d in {1,2}, D = d*a,
  and B so that the following normalized polynomial is integral:

      q(x) = ((D*x + B)^2 - kN) / D.

  A relation therefore gives

      (D*x + B)^2 = D*q(x) (mod N).

  The prime factors of D are included in every relation.  The dedicated
  1LP collector pairs relations with a common large prime.  The ordinary
  2LP and 3LP collectors share a sparse GF(2) combiner that eliminates
  large-prime parities and produces columns over the factor base and sign
  row.  It retains the original relations and their provenance for
  square-root reconstruction.  The 3LP collector has its own cofactor queue.

  Copyright (c) 2026 Dana Jacobsen
  Written by Dana Jacobsen, September 2026, with assistance from OpenAI Codex.

  This implementation has benefited greatly from the work of many number
  theorists and from earlier open-source work by Jason Papadopoulos (msieve
  and more), Ben Buhrow (yafu and more), Tilman Neumann (Java Math Library),
  William Hart (FLINT), and others.

============================================================================*/

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
# define _POSIX_C_SOURCE 200809L
#endif
#ifndef _FILE_OFFSET_BITS
# define _FILE_OFFSET_BITS 64
#endif

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <gmp.h>

#include "ptypes.h"
#include "mont64.h"
#include "siqs.h"
#include "lanczos.h"
#include "pr32_iter.h"
#include "tinyecm64.h"

#ifdef DMSIQS
# include "dmsiqs.h"
# include "dmsiqs_wire.h"
#endif

static int siqs_is_prob_prime(const mpz_t n) {
  /* BPSW on GMP >= 6.2.  15 Miller-Rabin rounds on older versions. */
  return mpz_probab_prime_p(n, 15);
}

static double siqs_log_now(void) {
#if defined(CLOCK_MONOTONIC) || defined(TIME_UTC)
  struct timespec ts;
# ifdef CLOCK_MONOTONIC
  if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
# endif
# ifdef TIME_UTC
  if (timespec_get(&ts, TIME_UTC) == TIME_UTC)
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
# endif
#endif
  return (double)time(NULL);
}

static void siqs_log_duration(char *buf, size_t size, double seconds) {
  uint64_t tenths = seconds > 0 ? (uint64_t)(seconds * 10.0 + 0.5) : 0;
  if (tenths >= 36000)
    snprintf(buf, size, "%lluh %02llum %02llus",
             (unsigned long long)(tenths / 36000),
             (unsigned long long)(tenths / 600 % 60),
             (unsigned long long)(tenths / 10 % 60));
  else if (tenths >= 600)
    snprintf(buf, size, "%llum %04.1fs",
             (unsigned long long)(tenths / 600), (double)(tenths % 600) / 10.0);
  else
    snprintf(buf, size, "%.3fs", seconds > 0 ? seconds : 0.0);
}

#ifndef UINT8_MAX
# define UINT8_MAX 255U
#endif
#ifndef UINT16_MAX
# define UINT16_MAX 65535U
#endif
#ifndef UINT32_MAX
# define UINT32_MAX 4294967295U
#endif
#ifndef UINT32_C
# define UINT32_C(value) ((uint32_t)(value))
#endif
#ifndef UINT64_C
# define UINT64_C(value) ((uint64_t)(value))
#endif

/* 3LP selection is based on the post-trial cofactor size. */
#define SIQS_DEFAULT_TLP_MIN_BITS 361U
/* Pthread builds can hand residual-first batches to sieve workers. */
#ifndef SIQS_RESIDUAL_FIRST
# if defined(PSIQS)
#  define SIQS_RESIDUAL_FIRST 1
# else
#  define SIQS_RESIDUAL_FIRST 0
# endif
#endif
/* Default to GCC/Clang __atomic_* counters in pthread builds unless disabled
 * by the build probe (-DSIQS_HAVE_RF_ATOMICS=0) or explicitly overridden. */
#ifndef SIQS_HAVE_RF_ATOMICS
# if defined(PSIQS)
#  define SIQS_HAVE_RF_ATOMICS 1
# else
#  define SIQS_HAVE_RF_ATOMICS 0
# endif
#endif
#ifndef SIQS_RF_ATOMICS
# if defined(PSIQS) && SIQS_HAVE_RF_ATOMICS
#  define SIQS_RF_ATOMICS 1
# else
#  define SIQS_RF_ATOMICS 0
# endif
#endif
/* Build the LP prime product up to this fraction of the cube root of R3. */
#define SIQS_TLP_CUTOFF_NUMERATOR 5U
#define SIQS_TLP_CUTOFF_DENOMINATOR 8U
#define SIQS_TLP_PRODUCT_BLOCK_WORDS 262144U
/* Workers check these publication thresholds at the end of a polynomial. */
#define SIQS_TLP_WORKER_PUBLISH_POLYNOMIALS 32U
#define SIQS_TLP_WORKER_RELATION_TARGET 4096U
/* Direct 3LP batches 32K LP candidates. Residual-first uses 16K slots each
 * for FB stripping and LP screening. Checks can lower the shared capacity. */
#ifndef SIQS_TLP_BATCH_SIZE
# define SIQS_TLP_BATCH_SIZE 32768U
#endif
#define SIQS_RF_FB_BATCH_SIZE ((SIQS_TLP_BATCH_SIZE < 16384U) ? SIQS_TLP_BATCH_SIZE : 16384U)
#define SIQS_RF_LP_BATCH_SIZE ((SIQS_TLP_BATCH_SIZE < 16384U) ? SIQS_TLP_BATCH_SIZE : 16384U)
#if SIQS_TLP_BATCH_SIZE == 0 || SIQS_TLP_BATCH_SIZE > 1048576U || \
    (SIQS_TLP_BATCH_SIZE & (SIQS_TLP_BATCH_SIZE - 1U)) != 0
# error "Invalid TLP batch capacity"
#endif

#include "siqs_batch_gcd_inc.c"

/* Optional POSIX wall-clock instrumentation: build with -DSIQS_TIMING.
 * The size gate applies to reporting and coordinator phases, not splitters.
 * Totals are per factor call; workers accumulate privately and merge only
 * through their normal result handoff.  No shared counters or atomics. */
#ifdef SIQS_TIMING
# ifndef SIQS_TIMING_MIN_BITS
#  define SIQS_TIMING_MIN_BITS 270U
# endif
static uint64_t siqs_timing_now(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
    croak("SIQS timing: clock_gettime failed\n");
  return (uint64_t)ts.tv_sec * UINT64_C(1000000) + (uint64_t)ts.tv_nsec / 1000U;
}
static uint64_t siqs_timing_elapsed(uint64_t start) {
  return siqs_timing_now() - start;
}
static uint64_t siqs_timing_cpu_now(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0)
    croak("SIQS timing: thread CPU clock failed\n");
  return (uint64_t)ts.tv_sec * UINT64_C(1000000) + (uint64_t)ts.tv_nsec / 1000U;
}
static void siqs_timing_stage(uint64_t *start, uint64_t *total) {
  if (*start != 0) {
    uint64_t now = siqs_timing_now();
    *total += now - *start; *start = now;
  }
}
#define SIQS_PROFILE_FIELDS(X) \
 X(worker_active_us) X(worker_cpu_us) X(worker_parked_us) X(publications) \
 X(worker_polynomials) X(poly_sieve_us) X(poly_search_us) X(poly_filter_us) \
 X(poly_resieve_us) X(poly_evaluate_us) X(poly_clear_us) \
 X(initial_candidates) X(filtered_candidates) X(evaluated_candidates) X(resieve_hits) \
 X(collector_cpu_us) X(merge_us) X(ready_wait_us) X(relation_accept_us) X(lp_combine_us) \
 X(tlp_setup_us) X(tlp_gcd_us) X(tlp_results_us) X(tlp_complete_us) X(tlp_accept_us) \
 X(tlp_gcd_cpu_us) X(tlp_worker_gcd_cpu_us) X(tlp_worker_gcd_jobs) X(tlp_gcd_wait_us) \
 X(tlp_prime_us) X(tlp_prime_calls) X(tlp_square_us) X(tlp_square_calls) \
 X(tlp_ecm_us) X(tlp_ecm_calls) \
 X(tlp_siqs_us) X(tlp_siqs_calls) X(tlp_siqs_small_calls) \
 X(tlp_siqs_mid_calls) X(tlp_siqs_wide_calls) X(tlp_siqs_wide_us) \
 X(rf_setup_us) X(rf_job_us) X(rf_job_cpu_us) X(rf_jobs) \
 X(rf_screen_us) X(rf_strip_us) X(rf_recover_us) X(rf_inputs) X(rf_accepted) \
 X(rf_screen_cpu_us) X(rf_wait_us) X(rf_worker_jobs) X(rf_coord_jobs) \
 X(rf_bulk_cpu_us) X(rf_forced_cpu_us) X(rf_bulk_jobs) X(rf_forced_jobs) \
 X(rf_lp_bulk_cpu_us) X(rf_lp_forced_cpu_us)
typedef struct {
#define SIQS_PROFILE_MEMBER(name) uint64_t name;
  SIQS_PROFILE_FIELDS(SIQS_PROFILE_MEMBER)
#undef SIQS_PROFILE_MEMBER
} siqs_profile_t;
#endif

#ifndef M_LN2
# define M_LN2 0.69314718055994530942
#endif

#define SIQS_MAX_EXTRA_RELS      512U
/* Bounded Incremental Dependency Solver: rows include the sign. Collection
 * stops at a complete partition or FB+1+EXTRA_RELS, with pending work drained.
 * Larger factor bases retain matrix readiness and the dense/Lanczos solvers. */
#ifndef SIQS_BIDS_MAX_FB
# define SIQS_BIDS_MAX_FB        4095U
#endif
#ifndef SIQS_BIDS_EXTRA_RELS
# define SIQS_BIDS_EXTRA_RELS     512U
#endif
/* Batch collection stops at graph readiness. This is only a generous
 * terminal failure guard for unusually slow relation streams, not an expected
 * work target. Through 400 bits, allow max(1000000, 512 * FB) polynomials.
 * Above 400 bits, omit that tuning cutoff: retain only a 64-bit statistics
 * safety cap derived from the sieve span. These bands aren't tuned yet,
 * and can need much more work. */
#define SIQS_MAX_POLYNOMIALS_PER_FB 512U
/* Exact and randomized solving both had ample dependency yield with a
 * 32-column reduced-core surplus throughout the tuned 1LP range.  Keep the
 * older conservative surplus for the independently tuned 2LP path. */
#define SIQS_MATRIX_EXTRA_RELS_1LP_DEFAULT 32U
#define SIQS_MATRIX_EXTRA_RELS_2LP_DEFAULT 64U
#define SIQS_MATRIX_CHECK_MIN     32U
#define SIQS_MATRIX_CHECK_MAX    512U
/* Retain a work-based trace at diagnostic verbosity. */
#ifndef SIQS_PROGRESS_SECONDS
# define SIQS_PROGRESS_SECONDS 60U
#endif
#ifndef SIQS_PROGRESS_WORK_PER_SEC
# define SIQS_PROGRESS_WORK_PER_SEC UINT64_C(600000000)
#endif
#ifndef SIQS_PROGRESS_OUTPUT_EVERY_NSECS
# define SIQS_PROGRESS_OUTPUT_EVERY_NSECS 10U
#endif
#define SIQS_PROGRESS_WORK_INTERVAL \
  (SIQS_PROGRESS_WORK_PER_SEC * SIQS_PROGRESS_OUTPUT_EVERY_NSECS)
#define SIQS_POLYNOMIAL_NOTICE_PER_FB 260U
#define SIQS_MATRIX_RETRY_BATCH_MAX 128U
/* Low q=1/q=2 polynomials can produce far more relations than their tiny
 * matrices need.  Check the matrix while consuming their candidate list so
 * a successful dependency does not require finishing the whole polynomial. */
#define SIQS_INLINE_MATRIX_Q2_MAX_BITS 43U
#define SIQS_MAX_A_PRIMES          16U
#define SIQS_EVAL_MAX_EXTRA_FACTORS (SIQS_MAX_A_PRIMES + 2U)
#define SIQS_EVAL_INITIAL_FACTORS   64U
/* Policy ceiling, not a packing limit: graph labels are stored as uint64_t.
 * Keep this independent of the residual-product bound. */
#define SIQS_LP_MAX ((UINT64_C(1) << 38) - UINT64_C(1))
#define SIQS_RESIDUAL_PRODUCT_MAX UINT64_C(0xffffffffffffffff)
#define SIQS_NO_INDEX      UINT32_MAX
#define SIQS_SIEVE_ALIGN          256U
#define SIQS_HALF_INTERVAL_MAX   (UINT32_C(1) << 30)

/* Choose a sieve block maximum for the target architecture. Autotuning
 * can override this size without changing the collection policy. */
#ifndef SIQS_SIEVE_BLOCK_SIZE
#  if defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64) || \
      defined(_M_ARM64EC)
#    define SIQS_SIEVE_BLOCK_SIZE   (80U * 1024U)
#  elif defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || \
        defined(_M_X64)
#    define SIQS_SIEVE_BLOCK_SIZE   (32U * 1024U)
#  else
#    define SIQS_SIEVE_BLOCK_SIZE   (64U * 1024U)
#  endif
#endif

/* Selective blocking starts when the sieve exceeds one block. The
 * parallel 1-LP path also needs at least 64 KiB of sieve to pay off.
 * Ordinary blocking retains the M1 Pro's 2.5x threshold. */
#define SIQS_DEFAULT_BLOCK_MIN_LENGTH (5U * SIQS_SIEVE_BLOCK_SIZE / 2U)
#define SIQS_SELECTIVE_1LP_MIN_LENGTH (64U * 1024U)
#define SIQS_SELECTIVE_BLOCK_LIMIT (60U * 1024U)
#ifndef SIQS_SIEVE_BLOCK_MIN_LENGTH
# define SIQS_SIEVE_BLOCK_MIN_LENGTH SIQS_DEFAULT_BLOCK_MIN_LENGTH
# define SIQS_SELECTIVE_BLOCK_MIN_LENGTH 0U
#else
/* An explicit minimum also applies to selective blocking. */
# define SIQS_SELECTIVE_BLOCK_MIN_LENGTH SIQS_SIEVE_BLOCK_MIN_LENGTH
#endif
#if SIQS_SIEVE_BLOCK_SIZE && \
    (SIQS_SIEVE_BLOCK_SIZE < 4096U || SIQS_SIEVE_BLOCK_SIZE > 1048576U)
# error "SIQS_SIEVE_BLOCK_SIZE must be zero or between 4 KiB and 1 MiB"
#endif


/******************************************************************************/

/* On-demand deep model: no eager cutoff table and no per-count cache.
 * Cutoff scoring is recomputed on each query; the reciprocal suffix is still
 * constructed once during init and shared read-only. Model coefficients,
 * catalog and tie-breaking are unchanged from the cached reference.
 *
 * Frozen, timer-free resieve dispatch model.  This code has no SIQS
 * context dependency.  Costs come from the five-feature offline calibration
 * frozen in results-resieve-dispatch-model/frozen-model.json (SHA256
 * 3062dac64b813bc9203cca03021d8f0e67d7c56a5255e0d236b34efd89010310).
 * Copyright (c) 2026 Dana Jacobsen.
 *
 * init borrows prime[begin..end), which must remain sorted, positive, and
 * unchanged until clear.  It owns reciprocal_tail and accepts an uninitialized
 * or cleared model; clear an initialized model before reusing it.  It returns
 * 1 on success, 0 on invalid input or allocation failure, leaving a failed
 * model cleared.  clear is also safe on NULL or an already cleared model.
 *
 * After init, cutoff is read-only and can be shared by workers.  Its result is
 * an absolute factor-base index for precisely the initialized range and
 * geometry; callers handling other ranges must initialize a matching model.
 * Only the owner calls clear, after the last reader has finished. */

enum { SIQS_RESIEVE_MODEL_FLOOR = 1024,
       SIQS_RESIEVE_MODEL_METHODS = 9 };

typedef struct siqs_resieve_model {
  const uint32_t *prime;
  double *reciprocal_tail;       /* [i] = sum(1/p), p in [begin+i,end);
                                 * NULL when every catalog cut is end */
  uint32_t begin, end, span, half_interval;
  uint32_t barrett_end, one_subtract_end;  /* clipped to [begin,end] */
} siqs_resieve_model_t;

static uint32_t siqs_resieve_model_cut_for_k(const siqs_resieve_model_t *m,
                                           uint32_t count, uint32_t k) {
  uint32_t lo = m->begin, hi = m->end;
  uint64_t threshold;
  if (count == 0 || k == UINT32_MAX) return hi;
  threshold = (uint64_t)k * m->span / count;
  if (threshold < SIQS_RESIEVE_MODEL_FLOOR)
    threshold = SIQS_RESIEVE_MODEL_FLOOR;
  if (threshold > UINT32_MAX) threshold = UINT32_MAX;
  while (lo < hi) {
    uint32_t mid = lo + (hi - lo) / 2U;
    if (m->prime[mid] <= threshold) lo = mid + 1U;
    else hi = mid;
  }
  return lo;
}

static double siqs_resieve_model_score(const siqs_resieve_model_t *m,
                                       uint32_t count, uint32_t cut) {
  uint32_t b = cut < m->barrett_end ? cut : m->barrett_end;
  uint32_t o = cut < m->one_subtract_end ? cut : m->one_subtract_end;
  double direct = (double)count * (0.7480900716050534 * (b - m->begin)
                                  + 0.2833619902945142 * (o - b)
                                  + 0.0797634926081151 * (cut - o));
  if (cut == m->end) return direct;
  return direct + 3.094692211815908 * (m->end - cut)
                + 0.2903131225661755 * 2.0 * m->span
                  * m->reciprocal_tail[cut - m->begin];
}

/* Find the global minimum first, then apply its tolerance.  Updating a running
 * winner with pairwise tolerances could chain several near-ties and select a
 * score outside the tolerance of the actual minimum.  Duplicate cuts are
 * harmless and retain the same score regardless of their catalog labels. */
static uint32_t siqs_resieve_model_choose(const siqs_resieve_model_t *m,
                                         uint32_t count) {
  static const uint32_t ks[SIQS_RESIEVE_MODEL_METHODS] =
    {0, 1, 2, 4, 8, 16, 32, 64, UINT32_MAX};
  uint32_t cuts[SIQS_RESIEVE_MODEL_METHODS], best, i;
  double scores[SIQS_RESIEVE_MODEL_METHODS], minimum, tolerance;
  if (count == 0 || m->begin == m->end ||
      m->prime[m->end - 1U] <= SIQS_RESIEVE_MODEL_FLOOR) return m->end;
  /* A sufficient all-direct bound under this frozen model. Direct costs
   * decrease across the ordered tiers, so a whole-range average <= walk
   * setup also bounds every suffix. Round direct up and walk setup down.
   * C<=64 bounds every uint64 product even for UINT32-sized ranges. */
  if (count <= 64U) {
    uint64_t nb = m->barrett_end - m->begin;
    uint64_t no = m->one_subtract_end - m->barrett_end;
    uint64_t ni = m->end - m->one_subtract_end;
    uint64_t direct = (uint64_t)count *
        (UINT64_C(749) * nb + UINT64_C(284) * no + UINT64_C(80) * ni);
    if (direct <= UINT64_C(3094) * (m->end - m->begin)) return m->end;
  }
  for (i = 0; i < SIQS_RESIEVE_MODEL_METHODS; ++i) {
    cuts[i] = siqs_resieve_model_cut_for_k(m, count, ks[i]);
    scores[i] = siqs_resieve_model_score(m, count, cuts[i]);
  }
  minimum = scores[0];
  for (i = 1; i < SIQS_RESIEVE_MODEL_METHODS; ++i)
    if (scores[i] < minimum) minimum = scores[i];
  /* Every score is nonnegative, so abs(minimum) == minimum. */
  tolerance = minimum * 1e-12;
  if (tolerance < 1e-12) tolerance = 1e-12;
  best = m->begin;
  for (i = 0; i < SIQS_RESIEVE_MODEL_METHODS; ++i)
    if (scores[i] <= minimum + tolerance && cuts[i] > best) best = cuts[i];
  return best;
}

static void siqs_resieve_model_clear(siqs_resieve_model_t *m) {
  if (m == NULL) return;
  free(m->reciprocal_tail);
  memset(m, 0, sizeof(*m));
}

static int siqs_resieve_model_init(siqs_resieve_model_t *m,
                                  const uint32_t *prime,
                                  uint32_t begin, uint32_t end,
                                  uint32_t span, uint32_t half_interval) {
  uint32_t i, count;
  uint64_t slots;
  if (m == NULL) return 0;
  memset(m, 0, sizeof(*m));
  if (begin > end || span == 0 || half_interval >= span ||
      (begin != end && prime == NULL)) return 0;
  for (i = begin; i < end; ++i)
    if (prime[i] == 0 || (i != begin && prime[i] < prime[i - 1U])) return 0;
  count = end - begin;
  if (count != 0 && prime[end - 1U] > SIQS_RESIEVE_MODEL_FLOOR) {
    slots = (uint64_t)count + 1U;
    if (slots > SIZE_MAX / sizeof(*m->reciprocal_tail)) return 0;
    m->reciprocal_tail = (double *)malloc((size_t)slots
                                         * sizeof(*m->reciprocal_tail));
    if (m->reciprocal_tail == NULL) return 0;
    m->reciprocal_tail[count] = 0.0;
    for (i = count; i != 0; --i)
      m->reciprocal_tail[i - 1U] = m->reciprocal_tail[i]
                                  + 1.0 / prime[begin + i - 1U];
  }
  m->prime = prime;
  m->begin = begin; m->end = end;
  m->span = span; m->half_interval = half_interval;
  m->barrett_end = begin;
  while (m->barrett_end < end && prime[m->barrett_end] <= half_interval)
    ++m->barrett_end;
  m->one_subtract_end = m->barrett_end;
  while (m->one_subtract_end < end && prime[m->one_subtract_end] < span)
    ++m->one_subtract_end;
  return 1;
}

static uint32_t siqs_resieve_model_cutoff(const siqs_resieve_model_t *m,
                                         uint32_t count) {
  return siqs_resieve_model_choose(m, count);
}

/******************************************************************************/


#define SIQS_MATRIX_EXTRA_RELS(ctx) \
    ((ctx)->params.max_large_primes == 1 \
      ? SIQS_MATRIX_EXTRA_RELS_1LP_DEFAULT \
      : SIQS_MATRIX_EXTRA_RELS_2LP_DEFAULT)
/* Automatic d retains d=1 unless the selected kN is 1 modulo 8.  For that
 * residue, the d=2 normalized polynomial has expected 2-adic valuation 3,
 * rather than 2 for d=1, so its complete local score is 3*ln(2). */
/* Multiplier selection is worth shortening while it is a material part of a
 * full factorization.  Through 144 bits, score 1, 2, and all odd square-free
 * k <= 255 through FB/20.  Per-band refinement can then rescore its best five
 * candidates more deeply.  Fresh order-balanced sweeps of the original
 * four-finalist form found up to 3% mean gains and cut 4--10% from the
 * baseline's slowest decile at 65--144 bits.  A later corpus pass found the
 * fifth finalist inexpensive and favorable in aggregate.  A constant divisor
 * tied an in-band ramp, while refinement below 65 or above 144 did not repay
 * its cost.
 *
 * From 145 bits, use the complete set in a cascade.  Through 200 bits its
 * depths grow with the factor base, clamped to the eventual fixed values:
 * FB/40 [32,64] -> top 8/12 -> FB/12 [128,512] -> top 3 plus 0.05 near-ties
 * -> FB/3 [1,2000].  From the 201-bit band onward use fixed 64/512/2000
 * depths.
 * Fresh order-balanced 1,000-input sweeps favored the relative depths at
 * 178, 183, 188, and 193 bits and were effectively tied at 198 bits.  The
 * cascade also does substantially less work than scoring the former k <= 127
 * set through depth 1000.
 *
 * Candidate limits grow only where their measured savings repay the fixed
 * selector cost.  Odd/even ceilings are 255/26 at 145--166 bits, 511/26 at
 * 167--200, 1023/26 at 201--221, and 2047/100 from 222 bits.  The first-stage
 * survivor count grows from 8 to 12 at 167 bits, and from 300 bits the deep
 * cascade scores to 256/2048/32768 accepted primes (top 32 -> 4 + 0.10 gap).
 * Below 145 bits retain the old odd <= 255 pool and multiplier 2 alone among
 * the evens. */
#ifndef SIQS_MULTIPLIER_MAX
# define SIQS_MULTIPLIER_MAX 2047U
#endif
#ifndef SIQS_MULTIPLIER_EVEN_MAX
# define SIQS_MULTIPLIER_EVEN_MAX 100U
#endif
#ifndef SIQS_MULTIPLIER_CASCADE_FIRST_BITS
# define SIQS_MULTIPLIER_CASCADE_FIRST_BITS 145U
#endif
#ifndef SIQS_MULTIPLIER_CASCADE_FIXED_FIRST_BITS
# define SIQS_MULTIPLIER_CASCADE_FIXED_FIRST_BITS 201U
#endif
#ifndef SIQS_MULTIPLIER_SEARCH_DIVISOR
# define SIQS_MULTIPLIER_SEARCH_DIVISOR 20U
#endif
#ifndef SIQS_MULTIPLIER_SEARCH_DEPTH
# define SIQS_MULTIPLIER_SEARCH_DEPTH 1000U
#endif
#ifndef SIQS_MULTIPLIER_SEARCH_FLOOR
# define SIQS_MULTIPLIER_SEARCH_FLOOR 1U
#endif
#if SIQS_MULTIPLIER_MAX < 1 || SIQS_MULTIPLIER_MAX > 4095 || \
    !(SIQS_MULTIPLIER_MAX & 1)
# error "SIQS_MULTIPLIER_MAX must be an odd value from 1 through 4095"
#endif
#if SIQS_MULTIPLIER_EVEN_MAX < 0 || SIQS_MULTIPLIER_EVEN_MAX > 4094 || \
    (SIQS_MULTIPLIER_EVEN_MAX & 1)
# error "SIQS_MULTIPLIER_EVEN_MAX must be a nonnegative even value through 4094"
#endif
#if SIQS_MULTIPLIER_SEARCH_FLOOR < 1
# error "SIQS_MULTIPLIER_SEARCH_FLOOR must be positive"
#endif
#if SIQS_MULTIPLIER_SEARCH_DEPTH < 1
# error "SIQS_MULTIPLIER_SEARCH_DEPTH must be positive"
#endif
#define SIQS_MULTIPLIER_CAPACITY \
    (((SIQS_MULTIPLIER_MAX + 1U) / 2U) + 1U + \
     SIQS_MULTIPLIER_EVEN_MAX / 2U)
#define SIQS_MULTIPLIER_REFINE_FINALISTS 5U
#if SIQS_MULTIPLIER_CASCADE_FIXED_FIRST_BITS < \
    SIQS_MULTIPLIER_CASCADE_FIRST_BITS
# error "fixed multiplier cascade must not precede the relative cascade"
#endif
/* Packing and polynomial arithmetic have been bounded through 596 bits.
 * The public maximum and policy coverage remain separately controlled. */
#if MPU_SIQS_MAX_BITS > 596U
# error "SIQS arithmetic bounds have only been validated through 596 bits"
#endif

#define SIQS_SIEVE_SCORE_BITS 8U
#define SIQS_SIEVE_SCORE_TOP  (1U << (SIQS_SIEVE_SCORE_BITS - 1U))
#define SIQS_SIEVE_SCORE_MAX  ((1U << SIQS_SIEVE_SCORE_BITS) - 1U)

typedef struct {
  uint32_t divisor1, minimum1, maximum1, keep1;
  uint32_t divisor2, minimum2, maximum2, keep2;
  double gap2;
  uint32_t divisor3, maximum3;
} siqs_multiplier_cascade_t;

#ifndef SIQS_MULTIPLIER_CASCADE
# define SIQS_MULTIPLIER_CASCADE \
    40U, 32U, 64U, 8U, 12U, 128U, 512U, 3U, 0.05, 3U, 2000U
#endif
static const siqs_multiplier_cascade_t siqs_multiplier_cascade = {
  SIQS_MULTIPLIER_CASCADE
};
static const siqs_multiplier_cascade_t siqs_multiplier_cascade_deep = {
  40U, 128U, 256U, 32U,       /* S1:   256 accepted (~p <=   3670), top 32 */
  12U, 512U, 2048U, 4U, 0.10, /* S2:  2048 accepted (~p <=  38900), top 4 + <= 0.10 */
  3U, 32768U                  /* S3: 32768 accepted (~p <= 838000) */
};
#define SIQS_POSTFILTER_MAX_SMALL  256U
#define SIQS_HASH_EMPTY        UINT64_C(0)
/* Retained partials dominate relation-side storage.  Pack their factor-base
 * row and exponent into one checked word, while leaving smooth relations wide
 * so their factor vectors can move directly into the full-relation array. */
#define SIQS_PACKED_FACTOR_ROW_BITS 22U
#define SIQS_PACKED_FACTOR_ROW_MASK \
  ((1U << SIQS_PACKED_FACTOR_ROW_BITS) - 1U)
#define SIQS_PACKED_FACTOR_EXP_MAX \
  (UINT32_MAX >> SIQS_PACKED_FACTOR_ROW_BITS)
/* For N < 2^596 and k < 2^12, the validated q/M/d envelope gives
 * A < 2^512 and |B| <= 9*A. The terms besides kN total less than
 * 2^574, below the gap between kN and 2^608. A nonzero Q contributes
 * at most 607 copies of any prime; the A/d extras add at most 17.
 * Thus a raw exponent is <= 624, below this layout's 1023 ceiling.
 * Zero Q takes the divisor path instead.  Cycle sums use wide exponents.
 * The relation checker verifies the bound and packing boundaries. */
#define SIQS_RAW_BLOCK_INITIAL (1U << 14)
#define SIQS_RAW_BLOCK_MAX     (1U << 20)

/*----------------------------------------------------------------------------
 * Parameter policies
 *----------------------------------------------------------------------------*/

typedef struct {
  double begin;
  double step_or_end;
  uint16_t first_bits;
  uint16_t last_bits;
} siqs_policy_curve_t;

typedef struct {
  double amount;
  int16_t numerator_at_first;
  int8_t numerator_step;
  uint8_t denominator;
} siqs_policy_ratio_t;

typedef struct {
  const char *name;
  uint16_t first_bits;
  uint16_t last_bits;
  uint8_t production_large_primes;
  uint8_t q_count;
  uint8_t stage1_bias_base;
  uint8_t stage1_bias_step_bits;
  uint16_t stage1_bias_origin_bits;
  siqs_policy_curve_t k_l;
  siqs_policy_curve_t k_r;
  uint8_t sieve_free_units;
  uint16_t sieve_start_prime_floor;
  uint16_t fb_floor;
  uint16_t relation_extra;
  uint8_t multiplier_refine_divisor;
  uint32_t fixed_half_interval;
  siqs_policy_curve_t fb_coefficient;
  siqs_policy_curve_t interval_base_scale;
  siqs_policy_ratio_t interval_lp_scale;
  siqs_policy_curve_t sieve_hit_exponent;
  double sieve_start_index_exponent;
  uint32_t half_interval_floor;  /* derived intervals; zero uses 4096 */
  /* Zero selects the default scale of 1. Scale FB and K_L before rounding
   * the derived sizes/bounds, and scale R2 after resolving its base bound. */
  double fb_scale;
  double lp_scale;
  double r2_scale;
} siqs_policy_band_t;

typedef struct {
  const siqs_policy_band_t *band;
  uint32_t max_large_primes;
  uint32_t q_count;
  double lp_multiplier;
  double residual_multiplier;   /* zero means derive R from the final LP */
  uint32_t sieve_free_units;
  uint32_t sieve_start_prime_floor;
  double sieve_start_index_exponent;
  uint32_t fb_floor;
  uint32_t relation_extra;
  uint32_t multiplier_refine_divisor;
  uint32_t fixed_half_interval;
  uint8_t stage1_bias;
  double fb_coefficient;
  double interval_scale;
  double sieve_hit_exponent;
  double fb_scale;
  double lp_scale;
  double r2_scale;
} siqs_policy_t;

/* LINEAR permits extrapolation from its origin.  RAMP stores exact endpoints
 * and permits interpolation only.  The reserved pair denotes derived R;
 * it must never be evaluated as a numeric curve. */
#define SIQS_POLICY_LINEAR(base, step, origin) \
  { (base), (step), (origin), UINT16_MAX }
#define SIQS_POLICY_RAMP(beg, end, first_bits, last_bits) \
  { (beg), (end), (first_bits), (last_bits) }
#define SIQS_R_DERIVED_FROM_LP \
  { 0.0, 0.0, UINT16_MAX, UINT16_MAX }
#define SIQS_POLICY_RATIO(amount, numerator, step, denominator) \
  { (amount), (numerator), (step), (denominator) }

/*
 * Primary policy
 * --------------
 * Bands use the bit size of the post-trial cofactor N, before multiplying by
 * k.  Each row is a complete collection policy: LP mode, q, factor base,
 * interval and scoring choices must be evaluated together.
 *
 * Row layout, after the name and bit range:
 *   LP count, q; candidate-bias base, step width and origin;
 *   K_L, K_R; sieve rounding reserve, sieve-prime floor, factor-base floor;
 *   initial relation surplus, multiplier-refinement divisor;
 *   fixed half interval; FB coefficient, interval scale and LP adjustment;
 *   sieve-hit exponent, optional sieve-start index exponent;
 *   derived half-interval floor (zero uses 4096).
 * A zero refinement divisor disables the second multiplier-scoring stage.
 *
 * LP and residual bounds
 * ----------------------
 * With P the actual largest factor-base prime, LP = floor(K_L * P).
 * Derived R equals the final capped LP in 1LP, or LP * P in 2LP.
 * Explicit K_R instead gives floor(K_R * P) or floor(K_R * P^2).
 * The LP policy cap and residual-product width cap apply afterward.
 * K_L = 1 admits only smooth relations, despite using the 1LP collection path.
 *
 * Geometry and scoring
 * --------------------
 * A fixed half interval overrides the interval curves; otherwise the base
 * scale is multiplied by the optional LP adjustment.  LINEAR origins need
 * not coincide with band boundaries, so moving a boundary need not retune
 * the remaining geometry.  An explicit floor also bounds a linear interval
 * curve that falls below zero near its origin.
 * The first-sieved-prime index starts at cbrt(FB), raised by an optional
 * FB-index exponent and a prime-value floor.  Omitted primes are removed
 * exactly in the candidate postfilter.
 * The sieve-hit exponent sets a separate nominal candidate bound, raised
 * to at least 2R; the fine filter and cofactor acceptance use the final R.
 *
 * Tuning notes
 * ------------
 * - FB and interval choices balance collection and matrix costs.
 * - Prefer coherent bands over small, noisy per-bit timing wins.
 * - The lower 2LP bands have been tuned jointly with their K curves.
 *   High-bit extrapolations remain provisional; see the per-band notes.
 *
 * Attribution
 * -----------
 * JML SIQS motivated testing larger omitted-small-prime regions.  The index
 * exponent and prime-floor choices here were selected by our own sweeps.
 */
static const siqs_policy_band_t siqs_policy_bands[] = {
  /* Smooth-only low bands use BIDS with small factor bases. */
  /* This lets us quickly and safely factor micro-inputs. */
  { "smooth_k1_q1_micro", 1, 20, 1, 1, 0, 0, 0,
    SIQS_POLICY_LINEAR(1.0, 0.0, 1), SIQS_R_DERIVED_FROM_LP,
    8, 0, 36, 2, 0, 256,
    SIQS_POLICY_LINEAR(0.690, 0.0136, 16),
    SIQS_POLICY_LINEAR(0.0, 0.0, 1),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0, 65), 0.0, 0, 0, 0, 0 },
  /* Small q=1 inputs: nearest eligible prime, one backup, then recovery. */
  { "smooth_k1_q1_geometry_ramp", 21, 30, 1, 1, 8, 0, 0,
    SIQS_POLICY_LINEAR(1.0, 0.0, 21), SIQS_R_DERIVED_FROM_LP,
    8, 0, 12, 2, 4, 0,
    SIQS_POLICY_LINEAR(0.3918, (0.3720 - 0.3918) / 9.0, 22),
    SIQS_POLICY_LINEAR(0.0, 0.166 / 9.0, 22),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0, 65), 0.0, 256, 0, 0, 0 },
  /* Preserve the interior FB counts while joining the tuned endpoints.
   * The interval floor holds M at 1792 through 48 bits, then 2048. */
  { "smooth_k1_q2_geometry_ramp", 31, 50, 1, 2, 0, 3, 30,
    SIQS_POLICY_LINEAR(1.0, 0.0, 31), SIQS_R_DERIVED_FROM_LP,
    8, 0, 14, 4, 4, 0,
    SIQS_POLICY_RAMP(0.3310, 0.3053, 31, 50),
    SIQS_POLICY_RAMP(0.0, 0.3095, 31, 50),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0, 65), 0.0, 1792, 0, 0, 0 },
  { "smooth_k1_q3_geometry_ramp", 51, 73, 1, 3, 0, 3, 50,
    SIQS_POLICY_LINEAR(1.0, 0.0, 50), SIQS_R_DERIVED_FROM_LP,
    8, 0, 32, 4, 8, 0,
    SIQS_POLICY_RAMP(0.306, 0.3075, 50, 73),
    SIQS_POLICY_RAMP(0, 0.96, 50, 73),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0, 65), 0.0, 0, 0, 0, 0 },
  /* The low-end FB fit joins the established q4 curve at 81 bits.
   * A single 74-95 fit regressed around 86-87 bits. */
  { "smooth_k1_q4_low_transition", 74, 80, 1, 4, 6, 0, 0,
    SIQS_POLICY_LINEAR(1.0, 0.0, 81), SIQS_R_DERIVED_FROM_LP,
    8, 0, 48, 4, 8, 0,
    SIQS_POLICY_RAMP(0.3033, 0.3104, 74, 80),
    SIQS_POLICY_LINEAR(0.78, 0.03, 81),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0, 65), 0.0, 0, 0, 0, 0 },
  { "smooth_k1_q4_fb_low", 81, 95, 1, 4, 6, 0, 0,
    SIQS_POLICY_LINEAR(1.0, 0.0, 81), SIQS_R_DERIVED_FROM_LP,
    8, 0, 48, 4, 8, 0,
    SIQS_POLICY_LINEAR(0.311589139, 0.0000229912, 81),
    SIQS_POLICY_LINEAR(0.78, 0.03, 81),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0, 65), 0.0, 0, 0, 0, 0 },
  { "one_lp_k2_q5_geometry_ramp", 96, 103, 1, 5, 10, 3, 96,
    SIQS_POLICY_LINEAR(2.0, 0.0, 96), SIQS_R_DERIVED_FROM_LP,
    8, 0, 160, 2, 6, 0,
    SIQS_POLICY_LINEAR(0.308695990712, -0.000554318961222, 96),
    SIQS_POLICY_LINEAR(1.649, 0.03, 96),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0, 100), 0.45, 0, 0, 0, 0 },
  { "one_lp_k4_q6_geometry_ramp", 104, 113, 1, 6, 14, 4, 104,
    SIQS_POLICY_LINEAR(4.0, 0.0, 104), SIQS_R_DERIVED_FROM_LP,
    8, 0, 160, 0, 6, 0,
    SIQS_POLICY_RAMP(0.3012, 0.2919, 104, 113),
    SIQS_POLICY_RAMP(0.3651, 0.7465, 104, 113),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0, 117), 0.45, 0, 0, 0, 0 },
  { "one_lp_k4_q7_interval_ramp", 114, 144, 1, 7, 14, 0, 0,
    SIQS_POLICY_LINEAR(4.0, 0.0, 114), SIQS_R_DERIVED_FROM_LP,
    8, 0, 160, 0, 6, 0,
    SIQS_POLICY_LINEAR(0.309768359, 0.0003559297, 130),
    SIQS_POLICY_LINEAR(0.927, 0.042, 134),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0, 140), 0.45, 0, 0, 0, 0 },
  /* Multiplier selection widens at 167 bits within this band; see
   * siqs_multiplier_policy(). Its FB-based cascade-depth clamps can
   * introduce other crossovers when these curves are retuned. */
  { "one_lp_q8_combined_ramp", 145, 184, 1, 8, 14, 0, 0,
    SIQS_POLICY_RAMP(8, 20, 145, 184), SIQS_R_DERIVED_FROM_LP,
    8, 0, 160, 96, 0, 0,
    SIQS_POLICY_RAMP(0.314977, 0.325764, 145, 184),
    SIQS_POLICY_RAMP(0.8115, 1.3674, 145, 184),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0003, 150), 0.45, 0, 0, 0, 0 },
  /* Keep FB small enough to use BIDS through 197 bits.  Use 401 prime floor
   * to skip dense sieve progressions.  FB/M tuned for small solver. */
  { "one_lp_q9_bids_ramp", 185, 197, 1, 9, 16, 0, 0,
    SIQS_POLICY_LINEAR(27.5, 0.0, 185), SIQS_R_DERIVED_FROM_LP,
    8, 401, 160, 96,
    0, 0,
    SIQS_POLICY_RAMP(0.32116576, 0.32101272, 185, 197),
    SIQS_POLICY_RAMP(0.879870, 1.280239, 185, 197),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0003, 150), 0.0, 0, 0, 0, 0 },
  /* Above BIDS crossover, tune for matrix solver.
   * Use FB^0.45 index cutoff to skip more dense progressions as FB grows. */
  { "one_lp_q9_upper_ramp", 198, 218, 1, 9, 15, 0, 0,
    SIQS_POLICY_LINEAR(30.5, 0.0, 198), SIQS_R_DERIVED_FROM_LP,
    8, 0, 160, 96,
    0, 0,
    SIQS_POLICY_RAMP(0.32514610, 0.33388661, 198, 218),
    SIQS_POLICY_RAMP(1.287917, 1.541635, 198, 218),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0003, 150), 0.45, 0, 0, 0, 0 },
  { "one_lp_k48_q10_geometry_ramp", 219, 236, 1, 10, 11, 0, 0,
    SIQS_POLICY_LINEAR(48.0, 0.0, 219), SIQS_R_DERIVED_FROM_LP,
    8, 401, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.3325, 0.00029, 219),
    SIQS_POLICY_LINEAR(1.17545454545, 0.0, 219),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0003, 150), 0.0, 0, 0, 0, 0 },
  /* Geometry stays anchored at 232, independently of the 237-bit start. */
  { "one_lp_k72_q10_fb_taper", 237, 245, 1, 10, 9, 0, 0,
    SIQS_POLICY_LINEAR(72.0, 0.0, 237), SIQS_R_DERIVED_FROM_LP,
    8, 401, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.340488506709531, -0.001055481282083, 232),
    SIQS_POLICY_LINEAR(1.238537142850445, -0.036017142857150, 232),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0003, 150), 0.0, 0, 0, 0, 0 },
  /* The base interval includes the LP adjustment; leave its ratio at zero. */
  { "two_lp_q11_geometry_ramp", 246, 269, 2, 11, 14, 0, 0,
    SIQS_POLICY_LINEAR(112.0, 0.0, 246), SIQS_POLICY_LINEAR(168.0, 0.0, 246),
    8, 401, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.3051, 0.00015, 246),
    SIQS_POLICY_LINEAR(0.53913, -0.0028915, 246),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.205, 0.000015217391304347357, 246), 0.0, 0, 0, 0, 0 },
  { "two_lp_mid_fb_release", 270, 299, 2, 11, 12, 0, 0,
    SIQS_POLICY_RAMP(112.0, 166.0, 270, 299), SIQS_POLICY_RAMP(168.0, 250.0, 270, 299),
    8, 401, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.30794, 0.000299, 270),
    SIQS_POLICY_LINEAR(0.45, -0.0064759, 270),
    SIQS_POLICY_RATIO(0.15231778066, 0, 1, 30),
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.0, 0, 0, 0, 0 },
  /* Start q=12 early for safety: difficult 300/310-bit cases consumed less
   * of the polynomial budget than with q=11. */
  { "two_lp_q12_safety_bridge", 300, 310, 2, 12, 9, 0, 0,
    SIQS_POLICY_RAMP(208.0, 248.0, 300, 310), SIQS_R_DERIVED_FROM_LP,
    16, 896, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.3143, 0.00029, 300),
    SIQS_POLICY_LINEAR(0.25, 0.0, 305),
    SIQS_POLICY_RATIO(0.15231778066, 50, -1, 50),
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.0, 0, 0, 0, 0 },
  { "two_lp_high_q12_interval_rise", 311, 330, 2, 12, 9, 0, 0,
    SIQS_POLICY_RAMP(248.0, 280.0, 311, 330), SIQS_R_DERIVED_FROM_LP,
    16, 1024, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.3167, 0.00025, 311),
    /* Continue the interval ramp to 331 bits. */
    SIQS_POLICY_RAMP(0.25, 0.44, 311, 331),
    SIQS_POLICY_RATIO(0.15231778066, 39, -1, 50),
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.0, 0, 0, 0, 0 },
  { "two_lp_high_q12_interval_bridge", 331, 360,
    2, 12, 9, 0, 0,
    SIQS_POLICY_RAMP(280.0, 384.0, 331, 400),                /* K_L     */
    SIQS_POLICY_RAMP(280.0, 768.0, 331, 400),                /* K_R     */
    16, 1600, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.31466, 0.00020, 331),               /* FB      */
    SIQS_POLICY_RAMP(0.44, 0.5071, 331, 360),                /* M       */
    SIQS_POLICY_RATIO(0.15231778066, 19, -1, 50),            /* M ratio */
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.0, 0,           /* sieve-e */
    .fb_scale = 1.10 },
  /* Shorter M screened at 380/400 bits. */
  { "two_lp_high_q12_interval_finish", 361, 400,
    2, 12, 12, 0, 0,
    SIQS_POLICY_RAMP(280.0, 384.0, 331, 400),                /* K_L     */
    SIQS_POLICY_RAMP(280.0, 768.0, 331, 400),                /* K_R     */
    16, 384, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.31322, 0.000202, 331),              /* FB      */
    SIQS_POLICY_RAMP(0.5046, 0.4063, 361, 400),              /* M       */
    SIQS_POLICY_RATIO(0.15231778066, -11, -1, 50),           /* M ratio */
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.0, 0, 0,0,0},   /* sieve-e */
  /* Slower FB growth, M from 400/410/420/430 screening. */
  { "two_lp_q12_high_level", 401, 430,
    2, 12, 12, 0, 0,
    SIQS_POLICY_RAMP(384.0, 416.0, 401, 430),                /* K_L     */
    SIQS_POLICY_RAMP(768.0, 1024.0, 401, 430),               /* K_R     */
    16, 384, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.32670, -0.000248, 401),             /* FB */
    SIQS_POLICY_RAMP(0.4038, 0.3040, 401, 430),              /* M */
    SIQS_POLICY_RATIO(0.15231778066, -51, -1, 50),           /* M ratio */
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.0, 0, 0,0,0},   /* sieve-e */
  /* Shorter M screened in 2LP at 431, 460, and 500 bits. */
  { "two_lp_q13_vhigh", 431, 512,
    2, 13, 12, 0, 0,
    SIQS_POLICY_RAMP(416.0, 512.0, 431, 512),                /* K_L     */
    SIQS_POLICY_RAMP(1024.0, 1536.0, 431, 512),              /* K_R     */
    16, 384, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.31926, -0.000248, 431),             /* FB */
    SIQS_POLICY_RAMP(0.2274, 0.1788, 431, 512),              /* M */
    SIQS_POLICY_RATIO(0.15231778066, -81, -1, 50),           /* M ratio */
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.0, 0, 0,0,0 }   /* sieve-e */
};


/* Separate 3LP policies, selected by default from 361 bits or by --3lp.
 * This table may leave gaps: use ordinary policies wherever no row matches.
 * Keep the ordinary table above independent for --2lp and smaller inputs. */
static const siqs_policy_band_t siqs_tlp_policy_bands[] = {
  /* 3LP is slower down at these sizes, but we leave them supported for
   * testing.  Somewhere in the 100 to 120 digit range is where it should
   * start paying off. */
  { "3lp_mid_fb_release", 270, 299, 3, 11, 12, 0, 0,
    SIQS_POLICY_RAMP(112.0, 166.0, 270, 299), SIQS_POLICY_RAMP(168.0, 250.0, 270, 299),
    8, 401, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.30563, 0.000087, 270),
    SIQS_POLICY_LINEAR(0.45, -0.0064759, 270),
    SIQS_POLICY_RATIO(0.15231778066, 0, 1, 30),
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.0, 0, 0,0,0},
  { "3lp_q12_safety_bridge", 300, 310, 3, 12, 12, 0, 0,
    SIQS_POLICY_RAMP(208.0, 248.0, 300, 310), SIQS_R_DERIVED_FROM_LP,
    16, 384, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.30947805274395174, 0.00017299534431592934, 300),
    SIQS_POLICY_LINEAR(0.25, 0.0, 305),
    SIQS_POLICY_RATIO(0.15231778066, 50, -1, 50),
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.0, 0, 0,0,0},
  { "3lp_high_q12_interval_rise", 311, 330, 3, 12, 12, 0, 0,
    SIQS_POLICY_RAMP(248.0, 280.0, 311, 330), SIQS_R_DERIVED_FROM_LP,
    16, 384, 160, 96, 0, 0,
    SIQS_POLICY_RAMP(0.31138, 0.31466, 311, 331),
    SIQS_POLICY_RAMP(0.25, 0.44, 311, 331),
    SIQS_POLICY_RATIO(0.15231778066, 39, -1, 50),
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.0, 0,
    .fb_scale = 0.85, .lp_scale = 0.75, .r2_scale = 4.0 },
  /* 3LP starts being faster around 330-350 bits, but we hold off the
   * default until 361 bits, as 3LP is higher memory. */
  { "3lp_high_q12_interval_bridge", 331, 360,
    3, 12, 12, 0, 0,
    SIQS_POLICY_RAMP(280.0, 384.0, 331, 400),                /* K_L     */
    SIQS_POLICY_RAMP(280.0, 768.0, 331, 400),                /* K_R     */
    16, 384, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.31466, 0.00020, 331),               /* FB      */
    SIQS_POLICY_RAMP(0.44, 0.5071, 331, 360),                /* M       */
    SIQS_POLICY_RATIO(0.15231778066, 19, -1, 50),            /* M ratio */
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.0, 0,           /* sieve-e */
    /* Measured on two 350-bit full factorizations. */
    .fb_scale = 0.85, .lp_scale = 0.75, .r2_scale = 4.0 },
  /* From 361 bits, skip primes below 1600 and at least floor(FB^0.40)
   * entries, subject to the postfilter limit. */
  { "3lp_high_q12_interval_finish", 361, 400,
    3, 12, 12, 0, 0,
    SIQS_POLICY_RAMP(280.0, 384.0, 331, 400),                /* K_L     */
    SIQS_POLICY_RAMP(280.0, 768.0, 331, 400),                /* K_R     */
    16, 1600, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.31322, 0.000202, 331),              /* FB      */
    SIQS_POLICY_RAMP(0.5046, 0.4063, 361, 400),              /* M       */
    SIQS_POLICY_RATIO(0.15231778066, -11, -1, 50),           /* M ratio */
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.40, 0,          /* sieve-e */
    .fb_scale = 1.00, .lp_scale = 1.20, .r2_scale = 4.0 },
  { "3lp_q12_high_level", 401, 423,
    3, 12, 12, 0, 0,
    SIQS_POLICY_RAMP(384.0, 416.0, 401, 430),                /* K_L     */
    SIQS_POLICY_RAMP(768.0, 1024.0, 401, 430),               /* K_R     */
    16, 1600, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.327126, -0.000032, 401),            /* FB */
    SIQS_POLICY_RAMP(0.4038, 0.3040, 401, 430),              /* M */
    SIQS_POLICY_RATIO(0.15231778066, -51, -1, 50),           /* M ratio */
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.40, 0,          /* sieve-e */
    .fb_scale = 1.00, .lp_scale = 1.20, .r2_scale = 4.0 },
  /* Extend the q13 curves to 424, FB growth restored */
  { "3lp_q13_vhigh", 424, 512,
    3, 13, 12, 0, 0,
    SIQS_POLICY_RAMP(407.7, 512.0, 424, 512),                /* K_L     */
    SIQS_POLICY_RAMP(979.75, 1536.0, 424, 512),              /* K_R     */
    16, 1600, 160, 96, 0, 0,
    SIQS_POLICY_LINEAR(0.32579, -0.000086, 431),             /* FB */
    SIQS_POLICY_RAMP(0.268484, 0.11410887, 424, 512),        /* M */
    SIQS_POLICY_RATIO(0.15231778066, -74, -1, 50),           /* M ratio */
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.40, 0,          /* sieve-e */
    /* In 2LP, factor base was low to save memory.  Allow more in 3LP. */
    .fb_scale = 1.00, .lp_scale = 1.20, .r2_scale = 4.0 },
  { "3lp_q14_extended", 513, 596,
    3, 14, 12, 0, 0,
    SIQS_POLICY_LINEAR(512.0, 0.0, 513),                     /* K_L     */
    SIQS_POLICY_LINEAR(1536.0, 0.0, 513),                    /* K_R     */
    16, 1600, 160, 96, 0, 0,
    /* Hold the 512-bit coefficients while the base and interval grow. */
    SIQS_POLICY_LINEAR(0.318653, -0.000171, 513),            /* FB */
    SIQS_POLICY_LINEAR(0.11410887, 0.0, 513),                /* M */
    SIQS_POLICY_RATIO(0.15231778066, -162, 0, 50),           /* M ratio */
    SIQS_POLICY_LINEAR(0.18, 0.0003, 150), 0.40, 0,          /* sieve-e */
    .fb_scale = 1.00, .lp_scale = 1.20, .r2_scale = 4.0 }
};

/* Retry low q=1/q=2 failures with q=1 at 8K and 16K.
 * Each interval changes the target for q=1's two A choices. */
#define SIQS_LOW_SMOOTH_RECOVERY_POLICY(name, interval) \
  { (name), 1, 41, 1, 1, 0, 0, 0, \
    SIQS_POLICY_LINEAR(1.0, 0.0, 1), SIQS_R_DERIVED_FROM_LP, \
    8, 0, 40, 2, 0, (interval), \
    SIQS_POLICY_LINEAR(0.315, 0.0, 65), \
    SIQS_POLICY_LINEAR(0.0, 0.0, 1), \
    SIQS_POLICY_RATIO(0.0, 0, 0, 0), \
    SIQS_POLICY_LINEAR(0.15, 0.0, 65), 0.0, 0, 0, 0, 0 }

static const siqs_policy_band_t siqs_recovery_policies[] = {
  SIQS_LOW_SMOOTH_RECOVERY_POLICY(
      "smooth_k1_q1_low_recovery_8k", 8U * 1024U),
  SIQS_LOW_SMOOTH_RECOVERY_POLICY(
      "smooth_k1_q1_low_recovery_16k", 16U * 1024U),
  /* Low-bit BIDS audits did not need this 1LP safety fallback.
   * Retain it defensively; its allocation and sieve work
   * occur only after earlier attempts fail. */
  { "one_lp_k60_q1_low_recovery_96k", 1, 50, 1, 1, 0, 0, 0,
    SIQS_POLICY_LINEAR(60.0, 0.0, 1), SIQS_R_DERIVED_FROM_LP,
    8, 0, 40, 4, 0, 96U * 1024U,
    SIQS_POLICY_LINEAR(0.315, 0.0, 42),
    SIQS_POLICY_LINEAR(0.0, 0.0, 1),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0, 42), 0.0, 0, 0, 0, 0 },
  /* Rare smooth-only q=3 exhaustion can leave only trivial dependencies
   * (e.g. 39586268787172817).  Retain the recovery FB/interval geometry, but
   * admit one-LP partials to obtain new relations after that policy fails. */
  { "one_lp_k60_q3_recovery", 50, 64, 1, 3, 0, 0, 0,
    SIQS_POLICY_LINEAR(60.0, 0.0, 50), SIQS_R_DERIVED_FROM_LP,
    8, 0, 40, 4, 0, 0,
    SIQS_POLICY_LINEAR(0.315, 0.0, 65),
    SIQS_POLICY_LINEAR(0.0, 0.041666666666666667, 50),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0, 65), 0.0, 0, 0, 0, 0 },
  /* K60 cannot create missing q=3 A products.  After q=3 attempts
   * fail, use pair families with the same low-band FB/interval geometry.
   * Larger 65--80-bit targets need not fit a pair, so keep this local. */
  { "one_lp_k60_q2_geometry_recovery", 50, 64, 1, 2, 0, 0, 0,
    SIQS_POLICY_LINEAR(60.0, 0.0, 50), SIQS_R_DERIVED_FROM_LP,
    8, 0, 40, 4, 0, 0,
    SIQS_POLICY_LINEAR(0.315, 0.0, 65),
    SIQS_POLICY_LINEAR(0.0, 0.041666666666666667, 50),
    SIQS_POLICY_RATIO(0.0, 0, 0, 0),
    SIQS_POLICY_LINEAR(0.15, 0.0, 65), 0.0, 0, 0, 0, 0 }
};
#undef SIQS_LOW_SMOOTH_RECOVERY_POLICY

#undef SIQS_POLICY_LINEAR
#undef SIQS_POLICY_RAMP
#undef SIQS_R_DERIVED_FROM_LP
#undef SIQS_POLICY_RATIO

#define SIQS_POLICY_BAND_COUNT \
  ((uint32_t)(sizeof(siqs_policy_bands) / sizeof(siqs_policy_bands[0])))

#define SIQS_TLP_POLICY_BAND_COUNT \
  ((uint32_t)(sizeof(siqs_tlp_policy_bands) / sizeof(siqs_tlp_policy_bands[0])))

#define SIQS_RECOVERY_POLICY_COUNT \
  ((uint32_t)(sizeof(siqs_recovery_policies) / \
              sizeof(siqs_recovery_policies[0])))


typedef struct {
  uint32_t p;
  uint32_t sqrt_kn;
  uint8_t logp;
} siqs_fb_t;

typedef struct {
  uint32_t row;
  uint32_t exponent;
} siqs_factor_t;

typedef union {
  siqs_factor_t *wide;
  uint32_t *packed;
} siqs_raw_factors_t;

typedef struct {
  mpz_t y;
  mpz_t q;
  mpz_t rest;
  siqs_factor_t *factors;
  uint32_t factor_alloc;
} siqs_eval_workspace_t;

#if SIQS_RESIDUAL_FIRST
typedef struct { mpz_t norm, distinct; } siqs_rf_norm_t;
#endif

typedef struct {
  mpz_t y;
  siqs_raw_factors_t factors;
  uint32_t nfactors;
  uint64_t lp1;
  uint64_t lp2;
  uint64_t lp3; /* 1 for legacy records; 0 marks a queued 3LP cofactor. */
#if SIQS_RESIDUAL_FIRST
  siqs_rf_norm_t *rf_norm; /* Non-NULL only in a private norm packet. */
#endif
} siqs_raw_relation_t;

typedef struct siqs_raw_block_t {
  struct siqs_raw_block_t *previous;
  size_t used;
  size_t capacity;
  uint64_t payload_alignment;  /* Align the immediately following payload. */
} siqs_raw_block_t;

typedef struct {
  siqs_raw_block_t *current;
} siqs_raw_arena_t;

typedef struct {
  mpz_t y;
  siqs_factor_t *factors;
  uint32_t nfactors;
  uint32_t lp_packed; /* Only immutable LP originals use packed storage. */
} siqs_full_relation_t;

typedef struct {
  uint64_t label;
  siqs_raw_relation_t *relation;
} siqs_one_lp_anchor_t;

typedef struct {
  siqs_one_lp_anchor_t *anchors;
  uint32_t count;
  uint32_t alloc;
  uint32_t grow_at;
  mpz_t y;
  mpz_t large_prime;
  mpz_t inverse;
  int initialized;
} siqs_one_lp_state_t;

typedef struct {
  mpz_t *values;
  uint8_t *primality;
  uint32_t count;
  uint32_t alloc;
  siqs_journal_t *journal;
#ifdef DMSIQS
  ds_host *distributed;
#endif
#ifdef SIQS_TIMING
  uint64_t cofactor_time;   /* Splitter/validation microseconds, summed over workers. */
  uint64_t cofactor_calls;  /* Split attempts, excluding early cofactor checks. */
  uint64_t primality_time; /* Cofactor pretest microseconds, summed over workers. */
  uint64_t primality_prime, primality_composite; /* Pretest answers. */
  uint64_t matrix_time, solver_time, dependency_time; /* Coordinator wall time. */
  siqs_profile_t profile;
#endif
} siqs_factor_array_t;

#define SIQS_FACTOR_UNKNOWN   0U
#define SIQS_FACTOR_PRIME     1U
#define SIQS_FACTOR_COMPOSITE 2U

typedef struct {
  const char *policy_name;
  uint32_t bits;
  uint32_t policy_first_bits;
  uint32_t policy_last_bits;
  uint32_t max_large_primes;
  double lp_multiplier;
  double residual_multiplier;   /* zero means derive R from the final LP */
  uint32_t fb_size;
  uint32_t half_interval;
  uint32_t q_count;
  uint32_t poly_d;
  uint32_t target_relations;
  uint32_t sieve_start;
  uint32_t sieve_free_units;
  uint32_t sieve_start_prime_floor;
  double sieve_start_index_exponent;
  uint32_t fb_floor;
  uint32_t relation_extra;
  uint32_t multiplier_refine_divisor;
  uint32_t fixed_half_interval;
  uint8_t sieve_initial;
  uint8_t stage1_bias;
  uint8_t sieve_raw_scores;     /* 1: raw weights, J=0; 0: biased scores */
  uint8_t sieve_saturating;     /* score certificate requires saturation */
  uint16_t sieve_score_bound;  /* cheap raw-score upper bound; 0 if unknown */
  uint64_t large_prime_bound;
  uint64_t smooth_bound; /* Existing 1LP/2LP bound; resolver stays unchanged. */
  uint32_t tlp_cutoff;
  double tlp_smooth_bound;
  double fb_coefficient;
  double interval_scale;
  double sieve_hit_exponent;
  double sieve_hit_bound_nominal;
  double sieve_hit_residual_multiplier;
  double sieve_hit_bound;
  double log_scale;
  double fb_scale, lp_scale, r2_scale;
} siqs_parameters_t;

/* Built once per mode-3 context and borrowed read-only by its sieve workers.
 * All integer bounds remain exact even when L^2 or Q^3 exceeds uint64_t. */
typedef struct {
  mpz_t prime_limit, triple_min, gap_lower;
} siqs_tlp_policy_t;

typedef struct {
  uint64_t state;
} siqs_rng_t;

typedef struct {
  uint64_t *slots;
  uint32_t alloc;
  uint32_t count;
  uint32_t grow_at;
} siqs_hashset_t;

typedef struct {
  uint64_t value;
  uint32_t dsu_parent;
  uint32_t dsu_size;
  uint32_t tree_parent;
  uint32_t parent_edge;
  uint32_t mark;
} siqs_vertex_t;

typedef struct {
  siqs_vertex_t *vertices;
  uint32_t vertex_count;
  uint32_t vertex_alloc;
  uint32_t *table;
  uint32_t table_alloc;
  uint32_t table_grow_at;
  uint32_t mark;
  int initialized;
  /* Cycle closures are frequent in 2LP collection.  Retain both their path
   * buffers and GMP arithmetic workspace for the life of the graph. */
  uint32_t *cycle_edges;
  uint32_t cycle_edge_alloc;
  uint32_t *cycle_vertices;
  uint32_t cycle_vertex_alloc;
  mpz_t cycle_y;
  mpz_t cycle_lp_product;
  mpz_t cycle_lp_value;
  mpz_t cycle_inverse;
  mpz_t cycle_gcd;
} siqs_graph_t;

typedef struct siqs_A_search siqs_A_search_t;

typedef struct {
  /* A is the square-free factor-base product. DA = d*A is the quadratic
   * coefficient of q(x) and the divisor in q(x) = ((DA*x+B)^2-kN)/DA. */
  mpz_t A;
  mpz_t DA;
  mpz_t B;
  mpz_t C;
  mpz_t target_A;
  mpz_t *H;
  uint32_t *a_index;
  uint32_t *corrections;
  uint32_t q_count;
  uint32_t b_index;
  uint32_t b_limit;
  uint32_t q1_lower, q1_upper, q1_count;
  uint8_t q1_ready;
  void *q2_search;
  siqs_A_search_t *A_search;
} siqs_poly_t;

typedef struct {
  int32_t x;
  uint32_t first_hit;
  uint8_t sieve_score;
} siqs_candidate_t;

typedef struct {
  uint32_t fb_index;
  uint32_t next;
} siqs_hit_t;

typedef enum {
  SIQS_BIDS_COLLECTING, SIQS_BIDS_BUDGET, SIQS_BIDS_UNCERTIFIED
} siqs_bids_stop_t;

typedef enum {
  SIQS_DEPENDENCY_UNKNOWN, SIQS_DEPENDENCY_TRIVIAL, SIQS_DEPENDENCY_NONTRIVIAL
} siqs_dependency_result_t;

typedef struct {
  uint32_t rows, words, rank, processed;
  uint32_t *original, *basis_slot;
  uint64_t *storage, *parity, *combination, *work_parity, *work_combination;
  la_col_t *columns;
  uint64_t *nullrows;
  int failed, progress;
  uint32_t dependencies, trivial, useful, unknown, partial;
#ifdef SIQS_DEBUG
  uint32_t *debug_rows;
  size_t debug_alloc;
#endif
} siqs_bids_t;

/* Keep the one-word basis in one allocation, with scalar elimination. */
typedef struct {
  siqs_bids_t state;
  uint64_t parity[64], combination[64];
  uint32_t original[64];
} siqs_bids_word_t;

typedef struct {
  uint64_t full, smooth, one_lp, two_lp, three_lp, polynomials;
  double at;
} siqs_progress_snapshot_t;

#include "siqs_eta_inc.c"

#ifdef PSIQS
struct siqs_tlp_gcd_job;
#endif

#if SIQS_RESIDUAL_FIRST && !defined(SIQS_DEBUG)
#define SIQS_ONE_HIT_WINDOWS 1
#else
#define SIQS_ONE_HIT_WINDOWS 0
#endif

#if SIQS_ONE_HIT_WINDOWS
typedef struct {
  uint32_t *hits;
  size_t size, capacity;
} siqs_window_hits_t;

enum { SIQS_WINDOW_BITS = 4, SIQS_WINDOW_STATES = 1U << SIQS_WINDOW_BITS };

typedef struct {
  siqs_window_hits_t lists[SIQS_WINDOW_STATES];
  const uint32_t *corrections;
  uint32_t first, low_gray;
  int valid;
} siqs_root_window_t;
#endif

typedef struct siqs_ctx_t {
  mpz_srcptr original_n;
  mpz_t n;
  mpz_t kn;
  unsigned long multiplier;
  siqs_parameters_t params;
  /* FB records and lookup tables are read-only after workspace setup.  Workers
   * borrow them from the collector, which outlives every joined worker. */
  siqs_fb_t *fb;
  int shared_fb_tables;
  uint8_t *fb_in_a;
  uint32_t *prime;
  /* Roots stay ordered; equality represents a one-root factor-base prime. */
  uint32_t *root1;
  uint32_t *root2;
#if SIQS_ONE_HIT_WINDOWS
  siqs_root_window_t root_window;
#endif
  uint8_t *sieve_logp;
  uint32_t *sieve_weight_end; /* Immutable indexed ends of equal-weight runs. */
  uint32_t *fb_reciprocal;
  uint32_t resieve_one_subtract_index;
  uint32_t resieve_identity_index;
  /* Immutable job geometry and cutoff cache, borrowed with the FB tables. */
  siqs_resieve_model_t *resieve_model;
  uint32_t largest_fb_prime;
  uint8_t *sieve;
  uint32_t sieve_length;
  uint8_t active_sieve_initial;
  uint16_t *candidate_at;
  uint32_t *candidate_at_wide;
  int candidate_wide;
  siqs_candidate_t *candidates;
  uint32_t candidate_count;
  uint32_t candidate_alloc;
  siqs_hit_t *hits;
  uint32_t hit_count;
  uint32_t hit_alloc;
  siqs_raw_relation_t **raw;
  uint32_t raw_count;
  uint32_t raw_alloc;
  siqs_raw_arena_t raw_arena;
  /* With an LP combiner these are immutable originals; scheduling uses
   * siqs_relation_count(), not the number of retained originals. */
  siqs_full_relation_t **full;
  uint32_t full_count;
  uint32_t full_alloc;
  uint32_t matrix_next_target;
  uint32_t matrix_last_count;
  int matrix_readiness_announced;
  uint32_t matrix_retry_batch;
  uint32_t matrix_target_limit;
  uint32_t *matrix_ready_incidence;
  size_t matrix_ready_incidence_alloc;
  struct siqs_lp_combiner *lp_combiner; /* Shared LP-only basis and cycle history. */
  int inline_matrix_solves;
  siqs_graph_t graph;
  struct siqs_tlp_state *tlp;
#if SIQS_RESIDUAL_FIRST
  struct siqs_rf_pool *rf;
  int residual_first;
#endif
#ifdef PSIQS
  int (*tlp_submit_gcd)(void *, struct siqs_tlp_gcd_job *);
  void *tlp_submit_data;
#endif
  siqs_raw_arena_t tlp_pending_arena;
  mpz_t tlp_upper;
  siqs_tlp_policy_t *tlp_policy;
  siqs_one_lp_state_t one_lp;
  siqs_hashset_t relation_hashes;
  siqs_hashset_t a_hashes;
  siqs_factor_array_t *result;
  siqs_rng_t poly_rng;
  siqs_rng_t cofactor_rng;
  siqs_rng_t la_rng;
  siqs_eval_workspace_t eval;
  uint32_t *factor_counts;
  uint32_t factor_row_alloc;
  uint32_t *factor_touched;
  uint32_t factor_touched_count;
  uint64_t total_candidates;
  uint64_t accepted_smooth;
  uint64_t accepted_one_lp;
  uint64_t accepted_two_lp;
  uint64_t accepted_three_lp;
  siqs_progress_snapshot_t progress_last;
  siqs_eta_state_t *eta;
  double collection_started;
  uint64_t collection_start_originals;
  uint64_t tlp_candidates, tlp_batches, tlp_gcd_one, tlp_gcd_proper, tlp_gcd_whole;
  uint64_t tlp_completed, tlp_rejected;
  /* These diagnostics count newly processed work, excluding journal replay. */
  uint64_t tlp_r2_attempts, tlp_r2_resolved, tlp_r2_rejected, tlp_r2_fallback;
  uint64_t tlp_gap_rejected;
  /* One terminal bucket per attempted composite; method counts are accepted
   * prime pairs, not all successful splits or calls to that method. */
  uint64_t split_attempts;
  uint64_t split_square;
  uint64_t split_siqs;
  uint64_t split_squfof; /* Historical journal count; no new SQUFOF calls. */
  uint64_t split_ecm;    /* Uses the formerly unused rho journal slot. */
  uint64_t split_fail;
  uint64_t split_rejected;
  int factor_found;
  uint32_t nthreads;
  /* Workers buffer raw relations; only the caller owns a graph and solver. */
  int buffer_relations;
  /* Block-only scratch does not move the original hot context members. */
  uint32_t *block_root1, *block_root2, *block_step;
  uint32_t block_prime_count;
  uint32_t block_length;
  uint32_t last_single_root_prime; /* Zero until family roots are known. */
  int polynomial_notice_printed;
  int verbose; /* Per-call: nested cofactor SIQS must not change host state. */
  siqs_bids_t *bids;
  uint32_t bids_cap;
  int use_bids;
  siqs_bids_stop_t bids_stop;
  siqs_journal_t *journal;
  char *saved_policy_name;  /* Owned by the collector when restoring geometry. */
  uint64_t *journal_poly_count;
  uint64_t journal_cycles[8];
#ifdef DMSIQS
  ds_host *distributed;
  int distributed_worker;
  int (*distributed_emit)(struct siqs_ctx_t *, const siqs_raw_relation_t *);
  void *distributed_data;
  int distributed_failed;
#endif
} siqs_ctx_t;

#ifdef DMSIQS
static int ds_collect_relations(siqs_ctx_t *, siqs_poly_t *, uint32_t,
                                uint32_t *, uint64_t *, uint64_t *);
static void ds_host_finish_collection(siqs_ctx_t *, uint64_t *, uint64_t *);
static int ds_host_eager_drain(const siqs_ctx_t *);
static void ds_host_end_attempt(ds_host *);
static void ds_host_checkpoint(siqs_ctx_t *);
static uint64_t *ds_host_lanczos(siqs_ctx_t *, unsigned long, unsigned long,
                                 const la_col_t *, uint64_t, uint64_t *, int,
                                 la_lanczos_stats_t *, uint64_t *);
#endif

static void siqs_tlp_flush(siqs_ctx_t *);
static void siqs_archive_lp_relation(siqs_ctx_t *, siqs_raw_relation_t *);
#if SIQS_RESIDUAL_FIRST
static void siqs_rf_capture(siqs_ctx_t *, const siqs_poly_t *, int32_t,
    const mpz_t, int, const uint32_t *, const uint32_t *, uint32_t);
static void siqs_rf_queue(siqs_ctx_t *, siqs_raw_relation_t *);
static void siqs_rf_poll(siqs_ctx_t *);
static void siqs_rf_flush(siqs_ctx_t *);
static size_t siqs_rf_pending(const siqs_ctx_t *);
static void siqs_ctx_clear(siqs_ctx_t *);
#endif

static uint32_t siqs_matrix_rows(const siqs_ctx_t *);
static uint64_t siqs_matrix_prime(const siqs_ctx_t *, uint32_t);
static void siqs_journal_relation(siqs_ctx_t *, const siqs_raw_relation_t *);
static void siqs_journal_family(siqs_ctx_t *, const siqs_poly_t *);
static void sj_flush(siqs_ctx_t *);
static void sj_maybe_flush(siqs_ctx_t *);
static void siqs_journal_full(siqs_ctx_t *, uint32_t);

enum { SIQS_SOLVE_DENSE = 1, SIQS_SOLVE_LANCZOS, SIQS_SOLVE_LANCZOS_WIDE };
typedef struct {
  uint64_t rows, columns, nonzeros;
  uint64_t matrix_us, solver_us, dependency_us, iterations;
  uint32_t method, threads, attempts, dependencies_returned, dependencies_tested, factor_found;
} siqs_solve_report_t;

static uint64_t sj_clock_us(siqs_journal_t *, int);
static void sj_write_solve(siqs_journal_t *, const siqs_solve_report_t *);

static int siqs_bids_enabled(const siqs_ctx_t *ctx) {
  return ctx->params.max_large_primes != 3 &&
         ctx->params.fb_size <= SIQS_BIDS_MAX_FB && !ctx->buffer_relations;
}
static void siqs_bids_add(siqs_ctx_t *ctx);
static void siqs_bids_note_progress(siqs_ctx_t *ctx);
static int siqs_solve(siqs_ctx_t *ctx);
#ifdef PSIQS
static int psiqs_collect_relations(siqs_ctx_t *ctx, siqs_poly_t *dispatch,
                                   uint32_t target,
                                   uint32_t *next_matrix_check,
                                   uint64_t *family_count,
                                   uint64_t *poly_count);
#endif

static int siqs_use_one_lp_relation_path(const siqs_ctx_t *ctx) {
  return ctx->params.max_large_primes == 1;
}

/*----------------------------------------------------------------------------
 * Basic allocation, random, and integer helpers
 *----------------------------------------------------------------------------*/

/* These helpers are only called with nonzero masks. */
static uint32_t siqs_ctz32(uint32_t n) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(n);
#else
  uint32_t c = 0;
  while (!(n & 1U)) {
    n >>= 1;
    c++;
  }
  return c;
#endif
}

static INLINE uint32_t siqs_ctz64(uint64_t n) {
#if defined(__GNUC__) || defined(__clang__)
  return (uint32_t)__builtin_ctzll(n);
#else
  uint32_t low = (uint32_t)n;
  return low ? siqs_ctz32(low) : 32U + siqs_ctz32((uint32_t)(n >> 32));
#endif
}

static INLINE uint32_t siqs_clz64(uint64_t n) {
#if defined(__GNUC__) || defined(__clang__)
  return (uint32_t)__builtin_clzll(n);
#else
  uint32_t high = 0;
  while ((n >>= 1) != 0) ++high;
  return 63U - high;
#endif
}

/* Allocation arithmetic belongs on setup/growth paths, not on each hit. */
static size_t siqs_array_size(size_t count, size_t size) {
  if (size != 0 && count > (size_t)-1 / size)
    croak("SIQS: allocation size overflow");
  return count * size;
}

static size_t siqs_size_add(size_t size, size_t extra) {
  if (extra > (size_t)-1 - size)
    croak("SIQS: allocation size overflow");
  return size + extra;
}

static uint32_t siqs_capacity_double(uint32_t capacity) {
  if (capacity > UINT32_MAX / 2U)
    croak("SIQS: allocation capacity overflow");
  return capacity * 2U;
}

/* ceil(7 * capacity / 10), without an overflowing insertion-time product. */
static uint32_t siqs_hash_grow_at(uint32_t capacity) {
  return (uint32_t)(((uint64_t)capacity * 7U + 9U) / 10U);
}

static void *siqs_malloc(size_t size) {
  void *p = malloc(size ? size : 1);
  if (p == NULL)
    croak("SIQS: unable to allocate memory");
  return p;
}

static void *siqs_calloc(size_t count, size_t size) {
  void *p;
  count = count ? count : 1;
  size = size ? size : 1;
  (void)siqs_array_size(count, size);
  p = calloc(count, size);
  if (p == NULL)
    croak("SIQS: unable to allocate memory");
  return p;
}

static void *siqs_realloc(void *old, size_t size) {
  void *p = realloc(old, size ? size : 1);
  if (p == NULL)
    croak("SIQS: unable to grow allocation");
  return p;
}

/* Packed partials live for most of a factorization and otherwise disappear
 * immediately in allocation order.  Coalesce their headers and factor words
 * into bump blocks, with a LIFO rewind for rejected and cycle-closing
 * relations. */
static size_t siqs_raw_allocation_size(uint32_t nfactors) {
  size_t size = sizeof(siqs_raw_relation_t);
  if ((size_t)nfactors > ((size_t)-1 - size) / sizeof(uint32_t))
    croak("SIQS: raw relation factor storage is too large");
  return size + (size_t)nfactors * sizeof(uint32_t);
}

static void *siqs_raw_arena_alloc(siqs_raw_arena_t *arena, size_t size) {
  const size_t alignment = sizeof(uint64_t);
  siqs_raw_block_t *block = arena->current;
  unsigned char *data;
  void *result;
  if (size > (size_t)-1 - (alignment - 1U))
    croak("SIQS: raw relation allocation is too large");
  size = (size + alignment - 1U) & ~(alignment - 1U);
  if (block == NULL || size > block->capacity - block->used) {
    size_t allocation = SIQS_RAW_BLOCK_INITIAL;
    if (block != NULL) {
      size_t previous = block->capacity + sizeof(*block);
      allocation = previous <= SIQS_RAW_BLOCK_MAX / 4U
                 ? previous * 4U : SIQS_RAW_BLOCK_MAX;
    }
    if (allocation < sizeof(*block) ||
        allocation - sizeof(*block) < size) {
      if (size > (size_t)-1 - sizeof(*block))
        croak("SIQS: raw relation block is too large");
      allocation = sizeof(*block) + size;
    }
    block = (siqs_raw_block_t *)siqs_malloc(allocation);
    block->previous = arena->current;
    block->used = 0;
    block->capacity = allocation - sizeof(*block);
    block->payload_alignment = 0;
    arena->current = block;
  }
  data = (unsigned char *)(block + 1);
  result = data + block->used;
  block->used += size;
  return result;
}

static void siqs_raw_arena_discard_last(siqs_raw_arena_t *arena,
                                        void *allocation, size_t size) {
  const size_t alignment = sizeof(uint64_t);
  siqs_raw_block_t *block = arena->current;
  unsigned char *data;
  if (block == NULL || size > (size_t)-1 - (alignment - 1U))
    return;
  size = (size + alignment - 1U) & ~(alignment - 1U);
  if (size > block->used)
    return;
  data = (unsigned char *)(block + 1);
  if ((unsigned char *)allocation == data + block->used - size)
    block->used -= size;
}

static void siqs_raw_arena_clear(siqs_raw_arena_t *arena) {
  siqs_raw_block_t *block = arena->current;
  while (block != NULL) {
    siqs_raw_block_t *previous = block->previous;
    free(block);
    block = previous;
  }
  arena->current = NULL;
}

/* Exact floor cube root, adapted from misc_ui.h's icbrt.  Fixed-width
 * arithmetic avoids both uint64_t-width differences and a dependency on cbrt(). */
static uint64_t siqs_icbrt_u64(uint64_t n) {
  uint64_t b, root = 0;
  int shift = 63;
  if (n >= UINT64_C(18446724184312856125))
    return 2642245U;
  for ( ; shift >= 0; shift -= 3) {
    root += root;
    b = 3U * root * (root + 1U) + 1U;
    if ((n >> shift) >= b) {
      n -= b << shift;
      root++;
    }
  }
  return root;
}

static uint64_t siqs_mix64(uint64_t x) {
  x ^= x >> 30;
  x *= UINT64_C(0xbf58476d1ce4e5b9);
  x ^= x >> 27;
  x *= UINT64_C(0x94d049bb133111eb);
  x ^= x >> 31;
  return x ? x : UINT64_C(0x9e3779b97f4a7c15);
}

static uint64_t siqs_rand64(siqs_rng_t *rng) {
  uint64_t x = rng->state;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  rng->state = x;
  return x * UINT64_C(2685821657736338717);
}

static uint32_t siqs_rand_range(siqs_rng_t *rng, uint32_t limit) {
  return limit ? (uint32_t)(siqs_rand64(rng) % limit) : 0;
}


static void siqs_mpz_set_u64(mpz_t z, uint64_t value) {
  mpz_import(z, 1, -1, sizeof(value), 0, 0, &value);
}

static uint32_t siqs_inverse_u32(uint32_t a, uint32_t p) {
  int64_t t = 0, nt = 1;
  int64_t r = p, nr = a % p;
  while (nr != 0) {
    int64_t q = r / nr;
    int64_t z = t - q * nt;
    t = nt;
    nt = z;
    z = r - q * nr;
    r = nr;
    nr = z;
  }
  if (r != 1)
    return 0;
  if (t < 0)
    t += p;
  return (uint32_t)t;
}

static uint32_t siqs_powmod_u32(uint32_t a, uint32_t e, uint32_t p) {
  uint64_t base = a % p;
  uint64_t result = 1;
  while (e != 0) {
    if (e & 1U)
      result = result * base % p;
    e >>= 1;
    if (e != 0)
      base = base * base % p;
  }
  return (uint32_t)result;
}

/* Jacobi(a,n) for an odd n and an already reduced 0 <= a < n.
 * For prime n this gives the Legendre symbol without modular exponentiation. */
static int siqs_jacobi_reduced_odd_u32(uint32_t a, uint32_t n) {
  int symbol = 1;
  while (a != 0) {
    uint32_t twos = siqs_ctz32(a);
    a >>= twos;
    if ((twos & 1U) && ((n & 7U) == 3U || (n & 7U) == 5U))
      symbol = -symbol;
    if (a == 1)
      return symbol;
    {
      uint32_t t = a;
      a = n;
      n = t;
    }
    if ((a & 3U) == 3U && (n & 3U) == 3U)
      symbol = -symbol;
    a %= n;
  }
  return n == 1 ? symbol : 0;
}

static uint32_t siqs_sqrtmod_u32(uint32_t n, uint32_t p) {
  uint32_t q, s, z, c, x, t, m;
  if (p == 2)
    return n & 1U;
  n %= p;
  if (n == 0)
    return 0;
  if ((p & 3U) == 3U)
    return siqs_powmod_u32(n, (p + 1) / 4, p);

  q = p - 1;
  s = 0;
  while (!(q & 1U)) {
    q >>= 1;
    s++;
  }
  /* Reuse n^((q - 1)/2) for x = n^((q + 1)/2) and t = n^q. */
  uint32_t y = siqs_powmod_u32(n, (q - 1) / 2, p);
  x = (uint32_t)((uint64_t)y * n % p);
  t = (uint32_t)((uint64_t)y * x % p);
  if (t == 1)
    return x;
  /* The least nonresidue preserves the root representative in saved tables. */
  for (z = 2; siqs_jacobi_reduced_odd_u32(z, p) != -1; z++)
    ;
  c = siqs_powmod_u32(z, q, p);
  m = s;
  while (t != 1) {
    uint32_t i, b, tt = t;
    for (i = 1; i < m; i++) {
      tt = (uint32_t)((uint64_t)tt * tt % p);
      if (tt == 1)
        break;
    }
    if (i == m)
      return 0;
    b = siqs_powmod_u32(c, 1U << (m - i - 1), p);
    x = (uint32_t)((uint64_t)x * b % p);
    c = (uint32_t)((uint64_t)b * b % p);
    t = (uint32_t)((uint64_t)t * c % p);
    m = i;
  }
  return x;
}

/*----------------------------------------------------------------------------
 * Result factor partition
 *----------------------------------------------------------------------------*/

static void siqs_factor_array_init(siqs_factor_array_t *fa, const mpz_t n) {
  fa->journal = NULL;
#ifdef DMSIQS
  fa->distributed = NULL;
#endif
  fa->alloc = 16;
  fa->count = 1;
#ifdef SIQS_TIMING
  fa->cofactor_time = fa->cofactor_calls = 0;
  fa->primality_time = fa->primality_prime = fa->primality_composite = 0;
  fa->matrix_time = fa->solver_time = fa->dependency_time = 0;
  memset(&fa->profile, 0, sizeof(fa->profile));
#endif
  fa->values = (mpz_t *)siqs_malloc(
      siqs_array_size(fa->alloc, sizeof(mpz_t)));
  fa->primality = (uint8_t *)siqs_calloc(fa->alloc, sizeof(uint8_t));
  mpz_init_set(fa->values[0], n);
}

static void siqs_factor_array_append(siqs_factor_array_t *fa, const mpz_t n) {
  if (fa->count == fa->alloc) {
    fa->alloc = siqs_capacity_double(fa->alloc);
    fa->values = (mpz_t *)siqs_realloc(fa->values,
        siqs_array_size(fa->alloc, sizeof(mpz_t)));
    fa->primality = (uint8_t *)siqs_realloc(
        fa->primality, siqs_array_size(fa->alloc, sizeof(uint8_t)));
  }
  mpz_init_set(fa->values[fa->count], n);
  fa->primality[fa->count++] = SIQS_FACTOR_UNKNOWN;
}

/* Refine the represented multiplicative partition by every copy of d. */
static int siqs_insert_divisor(siqs_factor_array_t *fa, const mpz_t d) {
  uint32_t i;
  int changed = 0;
  mpz_t g, q;
  if (mpz_cmp_ui(d, 1) <= 0)
    return 0;
  mpz_init(g);
  mpz_init(q);
  for (i = 0; i < fa->count; i++) {
    if (fa->primality[i] == SIQS_FACTOR_PRIME)
      continue;
    mpz_gcd(g, fa->values[i], d);
    if (mpz_cmp_ui(g, 1) <= 0 || mpz_cmp(g, fa->values[i]) == 0)
      continue;
    mpz_divexact(q, fa->values[i], g);
    mpz_set(fa->values[i], g);
    fa->primality[i] = SIQS_FACTOR_UNKNOWN;
    siqs_factor_array_append(fa, q);
    changed = 1;
  }
  mpz_clear(g);
  mpz_clear(q);
  return changed;
}

/* A newly classified composite is checked once. An exact power is split
 * into two factors; both receive fresh primality/power classifications.
 * A root can itself be composite, so this is not a completion certificate. */
static int siqs_split_perfect_power(siqs_factor_array_t *fa, uint32_t index) {
  mpz_t root, quotient;
  uint32_t exponent, bits;
  int split = 0;
  if (!mpz_perfect_power_p(fa->values[index])) return 0;
  bits = (uint32_t)mpz_sizeinbase(fa->values[index], 2);
  mpz_init(root);
  mpz_init(quotient);
  for (exponent = 2; exponent <= bits; exponent++) {
    if (!mpz_root(root, fa->values[index], exponent)) continue;
    mpz_divexact(quotient, fa->values[index], root);
    mpz_set(fa->values[index], root);
    fa->primality[index] = SIQS_FACTOR_UNKNOWN;
    siqs_factor_array_append(fa, quotient);
    split = 1;
    break;
  }
  mpz_clear(root);
  mpz_clear(quotient);
  return split;
}

static int siqs_all_factors_prime(siqs_factor_array_t *fa) {
  uint32_t i = 0;
  int all_prime = 1;
  while (i < fa->count) {
    if (fa->primality[i] == SIQS_FACTOR_UNKNOWN) {
      fa->primality[i] = siqs_is_prob_prime(fa->values[i])
                       ? SIQS_FACTOR_PRIME : SIQS_FACTOR_COMPOSITE;
      if (fa->primality[i] == SIQS_FACTOR_COMPOSITE &&
          siqs_split_perfect_power(fa, i))
        continue;
    }
    if (fa->primality[i] != SIQS_FACTOR_PRIME) all_prime = 0;
    i++;
  }
  return all_prime;
}

static void siqs_verify_partition(const mpz_t n,
                                  const siqs_factor_array_t *fa) {
  uint32_t i;
  mpz_t product;
  mpz_init_set_ui(product, 1);
  for (i = 0; i < fa->count; i++) {
    if (mpz_cmp_ui(fa->values[i], 1) <= 0)
      croak("SIQS: invalid result factor");
    mpz_mul(product, product, fa->values[i]);
  }
  if (mpz_cmp(product, n) != 0)
    croak("SIQS: result factors do not multiply to the input");
  mpz_clear(product);
}

static mpz_t *siqs_factor_array_release(siqs_factor_array_t *fa,
                                        uint32_t *nfactors) {
  mpz_t *values = fa->values;
  *nfactors = fa->count;
  free(fa->primality);
  fa->primality = NULL;
  return values;
}

void gmp_siqs_free(mpz_t *factors, uint32_t nfactors) {
  uint32_t i;
  for (i = 0; i < nfactors; i++)
    mpz_clear(factors[i]);
  free(factors);
}

/*----------------------------------------------------------------------------
 * Small open-addressed set used for relation and polynomial fingerprints
 *----------------------------------------------------------------------------*/

static void siqs_hashset_init(siqs_hashset_t *set, uint32_t initial) {
  uint32_t n = 16;
  while (n < initial)
    n = siqs_capacity_double(n);
  set->slots = (uint64_t *)siqs_calloc(n, sizeof(uint64_t));
  set->alloc = n;
  set->count = 0;
  set->grow_at = siqs_hash_grow_at(n);
}

static void siqs_hashset_clear(siqs_hashset_t *set) {
  free(set->slots);
  memset(set, 0, sizeof(*set));
}

static void siqs_hashset_grow(siqs_hashset_t *set) {
  uint64_t *old = set->slots;
  uint32_t oldn = set->alloc, i;
  set->alloc = siqs_capacity_double(set->alloc);
  set->grow_at = siqs_hash_grow_at(set->alloc);
  set->slots = (uint64_t *)siqs_calloc(set->alloc, sizeof(uint64_t));
  set->count = 0;
  for (i = 0; i < oldn; i++) {
    uint64_t h = old[i];
    if (h != SIQS_HASH_EMPTY) {
      uint32_t pos = (uint32_t)h & (set->alloc - 1);
      while (set->slots[pos] != SIQS_HASH_EMPTY)
        pos = (pos + 1) & (set->alloc - 1);
      set->slots[pos] = h;
      set->count++;
    }
  }
  free(old);
}

/* Return 1 for a newly inserted value and 0 when it was already present. */
static int siqs_hashset_insert(siqs_hashset_t *set, uint64_t h) {
  uint32_t pos;
  h = siqs_mix64(h);
  if (set->count >= set->grow_at)
    siqs_hashset_grow(set);
  pos = (uint32_t)h & (set->alloc - 1);
  while (set->slots[pos] != SIQS_HASH_EMPTY) {
    if (set->slots[pos] == h)
      return 0;
    pos = (pos + 1) & (set->alloc - 1);
  }
  set->slots[pos] = h;
  set->count++;
  return 1;
}

/*----------------------------------------------------------------------------
 * Parameter selection, multiplier, and factor base
 *----------------------------------------------------------------------------*/

/* Enumerate matching recoveries in table order; initialize *next to zero. */
static const siqs_policy_band_t *siqs_next_policy(uint32_t bits,
                                                 uint32_t *next) {
  while (*next < SIQS_RECOVERY_POLICY_COUNT) {
    const siqs_policy_band_t *profile = &siqs_recovery_policies[(*next)++];
    if (bits >= profile->first_bits && bits <= profile->last_bits)
      return profile;
  }
  return NULL;
}

static int siqs_policy_derived_r(const siqs_policy_curve_t *curve) {
  return curve->first_bits == UINT16_MAX && curve->last_bits == UINT16_MAX;
}

static double siqs_policy_curve_value(const siqs_policy_curve_t *curve,
                                      uint32_t bits) {
  double value;
  if (curve->first_bits == UINT16_MAX ||
      !(curve->begin >= -DBL_MAX && curve->begin <= DBL_MAX) ||
      !(curve->step_or_end >= -DBL_MAX && curve->step_or_end <= DBL_MAX))
    croak("SIQS: invalid numeric policy curve");
  if (curve->last_bits == UINT16_MAX) {
    int32_t distance = (int32_t)bits - (int32_t)curve->first_bits;
    value = curve->begin + curve->step_or_end * (double)distance;
  } else {
    if (curve->first_bits > curve->last_bits ||
        (curve->first_bits == curve->last_bits &&
         curve->begin != curve->step_or_end))
      croak("SIQS: invalid endpoint policy ramp");
    if (bits < curve->first_bits || bits > curve->last_bits)
      croak("SIQS: cannot extrapolate policy ramp to %u bits", bits);
    if (bits == curve->first_bits)
      return curve->begin;
    if (bits == curve->last_bits)
      return curve->step_or_end;
    value = curve->begin + (curve->step_or_end - curve->begin) *
        ((double)(bits - curve->first_bits) /
         (double)(curve->last_bits - curve->first_bits));
  }
  if (!(value >= -DBL_MAX && value <= DBL_MAX))
    croak("SIQS: nonfinite policy curve value at %u bits", bits);
  return value;
}

static double siqs_policy_ratio_value(const siqs_policy_band_t *band,
                                      uint32_t bits) {
  const siqs_policy_ratio_t *ratio = &band->interval_lp_scale;
  int32_t numerator;
  volatile double delta;
  double value = 1.0;
  if (ratio->denominator == 0)
    return value;
  numerator = ratio->numerator_at_first +
      ratio->numerator_step *
        ((int32_t)bits - (int32_t)band->first_bits);
  delta = ratio->amount * (double)numerator / ratio->denominator;
  value += delta;
  return value;
}

static const siqs_policy_band_t *siqs_policy_band(uint32_t bits) {
  uint32_t index;
  for (index = 0; index < SIQS_POLICY_BAND_COUNT; index++) {
    const siqs_policy_band_t *band = &siqs_policy_bands[index];
    if (bits >= band->first_bits && bits <= band->last_bits)
      return band;
  }
  croak("SIQS: no bit-size policy for %u bits", bits);
  return NULL;
}

static const siqs_policy_band_t *siqs_tlp_policy_band(uint32_t bits) {
  uint32_t index;
  for (index = 0; index < SIQS_TLP_POLICY_BAND_COUNT; ++index) {
    const siqs_policy_band_t *band = &siqs_tlp_policy_bands[index];
    if (bits >= band->first_bits && bits <= band->last_bits) return band;
  }
  return NULL;
}

static const siqs_policy_band_t *siqs_initial_policy_band(uint32_t bits,
                                                       uint32_t options) {
  if (options & SIQS_OPTION_2LP) return NULL;
  if ((options & SIQS_OPTION_3LP) || bits >= SIQS_DEFAULT_TLP_MIN_BITS)
    return siqs_tlp_policy_band(bits);
  return NULL;
}

static double siqs_policy_scale(double scale) {
  if (scale == 0.0) return 1.0;
  if (!(scale > 0.0 && scale <= DBL_MAX))
    croak("SIQS: invalid policy scale");
  return scale;
}

static void siqs_resolve_policy(siqs_policy_t *policy, uint32_t bits,
                                const siqs_policy_band_t *profile) {
  const siqs_policy_band_t *band;
  memset(policy, 0, sizeof(*policy));
  band = profile;
  if (band == NULL && bits > MPU_SIQS_MAX_2LP_BITS)
    band = siqs_tlp_policy_band(bits);
  if (band == NULL)
    band = siqs_policy_band(bits);
  if (bits < band->first_bits || bits > band->last_bits)
    croak("SIQS: policy %s does not cover %u bits", band->name, bits);
  policy->band = band;
  policy->fb_scale = siqs_policy_scale(band->fb_scale);
  policy->lp_scale = siqs_policy_scale(band->lp_scale);
  policy->r2_scale = siqs_policy_scale(band->r2_scale);
  policy->max_large_primes = band->production_large_primes;
  policy->q_count = band->q_count;
  policy->stage1_bias = band->stage1_bias_base;
  if (band->stage1_bias_step_bits != 0)
    policy->stage1_bias += (uint8_t)(
        (bits - band->stage1_bias_origin_bits) /
        band->stage1_bias_step_bits);
  policy->lp_multiplier = siqs_policy_curve_value(&band->k_l, bits) * policy->lp_scale;
  if (!siqs_policy_derived_r(&band->k_r))
    policy->residual_multiplier = siqs_policy_curve_value(&band->k_r, bits);
  if (!(policy->lp_multiplier >= 1.0 && policy->lp_multiplier <= DBL_MAX) ||
      (!siqs_policy_derived_r(&band->k_r) &&
       !(policy->residual_multiplier > 0.0 &&
         policy->residual_multiplier <= DBL_MAX)))
    croak("SIQS: invalid K policy in %s", band->name);
  policy->sieve_free_units = band->sieve_free_units;
  policy->sieve_start_prime_floor = band->sieve_start_prime_floor;
  policy->sieve_start_index_exponent = band->sieve_start_index_exponent;
  policy->fb_floor = band->fb_floor;
  policy->relation_extra = band->relation_extra;
  policy->multiplier_refine_divisor = band->multiplier_refine_divisor;
  policy->fixed_half_interval = band->fixed_half_interval;
  policy->fb_coefficient =
      siqs_policy_curve_value(&band->fb_coefficient, bits);
  policy->interval_scale =
      siqs_policy_curve_value(&band->interval_base_scale, bits) *
      siqs_policy_ratio_value(band, bits);
  policy->sieve_hit_exponent =
      siqs_policy_curve_value(&band->sieve_hit_exponent, bits);
}

static void siqs_select_parameters(siqs_parameters_t *p, const mpz_t n,
                                   const siqs_policy_band_t *profile) {
  siqs_policy_t policy;
  double ln_n, ln_term, fb, interval;
  double sieve_hit_residual_multiplier;
  /* n is the post-trial cofactor handed to SIQS.  Size policies deliberately
   * use this N rather than the later multiplier product kN. */
  p->bits = (uint32_t)mpz_sizeinbase(n, 2);
  siqs_resolve_policy(&policy, p->bits, profile);
  p->policy_name = policy.band->name;
  p->policy_first_bits = policy.band->first_bits;
  p->policy_last_bits = policy.band->last_bits;
  p->max_large_primes = policy.max_large_primes;
  p->lp_multiplier = policy.lp_multiplier;
  p->residual_multiplier = policy.residual_multiplier;
  p->fb_scale = policy.fb_scale;
  p->lp_scale = policy.lp_scale;
  p->r2_scale = policy.r2_scale;
  p->q_count = policy.q_count;
  if (p->q_count == 0 || p->q_count > SIQS_MAX_A_PRIMES)
    croak("SIQS: invalid A-prime count for policy %s", p->policy_name);
  p->sieve_free_units = policy.sieve_free_units;
  p->sieve_start_prime_floor = policy.sieve_start_prime_floor;
  p->sieve_start_index_exponent = policy.sieve_start_index_exponent;
  p->fb_floor = policy.fb_floor;
  p->relation_extra = policy.relation_extra;
  p->multiplier_refine_divisor = policy.multiplier_refine_divisor;
  p->fixed_half_interval = policy.fixed_half_interval;
  p->fb_coefficient = policy.fb_coefficient;
  p->interval_scale = policy.interval_scale;
  p->sieve_hit_exponent = policy.sieve_hit_exponent;
  p->stage1_bias = policy.stage1_bias;
  p->sieve_raw_scores = p->sieve_saturating = 0;
  p->sieve_score_bound = 0;
  ln_n = p->bits * M_LN2;
  ln_term = sqrt(ln_n * log(ln_n));

  fb = exp(p->fb_coefficient * ln_term);
  /* Match the measured policy before floor/rounding. Interval selection is
   * independent, so this preserves M and changes the actual FB and bounds. */
  fb *= p->fb_scale;
  if (fb < (double)p->fb_floor) fb = (double)p->fb_floor;
  /* Ordered comparisons also reject NaN/infinity before narrowing.  Permit
   * the same fractional values that previously truncated to a valid size. */
  if (!(fb >= 1.0 && fb < (double)SIQS_PACKED_FACTOR_ROW_MASK + 1.0))
    croak("SIQS: factor base is too large for packed partial relations");
  p->fb_size = (uint32_t)fb;

  if (p->fixed_half_interval != 0) {
    if (p->fixed_half_interval < SIQS_SIEVE_ALIGN ||
        p->fixed_half_interval > SIQS_HALF_INTERVAL_MAX ||
        (p->fixed_half_interval & (SIQS_SIEVE_ALIGN - 1)) != 0)
      croak("SIQS: invalid fixed half interval for policy %s",
            p->policy_name);
    p->half_interval = p->fixed_half_interval;
  } else {
    uint32_t floor = policy.band->half_interval_floor;
    if (floor == 0) floor = 4096;
    if (floor < SIQS_SIEVE_ALIGN || floor > SIQS_HALF_INTERVAL_MAX ||
        (floor & (SIQS_SIEVE_ALIGN - 1)) != 0)
      croak("SIQS: invalid half-interval floor for policy %s",
            p->policy_name);
    interval = 6144.0 + exp(0.37 * ln_term);
    interval *= p->interval_scale;
    if (!(interval >= -DBL_MAX && interval < (double)SIQS_HALF_INTERVAL_MAX + 1.0) ||
        (interval < 0.0 && policy.band->half_interval_floor == 0))
      croak("SIQS: half interval exceeds the supported envelope");
    /* Clamp before narrowing: a declared floor can cover negative extrapolation. */
    if (interval < (double)floor) interval = (double)floor;
    p->half_interval = (uint32_t)interval;
    p->half_interval = (p->half_interval + SIQS_SIEVE_ALIGN - 1)
                     & ~(SIQS_SIEVE_ALIGN - 1);
  }

  /* The packed FB bound leaves ample room for sign/extra rows and the
   * collector's 512-relation retry limit in these u32 targets. */
  p->target_relations = p->fb_size + 1 + p->relation_extra;

  /* LP and R depend on the actual factor base, not an N^exponent proxy.
   * Finalize them before log weights or worker scratch are initialized. */
  p->large_prime_bound = p->smooth_bound = 0;

  sieve_hit_residual_multiplier = 2.0;
  p->sieve_hit_residual_multiplier = sieve_hit_residual_multiplier;
  p->sieve_hit_bound_nominal = exp(p->sieve_hit_exponent * ln_n);
  if (!(p->sieve_hit_bound_nominal > 0.0 &&
        p->sieve_hit_bound_nominal <= DBL_MAX) ||
      p->sieve_free_units >= SIQS_SIEVE_SCORE_TOP)
    croak("SIQS: invalid sieve log scaling for policy %s", p->policy_name);
  p->sieve_hit_bound = p->sieve_hit_bound_nominal;
  p->log_scale = 0.0; /* Set after the factor base and kN are known. */
}

static const uint32_t siqs_squarefree_mask[8] = {
  3840601326U, 1856556782U, 3941394158U, 2362371810U,
  3970362990U, 3471729898U, 4008603310U, 3938642668U
};
static int siqs_squarefree_small(uint32_t n) {
  uint32_t p;
  if (n < 256U)
    return (siqs_squarefree_mask[n >> 5] & (1U << (n & 31U))) != 0;
  if (n % 4U == 0 || n % 9U == 0 || n % 25U == 0 ||
      n % 49U == 0 || n % 121U == 0 || n % 169U == 0)
    return 0;
  for (p = 17; p * p <= n; p += 2)
    if (n % (p * p) == 0)
      return 0;
  return 1;
}

/* Return the analytic part of a candidate multiplier's score. */
static double siqs_multiplier_base_score(unsigned long nmod8, uint32_t k) {
  unsigned long mod8 = (nmod8 * k) & 7UL;
  double score = -0.5 * log((double)k);
  /* This also gives multiplier 2 its exact 0.5*ln(2) local score. */
  score += mod8 == 1 ? 3.0 * M_LN2
           : mod8 == 5 ? M_LN2 : 0.5 * M_LN2;
  return score;
}

/* For odd primes not dividing k, the score credits each admissible
 * factor-base prime as a two-root prime. The q primes selected into A have
 * only one root in the normalized polynomial, so this slightly overcredits them.
 * Their identities depend on the candidate factor base and the family A;
 * estimates based only on target_A were not reliable enough, especially at
 * low q, so leave this small correction out until it can be predicted well. */
static void siqs_score_multiplier_list(
    const mpz_t n, unsigned long nmod8, const uint32_t *kval,
    const uint32_t *candidate, uint32_t count, uint32_t wanted,
    double *score) {
  uint32_t accepted[SIQS_MULTIPLIER_CAPACITY];
  uint32_t unfinished = count, pos;
  PR32_ITER(iter);

  memset(accepted, 0, count * sizeof(*accepted));
  for (pos = 0; pos < count; pos++) {
    uint32_t index = candidate == NULL ? pos : candidate[pos];
    score[index] = siqs_multiplier_base_score(nmod8, kval[index]);
  }

  pr32_iter_seek(&iter, 2);
  while (unfinished != 0) {
    uint32_t p = pr32_iter_next(&iter), nmod;
    int nsymbol;
    double logp;
    if (p == 0) {
      pr32_iter_destroy(&iter);
      croak("SIQS: prime iterator failed during multiplier scoring");
    }
    nmod = (uint32_t)mpz_fdiv_ui(n, p);
    nsymbol = nmod == 0 ? 0 : siqs_jacobi_reduced_odd_u32(nmod, p);
    logp = log((double)p);
    for (pos = 0; pos < count; pos++) {
      uint32_t index, k, km;
      if (accepted[pos] == wanted)
        continue;
      index = candidate == NULL ? pos : candidate[pos];
      k = kval[index];
      km = k < p ? k : k % p;
      if (km == 0) {
        score[index] += logp / p;
        accepted[pos]++;
      } else if (nsymbol != 0 &&
                 siqs_jacobi_reduced_odd_u32(km, p) == nsymbol) {
        score[index] += 2.0 * logp / (p - 1);
        accepted[pos]++;
      }
      if (accepted[pos] == wanted)
        unfinished--;
    }
  }
  pr32_iter_destroy(&iter);
}

/* Rank WANTED candidates by score, preserving the original candidate order
 * for exact ties.  CANDIDATE may be NULL for the complete 0..COUNT-1 list. */
static uint32_t siqs_top_multipliers(
    const double *score, const uint32_t *candidate, uint32_t count,
    uint32_t wanted, uint32_t *selected) {
  uint8_t chosen[SIQS_MULTIPLIER_CAPACITY];
  uint32_t rank;
  memset(chosen, 0, count * sizeof(*chosen));
  if (wanted > count)
    wanted = count;
  for (rank = 0; rank < wanted; rank++) {
    uint32_t pos, best_pos = UINT32_MAX, best_index = UINT32_MAX;
    for (pos = 0; pos < count; pos++) {
      uint32_t index = candidate == NULL ? pos : candidate[pos];
      if (!chosen[pos] &&
          (best_pos == UINT32_MAX || score[index] > score[best_index] ||
           (score[index] == score[best_index] && index < best_index))) {
        best_pos = pos;
        best_index = index;
      }
    }
    chosen[best_pos] = 1;
    selected[rank] = best_index;
  }
  return wanted;
}

static void siqs_sort_multiplier_indices(uint32_t *index, uint32_t count) {
  uint32_t i;
  for (i = 1; i < count; i++) {
    uint32_t value = index[i], j = i;
    while (j != 0 && index[j - 1] > value) {
      index[j] = index[j - 1];
      j--;
    }
    index[j] = value;
  }
}

static uint32_t siqs_best_multiplier_index(
    const double *score, const uint32_t *candidate, uint32_t count) {
  uint32_t pos, best = candidate == NULL ? 0 : candidate[0];
  for (pos = 1; pos < count; pos++) {
    uint32_t index = candidate == NULL ? pos : candidate[pos];
    if (score[index] > score[best] ||
        (score[index] == score[best] && index < best))
      best = index;
  }
  return best;
}

static uint32_t siqs_multiplier_depth(uint32_t wanted, uint32_t fb_size) {
  if (wanted < SIQS_MULTIPLIER_SEARCH_FLOOR)
    wanted = SIQS_MULTIPLIER_SEARCH_FLOOR;
  if (wanted > fb_size)
    wanted = fb_size;
  return wanted;
}

static uint32_t siqs_multiplier_fixed_depth(uint32_t wanted,
                                            uint32_t fb_size) {
  return wanted < fb_size ? wanted : fb_size;
}

static uint32_t siqs_multiplier_cascade_depth(uint32_t fb_size,
                                              uint32_t maximum,
                                              uint32_t divisor,
                                              uint32_t minimum) {
  uint32_t wanted = maximum;
  if (divisor != 0) {
    uint32_t relative = fb_size / divisor;
    if (relative < minimum)
      relative = minimum;
    if (relative < wanted)
      wanted = relative;
  }
  return siqs_multiplier_fixed_depth(wanted, fb_size);
}

/* Select the measured candidate pool, cascade table, and first-stage width
 * for BITS.  Returns NULL below SIQS_MULTIPLIER_CASCADE_FIRST_BITS. */
static const siqs_multiplier_cascade_t *siqs_multiplier_policy(
    uint32_t bits, uint32_t *odd_max, uint32_t *even_max, uint32_t *keep1) {
  const siqs_multiplier_cascade_t *cascade = &siqs_multiplier_cascade;
  if (bits >= 300) {        /* deep cascade */
    *odd_max = 2047;
    *even_max = 100;
    cascade = &siqs_multiplier_cascade_deep;
    *keep1 = cascade->keep1;
  } else if (bits >= 222) { /* wide cascade */
    *odd_max = 2047;
    *even_max = 100;
    *keep1 = 12;
  } else if (bits >= 201) { /* mid cascade */
    *odd_max = 1023;
    *even_max = 26;
    *keep1 = 12;
  } else if (bits >= 167) { /* small cascade */
    *odd_max = 511;
    *even_max = 26;
    *keep1 = 12;
  } else {                  /* base pool */
    *odd_max = 255;
    *even_max = bits >= 145 ? 26 : 0;
    *keep1 = cascade->keep1;
  }
  if (*odd_max > SIQS_MULTIPLIER_MAX)
    *odd_max = SIQS_MULTIPLIER_MAX;
  if (*even_max > SIQS_MULTIPLIER_EVEN_MAX)
    *even_max = SIQS_MULTIPLIER_EVEN_MAX;
  if (*odd_max <= 255U && cascade == &siqs_multiplier_cascade)
    *keep1 = cascade->keep1;
  if (bits < SIQS_MULTIPLIER_CASCADE_FIRST_BITS)
    cascade = NULL;
  return cascade;
}

static unsigned long siqs_choose_multiplier(const mpz_t n, uint32_t fb_size,
                                            uint32_t refine_divisor) {
  const siqs_multiplier_cascade_t *cascade;
  uint32_t kval[SIQS_MULTIPLIER_CAPACITY];
  double score[SIQS_MULTIPLIER_CAPACITY];
  uint32_t bits = (uint32_t)mpz_sizeinbase(n, 2);
  uint32_t odd_max, even_max, cascade_keep1;
  uint32_t kcount = 0, k, i, wanted, refine_wanted = 0;
  unsigned long nmod8 = mpz_fdiv_ui(n, 8);

  cascade = siqs_multiplier_policy(bits, &odd_max, &even_max, &cascade_keep1);
  kval[kcount++] = 1;
  kval[kcount++] = 2;
  for (k = 3; k <= odd_max; k += 2)
    if (siqs_squarefree_small(k))
      kval[kcount++] = k;
  for (k = 6; k <= even_max; k += 2)
    if (siqs_squarefree_small(k))
      kval[kcount++] = k;

  if (cascade != NULL) {
    uint32_t first[SIQS_MULTIPLIER_CAPACITY];
    uint32_t middle_rank[SIQS_MULTIPLIER_CAPACITY];
    uint32_t first_count, minimum_finalists, finalist_count, best_index;
    uint32_t depth1, depth2, depth3;
    int relative = bits < SIQS_MULTIPLIER_CASCADE_FIXED_FIRST_BITS;
    double cutoff;

    depth1 = siqs_multiplier_cascade_depth(
        fb_size, cascade->maximum1,
        relative ? cascade->divisor1 : 0U, cascade->minimum1);
    depth2 = siqs_multiplier_cascade_depth(
        fb_size, cascade->maximum2,
        relative ? cascade->divisor2 : 0U, cascade->minimum2);
    depth3 = siqs_multiplier_cascade_depth(
        fb_size, cascade->maximum3,
        relative ? cascade->divisor3 : 0U, 1U);

    wanted = depth1;
    siqs_score_multiplier_list(
        n, nmod8, kval, NULL, kcount, wanted, score);
    first_count = siqs_top_multipliers(
        score, NULL, kcount, cascade_keep1, first);
    siqs_sort_multiplier_indices(first, first_count);

    wanted = depth2;
    siqs_score_multiplier_list(
        n, nmod8, kval, first, first_count, wanted, score);
    siqs_top_multipliers(
        score, first, first_count, first_count, middle_rank);

    minimum_finalists = cascade->keep2 < first_count
                      ? cascade->keep2 : first_count;
    finalist_count = minimum_finalists;
    cutoff = score[middle_rank[minimum_finalists - 1]] -
             cascade->gap2;
    while (finalist_count < first_count &&
           score[middle_rank[finalist_count]] >= cutoff)
      finalist_count++;
    for (i = 0; i < finalist_count; i++)
      first[i] = middle_rank[i];
    siqs_sort_multiplier_indices(first, finalist_count);

    wanted = depth3;
    siqs_score_multiplier_list(
        n, nmod8, kval, first, finalist_count, wanted, score);
    best_index =
        siqs_best_multiplier_index(score, first, finalist_count);
    return kval[best_index];
  }

#if SIQS_MULTIPLIER_SEARCH_DIVISOR > 0
  wanted = fb_size / SIQS_MULTIPLIER_SEARCH_DIVISOR;
#else
  wanted = fb_size < SIQS_MULTIPLIER_SEARCH_DEPTH
         ? fb_size : SIQS_MULTIPLIER_SEARCH_DEPTH;
#endif
  wanted = siqs_multiplier_depth(wanted, fb_size);
  if (refine_divisor != 0) {
    refine_wanted =
        siqs_multiplier_depth(fb_size / refine_divisor, fb_size);
    if (refine_wanted <= wanted)
      refine_divisor = 0;
  }

  siqs_score_multiplier_list(n, nmod8, kval, NULL, kcount, wanted, score);

  /* A shallow score is cheap for the complete multiplier set but occasionally
   * misorders its best few candidates.  Rescore only those finalists from the
   * analytic baseline; this captures most of the benefit of a deep global
   * search without paying its cost for every multiplier. */
  if (refine_divisor != 0) {
    uint32_t finalist[SIQS_MULTIPLIER_REFINE_FINALISTS];
    uint32_t finalist_count = siqs_top_multipliers(
        score, NULL, kcount, SIQS_MULTIPLIER_REFINE_FINALISTS, finalist);
    uint32_t best_index;
    siqs_sort_multiplier_indices(finalist, finalist_count);
    siqs_score_multiplier_list(
        n, nmod8, kval, finalist, finalist_count, refine_wanted, score);
    best_index =
        siqs_best_multiplier_index(score, finalist, finalist_count);
    return kval[best_index];
  }

  return kval[siqs_best_multiplier_index(score, NULL, kcount)];
}

/* Returns zero when a factor of N was encountered during base construction. */
static int siqs_build_factor_base(siqs_ctx_t *ctx) {
  uint32_t count = 0;
  PR32_ITER(iter);
  mpz_t divisor;
  mpz_init(divisor);
  ctx->fb = (siqs_fb_t *)siqs_calloc(ctx->params.fb_size,
                                     sizeof(siqs_fb_t));

  ctx->fb[count].p = 2;
  ctx->fb[count].sqrt_kn = (uint32_t)mpz_fdiv_ui(ctx->kn, 2);
  count++;
  pr32_iter_seek(&iter, 2);
  while (count < ctx->params.fb_size) {
    uint32_t p = pr32_iter_next(&iter), r;
    int symbol;
    if (p == 0) {
      pr32_iter_destroy(&iter);
      mpz_clear(divisor);
      croak("SIQS: prime iterator exhausted or allocation failed");
    }
    /* Roots and their updates may add two residues. This envelope
     * guarantees those sums fit u32, independently of iterator width. */
    if (p >= UINT32_C(0x80000000)) {
      pr32_iter_destroy(&iter);
      mpz_clear(divisor);
      croak("SIQS: factor-base prime exceeds the supported envelope");
    }
    r = (uint32_t)mpz_fdiv_ui(ctx->kn, p);
    symbol = siqs_jacobi_reduced_odd_u32(r, p);
    if (symbol < 0)
      continue;
    if (r == 0 && mpz_divisible_ui_p(ctx->n, p)) {
      mpz_set_ui(divisor, p);
      if (siqs_insert_divisor(ctx->result, divisor)) {
        ctx->factor_found = 1;
        if (ctx->verbose > 0)
          gmp_printf("# siqs factor-base found divisor %u of %Zd before "
                     "sieving\n", p, ctx->original_n);
      }
      pr32_iter_destroy(&iter);
      mpz_clear(divisor);
      return 0;
    }
    ctx->fb[count].p = p;
    ctx->fb[count].sqrt_kn = r == 0 ? 0 : siqs_sqrtmod_u32(r, p);
    count++;
  }
  pr32_iter_destroy(&iter);
  mpz_clear(divisor);
  ctx->largest_fb_prime = ctx->fb[ctx->params.fb_size - 1].p;
  return 1;
}

/*----------------------------------------------------------------------------
 * Relations and the large-prime graph
 *----------------------------------------------------------------------------*/

static int siqs_u32_cmp(const void *va, const void *vb) {
  uint32_t a = *(const uint32_t *)va;
  uint32_t b = *(const uint32_t *)vb;
  return a < b ? -1 : a > b ? 1 : 0;
}

static int siqs_raw_factors_are_packed(const siqs_raw_relation_t *r) {
  return r->lp3 == 0 || r->lp2 != 1;
}

static uint32_t siqs_pack_raw_factor(uint32_t row, uint32_t exponent) {
  if (row > SIQS_PACKED_FACTOR_ROW_MASK ||
      exponent > SIQS_PACKED_FACTOR_EXP_MAX)
    croak("SIQS: raw relation factor does not fit packed storage");
  return row | (exponent << SIQS_PACKED_FACTOR_ROW_BITS);
}

static uint32_t siqs_raw_factor_row(const siqs_raw_relation_t *r,
                                    uint32_t index) {
  if (siqs_raw_factors_are_packed(r))
    return r->factors.packed[index] & SIQS_PACKED_FACTOR_ROW_MASK;
  return r->factors.wide[index].row;
}

static uint32_t siqs_raw_factor_exponent(const siqs_raw_relation_t *r,
                                         uint32_t index) {
  if (siqs_raw_factors_are_packed(r))
    return r->factors.packed[index] >> SIQS_PACKED_FACTOR_ROW_BITS;
  return r->factors.wide[index].exponent;
}

static siqs_raw_relation_t *siqs_raw_relation_new(siqs_ctx_t *ctx,
    const mpz_t y, const siqs_factor_t *factors, uint32_t nfactors,
    uint64_t lp1, uint64_t lp2) {
  size_t allocation;
  uint32_t i;
  siqs_raw_relation_t *r;
  if (lp1 > lp2) {
    uint64_t t = lp1;
    lp1 = lp2;
    lp2 = t;
  }
  allocation = lp2 != 1
             ? siqs_raw_allocation_size(nfactors)
             : sizeof(*r);
  r = lp2 != 1
    ? (siqs_raw_relation_t *)siqs_raw_arena_alloc(
          &ctx->raw_arena, allocation)
    : (siqs_raw_relation_t *)siqs_malloc(allocation);
  mpz_init_set(r->y, y);
  r->lp1 = lp1;
  r->lp2 = lp2;
  r->lp3 = 1;
#if SIQS_RESIDUAL_FIRST
  r->rf_norm = NULL;
#endif
  r->nfactors = nfactors;
  if (siqs_raw_factors_are_packed(r)) {
    r->factors.packed = (uint32_t *)(r + 1);
    for (i = 0; i < nfactors; i++)
      r->factors.packed[i] = siqs_pack_raw_factor(
          factors[i].row, factors[i].exponent);
  } else {
    r->factors.wide = (siqs_factor_t *)siqs_malloc(
        siqs_array_size(nfactors, sizeof(*r->factors.wide)));
    if (nfactors != 0)
      memcpy(r->factors.wide, factors,
             (size_t)nfactors * sizeof(*r->factors.wide));
  }
  return r;
}

static siqs_raw_relation_t *siqs_raw_relation_new3(siqs_ctx_t *ctx,
    const mpz_t y, const siqs_factor_t *factors, uint32_t nfactors,
    uint64_t lp1, uint64_t lp2, uint64_t lp3) {
  siqs_raw_relation_t *raw = siqs_raw_relation_new(ctx, y, factors, nfactors, lp1, lp2);
  raw->lp3 = lp3;
  return raw;
}

static void siqs_raw_relation_free(siqs_ctx_t *ctx,
                                   siqs_raw_relation_t *r) {
  if (r == NULL)
    return;
  size_t rf_allocation = 0;
#if SIQS_RESIDUAL_FIRST
  if (r->rf_norm != NULL) {
    rf_allocation = (siqs_raw_allocation_size(r->nfactors) + 7U) & ~(size_t)7U;
    rf_allocation += sizeof(*r->rf_norm);
    mpz_clear(r->rf_norm->norm); mpz_clear(r->rf_norm->distinct);
  }
#endif
  mpz_clear(r->y);
  if (siqs_raw_factors_are_packed(r)) {
    siqs_raw_arena_discard_last(
        &ctx->raw_arena, r, rf_allocation ? rf_allocation : siqs_raw_allocation_size(r->nfactors));
  } else {
    free(r->factors.wide);
    free(r);
  }
}

static void siqs_full_relation_free(siqs_full_relation_t *r) {
  if (r == NULL)
    return;
  mpz_clear(r->y);
  free(r->factors);
  free(r);
}

static uint64_t siqs_relation_fingerprint(const siqs_raw_relation_t *r) {
  uint64_t h;
  uint32_t i;
  h = (uint64_t)mpz_fdiv_ui(r->y, 4294967291UL);
  h ^= (uint64_t)mpz_fdiv_ui(r->y, 4294967279UL) << 32;
  h ^= siqs_mix64(r->lp1 + UINT64_C(0x243f6a8885a308d3));
  h ^= siqs_mix64(r->lp2 + UINT64_C(0x13198a2e03707344));
  if (r->lp3 != 1) h ^= siqs_mix64(r->lp3 + UINT64_C(0xa4093822299f31d0));
  for (i = 0; i < r->nfactors; i++)
    h = siqs_mix64(h ^ ((uint64_t)siqs_raw_factor_row(r, i) << 32)
                     ^ siqs_raw_factor_exponent(r, i));
  return h;
}

#if defined(SIQS_DEBUG) || defined(DMSIQS)
static int siqs_raw_relation_congruent(const siqs_ctx_t *ctx,
                                       const siqs_raw_relation_t *r) {
  uint32_t i;
  int valid;
  mpz_t lhs, rhs, t;
  if (r->lp3 == 0) return 0;
  mpz_init(lhs);
  mpz_init_set_ui(rhs, 1);
  mpz_init(t);
  mpz_mul(lhs, r->y, r->y);
  mpz_mod(lhs, lhs, ctx->n);
  for (i = 0; i < r->nfactors; i++) {
    uint32_t row = siqs_raw_factor_row(r, i);
    uint32_t exponent = siqs_raw_factor_exponent(r, i);
    if (row == 0) {
      if (exponent & 1U)
        mpz_neg(rhs, rhs);
    } else {
      siqs_mpz_set_u64(t, siqs_matrix_prime(ctx, row));
      mpz_powm_ui(t, t, exponent, ctx->n);
      mpz_mul(rhs, rhs, t);
      mpz_mod(rhs, rhs, ctx->n);
    }
  }
  if (r->lp1 != 1) {
    siqs_mpz_set_u64(t, r->lp1);
    mpz_mul(rhs, rhs, t);
    mpz_mod(rhs, rhs, ctx->n);
  }
  if (r->lp2 != 1) {
    siqs_mpz_set_u64(t, r->lp2);
    mpz_mul(rhs, rhs, t);
    mpz_mod(rhs, rhs, ctx->n);
  }
  if (r->lp3 != 1) {
    siqs_mpz_set_u64(t, r->lp3);
    mpz_mul(rhs, rhs, t);
    mpz_mod(rhs, rhs, ctx->n);
  }
  mpz_mod(rhs, rhs, ctx->n);
  valid = mpz_cmp(lhs, rhs) == 0;
  mpz_clear(lhs);
  mpz_clear(rhs);
  mpz_clear(t);
  return valid;
}
#endif

#ifdef SIQS_DEBUG
static void siqs_verify_raw_relation(const siqs_ctx_t *ctx,
                                     const siqs_raw_relation_t *r) {
  if (!siqs_raw_relation_congruent(ctx, r))
    croak("SIQS: raw relation invariant failed");
}
#endif

/* Indexed vectors grow by checked doubling from a power of two.  Thus their
 * capacities never exceed 2^31, count++ fits u32, and SIQS_NO_INDEX stays
 * reserved.  Hash counts are additionally bounded by their cached load limit. */
static uint32_t siqs_store_raw(siqs_ctx_t *ctx, siqs_raw_relation_t *r) {
#ifdef SIQS_DEBUG
  if (ctx->raw_count > ctx->raw_alloc)
    croak("SIQS: raw relation count exceeds capacity");
#endif
  if (ctx->raw_count == ctx->raw_alloc) {
    ctx->raw_alloc = ctx->raw_alloc
                   ? siqs_capacity_double(ctx->raw_alloc) : 1024;
    ctx->raw = (siqs_raw_relation_t **)siqs_realloc(
        ctx->raw, siqs_array_size(ctx->raw_alloc, sizeof(*ctx->raw)));
  }
  ctx->raw[ctx->raw_count] = r;
  return ctx->raw_count++;
}

static void siqs_store_full(siqs_ctx_t *ctx, siqs_full_relation_t *r) {
#ifdef SIQS_DEBUG
  if (ctx->full_count > ctx->full_alloc)
    croak("SIQS: full relation count exceeds capacity");
#endif
  if (ctx->full_count == ctx->full_alloc) {
    ctx->full_alloc = ctx->full_alloc
                    ? siqs_capacity_double(ctx->full_alloc) : 1024;
    ctx->full = (siqs_full_relation_t **)siqs_realloc(
        ctx->full, siqs_array_size(ctx->full_alloc, sizeof(*ctx->full)));
  }
  ctx->full[ctx->full_count++] = r;
  siqs_bids_add(ctx);
}

/* A smooth raw relation is already a factor-base relation.  Move its GMP and
 * factor-vector ownership into the full-relation array instead of retaining a
 * second raw copy. */
static void siqs_materialize_smooth_relation(siqs_ctx_t *ctx,
                                              siqs_raw_relation_t *raw) {
  siqs_full_relation_t *full =
      (siqs_full_relation_t *)siqs_malloc(sizeof(*full));
  if (siqs_raw_factors_are_packed(raw))
    croak("SIQS: smooth relation unexpectedly has packed factors");
  full->lp_packed = 0;
  mpz_init(full->y);
  mpz_swap(full->y, raw->y);
  full->factors = raw->factors.wide;
  full->nfactors = raw->nfactors;
  raw->factors.wide = NULL;
  raw->nfactors = 0;
  siqs_raw_relation_free(ctx, raw);
  siqs_store_full(ctx, full);
  siqs_journal_full(ctx, 1);
}

/* Both input vectors are strictly row-ordered.  Merge them directly, adding
 * exponents for rows shared by the two partial relations. */
static siqs_factor_t *siqs_merge_relation_factors(
    const siqs_raw_relation_t *left, const siqs_raw_relation_t *right,
    uint32_t *merged_count) {
  uint32_t li = 0, ri = 0, count = 0, unique = 0;
  siqs_factor_t *merged;

  while (li < left->nfactors || ri < right->nfactors) {
    if (ri == right->nfactors ||
        (li < left->nfactors &&
         siqs_raw_factor_row(left, li) <
             siqs_raw_factor_row(right, ri))) {
      li++;
    } else if (li == left->nfactors ||
               siqs_raw_factor_row(right, ri) <
                   siqs_raw_factor_row(left, li)) {
      ri++;
    } else {
      li++;
      ri++;
    }
    unique++;
  }
  li = ri = 0;
  merged = (siqs_factor_t *)siqs_malloc(
      siqs_array_size(unique, sizeof(*merged)));

  while (li < left->nfactors || ri < right->nfactors) {
    if (ri == right->nfactors ||
        (li < left->nfactors &&
         siqs_raw_factor_row(left, li) <
             siqs_raw_factor_row(right, ri))) {
      merged[count].row = siqs_raw_factor_row(left, li);
      merged[count].exponent = siqs_raw_factor_exponent(left, li);
      count++;
      li++;
    } else if (li == left->nfactors ||
               siqs_raw_factor_row(right, ri) <
                   siqs_raw_factor_row(left, li)) {
      merged[count].row = siqs_raw_factor_row(right, ri);
      merged[count].exponent = siqs_raw_factor_exponent(right, ri);
      count++;
      ri++;
    } else {
      uint32_t left_exponent = siqs_raw_factor_exponent(left, li);
      uint32_t exponent = left_exponent
                        + siqs_raw_factor_exponent(right, ri);
      if (exponent < left_exponent)
        croak("SIQS: relation factor exponent overflow");
      merged[count].row = siqs_raw_factor_row(left, li);
      merged[count].exponent = exponent;
      count++;
      li++;
      ri++;
    }
  }
  if (count != unique)
    croak("SIQS: relation factor merge count changed");
  *merged_count = count;
  return merged;
}

static uint32_t siqs_graph_hash(uint64_t value, uint32_t mask) {
  return (uint32_t)siqs_mix64(value) & mask;
}

static void siqs_one_lp_init(siqs_one_lp_state_t *state) {
  memset(state, 0, sizeof(*state));
  state->alloc = 1024;
  state->grow_at = siqs_hash_grow_at(state->alloc);
  state->anchors = (siqs_one_lp_anchor_t *)siqs_calloc(
      state->alloc, sizeof(*state->anchors));
  mpz_init(state->y);
  mpz_init(state->large_prime);
  mpz_init(state->inverse);
  state->initialized = 1;
}

static void siqs_one_lp_clear(siqs_ctx_t *ctx) {
  siqs_one_lp_state_t *state = &ctx->one_lp;
  uint32_t i;
  if (!state->initialized)
    return;
  for (i = 0; i < state->alloc; i++)
    if (state->anchors[i].label != 0)
      siqs_raw_relation_free(ctx, state->anchors[i].relation);
  free(state->anchors);
  mpz_clear(state->y);
  mpz_clear(state->large_prime);
  mpz_clear(state->inverse);
  memset(state, 0, sizeof(*state));
}

static void siqs_one_lp_rehash(siqs_one_lp_state_t *state) {
  siqs_one_lp_anchor_t *old = state->anchors;
  uint32_t old_alloc = state->alloc, i;
  state->alloc = siqs_capacity_double(state->alloc);
  state->grow_at = siqs_hash_grow_at(state->alloc);
  state->anchors = (siqs_one_lp_anchor_t *)siqs_calloc(
      state->alloc, sizeof(*state->anchors));
  for (i = 0; i < old_alloc; i++) {
    if (old[i].label != 0) {
      uint32_t pos = siqs_graph_hash(old[i].label, state->alloc - 1);
      while (state->anchors[pos].label != 0)
        pos = (pos + 1) & (state->alloc - 1);
      state->anchors[pos] = old[i];
    }
  }
  free(old);
}

/* Return the existing anchor for label, or retain relation as its first
 * anchor and return NULL. */
static siqs_raw_relation_t *siqs_one_lp_anchor_relation(
    siqs_one_lp_state_t *state, uint64_t label,
    siqs_raw_relation_t *relation) {
  uint32_t pos;
  if (label <= 1)
    croak("SIQS: invalid one-large-prime anchor label");
  if (state->count >= state->grow_at)
    siqs_one_lp_rehash(state);
  pos = siqs_graph_hash(label, state->alloc - 1);
  while (state->anchors[pos].label != 0) {
    if (state->anchors[pos].label == label)
      return state->anchors[pos].relation;
    pos = (pos + 1) & (state->alloc - 1);
  }
  state->anchors[pos].label = label;
  state->anchors[pos].relation = relation;
  state->count++;
  return NULL;
}

/* Materialize the two-edge cycle (1,p),(1,p).  Dividing the product of the
 * two square roots by p removes the repeated large prime.  A failed inverse
 * is retained as the same factor-discovery opportunity as the general graph.
 */
static int siqs_materialize_one_lp_pair(siqs_ctx_t *ctx,
    const siqs_raw_relation_t *anchor,
    const siqs_raw_relation_t *relation, uint64_t label) {
  siqs_one_lp_state_t *state = &ctx->one_lp;
  siqs_full_relation_t *full;

  siqs_mpz_set_u64(state->large_prime, label);
  if (!mpz_invert(state->inverse, state->large_prime, ctx->n)) {
    mpz_gcd(state->y, state->large_prime, ctx->n);
    if (mpz_cmp_ui(state->y, 1) > 0 && mpz_cmp(state->y, ctx->n) < 0 &&
        siqs_insert_divisor(ctx->result, state->y)) {
      ctx->factor_found = 1;
      siqs_verify_partition(ctx->original_n, ctx->result);
      siqs_bids_note_progress(ctx);
    }
    return 0;
  }

  mpz_mul(state->y, anchor->y, relation->y);
  mpz_mod(state->y, state->y, ctx->n);
  mpz_mul(state->y, state->y, state->inverse);
  mpz_mod(state->y, state->y, ctx->n);

  full = (siqs_full_relation_t *)siqs_malloc(sizeof(*full));
  full->lp_packed = 0;
  mpz_init_set(full->y, state->y);
  full->factors = siqs_merge_relation_factors(
      anchor, relation, &full->nfactors);
  siqs_store_full(ctx, full);
  siqs_journal_full(ctx, 2);
  return 1;
}

static void siqs_graph_rehash(siqs_graph_t *g, uint32_t new_size) {
  uint32_t *old = g->table;
  uint32_t i;
  g->table = (uint32_t *)siqs_calloc(new_size, sizeof(uint32_t));
  g->table_alloc = new_size;
  g->table_grow_at = siqs_hash_grow_at(new_size);
  for (i = 0; i < g->vertex_count; i++) {
    uint32_t pos = siqs_graph_hash(g->vertices[i].value, new_size - 1);
    while (g->table[pos] != 0)
      pos = (pos + 1) & (new_size - 1);
    g->table[pos] = i + 1;
  }
  free(old);
}

static void siqs_graph_init(siqs_graph_t *g) {
  memset(g, 0, sizeof(*g));
  g->vertex_alloc = 1024;
  g->vertices = (siqs_vertex_t *)siqs_malloc(
      siqs_array_size(g->vertex_alloc, sizeof(*g->vertices)));
  g->table_alloc = 2048;
  g->table_grow_at = siqs_hash_grow_at(g->table_alloc);
  g->table = (uint32_t *)siqs_calloc(g->table_alloc, sizeof(uint32_t));
  g->cycle_edge_alloc = 64;
  g->cycle_edges = (uint32_t *)siqs_malloc(
      siqs_array_size(g->cycle_edge_alloc, sizeof(*g->cycle_edges)));
  g->cycle_vertex_alloc = 64;
  g->cycle_vertices = (uint32_t *)siqs_malloc(
      siqs_array_size(g->cycle_vertex_alloc, sizeof(*g->cycle_vertices)));
  mpz_init(g->cycle_y);
  mpz_init(g->cycle_lp_product);
  mpz_init(g->cycle_lp_value);
  mpz_init(g->cycle_inverse);
  mpz_init(g->cycle_gcd);
  g->initialized = 1;
  /* Vertex zero is the distinguished endpoint for one-large-prime edges. */
  g->vertices[0].value = 1;
  g->vertices[0].dsu_parent = 0;
  g->vertices[0].dsu_size = 1;
  g->vertices[0].tree_parent = SIQS_NO_INDEX;
  g->vertices[0].parent_edge = SIQS_NO_INDEX;
  g->vertices[0].mark = 0;
  g->vertex_count = 1;
  g->table[siqs_graph_hash(1, g->table_alloc - 1)] = 1;
  g->mark = 0;
}

static void siqs_graph_clear(siqs_graph_t *g) {
  if (g->initialized) {
    mpz_clear(g->cycle_y);
    mpz_clear(g->cycle_lp_product);
    mpz_clear(g->cycle_lp_value);
    mpz_clear(g->cycle_inverse);
    mpz_clear(g->cycle_gcd);
  }
  free(g->vertices);
  free(g->table);
  free(g->cycle_edges);
  free(g->cycle_vertices);
  memset(g, 0, sizeof(*g));
}

static void siqs_graph_reserve_cycle_path(uint32_t **values,
                                          uint32_t *allocated,
                                          uint32_t required) {
  uint32_t size = *allocated;
  if (required <= size)
    return;
  if (size == 0)
    size = 64;
  while (size < required) {
    size = siqs_capacity_double(size);
  }
  *values = (uint32_t *)siqs_realloc(
      *values, siqs_array_size(size, sizeof(**values)));
  *allocated = size;
}

static uint32_t siqs_graph_vertex(siqs_graph_t *g, uint64_t value) {
  uint32_t pos;
  if (g->vertex_count >= g->table_grow_at)
    siqs_graph_rehash(g, siqs_capacity_double(g->table_alloc));
  pos = siqs_graph_hash(value, g->table_alloc - 1);
  while (g->table[pos] != 0) {
    uint32_t id = g->table[pos] - 1;
    if (g->vertices[id].value == value)
      return id;
    pos = (pos + 1) & (g->table_alloc - 1);
  }
  if (g->vertex_count == g->vertex_alloc) {
    g->vertex_alloc = siqs_capacity_double(g->vertex_alloc);
    g->vertices = (siqs_vertex_t *)siqs_realloc(
        g->vertices,
        siqs_array_size(g->vertex_alloc, sizeof(*g->vertices)));
  }
  {
    uint32_t id = g->vertex_count++;
    siqs_vertex_t *v = &g->vertices[id];
    v->value = value;
    v->dsu_parent = id;
    v->dsu_size = 1;
    v->tree_parent = SIQS_NO_INDEX;
    v->parent_edge = SIQS_NO_INDEX;
    v->mark = 0;
    g->table[pos] = id + 1;
    return id;
  }
}

static uint32_t siqs_graph_find(siqs_graph_t *g, uint32_t v) {
  uint32_t root = v;
  while (g->vertices[root].dsu_parent != root)
    root = g->vertices[root].dsu_parent;
  while (g->vertices[v].dsu_parent != v) {
    uint32_t next = g->vertices[v].dsu_parent;
    g->vertices[v].dsu_parent = root;
    v = next;
  }
  return root;
}

/* Reverse parent pointers so that endpoint becomes the root of its tree. */
static void siqs_graph_reroot(siqs_graph_t *g, uint32_t endpoint) {
  uint32_t previous = SIQS_NO_INDEX;
  uint32_t previous_edge = SIQS_NO_INDEX;
  uint32_t current = endpoint;
  while (current != SIQS_NO_INDEX) {
    uint32_t next = g->vertices[current].tree_parent;
    uint32_t next_edge = g->vertices[current].parent_edge;
    g->vertices[current].tree_parent = previous;
    g->vertices[current].parent_edge = previous_edge;
    previous = current;
    previous_edge = next_edge;
    current = next;
  }
}

/* A sum too large for full-relation storage invalidates only this cycle or
 * dependency.  Leave scratch unchanged on failure; callers reset and skip it. */
static int siqs_touch_factor(siqs_ctx_t *ctx, uint32_t row,
                             uint32_t exponent) {
  uint32_t count = ctx->factor_counts[row];
  if (exponent > UINT32_MAX - count)
    return 0;
  if (count == 0 && exponent != 0)
    ctx->factor_touched[ctx->factor_touched_count++] = row;
  ctx->factor_counts[row] = count + exponent;
  return 1;
}

static void siqs_reset_touched_factors(siqs_ctx_t *ctx) {
  uint32_t i;
  for (i = 0; i < ctx->factor_touched_count; i++)
    ctx->factor_counts[ctx->factor_touched[i]] = 0;
  ctx->factor_touched_count = 0;
}

/* Convert a fundamental cycle of raw partials into a factor-base relation. */
static void siqs_materialize_cycle(siqs_ctx_t *ctx,
    const uint32_t *edges, uint32_t edge_count,
    const uint32_t *vertices, uint32_t vertex_count) {
  siqs_graph_t *g = &ctx->graph;
  uint32_t i, j, nfactors;
  siqs_full_relation_t *full;
  mpz_ptr y = g->cycle_y;
  mpz_ptr lp_product = g->cycle_lp_product;
  mpz_ptr lp_value = g->cycle_lp_value;
  mpz_ptr inverse = g->cycle_inverse;
  mpz_ptr gcd = g->cycle_gcd;

  mpz_set_ui(y, 1);
  mpz_set_ui(lp_product, 1);
  siqs_reset_touched_factors(ctx);

  for (i = 0; i < edge_count; i++) {
    const siqs_raw_relation_t *r = ctx->raw[edges[i]];
    mpz_mul(y, y, r->y);
    mpz_mod(y, y, ctx->n);
    for (j = 0; j < r->nfactors; j++) {
      if (!siqs_touch_factor(ctx, siqs_raw_factor_row(r, j),
                            siqs_raw_factor_exponent(r, j))) {
        if (ctx->verbose > 0)
          printf("# siqs skipped cycle: factor exponent overflow\n");
        siqs_reset_touched_factors(ctx);
        return;
      }
    }
  }
  for (i = 0; i < vertex_count; i++) {
    uint64_t lp = ctx->graph.vertices[vertices[i]].value;
    if (lp != 1) {
      siqs_mpz_set_u64(lp_value, lp);
      mpz_mul(lp_product, lp_product, lp_value);
      mpz_mod(lp_product, lp_product, ctx->n);
    }
  }
  if (!mpz_invert(inverse, lp_product, ctx->n)) {
    mpz_gcd(gcd, lp_product, ctx->n);
    if (mpz_cmp_ui(gcd, 1) > 0 && mpz_cmp(gcd, ctx->n) < 0 &&
        siqs_insert_divisor(ctx->result, gcd)) {
      ctx->factor_found = 1;
      siqs_verify_partition(ctx->original_n, ctx->result);
      siqs_bids_note_progress(ctx);
    }
    siqs_reset_touched_factors(ctx);
    return;
  }
  mpz_mul(y, y, inverse);
  mpz_mod(y, y, ctx->n);

  qsort(ctx->factor_touched, ctx->factor_touched_count,
        sizeof(uint32_t), siqs_u32_cmp);
  nfactors = ctx->factor_touched_count;
  full = (siqs_full_relation_t *)siqs_malloc(sizeof(*full));
  full->lp_packed = 0;
  mpz_init_set(full->y, y);
  full->nfactors = nfactors;
  full->factors = (siqs_factor_t *)siqs_malloc(
      siqs_array_size(nfactors, sizeof(*full->factors)));
  for (i = 0; i < nfactors; i++) {
    uint32_t row = ctx->factor_touched[i];
    full->factors[i].row = row;
    full->factors[i].exponent = ctx->factor_counts[row];
  }
  siqs_store_full(ctx, full);
  siqs_journal_full(ctx, edge_count);
  siqs_reset_touched_factors(ctx);
}

/* Add the newest ctx->raw entry as an LP graph edge. DSU parents describe
 * connectivity, while tree_parent/parent_edge describe the actual spanning
 * forest; path compression must not change that forest.
 *
 * Joining components retains the raw relation as a tree edge for later
 * cycles. A closing edge plus the unique forest path is materialized into
 * a full relation with its own factors and square root, if usable. The tree
 * edges stay live; the closing relation is discarded even for an unusable
 * cycle, before another raw append can prevent its LIFO reclamation. */
static void siqs_graph_add_relation(siqs_ctx_t *ctx, uint32_t edge) {
  siqs_raw_relation_t *rel = ctx->raw[edge];
  siqs_graph_t *g = &ctx->graph;
  uint32_t u = siqs_graph_vertex(g, rel->lp1);
  uint32_t v = siqs_graph_vertex(g, rel->lp2);
  uint32_t ru = siqs_graph_find(g, u);
  uint32_t rv = siqs_graph_find(g, v);

  if (ru != rv) {
    /* Re-root only the smaller component; total re-rooting work is O(n log n). */
    if (g->vertices[ru].dsu_size > g->vertices[rv].dsu_size) {
      uint32_t t = u; u = v; v = t;
      t = ru; ru = rv; rv = t;
    }
    siqs_graph_reroot(g, u);
    g->vertices[u].tree_parent = v;
    g->vertices[u].parent_edge = edge;
    g->vertices[ru].dsu_parent = rv;
    g->vertices[rv].dsu_size += g->vertices[ru].dsu_size;
    return;
  }

  {
    uint32_t current, lca, ec = 0, vc = 0;

    if (++g->mark == 0) {
      uint32_t i;
      for (i = 0; i < g->vertex_count; i++)
        g->vertices[i].mark = 0;
      g->mark = 1;
    }
    current = u;
    while (current != SIQS_NO_INDEX) {
      g->vertices[current].mark = g->mark;
      current = g->vertices[current].tree_parent;
    }
    current = v;
    while (g->vertices[current].mark != g->mark)
      current = g->vertices[current].tree_parent;
    lca = current;

    g->cycle_edges[ec++] = edge;
    current = u;
    g->cycle_vertices[vc++] = current;
    while (current != lca) {
      if (ec == g->cycle_edge_alloc)
        siqs_graph_reserve_cycle_path(&g->cycle_edges,
            &g->cycle_edge_alloc, ec + 1);
      g->cycle_edges[ec++] = g->vertices[current].parent_edge;
      current = g->vertices[current].tree_parent;
      if (vc == g->cycle_vertex_alloc)
        siqs_graph_reserve_cycle_path(&g->cycle_vertices,
            &g->cycle_vertex_alloc, vc + 1);
      g->cycle_vertices[vc++] = current;
    }
    current = v;
    while (current != lca) {
      if (vc == g->cycle_vertex_alloc)
        siqs_graph_reserve_cycle_path(&g->cycle_vertices,
            &g->cycle_vertex_alloc, vc + 1);
      g->cycle_vertices[vc++] = current;
      if (ec == g->cycle_edge_alloc)
        siqs_graph_reserve_cycle_path(&g->cycle_edges,
            &g->cycle_edge_alloc, ec + 1);
      g->cycle_edges[ec++] = g->vertices[current].parent_edge;
      current = g->vertices[current].tree_parent;
    }
    siqs_materialize_cycle(ctx, g->cycle_edges, ec,
                           g->cycle_vertices, vc);
    /* The closing edge produced its one fundamental cycle and never enters
     * the spanning forest, so no later cycle can reference it.  It is also
     * the newest raw slot, allowing that slot to be reclaimed immediately. */
    if (edge + 1U != ctx->raw_count)
      croak("SIQS: cycle-closing edge is not the newest raw relation");
    siqs_raw_relation_free(ctx, rel);
    ctx->raw[edge] = NULL;
    ctx->raw_count--;
  }
}

/* In one-large-prime mode every partial edge is (1,p).  The first edge for p
 * is its permanent anchor and each later edge closes the same two-edge
 * fundamental cycle that the general graph would materialize. */
static void siqs_accept_one_lp_relation(siqs_ctx_t *ctx,
                                        siqs_raw_relation_t *relation) {
  siqs_raw_relation_t *anchor;

  if (relation->lp1 == 1 && relation->lp2 == 1) {
    siqs_materialize_smooth_relation(ctx, relation);
    return;
  }
  if (relation->lp1 != 1 || relation->lp2 == 1)
    croak("SIQS: one-large-prime path received an invalid relation");

  anchor = siqs_one_lp_anchor_relation(
      &ctx->one_lp, relation->lp2, relation);
  if (anchor == NULL) {
    return;
  }

  (void)siqs_materialize_one_lp_pair(
      ctx, anchor, relation, relation->lp2);
  siqs_raw_relation_free(ctx, relation);
}

#include "siqs_lp_inc.c"

/* The collector retains originals, but scheduling and journal statistics
 * count emitted LP-free combinations and independent LP pivots. */
static uint32_t siqs_relation_count(const siqs_ctx_t *ctx) {
  return ctx->lp_combiner != NULL ? ctx->lp_combiner->cycle_count : ctx->full_count;
}

static uint32_t siqs_partial_count(const siqs_ctx_t *ctx) {
  return ctx->lp_combiner != NULL ? ctx->lp_combiner->rank
                                : ctx->raw_count + ctx->one_lp.count;
}

static void siqs_accept_raw_relation(siqs_ctx_t *ctx,
                                     siqs_raw_relation_t *r) {
#ifdef DMSIQS
  if (ctx->distributed_emit != NULL) {
    if (!ctx->distributed_failed && !ctx->distributed_emit(ctx, r))
      ctx->distributed_failed = 1;
    siqs_raw_relation_free(ctx, r);
    return;
  }
#endif
#ifdef SIQS_TIMING
  uint64_t timing_start = ctx->params.bits >= SIQS_TIMING_MIN_BITS ? siqs_timing_now() : 0;
#endif
  uint64_t fingerprint = siqs_relation_fingerprint(r);
  if (!siqs_hashset_insert(&ctx->relation_hashes, fingerprint)) {
    siqs_raw_relation_free(ctx, r);
#ifdef SIQS_TIMING
    if (timing_start) ctx->result->profile.relation_accept_us += siqs_timing_elapsed(timing_start);
#endif
    return;
  }
#ifdef SIQS_DEBUG
  siqs_verify_raw_relation(ctx, r);
#endif
  if (ctx->journal != NULL)
    siqs_journal_relation(ctx, r);
  if (r->lp3 > 1)
    ctx->accepted_three_lp++;
  else if (r->lp1 == 1 && r->lp2 == 1)
    ctx->accepted_smooth++;
  else if (r->lp1 == 1)
    ctx->accepted_one_lp++;
  else
    ctx->accepted_two_lp++;
  if (ctx->lp_combiner != NULL || ctx->params.max_large_primes == 3) {
    siqs_archive_lp_relation(ctx, r);
  } else if (siqs_use_one_lp_relation_path(ctx)) {
    siqs_accept_one_lp_relation(ctx, r);
  } else {
    uint32_t edge = siqs_store_raw(ctx, r);
    siqs_graph_add_relation(ctx, edge);
  }
  if (ctx->journal != NULL) sj_maybe_flush(ctx);
#ifdef SIQS_TIMING
  if (timing_start) ctx->result->profile.relation_accept_us += siqs_timing_elapsed(timing_start);
#endif
}

/*----------------------------------------------------------------------------
 * Polynomial families
 *----------------------------------------------------------------------------*/

/* A-family chooser contract (implemented in siqs_choose_inc.c):
 * siqs_choose_A(ctx,poly) selects a family or reports bounded failure.
 * siqs_choose_A_clear(poly) releases its private state.
 * target_A and q_count must be initialized before selection; preparation
 * is lazy so workers do not allocate a chooser. B/roots remain here. */
#include "siqs_choose_inc.c"

static void siqs_poly_init(siqs_ctx_t *ctx, siqs_poly_t *poly) {
  uint32_t i;
  memset(poly, 0, sizeof(*poly));
  if (ctx->params.q_count == 0 || ctx->params.q_count > SIQS_MAX_A_PRIMES ||
      ctx->params.half_interval == 0 ||
      ctx->params.half_interval > SIQS_HALF_INTERVAL_MAX ||
      (ctx->params.poly_d != 1 && ctx->params.poly_d != 2))
    croak("SIQS: polynomial geometry exceeds the supported envelope");
  poly->q_count = ctx->params.q_count;
  poly->b_limit = 1U << (poly->q_count - 1);
  poly->a_index = (uint32_t *)siqs_malloc(
      siqs_array_size(poly->q_count, sizeof(uint32_t)));
  poly->H = (mpz_t *)siqs_malloc(
      siqs_array_size(poly->q_count, sizeof(mpz_t)));
  for (i = 0; i < poly->q_count; i++) {
    poly->a_index[i] = SIQS_NO_INDEX;
    mpz_init(poly->H[i]);
  }
  poly->corrections = (uint32_t *)siqs_malloc(
      siqs_array_size(poly->q_count - 1,
          siqs_array_size(ctx->params.fb_size, sizeof(uint32_t))));
  mpz_init(poly->A);
  mpz_init(poly->DA);
  mpz_init(poly->B);
  mpz_init(poly->C);
  mpz_init(poly->target_A);
  mpz_mul_ui(poly->target_A, ctx->kn, 2);
  mpz_sqrt(poly->target_A, poly->target_A);
  mpz_fdiv_q_ui(poly->target_A, poly->target_A,
                ctx->params.half_interval);
  mpz_fdiv_q_ui(poly->target_A, poly->target_A, ctx->params.poly_d);
}


static void siqs_poly_clear(siqs_ctx_t *ctx, siqs_poly_t *poly) {
  uint32_t i;
  for (i = 0; i < poly->q_count; i++) {
    if (poly->a_index[i] < ctx->params.fb_size)
      ctx->fb_in_a[poly->a_index[i]] = 0;
    mpz_clear(poly->H[i]);
  }
  free(poly->H);
  free(poly->a_index);
  free(poly->corrections);
  siqs_choose_A_clear(poly);
  mpz_clear(poly->A);
  mpz_clear(poly->DA);
  mpz_clear(poly->B);
  mpz_clear(poly->C);
  mpz_clear(poly->target_A);
  memset(poly, 0, sizeof(*poly));
}


static void siqs_compute_C(siqs_ctx_t *ctx, siqs_poly_t *poly) {
  mpz_mul(poly->C, poly->B, poly->B);
  mpz_sub(poly->C, poly->C, ctx->kn);
  if (!mpz_divisible_p(poly->C, poly->DA))
    croak("SIQS: polynomial is not integral");
  mpz_divexact(poly->C, poly->C, poly->DA);
}

static void siqs_set_special_roots(siqs_ctx_t *ctx, siqs_poly_t *poly) {
  uint32_t i;
  uint32_t m = ctx->params.half_interval;
  /* With d=2, B is odd and B^2-kN is divisible by 8*A.  Thus
   * q(x) = 2*A*x^2 + 2*B*x + C is divisible by four for every x.
   * The ordinary d=1 polynomial has exactly one root modulo 2. */
  if (ctx->params.poly_d == 2) {
    ctx->root1[0] = 0;
    ctx->root2[0] = 1;
  } else {
    ctx->root1[0] = ((uint32_t)mpz_fdiv_ui(poly->C, 2) + (m & 1U)) & 1U;
    ctx->root2[0] = ctx->root1[0];
  }
  for (i = 0; i < poly->q_count; i++) {
    uint32_t index = poly->a_index[i];
    uint32_t p = ctx->fb[index].p;
    uint32_t b = (uint32_t)mpz_fdiv_ui(poly->B, p);
    uint32_t c = (uint32_t)mpz_fdiv_ui(poly->C, p);
    uint32_t denom = (uint32_t)((2ULL * b) % p);
    uint32_t inv = siqs_inverse_u32(denom, p);
    uint32_t x;
    if (inv == 0)
      croak("SIQS: singular polynomial root");
    x = (uint32_t)((uint64_t)(c ? p - c : 0) * inv % p);
    ctx->root1[index] = (x + m % p) % p;
    ctx->root2[index] = ctx->root1[index];
  }
}

/* A selected prime p_i divides DA, so its normalized polynomial has one
 * linear root and cannot use the ordinary inverse-of-DA correction.  Its
 * root nevertheless moves by a constant for each Gray-code term H_j.  With
 * D_i = DA/p_i, the correction modulo p_i is
 *
 *   2*(H_j/p_i)/D_i                         when i != j
 *   ((H_i^2-kN)/p_i)/(H_i*D_i)              when i == j.
 *
 * Fill the otherwise unused correction entries for primes in A so the hot
 * root-update loop can handle the entire factor base without special ranges
 * or recomputing these roots from B and C for every polynomial. */
static void siqs_set_special_corrections(siqs_ctx_t *ctx,
                                         siqs_poly_t *poly) {
  uint32_t i, bit;
  mpz_t quotient;
  if (poly->q_count < 2)
    return;
  mpz_init(quotient);
  for (i = 0; i < poly->q_count; i++) {
    uint32_t index = poly->a_index[i];
    uint32_t p = ctx->fb[index].p;
    uint32_t da_mod, inv_da;
    mpz_divexact_ui(quotient, poly->DA, p);
    da_mod = (uint32_t)mpz_fdiv_ui(quotient, p);
    inv_da = siqs_inverse_u32(da_mod, p);
    if (inv_da == 0)
      croak("SIQS: singular special-root correction");
    for (bit = 0; bit + 1 < poly->q_count; bit++) {
      uint32_t value, correction;
      if (i == bit) {
        uint32_t hmod, inv_h;
        mpz_mul(quotient, poly->H[bit], poly->H[bit]);
        mpz_sub(quotient, quotient, ctx->kn);
        mpz_divexact_ui(quotient, quotient, p);
        value = (uint32_t)mpz_fdiv_ui(quotient, p);
        hmod = (uint32_t)mpz_fdiv_ui(poly->H[bit], p);
        inv_h = siqs_inverse_u32(hmod, p);
        if (inv_h == 0)
          croak("SIQS: singular diagonal special-root correction");
        correction = (uint32_t)((uint64_t)value * inv_h % p);
      } else {
        mpz_divexact_ui(quotient, poly->H[bit], p);
        value = (uint32_t)mpz_fdiv_ui(quotient, p);
        correction = (uint32_t)((2ULL * value) % p);
      }
      poly->corrections[(size_t)bit * ctx->params.fb_size + index] =
          (uint32_t)((uint64_t)correction * inv_da % p);
    }
  }
  mpz_clear(quotient);
}

#ifdef SIQS_DEBUG
static uint32_t siqs_debug_polynomial_at_root(const siqs_ctx_t *ctx,
                                              const siqs_poly_t *poly,
                                              uint32_t fb_index,
                                              uint32_t root) {
  uint32_t p = ctx->fb[fb_index].p;
  uint32_t mmod = ctx->params.half_interval % p;
  uint32_t x = root >= mmod ? root - mmod : root + p - mmod;
  uint32_t da = (uint32_t)mpz_fdiv_ui(poly->DA, p);
  uint32_t b = (uint32_t)mpz_fdiv_ui(poly->B, p);
  uint32_t c = (uint32_t)mpz_fdiv_ui(poly->C, p);
  uint32_t linear = (uint32_t)(((uint64_t)2 * b) % p);
  uint32_t value = (uint32_t)(((uint64_t)da * x + linear) % p);
  return (uint32_t)(((uint64_t)value * x + c) % p);
}

static void siqs_verify_polynomial(const siqs_ctx_t *ctx,
                                   const siqs_poly_t *poly) {
  uint32_t i;
  mpz_t product, expected_da, difference, quotient, modulus;
  mpz_init_set_ui(product, 1);
  mpz_init(expected_da);
  mpz_init(difference);
  mpz_init(quotient);
  mpz_init(modulus);

  for (i = 0; i < poly->q_count; i++)
    mpz_mul_ui(product, product, ctx->fb[poly->a_index[i]].p);
  if (mpz_cmp(product, poly->A) != 0)
    croak("SIQS: polynomial A does not match its selected primes");
  mpz_mul_ui(expected_da, poly->A, ctx->params.poly_d);
  if (mpz_cmp(expected_da, poly->DA) != 0)
    croak("SIQS: polynomial d*A coefficient is inconsistent");

  mpz_mul(difference, poly->B, poly->B);
  mpz_sub(difference, difference, ctx->kn);
  if (!mpz_divisible_p(difference, poly->DA))
    croak("SIQS: polynomial numerator is not divisible by d*A");
  mpz_divexact(quotient, difference, poly->DA);
  if (mpz_cmp(quotient, poly->C) != 0)
    croak("SIQS: polynomial constant is inconsistent");

  if (ctx->params.poly_d == 2) {
    if (mpz_fdiv_ui(ctx->kn, 8) != 1 || mpz_even_p(poly->B))
      croak("SIQS: invalid d=2 parity invariant");
    mpz_mul_ui(modulus, poly->A, 8);
    if (!mpz_divisible_p(difference, modulus))
      croak("SIQS: d=2 polynomial lacks the congruence modulo 8*A");
    if (mpz_fdiv_ui(poly->C, 4) != 0)
      croak("SIQS: d=2 normalized polynomial is not always divisible by four");
  }

  for (i = 0; i < ctx->params.fb_size; i++) {
    uint32_t p = ctx->fb[i].p;
    int expect_two = i == 0
                   ? ctx->params.poly_d == 2
                   : !ctx->fb_in_a[i] && ctx->fb[i].sqrt_kn != 0;
    if (ctx->root1[i] >= p ||
        siqs_debug_polynomial_at_root(ctx, poly, i, ctx->root1[i]) != 0)
      croak("SIQS: first polynomial root invariant failed");
    if (ctx->root1[i] > ctx->root2[i])
      croak("SIQS: polynomial roots are not ordered");
    if (expect_two) {
      if (ctx->root2[i] >= p || ctx->root2[i] == ctx->root1[i] ||
          siqs_debug_polynomial_at_root(ctx, poly, i, ctx->root2[i]) != 0)
        croak("SIQS: second polynomial root invariant failed");
    } else if (ctx->root2[i] != ctx->root1[i]) {
      croak("SIQS: polynomial unexpectedly has a second root");
    }
  }

  mpz_clear(product);
  mpz_clear(expected_da);
  mpz_clear(difference);
  mpz_clear(quotient);
  mpz_clear(modulus);
}
#endif

#if SIQS_ONE_HIT_WINDOWS
static void siqs_prepare_root_window(siqs_ctx_t *ctx, const siqs_poly_t *poly) {
  siqs_root_window_t *window = &ctx->root_window;
  uint32_t end = ctx->params.fb_size, length = ctx->sieve_length;
  uint32_t first = ctx->params.sieve_start, upper = end;
  window->first = 0;
  window->low_gray = 0;
  window->valid = 0;
  /* Ordinary resieve needs both explicit roots. Each packed hit also
   * needs its position to fit above the low 8-bit weight. */
  if (!ctx->residual_first || ctx->params.max_large_primes != 3 ||
      poly->q_count != 13U || !length || length >= (1U << 24U) ||
      !ctx->last_single_root_prime || ctx->last_single_root_prime > length)
    return;

  uint64_t cutoff = (uint64_t)length * 3U;
  while (first < upper) {
    uint32_t mid = first + (upper - first) / 2U;
    if (ctx->prime[mid] < cutoff)
      first = mid + 1U;
    else
      upper = mid;
  }
  if (end - first < 5200U || first < ctx->params.sieve_start + ctx->block_prime_count)
    return;
  /* In the suffix, root1 tracks the anchor for the current high Gray
   * bits. root2 holds p minus the shorter forward gap to the other root. */
  for (uint32_t i = first; i < end; ++i) {
    uint32_t p = ctx->prime[i], a = ctx->root1[i], b = ctx->root2[i];
    uint32_t gap = b - a, back = p - gap;
    ctx->root1[i] = gap <= back ? a : b;
    ctx->root2[i] = p - (gap <= back ? gap : back);
  }
  window->corrections = poly->corrections;
  window->first = first;
}
#endif

static void siqs_first_B_and_roots(siqs_ctx_t *ctx, siqs_poly_t *poly) {
  uint32_t i, j, last_single_root_prime = 2;
  mpz_t adiv;
  mpz_init(adiv);
  mpz_set_ui(poly->B, 0);

  for (i = 0; i < poly->q_count; i++) {
    uint32_t index = poly->a_index[i];
    uint32_t p = ctx->fb[index].p;
    uint32_t amod, inv, gamma;
    if (p > last_single_root_prime)
      last_single_root_prime = p;
    mpz_divexact_ui(adiv, poly->A, p);
    amod = (uint32_t)mpz_fdiv_ui(adiv, p);
    inv = siqs_inverse_u32(amod, p);
    gamma = (uint32_t)((uint64_t)ctx->fb[index].sqrt_kn * inv % p);
    if (gamma > p / 2)
      gamma = p - gamma;
    mpz_mul_ui(poly->H[i], adiv, gamma);
    mpz_add(poly->B, poly->B, poly->H[i]);
  }
  /* For kN == 1 (mod 8), selecting the odd representative makes
   * B^2-kN divisible by 8*A.  Adding A changes no odd CRT residue, and every
   * Gray-code correction is even, so the stronger congruence persists for
   * the whole family. */
  if (ctx->params.poly_d == 2 && mpz_even_p(poly->B))
    mpz_add(poly->B, poly->B, poly->A);
  siqs_compute_C(ctx, poly);

  for (j = 1; j < ctx->params.fb_size; j++) {
    uint32_t p = ctx->fb[j].p;
    if (ctx->fb_in_a[j])
      continue;
    {
      uint32_t amod = (uint32_t)mpz_fdiv_ui(poly->DA, p);
      uint32_t inva = siqs_inverse_u32(amod, p);
      uint32_t bmod = (uint32_t)mpz_fdiv_ui(poly->B, p);
      uint32_t negb = bmod ? p - bmod : 0;
      uint32_t s = ctx->fb[j].sqrt_kn;
      uint32_t x1 = (uint32_t)((uint64_t)((negb + s) % p) * inva % p);
      uint32_t x2 = (uint32_t)((uint64_t)((negb + p - s) % p) * inva % p);
      if (x1 == x2 && p > last_single_root_prime)
        last_single_root_prime = p;
      x1 = (x1 + ctx->params.half_interval % p) % p;
      x2 = (x2 + ctx->params.half_interval % p) % p;
      ctx->root1[j] = x1 < x2 ? x1 : x2;
      ctx->root2[j] = x1 < x2 ? x2 : x1;
      for (i = 0; i + 1 < poly->q_count; i++) {
        uint32_t hmod = (uint32_t)mpz_fdiv_ui(poly->H[i], p);
        poly->corrections[(size_t)i * ctx->params.fb_size + j] =
            (uint32_t)((uint64_t)((2ULL * hmod) % p) * inva % p);
      }
    }
  }
  siqs_set_special_roots(ctx, poly);
  /* Prime 2 and primes in A have special roots. For the other primes,
   * the initial root pair determines distinctness throughout the family:
   * later polynomials and blocks translate both roots by the same amount. */
  ctx->last_single_root_prime = last_single_root_prime;
  siqs_set_special_corrections(ctx, poly);
#if SIQS_ONE_HIT_WINDOWS
  siqs_prepare_root_window(ctx, poly);
#endif
#ifdef SIQS_DEBUG
  siqs_verify_polynomial(ctx, poly);
#endif
  poly->b_index = 0;
  mpz_clear(adiv);
}

/* Set the expected score contribution of factor-base primes omitted from
 * the byte sieve. Ordinary odd primes have two roots; odd primes dividing
 * kN or A have one. Prime 2 has one root for d=1 and two for d=2, with the
 * extra guaranteed factor 2 accounted for below. Recompute the sum so
 * rounding cannot accumulate across families. */
static void siqs_set_family_sieve_initial(siqs_ctx_t *ctx) {
  uint32_t i;
  uint32_t initial;
  uint32_t free_units = ctx->params.sieve_free_units;
  double expected = (double)free_units;
  /* Two residue classes modulo 2 account for one guaranteed factor 2 in the
   * usual root sum.  A d=2 normalized polynomial is divisible by 4, so add
   * the second guaranteed factor explicitly. */
  if (ctx->params.poly_d == 2)
    expected += ctx->fb[0].logp;
  for (i = 0; i < ctx->params.sieve_start; i++) {
    uint32_t roots = ctx->root2[i] == ctx->root1[i] ? 1U : 2U;
    expected += roots * (double)ctx->fb[i].logp / ctx->fb[i].p;
  }
  initial = (uint32_t)(expected + 0.5);
  if (initial >= SIQS_SIEVE_SCORE_TOP)
    initial = SIQS_SIEVE_SCORE_TOP - 1U;
#ifdef SIQS_DEBUG
  if (initial > ctx->params.sieve_initial)
    croak("SIQS: family initializer exceeds its setup bound");
#endif
  ctx->active_sieve_initial = (uint8_t)initial;
}

static void siqs_set_q1_sieve_scores(siqs_ctx_t *, const siqs_poly_t *);

static int siqs_new_family(siqs_ctx_t *ctx, siqs_poly_t *poly) {
  uint32_t i;
  /* Sparse high-bit jobs must not wait for hundreds of families before
   * committing their progress. Finish the previous family batch here. */
  if (ctx->journal != NULL) sj_flush(ctx);
  for (i = 0; i < poly->q_count; i++)
    if (poly->a_index[i] < ctx->params.fb_size)
      ctx->fb_in_a[poly->a_index[i]] = 0;
  if (!siqs_choose_A(ctx, poly))
    return 0;
  if (ctx->journal != NULL)
    siqs_journal_family(ctx, poly);
  siqs_first_B_and_roots(ctx, poly);
  siqs_set_family_sieve_initial(ctx);
  if (poly->q_count == 1)
    siqs_set_q1_sieve_scores(ctx, poly);
  return 1;
}

static INLINE void siqs_update_roots(const uint32_t *RESTRICT corrections,
                                     const uint32_t *RESTRICT primes,
                                     uint32_t *RESTRICT root1,
                                     uint32_t *RESTRICT root2,
                                     int subtract_from_B,
                                     uint32_t first, uint32_t end) {
  uint32_t j;
  if (subtract_from_B) {
    for (j = first; j < end; j++) {
      uint32_t r1 = root1[j], r2 = root2[j];
      uint32_t p = primes[j], corr = corrections[j];
      r1 += corr;
      if (r1 >= p) r1 -= p;
      r2 += corr;
      if (r2 >= p) r2 -= p;
      root1[j] = r1 < r2 ? r1 : r2;
      root2[j] = r1 < r2 ? r2 : r1;
    }
  } else {
    for (j = first; j < end; j++) {
      uint32_t r1 = root1[j], r2 = root2[j];
      uint32_t p = primes[j], corr = corrections[j];
      r1 = r1 >= corr  ?  r1 - corr  :  r1 + p - corr;
      r2 = r2 >= corr  ?  r2 - corr  :  r2 + p - corr;
      root1[j] = r1 < r2 ? r1 : r2;
      root2[j] = r1 < r2 ? r2 : r1;
    }
  }
}

#if SIQS_ONE_HIT_WINDOWS
/* High Gray bits move one representative; its short forward gap stays fixed. */
static INLINE void siqs_step_window_anchor(const uint32_t *RESTRICT prime,
    const uint32_t *RESTRICT corrections, uint32_t *RESTRICT q,
    uint32_t first, uint32_t end, int subtract_from_B) {
  if (subtract_from_B) {
    for (uint32_t i = first; i < end; ++i) {
      uint32_t t = q[i] + corrections[i], p = prime[i];
      q[i] = t >= p ? t - p : t;
    }
  } else {
    for (uint32_t i = first; i < end; ++i) {
      uint32_t t = q[i], c = corrections[i], p = prime[i];
      q[i] = (t - c) + (p & (0U - (uint32_t)(t < c)));
    }
  }
}
#endif

static INLINE void siqs_update_family_roots(siqs_ctx_t *ctx,
                                            const uint32_t *corrections,
                                            int subtract_from_B,
                                            uint32_t bit, uint32_t gray) {
  uint32_t end = ctx->params.fb_size;
#if SIQS_ONE_HIT_WINDOWS
  siqs_root_window_t *window = &ctx->root_window;
  if (window->first) {
    window->low_gray = gray & (SIQS_WINDOW_STATES - 1U);
    if (bit >= SIQS_WINDOW_BITS) {
      window->valid = 0;
      siqs_step_window_anchor(ctx->prime, corrections, ctx->root1,
                              window->first, end, subtract_from_B);
    }
    end = window->first;
  }
#else
  (void)bit;
  (void)gray;
#endif
  siqs_update_roots(corrections, ctx->prime, ctx->root1, ctx->root2,
                    subtract_from_B, 1U, end);
}

static int siqs_next_B(siqs_ctx_t *ctx, siqs_poly_t *poly) {
  uint32_t bit, gray;
  int subtract_from_B;
  if (poly->b_index + 1 >= poly->b_limit)
    return 0;
  poly->b_index++;
  bit = siqs_ctz32(poly->b_index);
  gray = poly->b_index ^ (poly->b_index >> 1);
  subtract_from_B = (gray & (1U << bit)) != 0;
  if (subtract_from_B) {
    mpz_sub(poly->B, poly->B, poly->H[bit]);
    mpz_sub(poly->B, poly->B, poly->H[bit]);
  } else {
    mpz_add(poly->B, poly->B, poly->H[bit]);
    mpz_add(poly->B, poly->B, poly->H[bit]);
  }
  {
    const uint32_t *corrections = poly->corrections
                                + (size_t)bit * ctx->params.fb_size;
    siqs_update_family_roots(ctx, corrections, subtract_from_B, bit, gray);
  }
  siqs_compute_C(ctx, poly);
#ifdef SIQS_DEBUG
  siqs_verify_polynomial(ctx, poly);
#endif
  return 1;
}

/*----------------------------------------------------------------------------
 * Log sieve, resieving, and relation construction
 *----------------------------------------------------------------------------*/

static double siqs_log_mpz(const mpz_t n) {
  signed long exponent;
  double mantissa = mpz_get_d_2exp(&exponent, n);
  return log(fabs(mantissa)) + (double)exponent * M_LN2;
}

/* A cheap strict power-of-two envelope for the distinct hit-prime product.
 * Put S=sqrt(2*kN), T=floor(S/(d*M)), h=q+2*(d-1), and let F be the
 * chooser's maximum multiplicative factor. Then T/F <= A <= F*T and
 * |B| <= h*A/2. For T>=1 and M>=h, positive Q is below
 * S*F*(M+5*h/(4*d)); negative |Q| is below S*F*M since T>S/(2*d*M).
 * Bit lengths bound this without GMP temporaries or logarithms. In d=2
 * mode only the odd product is sieved,
 * and Q is divisible by four.  Keep the preconditions of the exact proof.
 */
static uint32_t siqs_sieve_score_envelope_bits(const siqs_ctx_t *ctx) {
  uint32_t bits, mbits = 0, m = ctx->params.half_interval;
  uint32_t coefficient_bits = 0, h, factor;
  uint64_t coefficient;
  factor = siqs_A_maximum_factor(ctx, ctx->params.q_count);
  if (factor == 0 || m > SIQS_HALF_INTERVAL_MAX ||
      (ctx->params.poly_d != 1 && ctx->params.poly_d != 2) ||
      (ctx->params.poly_d == 2 && mpz_fdiv_ui(ctx->kn, 8) != 1) ||
      mpz_sgn(ctx->kn) <= 0 || mpz_perfect_square_p(ctx->kn))
    return 0;
  h = ctx->params.q_count + 2U * (ctx->params.poly_d - 1U);
  if (m < h) return 0;
  bits = (uint32_t)mpz_sizeinbase(ctx->kn, 2);
  while (m != 0) { mbits++; m >>= 1; }
  /* S>=2^(mbits+1)>d*M implies T>=1, including the rounded target. */
  if (bits < 2U * mbits + 2U)
    return 0;
  coefficient = factor * (uint64_t)ctx->params.half_interval
              + (5U * factor * h + 4U * ctx->params.poly_d - 1U)
                / (4U * ctx->params.poly_d);
  while (coefficient != 0) { coefficient_bits++; coefficient >>= 1; }
  return (bits + 2U) / 2U + coefficient_bits
       - (ctx->params.poly_d == 2 ? 2U : 0U);
}

/* First index after an equal-weight run.  Only use with the monotone
 * weights generated by siqs_set_log_weights, never arbitrary test weights. */
static uint32_t siqs_next_sieve_weight(const siqs_ctx_t *ctx, uint32_t i) {
  uint32_t weight = ctx->fb[i].logp, lo = i + 1U, hi = ctx->params.fb_size;
  if (weight == ctx->fb[hi - 1U].logp)
    return hi;
  while (lo < hi) {
    uint32_t mid = lo + (hi - lo) / 2U;
    if (ctx->fb[mid].logp <= weight) lo = mid + 1U;
    else hi = mid;
  }
  return lo;
}

static void siqs_set_log_weights_min(siqs_ctx_t *ctx, double minimum_log_q) {
  uint32_t i;
  uint32_t envelope_bits = siqs_sieve_score_envelope_bits(ctx);
  uint32_t ratio_weight = 0, ratio_bits = 1;
  double expected_initial;
  double log_q = 0.5 * siqs_log_mpz(ctx->kn)
               + log((double)ctx->params.half_interval)
               + 0.5 * M_LN2;
  double denom, scale;
  uint32_t free_units = ctx->params.sieve_free_units;
  if (log_q < minimum_log_q) log_q = minimum_log_q;
  denom = log_q - log(ctx->params.sieve_hit_bound);
  if (denom < 8.0)
    denom = 8.0;
  /* The fixed free units are added back in the initializer, so this leaves
   * the real-log threshold unchanged while allowing for weight rounding.
   * The score certificate, not this reserve, controls byte overflow. */
  scale = (SIQS_SIEVE_SCORE_TOP - (double)free_units) / denom;
  ctx->params.log_scale = scale;

  /* Dense progressions for the smallest primes dominate sieve traffic.  Use
   * their expected log contribution as the byte initializer, start at about
   * cbrt(FB), and replace that estimate with exact division in the candidate
   * postfilter. */
  ctx->params.sieve_start = (uint32_t)siqs_icbrt_u64(ctx->params.fb_size);
  if (ctx->params.sieve_start < 1)
    ctx->params.sieve_start = 1;
  if (ctx->params.sieve_start_index_exponent > 0.0) {
    double estimate = pow(
        (double)ctx->params.fb_size,
        ctx->params.sieve_start_index_exponent);
    uint32_t index;
    if (!(estimate >= 0.0 && estimate < (double)ctx->params.fb_size))
      croak("SIQS: first-sieved-prime index exceeds the factor base");
    index = (uint32_t)estimate;
    if (index > ctx->params.sieve_start)
      ctx->params.sieve_start = index;
  }
  /* A per-band prime-value floor can omit more dense progressions than the
   * index estimate alone. It only raises the cutoff; larger natural index
   * cutoffs remain in effect. */
  if (ctx->params.sieve_start_prime_floor != 0) {
    while (ctx->params.sieve_start < ctx->params.fb_size &&
           ctx->fb[ctx->params.sieve_start].p <
               ctx->params.sieve_start_prime_floor)
      ctx->params.sieve_start++;
    if (ctx->params.sieve_start >= ctx->params.fb_size)
      croak("SIQS: first-sieved-prime floor exceeds the factor base");
  }
  /* Limit valid tuning requests to the postfilter's capacity before
   * computing the initializer. Sieve any remaining primes normally. */
  if (ctx->params.sieve_start > SIQS_POSTFILTER_MAX_SMALL)
    ctx->params.sieve_start = SIQS_POSTFILTER_MAX_SMALL;
  for (i = 0; i < ctx->params.fb_size; i++) {
    uint32_t weight = (uint32_t)(log((double)ctx->fb[i].p) * scale + 0.5);
    if (weight == 0) weight = 1;
    if (weight >= SIQS_SIEVE_SCORE_TOP) weight = SIQS_SIEVE_SCORE_TOP - 1U;
    ctx->fb[i].logp = (uint8_t)weight;
#ifdef SIQS_DEBUG
    if (i != 0 && weight < ctx->fb[i - 1U].logp)
      croak("SIQS: log weights are not monotone");
#endif
  }
  if (envelope_bits) {
    /* Rounded log weights are nondecreasing.  Only the first prime of each
     * weight can maximize weight/log2(p^2); find the next weight by binary
     * search so this proof adds no work to the per-prime weight loop. */
    i = ctx->params.sieve_start;
    while (i < ctx->params.fb_size) {
      uint32_t weight = ctx->fb[i].logp;
      uint64_t square = (uint64_t)ctx->fb[i].p * ctx->fb[i].p;
      uint32_t power = 0;
      while (square >>= 1) power++;
      /* Primes increase within each equal-weight run.  At its first prime,
       * 2^power <= p^2 proves weight <= ratio*log2(p^2) for the whole run.
       * Use actual rounded weights, not a floating-point rounding model. */
      if (weight * ratio_bits > ratio_weight * power) {
        ratio_weight = weight;
        ratio_bits = power;
      }
      i = siqs_next_sieve_weight(ctx, i);
    }
  }
  ctx->params.sieve_score_bound = 0;
  if (ratio_weight != 0) {
    /* Product < 2^envelope_bits, so score < 2*bits*ratio. */
    uint32_t bound = (2U * envelope_bits * ratio_weight - 1U) / ratio_bits;
    if (bound > SIQS_SIEVE_SCORE_MAX)
      bound = SIQS_SIEVE_SCORE_MAX + 1U;
    ctx->params.sieve_score_bound = (uint16_t)bound;
  }
  /* Match the family's accumulation order exactly. Each actual root count
   * is no larger than this one; monotone floating arithmetic then preserves
   * the upper bound even when rounding lands at a half-integer. */
  expected_initial = (double)free_units;
  if (ctx->params.poly_d == 2) expected_initial += ctx->fb[0].logp;
  for (i = 0; i < ctx->params.sieve_start; i++) {
    /* The d=2 normalized polynomial vanishes in both residue classes mod 2;
     * d=1 and odd primes dividing kN have one root.  Other factor-base primes
     * have two distinct roots before a family possibly puts one in A. */
    uint32_t roots = i == 0 ? ctx->params.poly_d
                  : ctx->fb[i].sqrt_kn == 0 ? 1U : 2U;
    expected_initial += roots * (double)ctx->fb[i].logp / ctx->fb[i].p;
  }
  i = (uint32_t)(expected_initial + 0.5);
  if (i >= SIQS_SIEVE_SCORE_TOP)
    i = SIQS_SIEVE_SCORE_TOP - 1U;
  ctx->params.sieve_initial = (uint8_t)i;
  ctx->active_sieve_initial = ctx->params.sieve_initial;
}

static void siqs_set_log_weights(siqs_ctx_t *ctx) {
  siqs_set_log_weights_min(ctx, 0.0);
}

static void siqs_q1_sieve_norm(mpz_ptr upper, const siqs_ctx_t *ctx,
                              const siqs_poly_t *poly) {
  mpz_t twice_b, value;
  long endpoint, vertex;
  mpz_inits(twice_b, value, NULL);
  mpz_mul_2exp(twice_b, poly->B, 1);
  /* q1 constructs 0 <= B < 3*d*A/4.  Thus the closest integer to
   * -B/(d*A) is 0 or -1, and the farthest endpoint is on the other side.
   * Checking those two points gives the exact integer-interval norm. */
  if (mpz_cmp(twice_b, poly->DA) <= 0) {
    endpoint = -(long)ctx->params.half_interval;
    vertex = 0;
  } else {
    endpoint = (long)ctx->params.half_interval - 1;
    vertex = -1;
  }
  mpz_mul_si(upper, poly->DA, endpoint);
  mpz_add(upper, upper, twice_b);
  mpz_mul_si(upper, upper, endpoint);
  mpz_add(upper, upper, poly->C);
  mpz_abs(upper, upper);
  mpz_mul_si(value, poly->DA, vertex);
  mpz_add(value, value, twice_b);
  mpz_mul_si(value, value, vertex);
  mpz_add(value, value, poly->C);
  mpz_abs(value, value);
  if (mpz_cmp(value, upper) > 0) mpz_set(upper, value);
  mpz_clears(twice_b, value, NULL);
}

/* q1 accepts its nearest eligible primes without an A tolerance.  Account
 * for the actual polynomial size before setting its byte-score mode.
 * This path is serial and each q1 family has only one B polynomial. */
static void siqs_set_q1_sieve_scores(siqs_ctx_t *ctx,
                                    const siqs_poly_t *poly) {
  mpz_t upper;
  uint32_t i, ratio_weight = 0, ratio_bits = 1, norm_bits, initial;
  uint64_t bound;
  /* A failed proof must not retain a previous family's fast mode/bound. */
  ctx->params.sieve_raw_scores = ctx->params.sieve_saturating = 1;
  ctx->params.sieve_score_bound = 0;
  if (ctx->params.q_count != 1 || poly->q_count != 1 ||
      ctx->shared_fb_tables || ctx->params.half_interval == 0 ||
      mpz_sgn(poly->DA) <= 0 || mpz_sgn(poly->B) < 0 ||
      mpz_cmp(poly->B, poly->DA) >= 0 ||
      mpz_sgn(ctx->kn) <= 0 || mpz_perfect_square_p(ctx->kn) ||
      ctx->params.sieve_start < 1 || ctx->fb[0].p != 2 ||
      (ctx->params.poly_d != 1 && ctx->params.poly_d != 2) ||
      (ctx->params.poly_d == 2 && mpz_fdiv_ui(ctx->kn, 8) != 1))
    return;
  mpz_init(upper);
  siqs_q1_sieve_norm(upper, ctx, poly);
  if (mpz_sgn(upper) <= 0) {
    mpz_clear(upper);
    return;
  }
  /* Use raw Q for the scale: the family initializer already accounts for
   * guaranteed powers of two. Rebuild from logs, never from rounded weights. */
  siqs_set_log_weights_min(ctx, siqs_log_mpz(upper));
  for (i = 0; i < ctx->params.fb_size; i++)
    ctx->sieve_logp[i] = ctx->fb[i].logp;
  siqs_set_family_sieve_initial(ctx);
  /* For d=2, Q is divisible by four and the sieve hits only odd primes. */
  if (ctx->params.poly_d == 2) mpz_fdiv_q_2exp(upper, upper, 2);
  norm_bits = (uint32_t)mpz_sizeinbase(upper, 2);
  for (i = ctx->params.sieve_start; i < ctx->params.fb_size; i++) {
    uint32_t weight = ctx->fb[i].logp, bits = 0;
    uint64_t square = (uint64_t)ctx->fb[i].p * ctx->fb[i].p;
    while (square >>= 1) bits++;
    if (weight * ratio_bits > ratio_weight * bits) {
      ratio_weight = weight;
      ratio_bits = bits;
    }
  }
  /* Nonzero |Q| bounds the product of distinct hit primes by U<2^bits.
   * Actual rounded weights satisfy w/log2(p^2)<=ratio, hence the strict
   * raw-score bound S<2*bits*ratio. No score-knapsack calculation is needed. */
  if (ratio_weight != 0) {
    bound = (2ULL * norm_bits * ratio_weight - 1U) / ratio_bits;
    initial = (uint32_t)ctx->active_sieve_initial + ctx->params.stage1_bias;
    ctx->params.sieve_score_bound = bound > SIQS_SIEVE_SCORE_MAX
        ? SIQS_SIEVE_SCORE_MAX + 1U : (uint16_t)bound;
    ctx->params.sieve_raw_scores = bound + initial > SIQS_SIEVE_SCORE_MAX;
    ctx->params.sieve_saturating = bound > SIQS_SIEVE_SCORE_MAX;
  }
  mpz_clear(upper);
}

/* Generate both arithmetic variants from one kernel body.  Dispatch is
 * outside the prime-hit loops, not a conditional in every addition. */
#include "siqs_sieve_kernel_inc.c"
#define SIQS_SATURATING_KERNEL
#include "siqs_sieve_kernel_inc.c"
#undef SIQS_SATURATING_KERNEL

#if SIQS_ONE_HIT_WINDOWS
static INLINE uint32_t siqs_window_add(uint32_t r, uint32_t c, uint32_t p) {
  uint32_t t = r + c;
  return t >= p ? t - p : t;
}

static INLINE uint32_t *siqs_window_reserve(siqs_window_hits_t *list, size_t extra) {
  if (list->capacity - list->size < extra) {
    size_t capacity = list->capacity ? list->capacity * 2U : 4096U;
    if (capacity - list->size < extra)
      capacity = list->size + extra;
    list->hits = siqs_realloc(list->hits,
                              siqs_array_size(capacity, sizeof(*list->hits)));
    list->capacity = capacity;
  }
  return list->hits + list->size;
}

static INLINE uint32_t *siqs_window_append(uint32_t *out, uint32_t position,
                                          uint32_t length, uint8_t weight) {
  /* A miss leaves the cursor in place for the next hit to overwrite. */
  *out = (position << 8U) | weight;
  return out + (position < length);
}

/* Derive eight roots from the anchor and emit each with its bit-3 counterpart. */
static INLINE void siqs_window_emit_prime(uint32_t *out[SIQS_WINDOW_STATES],
    uint32_t length, uint32_t p, uint32_t anchor, uint32_t wrap,
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint8_t weight) {
  uint32_t gap = p - wrap;
  uint32_t r1 = siqs_window_add(anchor, c0, p), r2 = siqs_window_add(anchor, c1, p);
  uint32_t roots[8] = {anchor, r1, r2, siqs_window_add(r1, c1, p)};
  for (unsigned g = 0; g < 4U; ++g)
    roots[4U + g] = siqs_window_add(roots[g], c2, p);
  for (unsigned g = 0; g < 8U; ++g) {
    uint32_t low = roots[g], high = siqs_window_add(low, c3, p);
    uint32_t low_wrap = low - wrap, high_wrap = high - wrap;
    out[g] = siqs_window_append(out[g], low < low_wrap ? low : low_wrap, length, weight);
    out[g + 8U] = siqs_window_append(out[g + 8U],
        high < high_wrap ? high : high_wrap, length, weight);
    if (gap < length) {
      out[g] = siqs_window_append(out[g], low + gap, length, weight);
      out[g + 8U] = siqs_window_append(out[g + 8U], high + gap, length, weight);
    }
  }
}

static NOINLINE void siqs_build_window_hits(siqs_ctx_t *ctx) {
  siqs_root_window_t *window = &ctx->root_window;
  const uint32_t *RESTRICT primes = ctx->prime;
  const uint32_t *RESTRICT root1 = ctx->root1, *RESTRICT root2 = ctx->root2;
  uint32_t end = ctx->params.fb_size, length = ctx->sieve_length;
  const uint32_t *RESTRICT c0 = window->corrections, *RESTRICT c1 = c0 + end;
  const uint32_t *RESTRICT c2 = c1 + end;
  const uint32_t *RESTRICT c3 = c2 + end;
  uint32_t i = window->first;
  for (unsigned g = 0; g < SIQS_WINDOW_STATES; ++g)
    window->lists[g].size = 0;
  while (i < end) {
    uint32_t stop = end - i > 1024U ? i + 1024U : end;
    uint8_t run_weight = ctx->sieve_logp[i];
    uint32_t run_end = ctx->sieve_weight_end ? ctx->sieve_weight_end[run_weight] : 0U;
    int uniform = run_end > i && run_end <= end;
    if (uniform && run_end < stop)
      stop = run_end;
    uint32_t *out[SIQS_WINDOW_STATES];
    for (unsigned g = 0; g < SIQS_WINDOW_STATES; ++g)
      out[g] = siqs_window_reserve(&window->lists[g], 2U * (stop - i));
    if (uniform) {
      for (; i < stop; ++i)
        siqs_window_emit_prime(out, length, primes[i], root1[i], root2[i],
                               c0[i], c1[i], c2[i], c3[i], run_weight);
    } else {
      for (; i < stop; ++i)
        siqs_window_emit_prime(out, length, primes[i], root1[i], root2[i],
                               c0[i], c1[i], c2[i], c3[i], ctx->sieve_logp[i]);
    }
    for (unsigned g = 0; g < SIQS_WINDOW_STATES; ++g)
      window->lists[g].size = (size_t)(out[g] - window->lists[g].hits);
  }
  window->valid = 1;
}

static NOINLINE void siqs_apply_window_hits(siqs_ctx_t *ctx) {
  const siqs_root_window_t *window = &ctx->root_window;
  const siqs_window_hits_t *list = &window->lists[window->low_gray];
  uint8_t *RESTRICT sieve = ctx->sieve;
  const uint32_t *RESTRICT hits = list->hits;
  size_t count = list->size;
  if (ctx->params.sieve_saturating) {
    for (size_t i = 0; i < count; ++i) {
      uint32_t hit = hits[i];
      siqs_sieve_add_sat(sieve + (hit >> 8U), (uint8_t)hit);
    }
  } else {
    for (size_t i = 0; i < count; ++i) {
      uint32_t hit = hits[i];
      siqs_sieve_add(sieve + (hit >> 8U), (uint8_t)hit);
    }
  }
}
#endif

/* Bound |Q| for every A allowed by the q>=2 chooser contract. Write K=kN,
 * D=d*A and h=q+2*(d-1). Each CRT term H_i is below A/2; Gray changes only
 * its sign, and d=2 may add A for parity. Thus |2*B| <= h*A throughout a
 * family. Positive Q is bounded by
 *
 *   A*(d*M+h/2)^2/d - K/(d*A),
 *
 * which increases with A. Negative |Q| is at most K/(d*A), decreasing
 * with A. Evaluate those at the chooser's largest/smallest accepted A.
 * Keep the half-integral B bound exact until the final division. For d=2,
 * every polynomial value is divisible by four and only odd primes are
 * sieved, so bound their product by |Q|/4. q1 is proved per actual family. */
static int siqs_sieve_score_norm(mpz_ptr upper, const siqs_ctx_t *ctx) {
  uint32_t q = ctx->params.q_count;
  uint32_t factor = siqs_A_maximum_factor(ctx, q);
  mpz_t target, amin, amax, dmax, t;
  if (factor == 0 || ctx->params.half_interval == 0 ||
      ctx->params.half_interval > SIQS_HALF_INTERVAL_MAX ||
      (ctx->params.poly_d != 1 && ctx->params.poly_d != 2) ||
      (ctx->params.poly_d == 2 && mpz_fdiv_ui(ctx->kn, 8) != 1) ||
      mpz_sgn(ctx->kn) <= 0 || mpz_perfect_square_p(ctx->kn))
    return 0;
  mpz_inits(target, amin, amax, dmax, t, NULL);
  mpz_mul_ui(target, ctx->kn, 2);
  mpz_sqrt(target, target);
  mpz_fdiv_q_ui(target, target, ctx->params.half_interval);
  mpz_fdiv_q_ui(target, target, ctx->params.poly_d);
  mpz_cdiv_q_ui(amin, target, factor);
  if (mpz_sgn(amin) == 0) {
    mpz_clears(target, amin, amax, dmax, t, NULL);
    return 0;
  }
  mpz_mul_ui(amax, target, factor);
  mpz_mul_ui(dmax, amax, ctx->params.poly_d);
  mpz_mul_ui(upper, dmax, ctx->params.half_interval);
  mpz_mul_2exp(upper, upper, 1);
  mpz_mul_ui(t, amax, q + 2U * (ctx->params.poly_d - 1U));
  mpz_add(upper, upper, t);
  mpz_mul(upper, upper, upper);
  mpz_mul_2exp(t, ctx->kn, 2);
  mpz_sub(upper, upper, t);
  mpz_mul_2exp(t, dmax, 2);
  mpz_cdiv_q(upper, upper, t);
  mpz_mul_ui(amin, amin, ctx->params.poly_d);
  mpz_fdiv_q(t, ctx->kn, amin);
  if (mpz_cmp(t, upper) > 0) mpz_set(upper, t);
  if (ctx->params.poly_d == 2) mpz_fdiv_q_2exp(upper, upper, 2);
  mpz_clears(target, amin, amax, dmax, t, NULL);
  return mpz_sgn(upper) > 0;
}

/* Bound the raw sum of integer prime weights over every accepted family.
 * For nonzero Q, each distinct hit prime divides |Q|.  DP[s] is the least
 * product reaching score s, capped at SIQS_SIEVE_SCORE_MAX+1.
 * All product comparisons are exact.
 * The norm covers all q>=2 chooser guards, including their widened tails.
 * Equal roots add once, including primes in A.  With d=2, Q is divisible
 * by four and prime 2 is omitted, so bound only its odd hit-prime product.
 * False means uncertified, not that overflow has been observed.  Changes
 * to the A acceptance window or B construction must update this proof. */
static int siqs_certify_sieve_scores(const siqs_ctx_t *ctx,
                                     uint32_t *maximum_score) {
  enum { limit = SIQS_SIEVE_SCORE_MAX + 1U };
  mpz_t upper, t, dp[limit + 1];
  uint8_t valid[limit + 1] = {0};
  uint16_t kept[SIQS_SIEVE_SCORE_TOP] = {0};
  uint32_t i, maximum = 0;
  int s;

  *maximum_score = limit;
  if (ctx->params.sieve_start < 1 ||
      ctx->params.sieve_start >= ctx->params.fb_size ||
      ctx->fb == NULL || ctx->fb[0].p != 2)
    return 0;
  mpz_inits(upper, t, NULL);
  if (!siqs_sieve_score_norm(upper, ctx)) {
    mpz_clears(upper, t, NULL);
    return 0;
  }

  mpz_init_set_ui(dp[0], 1);
  valid[0] = 1;
  for (i = ctx->params.sieve_start; i < ctx->params.fb_size; i++) {
    uint32_t w = ctx->fb[i].logp;
#ifdef SIQS_DEBUG
    if (w == 0 || w >= SIQS_SIEVE_SCORE_TOP)
      croak("SIQS: invalid sieve weight during certification");
#endif
    /* Prime values increase. Beyond ceil(limit/w), same-weight primes
     * cannot improve a minimum-product witness for capped score limit. */
    if (kept[w] >= (limit + w - 1U) / w) {
      /* A cached bound means these are the generated, monotone weights.
       * Skip the rest of this run rather than visiting the whole FB. */
      if (ctx->params.sieve_score_bound != 0)
        i = siqs_next_sieve_weight(ctx, i) - 1U;
      continue;
    }
    kept[w]++;
    /* Descending states use each prime once.  Products above the envelope
     * can never become feasible by multiplying in more primes, so retain
     * only feasible states and initialize their GMP storage on demand. */
    for (s = (int)maximum; s >= 0; s--) {
      uint32_t next;
      if (!valid[s])
        continue;
      next = (uint32_t)s + w;
      mpz_mul_ui(t, dp[s], ctx->fb[i].p);
      if (next < limit && valid[next]) {
        if (mpz_cmp(t, dp[next]) < 0)
          mpz_set(dp[next], t);
      } else if (mpz_cmp(t, upper) <= 0) {
        if (next >= limit) {
          maximum = limit;
          goto done;
        }
        mpz_init_set(dp[next], t);
        valid[next] = 1;
        if (next > maximum)
          maximum = next;
      }
    }
  }
done:
  *maximum_score = maximum;
  for (i = 0; i <= maximum; i++)
    if (valid[i]) mpz_clear(dp[i]);
  mpz_clears(upper, t, NULL);
  return maximum < limit;
}

/* Let S be the raw hit-weight sum, J the family initializer (omitted-prime
 * estimate plus free units), and b the stage-1 bias. TOP/MAX are the score
 * high bit and largest representable value:
 *
 *   raw  saturating   stored byte       stage-1 candidate test
 *    0       0        S + J + b         high bit set
 *    1       0        S                 S >= TOP - J - b
 *    1       1        min(S, MAX)       same adjusted threshold
 *
 * Candidate insertion removes b only in biased mode. The fine filter then
 * removes J and accounts for omitted primes by exact division. Raw scores
 * need neither subtraction. A clamped MAX score bypasses fine rejection
 * and goes to exact resieving/evaluation: it is only a lower bound on S.
 *
 * The cheap bound is recorded with the log weights; only inconclusive
 * contexts need the exact certificate. Both are outside prime-hit loops.
 * The setup initializer bounds family J because selecting primes into A
 * can only reduce their omitted-root contribution. */
static void siqs_select_sieve_score_mode(siqs_ctx_t *ctx) {
  uint32_t bound, initial;
  int certified;
  ctx->params.sieve_raw_scores = ctx->params.sieve_saturating = 0;
  /* q1 has no A tolerance. Its actual-family proof runs after B is known. */
  if (ctx->params.q_count == 1) {
    ctx->params.sieve_raw_scores = ctx->params.sieve_saturating = 1;
    return;
  }
  initial = (uint32_t)ctx->params.sieve_initial + ctx->params.stage1_bias;
  if (ctx->params.sieve_score_bound != 0 &&
      ctx->params.sieve_score_bound + initial <= SIQS_SIEVE_SCORE_MAX)
    return;
  certified = siqs_certify_sieve_scores(ctx, &bound);
  if (certified && bound + initial <= SIQS_SIEVE_SCORE_MAX)
    return;
  ctx->params.sieve_raw_scores = 1;
  ctx->params.sieve_saturating = !certified;
}

static uint8_t siqs_physical_sieve_initial(const siqs_ctx_t *ctx) {
  uint32_t initial = (uint32_t)ctx->active_sieve_initial
                   + ctx->params.stage1_bias;
  if (initial > UINT8_MAX)
    croak("SIQS: stage-1 sieve initializer is out of range");
  return (uint8_t)initial;
}

/* Raw-score mode starts at zero; biased mode includes the family estimate
 * and the stage-1 candidate bias in every logical sieve byte. */
static uint8_t siqs_sieve_byte_initial(const siqs_ctx_t *ctx) {
  return ctx->params.sieve_raw_scores ? 0 : siqs_physical_sieve_initial(ctx);
}

static int siqs_selective_block_band(const siqs_ctx_t *ctx) {
  if (ctx->params.max_large_primes == 1)
    return ctx->params.bits >= 198 && ctx->params.bits <= 245 &&
           ctx->nthreads > 1 && ctx->sieve_length >= SIQS_SELECTIVE_1LP_MIN_LENGTH;
  return ctx->params.max_large_primes == 2 &&
         ctx->params.bits >= 246 && ctx->params.bits <= 360;
}

static void siqs_block_workspace_allocate(siqs_ctx_t *ctx) {
  size_t first = ctx->params.sieve_start, end = first, i;
  uint32_t maximum = SIQS_SIEVE_BLOCK_SIZE, blocks, prime_limit;
  int selective = siqs_selective_block_band(ctx);
  uint32_t minimum = selective ? SIQS_SELECTIVE_BLOCK_MIN_LENGTH
                               : SIQS_SIEVE_BLOCK_MIN_LENGTH;
  if (maximum == 0 || ctx->sieve_length <= maximum || ctx->sieve_length < minimum)
    return;
  blocks = (ctx->sieve_length - 1U) / maximum + 1U;
  /* Two large blocks lost to three smaller ones on both M5 and Axion. */
  if (selective && blocks == 2U &&
      ctx->sieve_length > 2U * SIQS_SELECTIVE_BLOCK_LIMIT)
    blocks = 3U;
  /* Nearly equal blocks bounded by the requested maximum.  Only the final
   * block can be shorter, by fewer than 'blocks' bytes. */
  ctx->block_length = ctx->sieve_length / blocks
                   + (ctx->sieve_length % blocks != 0);
  /* On small blocks, leave primes with fewer than eight periods for
   * the full-interval pass. Larger blocks benefit from the full prefix. */
  prime_limit = ctx->block_length;
  if (selective && prime_limit <= SIQS_SELECTIVE_BLOCK_LIMIT &&
      prime_limit > ctx->sieve_length / 8U)
    prime_limit = ctx->sieve_length / 8U;
  while (end < ctx->params.fb_size && ctx->prime[end] <= prime_limit)
    end++;
  ctx->block_prime_count = (uint32_t)(end - first);
  if (ctx->block_prime_count == 0)
    return;
  ctx->block_root1 = (uint32_t *)siqs_malloc(
      siqs_array_size(ctx->block_prime_count, sizeof(uint32_t)));
  ctx->block_root2 = (uint32_t *)siqs_malloc(
      siqs_array_size(ctx->block_prime_count, sizeof(uint32_t)));
  ctx->block_step = (uint32_t *)siqs_malloc(
      siqs_array_size(ctx->block_prime_count, sizeof(uint32_t)));
  for (i = 0; i < ctx->block_prime_count; i++)
    ctx->block_step[i] = ctx->block_length % ctx->prime[first + i];
}

/* Advance a block without per-prime division.  Roots remain canonical and
 * sorted so the existing alternating-gap kernels can be reused unchanged.
 * Scratch roots never replace the polynomial/resieve's original roots. */
static void siqs_advance_block_roots(
    uint32_t *RESTRICT root1, uint32_t *RESTRICT root2,
    const uint32_t *RESTRICT prime, const uint32_t *RESTRICT step,
    size_t count) {
  size_t i;
  for (i = 0; i < count; i++) {
    uint32_t p = prime[i], delta = step[i];
    uint32_t a = root1[i], b = root2[i];
    a = a >= delta ? a - delta : a + p - delta;
    b = b >= delta ? b - delta : b + p - delta;
    root1[i] = a < b ? a : b;
    root2[i] = a < b ? b : a;
  }
}

/* Keep block management out of the standard sieve dispatch. Specialize
 * the bounded-tail flag to preserve the stock blocked path. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
static INLINE void siqs_run_blocked_sieve_impl(siqs_ctx_t *ctx, uint32_t prime_end,
                                               int bounded_tail) {
#if !SIQS_ONE_HIT_WINDOWS
  (void)bounded_tail;
#endif
  size_t first = ctx->params.sieve_start, count = ctx->block_prime_count;
  uint32_t offset = 0;
  uint8_t initial = siqs_sieve_byte_initial(ctx);
  memcpy(ctx->block_root1, ctx->root1 + first, count * sizeof(uint32_t));
  memcpy(ctx->block_root2, ctx->root2 + first, count * sizeof(uint32_t));
  while (offset < ctx->sieve_length) {
    uint32_t length = ctx->sieve_length - offset;
    if (length > ctx->block_length)
      length = ctx->block_length;
    memset(ctx->sieve + offset, initial, length);
    if (ctx->params.sieve_saturating)
      siqs_run_sieve_kernel_sat(ctx->sieve + offset, length, ctx->prime + first,
                          ctx->block_root1, ctx->block_root2,
                          ctx->sieve_logp + first, 0, count,
                          ctx->last_single_root_prime, NULL);
    else
      siqs_run_sieve_kernel(ctx->sieve + offset, length, ctx->prime + first,
                          ctx->block_root1, ctx->block_root2,
                          ctx->sieve_logp + first, 0, count,
                          ctx->last_single_root_prime, NULL);
    offset += length;
    if (offset < ctx->sieve_length)
      siqs_advance_block_roots(ctx->block_root1, ctx->block_root2,
                               ctx->prime + first, ctx->block_step, count);
  }
  /* Kernels may place padded stores forward of a block.  Every following
   * block is initialized before use, erasing those stores.  With p <= block
   * size, all stores fit the existing 2*sieve_length allocation, including
   * the final partial block and localized one-hit padding stripe.
   * Sparse primes contribute only after all dense blocks are complete, so
   * no genuine sparse contribution is subsequently erased. */
  size_t sparse_first = first + count;
  if (ctx->params.sieve_saturating) {
#if SIQS_ONE_HIT_WINDOWS
    if (bounded_tail)
      sparse_first = siqs_sieve_sparse_bounded_sat(
          ctx->sieve, ctx->sieve_length, ctx->prime, ctx->root1, ctx->root2,
          ctx->sieve_logp, sparse_first, prime_end, ctx->last_single_root_prime);
#endif
    siqs_run_sieve_kernel_sat(ctx->sieve, ctx->sieve_length, ctx->prime, ctx->root1,
                        ctx->root2, ctx->sieve_logp, sparse_first,
                        prime_end, ctx->last_single_root_prime,
                        ctx->sieve_weight_end);
  } else {
#if SIQS_ONE_HIT_WINDOWS
    if (bounded_tail)
      sparse_first = siqs_sieve_sparse_bounded(
          ctx->sieve, ctx->sieve_length, ctx->prime, ctx->root1, ctx->root2,
          ctx->sieve_logp, sparse_first, prime_end, ctx->last_single_root_prime);
#endif
    siqs_run_sieve_kernel(ctx->sieve, ctx->sieve_length, ctx->prime, ctx->root1,
                        ctx->root2, ctx->sieve_logp, sparse_first,
                        prime_end, ctx->last_single_root_prime,
                        ctx->sieve_weight_end);
  }
}

static NOINLINE void siqs_run_blocked_sieve(siqs_ctx_t *ctx, uint32_t prime_end) {
  siqs_run_blocked_sieve_impl(ctx, prime_end, 0);
}

#if SIQS_ONE_HIT_WINDOWS
static NOINLINE void siqs_run_blocked_sieve_q13(siqs_ctx_t *ctx, uint32_t prime_end) {
  siqs_run_blocked_sieve_impl(ctx, prime_end, 1);
}
#endif

static void siqs_run_sieve(siqs_ctx_t *ctx) {
  uint32_t prime_end = ctx->params.fb_size;
#if SIQS_ONE_HIT_WINDOWS
  if (ctx->root_window.first) {
    prime_end = ctx->root_window.first;
    if (!ctx->root_window.valid)
      siqs_build_window_hits(ctx);
    if (ctx->block_prime_count != 0) {
      siqs_run_blocked_sieve_q13(ctx, prime_end);
      siqs_apply_window_hits(ctx);
      return;
    }
  }
#endif
  if (ctx->block_prime_count != 0) {
    siqs_run_blocked_sieve(ctx, prime_end);
  } else {
    uint8_t *sieve = ctx->sieve;
    uint32_t length = ctx->sieve_length;
    memset(sieve, siqs_sieve_byte_initial(ctx), length);
    if (ctx->params.sieve_saturating)
      siqs_run_sieve_kernel_sat(sieve, length, ctx->prime, ctx->root1, ctx->root2,
                          ctx->sieve_logp, ctx->params.sieve_start,
                          prime_end, ctx->last_single_root_prime,
                          ctx->sieve_weight_end);
    else
      siqs_run_sieve_kernel(sieve, length, ctx->prime, ctx->root1, ctx->root2,
                          ctx->sieve_logp, ctx->params.sieve_start,
                          prime_end, ctx->last_single_root_prime,
                          ctx->sieve_weight_end);
  }
#if SIQS_ONE_HIT_WINDOWS
  if (ctx->root_window.first)
    siqs_apply_window_hits(ctx);
#endif
}

static void siqs_clear_candidate_map(siqs_ctx_t *ctx) {
#if SIQS_RESIDUAL_FIRST
  if (!ctx->residual_first)
#endif
  {
    uint32_t i;
    for (i = 0; i < ctx->candidate_count; i++) {
      uint32_t pos = (uint32_t)(ctx->candidates[i].x
                              + (int32_t)ctx->params.half_interval);
#ifdef SIQS_DEBUG
      if (pos >= ctx->sieve_length)
        croak("SIQS: candidate lies outside the sieve interval");
#endif
      ctx->candidate_at[pos] = 0;
      if (ctx->candidate_wide)
        ctx->candidate_at_wide[pos] = 0;
    }
  }
  ctx->candidate_wide = 0;
  ctx->candidate_count = 0;
  ctx->hit_count = 0;
}

static void siqs_add_candidate(siqs_ctx_t *ctx, uint32_t pos) {
  uint32_t physical_score = ctx->sieve[pos];
  uint32_t logical_score;
#ifdef SIQS_DEBUG
  if (ctx->candidate_count > ctx->candidate_alloc)
    croak("SIQS: candidate count exceeds capacity");
#endif
  if (ctx->params.sieve_raw_scores) {
    int threshold = SIQS_SIEVE_SCORE_TOP - (int)siqs_physical_sieve_initial(ctx);
    if (threshold > 0 && physical_score < (uint32_t)threshold)
      croak("SIQS: invalid raw stage-1 candidate score");
    logical_score = physical_score;
  } else {
    if (physical_score < 128U ||
        physical_score < ctx->params.stage1_bias)
      croak("SIQS: invalid stage-1 candidate score");
    logical_score = physical_score - ctx->params.stage1_bias;
  }
  if (ctx->candidate_count == ctx->candidate_alloc) {
    ctx->candidate_alloc = ctx->candidate_alloc
                         ? siqs_capacity_double(ctx->candidate_alloc) : 1024;
    ctx->candidates = (siqs_candidate_t *)siqs_realloc(
        ctx->candidates,
        siqs_array_size(ctx->candidate_alloc, sizeof(*ctx->candidates)));
  }
  ctx->candidates[ctx->candidate_count].x =
      (int32_t)pos - (int32_t)ctx->params.half_interval;
  ctx->candidates[ctx->candidate_count].first_hit = SIQS_NO_INDEX;
  ctx->candidates[ctx->candidate_count].sieve_score =
      (uint8_t)logical_score;
#if SIQS_RESIDUAL_FIRST
  if (!ctx->residual_first)
#endif
  {
    if (ctx->candidate_count == UINT16_MAX) {
      uint32_t i;
      if (ctx->candidate_at_wide == NULL)
        ctx->candidate_at_wide = (uint32_t *)siqs_calloc(
            ctx->sieve_length, sizeof(uint32_t));
      for (i = 0; i < ctx->candidate_count; i++) {
        uint32_t old_pos = (uint32_t)(ctx->candidates[i].x
                           + (int32_t)ctx->params.half_interval);
#ifdef SIQS_DEBUG
        if (old_pos >= ctx->sieve_length)
          croak("SIQS: candidate migration left the sieve interval");
#endif
        ctx->candidate_at_wide[old_pos] = i + 1;
      }
      ctx->candidate_wide = 1;
    }
    if (ctx->candidate_wide)
      ctx->candidate_at_wide[pos] = ctx->candidate_count + 1;
    else
      ctx->candidate_at[pos] = (uint16_t)(ctx->candidate_count + 1);
  }
  ctx->candidate_count++;
}

static INLINE uint64_t siqs_raw_candidate_word(uint64_t word, uint64_t delta) {
  return ((word + delta) | word) & UINT64_C(0x8080808080808080);
}

static NOINLINE void siqs_scan_raw_candidate_word(siqs_ctx_t *ctx,
                                                 uint32_t pos,
                                                 uint32_t threshold) {
  uint32_t b;
  for (b = 0; b < 8; b++)
    if (ctx->sieve[pos + b] >= threshold)
      siqs_add_candidate(ctx, pos + b);
}

static void siqs_find_raw_candidates(siqs_ctx_t *ctx) {
  const uint64_t *S = (const uint64_t *)ctx->sieve;
  uint32_t pos, bulk_length = ctx->sieve_length & ~31U;
  int threshold = SIQS_SIEVE_SCORE_TOP - (int)siqs_physical_sieve_initial(ctx);
  uint64_t delta;
  siqs_clear_candidate_map(ctx);
  if (threshold <= 0) {
    for (pos = 0; pos < ctx->sieve_length; pos++)
      siqs_add_candidate(ctx, pos);
  } else {
    delta = UINT64_C(0x0101010101010101) * (128U - (uint32_t)threshold);
    for (pos = 0; pos < bulk_length; pos += 32, S += 4) {
      uint64_t w0 = siqs_raw_candidate_word(S[0], delta);
      uint64_t w1 = siqs_raw_candidate_word(S[1], delta);
      uint64_t w2 = siqs_raw_candidate_word(S[2], delta);
      uint64_t w3 = siqs_raw_candidate_word(S[3], delta);
      if (!(w0 | w1 | w2 | w3)) continue;
      if (w0) siqs_scan_raw_candidate_word(ctx, pos, (uint32_t)threshold);
      if (w1) siqs_scan_raw_candidate_word(ctx, pos + 8U, (uint32_t)threshold);
      if (w2) siqs_scan_raw_candidate_word(ctx, pos + 16U, (uint32_t)threshold);
      if (w3) siqs_scan_raw_candidate_word(ctx, pos + 24U, (uint32_t)threshold);
    }
    for (; pos < ctx->sieve_length; pos++)
      if (ctx->sieve[pos] >= (uint32_t)threshold)
        siqs_add_candidate(ctx, pos);
  }
  ctx->total_candidates += ctx->candidate_count;
}

/* Enumerate candidates in byte order after the bulk scan finds a hit. */
static NOINLINE void siqs_scan_candidate_group(siqs_ctx_t *ctx,
                                               const uint64_t *words,
                                               uint32_t pos) {
  for (uint32_t i = 0; i < 16U; i++) {
    uint64_t mask = words[i] & UINT64_C(0x8080808080808080);
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    while (mask) {
      siqs_add_candidate(ctx, pos + 8U * i + (siqs_ctz64(mask) >> 3));
      mask &= mask - 1;
    }
#else
    if (mask) {
      uint32_t word_pos = pos + 8U * i;
      for (uint32_t b = 0; b < 8; b++)
        if (ctx->sieve[word_pos + b] & 0x80U)
          siqs_add_candidate(ctx, word_pos + b);
    }
#endif
  }
}

static void siqs_find_candidates(siqs_ctx_t *ctx) {
  if (ctx->params.sieve_raw_scores) {
    siqs_find_raw_candidates(ctx);
    return;
  }
  static const uint64_t high_bits = UINT64_C(0x8080808080808080);
  const uint64_t *S = (const uint64_t *)ctx->sieve;
  uint32_t pos, bulk_length = ctx->sieve_length & ~127U;
  siqs_clear_candidate_map(ctx);
  for (pos = 0; pos < bulk_length; pos += 128U, S += 16U) {
    uint64_t any = 0;
    for (uint32_t i = 0; i < 16U; i++)
      any |= S[i];
    if (any & high_bits)
      siqs_scan_candidate_group(ctx, S, pos);
  }
  for (; pos < ctx->sieve_length; pos++)
    if (ctx->sieve[pos] & 0x80U)
      siqs_add_candidate(ctx, pos);
  ctx->total_candidates += ctx->candidate_count;
}

static void siqs_add_hit(siqs_ctx_t *ctx, uint32_t candidate,
                         uint32_t fb_index) {
  siqs_candidate_t *c = &ctx->candidates[candidate];
#ifdef SIQS_DEBUG
  if (ctx->hit_count > ctx->hit_alloc)
    croak("SIQS: resieve hit count exceeds capacity");
#endif
  if (ctx->hit_count == ctx->hit_alloc) {
    ctx->hit_alloc = ctx->hit_alloc
                   ? siqs_capacity_double(ctx->hit_alloc) : 8192;
    ctx->hits = (siqs_hit_t *)siqs_realloc(
        ctx->hits, siqs_array_size(ctx->hit_alloc, sizeof(*ctx->hits)));
  }
  ctx->hits[ctx->hit_count].fb_index = fb_index;
  ctx->hits[ctx->hit_count].next = c->first_hit;
  c->first_hit = ctx->hit_count++;
}

static INLINE void siqs_resieve_one_root16(siqs_ctx_t *ctx,
                                           uint32_t fb_index,
                                           uint32_t root, uint32_t p) {
  uint32_t pos;
  for (pos = root; pos < ctx->sieve_length; pos += p) {
    uint16_t candidate = ctx->candidate_at[pos];
    if (candidate != 0) {
      siqs_add_hit(ctx, candidate - 1, fb_index);
    }
  }
}

static INLINE void siqs_resieve_one_root32(siqs_ctx_t *ctx,
                                           uint32_t fb_index,
                                           uint32_t root, uint32_t p) {
  uint32_t pos;
  for (pos = root; pos < ctx->sieve_length; pos += p) {
    uint32_t candidate = ctx->candidate_at_wide[pos];
    if (candidate != 0) {
      siqs_add_hit(ctx, candidate - 1, fb_index);
    }
  }
}

static INLINE uint32_t siqs_reduce_u32(uint32_t n, uint32_t p,
                                       uint32_t reciprocal) {
  uint32_t q = (uint32_t)(((uint64_t)n * reciprocal) >> 32);
  uint32_t r = n - q * p;
  return r >= p ? r - p : r;
}

static void siqs_filter_q(mpz_t q, const siqs_poly_t *poly,
                          const mpz_t twice_b, int32_t x) {
  /* q(x) = d*A*x^2 + 2*B*x + C.  Horner form avoids the square and exact
   * division used later when constructing the relation's square root. */
  mpz_mul_si(q, poly->DA, x);
  mpz_add(q, q, twice_b);
  mpz_mul_si(q, q, x);
  mpz_add(q, q, poly->C);
}

/* Factor-base primes fit unsigned long, so avoid constructing an mpz divisor
 * and entering the general mpz_remove machinery for every resieve hit.  The
 * 2-adic valuation has a direct bit operation; odd primes normally occur to
 * the first power.  Both callers exclude zero and already know from a root
 * hit that p divides the value, so only higher powers need a test. */
static INLINE mp_bitcnt_t siqs_remove_ui(mpz_t value, unsigned long p) {
  mp_bitcnt_t exponent = 0;
  if (p == 2) {
    exponent = mpz_scan1(value, 0);
    mpz_tdiv_q_2exp(value, value, exponent);
    return exponent;
  }
#ifdef SIQS_DEBUG
  if (!mpz_divisible_ui_p(value, p))
    croak("SIQS: prime-removal input is not divisible");
#endif
  mpz_divexact_ui(value, value, p);
  exponent = 1;
  while (mpz_divisible_ui_p(value, p)) {
    mpz_divexact_ui(value, value, p);
    exponent++;
  }
  return exponent;
}

/* Replace the family initializer's expected omitted-prime contribution with
 * exact trial division, including powers, and compare the predicted residual
 * directly with the accepted smooth-product bound. */
static void siqs_filter_candidates(siqs_ctx_t *ctx,
                                   const siqs_poly_t *poly) {
  uint32_t original_count = ctx->candidate_count;
  uint32_t read, out = 0;
  uint32_t small_hits[SIQS_POSTFILTER_MAX_SMALL];
#if SIQS_RESIDUAL_FIRST
  uint32_t small_exponents[SIQS_POSTFILTER_MAX_SMALL];
#endif
  /* Filtering and evaluation do not overlap, so reuse the evaluation GMP
   * workspace instead of allocating two temporaries for every polynomial. */
  mpz_ptr q = ctx->eval.q;
  mpz_ptr twice_b = ctx->eval.y;
  double log_smooth = log(ctx->params.max_large_primes == 3
      ? ctx->params.tlp_smooth_bound : (double)ctx->params.smooth_bound);
  double score_offset = ctx->params.sieve_raw_scores
                      ? 0.0 : (double)ctx->active_sieve_initial;

#ifdef SIQS_DEBUG
  if (ctx->params.sieve_start > SIQS_POSTFILTER_MAX_SMALL)
    croak("SIQS: too many omitted primes for the candidate postfilter");
  if (ctx->hit_count != 0)
    croak("SIQS: candidate postfilter started with resieve hits");
#endif
  mpz_mul_2exp(twice_b, poly->B, 1);

  for (read = 0; read < original_count; read++) {
    siqs_candidate_t candidate = ctx->candidates[read];
    uint32_t pos = (uint32_t)(candidate.x
                            + (int32_t)ctx->params.half_interval);
    uint32_t hit_count = 0, i;
    double fine_margin;
    int qsign, would_pass;

#ifdef SIQS_DEBUG
    if (pos >= ctx->sieve_length)
      croak("SIQS: postfilter candidate lies outside the sieve interval");
#endif
#if SIQS_RESIDUAL_FIRST
    if (!ctx->residual_first)
#endif
    {
      ctx->candidate_at[pos] = 0;
      if (ctx->candidate_wide)
        ctx->candidate_at_wide[pos] = 0;
    }

    siqs_filter_q(q, poly, twice_b, candidate.x);
    qsign = mpz_sgn(q);
    if (qsign == 0) {
      would_pass = 1;
    } else {
      mpz_abs(q, q);
      for (i = 0; i < ctx->params.sieve_start; i++) {
        uint32_t p = ctx->prime[i];
        uint32_t rem = siqs_reduce_u32(pos, p,
                                      ctx->fb_reciprocal[i]);
        if (rem == ctx->root1[i] || rem == ctx->root2[i]) {
          mp_bitcnt_t exponent;
          exponent = siqs_remove_ui(q, p);
          if (exponent == 0)
            croak("SIQS: postfilter root is not a polynomial factor");
#if SIQS_RESIDUAL_FIRST
          small_exponents[hit_count] = (uint32_t)exponent;
#endif
          small_hits[hit_count++] = i;
        }
      }
      fine_margin = (double)candidate.sieve_score
                  - score_offset
                  - ctx->params.log_scale *
                    (siqs_log_mpz(q) - log_smooth);
      /* A saturated score is only a lower bound.  Keep it for exact
       * resieving/evaluation, including the omitted-prime hits above. */
      would_pass = fine_margin >= 0.0 ||
          (ctx->params.sieve_saturating &&
           candidate.sieve_score == SIQS_SIEVE_SCORE_MAX);
    }

    if (would_pass) {
      ctx->candidates[out] = candidate;
      ctx->candidates[out].first_hit = SIQS_NO_INDEX;
#if SIQS_RESIDUAL_FIRST
      if (ctx->residual_first) {
        siqs_rf_capture(ctx, poly, candidate.x, q, qsign < 0,
                        small_hits, small_exponents, hit_count);
        if (ctx->factor_found) {
          ctx->candidate_count = out + 1U;
          return;
        }
      } else
#endif
      {
        if (ctx->candidate_wide)
          ctx->candidate_at_wide[pos] = out + 1;
        else
          ctx->candidate_at[pos] = (uint16_t)(out + 1);
        for (i = 0; i < hit_count; i++)
          siqs_add_hit(ctx, out, small_hits[i]);
      }
      out++;
    }
  }
  ctx->candidate_count = out;
}

/* Select a direct-test prefix and rewalk the remaining root progressions.
 * Sparse lists use direct tests throughout. For moderately larger lists,
 * B/N (the fraction requiring Barrett reduction) cheaply identifies when
 * all-direct still wins; otherwise use the shifted M/(count-4) threshold.
 * These are measured cost heuristics: every cutoff recovers the same hits.
 * No per-job model allocation or per-worker dispatch state is required. */
static INLINE uint32_t siqs_resieve_cutoff(const uint32_t *prime,
                                            uint32_t begin, uint32_t end,
                                            uint32_t count,
                                            uint32_t half_interval,
                                            uint32_t barrett_end) {
  uint32_t threshold, lo, hi;
  if (count <= 4U || begin >= end) return end;
  if (prime[end - 1U] <= 1024U) return end;
  if (barrett_end < begin) barrett_end = begin;
  if (barrett_end > end) barrett_end = end;
  if (count <= 10U &&
      UINT64_C(2) * count * (barrett_end - begin) <=
      UINT64_C(7) * (end - begin))
    return end;
  threshold = half_interval / (count - 4U);
  if (prime[end - 1U] <= threshold) return end;
  if (count <= 10U &&
      (barrett_end == begin || prime[barrett_end - 1U] <= threshold))
    return end;
  lo = begin; hi = end;
  while (lo < hi) {
    uint32_t middle = lo + (hi - lo) / 2U;
    if (prime[middle] <= threshold) lo = middle + 1U;
    else hi = middle;
  }
  return lo;
}


static void siqs_resieve_candidates(siqs_ctx_t *ctx,
                                    uint32_t factor_begin,
                                    uint32_t progression_end) {
  const uint32_t *prime = ctx->prime;
  const uint32_t *root1 = ctx->root1;
  const uint32_t *root2 = ctx->root2;
  const uint32_t *reciprocal = ctx->fb_reciprocal;
  const siqs_candidate_t *candidates = ctx->candidates;
  int32_t half_interval = (int32_t)ctx->params.half_interval;
  uint32_t i, j, c, cutoff;
  uint32_t barrett_end, one_subtract_end;
  uint32_t matches[32];
  if (ctx->candidate_count == 0) {
    return;
  }
  if (ctx->params.max_large_primes == 3 && ctx->resieve_model != NULL &&
      factor_begin == ctx->resieve_model->begin &&
      progression_end == ctx->resieve_model->end) {
    cutoff = siqs_resieve_model_cutoff(ctx->resieve_model, ctx->candidate_count);
  } else {
    /* Ordinary operation keeps the production corrected dispatcher and does
     * not construct an unused deep model. These indices already exist. */
    cutoff = siqs_resieve_cutoff(prime, factor_begin, progression_end,
        ctx->candidate_count, ctx->params.half_interval,
        ctx->resieve_one_subtract_index);
  }
  one_subtract_end = cutoff < ctx->resieve_identity_index
                   ? cutoff : ctx->resieve_identity_index;
  barrett_end = one_subtract_end < ctx->resieve_one_subtract_index
              ? one_subtract_end : ctx->resieve_one_subtract_index;

  /* Rewalking the dense progressions of the smallest primes costs more than
   * testing the handful of candidates directly. */
  for (c = 0; c < ctx->candidate_count; c++) {
    uint32_t pos = (uint32_t)(candidates[c].x + half_interval);
    for (i = factor_begin; i < barrett_end; i++) {
      uint32_t rem = siqs_reduce_u32(pos, prime[i], reciprocal[i]);
      if (rem == root1[i] || rem == root2[i])
        siqs_add_hit(ctx, c, i);
    }
    /* Since 0 <= pos < 2*M, p > M needs at most one subtraction.  Test
     * blocks without side effects so the common no-hit case vectorizes;
     * preserve factor-base order while appending the rare matching entries. */
    for (; i < one_subtract_end && one_subtract_end - i >= 32U; i += 32U) {
      const uint32_t *block_prime = prime + i;
      const uint32_t *block_root1 = root1 + i;
      const uint32_t *block_root2 = root2 + i;
      uint32_t any = 0;
      for (j = 0; j < 32U; j++) {
        uint32_t p = block_prime[j];
        uint32_t rem = pos >= p ? pos - p : pos;
        matches[j] = (rem == block_root1[j]) | (rem == block_root2[j]);
        any |= matches[j];
      }
      if (any)
        for (j = 0; j < 32U; j++)
          if (matches[j])
            siqs_add_hit(ctx, c, i + j);
    }
    for (; i < one_subtract_end; i++) {
      uint32_t p = prime[i];
      uint32_t rem = pos >= p ? pos - p : pos;
      if (rem == root1[i] || rem == root2[i])
        siqs_add_hit(ctx, c, i);
    }
    /* Since 0 <= pos < sieve_length, no reduction is needed here. */
    for (; cutoff - i >= 32U; i += 32U) {
      const uint32_t *block_root1 = root1 + i;
      const uint32_t *block_root2 = root2 + i;
      uint32_t any = 0;
      for (j = 0; j < 32U; j++) {
        matches[j] = (pos == block_root1[j]) | (pos == block_root2[j]);
        any |= matches[j];
      }
      if (any)
        for (j = 0; j < 32U; j++)
          if (matches[j])
            siqs_add_hit(ctx, c, i + j);
    }
    for (; i < cutoff; i++) {
      if (pos == root1[i] || pos == root2[i])
        siqs_add_hit(ctx, c, i);
    }
  }
  if (ctx->candidate_wide) {
    for (i = cutoff; i < progression_end; i++) {
      siqs_resieve_one_root32(ctx, i, root1[i], prime[i]);
      if (root2[i] != root1[i])
        siqs_resieve_one_root32(ctx, i, root2[i], prime[i]);
    }
  } else {
    for (i = cutoff; i < progression_end; i++) {
      siqs_resieve_one_root16(ctx, i, root1[i], prime[i]);
      if (root2[i] != root1[i])
        siqs_resieve_one_root16(ctx, i, root2[i], prime[i]);
    }
  }
}

static int siqs_mpz_to_u64(const mpz_t n, uint64_t *value) {
  uint64_t out = 0;
  size_t count = 0;
  if (mpz_sgn(n) < 0 || mpz_sizeinbase(n, 2) > 64)
    return 0;
  mpz_export(&out, &count, -1, sizeof(out), 0, 0, n);
  *value = out;
  return 1;
}

static uint32_t siqs_isqrt64(uint64_t n) {
  /* Bias upward, then correct an overestimate by one. Near UINT64_MAX the
   * estimate can be 2^32, whose unsigned square wraps; detect it explicitly
   * rather than relying on an out-of-range unsigned-to-signed conversion. */
  uint64_t r = (uint64_t)(sqrt((double)n) + 1e-6f);
  return (uint32_t)(r - ((r > UINT32_MAX) | (r*r > n)));
}

static int siqs_is_perfect_square(uint64_t n) {
  uint32_t r;
  if ((UINT64_C(1) << (n&63)) & UINT64_C(0xfdfdfdedfdfcfdec))
    return 0;
  r = siqs_isqrt64(n);
  return (uint64_t)r*r == n;
}

/* Base-2 Miller-Rabin, sharing a modulus context with the Lucas stage. */
static int siqs_miller_rabin_base_2_mont(const mont64_t *ctx) {
  const uint64_t n = ctx->n;
  uint64_t d, x = mont64_add(ctx->one, ctx->one, n), bit = UINT64_C(1) << 63;
  uint32_t s = 0, i;
  d = n - 1;
  while ((d & 1U) == 0) {
    d >>= 1;
    s++;
  }
  /* Left-to-right exponentiation. Multiplying by base 2 is just a modular
   * doubling, written without overflowing uint64_t. */
  while ((d & bit) == 0)
    bit >>= 1;
  for (bit >>= 1; bit != 0; bit >>= 1) {
    x = mont64_mul(x, x, ctx);
    if (d & bit)
      x = mont64_add(x, x, n);
  }
  if (x == ctx->one || x == n - ctx->one)
    return 1;
  for (i = 1; i < s; i++) {
    x = mont64_mul(x, x, ctx);
    if (x == n - ctx->one)
      return 1;
    if (x == ctx->one)
      return 0;
  }
  return 0;
}
static int siqs_jacobi_u64(uint64_t a, uint64_t n) {
  int sign = 1;
  while (a != 0) {
    uint64_t t;
    while ((a & 1U) == 0) {
      a >>= 1;
      if ((n & 7U) == 3U || (n & 7U) == 5U)
        sign = -sign;
    }
    if ((a & n & 3U) == 3U)
      sign = -sign;
    t = a; a = n % a; n = t;
  }
  return n == 1 ? sign : 0;
}
/* Almost-extra-strong Lucas: Q = 1, P = 3,4,5,... until Jacobi(P^2-4,n)
 * is -1. Track V_k and V_(k+1), not U. Caller excluded evens and squares. */
static int siqs_lucas_aes_mont(const mont64_t *ctx) {
  const uint64_t n = ctx->n, two = mont64_add(ctx->one, ctx->one, n);
  uint64_t P = 3, p, D, d, v, w, bit = UINT64_C(1) << 63;
  int symbol;
  uint32_t s = 1, i;
  for (;;) {
    D = mont64_sub(mont64_mulmod(P, P, n), 4U % n, n);
    symbol = siqs_jacobi_u64(D, n);
    if (symbol == -1)
      break;
    if (symbol == 0 && D != 0)
      return 0;
    P++;
  }
  p = mont64_enter(P, ctx);
  v = p;
  w = mont64_sub(mont64_mul(p, p, ctx), two, n);
  /* Decompose n+1 without overflowing at UINT64_MAX. */
  d = (n >> 1) + 1;
  while ((d & 1U) == 0) { d >>= 1; s++; }
  while ((d & bit) == 0) bit >>= 1;
  for (bit >>= 1; bit != 0; bit >>= 1) {
    uint64_t mixed = mont64_sub(mont64_mul(v, w, ctx), p, n);
    if (d & bit) {
      v = mixed;
      w = mont64_sub(mont64_mul(w, w, ctx), two, n);
    } else {
      w = mixed;
      v = mont64_sub(mont64_mul(v, v, ctx), two, n);
    }
  }
  if (v == two || v == n - two)
    return 1;
  /* Accept a zero V_(d*2^r) for r = 0,...,s-2, not the last doubling. */
  for (i = 1; i < s; i++) {
    if (v == 0)
      return 1;
    v = mont64_sub(mont64_mul(v, v, ctx), two, n);
  }
  return 0;
}
static int siqs_bpsw_u64(uint64_t n) {
  mont64_t ctx;
  if (n < 2 || (n & 1U) == 0)
    return n == 2;
  mont64_init(&ctx, n);
  if (!siqs_miller_rabin_base_2_mont(&ctx))
    return 0;
  if (siqs_is_perfect_square(n))
    return 0;
  return siqs_lucas_aes_mont(&ctx);
}

/* A splitter's success flag is not enough: obtain a proper exact pair before
 * crediting its method or distinguishing a policy rejection from a miss. */
static int siqs_u64_split_pair(const mpz_t factor, uint64_t n,
                               uint64_t *a, uint64_t *b) {
  if (!siqs_mpz_to_u64(factor, a) || *a <= 1 || *a >= n || n % *a != 0)
    return 0;
  *b = n / *a;
  return 1;
}

/* Quiet serial SIQS, returning the largest two partition values in ascending
 * order.  A partition can have more than two entries or unresolved composite
 * entries: this does not certify a prime pair or a*b == n.  Trust SIQS's
 * partition checks, without repeating primality tests here.  The input need
 * not fit uint64_t; fail if fewer than two values were found or either of the
 * largest two exceeds uint64_t, leaving both outputs zero. */
static int siqs_split_to_u64(const mpz_t n, uint32_t trial_start,
                             uint64_t *a, uint64_t *b) {
  uint32_t count, i;
  uint64_t low = 0, high = 0, value;
  mpz_t *factors;
  int success;
  *a = *b = 0;
  if (mpz_cmp_ui(n, 1) <= 0)
    return 0;
  factors = gmp_siqs(n, &count, trial_start, 0, 0, 0);
  success = count >= 2;
  for (i = 0; success && i < count; i++) {
    if (!siqs_mpz_to_u64(factors[i], &value)) {
      success = 0;
    } else if (value >= high) {
      low = high;
      high = value;
    } else if (value > low) {
      low = value;
    }
  }
  gmp_siqs_free(factors, count);
  if (success) {
    *a = low;
    *b = high;
  }
  return success;
}

typedef enum {
  SIQS_COFACTOR_REJECTED = 0,
  SIQS_COFACTOR_RESOLVED = 1,
  SIQS_COFACTOR_UNRESOLVED = 2
} siqs_cofactor_outcome_t;

/* The arithmetic and ordinary 1LP/2LP acceptance policy are unchanged. The
 * explicit terminal outcome lets the 3LP caller retain a splitter miss. */
static siqs_cofactor_outcome_t siqs_resolve_cofactor_outcome(
    siqs_ctx_t *ctx, const mpz_t rest, uint64_t *lp1, uint64_t *lp2) {
  uint64_t n, pmax2, a = 0, b = 0;
  uint32_t nbits;
  int prime, proper, valid, success = 0;
  uint64_t *method_counter = NULL;
#ifdef SIQS_TIMING
  uint64_t timing_start;
#endif
  *lp1 = *lp2 = 1;
  if (mpz_cmp_ui(rest, 1) == 0)
    return 1;
  if (!siqs_mpz_to_u64(rest, &n))
    return 0;
  if (n > ctx->params.smooth_bound)
    return 0;

  /* Once all factor-base primes have been removed, a residual below pmax^2
   * cannot be composite.  This is the common one-large-prime path and avoids
   * a probable-prime test for every relation. */
  pmax2 = (uint64_t)ctx->largest_fb_prime * ctx->largest_fb_prime;
  if (n < pmax2) {
    if (n <= ctx->largest_fb_prime)
      return 0;
    if (n > ctx->params.large_prime_bound)
      return 0;
    *lp2 = n;
    return 1;
  }
#ifdef SIQS_TIMING
  timing_start = siqs_timing_now();
#endif
  prime = siqs_bpsw_u64(n);
#ifdef SIQS_TIMING
  ctx->result->primality_time += siqs_timing_elapsed(timing_start);
  if (prime)
    ctx->result->primality_prime++;
  else
    ctx->result->primality_composite++;
#endif
  if (prime) {
    if (n <= ctx->largest_fb_prime)
      return 0;
    if (n > ctx->params.large_prime_bound)
      return 0;
    *lp2 = n;
    return 1;
  }
  if (ctx->params.max_large_primes < 2)
    return 0;
  ctx->split_attempts++;
  nbits = (uint32_t)mpz_sizeinbase(rest, 2);
#ifdef SIQS_TIMING
  timing_start = siqs_timing_now();
#endif

  if (!success) {
    if (mpz_perfect_square_p(rest)) {
      mpz_t factor;
      mpz_init(factor);
      mpz_sqrt(factor, rest);
      success = siqs_u64_split_pair(factor, n, &a, &b);
      if (success)
        method_counter = &ctx->split_square;
      mpz_clear(factor);
    }
  }

  if (!success) {
    uint64_t f = tinyecm64(n, 0);
    if (f != 0) {
      success = 1;
      method_counter = &ctx->split_ecm;
      a = f;
      b = n / f;
    }
  }
  /* While tinyecm64 has a very good success rate, it can fail to split.
   * Call SIQS recursively as long as it's safe (more than 64 bits).
   * Scratch/RNGs are private, the initialized prime cache is read-only, and
   * verbosity zero is per-call rather than host-global. */
  if (!success && ctx->params.bits > 64U) {
    success = siqs_split_to_u64(rest, ctx->largest_fb_prime, &a, &b);
    if (success)
      method_counter = &ctx->split_siqs;
    else if (ctx->verbose > 0) {
      fprintf(stderr, "# siqs cofactor SIQS failed to split %llu (%u bits)\n",
              (unsigned long long)n, nbits);
      fflush(stderr);
    }
  }

  proper = success && a > 1 && b > 1 && n % a == 0 && n / a == b;
  valid = proper && a > ctx->largest_fb_prime && b > ctx->largest_fb_prime &&
          a <= ctx->params.large_prime_bound &&
          b <= ctx->params.large_prime_bound;
  /* All factor-base primes were removed.  Below pmax^3, neither of two
   * remaining factors can itself be composite. */
  if (valid && ctx->params.smooth_bound / pmax2 >= ctx->largest_fb_prime)
    valid = siqs_bpsw_u64(a) && siqs_bpsw_u64(b);
#ifdef SIQS_TIMING
  ctx->result->cofactor_time += siqs_timing_elapsed(timing_start);
  ctx->result->cofactor_calls++;
#endif
  if (!valid) {
    if (success)
      ctx->split_rejected++;
    else
      ctx->split_fail++;
    return proper ? SIQS_COFACTOR_REJECTED : SIQS_COFACTOR_UNRESOLVED;
  }
  ++*method_counter;
  if (a > b) {
    uint64_t t = a; a = b; b = t;
  }
  *lp1 = a;
  *lp2 = b;
  return 1;
}

/* Preserve the existing boolean interface for ordinary 1LP/2LP callers. */
static int siqs_resolve_cofactor(siqs_ctx_t *ctx, const mpz_t rest,
                                 uint64_t *lp1, uint64_t *lp2) {
  return siqs_resolve_cofactor_outcome(ctx, rest, lp1, lp2)
      == SIQS_COFACTOR_RESOLVED;
}

static siqs_factor_t *siqs_eval_reserve_factors(siqs_ctx_t *ctx,
                                                uint32_t required) {
  siqs_eval_workspace_t *workspace = &ctx->eval;
  uint32_t alloc;
  if (required <= workspace->factor_alloc)
    return workspace->factors;
  alloc = workspace->factor_alloc;
  if (alloc == 0)
    alloc = SIQS_EVAL_INITIAL_FACTORS;
  else if (alloc <= UINT32_MAX / 2)
    alloc *= 2;
  if (alloc < required)
    alloc = required;
  workspace->factors = (siqs_factor_t *)siqs_realloc(
      workspace->factors,
      siqs_array_size(alloc, sizeof(*workspace->factors)));
  workspace->factor_alloc = alloc;
  return workspace->factors;
}

/* Resieving prepends hits in increasing FB order, leaving a descending list.
 * Evaluation fills its buffer backwards to obtain ascending hit rows:
 *
 *   factors: [ H spare entries ][ ascending hit factors ]
 *   extra:   [ sign, optional d=2, ascending A factors ]
 *
 * Here H=hit_offset=q_count+2, and extra_count <= H. Both runs are strictly
 * ordered, but share rows when q(x) also contains a prime from d*A. Add
 * those exponents rather than deduplicating. Output starts at factors[0].
 * At most H extras can advance it ahead of consumed hits, so it cannot
 * overwrite an unread hit. Copying next before storing also permits input
 * and output to coincide at that hit; this overlap is intentional. */
static uint32_t siqs_merge_candidate_factors(
    siqs_factor_t *factors, uint32_t hit_offset, uint32_t hit_count,
    const siqs_factor_t *extra, uint32_t extra_count) {
  uint32_t hit = 0, add = 0, out = 0;
  while (hit < hit_count || add < extra_count) {
    siqs_factor_t next;
    if (hit == hit_count ||
        (add < extra_count &&
         extra[add].row < factors[hit_offset + hit].row)) {
      next = extra[add++];
    } else if (add == extra_count ||
               factors[hit_offset + hit].row < extra[add].row) {
      next = factors[hit_offset + hit++];
    } else {
      next = extra[add++];
      next.exponent += factors[hit_offset + hit++].exponent;
    }
    factors[out++] = next;
  }
#ifdef SIQS_DEBUG
  for (hit = 1; hit < out; hit++)
    if (factors[hit - 1].row >= factors[hit].row)
      croak("SIQS: candidate factors are not strictly ordered");
#endif
  return out;
}

#include "siqs_3lp_inc.c"

static void siqs_evaluate_candidate(siqs_ctx_t *ctx, const siqs_poly_t *poly,
                                    uint32_t candidate_index) {
  const siqs_candidate_t *candidate = &ctx->candidates[candidate_index];
  siqs_factor_t extra[SIQS_EVAL_MAX_EXTRA_FACTORS];
  siqs_factor_t *factors;
  uint32_t count, extra_count = 0, hit_count = 0, hit;
  uint32_t hit_offset = poly->q_count + 2;
  uint32_t required = hit_offset;
  uint64_t lp1, lp2;
  int32_t x = candidate->x;
  mpz_ptr y = ctx->eval.y;
  mpz_ptr q = ctx->eval.q;
  mpz_ptr rest = ctx->eval.rest;

#ifdef SIQS_TIMING
  if (ctx->params.bits >= SIQS_TIMING_MIN_BITS)
    ++ctx->result->profile.evaluated_candidates;
#endif

  for (hit = candidate->first_hit; hit != SIQS_NO_INDEX;
       hit = ctx->hits[hit].next) {
    required++;
    hit_count++;
  }
  factors = siqs_eval_reserve_factors(ctx, required);

  mpz_mul_si(y, poly->DA, x);
  mpz_add(y, y, poly->B);
  /* q(x) = d*A*x^2 + 2*B*x + C.  Since y = d*A*x + B is
   * required by the relation, form the Horner coefficient as y + B and
   * avoid squaring y followed by an exact division by d*A. */
  mpz_add(q, y, poly->B);
  mpz_mul_si(q, q, x);
  mpz_add(q, q, poly->C);
#ifdef SIQS_DEBUG
  /* Check Horner evaluation against the independent defining identity. */
  mpz_mul(rest, y, y);
  mpz_sub(rest, rest, ctx->kn);
  if (!mpz_divisible_p(rest, poly->DA))
    croak("SIQS: candidate polynomial division is not exact");
  mpz_divexact(rest, rest, poly->DA);
  if (mpz_cmp(q, rest) != 0)
    croak("SIQS: Horner candidate polynomial mismatch");
#endif
  if (mpz_sgn(q) == 0) {
    mpz_gcd(rest, y, ctx->n);
    if (mpz_cmp_ui(rest, 1) > 0 && mpz_cmp(rest, ctx->n) < 0 &&
        siqs_insert_divisor(ctx->result, rest)) {
      ctx->factor_found = 1;
      siqs_bids_note_progress(ctx);
    }
    return;
  }
  if (mpz_sgn(q) < 0) {
    extra[extra_count].row = 0;
    extra[extra_count].exponent = 1;
    extra_count++;
    mpz_neg(rest, q);
  } else {
    mpz_set(rest, q);
  }

  {
    uint32_t write = hit_offset + hit_count;
#ifdef SIQS_DEBUG
    uint32_t previous_fb_index = SIQS_NO_INDEX;
#endif
    for (hit = candidate->first_hit; hit != SIQS_NO_INDEX;
         hit = ctx->hits[hit].next) {
      uint32_t fb_index = ctx->hits[hit].fb_index;
      uint32_t p = ctx->fb[fb_index].p;
      uint32_t exponent;
#ifdef SIQS_DEBUG
      if (previous_fb_index != SIQS_NO_INDEX &&
          fb_index >= previous_fb_index)
        croak("SIQS: candidate resieve hits are not strictly descending");
      previous_fb_index = fb_index;
#endif
      exponent = (uint32_t)siqs_remove_ui(rest, p);
      if (exponent == 0)
        croak("SIQS: resieve reported a nonfactor");
      write--;
      factors[write].row = fb_index + 1;
      factors[write].exponent = exponent;
    }
    if (write != hit_offset)
      croak("SIQS: candidate resieve hit count changed during evaluation");
  }

  {
    uint32_t i;
    if (ctx->params.poly_d == 2) {
      /* The numerator is d*A*q(x), so d contributes to every relation just
       * like the selected odd primes of A.  q(x) is always divisible by four;
       * its complete 2-adic exponent was removed through the root hit. */
      extra[extra_count].row = 1;
      extra[extra_count].exponent = 1;
      extra_count++;
    }
    for (i = 0; i < poly->q_count; i++) {
      extra[extra_count].row = poly->a_index[i] + 1;
      extra[extra_count].exponent = 1;
      extra_count++;
    }
  }
  count = siqs_merge_candidate_factors(
      factors, hit_offset, hit_count, extra, extra_count);
  if (ctx->params.max_large_primes == 3) {
    mpz_mod(y, y, ctx->n);
    siqs_resolve_cofactor_3lp(ctx, rest, y, factors, count);
  } else if (siqs_resolve_cofactor(ctx, rest, &lp1, &lp2)) {
    siqs_raw_relation_t *relation;
    mpz_mod(y, y, ctx->n);
    relation = siqs_raw_relation_new(ctx, y, factors, count, lp1, lp2);
    if (ctx->buffer_relations)
      siqs_store_raw(ctx, relation);
    else
      siqs_accept_raw_relation(ctx, relation);
  }
}

/* Return true when the rest of the current polynomial should be skipped:
 * either a dependency succeeded or the permitted retry targets are spent. */
static int siqs_try_inline_matrix(siqs_ctx_t *ctx) {
  if (ctx->factor_found ||
      siqs_relation_count(ctx) < ctx->matrix_next_target ||
      siqs_relation_count(ctx) <= ctx->matrix_last_count)
    return ctx->factor_found;
  ctx->matrix_last_count = siqs_relation_count(ctx);
  if (siqs_solve(ctx))
    return 1;
  if (siqs_relation_count(ctx) >
      ctx->matrix_target_limit - ctx->matrix_retry_batch) {
    ctx->matrix_next_target = ctx->matrix_target_limit + 1U;
    return 1;
  }
  ctx->matrix_next_target = siqs_relation_count(ctx) + ctx->matrix_retry_batch;
  if (ctx->verbose > 0)
    printf("# siqs collecting more relations for a retry (target %u)\n", ctx->matrix_next_target);
  return 0;
}

static void siqs_evaluate_candidates(siqs_ctx_t *ctx,
                                     const siqs_poly_t *poly) {
  uint32_t i;
  if (ctx->use_bids) {
    /* A budget or uncertainty stop ends collection after pending work. Finish
     * candidates already produced by this polynomial, unless the factor
     * partition is complete. Do not start a new list after a stop request. */
    if (!ctx->bids_stop)
      for (i = 0; i < ctx->candidate_count && !ctx->factor_found; i++)
        siqs_evaluate_candidate(ctx, poly, i);
  } else if (ctx->inline_matrix_solves) {
    for (i = 0; i < ctx->candidate_count && !ctx->factor_found; i++) {
      siqs_evaluate_candidate(ctx, poly, i);
      if (siqs_try_inline_matrix(ctx))
        break;
    }
  } else {
    for (i = 0; i < ctx->candidate_count && !ctx->factor_found; i++)
      siqs_evaluate_candidate(ctx, poly, i);
  }
}

static void siqs_sieve_polynomial(siqs_ctx_t *ctx, siqs_poly_t *poly) {
#ifdef SIQS_TIMING
  uint64_t mark = ctx->params.bits >= SIQS_TIMING_MIN_BITS ? siqs_timing_now() : 0;
#endif
  siqs_run_sieve(ctx);
#ifdef SIQS_TIMING
  siqs_timing_stage(&mark, &ctx->result->profile.poly_sieve_us);
#endif
  siqs_find_candidates(ctx);
#ifdef SIQS_TIMING
  siqs_timing_stage(&mark, &ctx->result->profile.poly_search_us);
  if (mark) ctx->result->profile.initial_candidates += ctx->candidate_count;
#endif
  siqs_filter_candidates(ctx, poly);
#ifdef SIQS_TIMING
  siqs_timing_stage(&mark, &ctx->result->profile.poly_filter_us);
  if (mark) ctx->result->profile.filtered_candidates += ctx->candidate_count;
#endif
#if SIQS_RESIDUAL_FIRST
  if (!ctx->residual_first) {
#endif
  siqs_resieve_candidates(ctx, ctx->params.sieve_start,
                          ctx->params.fb_size);
#ifdef SIQS_TIMING
  siqs_timing_stage(&mark, &ctx->result->profile.poly_resieve_us);
  if (mark) ctx->result->profile.resieve_hits += ctx->hit_count;
#endif
  siqs_evaluate_candidates(ctx, poly);
#ifdef SIQS_TIMING
  siqs_timing_stage(&mark, &ctx->result->profile.poly_evaluate_us);
#endif
#if SIQS_RESIDUAL_FIRST
  }
#endif
  siqs_clear_candidate_map(ctx);
#ifdef SIQS_TIMING
  siqs_timing_stage(&mark, &ctx->result->profile.poly_clear_us);
#endif
}

/*----------------------------------------------------------------------------
 * Sparse matrix and square-root phase
 *----------------------------------------------------------------------------*/

#ifdef SIQS_DEBUG
static void siqs_verify_full_relation(const siqs_ctx_t *ctx,
                                      const siqs_full_relation_t *r) {
  uint32_t i;
  mpz_t lhs, rhs, t;
  mpz_init(lhs);
  mpz_init_set_ui(rhs, 1);
  mpz_init(t);
  mpz_mul(lhs, r->y, r->y);
  mpz_mod(lhs, lhs, ctx->n);
  for (i = 0; i < r->nfactors; i++) {
    uint32_t row = ctx->lp_combiner != NULL ? siqs_lp_archive_row(r, i) : r->factors[i].row;
    uint32_t exponent = ctx->lp_combiner != NULL ? siqs_lp_archive_exponent(r, i) : r->factors[i].exponent;
    if (row == 0) {
      if (exponent & 1U)
        mpz_neg(rhs, rhs);
    } else {
      siqs_mpz_set_u64(t, siqs_matrix_prime(ctx, row));
      mpz_powm_ui(t, t, exponent, ctx->n);
      mpz_mul(rhs, rhs, t);
      mpz_mod(rhs, rhs, ctx->n);
    }
  }
  mpz_mod(rhs, rhs, ctx->n);
  if (mpz_cmp(lhs, rhs) != 0)
    croak("SIQS: full relation invariant failed");
  mpz_clear(lhs);
  mpz_clear(rhs);
  mpz_clear(t);
}
#endif

static la_col_t *siqs_build_matrix(siqs_ctx_t *ctx,
                                   unsigned long *nrows,
                                   unsigned long *ncols) {
  uint32_t i, j;
  la_col_t *columns = (la_col_t *)siqs_calloc(
      ctx->full_count, sizeof(*columns));
  *nrows = siqs_matrix_rows(ctx);
  *ncols = ctx->full_count;
  for (i = 0; i < ctx->full_count; i++) {
    const siqs_full_relation_t *r = ctx->full[i];
    unsigned long weight = 0;
#ifdef SIQS_DEBUG
    siqs_verify_full_relation(ctx, r);
#endif
    for (j = 0; j < r->nfactors; j++)
      if (r->factors[j].exponent & 1U)
        weight++;
    columns[i].data = (uint32_t *)siqs_malloc(
        siqs_array_size(weight, sizeof(*columns[i].data)));
    columns[i].weight = 0;
    columns[i].orig = i;
    for (j = 0; j < r->nfactors; j++)
      if (r->factors[j].exponent & 1U)
        columns[i].data[columns[i].weight++] = r->factors[j].row;
  }
  return columns;
}

/* Determine whether singleton removal leaves enough columns for Lanczos.
 * This is the same 2-core that la_reduce_matrix() starts from, but is computed
 * without changing or copying the full relations.  Keeping an incidence list
 * from rows to columns makes the peeling pass linear in the number of odd
 * factor-base exponents. */
static int siqs_matrix_core(siqs_ctx_t *ctx,
                             uint32_t *surviving_rows,
                             uint32_t *surviving_cols) {
  uint32_t nrows, ncols;
  uint32_t *counts, *incidence, *queue;
  size_t *offsets, *next;
  uint8_t *removed;
  size_t entries = 0;
  uint64_t entry_count = 0;
  uint32_t row, col, head, tail, removed_count = 0;

  /* LP-free combinations have only FB/sign rows. This upper bound
   * certifies sufficient surplus without repeatedly constructing FZ. */
  if (ctx->lp_combiner != NULL) {
    *surviving_rows = ctx->params.fb_size + 1U;
    *surviving_cols = siqs_relation_count(ctx);
    return (uint64_t)*surviving_cols >=
           (uint64_t)*surviving_rows + SIQS_MATRIX_EXTRA_RELS(ctx);
  }

  nrows = siqs_matrix_rows(ctx); ncols = ctx->full_count;
  counts = (uint32_t *)siqs_calloc(nrows, sizeof(*counts));
  for (col = 0; col < ncols; col++) {
    const siqs_full_relation_t *r = ctx->full[col];
    uint32_t i;
    for (i = 0; i < r->nfactors; i++) {
      if (!(r->factors[i].exponent & 1U))
        continue;
      row = r->factors[i].row;
      if (row >= nrows)
        croak("SIQS: relation contains an invalid matrix row");
      counts[row]++;
      entry_count++;
    }
  }

  /* Each column has at most fb_size + 1 distinct rows.  The validated row
   * and column capacities bound this total below 2^53, even on a 32-bit
   * host; narrow only after checking the complete allocation size. */
  if (entry_count > (size_t)-1 / sizeof(*incidence))
    croak("SIQS: matrix readiness incidence is too large");
  entries = (size_t)entry_count;
  offsets = (size_t *)siqs_malloc(
      siqs_array_size((size_t)nrows + 1U, sizeof(*offsets)));
  next = (size_t *)siqs_malloc(siqs_array_size(nrows, sizeof(*next)));
  offsets[0] = 0;
  for (row = 0; row < nrows; row++)
    offsets[row + 1] = offsets[row] + counts[row];
  memcpy(next, offsets, (size_t)nrows * sizeof(*next));
  /* Readiness is checked repeatedly near the end of collection.  Retain and
   * grow its largest buffer so allocators do not accumulate freed large
   * regions; the spare capacity normally avoids every subsequent growth. */
  if (entries > ctx->matrix_ready_incidence_alloc) {
    size_t new_alloc;
    if (entries > (size_t)-1 - 1024U ||
        entries / 2U > (size_t)-1 - 1024U - entries)
      croak("SIQS: matrix readiness incidence is too large");
    new_alloc = entries + entries / 2U + 1024U;
    if (new_alloc > (size_t)-1 / sizeof(*incidence))
      croak("SIQS: matrix readiness incidence is too large");
    ctx->matrix_ready_incidence = (uint32_t *)siqs_realloc(
        ctx->matrix_ready_incidence,
        siqs_array_size(new_alloc, sizeof(*ctx->matrix_ready_incidence)));
    ctx->matrix_ready_incidence_alloc = new_alloc;
  }
  incidence = ctx->matrix_ready_incidence;
  for (col = 0; col < ncols; col++) {
    const siqs_full_relation_t *r = ctx->full[col];
    uint32_t i;
    for (i = 0; i < r->nfactors; i++) {
      if (r->factors[i].exponent & 1U) {
        row = r->factors[i].row;
        incidence[next[row]++] = col;
      }
    }
  }
  free(next);

  removed = (uint8_t *)siqs_calloc(ncols, sizeof(*removed));
  queue = (uint32_t *)siqs_malloc(siqs_array_size(nrows, sizeof(*queue)));
  head = tail = 0;
  for (row = 0; row < nrows; row++)
    if (counts[row] == 1)
      queue[tail++] = row;

  while (head < tail) {
    size_t j;
    row = queue[head++];
    if (counts[row] != 1)
      continue;
    for (j = offsets[row]; j < offsets[row + 1]; j++)
      if (!removed[incidence[j]])
        break;
    if (j == offsets[row + 1])
      continue;

    col = incidence[j];
    removed[col] = 1;
    removed_count++;
    {
      const siqs_full_relation_t *r = ctx->full[col];
      uint32_t i;
      for (i = 0; i < r->nfactors; i++) {
        if (!(r->factors[i].exponent & 1U))
          continue;
        row = r->factors[i].row;
        counts[row]--;
        if (counts[row] == 1)
          queue[tail++] = row;
      }
    }
  }

  *surviving_rows = 0;
  for (row = 0; row < nrows; row++)
    if (counts[row] != 0)
      (*surviving_rows)++;
  *surviving_cols = ncols - removed_count;

  free(queue);
  free(removed);
  free(offsets);
  free(counts);

  return (uint64_t)*surviving_cols >=
         (uint64_t)*surviving_rows + SIQS_MATRIX_EXTRA_RELS(ctx);
}

static int siqs_matrix_ready(siqs_ctx_t *ctx, uint32_t *rows, uint32_t *cols) {
  if (ctx->verbose > 2 && !ctx->matrix_readiness_announced) {
    puts("# siqs starting matrix readiness checks");
    fflush(stdout);
    ctx->matrix_readiness_announced = 1;
  }
  /* Completed LP combinations already certify readiness. Leave an incomplete
   * GCD batch buffered until the normal stop or solver drain. */
  if (ctx->lp_combiner == NULL) siqs_tlp_flush(ctx);
  return siqs_matrix_core(ctx, rows, cols);
}

static void siqs_print_matrix_readiness(const siqs_ctx_t *ctx,
                                        uint32_t rows, uint32_t cols, int ready) {
  if (ctx->verbose <= 3) return;
  unsigned extra = SIQS_MATRIX_EXTRA_RELS(ctx);
  unsigned long long needed = (unsigned long long)rows + extra;
  const char *status = ready ? "ready" : "collecting";
  if (ctx->lp_combiner != NULL)
    printf("# siqs matrix readiness: %u LP-free columns, need %llu "
           "(up to %u FB/sign rows plus %u extra columns), %s\n",
           cols, needed, rows, extra, status);
  else
    printf("# siqs matrix readiness: %u core columns, need %llu "
           "(%u core rows plus %u extra columns), %s\n",
           cols, needed, rows, extra, status);
  fflush(stdout);
}

/* BIDS requests a classification for its single dependency. Batch callers
 * use only the all_tested certificate and leave classification NULL. */
static int siqs_test_dependencies_classified(siqs_ctx_t *ctx,
                                  const la_col_t *columns,
                                  unsigned long ncols,
                                  const uint64_t *nullrows, uint64_t mask,
                                  int *all_tested,
                                  siqs_dependency_result_t *classification,
                                  uint32_t *tested) {
  uint32_t dependency;
  uint64_t *expanded = NULL;
  const uint64_t *dependency_rows = nullrows;
  unsigned long dependency_cols = ncols;
  mpz_t lhs, rhs, power, delta, divisor;
#ifdef SIQS_TIMING
  uint64_t timing_start = ctx->params.bits >= SIQS_TIMING_MIN_BITS ? siqs_timing_now() : 0;
#endif
  if (ctx->lp_combiner != NULL) {
    siqs_lp_prepare_dependency(ctx);
    expanded = siqs_lp_combiner_expand(ctx->lp_combiner, columns, ncols, nullrows);
    dependency_rows = expanded;
    dependency_cols = ctx->full_count;
  }
  if (all_tested != NULL) *all_tested = 1;
  if (classification != NULL) *classification = SIQS_DEPENDENCY_UNKNOWN;
  mpz_init(lhs);
  mpz_init(rhs);
  mpz_init(power);
  mpz_init(delta);
  mpz_init(divisor);

  /* Harvest every useful split already present in this nullspace.  The
   * factor_found flag records progress for the collection driver, but only a
   * completely prime partition makes further dependencies unnecessary. */
  for (dependency = 0; dependency < 64; dependency++) {
    unsigned long i;
    uint32_t j;
    if (!(mask & (UINT64_C(1) << dependency)))
      continue;
    siqs_reset_touched_factors(ctx);
    mpz_set_ui(lhs, 1);
    mpz_set_ui(rhs, 1);
    for (i = 0; i < dependency_cols; i++) {
      if (!la_get_null_entry(dependency_rows, i, dependency))
        continue;
      {
        const siqs_full_relation_t *r = ctx->full[expanded != NULL ? i : columns[i].orig];
        mpz_mul(lhs, lhs, r->y);
        mpz_mod(lhs, lhs, ctx->n);
        if (expanded != NULL) {
          for (j = 0; j < r->nfactors; ++j)
            if (!siqs_touch_factor(ctx, siqs_lp_archive_row(r, j),
                                  siqs_lp_archive_exponent(r, j))) {
              if (all_tested != NULL) *all_tested = 0;
              if (ctx->verbose > 0)
                printf("# siqs skipped dependency %u: factor exponent overflow\n", dependency);
              goto next_dependency;
            }
        } else for (j = 0; j < r->nfactors; j++) {
          if (!siqs_touch_factor(ctx, r->factors[j].row,
                                r->factors[j].exponent)) {
            if (all_tested != NULL) *all_tested = 0;
            if (ctx->verbose > 0)
              printf("# siqs skipped dependency %u: factor exponent "
                     "overflow\n", dependency);
            goto next_dependency;
          }
        }
      }
    }
    for (j = 0; j < ctx->factor_touched_count; j++) {
      uint32_t row = ctx->factor_touched[j];
      uint32_t exponent = ctx->factor_counts[row];
      if (exponent & 1U) {
#ifdef SIQS_DEBUG
        uint32_t matrix_parity = 0;
        unsigned long c, k;
        for (c = 0; c < ncols; c++) {
          if (!la_get_null_entry(nullrows, c, dependency))
            continue;
          for (k = 0; k < columns[c].weight; k++)
            if (columns[c].data[k] == row)
              matrix_parity ^= 1U;
        }
        fprintf(stderr,
                "SIQS: dependency %u has odd exponent %u in row %u "
                "(matrix parity %u, %lu columns)\n",
                dependency, exponent, row, matrix_parity, ncols);
#endif
        croak("SIQS: linear solver returned a nonsquare dependency");
      }
      if (row == 0) {
        if ((exponent >> 1) & 1U)
          mpz_neg(rhs, rhs);
      } else if (exponent != 0) {
        siqs_mpz_set_u64(power, siqs_matrix_prime(ctx, row));
        mpz_powm_ui(power, power, exponent >> 1, ctx->n);
        mpz_mul(rhs, rhs, power);
        mpz_mod(rhs, rhs, ctx->n);
      }
    }
    mpz_mod(rhs, rhs, ctx->n);

    if (tested != NULL) ++*tested;
    mpz_sub(delta, lhs, rhs);
    mpz_gcd(divisor, delta, ctx->n);
    if (mpz_cmp_ui(divisor, 1) <= 0 || mpz_cmp(divisor, ctx->n) == 0) {
      int minus_one = mpz_cmp_ui(divisor, 1) == 0;
      int minus_n = mpz_cmp(divisor, ctx->n) == 0;
      mpz_add(delta, lhs, rhs);
      mpz_gcd(divisor, delta, ctx->n);
      if (classification != NULL &&
          ((minus_one && mpz_cmp(divisor, ctx->n) == 0) ||
           (minus_n && mpz_cmp_ui(divisor, 1) == 0)))
        *classification = SIQS_DEPENDENCY_TRIVIAL;
    }
    if (classification != NULL && mpz_cmp_ui(divisor, 1) > 0 &&
        mpz_cmp(divisor, ctx->n) < 0) *classification = SIQS_DEPENDENCY_NONTRIVIAL;
    if (mpz_cmp_ui(divisor, 1) > 0 && mpz_cmp(divisor, ctx->n) < 0 &&
        siqs_insert_divisor(ctx->result, divisor)) {
      ctx->factor_found = 1;
      siqs_verify_partition(ctx->original_n, ctx->result);
      if (siqs_all_factors_prime(ctx->result)) {
        siqs_reset_touched_factors(ctx);
        break;
      }
    }
next_dependency:
    siqs_reset_touched_factors(ctx);
  }
  mpz_clear(lhs);
  mpz_clear(rhs);
  mpz_clear(power);
  mpz_clear(delta);
  mpz_clear(divisor);
  free(expanded);
#ifdef SIQS_TIMING
  if (timing_start != 0)
    ctx->result->dependency_time += siqs_timing_elapsed(timing_start);
#endif
  return ctx->factor_found;
}

static int siqs_test_dependencies_checked(siqs_ctx_t *ctx,
                         const la_col_t *columns, unsigned long ncols,
                         const uint64_t *nullrows, uint64_t mask, int *all_tested) {
  return siqs_test_dependencies_classified(ctx, columns, ncols, nullrows,
                                          mask, all_tested, NULL, NULL);
}

/* Preserve the ordinary dependency tester for callers that do not need
 * a completeness certificate. */
static int siqs_test_dependencies(siqs_ctx_t *ctx, const la_col_t *columns,
                                  unsigned long ncols,
                                  const uint64_t *nullrows, uint64_t mask) {
  return siqs_test_dependencies_checked(ctx, columns, ncols, nullrows,
                                        mask, NULL);
}

/******************************************************************************/
/*
 *     BIDS  :  Bounded Incremental Dependency Solver
 *
 * Used instead of the standard solvers for factor bases <= SIQS_BIDS_MAX_FB.
 * As relations come in, they are processed using a persistent dense GF(2)
 * elimination basis.
 *
 * This started with a problem at very small sizes: we could collect enough
 * relations to run the solver, only to get trivial factors.  We would then
 * collect more relations and retry, repeating much of the same work.
 *
 * The first idea was a checker/filter: could we recognize unhelpful
 * redundancy and avoid some of those unsuccessful solver runs?
 * But checking whether a dependency was useful already involved trying
 * to extract its factors.  The checker was doing the essential work of
 * a solver.
 *
 * So we let it *become* the solver, keeping its work as relations arrive.
 * We don't need a separate batch solver run -- this *is* the solver.  It
 * can also finish before the ordinary relation target, saving sieving work.
 *
 * The big question is then: what does this cost?
 * For small factor bases, it turns out it runs *faster* than the dense
 * solver ... sort of.  A lot of the speed comes from being able to
 * recognize we have the factor and can stop working right away.  Some tiny
 * inputs finish after collecting only 60-90% of their relation target,
 * which is a massive amount of sieving work saved.  We also save time by
 * not performing matrix readiness tests and reducing the matrix.
 *
 * We are, however, building a dense matrix, even if it's efficiently packed.
 * As the input size goes up, the FB rises, and hence our time and memory.
 * BIDS remains useful into the input range where the ordinary batch
 * path already uses Lanczos, helped by being able to stop earlier.
 *
 * Again, this is for relatively small factor bases, for inputs under 200 or
 * so bits.  This has no impact on the main solver for larger inputs.
 *
 * We take into account multiple factors, so we don't stop immediately if
 * any part of the partition remains composite, but instead collect more
 * relations until the partition is complete or a collection limit is reached.
 *
 * The relation budget is FB+1+SIQS_BIDS_EXTRA_RELS. Pending candidates from
 * the current polynomial can still contribute relations after a budget
 * stop, unless the factor partition is already complete. BIDS itself runs
 * only in the coordinator, but collection may use parallel workers whose
 * pending relation buffers are drained after a stop request.
 *
 * FB under 64 can fit in a single word width, making it extremely fast and
 * compact for 64-bit inputs.  For larger sizes we pack prefixes which can
 * almost halve the basis storage at negligible CPU cost.
 *
 * After completion, a literature search was done, and we found:
 *
 *   Compact incremental Gaussian elimination over Z/2Z
 *   Arjen K. Lenstra and Mark S. Manasse
 *   Technical Report 88-16, October 1988
 *
 * This implementation was developed independently; the reference above
 * was found afterward. BIDS combines a persistent elimination basis,
 * immediate factor testing, packed parity/provenance prefixes, and a
 * bounded collection policy for small factor bases.
 * I have not found a published description of this combination.
 */

/* BIDS retains every full relation and tests each fundamental dependency
 * once. Provenance names only independent original relations, so its width
 * is bounded by FB+sign even when the stream grows beyond that many columns.
 *
 * Multiword parity ends at its pivot; provenance ends at its insertion rank.
 * Pack those whole-word prefixes into two contiguous arrays. basis_slot[pivot]
 * holds insertion rank+1 (zero means unoccupied). Storage is allocated once.
 * The offset sums floor(i/64)+1 for 0 <= i < index. */
static size_t siqs_bids_prefix_offset(uint32_t index) {
  size_t group = (size_t)index / 64U;
  return (32U * group + index % 64U) * (group + 1U);
}

static siqs_bids_t *siqs_bids_create(uint32_t fb_size) {
  siqs_bids_t *s;
  size_t cells, support, groups, prefix_cells;
  if (fb_size < 64U) {
    siqs_bids_word_t *word = siqs_calloc(1, sizeof(*word));
    s = &word->state;
    s->rows = fb_size + 1U;
    s->words = 1;
    s->parity = word->parity;
    s->combination = word->combination;
    s->original = word->original;
    return s;
  }
  s = siqs_calloc(1, sizeof(*s));
  s->rows = fb_size + 1U;
  s->words = (s->rows + 63U) / 64U;
  /* Check the largest offset once; subsequent indices are below rows. */
  groups = (size_t)s->rows / 64U;
  prefix_cells = siqs_array_size(32U * groups + s->rows % 64U, groups + 1U);
  cells = siqs_array_size(siqs_size_add(prefix_cells, s->words), 2U);
  support = (size_t)s->rows + 1U;
  s->storage = siqs_calloc(cells, sizeof(uint64_t));
  s->parity = s->storage;
  s->combination = s->parity + prefix_cells;
  s->work_parity = s->combination + prefix_cells;
  s->work_combination = s->work_parity + s->words;
  s->original = siqs_calloc(s->rows, sizeof(*s->original));
  s->basis_slot = siqs_calloc(s->rows, sizeof(*s->basis_slot));
  s->columns = siqs_calloc(support, sizeof(*s->columns));
  s->nullrows = siqs_calloc(support, sizeof(*s->nullrows));
  return s;
}

static void siqs_bids_free(siqs_bids_t *s) {
  if (s == NULL) return;
  if (s->words > 1U) {
    free(s->storage);
    free(s->original);
    free(s->basis_slot);
    free(s->columns);
    free(s->nullrows);
  }
#ifdef SIQS_DEBUG
  free(s->debug_rows);
#endif
  free(s);
}

/* A failed large-prime inverse or a polynomial zero can also split N.
 * Continue with the same basis until the whole partition is prime or a
 * collection limit is reached. Progress survives an incomplete attempt. */
static void siqs_bids_note_progress(siqs_ctx_t *ctx) {
  if (!ctx->use_bids || !ctx->factor_found) return;
  if (ctx->bids == NULL)
    ctx->bids = siqs_bids_create(ctx->params.fb_size);
  ctx->bids->progress = 1;
  if (!siqs_all_factors_prime(ctx->result)) {
    ctx->bids->partial++;
    ctx->factor_found = 0;
  }
}

static void siqs_bids_dependency(siqs_ctx_t *ctx, uint32_t id,
                                 const uint64_t *combination,
                                 la_col_t *columns, uint64_t *nullrows) {
  siqs_bids_t *s = ctx->bids;
  uint32_t count = 0, w;
  int all_tested = 0;
  siqs_dependency_result_t classification = SIQS_DEPENDENCY_UNKNOWN;
  for (w = 0; w < s->words; w++) {
    uint64_t bits = combination[w];
    while (bits) {
      uint32_t slot = w * 64U + siqs_ctz64(bits);
      if (slot >= s->rank) { s->failed = 1; return; }
      columns[count].orig = s->original[slot];
      nullrows[count++] = 1;
      bits &= bits - 1U;
    }
  }
  columns[count].orig = id;
  nullrows[count++] = 1;
#ifdef SIQS_DEBUG
  {
    size_t needed = 0, offset = 0;
    uint32_t i;
    for (i = 0; i < count; i++)
      needed = siqs_size_add(needed, ctx->full[columns[i].orig]->nfactors);
    if (needed > s->debug_alloc) {
      s->debug_rows = siqs_realloc(s->debug_rows,
          siqs_array_size(needed, sizeof(*s->debug_rows)));
      s->debug_alloc = needed;
    }
    for (i = 0; i < count; i++) {
      const siqs_full_relation_t *selected = ctx->full[columns[i].orig];
      uint32_t j;
      columns[i].data = s->debug_rows ? s->debug_rows + offset : NULL;
      columns[i].weight = 0;
      for (j = 0; j < selected->nfactors; j++)
        if (selected->factors[j].exponent & 1U) {
          s->debug_rows[offset++] = selected->factors[j].row;
          columns[i].weight++;
        }
    }
  }
#endif
  siqs_test_dependencies_classified(ctx, columns, count, nullrows, 1,
                                    &all_tested, &classification, NULL);
  if (!all_tested) classification = SIQS_DEPENDENCY_UNKNOWN;
  s->dependencies++;
  s->trivial += classification == SIQS_DEPENDENCY_TRIVIAL;
  s->useful += classification == SIQS_DEPENDENCY_NONTRIVIAL;
  s->unknown += classification == SIQS_DEPENDENCY_UNKNOWN;
  if (classification == SIQS_DEPENDENCY_UNKNOWN) s->failed = 1;
  siqs_bids_note_progress(ctx);
}

/* Scalar elimination for FB <= 63. Provenance remains one machine word. */
static void siqs_bids_add_word(siqs_ctx_t *ctx, uint32_t id) {
  siqs_bids_t *s = ctx->bids;
  const siqs_full_relation_t *r = ctx->full[id];
  uint64_t parity = 0, combination = 0;
  uint32_t i;
  for (i = 0; i < r->nfactors; i++) {
    uint32_t row = r->factors[i].row;
    if (row >= s->rows) { s->failed = 1; return; }
    if (r->factors[i].exponent & 1U) parity ^= UINT64_C(1) << row;
  }
  while (parity) {
    uint32_t pivot = 63U - siqs_clz64(parity);
    if (s->parity[pivot] == 0) {
      if (s->rank >= s->rows) { s->failed = 1; return; }
      s->original[s->rank] = id;
      s->parity[pivot] = parity;
      s->combination[pivot] = combination | (UINT64_C(1) << s->rank);
      s->rank++;
      return;
    }
    parity ^= s->parity[pivot];
    combination ^= s->combination[pivot];
  }
  {
    la_col_t columns[65] = {{0}};
    uint64_t nullrows[65];
    siqs_bids_dependency(ctx, id, &combination, columns, nullrows);
  }
}

static void siqs_bids_add_packed(siqs_ctx_t *ctx, uint32_t id) {
  siqs_bids_t *s = ctx->bids;
  const siqs_full_relation_t *r = ctx->full[id];
  uint64_t *parity = s->work_parity, *combination = s->work_combination;
  uint32_t i, w, top = s->words;
  memset(parity, 0, (size_t)2U * s->words * sizeof(*parity));
  for (i = 0; i < r->nfactors; i++) {
    uint32_t row = r->factors[i].row;
    if (row >= s->rows) { s->failed = 1; return; }
    if (r->factors[i].exponent & 1U)
      parity[row / 64U] ^= UINT64_C(1) << (row % 64U);
  }
  while (top) {
    uint32_t pivot, cw, slot;
    uint64_t *p, *c;
    if (!parity[top - 1U]) { top--; continue; }
    pivot = (top - 1U) * 64U + 63U - siqs_clz64(parity[top - 1U]);
    p = s->parity + siqs_bids_prefix_offset(pivot);
    slot = s->basis_slot[pivot];
    if (slot == 0) {
      if (s->rank >= s->rows) { s->failed = 1; return; }
      combination[s->rank / 64U] |= UINT64_C(1) << (s->rank % 64U);
      cw = (s->rank + 64U) / 64U;
      c = s->combination + siqs_bids_prefix_offset(s->rank);
      memcpy(p, parity, (size_t)top * sizeof(*p));
      memcpy(c, combination, (size_t)cw * sizeof(*c));
      s->basis_slot[pivot] = s->rank + 1U;
      s->original[s->rank++] = id;
      return;
    }
    c = s->combination + siqs_bids_prefix_offset(slot - 1U);
    cw = (slot + 63U) / 64U;
    for (w = 0; w < top; w++) parity[w] ^= p[w];
    for (w = 0; w < cw; w++) combination[w] ^= c[w];
  }
  siqs_bids_dependency(ctx, id, combination, s->columns, s->nullrows);
}

static void siqs_bids_add(siqs_ctx_t *ctx) {
  siqs_bids_t *s;
  uint32_t id = ctx->full_count - 1U;
  if (!ctx->use_bids) return;
  if (ctx->bids == NULL) ctx->bids = siqs_bids_create(ctx->params.fb_size);
  s = ctx->bids;
  if (s->failed) return;
  if (s->processed != id) s->failed = 1;
  else {
    s->processed = ctx->full_count;
    if (s->words == 1U) siqs_bids_add_word(ctx, id);
    else siqs_bids_add_packed(ctx, id);
  }
  if (s->failed) ctx->bids_stop = SIQS_BIDS_UNCERTIFIED;
  else if (!ctx->bids_stop && ctx->full_count >= ctx->bids_cap) {
    ctx->bids_stop = SIQS_BIDS_BUDGET;
    if (ctx->verbose > 0)
      printf("# siqs BIDS relation budget reached at %u; finishing pending work\n",
             ctx->full_count);
  }
}

static int siqs_use_dense_solver(unsigned long ncols) {
  return LA_DENSE_CROSSOVER_COLS != 0 &&
         ncols <= LA_DENSE_CROSSOVER_COLS;
}

static void siqs_lp_matrix_stats(unsigned long nrows, unsigned long ncols,
                                 const la_col_t *columns, uint32_t first_lp,
                                 uint32_t *rows, uint32_t *lp_rows,
                                 uint64_t *entries) {
  uint8_t *used = siqs_calloc(nrows, 1);
  unsigned long col, row;
  *rows = *lp_rows = 0; *entries = 0;
  for (col = 0; col < ncols; ++col) {
    uint32_t j;
    *entries += columns[col].weight;
    for (j = 0; j < columns[col].weight; ++j) used[columns[col].data[j]] = 1;
  }
  for (row = 0; row < nrows; ++row) if (used[row]) {
    ++*rows;
    if (row >= first_lp) ++*lp_rows;
  }
  free(used);
}

static uint64_t siqs_solve_clock(siqs_ctx_t *ctx, int journal_solve) {
  return journal_solve ? sj_clock_us(ctx->journal, 1) :
                         (uint64_t)(siqs_log_now() * 1e6);
}

static uint64_t siqs_solve_elapsed(siqs_ctx_t *ctx, int journal_solve, uint64_t started) {
  uint64_t now = siqs_solve_clock(ctx, journal_solve);
  return now >= started ? now - started : 0;
}

static void siqs_test_and_log_solve(siqs_ctx_t *ctx, siqs_solve_report_t *report, int journal_solve,
                            const la_col_t *columns, unsigned long ncols,
                            const uint64_t *nullrows, uint64_t mask, int *all_tested) {
  uint64_t bits;
  report->dependency_us = 0;
  report->dependencies_returned = report->dependencies_tested = 0;
  if (nullrows != NULL) {
    uint64_t started = siqs_solve_clock(ctx, journal_solve);
    for (bits = mask; bits != 0; bits &= bits - 1)
      ++report->dependencies_returned;
    siqs_test_dependencies_classified(ctx, columns, ncols, nullrows, mask,
                                      all_tested, NULL, &report->dependencies_tested);
    report->dependency_us = siqs_solve_elapsed(ctx, journal_solve, started);
  }
  report->factor_found = ctx->factor_found != 0;
  if (journal_solve) sj_write_solve(ctx->journal, report);
  if (ctx->verbose > 0) {
    char matrix[32], solver[32], dependencies[32];
    const char *method = report->method == SIQS_SOLVE_DENSE ? "dense elimination" :
                         report->method == SIQS_SOLVE_LANCZOS_WIDE ? "Lanczos (all rows)" :
                         "Lanczos";
    siqs_log_duration(solver, sizeof(solver), report->solver_us / 1e6);
    siqs_log_duration(dependencies, sizeof(dependencies), report->dependency_us / 1e6);
    printf("# siqs solve: ");
    if (report->matrix_us > 0) {
      siqs_log_duration(matrix, sizeof(matrix), report->matrix_us / 1e6);
      printf("matrix %s, ", matrix);
    }
    printf("%s %s, dependencies %s", method, solver, dependencies);
    /* Diagnostic verbosity already shows the iteration count for each attempt. */
    if (ctx->verbose > 1 && report->iterations != 0 &&
        (ctx->verbose == 2 || report->attempts > 1)) {
      printf(", %llu iterations", (unsigned long long)report->iterations);
      if (report->attempts > 1) printf(" across %u attempts", report->attempts);
    }
    if (ctx->verbose > 1)
      printf("\n# siqs %u/%u dependencies tested", report->dependencies_tested,
             report->dependencies_returned);
    printf(", %s\n", report->factor_found ? "split found" : "no split");
    fflush(stdout);
  }
  report->matrix_us = 0; /* Charge construction to the first solver call. */
}

#ifdef DMSIQS
static void siqs_report_host_peak_rss(const siqs_ctx_t *ctx, const char *phase) {
  uint64_t peak_rss_bytes;
  if (ctx->distributed == NULL || ctx->verbose <= 2) return;
  if (ds_process_usage(NULL, &peak_rss_bytes) && peak_rss_bytes != 0) {
    printf("# dmsiqs host peak RSS %s: %.1f MiB (process high-water)\n",
           phase, (double)peak_rss_bytes / (1024.0 * 1024.0));
    fflush(stdout);
  }
}
#endif

/* The shared LP collector solves LP-free combinations; other paths use their FB matrix. */
static int siqs_solve(siqs_ctx_t *ctx) {
  unsigned long original_cols, nrows, ncols, i;
  uint32_t block_attempt;
  uint64_t seed, mask = 0;
  uint64_t *nullrows = NULL;
  la_col_t *columns;
  int combined = ctx->lp_combiner != NULL;
  int dense_selected, dense_result = 0, dense_tested = 0;
  int journal_solve = 0;
  int report_solve;
#ifdef DMSIQS
  int release_workers = ds_host_eager_drain(ctx);
#endif
  siqs_solve_report_t report = {0};
  uint64_t started;
#ifdef SIQS_TIMING
  uint64_t timing_start;
#endif
  siqs_tlp_flush(ctx);
  if (ctx->factor_found)
    return 1;
  ctx->matrix_last_count = siqs_relation_count(ctx);
  if (siqs_relation_count(ctx) < SIQS_MATRIX_EXTRA_RELS(ctx))
    return 0;
  /* Seal pending collection before matrix construction/solving. The final
   * relation batch's timestamp must not include the linear algebra time. */
  if (ctx->journal != NULL) sj_flush(ctx);
  if (ctx->verbose > 0) {
    if (ctx->verbose > 1) puts("#");
    printf("# siqs building matrix from %u LP-free relations\n", siqs_relation_count(ctx));
    fflush(stdout);
  }
#ifdef DMSIQS
  journal_solve = ctx->distributed != NULL && ctx->journal != NULL;
  siqs_report_host_peak_rss(ctx, "before matrix construction");
#endif
  report_solve = journal_solve || ctx->verbose > 0;
  started = report_solve ? siqs_solve_clock(ctx, journal_solve) : 0;
#ifdef SIQS_TIMING
  timing_start = ctx->params.bits >= SIQS_TIMING_MIN_BITS ? siqs_timing_now() : 0;
#endif
  /* The retained incidence array amortizes repeated readiness checks while
   * collecting relations, but is dead once a solve begins.  Release it
   * before constructing the matrix; a rare return to collection rebuilds it
   * lazily on the next readiness check. */
  free(ctx->matrix_ready_incidence);
  ctx->matrix_ready_incidence = NULL;
  ctx->matrix_ready_incidence_alloc = 0;
  columns = ctx->lp_combiner != NULL
          ? siqs_lp_combiner_matrix(ctx, &nrows, &ncols)
          : siqs_build_matrix(ctx, &nrows, &ncols);
  original_cols = ncols;
  if (combined && ctx->verbose > 2) {
    uint32_t rows, lp_rows;
    uint64_t entries;
    siqs_lp_combiner_t *s = ctx->lp_combiner;
    siqs_lp_matrix_stats(nrows, ncols, columns, ctx->params.fb_size + 1U,
                         &rows, &lp_rows, &entries);
    printf("# siqs LP combination: %u accepted, rank %u -> %u relations; "
           "%u FB/sign rows, %llu entries, no LP rows\n",
           s->accepted, s->rank, s->cycle_count, rows, (unsigned long long)entries);
    printf("# siqs LP basis: %llu entries, maximum intermediate LP weight %u, %u XORs, %llu replacements\n",
           (unsigned long long)s->basis_entries, s->max_weight,
           s->node_count - s->accepted, (unsigned long long)s->swaps);
    fflush(stdout);
  }
  la_reduce_matrix(&nrows, &ncols, columns, 0);
  if (report_solve) {
    uint32_t rows, lp_rows;
    uint64_t entries;
    siqs_lp_matrix_stats(nrows, ncols, columns, ctx->params.fb_size + 1U,
                         &rows, &lp_rows, &entries);
    if (ctx->verbose > 0) {
      printf("# siqs matrix: %u rows x %lu columns, %llu nonzeros",
             rows, ncols, (unsigned long long)entries);
      if (ctx->verbose > 2 || lp_rows != 0) printf(", %u LP rows", lp_rows);
      putchar('\n');
    }
    report.rows = rows;
    report.columns = ncols;
    report.nonzeros = entries;
  }
#ifdef SIQS_TIMING
  if (timing_start != 0)
    ctx->result->matrix_time += siqs_timing_elapsed(timing_start);
#endif
  if (report_solve)
    report.matrix_us = siqs_solve_elapsed(ctx, journal_solve, started);
#ifdef DMSIQS
  siqs_report_host_peak_rss(ctx, "after matrix reduction");
#endif
  if (ncols == 0) {
    if (ctx->verbose > 0) {
      char matrix[32];
      siqs_log_duration(matrix, sizeof(matrix), report.matrix_us / 1e6);
      printf("# siqs matrix %s, no columns remain after reduction\n", matrix);
    }
    goto solve_cleanup;
  }
  dense_selected = siqs_use_dense_solver(ncols);
  if (dense_selected) {
#ifdef SIQS_TIMING
    timing_start = ctx->params.bits >= SIQS_TIMING_MIN_BITS ? siqs_timing_now() : 0;
#endif
    if (ctx->verbose > 0) {
      puts("# siqs dense elimination using 1 thread");
      fflush(stdout);
    }
    if (report_solve) started = siqs_solve_clock(ctx, journal_solve);
    nullrows = la_dense_nullspace(nrows, ncols, columns, &mask);
#ifdef SIQS_TIMING
    if (timing_start != 0)
      ctx->result->solver_time += siqs_timing_elapsed(timing_start);
#endif
    dense_result = nullrows != NULL;
    if (report_solve) {
      report.method = SIQS_SOLVE_DENSE;
      report.threads = 1;
      report.solver_us = siqs_solve_elapsed(ctx, journal_solve, started);
      siqs_test_and_log_solve(ctx, &report, journal_solve, columns, ncols, nullrows, mask,
                              &dense_tested);
    } else if (dense_result) {
      siqs_test_dependencies_checked(ctx, columns, ncols, nullrows, mask, &dense_tested);
    }
    free(nullrows);
    nullrows = NULL;
  }

  /* Dense elimination returns min(nullity, 64) independent vectors. A
   * verified result with fewer than 64 vectors therefore spans this
   * reduced matrix's kernel. For unit relations, the dependency-to-root
   * map is a homomorphism: if a complete basis gives no further split,
   * neither can another basis of this same kernel. Collect new relations.
   * An exponent-overflow skip does not certify that conclusion.
   * Keep Lanczos for dense failure or a possibly incomplete sample. */
  if (!dense_result ||
      (!ctx->factor_found && (!dense_tested || mask == UINT64_MAX))) {
    for (block_attempt = 0;
         block_attempt < 2 && !ctx->factor_found;
         block_attempt++) {
      seed = siqs_rand64(&ctx->la_rng);
      if (block_attempt != 0 && ctx->verbose > 0) {
        printf("# siqs Lanczos did not refine factors, retrying with all rows\n");
        fflush(stdout);
      }
#ifdef SIQS_TIMING
      timing_start = ctx->params.bits >= SIQS_TIMING_MIN_BITS ? siqs_timing_now() : 0;
#endif
      if (report_solve
#ifdef DMSIQS
          || release_workers
#endif
          ) {
        la_lanczos_stats_t stats;
#ifdef DMSIQS
        if (release_workers)
          nullrows = ds_host_lanczos(ctx, nrows, ncols, columns, seed, &mask,
                                     block_attempt != 0, &stats, &report.solver_us);
        else
#endif
        {
          started = siqs_solve_clock(ctx, journal_solve);
          nullrows = la_block_lanczos_report(nrows, 0, ncols, columns, seed, &mask,
                                             block_attempt != 0, ctx->verbose,
                                             ctx->nthreads, &stats);
          report.solver_us = siqs_solve_elapsed(ctx, journal_solve, started);
        }
        report.method = block_attempt == 0 ? SIQS_SOLVE_LANCZOS : SIQS_SOLVE_LANCZOS_WIDE;
        report.threads = stats.threads;
        report.attempts = stats.attempts;
        report.iterations = stats.iterations;
      } else
#ifdef PSIQS
      if (ctx->nthreads > 1U) {
        nullrows = la_block_lanczos_threaded(nrows, 0, ncols, columns,
                                             seed, &mask,
                                             block_attempt != 0, ctx->verbose,
                                             ctx->nthreads);
      } else
#endif
      if (block_attempt == 0) {
        nullrows = la_block_lanczos(nrows, 0, ncols, columns,
                                    seed, &mask, ctx->verbose);
      } else {
        nullrows = la_block_lanczos_wide(nrows, 0, ncols, columns,
                                         seed, &mask, ctx->verbose);
      }
#ifdef SIQS_TIMING
      if (timing_start != 0)
        ctx->result->solver_time += siqs_timing_elapsed(timing_start);
#endif
#ifdef DMSIQS
      siqs_report_host_peak_rss(ctx, "after Lanczos");
#endif
      if (report_solve)
        siqs_test_and_log_solve(ctx, &report, journal_solve, columns, ncols, nullrows, mask, NULL);
      else if (nullrows != NULL)
        siqs_test_dependencies(ctx, columns, ncols, nullrows, mask);
      free(nullrows);
      nullrows = NULL;
    }
  }
solve_cleanup:
  for (i = 0; i < original_cols; i++)
    free(columns[i].data);
  free(columns);
  return ctx->factor_found;
}

/* Exhaustion may leave new columns in either collector. Small dense solves
 * can still salvage them, but do not launch repeated Lanczos attempts on a
 * sparse matrix whose reduced core is not ready. BIDS already tested its
 * dependencies, and an unchanged batch must never be solved again. */
static void siqs_solve_final_batch(siqs_ctx_t *ctx) {
  uint32_t rows, columns;
  siqs_tlp_flush(ctx);
  if (ctx->use_bids || ctx->factor_found ||
      siqs_relation_count(ctx) <= ctx->matrix_last_count ||
      siqs_relation_count(ctx) < SIQS_MATRIX_EXTRA_RELS(ctx))
    return;
  if (!siqs_use_dense_solver(siqs_relation_count(ctx)) &&
      !siqs_matrix_ready(ctx, &rows, &columns) &&
      (columns == 0 || !siqs_use_dense_solver(columns))) {
    if (ctx->verbose > 0) {
      printf("# siqs skipping final solve: matrix not ready (%u rows, %u columns)\n",
             rows, columns);
      fflush(stdout);
    }
    return;
  }
  ctx->matrix_last_count = siqs_relation_count(ctx);
  (void)siqs_solve(ctx);
}

/*----------------------------------------------------------------------------
 * Collection driver and context lifetime
 *----------------------------------------------------------------------------*/

/* A 24-byte buffer holds every uint64_t decimal value; compact forms are
 * shorter.  Keep exact counts in the final statistics, not each progress line. */
static void siqs_format_progress_count(char *text, uint64_t count) {
  if (count >= UINT64_C(1000000000))
    snprintf(text, 24, "%.1fG", (double)count / 1000000000.0);
  else if (count >= UINT64_C(1000000))
    snprintf(text, 24, "%.1fM", (double)count / 1000000.0);
  else
    snprintf(text, 24, "%llu", (unsigned long long)count);
}

static uint64_t siqs_progress_poly_step(const siqs_ctx_t *ctx,
                                        uint32_t live_workers) {
  uint32_t scale = live_workers / 2U;
  if (scale < 1U)
    scale = 1U;
  return (SIQS_PROGRESS_WORK_INTERVAL * scale
          + ctx->params.half_interval - 1U) / ctx->params.half_interval;
}

/* Check only on the normal reporting schedule and at collection completion.
 * Once per attempt, including solve/collect retries; this informational work
 * milestone is independent of the terminal failure guard. */
static void siqs_print_polynomial_notice(siqs_ctx_t *ctx, uint64_t poly_count) {
  if (!ctx->polynomial_notice_printed &&
      poly_count >
        (uint64_t)SIQS_POLYNOMIAL_NOTICE_PER_FB * ctx->params.fb_size) {
    ctx->polynomial_notice_printed = 1;
    printf("# siqs collection has exceeded %uxFB polynomials\n",
           (unsigned)SIQS_POLYNOMIAL_NOTICE_PER_FB);
    fflush(stdout);
  }
}

static void siqs_progress_snapshot(siqs_ctx_t *ctx, uint64_t poly_count) {
  siqs_progress_snapshot_t *s = &ctx->progress_last;
  s->full = siqs_relation_count(ctx);
  s->smooth = ctx->accepted_smooth;
  s->one_lp = ctx->accepted_one_lp;
  s->two_lp = ctx->accepted_two_lp;
  s->three_lp = ctx->accepted_three_lp;
  s->polynomials = poly_count;
  s->at = siqs_log_now();
}

static uint64_t siqs_accepted_originals(const siqs_ctx_t *ctx) {
  return ctx->accepted_smooth + ctx->accepted_one_lp +
         ctx->accepted_two_lp + ctx->accepted_three_lp;
}

static int siqs_progress_due(siqs_ctx_t *ctx, uint32_t target, uint64_t poly_count,
                             uint64_t diagnostic_step, unsigned interval) {
  double now;
  int report;
  if (ctx->verbose <= 1) return 0;
  now = siqs_log_now();
  report = now - ctx->progress_last.at >= interval ||
    (ctx->verbose > 2 && diagnostic_step != 0 &&
     poly_count - ctx->progress_last.polynomials >= diagnostic_step);
  if (ctx->eta != NULL && (report || now - ctx->eta->sampled_at >= 10.0))
    siqs_eta_sample(ctx->eta, now, siqs_accepted_originals(ctx),
                    siqs_relation_count(ctx), target, ctx->params.max_large_primes);
  return report;
}

static void siqs_print_progress_time(double seconds) {
  static const unsigned scale[] = {3600U, 60U, 1U};
  static const char unit[] = "hms";
  double rounded = floor(seconds + 0.5);
  uint64_t remaining = rounded > 0.0 && rounded < (double)UINT64_MAX
                     ? (uint64_t)rounded : 0;
  const char *separator = "";
  unsigned i;
  for (i = 0; i < 3; ++i) {
    uint64_t amount = remaining / scale[i];
    remaining %= scale[i];
    if (amount != 0 || (i == 2 && separator[0] == '\0')) {
      printf("%s%llu%c", separator, (unsigned long long)amount, unit[i]);
      separator = " ";
    }
  }
}

static const char *siqs_polynomial_label(const siqs_ctx_t *ctx) {
#ifdef DMSIQS
  if (ctx->distributed != NULL) return "accounted polys";
#else
  (void)ctx;
#endif
  return "polys";
}

static void siqs_print_relation_report(siqs_ctx_t *ctx, uint32_t target,
                                       uint64_t poly_count) {
  const siqs_progress_snapshot_t *last = &ctx->progress_last;
  uint64_t originals = siqs_accepted_originals(ctx);
  uint64_t previous_originals = last->smooth + last->one_lp + last->two_lp + last->three_lp;
  uint32_t full = siqs_relation_count(ctx);
  double now = siqs_log_now(), interval = now - last->at;
  double elapsed = now - ctx->collection_started, remaining = -1.0;
  char accepted[24], polys[24];
  siqs_format_progress_count(accepted, originals);
  siqs_format_progress_count(polys, poly_count);
  if (ctx->eta != NULL && originals > previous_originals && full < target)
    remaining = siqs_eta_remaining(ctx->eta, ctx->params.max_large_primes,
        ctx->params.bits, ctx->params.policy_name, ctx->params.policy_first_bits,
        ctx->params.policy_last_bits, target == ctx->params.target_relations,
        ctx->accepted_smooth, target);
  printf("# siqs ");
  siqs_print_progress_time(elapsed);
  if (remaining >= 0.0 && elapsed + remaining < (double)UINT64_MAX) {
    double total = elapsed + remaining;
    double minutes = 60.0 * floor(total / 60.0 + 0.5);
    if (total >= 600.0 && minutes >= floor(elapsed + 0.5)) total = minutes;
    printf(" of est ");
    siqs_print_progress_time(total);
  } else {
    printf(" elapsed");
  }
  printf(". %u/%u LP-free, %s orig, %s %s",
         full, target, accepted, polys, siqs_polynomial_label(ctx));
  if (interval > 0.0)
    printf(". %.1f LP-free/s, %.1f orig/s, %.1f %s/s",
           (full - last->full) / interval, (originals - previous_originals) / interval,
           (poly_count - last->polynomials) / interval, siqs_polynomial_label(ctx));
  if (ctx->verbose > 2 && ctx->tlp != NULL)
    printf(", pending %zu", siqs_tlp_pending_count(ctx));
  if (ctx->verbose > 2)
    printf(", %.0fxFB", (double)poly_count / ctx->params.fb_size);
  putchar('\n');
  if (ctx->verbose > 2) {
    printf("# siqs +rel %llu full, %llu 0LP, %llu 1LP, %llu 2LP, %llu 3LP; +%llu polys\n",
           (unsigned long long)(full - last->full),
           (unsigned long long)(ctx->accepted_smooth - last->smooth),
           (unsigned long long)(ctx->accepted_one_lp - last->one_lp),
           (unsigned long long)(ctx->accepted_two_lp - last->two_lp),
           (unsigned long long)(ctx->accepted_three_lp - last->three_lp),
           (unsigned long long)(poly_count - last->polynomials));
  }
  siqs_progress_snapshot(ctx, poly_count);
  fflush(stdout);
}

static void siqs_collection_begin(siqs_ctx_t *ctx, uint64_t poly_count) {
  if (ctx->verbose <= 0) return;
  siqs_progress_snapshot(ctx, poly_count);
  ctx->collection_started = ctx->progress_last.at;
  ctx->collection_start_originals = siqs_accepted_originals(ctx);
  if (ctx->verbose > 1) {
    if (!ctx->use_bids) {
      if (ctx->eta == NULL) ctx->eta = (siqs_eta_state_t *)malloc(sizeof(*ctx->eta));
      if (ctx->eta != NULL)
        siqs_eta_reset(ctx->eta, ctx->collection_started,
                       ctx->collection_start_originals, siqs_relation_count(ctx),
                       ctx->matrix_next_target, ctx->params.max_large_primes);
    }
    puts("#");
  }
}

static void siqs_collection_end(siqs_ctx_t *ctx, uint32_t target,
                                const char *reason, int inline_solves) {
  char elapsed[32];
  double seconds;
  uint64_t originals;
  const char *phase = ctx->use_bids ? "collection with BIDS" :
                      inline_solves ? "collection and inline solving" : "collection";
  if (ctx->verbose <= 0) return;
  seconds = siqs_log_now() - ctx->collection_started;
  originals = siqs_accepted_originals(ctx);
  siqs_log_duration(elapsed, sizeof(elapsed), seconds);
  printf("# siqs %s %s (%s)", phase, elapsed, reason);
  if (seconds > 0.0)
    printf(", %.1f rels/s", (originals - ctx->collection_start_originals) / seconds);
  if (ctx->verbose > 1) printf("\n# siqs relations ");
  else printf(": ");
  printf("%u/%u LP-free, %llu originals", siqs_relation_count(ctx), target,
         (unsigned long long)originals);
  if (ctx->verbose > 2 && ctx->tlp != NULL)
    printf(", pending %zu", siqs_tlp_pending_count(ctx));
  putchar('\n');
  fflush(stdout);
}

static uint64_t siqs_polynomial_limit(const siqs_parameters_t *p) {
  uint64_t limit;
  if (p->bits > 400U) {
    if (p->half_interval < SIQS_SIEVE_ALIGN ||
        p->half_interval > SIQS_HALF_INTERVAL_MAX)
      croak("SIQS: invalid interval for polynomial budget");
    return UINT64_MAX / (2U * (uint64_t)p->half_interval);
  }
  limit = (uint64_t)p->fb_size * SIQS_MAX_POLYNOMIALS_PER_FB;
  return limit < 1000000U ? 1000000U : limit;
}

static int siqs_relation_target_reached(const siqs_ctx_t *ctx, uint32_t target) {
  return siqs_relation_count(ctx) >= target;
}

/* Through 400 bits, the 512*FB guard is below 2^31 polynomials. Above it,
 * limit * (2M) <= UINT64_MAX bounds all candidate visits. Accepted/split
 * statistics count subsets of those visits, so their increments need no
 * hot checks. M >= 256 also leaves ample u64 headroom for reporting steps
 * and stopped, zero-polynomial families on solve/collect retries. The master
 * owns the u64 totals/budgets; worker counts and Gray indices stay u32.
 * Relation-count scheduling additions still fit u32 under the vector bounds. */
static int siqs_collect_relations(siqs_ctx_t *ctx, siqs_poly_t *poly,
                                  uint32_t target,
                                  uint32_t *next_matrix_check,
                                  uint64_t *family_count,
                                  uint64_t *poly_count) {
  int verbose = ctx->verbose;
  int family_ok, have_next;
  uint32_t check_interval = ctx->params.fb_size / 128;
  uint64_t max_polynomials = siqs_polynomial_limit(&ctx->params);
  uint64_t report_poly_step = siqs_progress_poly_step(ctx, 1U);
  if (check_interval < SIQS_MATRIX_CHECK_MIN)
    check_interval = SIQS_MATRIX_CHECK_MIN;
  if (check_interval > SIQS_MATRIX_CHECK_MAX)
    check_interval = SIQS_MATRIX_CHECK_MAX;

  for (;;) {
    if (ctx->factor_found)
      break;
    if (ctx->inline_matrix_solves) {
      if (ctx->matrix_next_target > ctx->matrix_target_limit)
        break;
      target = ctx->matrix_next_target;
    }
    if (siqs_relation_target_reached(ctx, target))
      break;

    /* A ready matrix may use the last permitted polynomial. If its solve
     * fails, re-entry must not start another family past the work guard. */
    if (*poly_count >= max_polynomials)
      return 0;

    family_ok = siqs_new_family(ctx, poly);
    if (!family_ok) {
      if (verbose > 0)
        siqs_print_polynomial_notice(ctx, *poly_count);
      return 0;
    }
    (*family_count)++;
    for (;;) {
      siqs_sieve_polynomial(ctx, poly);
      (*poly_count)++;

      if (ctx->inline_matrix_solves) {
        target = ctx->matrix_next_target;
        if (ctx->factor_found || target > ctx->matrix_target_limit)
          break;
      }

      if (!ctx->inline_matrix_solves &&
          siqs_relation_count(ctx) >= *next_matrix_check) {
        uint32_t core_rows, core_cols;
        int ready = siqs_matrix_ready(ctx, &core_rows, &core_cols);
        if (ready && verbose > 0)
          siqs_print_polynomial_notice(ctx, *poly_count);
        siqs_print_matrix_readiness(ctx, core_rows, core_cols, ready);
        *next_matrix_check = siqs_relation_count(ctx) + check_interval;
        if (ready) {
          return 1;
        }
      }
      if (siqs_progress_due(ctx, target, *poly_count, report_poly_step, SIQS_PROGRESS_SECONDS)) {
        siqs_print_polynomial_notice(ctx, *poly_count);
        siqs_print_relation_report(ctx, target, *poly_count);
      }
      if (*poly_count >= max_polynomials) {
        if (verbose > 0)
          siqs_print_polynomial_notice(ctx, *poly_count);
        return 0;
      }
      if (siqs_relation_target_reached(ctx, target) || ctx->factor_found)
        break;

      have_next = siqs_next_B(ctx, poly);
      if (!have_next)
        break;
    }

  }
  if (verbose > 0)
    siqs_print_polynomial_notice(ctx, *poly_count);
  return ctx->inline_matrix_solves
       ? ctx->factor_found
       : siqs_relation_target_reached(ctx, target) || ctx->factor_found;
}

/* BIDS owns the serial relation stream. FB remains the reporting reference.
 * FB+1+SIQS_BIDS_EXTRA_RELS requests a stop in collection: candidates from the
 * current polynomial can still contribute relations beyond that budget.
 * Completion or source exhaustion also ends collection. There is no
 * matrix-readiness scan or periodic batch-solver request. */
static void siqs_collect_bids(siqs_ctx_t *ctx, siqs_poly_t *poly,
                               uint64_t *families, uint64_t *polynomials) {
  uint64_t max_polynomials = siqs_polynomial_limit(&ctx->params);
  uint64_t report_step = siqs_progress_poly_step(ctx, 1U);
  while (!ctx->factor_found && !ctx->bids_stop) {
    if (*polynomials >= max_polynomials || !siqs_new_family(ctx, poly)) break;
    (*families)++;
    for (;;) {
      siqs_sieve_polynomial(ctx, poly);
      (*polynomials)++;
      if (siqs_progress_due(ctx, ctx->params.fb_size, *polynomials, report_step, SIQS_PROGRESS_SECONDS)) {
        siqs_print_polynomial_notice(ctx, *polynomials);
        siqs_print_relation_report(ctx, ctx->params.fb_size, *polynomials);
      }
      if (ctx->factor_found || ctx->bids_stop || *polynomials >= max_polynomials)
        break;
      if (!siqs_next_B(ctx, poly)) break;
    }
  }
  if (ctx->verbose > 0) siqs_print_polynomial_notice(ctx, *polynomials);
}

static void siqs_ctx_init_base(siqs_ctx_t *ctx, const mpz_t original,
                               const mpz_t n, siqs_factor_array_t *result,
                               int verbose) {
  memset(ctx, 0, sizeof(*ctx));
  ctx->original_n = original;
  ctx->result = result;
  ctx->journal = result->journal;
  ctx->nthreads = 1;
  ctx->verbose = verbose;
  mpz_init_set(ctx->n, n);
  mpz_init(ctx->kn);
  mpz_init(ctx->eval.y);
  mpz_init(ctx->eval.q);
  mpz_init(ctx->eval.rest);
  mpz_init(ctx->tlp_upper);
}

static void siqs_ctx_init(siqs_ctx_t *ctx, const mpz_t original,
                          const mpz_t n, siqs_factor_array_t *result,
                          const siqs_policy_band_t *profile, int verbose) {
  uint64_t seed;
  siqs_ctx_init_base(ctx, original, n, result, verbose);
  siqs_select_parameters(&ctx->params, n, profile);
  seed = (uint64_t)mpz_fdiv_ui(n, 4294967291UL);
  seed ^= (uint64_t)mpz_fdiv_ui(n, 4294967279UL) << 32;
  seed ^= (uint64_t)ctx->params.bits << 17;
  /* A selection must not depend on how many candidate cofactors a parameter
   * variant happens to split.  Domain-separated streams make fixed-family
   * comparisons use the same A sequence and keep Lanczos independent too. */
  ctx->poly_rng.state = siqs_mix64(seed);
  ctx->cofactor_rng.state = siqs_mix64(
      seed ^ UINT64_C(0x6a09e667f3bcc909));
  ctx->la_rng.state = siqs_mix64(
      seed ^ UINT64_C(0xbb67ae8584caa73b));
  ctx->multiplier = siqs_choose_multiplier(
      n, ctx->params.fb_size, ctx->params.multiplier_refine_divisor);
  mpz_mul_ui(ctx->kn, n, ctx->multiplier);
  ctx->params.poly_d = mpz_fdiv_ui(ctx->kn, 8) == 1 ? 2U : 1U;
  if (ctx->params.poly_d == 2 && mpz_fdiv_ui(ctx->kn, 8) != 1)
    croak("SIQS: d=2 polynomial requires kN congruent to 1 modulo 8");
}

static uint64_t siqs_bound_product(uint64_t a, uint64_t b, uint64_t maximum) {
  return b != 0 && a > maximum / b ? maximum : a * b;
}

static uint64_t siqs_scaled_bound(uint64_t base, double multiplier,
                                  uint64_t maximum) {
  double value;
  /* Callers validate finite, nonnegative multipliers once per input. */
  if (base == 0 || multiplier == 0.0)
    return 0;
  /* In particular, (double)UINT64_MAX may round to 2^64.  Saturate before
   * any conversion, and preserve exact products for integral K values. */
  if (multiplier >= (double)maximum)
    return maximum;
  if (multiplier == floor(multiplier))
    return siqs_bound_product(base, (uint64_t)multiplier, maximum);
  value = (double)base * multiplier;
  return value >= (double)maximum ? maximum : (uint64_t)value;
}

static void siqs_set_large_prime_bounds(siqs_ctx_t *ctx) {
  uint64_t pmax = ctx->largest_fb_prime;
  siqs_parameters_t *p = &ctx->params;
  if (pmax == 0 || pmax > UINT32_MAX ||
      (p->max_large_primes < 1 || p->max_large_primes > 3) ||
      !(p->lp_multiplier >= 1.0 && p->lp_multiplier <= DBL_MAX) ||
      !(p->residual_multiplier >= 0.0 && p->residual_multiplier <= DBL_MAX))
    croak("SIQS: invalid large-prime bound parameters");

  p->large_prime_bound = siqs_scaled_bound(pmax, p->lp_multiplier, SIQS_LP_MAX);
  if (p->residual_multiplier != 0.0) {
    uint64_t base = p->max_large_primes >= 2 ? pmax * pmax : pmax;
    p->smooth_bound = siqs_scaled_bound(base, p->residual_multiplier,
                                      SIQS_RESIDUAL_PRODUCT_MAX);
  } else {
    /* Coupled R follows the final LP, including its policy cap. */
    p->smooth_bound = p->max_large_primes >= 2
        ? siqs_bound_product(p->large_prime_bound, pmax, SIQS_RESIDUAL_PRODUCT_MAX)
        : p->large_prime_bound;
  }

  /* Apply the row scale after resolving R2, preserving LP caps and integer
   * rounding. Integral scales use exact products in siqs_scaled_bound. */
  if (p->r2_scale != 0.0 && p->r2_scale != 1.0)
    p->smooth_bound = siqs_scaled_bound(p->smooth_bound, p->r2_scale,
                                      SIQS_RESIDUAL_PRODUCT_MAX);

  if (p->max_large_primes == 3)
    siqs_tlp_set_bounds(ctx);

  /* The exact candidate postfilter must accept the complete residual range. */
  p->sieve_hit_bound = p->sieve_hit_bound_nominal;
  if (p->sieve_hit_bound < p->sieve_hit_residual_multiplier * (double)p->smooth_bound)
    p->sieve_hit_bound = p->sieve_hit_residual_multiplier * (double)p->smooth_bound;
  if (p->max_large_primes == 3 && p->sieve_hit_bound < 2.0 * p->tlp_smooth_bound)
    p->sieve_hit_bound = 2.0 * p->tlp_smooth_bound;
}

/* Allocate polynomial/evaluation scratch, also used by private workers. */
static void siqs_cache_sieve_weight_ends(siqs_ctx_t *ctx) {
  uint32_t i, end = ctx->params.fb_size;
  /* A q1 polynomial can set new weights on every family. */
  if (ctx->params.q_count <= 1 || end < SIQS_ONE_HIT_LOCAL_MIN_PRIMES)
    return;
#ifdef DMSIQS
  /* Local weights are monotone by construction. Check received weights
   * before using the same run lookup on a remote worker. */
  if (ctx->distributed_worker) {
    for (i = 1; i < end; i++)
      if (ctx->sieve_logp[i] < ctx->sieve_logp[i - 1U])
        return;
  }
#endif
  ctx->sieve_weight_end = (uint32_t *)siqs_calloc(
      SIQS_SIEVE_SCORE_TOP, sizeof(*ctx->sieve_weight_end));
  for (i = 0; i < end; ) {
    uint32_t next = siqs_next_sieve_weight(ctx, i);
    ctx->sieve_weight_end[ctx->sieve_logp[i]] = next;
    i = next;
  }
}

static void siqs_workspace_allocate(siqs_ctx_t *ctx) {
  if (!ctx->shared_fb_tables) {
    uint32_t i;
    int have_scores = ctx->saved_policy_name != NULL;
#ifdef DMSIQS
    have_scores |= ctx->distributed_worker;
#endif
    ctx->prime = (uint32_t *)siqs_malloc(
        siqs_array_size(ctx->params.fb_size, sizeof(uint32_t)));
    ctx->sieve_logp = (uint8_t *)siqs_malloc(ctx->params.fb_size);
    ctx->fb_reciprocal = (uint32_t *)siqs_malloc(
        siqs_array_size(ctx->params.fb_size, sizeof(uint32_t)));
    if (!have_scores)
      siqs_set_log_weights(ctx);
    for (i = 0; i < ctx->params.fb_size; i++) {
      ctx->prime[i] = ctx->fb[i].p;
      ctx->sieve_logp[i] = ctx->fb[i].logp;
      ctx->fb_reciprocal[i] =
          (uint32_t)(UINT64_C(0x100000000) / ctx->prime[i]);
    }
    if (!have_scores)
      siqs_select_sieve_score_mode(ctx);
    siqs_cache_sieve_weight_ends(ctx);
  }
  ctx->fb_in_a = (uint8_t *)siqs_calloc(ctx->params.fb_size, 1U);
  ctx->root1 = (uint32_t *)siqs_malloc(
      siqs_array_size(ctx->params.fb_size, sizeof(uint32_t)));
  ctx->root2 = (uint32_t *)siqs_malloc(
      siqs_array_size(ctx->params.fb_size, sizeof(uint32_t)));
  ctx->sieve_length = 2 * ctx->params.half_interval;
  {
    size_t sieve_alloc = siqs_array_size(ctx->sieve_length, 2U);
    size_t pmax_alloc = (size_t)ctx->fb[ctx->params.fb_size - 1U].p + 1U;
    if (sieve_alloc < pmax_alloc)
      sieve_alloc = pmax_alloc;
    ctx->sieve = (uint8_t *)siqs_calloc(siqs_size_add(sieve_alloc, 8U), 1U);
  }
  /* Residual-first collection consumes candidate lists without resieving. */
#if SIQS_RESIDUAL_FIRST
  if (!ctx->residual_first)
#endif
  {
    ctx->candidate_at = (uint16_t *)siqs_calloc(ctx->sieve_length,
                                                sizeof(uint16_t));
    ctx->resieve_one_subtract_index = 0;
    while (ctx->resieve_one_subtract_index < ctx->params.fb_size &&
           ctx->prime[ctx->resieve_one_subtract_index] <=
               ctx->params.half_interval)
      ctx->resieve_one_subtract_index++;
    ctx->resieve_identity_index = ctx->resieve_one_subtract_index;
    while (ctx->resieve_identity_index < ctx->params.fb_size &&
           ctx->prime[ctx->resieve_identity_index] < ctx->sieve_length)
      ctx->resieve_identity_index++;
    if (!ctx->shared_fb_tables && ctx->params.max_large_primes == 3) {
      ctx->resieve_model = (siqs_resieve_model_t *)siqs_malloc(
          sizeof(*ctx->resieve_model));
      if (!siqs_resieve_model_init(ctx->resieve_model, ctx->prime,
            ctx->params.sieve_start, ctx->params.fb_size, ctx->sieve_length,
            ctx->params.half_interval))
        croak("SIQS: cannot initialize resieve dispatch model");
    }
  }
  /* Only the collector materializes cycles and evaluates dependencies. */
  if (!ctx->buffer_relations) {
    uint32_t rows = ctx->params.fb_size + 1;
    ctx->factor_row_alloc = rows;
    ctx->factor_counts = (uint32_t *)siqs_calloc(rows, sizeof(uint32_t));
    ctx->factor_touched = (uint32_t *)siqs_malloc(
        siqs_array_size(rows, sizeof(uint32_t)));
  }
  siqs_block_workspace_allocate(ctx);
}

static int siqs_ctx_allocate(siqs_ctx_t *ctx) {
  if (ctx->saved_policy_name == NULL) {
    if (!siqs_build_factor_base(ctx))
      return 0;
    siqs_set_large_prime_bounds(ctx);
  }
#if SIQS_RESIDUAL_FIRST
  ctx->residual_first = ctx->params.max_large_primes == 3 && !ctx->buffer_relations;
#endif
  siqs_workspace_allocate(ctx);
  if (!ctx->buffer_relations && !ctx->use_bids &&
      ctx->params.max_large_primes >= 2)
    siqs_lp_combiner_init(ctx);
  if (ctx->params.max_large_primes == 3) {
#ifdef DMSIQS
    if (ctx->distributed == NULL)
#endif
    {
      siqs_tlp_init(ctx);
#if SIQS_RESIDUAL_FIRST
      siqs_rf_init(ctx);
#endif
    }
  }
  else if (siqs_use_one_lp_relation_path(ctx))
    siqs_one_lp_init(&ctx->one_lp);
  else if (ctx->lp_combiner == NULL)
    siqs_graph_init(&ctx->graph);
  siqs_hashset_init(&ctx->relation_hashes, ctx->params.fb_size * 4);
  siqs_hashset_init(&ctx->a_hashes, 1024);
  return 1;
}

static void siqs_ctx_clear(siqs_ctx_t *ctx) {
  uint32_t i;
#if SIQS_ONE_HIT_WINDOWS
  for (unsigned g = 0; g < SIQS_WINDOW_STATES; ++g)
    free(ctx->root_window.lists[g].hits);
#endif
#if SIQS_RESIDUAL_FIRST
  siqs_rf_clear(ctx);
#endif
  for (i = 0; i < ctx->raw_count; i++)
    siqs_raw_relation_free(ctx, ctx->raw[i]);
  for (i = 0; i < ctx->full_count; i++) {
    if (ctx->lp_combiner != NULL) mpz_clear(ctx->full[i]->y);
    else siqs_full_relation_free(ctx->full[i]);
  }
  free(ctx->raw);
  free(ctx->full);
  free(ctx->eta);
  siqs_bids_free(ctx->bids);
  if (!ctx->shared_fb_tables) {
    siqs_tlp_policy_clear(ctx);
    if (ctx->resieve_model != NULL) {
      siqs_resieve_model_clear(ctx->resieve_model);
      free(ctx->resieve_model);
    }
    free(ctx->fb);
    free(ctx->prime);
    free(ctx->sieve_logp);
    free(ctx->sieve_weight_end);
    free(ctx->fb_reciprocal);
  }
  free(ctx->fb_in_a);
  free(ctx->root1);
  free(ctx->root2);
  if (ctx->block_prime_count != 0) {
    free(ctx->block_root1);
    free(ctx->block_root2);
    free(ctx->block_step);
  }
  free(ctx->sieve);
  free(ctx->candidate_at);
  free(ctx->candidate_at_wide);
  free(ctx->candidates);
  free(ctx->hits);
  free(ctx->eval.factors);
  free(ctx->factor_counts);
  free(ctx->factor_touched);
  free(ctx->matrix_ready_incidence);
  siqs_one_lp_clear(ctx);
  siqs_raw_arena_clear(&ctx->raw_arena);
  siqs_graph_clear(&ctx->graph);
  siqs_tlp_clear(ctx);
  siqs_lp_combiner_clear(ctx);
  siqs_hashset_clear(&ctx->relation_hashes);
  siqs_hashset_clear(&ctx->a_hashes);
  mpz_clear(ctx->eval.y);
  mpz_clear(ctx->eval.q);
  mpz_clear(ctx->eval.rest);
  mpz_clear(ctx->tlp_upper);
  mpz_clear(ctx->n);
  mpz_clear(ctx->kn);
  free(ctx->saved_policy_name);
  memset(ctx, 0, sizeof(*ctx));
}


/* One policy attempt has three collection/solve paths:
 *   BIDS: process dependencies as full relations arrive, without a final
 *         batch solve. Collection can be serial or threaded.
 *   Inline: tiny non-BIDS matrices are solved while consuming candidates.
 *   Batch: collect to readiness/target, solve, and on a miss request more
 *          columns before trying again. matrix_last_count prevents a blind
 *          retry; the final solve needs untested columns and, for a sparse
 *          matrix, a ready reduced core.
 *
 * Source exhaustion, work/relation budgets and an uncertified BIDS state
 * can end an attempt without completing the partition. Any useful splits
 * remain in ctx->result. BIDS records partial progress separately while
 * continuing collection, then restores factor_found before returning.
 * Thus a true return means progress, not necessarily a fully prime result. */
#include "siqs_journal_inc.c"

static int siqs_run(siqs_ctx_t *ctx) {
  siqs_poly_t poly;
  uint64_t family_count = 0, poly_count = 0;
  uint32_t target_limit = ctx->params.fb_size + 1 + SIQS_MAX_EXTRA_RELS;
  /* Small exact matrices need only a modest supply of new dependencies after
   * a rare trivial first result.  FB/16 with an eight-relation floor is
   * cheaper than FB/4; only two of 90,000 audited low-bit inputs needed a
   * third small batch. */
  uint32_t retry_batch = ctx->params.fb_size / 16;
  uint32_t next_matrix_check = ctx->params.fb_size
                             - ctx->params.fb_size / 4;
  int verbose = ctx->verbose;
  int threaded;
  double run_started = verbose > 0 ? siqs_log_now() : 0;
  if (ctx->params.max_large_primes == 3) target_limit = UINT32_MAX - 1024U;
#ifdef DMSIQS
  /* A fleet can deliver more than the local retry allowance while draining.
   * Distributed retries already share the journaled polynomial budget. */
  if (ctx->distributed != NULL && ctx->params.max_large_primes == 2)
    target_limit = UINT32_MAX - 1024U;
#endif
  if (retry_batch < 8)
    retry_batch = 8;
  if (retry_batch > SIQS_MATRIX_RETRY_BATCH_MAX)
    retry_batch = SIQS_MATRIX_RETRY_BATCH_MAX;
  if (next_matrix_check < 256)
    next_matrix_check = 256;
  ctx->inline_matrix_solves = ctx->params.q_count == 1 ||
      ctx->params.bits <= SIQS_INLINE_MATRIX_Q2_MAX_BITS;
  threaded = ctx->nthreads > 1 && !ctx->inline_matrix_solves &&
             ctx->params.bits > PSIQS_SERIAL_MAX_BITS;
  ctx->matrix_next_target = ctx->params.target_relations;
  ctx->matrix_last_count = 0;
  ctx->matrix_retry_batch = retry_batch;
  ctx->matrix_target_limit = target_limit;
  ctx->use_bids = siqs_bids_enabled(ctx);
  ctx->bids_cap = ctx->params.fb_size + 1U + SIQS_BIDS_EXTRA_RELS;
  if (ctx->use_bids) ctx->inline_matrix_solves = 0;

  if (!siqs_ctx_allocate(ctx)) {
    return ctx->factor_found;
  }
  siqs_poly_init(ctx, &poly);

  if (verbose > 0) {
#ifdef DMSIQS
    if (ctx->distributed != NULL)
      printf("# dmsiqs remote collection, up to %u solver threads\n", (unsigned)ctx->nthreads);
    else
#endif
    if (ctx->nthreads > 1) {
      if (threaded)
        printf("# psiqs %u workers, asynchronous family collection\n",
               (unsigned)ctx->nthreads);
      else
        printf("# psiqs serial collection\n");
    }
    gmp_printf("# siqs trying %Zd (%u bits)\n", ctx->n, ctx->params.bits);
    printf("# siqs %u-LP, policy [%u-%u], q %u, FB %u, M %u\n",
           ctx->params.max_large_primes,
           ctx->params.policy_first_bits, ctx->params.policy_last_bits,
           ctx->params.q_count, ctx->params.fb_size, ctx->params.half_interval);
    printf("# siqs mult %lu, d %u, LP %llu, %s %llu, pmin %u, pmax %u\n",
           ctx->multiplier, ctx->params.poly_d,
           (unsigned long long)ctx->params.large_prime_bound,
           ctx->params.max_large_primes == 3 ? "R2" : "R",
           (unsigned long long)ctx->params.smooth_bound,
           ctx->fb[ctx->params.sieve_start].p, ctx->largest_fb_prime);
    if (ctx->params.max_large_primes == 3)
      gmp_printf("# siqs 3LP R3 %Zd, prime cutoff %u\n",
                 ctx->tlp_upper, ctx->params.tlp_cutoff);
    if (ctx->block_prime_count != 0
#ifdef DMSIQS
        && ctx->distributed == NULL
#endif
        )
      printf("# siqs block sieve %u bytes (max %u)\n",
             ctx->block_length, (unsigned)SIQS_SIEVE_BLOCK_SIZE);
    if (verbose > 2) {
      printf("# siqs policy %s, sieve init %u\n",
             ctx->params.policy_name, (unsigned)ctx->params.sieve_initial);
      if (ctx->saved_policy_name == NULL &&
          (ctx->params.fb_scale != 1.0 || ctx->params.lp_scale != 1.0 ||
           ctx->params.r2_scale != 1.0))
        printf("# siqs policy scales: FB x%.9g, K_L x%.9g, derived R2 x%.9g\n",
               ctx->params.fb_scale, ctx->params.lp_scale, ctx->params.r2_scale);
    }
    if (verbose > 2 && ctx->tlp != NULL) {
#if SIQS_RESIDUAL_FIRST
      if (ctx->rf != NULL)
        printf("# siqs 3LP batch sizes: FB %zu, LP %zu, %u initial job slots (max %u)\n",
               ctx->rf->fb_capacity, ctx->rf->lp_capacity, ctx->rf->job_count, ctx->rf->job_limit);
      else
#endif
        printf("# siqs 3LP batch size %zu\n", ctx->tlp->capacity);
    }
    if (ctx->params.bits > 400U)
      printf("# siqs over 400 bits: polynomial guard %uxFB => %.1fMxFB (max allowed).\n",
             SIQS_MAX_POLYNOMIALS_PER_FB,
             (double)siqs_polynomial_limit(&ctx->params)/ctx->params.fb_size/1000000.0);
    fflush(stdout);
  }

  if (sj_attach(ctx, &poly, &family_count, &poly_count))
    goto journal_cleanup;
  sj_begin_attempt(ctx);
  /* A replay can already contain an entire inline matrix batch. Unlike live
   * candidate evaluation, replay has not run that inline solve yet. */
  if (ctx->journal != NULL && !ctx->use_bids && ctx->inline_matrix_solves &&
      siqs_relation_count(ctx) >= ctx->matrix_next_target && !ctx->factor_found) {
    ctx->matrix_last_count = siqs_relation_count(ctx);
    if (!siqs_solve(ctx))
      ctx->matrix_next_target = siqs_relation_count(ctx) + retry_batch;
  }

  if (ctx->use_bids) {
    siqs_collection_begin(ctx, poly_count);
#ifdef PSIQS
    if (threaded)
      (void)psiqs_collect_relations(ctx, &poly, ctx->params.fb_size,
                                   &next_matrix_check, &family_count, &poly_count);
    else
#endif
      siqs_collect_bids(ctx, &poly, &family_count, &poly_count);
    siqs_collection_end(ctx, ctx->params.fb_size,
                        ctx->factor_found ? "split found" :
                        ctx->bids_stop == SIQS_BIDS_BUDGET ? "relation budget reached" :
                        ctx->bids_stop == SIQS_BIDS_UNCERTIFIED ? "uncertified state" :
                        "source or work limit reached", 1);
    /* Exhaustion, the relation budget, or an uncertified BIDS state ends
     * this attempt. Retain useful factors; do not re-solve this matrix. */
  } else if (ctx->inline_matrix_solves) {
    siqs_collection_begin(ctx, poly_count);
    (void)siqs_collect_relations(ctx, &poly, ctx->matrix_next_target,
                                 &next_matrix_check, &family_count, &poly_count);
    siqs_collection_end(ctx, ctx->matrix_next_target,
                        ctx->factor_found ? "split found" : "collection ended", 1);
  } else {
    /* A replayed retry uses the same readiness threshold as a live retry. */
    if (ctx->matrix_next_target != ctx->params.target_relations)
      next_matrix_check = ctx->matrix_next_target;
    while (!ctx->factor_found && ctx->matrix_next_target <= target_limit) {
      uint32_t target = ctx->matrix_next_target, collected_count;
      int collected, can_solve;
#ifdef SIQS_TIMING
      uint64_t collector_cpu_start = ctx->params.bits >= SIQS_TIMING_MIN_BITS
                                  ? siqs_timing_cpu_now() : 0;
#endif
      siqs_collection_begin(ctx, poly_count);
#ifdef DMSIQS
      if (ctx->distributed != NULL)
        collected = ds_collect_relations(
            ctx, &poly, target, &next_matrix_check, &family_count, &poly_count);
      else
#endif
#ifdef PSIQS
      if (threaded)
        collected = psiqs_collect_relations(
            ctx, &poly, target, &next_matrix_check, &family_count, &poly_count);
      else
#endif
        collected = siqs_collect_relations(
            ctx, &poly, target, &next_matrix_check, &family_count, &poly_count);
      siqs_collection_end(ctx, target,
                          ctx->factor_found ? "split found" :
                          siqs_relation_target_reached(ctx, target) ? "target reached" :
                          collected ? "matrix ready" :
                          poly_count >= siqs_polynomial_limit(&ctx->params) ? "work limit reached" :
                          "collection ended", 0);
#ifdef SIQS_TIMING
      if (collector_cpu_start)
        ctx->result->profile.collector_cpu_us += siqs_timing_cpu_now() - collector_cpu_start;
#endif
      /* Exhaustion can leave an already-ready matrix after a failed solve.
       * LP basis replacements preserve old cycle roots, so a retry needs at
       * least one newly completed combination. */
      can_solve = collected && !ctx->factor_found && siqs_relation_count(ctx) > ctx->matrix_last_count;
      if (can_solve && !siqs_solve(ctx)) {
        /* Anchor the retry to the matrix we just tried. A deferred drain
         * can contribute to the new target, including after journal replay. */
        collected_count = ctx->matrix_last_count;
        ctx->matrix_next_target = collected_count > target_limit - retry_batch
                                ? target_limit + 1U : collected_count + retry_batch;
#ifdef DMSIQS
        /* A retry can start from saved relations without another drain. */
        if (ctx->distributed != NULL) sj_flush(ctx);
#endif
      }
#ifdef DMSIQS
      if (ctx->distributed != NULL)
        ds_host_finish_collection(ctx, &family_count, &poly_count);
#endif
      if (!can_solve || ctx->factor_found || ctx->matrix_next_target > target_limit)
        break;
      next_matrix_check = ctx->matrix_next_target;
      if (verbose > 0)
        printf("# siqs collecting more relations for a retry (target %u)\n",
               ctx->matrix_next_target);
    }
  }
  if (ctx->use_bids && ctx->verbose > 2) {
    const siqs_bids_t *s = ctx->bids;
    const char *reason = ctx->factor_found ? "complete"
        : ctx->bids_stop == SIQS_BIDS_BUDGET ? "relation budget exhausted"
        : ctx->bids_stop == SIQS_BIDS_UNCERTIFIED ? "uncertified state"
        : "source or work limit exhausted";
    printf("# siqs BIDS: %u relations processed, rank %u/%u, %u dependenc%s "
           "(%u trivial, %u nontrivial, %u uncertified)\n",
           s ? s->processed : 0U, s ? s->rank : 0U, ctx->params.fb_size+1U,
           s ? s->dependencies : 0U,
           s && s->dependencies == 1U ? "y" : "ies", s ? s->trivial : 0U,
           s ? s->useful : 0U, s ? s->unknown : 0U);
    if (s && s->partial > 0)
      printf("# siqs BIDS: %u partial refinements\n", s->partial);
    printf("# siqs BIDS: %s.  %u relations received", reason, siqs_relation_count(ctx));
    if (siqs_relation_count(ctx) > ctx->bids_cap)
      printf(" (%u more than cap)\n", siqs_relation_count(ctx) - ctx->bids_cap);
    else if (siqs_relation_count(ctx) > ctx->params.target_relations)
      printf(" (%u above batch target)\n", siqs_relation_count(ctx) - ctx->params.target_relations);
    else if (siqs_relation_count(ctx) < ctx->params.target_relations)
      printf(" (%u below batch target)\n", ctx->params.target_relations - siqs_relation_count(ctx));
    else
      printf(" (same as batch target)\n");
  }
  if (ctx->bids != NULL && ctx->bids->progress)
    ctx->factor_found = 1;
  if (!ctx->factor_found && verbose > 0 &&
      poly_count >= siqs_polynomial_limit(&ctx->params)) {
    printf("# siqs polynomial guard reached: %llu/%llu polynomials (%.1fxFB); stopping collection\n",
           (unsigned long long)poly_count,
           (unsigned long long)siqs_polynomial_limit(&ctx->params),
           (double)poly_count / ctx->params.fb_size);
    fflush(stdout);
  }
  siqs_tlp_flush(ctx);
  siqs_solve_final_batch(ctx);
  if (verbose > 0) {
#ifdef DMSIQS
    if (ctx->distributed != NULL)
      printf("# dmsiqs %llu %s, %llu accounted polynomials, %u LP-free relations\n",
             (unsigned long long)family_count,
             ctx->journal != NULL ? "families selected" : "families with confirmed work",
             (unsigned long long)poly_count, siqs_relation_count(ctx));
    else
#endif
      printf("# siqs used %llu families, %llu polynomials, %llu candidates, "
             "%u LP-free relations\n",
             (unsigned long long)family_count, (unsigned long long)poly_count,
             (unsigned long long)ctx->total_candidates, siqs_relation_count(ctx));
    printf("# siqs accepted %llu smooth, %llu one-LP",
           (unsigned long long)ctx->accepted_smooth,
           (unsigned long long)ctx->accepted_one_lp);
    if (ctx->params.max_large_primes >= 2)
      printf(", %llu two-LP", (unsigned long long)ctx->accepted_two_lp);
    if (ctx->params.max_large_primes == 3)
      printf(", %llu three-LP", (unsigned long long)ctx->accepted_three_lp);
    putchar('\n');
  }
  if (verbose > 0 && ctx->split_attempts != 0) {
    printf("# siqs %scofactor splits: %llu tried",
           ctx->params.max_large_primes == 3 ? "R2 " : "",
           (unsigned long long)ctx->split_attempts);
    if (ctx->split_square != 0)
      printf(", %llu usable squares", (unsigned long long)ctx->split_square);
    if (ctx->split_siqs != 0)
      printf(", %llu usable via SIQS", (unsigned long long)ctx->split_siqs);
    if (ctx->split_squfof != 0)
      printf(", %llu usable via SQUFOF", (unsigned long long)ctx->split_squfof);
    if (ctx->split_ecm != 0)
      printf(", %llu usable via ECM", (unsigned long long)ctx->split_ecm);
    printf(", %llu unsplit, %llu rejected splits\n",
           (unsigned long long)ctx->split_fail, (unsigned long long)ctx->split_rejected);
  }
  if (verbose > 1 && ctx->lp_combiner != NULL)
    printf("# siqs LP combination rank %u across %u labels\n",
           ctx->lp_combiner->rank, ctx->lp_combiner->label_count);
  if (verbose > 2 && ctx->tlp != NULL) {
    printf("# siqs 3LP batches: %llu queued, %llu batches; GCD one/proper/whole %llu/%llu/%llu; complete/reject %llu/%llu\n",
        (unsigned long long)ctx->tlp_candidates, (unsigned long long)ctx->tlp_batches,
        (unsigned long long)ctx->tlp_gcd_one,
        (unsigned long long)ctx->tlp_gcd_proper, (unsigned long long)ctx->tlp_gcd_whole,
        (unsigned long long)ctx->tlp_completed, (unsigned long long)ctx->tlp_rejected);
    printf("# siqs 3LP cofactor work (this invocation): R2 attempts/resolved/rejected/fallback %llu/%llu/%llu/%llu; exact gap rejected %llu\n",
        (unsigned long long)ctx->tlp_r2_attempts,
        (unsigned long long)ctx->tlp_r2_resolved,
        (unsigned long long)ctx->tlp_r2_rejected,
        (unsigned long long)ctx->tlp_r2_fallback,
        (unsigned long long)ctx->tlp_gap_rejected);
  }
#if SIQS_RESIDUAL_FIRST
  if (verbose > 2 && ctx->rf != NULL)
    printf("# siqs residual-first: %llu norms, %llu jobs (%llu short), %llu recovered rows; peak active %u/%u, allocated %u slots\n",
        (unsigned long long)ctx->rf->inputs_done,
        (unsigned long long)ctx->rf->jobs_done,
        (unsigned long long)ctx->rf->short_jobs,
        (unsigned long long)ctx->rf->recovered,
        siqs_rf_read_counter(ctx->rf, &ctx->rf->peak_active_jobs), ctx->rf->job_limit, ctx->rf->job_count);
#endif
#ifdef DMSIQS
  if (ctx->distributed != NULL && ctx->factor_found) ctx->distributed->failed = 0;
  if (ctx->distributed != NULL && ctx->distributed->failed)
    sj_flush(ctx);
  else
#endif
    sj_end_attempt(ctx);
journal_cleanup:
  if (verbose > 0) {
    char elapsed[32];
    siqs_log_duration(elapsed, sizeof(elapsed), siqs_log_now() - run_started);
    printf("# siqs wall time %s\n", elapsed);
  }
  siqs_poly_clear(ctx, &poly);
  return ctx->factor_found;
}

/* Run one complete attempt with either a recorded setup or a new policy. */
static int siqs_try_policy(const mpz_t original, const mpz_t n,
                           siqs_factor_array_t *result,
                           const siqs_policy_band_t *profile,
                           mpz_t divisor, mpz_t root, int verbose,
                           uint32_t nthreads, uint32_t options,
                           uint8_t *replayed_recoveries) {
  siqs_ctx_t ctx;
  int factor_found = 0;

  if (result->journal != NULL && sj_peek(result->journal) &&
      result->journal->frame_type == SJ_CONTEXT) {
    siqs_ctx_init_base(&ctx, original, n, result, verbose);
    sj_restore_context(&ctx, options);
    if (replayed_recoveries != NULL) {
      uint32_t i;
      for (i = 0; i < SIQS_RECOVERY_POLICY_COUNT; i++)
        if (strcmp(ctx.params.policy_name, siqs_recovery_policies[i].name) == 0)
          replayed_recoveries[i] = 1;
    }
  } else {
    siqs_ctx_init(&ctx, original, n, result, profile, verbose);
  }
  ctx.nthreads = nthreads;
#ifdef DMSIQS
  if (ctx.params.bits >= DMSIQS_MIN_BITS && ctx.params.max_large_primes >= 2)
    ctx.distributed = result->distributed;
#endif
  /* If the selected square-free multiplier completes a square, extract its
   * factor directly. A zero polynomial value lies outside the nonzero-norm
   * assumptions used to certify byte scores. */
  if (ctx.saved_policy_name == NULL && mpz_perfect_square_p(ctx.kn)) {
    mpz_sqrt(root, ctx.kn);
    mpz_gcd(divisor, root, n);
    if (mpz_cmp_ui(divisor, 1) > 0 && mpz_cmp(divisor, n) < 0)
      factor_found = siqs_insert_divisor(result, divisor);
  }
  if (!factor_found)
    factor_found = siqs_run(&ctx);
#ifdef DMSIQS
  if (ctx.distributed != NULL) ds_host_end_attempt(ctx.distributed);
#endif
  siqs_ctx_clear(&ctx);
  siqs_verify_partition(original, result);
  return factor_found;
}

/*----------------------------------------------------------------------------
 * Public entry point
 *----------------------------------------------------------------------------*/

static mpz_t *siqs_factor_with_journal(const mpz_t n, uint32_t *nfactors,
                           uint32_t trial_start, int verbose,
                           uint32_t nthreads, siqs_journal_t *journal,
                           uint32_t options, void *distributed) {
  siqs_factor_array_t result;
  const siqs_policy_band_t *profile;
  mpz_t work, divisor, root;
  size_t input_bits;
  uint32_t bits, trial_limit, next = 0U;
  uint8_t replayed_recoveries[SIQS_RECOVERY_POLICY_COUNT] = {0};
  int factor_found, replayed_return = 0;
#ifdef SIQS_TIMING
  uint64_t timing_start = 0;
#endif

  if (verbose < 0)
    verbose = 0;
  if (nfactors == NULL)
    croak("SIQS: missing factor count output");
  if (nthreads == 0)
    nthreads = 1U;
  if (nthreads > PSIQS_MAX_THREADS)
    croak("SIQS: invalid worker count");
#ifndef PSIQS
  if (nthreads != 1) croak("SIQS: parallel support not compiled");
#endif
  if ((options & ~(SIQS_OPTION_3LP | SIQS_OPTION_2LP)) != 0)
    croak("SIQS: unknown factorization option");
  if ((options & (SIQS_OPTION_3LP | SIQS_OPTION_2LP)) ==
      (SIQS_OPTION_3LP | SIQS_OPTION_2LP))
    croak("SIQS: conflicting large-prime policy options");
  if (journal != NULL) {
    if (verbose > 0 && !journal->announced) {
      printf("# siqs %s journal %s\n", journal->read_only ? "reading" :
             journal->reading ? "resuming" : "creating", journal->path);
      fflush(stdout);
      journal->announced = 1;
    }
    mpz_t *cached = sj_cached_call(journal, n, nfactors);
    if (cached != NULL) return cached;
  }
  siqs_factor_array_init(&result, n);
  result.journal = journal;
#ifdef DMSIQS
  result.distributed = distributed;
#else
  (void)distributed;
#endif
  if (mpz_cmp_ui(n, 1) <= 0) {
    sj_finish_call(journal, n, result.values, result.count);
    return siqs_factor_array_release(&result, nfactors);
  }
  mpz_init_set(work, n);
  mpz_init(divisor);
  mpz_init(root);

  input_bits = mpz_sizeinbase(n, 2);
  trial_limit = input_bits <=   40  ?  200
              : input_bits >= 1000  ?  5000
                                    :  5U * (uint32_t)input_bits;

  if (trial_start < trial_limit) {
    uint32_t p, first = trial_start < 2 ? 2 : trial_start;
    PR32_ITER(iter);
    pr32_iter_seek(&iter, first - 1);
    for (p = pr32_iter_next(&iter); p < trial_limit;
         p = pr32_iter_next(&iter)) {
      if (mpz_cmp_ui(work, p * p) < 0)
        break;
      if (mpz_divisible_ui_p(work, p)) {
        mpz_set_ui(divisor, p);
        siqs_insert_divisor(&result, divisor);
        mpz_remove(work, work, divisor);
      }
    }
    pr32_iter_destroy(&iter);
    siqs_verify_partition(n, &result);
  }

  if (mpz_cmp_ui(work, 1) == 0 || siqs_all_factors_prime(&result))
    goto finish;
  if (siqs_is_prob_prime(work))
    goto finish;

  bits = (uint32_t)mpz_sizeinbase(work, 2);
  if (bits < MPU_SIQS_MIN_BITS || bits > MPU_SIQS_MAX_BITS)
    goto finish;

  /* Prime powers yield only trivial QS dependencies.  Return a useful split. */
  if (mpz_perfect_power_p(work)) {
    uint32_t exponent;
    for (exponent = 2; exponent <= bits; exponent++)
      if (mpz_root(root, work, exponent)) {
        siqs_insert_divisor(&result, root);
        siqs_verify_partition(n, &result);
        goto finish;
      }
  }

  if ((options & SIQS_OPTION_2LP) && bits > MPU_SIQS_MAX_2LP_BITS) {
    /* Preserve an active journal for a run with a supported mode. */
    if (journal != NULL)
      croak("SIQS: --2lp supports cofactors through %u bits", MPU_SIQS_MAX_2LP_BITS);
    fprintf(stderr, "SIQS: --2lp supports cofactors through %u bits\n", MPU_SIQS_MAX_2LP_BITS);
    goto finish;
  }

#ifdef SIQS_TIMING
  if (bits >= SIQS_TIMING_MIN_BITS)
    timing_start = siqs_timing_now();
#endif
  profile = siqs_initial_policy_band(bits, options);
  factor_found = siqs_try_policy(
      n, work, &result, profile, divisor, root, verbose, nthreads, options,
      replayed_recoveries);
  while (!factor_found
#ifdef DMSIQS
         && (result.distributed == NULL || !result.distributed->failed)
#endif
         ) {
    /* Replay the saved attempts before trying unused recovery policies. */
    if (journal != NULL && sj_peek(journal)) {
      if (journal->frame_type == SJ_RETURN) {
        /* A recovery can split during setup, before writing its context.
         * The saved API return carries that split and its partition order. */
        uint32_t count, i;
        mpz_t *values = sj_cached_call(journal, n, &count);
        /* A live split refines existing factors in place and appends the
         * remaining pieces. The return must preserve those earlier slots. */
        if (count < result.count)
          sj_error(journal, "return partition loses factors from completed attempt");
        for (i = 0; i < result.count; i++)
          if (!mpz_divisible_p(result.values[i], values[i]))
            sj_error(journal, "return partition does not refine completed attempt");
        gmp_siqs_free(result.values, result.count);
        result.values = values;
        result.alloc = result.count = count;
        replayed_return = 1;
        break;
      }
      if (journal->frame_type != SJ_CONTEXT) break;
      profile = NULL;
    } else {
      do {
        profile = siqs_next_policy(bits, &next);
      } while (profile != NULL && replayed_recoveries[profile - siqs_recovery_policies]);
      if (profile == NULL) break;
    }
    factor_found = siqs_try_policy(
        n, work, &result, profile, divisor, root, verbose, nthreads, options,
        replayed_recoveries);
  }
  siqs_verify_partition(n, &result);

#ifdef SIQS_TIMING
  if (timing_start != 0) {
    double total = (double)siqs_timing_elapsed(timing_start) / 1000000.0;
    double cofactor = (double)result.cofactor_time / 1000000.0;
    printf("# siqs timing  total %.6f s\n", total);
    printf("# siqs timing  cofactor primality sum %.6f s (%llu prime, %llu composite)\n",
           (double)result.primality_time / 1000000.0,
           (unsigned long long)result.primality_prime,
           (unsigned long long)result.primality_composite);
    printf("# siqs timing  cofactor splitter sum %.6f s (%llu calls)\n",
           cofactor, (unsigned long long)result.cofactor_calls);
    printf("# siqs timing  matrix %.6f s, solver %.6f s, dependencies %.6f s\n",
           (double)result.matrix_time / 1000000.0,
           (double)result.solver_time / 1000000.0,
           (double)result.dependency_time / 1000000.0);
    if (nthreads == 1U)
      printf("# siqs timing  cofactor splitter %.2f%% of total wall time\n",
             total > 0.0 ? 100.0 * cofactor / total : 0.0);
    else
      printf("# siqs timing  cofactor splitter %.2f%% of requested %u-thread capacity\n",
             total > 0.0 ? 100.0 * cofactor / (total * nthreads) : 0.0,
             nthreads);
    {
      const siqs_profile_t *p = &result.profile;
      const char *separator = "";
      printf("# siqs profile workers: active wall %.6f s, CPU %.6f s, parked %.6f s; "
             "%llu polys, %llu publications\n",
             p->worker_active_us / 1e6, p->worker_cpu_us / 1e6, p->worker_parked_us / 1e6,
             (unsigned long long)p->worker_polynomials, (unsigned long long)p->publications);
      printf("# siqs profile worker phase sums: sieve %.6f, search %.6f, filter %.6f, "
             "resieve %.6f, evaluate %.6f, clear %.6f s\n",
             p->poly_sieve_us / 1e6, p->poly_search_us / 1e6, p->poly_filter_us / 1e6,
             p->poly_resieve_us / 1e6, p->poly_evaluate_us / 1e6, p->poly_clear_us / 1e6);
      printf("# siqs profile candidates: initial %llu, filtered %llu, evaluated %llu, hits %llu\n",
             (unsigned long long)p->initial_candidates, (unsigned long long)p->filtered_candidates,
             (unsigned long long)p->evaluated_candidates, (unsigned long long)p->resieve_hits);
      printf("# siqs profile coordinator: collection CPU %.6f, merge %.6f, ready wait %.6f, "
             "relation acceptance %.6f, LP combination %.6f s (nested scopes)\n",
             p->collector_cpu_us / 1e6, p->merge_us / 1e6, p->ready_wait_us / 1e6,
             p->relation_accept_us / 1e6, p->lp_combine_us / 1e6);
      if (p->tlp_gcd_us || p->tlp_complete_us || p->tlp_setup_us) {
        printf("# siqs profile 3LP: setup %.6f, GCD %.6f, results %.6f, completion %.6f, "
               "acceptance %.6f s (nested scopes)\n",
               p->tlp_setup_us / 1e6, p->tlp_gcd_us / 1e6, p->tlp_results_us / 1e6,
               p->tlp_complete_us / 1e6, p->tlp_accept_us / 1e6);
        if (p->tlp_worker_gcd_jobs || p->tlp_gcd_wait_us)
          printf("# siqs profile worker GCD: CPU %.6f s, %llu jobs; "
                 "coordinator wait %.6f s\n",
                 p->tlp_worker_gcd_cpu_us / 1e6,
                 (unsigned long long)p->tlp_worker_gcd_jobs,
                 p->tlp_gcd_wait_us / 1e6);
        printf("# siqs profile completion: primality %.6f/%llu, square %.6f/%llu, "
               "ECM %.6f/%llu",
               p->tlp_prime_us / 1e6, (unsigned long long)p->tlp_prime_calls,
               p->tlp_square_us / 1e6, (unsigned long long)p->tlp_square_calls,
               p->tlp_ecm_us / 1e6, (unsigned long long)p->tlp_ecm_calls);
        if (verbose > 2)
          printf(", SIQS <=64-bit %.6f/%llu, >64-bit %.6f/%llu (elapsed seconds/calls)\n",
                 (p->tlp_siqs_us - p->tlp_siqs_wide_us) / 1e6,
                 (unsigned long long)(p->tlp_siqs_small_calls + p->tlp_siqs_mid_calls),
                 p->tlp_siqs_wide_us / 1e6, (unsigned long long)p->tlp_siqs_wide_calls);
        else
          printf(", SIQS %.6f/%llu (seconds/calls)\n",
                 p->tlp_siqs_us / 1e6, (unsigned long long)p->tlp_siqs_calls);
      }
      printf("# siqs profile_json {");
#define SIQS_PROFILE_PRINT(name) \
      printf("%s\"" #name "\":%llu", separator, (unsigned long long)p->name); separator = ",";
      SIQS_PROFILE_FIELDS(SIQS_PROFILE_PRINT)
#undef SIQS_PROFILE_PRINT
      printf("}\n");
    }
  }
#endif

finish:
  if (!replayed_return
#ifdef DMSIQS
      && (result.distributed == NULL || !result.distributed->failed)
#endif
      )
    sj_finish_call(journal, n, result.values, result.count);
  mpz_clear(work);
  mpz_clear(divisor);
  mpz_clear(root);
  return siqs_factor_array_release(&result, nfactors);
}

mpz_t *gmp_siqs(const mpz_t n, uint32_t *nfactors, uint32_t trial_start,
                int verbose, uint32_t nthreads, uint32_t flags) {
  return siqs_factor_with_journal(n, nfactors, trial_start, verbose,
                                 nthreads, NULL, flags, NULL);
}

mpz_t *gmp_siqs_journal_factor(siqs_journal_t *journal, const mpz_t n,
    uint32_t *nfactors, uint32_t trial_start, int verbose, uint32_t nthreads,
    uint32_t flags) {
  if (journal != NULL && (mpz_sgn(n) <= 0 || !mpz_divisible_p(journal->original, n)))
    croak("SIQS journal: requested cofactor does not divide original input");
  return siqs_factor_with_journal(n, nfactors, trial_start, verbose,
                                 nthreads, journal, flags, NULL);
}

#ifdef PSIQS
# include "psiqs_inc.c"
#endif

#ifdef DMSIQS
# include "dmsiqs_core.inc.c"
#endif
