/* Standalone SIQS sanity/regression checker, not part of Perl's test suite.
 *
 * Direct build from the repository root (GMP required, Perl not required):
 *   cc -O3 -o /tmp/siqs-check tests/siqs-check.c \
 *     pr32_iter.c tinyecm64.c -lgmp -lm
 *   /tmp/siqs-check --suite sieve
 *
 * Include the current implementation to test its private interfaces without
 * exporting them or adding production testing hooks.  Keep reference code
 * independent of production sieve/scan kernels.  New suites can be added to
 * the small dispatcher below; no full factorization is needed here.
 *
 * Copyright (c) 2026 Dana Jacobsen.
 */
#include <stdarg.h>
#ifndef _WIN32
# include <unistd.h>
# include <sys/wait.h>
#endif
#define main siqs_check_unused_driver_main
#include "../msiqs.c"
#undef main
#include "siqs-check-thread-seams.h"
#include "siqs-check-cofactor-seams.h"
/* Only fatal-boundary child fixtures set this.  Normal/threaded runs leave
 * it zero, so real factor-base construction uses the unmodified iterator. */
static uint32_t forced_fb_prime;
static int forced_prime_failure;
static uint32_t check_fb_prime_next(pr32_iter_t *iter) {
  if (forced_prime_failure) return 0;
  return forced_fb_prime != 0 ? forced_fb_prime : pr32_iter_next(iter);
}
#define pr32_iter_next check_fb_prime_next
#ifndef SIQS_CHECK_SOURCE
# define SIQS_CHECK_SOURCE "../siqs.c"
#endif
#include SIQS_CHECK_SOURCE
#undef pr32_iter_next
#include "../mont64.h"
#undef tinyecm64
#undef mpz_probab_prime_p
#define mpz_probab_prime_p check_real_prob_prime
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

static int extended, detailed;
static const char *suite_name = "startup";
static const char *case_name = "startup";
static const siqs_ctx_t *case_ctx;
static uint32_t comparisons, maximum_score, d_seen, special_a, special_k;

static void check_fail(const char *format, ...) {
  va_list args;
  fprintf(stderr, "FAIL %s/%s: ", suite_name, case_name);
  va_start(args, format);
  vfprintf(stderr, format, args);
  va_end(args);
  fputc('\n', stderr);
  if (case_ctx != NULL)
    fprintf(stderr, "  bits=%u k=%lu d=%u FB=%u length=%u first=%u "
            "block=%u dense-primes=%u\n", case_ctx->params.bits,
            case_ctx->multiplier, case_ctx->params.poly_d,
            case_ctx->params.fb_size, case_ctx->sieve_length,
            case_ctx->params.sieve_start, case_ctx->block_length,
            case_ctx->block_prime_count);
  exit(1);
}

#define CHECK(condition) do { \
  if (!(condition)) check_fail("%s:%u: %s", __FILE__, \
                               (unsigned)__LINE__, #condition); \
} while (0)

static void *check_allocate(size_t count, size_t size) {
  void *p;
  CHECK(size == 0 || count <= (size_t)-1 / size);
  p = calloc(count != 0 ? count : 1, size);
  CHECK(p != NULL);
  return p;
}

/* Mirrors the allocation contract, not the store kernels.  Only logical
 * scores are compared: padding may intentionally wrap and is never scanned. */
static size_t check_sieve_allocation(const siqs_ctx_t *ctx) {
  size_t length = 2U * (size_t)ctx->sieve_length;
  size_t pmax = (size_t)ctx->prime[ctx->params.fb_size - 1U] + 1U;
  return (length > pmax ? length : pmax) + 8U;
}

/* A deliberately boring reference: walk each canonical progression and add
 * to a wide logical cell.  Do not reuse production tier dispatch, padded
 * stores, block-root advancement, byte addition, or candidate scanning. */
static uint32_t *reference_sieve(const siqs_ctx_t *ctx, uint32_t *maximum) {
  uint32_t i, pos, initial = ctx->params.sieve_raw_scores ? 0U
      : (uint32_t)ctx->active_sieve_initial + ctx->params.stage1_bias;
  uint64_t ceiling = initial;
  uint32_t *score = (uint32_t *)check_allocate(ctx->sieve_length,
                                               sizeof(uint32_t));
  for (pos = 0; pos < ctx->sieve_length; pos++)
    score[pos] = initial;
  for (i = ctx->params.sieve_start; i < ctx->params.fb_size; i++) {
    size_t at;
    uint32_t p = ctx->prime[i], a = ctx->root1[i], b = ctx->root2[i];
    CHECK(p != 0 && a <= b && b < p);
    /* Each prime contributes at most once to a particular logical cell. */
    ceiling += ctx->sieve_logp[i];
    CHECK(ceiling <= UINT32_MAX);
    for (at = a; at < ctx->sieve_length; at += p)
      score[at] += ctx->sieve_logp[i];
    if (b != a)
      for (at = b; at < ctx->sieve_length; at += p)
        score[at] += ctx->sieve_logp[i];
  }
  *maximum = initial;
  for (pos = 0; pos < ctx->sieve_length; pos++)
    if (score[pos] > *maximum)
      *maximum = score[pos];
  return score;
}

static void compare_sieve(siqs_ctx_t *ctx) {
  uint32_t pos, count = 0, peak, i;
  size_t roots_size = (size_t)ctx->params.fb_size * sizeof(uint32_t);
  uint32_t *roots = (uint32_t *)check_allocate(2, roots_size);
  uint32_t *score;
  case_ctx = ctx;
  CHECK(ctx->params.sieve_start <= ctx->params.fb_size);
  CHECK(ctx->block_prime_count <= ctx->params.fb_size - ctx->params.sieve_start);
  for (i = 0; i < ctx->block_prime_count; i++)
    CHECK(ctx->block_step[i] ==
          ctx->block_length % ctx->prime[ctx->params.sieve_start + i]);
  score = reference_sieve(ctx, &peak);
  if (peak > SIQS_SIEVE_SCORE_MAX && !ctx->params.sieve_saturating)
    for (pos = 0; pos < ctx->sieve_length; pos++)
      if (score[pos] > SIQS_SIEVE_SCORE_MAX)
        check_fail("reference score overflow at pos=%u: score=%u (>255)",
                   pos, score[pos]);
  if (ctx->params.sieve_saturating && peak > SIQS_SIEVE_SCORE_MAX)
    peak = SIQS_SIEVE_SCORE_MAX;
  if (peak > maximum_score) maximum_score = peak;
  memcpy(roots, ctx->root1, roots_size);
  memcpy((unsigned char *)roots + roots_size, ctx->root2, roots_size);
  /* The initializer must erase stale bytes; padding values must not matter. */
  memset(ctx->sieve, 0xd3, check_sieve_allocation(ctx));
  siqs_run_sieve(ctx);
  for (pos = 0; pos < ctx->sieve_length; pos++)
    if ((ctx->params.sieve_saturating && score[pos] > SIQS_SIEVE_SCORE_MAX
         ? SIQS_SIEVE_SCORE_MAX : score[pos]) != ctx->sieve[pos])
      check_fail("byte mismatch at pos=%u: reference=%u production=%u",
                 pos, score[pos], ctx->sieve[pos]);
  for (i = 0; i < ctx->params.fb_size; i++)
    if (roots[i] != ctx->root1[i] ||
        roots[ctx->params.fb_size + i] != ctx->root2[i])
      check_fail("original roots changed at FB index=%u: (%u,%u) -> (%u,%u)",
                 i, roots[i], roots[ctx->params.fb_size + i],
                 ctx->root1[i], ctx->root2[i]);

  siqs_find_candidates(ctx);
  for (pos = 0; pos < ctx->sieve_length; pos++) {
    uint32_t map = ctx->candidate_wide ? ctx->candidate_at_wide[pos]
                                     : ctx->candidate_at[pos];
    int threshold = ctx->params.sieve_raw_scores
        ? (int)SIQS_SIEVE_SCORE_TOP - ctx->active_sieve_initial - ctx->params.stage1_bias : 128;
    uint32_t stored = ctx->params.sieve_saturating && score[pos] > SIQS_SIEVE_SCORE_MAX
                    ? SIQS_SIEVE_SCORE_MAX : score[pos];
    uint32_t logical = ctx->params.sieve_raw_scores
                     ? stored : stored - ctx->params.stage1_bias;
    if (threshold <= 0 || stored >= (uint32_t)threshold) {
      if (count >= ctx->candidate_count)
        check_fail("missing candidate at pos=%u index=%u score=%u", pos,
                   count, score[pos] - ctx->params.stage1_bias);
      if (ctx->candidates[count].x !=
          (int32_t)pos - (int32_t)ctx->params.half_interval ||
          ctx->candidates[count].sieve_score !=
          logical)
        check_fail("candidate mismatch at pos=%u index=%u: x=%d score=%u",
                   pos, count, ctx->candidates[count].x,
                   (unsigned)ctx->candidates[count].sieve_score);
      CHECK(ctx->candidates[count].first_hit == SIQS_NO_INDEX);
      if (map != count + 1U)
        check_fail("candidate map mismatch at pos=%u: reference=%u actual=%u",
                   pos, count + 1U, map);
      count++;
    } else {
      if (map != 0)
        check_fail("unexpected candidate map entry at pos=%u: %u", pos, map);
    }
  }
  if (count != ctx->candidate_count)
    check_fail("candidate count mismatch: reference=%u actual=%u", count,
               ctx->candidate_count);
  CHECK(ctx->candidate_wide == (count > UINT16_MAX));
  siqs_clear_candidate_map(ctx);
  CHECK(ctx->candidate_count == 0 && !ctx->candidate_wide);
  for (pos = 0; pos < ctx->sieve_length; pos++) {
    CHECK(ctx->candidate_at[pos] == 0);
    if (ctx->candidate_at_wide != NULL)
      CHECK(ctx->candidate_at_wide[pos] == 0);
  }
  comparisons++;
  free(roots);
  free(score);
  case_ctx = NULL;
}

static int period_compare(const void *va, const void *vb) {
  uint32_t a = *(const uint32_t *)va, b = *(const uint32_t *)vb;
  return a < b ? -1 : a > b;
}

static void synthetic_init(siqs_ctx_t *ctx, uint32_t length,
                            const uint32_t *periods, uint32_t count) {
  uint32_t i;
  memset(ctx, 0, sizeof(*ctx));
  ctx->sieve_length = length;
  ctx->params.half_interval = length / 2;
  ctx->params.fb_size = count;
  ctx->prime = (uint32_t *)check_allocate(count, sizeof(uint32_t));
  memcpy(ctx->prime, periods, (size_t)count * sizeof(uint32_t));
  qsort(ctx->prime, count, sizeof(uint32_t), period_compare);
  for (i = 0; i < count; i++) CHECK(ctx->prime[i] != 0);
  ctx->root1 = (uint32_t *)check_allocate(count, sizeof(uint32_t));
  ctx->root2 = (uint32_t *)check_allocate(count, sizeof(uint32_t));
  ctx->sieve_logp = (uint8_t *)check_allocate(count, 1);
  ctx->sieve = (uint8_t *)check_allocate(check_sieve_allocation(ctx), 1);
  ctx->candidate_at = (uint16_t *)check_allocate(length, sizeof(uint16_t));
  siqs_block_workspace_allocate(ctx);
}

static void synthetic_clear(siqs_ctx_t *ctx) {
  free(ctx->prime); free(ctx->root1); free(ctx->root2); free(ctx->sieve_logp);
  free(ctx->sieve); free(ctx->candidate_at); free(ctx->candidate_at_wide);
  free(ctx->candidates); free(ctx->block_root1); free(ctx->block_root2);
  free(ctx->block_step);
}

static void synthetic_reblock(siqs_ctx_t *ctx) {
  free(ctx->block_root1); free(ctx->block_root2); free(ctx->block_step);
  ctx->block_root1 = ctx->block_root2 = ctx->block_step = NULL;
  ctx->block_length = ctx->block_prime_count = 0;
  siqs_block_workspace_allocate(ctx);
}

static void synthetic_roots(siqs_ctx_t *ctx, uint32_t round) {
  uint32_t i;
  for (i = 0; i < ctx->params.fb_size; i++) {
    uint32_t p = ctx->prime[i];
    uint32_t a = (uint32_t)((UINT64_C(1729) * (i + 1U) + 17U * round) % p);
    uint32_t b = (uint32_t)((UINT64_C(7919) * (i + 3U) + 31U * round) % p);
    if ((i + round) % 4U == 0) b = a;
    ctx->root1[i] = a < b ? a : b;
    ctx->root2[i] = a < b ? b : a;
    ctx->sieve_logp[i] = 1;
  }
}

static void check_tier_boundaries(void) {
  uint32_t block = SIQS_SIEVE_BLOCK_SIZE ? SIQS_SIEVE_BLOCK_SIZE : 65536U;
  uint32_t minimum = SIQS_SIEVE_BLOCK_SIZE ? SIQS_SIEVE_BLOCK_MIN_LENGTH
                                        : 5U * block / 2U;
  uint32_t lengths[] = {31, 32, 33, 63, 64, 65, 8191, 8192, 8193,
    65535, 65536, 65537, minimum - 1U, minimum, minimum + 1U,
    3U * block + 17U};
  uint32_t n;
  case_name = "tier-boundaries";
  for (n = 0; n < sizeof(lengths) / sizeof(*lengths); n++) {
    uint32_t length = lengths[n], periods[4 + 6 * 8], count = 0, divisor, round;
    uint32_t span = length;
    siqs_ctx_t ctx;
    if (SIQS_SIEVE_BLOCK_SIZE && length > block) {
      uint32_t blocks = (length - 1U) / block + 1U;
      span = length / blocks + (length % blocks != 0);
    }
    periods[count++] = 2; periods[count++] = 3; periods[count++] = 7;
    /* Both whole-interval and balanced-block fixed-hit cutoffs. */
    for (divisor = 1; divisor <= 8; divisor++) {
      uint32_t cutoff[2], j;
      cutoff[0] = length / divisor; cutoff[1] = span / divisor;
      for (j = 0; j < 2; j++) {
        if (cutoff[j] > 1) periods[count++] = cutoff[j] - 1U;
        if (cutoff[j] != 0) periods[count++] = cutoff[j];
        periods[count++] = cutoff[j] + 1U;
      }
    }
    periods[count++] = 2U * length + 1U;
    synthetic_init(&ctx, length, periods, count);
    for (round = 0; round < 5; round++) {
      uint32_t i;
      synthetic_roots(&ctx, round);
      if (round >= 3)
        for (i = 0; i < count; i++) {
          ctx.root1[i] = round == 3 ? 0 : ctx.prime[i] - 1U;
          ctx.root2[i] = i % 4U == 0 ? ctx.root1[i] : ctx.prime[i] - 1U;
        }
      ctx.params.stage1_bias = 8;
      ctx.params.sieve_start = round >= 2 ? count / 3 : 0;
      /* Rebuild the block split after changing the first-sieved index. */
      if (round == 2) synthetic_reblock(&ctx);
      ctx.params.sieve_saturating = 0;
      ctx.active_sieve_initial = round == 1 ? 120 : 100;
      compare_sieve(&ctx);
      ctx.params.sieve_saturating = 1;
      ctx.active_sieve_initial = 242;
      compare_sieve(&ctx);
    }
    synthetic_clear(&ctx);
  }
  puts("PASS sieve: tier boundaries, scan tails, balanced blocks, scratch reuse");
  fflush(stdout);
}

static void check_selective_blocking(void) {
  /* A zero minimum block count denotes the ordinary blocking policy. */
  static const struct { uint32_t bits, lp, threads, length, min_blocks; } cases[] = {
    {197,1,2,101888,0}, {198,1,2,101888,2}, {199,1,2,56320,0},
    {204,1,2,65534,0}, {204,1,2,65536,2}, {212,1,2,83968,2},
    {230,1,1,101888,0}, {230,1,2,101888,2},
    {245,1,2,95232,2}, {246,1,2,95232,0},
    {245,2,1,133632,0}, {246,2,1,133632,3}, {360,2,1,133632,3}, {361,2,1,133632,0},
    {300,1,2,133632,0}, {300,3,2,133632,0},
    {255,2,1,80896,2}, {256,2,1,82432,2}, {270,2,2,101888,2},
    {300,2,2,120*1024,2}, {300,2,2,120*1024+2,3},
    {310,2,2,180*1024,3}, {310,2,2,180*1024+2,3}, {314,2,2,199680,3},
    {315,2,2,210432,3}, {330,2,2,427520,3}
  };
  uint32_t maximum = SIQS_SIEVE_BLOCK_SIZE;
  case_name = "selective-blocking";
  for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    uint32_t length = cases[i].length, cutoff = length / 8;
    uint32_t periods[] = {2, 397, cutoff - 1, cutoff, cutoff + 1, length + 1};
    uint32_t minimum = cases[i].min_blocks ? SIQS_SELECTIVE_BLOCK_MIN_LENGTH
                                          : SIQS_SIEVE_BLOCK_MIN_LENGTH;
    siqs_ctx_t ctx;
    synthetic_init(&ctx, length, periods, sizeof(periods) / sizeof(periods[0]));
    ctx.params.sieve_start = 1;
    synthetic_roots(&ctx, 0);
    ctx.root2[2] = ctx.root1[2];  /* A coincident root counts once. */
    memset(ctx.sieve_logp, 8, ctx.params.fb_size);
    ctx.params.bits = cases[i].bits;
    ctx.params.max_large_primes = cases[i].lp;
    ctx.nthreads = cases[i].threads;
    case_ctx = &ctx;
    CHECK(siqs_selective_block_band(&ctx) == (cases[i].min_blocks != 0));
    synthetic_reblock(&ctx);
    if (!maximum || maximum >= length || length < minimum) {
      CHECK(ctx.block_prime_count == 0);
    } else {
      uint32_t blocks = (length + maximum - 1) / maximum;
      if (blocks < cases[i].min_blocks) blocks = cases[i].min_blocks;
      CHECK(ctx.block_length == (length + blocks - 1) / blocks);
      /* The periods around L/8 distinguish a selective prefix from
       * the ordinary prefix, even for a short final block. */
      if (blocks < 8)
        CHECK(ctx.block_prime_count ==
              (cases[i].min_blocks && ctx.block_length <= 60*1024 ? 3U : 4U));
    }
    ctx.params.sieve_saturating = 0;
    ctx.active_sieve_initial = 120;
    compare_sieve(&ctx);
    ctx.params.sieve_saturating = 1;
    ctx.active_sieve_initial = 250;
    compare_sieve(&ctx);
    synthetic_clear(&ctx);
  }
  puts("PASS sieve: selective block cutoff and policy boundaries");
}

static void check_two_hit_local(void) {
  static const uint32_t lengths[] = {65535, 65536, 65537, 131073, 196625};
  uint32_t n;
  case_name = "two-hit/local";
  for (n = 0; n < sizeof(lengths) / sizeof(*lengths); n++) {
    uint32_t length = lengths[n], count = length - length / 2U;
    uint32_t *periods, i, round;
    siqs_ctx_t ctx;
    if (count > 4096U) count = 4096U;
    periods = (uint32_t *)check_allocate(count + 1U, sizeof(uint32_t));
    periods[0] = 7; /* Exercise a dense prefix when blocking is active. */
    for (i = 0; i < count; i++) periods[i + 1U] = length / 2U + 1U + i;
    synthetic_init(&ctx, length, periods, count + 1U);
    free(periods);
    for (round = 0; round < 3U; round++) {
      synthetic_roots(&ctx, round);
      if (round == 1U) {
        /* Mostly missing final hits, with both distinct and equal roots.
         * More than 2048 primes cycles the 4 KiB sink stripe. */
        for (i = 1; i <= count; i++) {
          uint32_t p = ctx.prime[i];
          ctx.root1[i] = i % 4U == 0 ? p - 1U : p - 2U;
          ctx.root2[i] = p - 1U;
        }
      }
      if (round != 0) {
        /* Adjacent final hits at length-1 and length: one logical, one
         * redirected.  Only one prime uses these roots to avoid overflow. */
        uint32_t root = length - ctx.prime[1];
        ctx.root1[1] = root - 1U;
        ctx.root2[1] = root;
      }
      ctx.active_sieve_initial = 96;
      ctx.params.stage1_bias = 8;
      compare_sieve(&ctx);
    }
    synthetic_clear(&ctx);
  }
  puts("PASS sieve: two-hit localization, exact-end hits, duplicates, sink wrap");
  fflush(stdout);
}

static void check_one_hit_and_maps(void) {
  const struct { uint32_t count, length; } cases[] = {
    { SIQS_ONE_HIT_LOCAL_MIN_PRIMES - 1U, 8192U },
    { SIQS_ONE_HIT_LOCAL_MIN_PRIMES, 8192U },
    { SIQS_ONE_HIT_LOCAL_MIN_PRIMES + 1U, 8192U },
    { 8193U, 131073U },
    { 8193U, 1152U * 1024U }, /* Active prefetch threshold. */
    { 65535U, 131073U }, { 65536U, 131073U }, { 65537U, 131073U }
  };
  size_t n, limit = extended ? sizeof(cases) / sizeof(cases[0]) : 5U;
  case_name = "one-hit/maps";
  for (n = 0; n < limit; n++) {
    uint32_t count = cases[n].count, length = cases[n].length;
    uint32_t *periods = (uint32_t *)check_allocate(count, sizeof(uint32_t));
    uint32_t i, round;
    siqs_ctx_t ctx;
    for (i = 0; i < count; i++) periods[i] = length + 1U + i;
    synthetic_init(&ctx, length, periods, count);
    free(periods);
    for (round = 0; round < 3; round++) {
      synthetic_roots(&ctx, round);
      ctx.params.stage1_bias = 8;
      ctx.active_sieve_initial = round == 1 ? 120 : 96;
      compare_sieve(&ctx);
    }
    if (count == 8193) {
      uint32_t weight_end[SIQS_SIEVE_SCORE_TOP] = {0};
      /* Cross weight boundaries inside four-prime groups, wrap the
       * padding stripe, and finish on a scalar tail. */
      weight_end[2] = 1979;
      weight_end[3] = 5199;
      weight_end[4] = count;
      for (i = 0; i < count; i++)
        ctx.sieve_logp[i] = i < weight_end[2] ? 2 : i < weight_end[3] ? 3 : 4;
      ctx.sieve_weight_end = weight_end;
      compare_sieve(&ctx);  /* Equal roots still contribute once. */
      for (i = 0; i < count; i++) {
        if (ctx.root1[i] == ctx.root2[i]) {
          if (ctx.root2[i] + 1U < ctx.prime[i])
            ctx.root2[i]++;
          else
            ctx.root1[i]--;
        }
      }
      ctx.last_single_root_prime = 2;
      ctx.sieve_weight_end = NULL;
      compare_sieve(&ctx);
      ctx.sieve_weight_end = weight_end;
      compare_sieve(&ctx);
      ctx.params.sieve_raw_scores = ctx.params.sieve_saturating = 1;
      compare_sieve(&ctx);
      ctx.sieve_weight_end = NULL;
    }
    synthetic_clear(&ctx);
  }
  puts("PASS sieve: localized one-hit threshold, distinct roots, weight runs, and candidate maps");
  fflush(stdout);
}

static void check_oracle_overflow(void) {
  siqs_ctx_t ctx;
  uint32_t p = 7, peak, *score;
  case_name = "oracle-overflow-self-check";
  synthetic_init(&ctx, 33, &p, 1);
  ctx.active_sieve_initial = 127;
  ctx.params.stage1_bias = 127;
  ctx.sieve_logp[0] = 2;
  /* Equal roots must contribute once: 254+2 == 256, not 258 or zero. */
  score = reference_sieve(&ctx, &peak);
  CHECK(peak == 256 && score[0] == 256);
  CHECK(score[1] == 254);
  CHECK(score[0] >= 128 && !((uint8_t)score[0] & 0x80U));
  free(score);
  synthetic_clear(&ctx);
  puts("PASS sieve: wide reference detects overflow hidden by byte wrapping");
}

/* These helpers build genuine polynomials but never collect or solve a full
 * factorization.  Small fixtures must survive the public trial-division
 * pretest and must not find their factor while constructing the base. */
static void make_semiprime(mpz_t n, gmp_randstate_t random, uint32_t bits) {
  mpz_t p, q;
  mpz_init(p); mpz_init(q);
  do {
    mpz_urandomb(p, random, bits / 2);
    mpz_setbit(p, bits / 2 - 1U); mpz_nextprime(p, p);
    mpz_urandomb(q, random, bits - bits / 2);
    mpz_setbit(q, bits - bits / 2 - 1U); mpz_nextprime(q, q);
    mpz_mul(n, p, q);
  } while (mpz_sizeinbase(n, 2) != bits || mpz_cmp(p, q) == 0);
  mpz_clear(p); mpz_clear(q);
}

static void check_trial_survivor(const mpz_t n) {
  PR32_ITER(iter);
  uint64_t p;
  uint32_t bits = (uint32_t)mpz_sizeinbase(n, 2);
  uint32_t limit = bits <= 40 ? 200U : bits >= 1000 ? 5000U : 5U * bits;
  pr32_iter_seek(&iter, 1);
  for (p = pr32_iter_next(&iter); p < limit;
       p = pr32_iter_next(&iter))
    CHECK(!mpz_divisible_ui_p(n, p));
  pr32_iter_destroy(&iter);
}

static void check_polynomial_roots(siqs_ctx_t *ctx, const siqs_poly_t *poly) {
  uint32_t i, r;
  mpz_t x, value;
  mpz_init(x); mpz_init(value);
  for (i = 0; i < ctx->params.fb_size; i++) {
    CHECK(ctx->root1[i] <= ctx->root2[i] && ctx->root2[i] < ctx->prime[i]);
    if (ctx->fb_in_a[i]) special_a++;
    if (i != 0 && ctx->fb[i].sqrt_kn == 0) special_k++;
    for (r = 0; r < (ctx->root1[i] == ctx->root2[i] ? 1U : 2U); r++) {
      uint32_t root = r == 0 ? ctx->root1[i] : ctx->root2[i];
      CHECK(root <= INT32_MAX);
      mpz_set_si(x, (int32_t)root - (int32_t)ctx->params.half_interval);
      mpz_mul(value, poly->DA, x);
      mpz_add(value, value, poly->B);
      mpz_mul(value, value, value);
      mpz_sub(value, value, ctx->kn);
      CHECK(mpz_divisible_p(value, poly->DA));
      mpz_divexact(value, value, poly->DA);
      if (!mpz_divisible_ui_p(value, ctx->prime[i]))
        check_fail("polynomial root mismatch: FB index=%u prime=%u root=%u",
                   i, ctx->prime[i], root);
    }
  }
  mpz_clear(x); mpz_clear(value);
}

static void check_real_case(const mpz_t n, unsigned long forced_k,
                            uint32_t forced_d, uint32_t half) {
  siqs_ctx_t ctx;
  siqs_poly_t poly;
  siqs_factor_array_t result;
  uint32_t family, polynomial, total = 0;
  siqs_A_search_t *cached_search = NULL;
  void *cached_pairs = NULL;
  case_name = "real-polynomials";
  check_trial_survivor(n);
  siqs_factor_array_init(&result, n);
  siqs_ctx_init(&ctx, n, n, &result, NULL, 0);
  case_ctx = &ctx;
  if (forced_k != 0) {
    ctx.multiplier = forced_k;
    mpz_mul_ui(ctx.kn, n, forced_k);
    ctx.params.poly_d = mpz_fdiv_ui(ctx.kn, 8) == 1 ? 2U : 1U;
  }
  if (forced_d != 0) {
    CHECK(forced_d == 1 || (forced_d == 2 && mpz_fdiv_ui(ctx.kn, 8) == 1));
    ctx.params.poly_d = forced_d;
  }
  if (half != 0) ctx.params.half_interval = half;
  CHECK(siqs_ctx_allocate(&ctx));
  siqs_poly_init(&ctx, &poly);
  CHECK(poly.A_search == NULL && poly.q2_search == NULL && !poly.q1_ready);
  d_seen |= 1U << ctx.params.poly_d;
  for (family = 0; family < 2; family++) {
    uint32_t i, marked = 0U;
    int found = siqs_new_family(&ctx, &poly);
    if (poly.q_count == 1) CHECK(poly.q1_ready);
    else if (poly.q_count == 2) CHECK(poly.q2_search != NULL);
    else CHECK(poly.A_search != NULL);
    if (family == 0U) {
      cached_search = poly.A_search;
      cached_pairs = poly.q2_search;
    }
    CHECK(poly.A_search == cached_search && poly.q2_search == cached_pairs);
    for (i = 1U; i < ctx.params.fb_size; i++) marked += ctx.fb_in_a[i] != 0;
    CHECK(marked == (found ? poly.q_count : 0U));
    if (!found) break;
    for (polynomial = 0; polynomial < (extended ? 8U : 3U); polynomial++) {
      case_ctx = &ctx;
      check_polynomial_roots(&ctx, &poly);
      compare_sieve(&ctx);
      total++;
      if (!siqs_next_B(&ctx, &poly)) break;
    }
  }
  CHECK(total != 0);
  if (detailed) {
    printf("  CHECK bits=%u k=%lu d=%u q=%u FB=%u M=%u block=%u polys=%u\n",
           ctx.params.bits, ctx.multiplier, ctx.params.poly_d,
           ctx.params.q_count, ctx.params.fb_size, ctx.params.half_interval,
           ctx.block_length, total);
    fflush(stdout);
  }
  siqs_poly_clear(&ctx, &poly);
  siqs_ctx_clear(&ctx);
  {
    uint32_t count;
    mpz_t *values = siqs_factor_array_release(&result, &count);
    gmp_siqs_free(values, count);
  }
  case_ctx = NULL;
}

static void check_real_polynomials(void) {
  static const uint32_t quick_bits[] = {49, 81, 130, 193, 246, 311, 330};
  static const uint32_t more_bits[] = {33, 36, 37, 43, 65, 96, 104, 114,
    144, 145, 167, 184, 185, 218, 219, 237, 245, 269, 270, 299, 300, 310, 364, 370};
  gmp_randstate_t random;
  mpz_t n;
  uint32_t i;
  case_name = "real-polynomials";

  gmp_randinit_default(random); gmp_randseed_ui(random, 20261003U);
  mpz_init_set_str(n, "100160063", 10);
  check_real_case(n, 0, 0, 0); /* Known q=1 actual-sieve fixture. */
  for (i = 0; i < sizeof(quick_bits) / sizeof(*quick_bits); i++) {
    make_semiprime(n, random, quick_bits[i]);
    check_real_case(n, 0, 0, 0);
  }
  /* Cover d=1 and d=2 explicitly, plus one-root primes dividing k. */
  do { make_semiprime(n, random, 130); } while (mpz_fdiv_ui(n, 8) != 3);
  check_real_case(n, 3, 1, 0);
  check_real_case(n, 3, 2, 0);
  CHECK(d_seen == ((1U << 1) | (1U << 2)) && special_a && special_k);
  if (extended) {
    for (i = 0; i < sizeof(more_bits) / sizeof(*more_bits); i++) {
      make_semiprime(n, random, more_bits[i]);
      check_real_case(n, 0, 0, 0);
    }
    make_semiprime(n, random, 240);
    check_real_case(n, 0, 0, 524544U); /* 1 MiB plus a partial last block. */
  }
  mpz_clear(n); gmp_randclear(random);
  puts("PASS sieve: genuine q=1/q=2 and larger polynomials, d=1/d=2, special roots");
  fflush(stdout);
}

#if SIQS_ONE_HIT_WINDOWS
static int check_one_hit_window_scores(const siqs_ctx_t *plain, siqs_ctx_t *window,
                                       unsigned b) {
  uint32_t peak, *scores = reference_sieve(plain, &peak);
  uint32_t stored_peak = peak > SIQS_SIEVE_SCORE_MAX ? SIQS_SIEVE_SCORE_MAX : peak;
  if (stored_peak > maximum_score) maximum_score = stored_peak;
  for (unsigned repeat = 0; repeat < 2; ++repeat) {
    siqs_run_sieve(window);
    for (uint32_t pos = 0; pos < window->sieve_length; ++pos) {
      uint32_t expected = scores[pos];
      if (window->params.sieve_saturating && expected > SIQS_SIEVE_SCORE_MAX)
        expected = SIQS_SIEVE_SCORE_MAX;
      if (window->sieve[pos] != expected)
        check_fail("q13 B=%u saturation=%u pass=%u pos=%u: expected %u, observed %u",
                   b, (unsigned)window->params.sieve_saturating, repeat, pos,
                   expected, (unsigned)window->sieve[pos]);
    }
    comparisons++;
  }
  free(scores);
  return peak > SIQS_SIEVE_SCORE_MAX;
}

static void check_q13_bounded_tail(void) {
  enum { length = 1024, block_length = 64, window_first = 7 };
  static const uint32_t periods[] = {2, 97, 127, 128, 129, 149, 199, 3U * length + 7U};
  uint32_t hit = (17U << 8U) | 1U;
  siqs_ctx_t ctx;
  case_name = "q13 blocked sparse tail";
  case_ctx = &ctx;
  synthetic_init(&ctx, length, periods, sizeof(periods) / sizeof(periods[0]));
  ctx.params.q_count = 13;
  /* Force one dense row, independent of the host's production block size. */
  ctx.block_length = block_length;
  ctx.block_prime_count = 1;
  ctx.block_root1 = (uint32_t *)check_allocate(1, sizeof(uint32_t));
  ctx.block_root2 = (uint32_t *)check_allocate(1, sizeof(uint32_t));
  ctx.block_step = (uint32_t *)check_allocate(1, sizeof(uint32_t));
  ctx.block_step[0] = block_length % periods[0];
  ctx.last_single_root_prime = periods[1];
  /* 8 * 127 + 7 is the last logical byte. The other root hits padding. */
  ctx.root1[2] = 7;
  ctx.root2[2] = 8;
  for (unsigned i = 3; i < window_first; ++i) ctx.root2[i] = 1;
  ctx.root1[window_first] = 17;
  ctx.root2[window_first] = length;
  memset(ctx.sieve_logp, 1, ctx.params.fb_size);
  ctx.sieve_logp[2] = 8;
  ctx.root_window.first = window_first;
  ctx.root_window.valid = 1;
  ctx.root_window.lists[0] = (siqs_window_hits_t){&hit, 1, 1};

  for (unsigned sat = 0; sat < 2; ++sat) {
    ctx.params.sieve_saturating = sat;
    ctx.active_sieve_initial = sat ? 250 : 0;
    /* Scores alone cannot distinguish a late handoff. The bounded loop
     * includes 128, then the eight-hit tier starts at 129. */
    memset(ctx.sieve, 0, length);
    size_t first_fixed = (sat ? siqs_sieve_sparse_bounded_sat : siqs_sieve_sparse_bounded)(
        ctx.sieve, length, ctx.prime, ctx.root1, ctx.root2, ctx.sieve_logp,
        1, window_first, ctx.last_single_root_prime);
    CHECK(first_fixed == 4);
    ctx.sieve[length] = 0xd3;
    CHECK(check_one_hit_window_scores(&ctx, &ctx, 0) == (int)sat);
    CHECK(ctx.sieve[length - 1U] == (sat ? SIQS_SIEVE_SCORE_MAX : 8U));
    CHECK(ctx.sieve[length] == 0xd3);
  }
  synthetic_clear(&ctx);
  case_ctx = NULL;
  puts("PASS sieve: q13 blocked sparse tail preserves the padding canary");
}

static void check_one_hit_windows(void) {
  enum { fb_size = 6500, first_run = 3251 };
  siqs_ctx_t ctx[2];
  siqs_poly_t poly[2];
  siqs_factor_array_t result[2];
  mpz_t n;
  case_name = "q13 one-hit windows";
  /* (2^107 - 1) * (2^127 - 1). */
  mpz_init_set_str(n, "27606985387162255149739023449107931668458716142620601169954803000803329", 10);
  /* Use the same real A in both contexts. These 13 small A primes leave
   * an eligible one-hit suffix even with a 2 KiB sieve. */
  for (unsigned i = 0; i < 2; ++i) {
    siqs_factor_array_init(&result[i], n);
    siqs_ctx_init(&ctx[i], n, n, &result[i], NULL, 0);
    case_ctx = &ctx[i];
    ctx[i].params.q_count = 13;
    ctx[i].params.max_large_primes = 3;
    ctx[i].params.half_interval = 1024;
    ctx[i].params.fb_size = fb_size;
    ctx[i].buffer_relations = 1;
    CHECK(siqs_ctx_allocate(&ctx[i]));
    ctx[i].residual_first = i == 1;
    siqs_poly_init(&ctx[i], &poly[i]);
    mpz_set_ui(poly[i].A, 1);
    for (uint32_t row = 32, j = 0; j < poly[i].q_count; ++row) {
      CHECK(row < fb_size && ctx[i].prime[row] < ctx[i].sieve_length);
      if (!ctx[i].fb[row].sqrt_kn) continue;
      poly[i].a_index[j++] = row;
      ctx[i].fb_in_a[row] = 1;
      mpz_mul_ui(poly[i].A, poly[i].A, ctx[i].prime[row]);
    }
    mpz_mul_ui(poly[i].DA, poly[i].A, ctx[i].params.poly_d);
  }
  case_ctx = &ctx[1];
  for (int sat = 0; sat <= 1; ++sat) {
    int overflow = 0;
    for (unsigned i = 0; i < 2; ++i) {
      ctx[i].params.sieve_raw_scores = 1;
      ctx[i].params.sieve_saturating = sat;
      memset(ctx[i].sieve_logp, sat ? SIQS_SIEVE_SCORE_TOP - 1U : 1U, first_run);
      memset(ctx[i].sieve_logp + first_run, sat ? SIQS_SIEVE_SCORE_TOP / 2U : 2U,
             fb_size - first_run);
      if (sat) {
        free(ctx[i].sieve_weight_end);
        ctx[i].sieve_weight_end = NULL;
      } else {
        CHECK(ctx[i].sieve_weight_end != NULL);
        ctx[i].sieve_weight_end[1] = first_run;
        ctx[i].sieve_weight_end[2] = fb_size;
      }
      siqs_first_B_and_roots(&ctx[i], &poly[i]);
    }
    CHECK(mpz_cmp(poly[0].A, poly[1].A) == 0);
    CHECK(ctx[0].root_window.first == 0 && ctx[1].root_window.first != 0);
    for (unsigned b = 0; b <= 3U * SIQS_WINDOW_STATES; ++b) {
      if (b != 0) {
        CHECK(siqs_next_B(&ctx[0], &poly[0]));
        CHECK(siqs_next_B(&ctx[1], &poly[1]));
      }
      /* Delay rebuilding when the first high Gray bit rises. It falls again
       * at three times the window size. */
      if (b != SIQS_WINDOW_STATES)
        overflow |= check_one_hit_window_scores(&ctx[0], &ctx[1], b);
    }
    CHECK(overflow == sat);
  }
  for (unsigned i = 0; i < 2; ++i) {
    siqs_poly_clear(&ctx[i], &poly[i]);
    siqs_ctx_clear(&ctx[i]);
    gmp_siqs_free(result[i].values, result[i].count);
    free(result[i].primality);
  }
  case_ctx = NULL;
  mpz_clear(n);
  puts("PASS sieve: q13 Gray windows against conventional roots in both score modes");
}
#endif

static void suite_sieve(void) {
  check_tier_boundaries();
  check_selective_blocking();
  check_two_hit_local();
  check_one_hit_and_maps();
#if SIQS_ONE_HIT_WINDOWS
  check_one_hit_windows();
  check_q13_bounded_tail();
#endif
  check_oracle_overflow();
  check_real_polynomials();
  printf("PASS sieve: %u comparisons, maximum observed physical score %u/255\n",
         comparisons, maximum_score);
}

static void check_policy_curves(void) {
  static const siqs_policy_curve_t line = {60.0, 1.25, 167, UINT16_MAX};
  static const siqs_policy_curve_t ramp = {60.0, 80.0, 167, 177};
  static const siqs_policy_curve_t descending = {120.0, 60.0, 167, 177};
  static const siqs_policy_curve_t exact = {1.0e16, 0.125, 167, 177};
  static const siqs_policy_curve_t single = {7.25, 7.25, 167, 167};
  static const siqs_policy_curve_t derived = {0.0, 0.0, UINT16_MAX, UINT16_MAX};
  case_name = "linear-and-endpoint-curves";
  CHECK(siqs_policy_curve_value(&line, 160) == 51.25);
  CHECK(siqs_policy_curve_value(&line, 180) == 76.25);
  CHECK(siqs_policy_curve_value(&ramp, 167) == ramp.begin);
  CHECK(siqs_policy_curve_value(&ramp, 172) == 70.0);
  CHECK(siqs_policy_curve_value(&ramp, 177) == ramp.step_or_end);
  CHECK(siqs_policy_curve_value(&descending, 172) == 90.0);
  CHECK(siqs_policy_curve_value(&exact, 167) == exact.begin);
  CHECK(siqs_policy_curve_value(&exact, 177) == exact.step_or_end);
  CHECK(siqs_policy_curve_value(&single, 167) == single.begin);
  CHECK(siqs_policy_derived_r(&derived) && !siqs_policy_derived_r(&line));
  puts("PASS policies: linear extrapolation, interpolation, exact endpoints, one-bit ramps and R sentinel");
}

static void check_policy_bounds(void) {
  siqs_ctx_t ctx;
  uint64_t expected;
  case_name = "factor-base-relative-bounds";
  memset(&ctx, 0, sizeof(ctx));
  ctx.largest_fb_prime = 1009;
  ctx.params.lp_multiplier = 1.25;
  ctx.params.sieve_hit_bound_nominal = 10.0;
  ctx.params.sieve_hit_residual_multiplier = 2.0;
  ctx.params.max_large_primes = 1;
  siqs_set_large_prime_bounds(&ctx);
  CHECK(ctx.params.large_prime_bound == 1261 && ctx.params.smooth_bound == 1261);
  CHECK(ctx.params.sieve_hit_bound == 2522.0);
  ctx.params.max_large_primes = 2;
  siqs_set_large_prime_bounds(&ctx);
  expected = UINT64_C(1261) * UINT64_C(1009);
  CHECK(ctx.params.large_prime_bound == 1261 && ctx.params.smooth_bound == expected);
  CHECK(ctx.params.sieve_hit_bound == 2.0 * (double)expected);
  ctx.params.residual_multiplier = 2.5;
  siqs_set_large_prime_bounds(&ctx);
  CHECK(ctx.params.large_prime_bound == 1261 && ctx.params.smooth_bound == 2545202);
  ctx.params.max_large_primes = 1;
  siqs_set_large_prime_bounds(&ctx);
  CHECK(ctx.params.smooth_bound == 2522);
  ctx.params.sieve_hit_bound_nominal = 1.0e8;
  siqs_set_large_prime_bounds(&ctx);
  CHECK(ctx.params.sieve_hit_bound == 1.0e8);
  ctx.params.lp_multiplier = DBL_MAX;
  ctx.params.residual_multiplier = 0.0;
  siqs_set_large_prime_bounds(&ctx);
  CHECK(ctx.params.large_prime_bound == SIQS_LP_MAX && ctx.params.smooth_bound == SIQS_LP_MAX);
  ctx.params.max_large_primes = 2;
  siqs_set_large_prime_bounds(&ctx);
  CHECK(ctx.params.smooth_bound == SIQS_LP_MAX * UINT64_C(1009));
  ctx.largest_fb_prime = UINT32_MAX;
  ctx.params.residual_multiplier = DBL_MAX;
  siqs_set_large_prime_bounds(&ctx);
  CHECK(ctx.params.smooth_bound == UINT64_MAX);
  ctx.params.residual_multiplier = 0.0;
  siqs_set_large_prime_bounds(&ctx);
  CHECK(ctx.params.smooth_bound == UINT64_MAX);
  CHECK(siqs_bound_product(UINT64_MAX, 2, UINT64_MAX) == UINT64_MAX);
  CHECK(siqs_bound_product(UINT64_MAX, 0, UINT64_MAX) == 0);
  CHECK(siqs_scaled_bound(1009, 1.25, UINT64_MAX) == 1261);
  CHECK(siqs_scaled_bound(UINT64_C(9007199254740993), 1.0, UINT64_MAX) ==
        UINT64_C(9007199254740993));
  CHECK(siqs_scaled_bound(UINT64_MAX, 1.0, UINT64_MAX) == UINT64_MAX);
  CHECK(siqs_scaled_bound(UINT64_MAX, 1.5, UINT64_MAX) == UINT64_MAX);
  CHECK(siqs_scaled_bound(1, (double)UINT64_MAX, UINT64_MAX) == UINT64_MAX);
  CHECK(siqs_scaled_bound(1, DBL_MAX, UINT64_MAX) == UINT64_MAX);
  CHECK(siqs_scaled_bound(UINT64_C(4294967297), 4294967297.0, UINT64_MAX) == UINT64_MAX);
  CHECK(siqs_scaled_bound(0, DBL_MAX, UINT64_MAX) == 0);
  puts("PASS policies: fractional/integral K, capped LP, coupled/independent R, final sieve bounds and saturation");
}

static void check_policy_profiles(void) {
  static const struct { uint32_t last; double k; } original[] = {
    {95, 1.0}, {103, 2.0}, {144, 4.0}, {197, 27.5},
    {218, 30.5}, {236, 48.0}, {245, 72.0}
  };
  siqs_policy_t policy;
  siqs_ctx_t ctx;
  uint32_t bits, i, index = 0;
  case_name = "primary-and-recovery-K-values";
  memset(&ctx, 0, sizeof(ctx));
  ctx.largest_fb_prime = 1009;
  for (bits = MPU_SIQS_MIN_BITS; bits <= MPU_SIQS_MAX_2LP_BITS; bits++) {
    siqs_resolve_policy(&policy, bits, NULL);
    CHECK(policy.lp_multiplier >= 1.0);
    if (bits >= 246 && bits <= 269) {
      CHECK(policy.max_large_primes == 2 && policy.lp_multiplier == 112.0);
      CHECK(policy.residual_multiplier == 168.0);
      ctx.params.lp_multiplier = policy.lp_multiplier;
      ctx.params.residual_multiplier = policy.residual_multiplier;
      ctx.params.max_large_primes = policy.max_large_primes;
      siqs_set_large_prime_bounds(&ctx);
      CHECK(ctx.params.large_prime_bound == UINT64_C(112) * 1009U);
      CHECK(ctx.params.smooth_bound == UINT64_C(168) * 1009U * 1009U);
      continue;
    }
    if (bits >= 270 && bits <= 299) {
      double t = (double)(bits - 270U) / 29.0;
      double k_l = 112.0 + 54.0 * t;
      double k_r = 168.0 + 82.0 * t;
      CHECK(policy.max_large_primes == 2);
      CHECK(fabs(policy.lp_multiplier - k_l) < 1e-12);
      CHECK(fabs(policy.residual_multiplier - k_r) < 1e-12);
      ctx.params.lp_multiplier = policy.lp_multiplier;
      ctx.params.residual_multiplier = policy.residual_multiplier;
      ctx.params.max_large_primes = policy.max_large_primes;
      siqs_set_large_prime_bounds(&ctx);
      CHECK(ctx.params.large_prime_bound == (uint64_t)(k_l * 1009.0));
      CHECK(ctx.params.smooth_bound == (uint64_t)(k_r * (1009.0 * 1009.0)));
      continue;
    }
    if (bits > 245) {
      CHECK(policy.max_large_primes == 2);
      ctx.params.lp_multiplier = policy.lp_multiplier;
      ctx.params.residual_multiplier = policy.residual_multiplier;
      ctx.params.max_large_primes = policy.max_large_primes;
      siqs_set_large_prime_bounds(&ctx);
      CHECK(ctx.params.large_prime_bound == (uint64_t)(policy.lp_multiplier * 1009.0));
      if (policy.residual_multiplier == 0.0)
        CHECK(ctx.params.smooth_bound == ctx.params.large_prime_bound * 1009U);
      else
        CHECK(ctx.params.smooth_bound ==
              (uint64_t)(policy.residual_multiplier * (1009.0 * 1009.0)));
      continue;
    }
    CHECK(policy.residual_multiplier == 0.0);
    while (bits > original[index].last) index++;
    /* The merged q8 band ramps K_L from 8 to 20 instead of stepping it. */
    {
      double expected_k = bits >= 145 && bits <= 184
          ? 8.0 + 12.0 * ((double)(bits - 145U) / 39.0)
          : original[index].k;
      CHECK(policy.max_large_primes == 1);
      CHECK(fabs(policy.lp_multiplier - expected_k) < 1e-12);
      ctx.params.lp_multiplier = policy.lp_multiplier;
      ctx.params.residual_multiplier = policy.residual_multiplier;
      ctx.params.max_large_primes = policy.max_large_primes;
      siqs_set_large_prime_bounds(&ctx);
      CHECK(ctx.params.large_prime_bound == (uint64_t)(expected_k * 1009.0));
    }
    CHECK(ctx.params.smooth_bound == ctx.params.large_prime_bound);
  }
  for (i = 0; i < SIQS_RECOVERY_POLICY_COUNT; i++) {
    const siqs_policy_band_t *band = &siqs_recovery_policies[i];
    for (bits = band->first_bits; bits <= band->last_bits; bits++) {
      siqs_resolve_policy(&policy, bits, band);
      CHECK(policy.max_large_primes == 1 && policy.residual_multiplier == 0.0);
      CHECK(policy.lp_multiplier == (i < 2 ? 1.0 : 60.0));
    }
  }
  /* Check eligibility and attempt order, including the overlap at50. */
  CHECK(SIQS_RECOVERY_POLICY_COUNT == 5);
  for (bits = MPU_SIQS_MIN_BITS; bits <= MPU_SIQS_MAX_BITS; bits++) {
    uint32_t expected[3], count = 0, next = 0;
    if (bits <= 41) { expected[count++] = 0; expected[count++] = 1; }
    if (bits <= 50) expected[count++] = 2;
    if (bits >= 50 && bits <= 64) {
      expected[count++] = 3; expected[count++] = 4;
    }
    for (i = 0; i < count; i++)
      CHECK(siqs_next_policy(bits, &next) == &siqs_recovery_policies[expected[i]]);
    CHECK(siqs_next_policy(bits, &next) == NULL);
  }
  puts("PASS policies: every primary bit and recovery profile, routing, smooth/1LP K values and q8 ramp");
}

static void check_frozen_upper_band(void) {
  uint32_t i, found = 0;
  case_name = "upper-band-independent-of-supported-limit";
  for (i = 0; i < SIQS_POLICY_BAND_COUNT; i++) {
    const siqs_policy_band_t *band = &siqs_policy_bands[i];
    if (band->first_bits != 331U && band->first_bits != 361U) continue;
    found++;
    CHECK(band->last_bits == (band->first_bits == 331U ? 360U : 400U));
    /* Splitting M tuning must not restart either original K ramp. */
    CHECK(band->k_l.first_bits == 331U && band->k_l.last_bits == 400U);
    CHECK(band->k_r.first_bits == 331U && band->k_r.last_bits == 400U);
  }
  CHECK(found == 2U);
  puts("PASS policies: split 331-400 bands retain K endpoints independent of the supported-size limit");
}

static void check_policy_errors(void) {
#ifndef _WIN32
  unsigned int fixture;
  case_name = "invalid-policy-errors";
  fflush(NULL);
  for (fixture = 0; fixture < 11; fixture++) {
    int status;
    pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
      siqs_policy_curve_t curve = {1.0, 1.0, 300, 310};
      siqs_policy_band_t band = *siqs_policy_band(300);
      siqs_policy_t policy;
      uint32_t bits = 300;
      if (freopen("/dev/null", "w", stderr) == NULL) _exit(1);
      switch (fixture) {
        case 0: bits = 299; break; /* even a constant RAMP cannot extrapolate */
        case 1: bits = 311; break;
        case 2: curve.first_bits = 311; break;
        case 3: curve.last_bits = 300; curve.step_or_end = 2.0; break;
        case 4: curve.first_bits = curve.last_bits = UINT16_MAX; break;
        case 5: curve.first_bits = UINT16_MAX; break;
        case 6: curve.begin = HUGE_VAL; break;
        case 7: band.k_l.begin = band.k_l.step_or_end = 0.0; break;
        case 8: band.k_r = curve; band.k_r.begin = band.k_r.step_or_end = 0.0; break;
        case 9: band.k_r = curve; band.k_r.begin = band.k_r.step_or_end = -1.0; break;
        case 10: curve.begin = DBL_MAX; curve.step_or_end = DBL_MAX;
                 curve.first_bits = 1; curve.last_bits = UINT16_MAX; break;
      }
      if (fixture >= 7 && fixture <= 9) siqs_resolve_policy(&policy, 300, &band);
      else (void)siqs_policy_curve_value(&curve, bits);
      _exit(0);
    }
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 3);
  }
  puts("PASS policies: invalid ranges, extrapolation, numeric sentinel misuse, nonfinite values and invalid K rejected");
#else
  puts("SKIP policies: fatal-diagnostic checks require POSIX fork");
#endif
}

#include "siqs-check-bounds.inc.c"

static void suite_policies(void) {
  check_policy_curves();
  check_policy_bounds();
  check_policy_profiles();
  check_frozen_upper_band();
  check_policy_errors();
  check_arithmetic_bounds();
  check_parameter_envelope();
  check_upper_policy_sweep();
  check_extended_policy_sweep();
  check_first_sieved_bounds();
  check_allocation_errors();
}

#include "siqs-check-relations.inc.c"
#include "siqs-check-matrix.inc.c"
#include "siqs-check-workers.inc.c"
#include "siqs-check-bids.inc.c"
#include "siqs-check-cofactors.inc.c"
#include "siqs-check-scores.inc.c"
#include "siqs-check-setup.inc.c"

typedef struct {
  const char *name;
  const char *description;
  void (*run)(void);
} check_suite_t;

static const check_suite_t suites[] = {
  {"policies", "K curves, exact endpoints, LP/R bounds, saturation and recovery policies",
   suite_policies},
  {"sieve", "wide-score oracle, byte kernels, blocking, roots, candidate maps",
   suite_sieve},
  {"scores", "exact certificates, raw scanning, saturation and fine-filter safety",
   suite_scores},
  {"setup", "opt-in production upper-policy factor bases, A families and roots",
   suite_setup},
  {"relations", "congruences, cycle paths, ownership, partition and exponent limits",
   suite_relations},
  {"matrix", "original-column oracles, reduction, packing and nullspace solvers",
   suite_matrix},
  {"bids", "scalar/packed prefixes, incremental dependencies, completion and soft budgets",
   suite_bids},
  {"workers", "pthread pool lifecycle, reuse, shutdown and injected failures",
   suite_workers},
  {"cofactors", "split counters, acceptance, bounded nested SIQS and quiet/reentrant calls",
   suite_cofactors}
};

static void usage(void) {
  puts("usage: siqs-check [--suite all|policies|sieve|scores|setup|relations|matrix|bids|workers|cofactors] [--extended] [--verbose] [--list]");
}

int main(int argc, char **argv) {
  const char *selected = "all";
  uint32_t i, ran = 0;
  int argument;
  for (argument = 1; argument < argc; argument++) {
    if (strcmp(argv[argument], "--suite") == 0 && argument + 1 < argc)
      selected = argv[++argument];
    else if (strcmp(argv[argument], "--extended") == 0) extended = 1;
    else if (strcmp(argv[argument], "--verbose") == 0) detailed = 1;
    else if (strcmp(argv[argument], "--help") == 0) { usage(); return 0; }
    else if (strcmp(argv[argument], "--list") == 0) {
      for (i = 0; i < sizeof(suites) / sizeof(*suites); i++)
        printf("%s: %s\n", suites[i].name, suites[i].description);
      return 0;
    } else { usage(); return 2; }
  }
  verbose_level = 0;
  printf("SIQS checks: block maximum %u bytes, %s suite\n",
         (unsigned)SIQS_SIEVE_BLOCK_SIZE, extended ? "extended" : "quick");
  fflush(stdout);
  for (i = 0; i < sizeof(suites) / sizeof(*suites); i++)
    if (strcmp(selected, "all") == 0 || strcmp(selected, suites[i].name) == 0) {
      suite_name = suites[i].name;
      suites[i].run();
      ran++;
    }
  if (ran == 0) { fprintf(stderr, "unknown suite: %s\n", selected); return 2; }
  puts("SIQS checks: all enabled checks passed.");
  return 0;
}
