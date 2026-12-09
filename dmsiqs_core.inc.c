/* Canonical job and relation payloads. Included by siqs.c after PSIQS. */
#include "dmsiqs_registry.h"
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/wait.h>

#if !defined(PSIQS) || !SIQS_RESIDUAL_FIRST
# error "dmsiqs requires the pthread residual-first build"
#endif

#define DS_MPZ_BYTES ((DMSIQS_MAX_BITS + 7U) / 8U)
#define DS_RELATION_FACTORS 1024U
/* Both peers derive the wire layout from the factor-base size in setup. */
#define DS_FACTOR_ROW_BITS 21U
#define DS_FACTOR_ROW_MASK ((1U << DS_FACTOR_ROW_BITS) - 1U)
#define DS_WIDE_FACTOR_ROW_BITS 22U
#define DS_WIDE_FACTOR_ROW_MASK ((1U << DS_WIDE_FACTOR_ROW_BITS) - 1U)

#if DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024
# error "dmsiqs requires IEEE binary64 doubles"
#endif

/* Only resolved fields used during collection are transmitted. The host
 * passes its exact score weights and thresholds across architecture changes. */
#define DS_PARAMS_U32(X) \
  X(fb_size) X(half_interval) X(q_count) X(poly_d) X(max_large_primes) \
  X(sieve_start) X(sieve_free_units) X(tlp_cutoff)
#define DS_PARAMS_U8(X) \
  X(sieve_initial) X(stage1_bias) X(sieve_raw_scores) X(sieve_saturating)

static void ds_put_mpz(ds_buf *buf, const mpz_t value) {
  unsigned char bytes[DS_MPZ_BYTES];
  size_t count = 0;
  if (mpz_sgn(value) < 0 || mpz_sizeinbase(value, 2) > DMSIQS_MAX_BITS) {
    buf->bad = 1;
    return;
  }
  mpz_export(bytes, &count, 1, 1, 1, 0, value);
  ds_put_u8(buf, (uint8_t)count);
  ds_put_bytes(buf, bytes, count);
}

static int ds_get_mpz(ds_reader *r, mpz_t value) {
  uint8_t count = ds_get_u8(r);
  const unsigned char *bytes = ds_get_bytes(r, count);
  if (r->bad || count > DS_MPZ_BYTES || (count && bytes[0] == 0))
    return 0;
  if (count == 0) mpz_set_ui(value, 0);
  else mpz_import(value, count, 1, 1, 1, 0, bytes);
  return 1;
}

static void ds_put_double(ds_buf *buf, double value) {
  uint64_t word;
  memcpy(&word, &value, sizeof(word));
  ds_put_u64(buf, word);
}

static double ds_get_double(ds_reader *r) {
  uint64_t word = ds_get_u64(r);
  double value;
  memcpy(&value, &word, sizeof(word));
  return value;
}

static void ds_encode_setup_header(ds_buf *buf, const siqs_ctx_t *ctx) {
  const siqs_parameters_t *p = &ctx->params;
  ds_put_mpz(buf, ctx->n);
  ds_put_u32(buf, (uint32_t)ctx->multiplier);
#define DS_SEND_U32(field) ds_put_u32(buf, p->field);
  DS_PARAMS_U32(DS_SEND_U32)
#undef DS_SEND_U32
#define DS_SEND_U8(field) ds_put_u8(buf, p->field);
  DS_PARAMS_U8(DS_SEND_U8)
#undef DS_SEND_U8
  ds_put_u32(buf, p->sieve_score_bound);
  ds_put_u64(buf, p->large_prime_bound);
  ds_put_u64(buf, p->smooth_bound);
  ds_put_double(buf, p->log_scale);
}

static int ds_encode_setup(ds_buf *buf, const siqs_ctx_t *ctx) {
  uint32_t i;
  ds_encode_setup_header(buf, ctx);
  for (i = 0; i < ctx->params.fb_size; ++i) {
    ds_put_u32(buf, ctx->fb[i].p);
    ds_put_u32(buf, ctx->fb[i].sqrt_kn);
    ds_put_u8(buf, ctx->fb[i].logp);
  }
  return !buf->bad;
}

/* FNV-1a over the big-endian prime and root bytes in factor-base row order. */
static uint64_t ds_factor_base_checksum(const siqs_ctx_t *ctx) {
  uint64_t hash = UINT64_C(14695981039346656037);
  uint32_t i;
  for (i = 0; i < ctx->params.fb_size; ++i) {
    uint64_t row = (uint64_t)ctx->fb[i].p << 32 | ctx->fb[i].sqrt_kn;
    unsigned shift;
    for (shift = 64; shift != 0; shift -= 8) {
      hash ^= (uint8_t)(row >> (shift - 8));
      hash *= UINT64_C(1099511628211);
    }
  }
  return hash;
}

static int ds_encode_compact_setup(ds_buf *buf, const siqs_ctx_t *ctx) {
  uint32_t i = 0;
  ds_encode_setup_header(buf, ctx);
  ds_put_u64(buf, ds_factor_base_checksum(ctx));
  while (i < ctx->params.fb_size) {
    uint8_t weight = ctx->fb[i].logp;
    do { ++i; } while (i < ctx->params.fb_size && ctx->fb[i].logp == weight);
    ds_put_u8(buf, weight);
    ds_put_u32(buf, i);
  }
  return !buf->bad;
}

/* Validate the runs before rebuilding. With fb supplied, install their exact
 * weights into the verified rows. Each length is a cumulative row count. */
static int ds_setup_weights(ds_reader *r, uint32_t size, siqs_fb_t *fb) {
  uint32_t i = 0;
  while (i < size) {
    uint8_t weight = ds_get_u8(r);
    uint32_t end = ds_get_u32(r);
    if (r->bad || weight >= SIQS_SIEVE_SCORE_TOP || end <= i || end > size)
      return 0;
    if (fb != NULL)
      for (; i < end; ++i) fb[i].logp = weight;
    i = end;
  }
  return ds_reader_done(r);
}

static void ds_worker_clear(siqs_ctx_t *ctx, siqs_factor_array_t *result) {
  siqs_ctx_clear(ctx);
  gmp_siqs_free(result->values, result->count);
  free(result->primality);
  memset(result, 0, sizeof(*result));
}

static int ds_worker_setup(ds_reader *r, siqs_ctx_t *ctx,
                           siqs_factor_array_t *result, uint32_t threads,
                           int compact) {
  siqs_parameters_t *p = &ctx->params;
  uint32_t i, previous = 0, score_bound;
  int mismatch = 0;
  mpz_inits(ctx->n, ctx->kn, ctx->eval.y, ctx->eval.q, ctx->eval.rest,
            ctx->tlp_upper, NULL);
  if (!ds_get_mpz(r, ctx->n) || !mpz_odd_p(ctx->n)) goto invalid;
  p->bits = (uint32_t)mpz_sizeinbase(ctx->n, 2);
  if (p->bits < DMSIQS_MIN_BITS || p->bits > DMSIQS_MAX_BITS) goto invalid;
  ctx->multiplier = ds_get_u32(r);
  if (ctx->multiplier == 0 || ctx->multiplier > 4095U) goto invalid;
  mpz_mul_ui(ctx->kn, ctx->n, ctx->multiplier);
#define DS_RECV_U32(field) p->field = ds_get_u32(r);
  DS_PARAMS_U32(DS_RECV_U32)
#undef DS_RECV_U32
#define DS_RECV_U8(field) p->field = ds_get_u8(r);
  DS_PARAMS_U8(DS_RECV_U8)
#undef DS_RECV_U8
  score_bound = ds_get_u32(r);
  p->large_prime_bound = ds_get_u64(r);
  p->smooth_bound = ds_get_u64(r);
  p->log_scale = ds_get_double(r);
  if (r->bad || p->fb_size > DS_WIDE_FACTOR_ROW_MASK ||
      p->fb_size > SIQS_PACKED_FACTOR_ROW_MASK ||
      p->fb_size <= p->q_count || p->sieve_start == 0 ||
      p->sieve_start > SIQS_POSTFILTER_MAX_SMALL ||
      p->sieve_start >= p->fb_size || p->q_count < 2 ||
      p->q_count > SIQS_MAX_A_PRIMES ||
      p->poly_d != (mpz_fdiv_ui(ctx->kn, 8) == 1 ? 2U : 1U) ||
      p->half_interval < SIQS_SIEVE_ALIGN ||
      p->half_interval > SIQS_HALF_INTERVAL_MAX ||
      (p->half_interval & (SIQS_SIEVE_ALIGN - 1U)) != 0 ||
      (p->max_large_primes != 2 && p->max_large_primes != 3) ||
      (p->bits > MPU_SIQS_MAX_2LP_BITS && p->max_large_primes != 3) ||
      p->large_prime_bound > SIQS_LP_MAX || p->smooth_bound == 0 ||
      p->sieve_free_units >= SIQS_SIEVE_SCORE_TOP ||
      p->sieve_initial >= SIQS_SIEVE_SCORE_TOP ||
      p->sieve_raw_scores > 1 || p->sieve_saturating > 1 ||
      score_bound > UINT16_MAX || !(p->log_scale > 0 && isfinite(p->log_scale)))
    goto invalid;
  p->sieve_score_bound = (uint16_t)score_bound;
  siqs_factor_array_init(result, ctx->n);
  ctx->result = result;
  ctx->original_n = ctx->n;
  if (compact) {
    uint64_t checksum = ds_get_u64(r);
    ds_reader weights = *r;
    if (!ds_setup_weights(r, p->fb_size, NULL)) goto invalid;
    if (!siqs_build_factor_base(ctx) || ds_factor_base_checksum(ctx) != checksum) {
      mismatch = 1;
      goto invalid;
    }
    if (!ds_setup_weights(&weights, p->fb_size, ctx->fb)) goto invalid;
    previous = ctx->largest_fb_prime;
  } else {
    if (r->left != (size_t)p->fb_size * 9U) goto invalid;
    ctx->fb = siqs_calloc(p->fb_size, sizeof(*ctx->fb));
    for (i = 0; i < p->fb_size; ++i) {
      uint32_t prime = ds_get_u32(r), root = ds_get_u32(r);
      uint8_t weight = ds_get_u8(r);
      if (prime <= previous || prime >= UINT32_C(0x80000000) ||
          (i == 0 ? prime != 2 : !(prime & 1U)) || root >= prime ||
          weight >= SIQS_SIEVE_SCORE_TOP ||
          (uint64_t)root * root % prime != mpz_fdiv_ui(ctx->kn, prime))
        goto invalid;
      ctx->fb[i].p = previous = prime;
      ctx->fb[i].sqrt_kn = root;
      ctx->fb[i].logp = weight;
    }
  }
  if (!ds_reader_done(r) || p->large_prime_bound < previous) goto invalid;
  ctx->largest_fb_prime = previous;
  if (p->max_large_primes == 3) {
    /* The host sends the resolved cutoff, which can come from a journal. */
    if (p->tlp_cutoff <= previous) goto invalid;
    siqs_tlp_set_upper(ctx);
    siqs_tlp_policy_init(ctx);
    ctx->residual_first = 1;
  }
  ctx->nthreads = threads;
  ctx->cofactor_rng.state = siqs_mix64(mpz_fdiv_ui(ctx->n, 4294967291UL));
  ctx->distributed_worker = 1;
  siqs_workspace_allocate(ctx);
  if (p->max_large_primes == 3) {
    siqs_tlp_init(ctx);
    siqs_rf_init(ctx);
  }
  return 1;

invalid:
  ds_worker_clear(ctx, result);
  return mismatch ? -1 : 0;
}

static unsigned ds_factor_row_bits(uint32_t fb_size) {
  return fb_size <= DS_FACTOR_ROW_MASK ? DS_FACTOR_ROW_BITS : DS_WIDE_FACTOR_ROW_BITS;
}

static int ds_encode_relation(ds_buf *buf, const siqs_raw_relation_t *raw,
                              uint32_t fb_size) {
  unsigned row_bits = ds_factor_row_bits(fb_size);
  uint32_t i;
  uint8_t count = raw->lp3 > 1 ? 3U : raw->lp1 > 1 ? 2U : raw->lp2 > 1;
  if (raw->lp3 == 0 || raw->nfactors > DS_RELATION_FACTORS) return 0;
  ds_put_mpz(buf, raw->y);
  ds_put_u8(buf, count);
  if (count >= 2) ds_put_u64(buf, raw->lp1);
  if (count >= 1) ds_put_u64(buf, raw->lp2);
  if (count == 3) ds_put_u64(buf, raw->lp3);
  ds_put_u32(buf, raw->nfactors);
  for (i = 0; i < raw->nfactors; ++i) {
    uint32_t row = siqs_raw_factor_row(raw, i);
    uint32_t exponent = siqs_raw_factor_exponent(raw, i);
    if (row > fb_size || row >= (1U << row_bits) || exponent == 0 ||
        exponent > (UINT32_MAX >> row_bits) || exponent > SIQS_PACKED_FACTOR_EXP_MAX)
      return 0;
    ds_put_u32(buf, row | (exponent << row_bits));
  }
  return !buf->bad;
}

static siqs_raw_relation_t *ds_decode_relation(siqs_ctx_t *ctx, ds_reader *r,
                                               mpz_t y) {
  uint64_t labels[3] = {1, 1, 1}, previous = ctx->largest_fb_prime;
  unsigned row_bits = ds_factor_row_bits(ctx->params.fb_size);
  uint32_t row_mask = (1U << row_bits) - 1U;
  uint32_t i, count, nfactors;
  siqs_factor_t factors[DS_RELATION_FACTORS];
  if (!ds_get_mpz(r, y) || mpz_cmp(y, ctx->n) >= 0) return NULL;
  count = ds_get_u8(r);
  if (count > ctx->params.max_large_primes) return NULL;
  for (i = 0; i < count; ++i) {
    uint64_t label = ds_get_u64(r);
    if (label < previous || label <= ctx->largest_fb_prime ||
        label > ctx->params.large_prime_bound)
      return NULL;
    labels[count == 1 ? 1 : i] = previous = label;
  }
  nfactors = ds_get_u32(r);
  if (r->bad || nfactors > DS_RELATION_FACTORS || nfactors > r->left / 4U)
    return NULL;
  for (i = 0; i < nfactors; ++i) {
    uint32_t packed = ds_get_u32(r);
    uint32_t row = packed & row_mask;
    uint32_t exponent = packed >> row_bits;
    if (row > ctx->params.fb_size || exponent == 0 || exponent > SIQS_PACKED_FACTOR_EXP_MAX ||
        (i != 0 && row <= factors[i-1].row)) return NULL;
    factors[i].row = row;
    factors[i].exponent = exponent;
  }
  return siqs_raw_relation_new3(ctx, y, factors, nfactors,
                               labels[0], labels[1], labels[2]);
}

static int ds_import_relations(siqs_ctx_t *ctx, ds_reader *r, uint32_t *records) {
  uint32_t i, count = ds_get_u32(r);
  ds_reader admission = *r;
  mpz_t y;
  int valid = 0;
  *records = 0;
  if (r->bad || count == 0 || count > r->left / 6U) return 0;
  mpz_init(y);
  /* Validate the entire frame before changing the collector. Packed partials
   * use a stack-like arena, so release each one while it is still the tail. */
  for (i = 0; i < count; ++i) {
    siqs_raw_relation_t *raw = ds_decode_relation(ctx, r, y);
    int congruent;
    if (raw == NULL) goto done;
    congruent = siqs_raw_relation_congruent(ctx, raw);
    siqs_raw_relation_free(ctx, raw);
    if (!congruent) goto done;
  }
  if (!ds_reader_done(r)) goto done;
  /* Replay the immutable bytes in wire order. Admission can now retain the
   * record or reclaim it immediately after archiving or deduplication. */
  for (i = 0; i < count && !ctx->factor_found; ++i) {
    siqs_raw_relation_t *raw = ds_decode_relation(ctx, &admission, y);
    if (raw == NULL) croak("DMSIQS: failed to decode a validated relation");
    siqs_accept_raw_relation(ctx, raw);
  }
  *records = count;
  valid = 1;
done:
  mpz_clear(y);
  return valid;
}

static int ds_import_divisor(siqs_ctx_t *ctx, ds_reader *r) {
  mpz_t value;
  int valid;
  mpz_init(value);
  valid = ds_get_mpz(r, value) && ds_reader_done(r) &&
          mpz_cmp_ui(value, 1) > 0 && mpz_cmp(value, ctx->n) < 0 &&
          mpz_divisible_p(ctx->n, value);
  if (valid && siqs_insert_divisor(ctx->result, value)) ctx->factor_found = 1;
  mpz_clear(value);
  return valid;
}

static int ds_choose_family(siqs_ctx_t *ctx, siqs_poly_t *poly) {
  return ctx->journal != NULL ? siqs_choose_A(ctx, poly) : siqs_choose_A_sar(ctx, poly);
}

#include "dmsiqs_worker.inc.c"
#include "dmsiqs_host.inc.c"

mpz_t *dmsiqs_factor(ds_host *host, const mpz_t n, uint32_t *nfactors,
                     uint32_t trial_start, int verbose, uint32_t threads,
                     uint32_t flags, siqs_journal_t *journal) {
  return siqs_factor_with_journal(n, nfactors, trial_start, verbose,
                                 threads, journal, flags, host);
}

void dmsiqs_close(ds_host *host, siqs_journal_t *journal, int verbose) {
  ds_host_close(host, journal, verbose);
}

int dmsiqs_worker(const char *address, const char *port, uint32_t threads,
                  const char *name, const char *coordinator, const char *pool,
                  const char *advertise, int verbose, unsigned eager_release) {
  int listener = ds_listen(address, port);
  if (listener < 0) {
    fprintf(stderr, "dmsiqs: could not listen on %s:%s\n", address, port);
    return 1;
  }
  return ds_worker_server(listener, -1, address, port, threads, name, coordinator,
                          pool, advertise, verbose, eager_release);
}

void dmsiqs_local_stop(ds_local_worker *worker) {
  const struct timespec interval = {0, 10 * 1000 * 1000};
  double deadline;
  if (worker->pid <= 0) return;
  close(worker->control);
  deadline = ds_now() + 2.0;
  for (;;) {
    pid_t result = waitpid(worker->pid, NULL, WNOHANG);
    if (result > 0 || (result < 0 && errno != EINTR)) break;
    if (ds_now() >= deadline) {
      /* A stopped worker cannot observe the closed control socket. */
      if (kill(worker->pid, SIGKILL) == 0 || errno == ESRCH)
        while (waitpid(worker->pid, NULL, 0) < 0 && errno == EINTR) {}
      break;
    }
    nanosleep(&interval, NULL);
  }
  worker->pid = 0;
}

/* Fork before host threads or journal I/O. Keep the bound listening socket
 * open across the fork so the chosen port cannot be taken in between. */
int dmsiqs_local_start(ds_local_worker *worker, uint32_t threads, int verbose) {
  static const char address[] = "127.0.0.1";
  struct sockaddr_in bound;
  struct sigaction child_exit = {.sa_handler = SIG_DFL};
  socklen_t length = sizeof(bound);
  int control[2], flags, listener = ds_listen(address, "0");
  char port[6], ready;
  ssize_t received;
  pid_t child;
  if (listener < 0) return 0;
  /* A queued connection can disappear between poll and accept. */
  flags = fcntl(listener, F_GETFL);
  /* Keep the child waitable, even if the caller inherited SIGCHLD ignored. */
  sigemptyset(&child_exit.sa_mask);
  if (flags < 0 || fcntl(listener, F_SETFL, flags | O_NONBLOCK) < 0 ||
      getsockname(listener, (struct sockaddr *)&bound, &length) < 0 ||
      sigaction(SIGCHLD, &child_exit, NULL) < 0 ||
      socketpair(AF_UNIX, SOCK_STREAM, 0, control) < 0) {
    close(listener);
    return 0;
  }
  snprintf(port, sizeof(port), "%u", (unsigned)ntohs(bound.sin_port));
  child = fork();
  if (child == 0) {
    close(control[0]);
    /* On Ctrl-C, exit when the host closes its control socket. */
    if (signal(SIGINT, SIG_IGN) == SIG_ERR) _exit(1);
    _exit(ds_worker_server(listener, control[1], address, port, threads, "local",
                           NULL, NULL, NULL, verbose, DS_EAGER_RELEASE_NONE));
  }
  close(control[1]);
  close(listener);
  if (child < 0) {
    close(control[0]);
    return 0;
  }
  worker->pid = child;
  worker->control = control[0];
  do {
    received = read(worker->control, &ready, 1);
  } while (received < 0 && errno == EINTR);
  if (received != 1 || ready != 'R') {
    dmsiqs_local_stop(worker);
    return 0;
  }
  snprintf(worker->endpoint, sizeof(worker->endpoint), "%s:%s", address, port);
  return 1;
}
