/* The connection manager owns collection state and publishes completed
 * originals. Its private pool uses the ordinary pthread sieve and 3LP jobs. */

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

#define DS_WORKER_MAX_FAMILIES (2U * PSIQS_MAX_THREADS)
#define DS_RELATION_BATCH_RECORDS 512U
#define DS_RELATION_BATCH_TIME 0.050
#define DS_SPLIT_2LP_PUBLICATION_POLYNOMIALS 256U
#define DS_BULK_SEND_TIMEOUT_SECONDS 5.0
#define DS_RELEASE_MARKER_PREFIX ".dmsiqs-release-"

enum ds_worker_release_state {
  DS_WORKER_RUNNING, DS_WORKER_RETIRED, DS_WORKER_RETIRE_FAILED
};

typedef struct {
  uint64_t id;
  uint32_t limit;
  uint32_t indices[SIQS_MAX_A_PRIMES];
} ds_family;

typedef struct {
  uint64_t id;
  uint32_t limit;
} ds_active_family;

typedef struct {
  ds_cpu_usage cpu_start;
  time_t started_at;
  double started;
  uint64_t families, polynomials, originals, relation_batches;
  int have_cpu;
} ds_worker_job_stats;

typedef struct {
  ds_peer *peer, *bulk;
  siqs_ctx_t ctx;
  siqs_factor_array_t result;
  psiqs_pool_t *pool;
  ds_family queue[DS_WORKER_MAX_FAMILIES];
  ds_active_family active[PSIQS_MAX_THREADS];
  uint32_t head, queued, assigned, credit, publication;
  uint64_t last_id, queued_polynomials, queue_sequence;
  mpz_t A, DA, min_A, max_A;
  ds_buf batch, record;
  uint32_t batch_count;
  double batch_started;
  int pausing, paused, divisor_sent, ending;
  const char *control_error;
  uint8_t capabilities;
  ds_worker_job_stats stats;
} ds_worker_job;

typedef struct {
  pthread_mutex_t mutex;
  pthread_cond_t bulk_changed;
  int busy, stopping, verbose;
  int bulk_waiting;
  unsigned eager_release;
  enum ds_worker_release_state release_state;
  unsigned char bulk_token[DS_BULK_TOKEN_BYTES];
  ds_peer *bulk_pending;
  uint32_t threads;
  const char *name;
  struct utsname system;
} ds_worker_listener;

typedef struct {
  ds_worker_listener *server;
  ds_peer *peer;
} ds_worker_session;

typedef struct {
  ds_worker_listener *server;
  char *coordinator, *pool, *endpoint;
  char id[128];
} ds_worker_registration;

static int ds_worker_send(ds_peer *peer, unsigned type, const ds_buf *body) {
  if (body != NULL && (body->bad || body->size > DS_FRAME_MAX)) return 0;
  if (ds_peer_send(peer, type, body)) return 1;
  while (ds_peer_alive(peer)) {
    /* Output backpressure parks the manager while the I/O thread stays live.
     * Each sieve thread can hold only its current publication. */
    int empty = ds_peer_flush(peer, 50);
    if (ds_peer_send(peer, type, body)) return 1;
    if (empty) return 0;
  }
  return 0;
}

static const char *ds_worker_control(ds_worker_job *, const ds_frame *);

static int ds_worker_job_cpu(const ds_worker_job_stats *stats, ds_cpu_usage *cpu,
                             uint64_t *peak_rss_bytes) {
  if (!stats->have_cpu || !ds_process_usage(cpu, peak_rss_bytes) ||
      cpu->user_us < stats->cpu_start.user_us || cpu->system_us < stats->cpu_start.system_us)
    return 0;
  cpu->user_us -= stats->cpu_start.user_us;
  cpu->system_us -= stats->cpu_start.system_us;
  return 1;
}

/* Both message types share a sequence because the connections can arrive
 * out of order. Counts describe the manager's state at publication. */
static void ds_worker_append_queue_status(ds_worker_job *job, ds_buf *body,
                                          uint32_t originals) {
  if (!(job->capabilities & DS_CLAIM_QUEUE_STATUS)) return;
  ds_put_u64(body, ++job->queue_sequence);
  ds_put_u64(body, job->last_id);
  ds_put_u64(body, job->queued_polynomials);
  ds_put_u32(body, job->queued);
  ds_put_u32(body, job->assigned);
  ds_put_u64(body, job->stats.originals + originals);
}

static int ds_worker_send_relations(ds_worker_job *job) {
  size_t payload_size = job->batch.size;
  unsigned type = DS_RELATIONS;
  ds_cpu_usage cpu;
  int sent;
  if ((job->capabilities & DS_CLAIM_CPU_CHECKPOINTS) &&
      ds_worker_job_cpu(&job->stats, &cpu, NULL)) {
    ds_put_u64(&job->batch, cpu.user_us);
    ds_put_u64(&job->batch, cpu.system_us);
    type = DS_RELATIONS_CPU;
  }
  ds_worker_append_queue_status(job, &job->batch, job->batch_count);
  sent = job->bulk != NULL
           ? ds_peer_send(job->bulk, type, &job->batch)
           : ds_worker_send(job->peer, type, &job->batch);
  job->batch.size = payload_size;
  return sent;
}

/* Keep PAUSE and END responsive while a complete relation batch waits for
 * bulk queue space. Only the manager owns this batch and the job state. */
static int ds_worker_wait_relations(ds_worker_job *job) {
  double deadline = ds_now() + DS_BULK_SEND_TIMEOUT_SECONDS;
  while (ds_peer_alive(job->bulk) && ds_now() < deadline) {
    ds_frame frame = {0};
    int received = ds_peer_recv(job->peer, &frame, 50);
    int empty;
    if (received < 0) break;
    if (received == 1) {
      job->control_error = ds_worker_control(job, &frame);
      ds_frame_clear(&frame);
      if (job->ending || job->control_error != NULL) break;
    }
    empty = ds_peer_flush(job->bulk, 0);
    /* A control reply can advance the shared status sequence. Resample
     * both trailers so the queued relation frame has the latest status. */
    if (ds_worker_send_relations(job)) return 1;
    if (empty || job->batch.bad) break;
  }
  return 0;
}

static int ds_worker_flush_relations(ds_worker_job *job) {
  uint32_t count = job->batch_count;
  int sent;
  if (count == 0) return 1;
  job->batch.data[0] = (unsigned char)(count >> 24);
  job->batch.data[1] = (unsigned char)(count >> 16);
  job->batch.data[2] = (unsigned char)(count >> 8);
  job->batch.data[3] = (unsigned char)count;
  sent = ds_worker_send_relations(job);
  if (!sent && job->bulk != NULL && !job->batch.bad)
    sent = ds_worker_wait_relations(job);
  if (sent) {
    job->stats.originals += count;
    ++job->stats.relation_batches;
  }
  job->batch_count = 0;
  job->batch.size = 0;
  return sent;
}

static int ds_worker_emit(siqs_ctx_t *ctx, const siqs_raw_relation_t *relation) {
  ds_worker_job *job = ctx->distributed_data;
  size_t batch_limit = DS_FRAME_MAX;
  if (job->capabilities & DS_CLAIM_CPU_CHECKPOINTS) batch_limit -= DS_CPU_USAGE_BYTES;
  if (job->capabilities & DS_CLAIM_QUEUE_STATUS) batch_limit -= DS_QUEUE_STATUS_BYTES;
  job->record.size = 0;
  if (!ds_encode_relation(&job->record, relation, ctx->params.fb_size) ||
      job->record.bad || job->record.size > batch_limit - 4U)
    return 0;
  if (job->record.size > batch_limit - job->batch.size &&
      !ds_worker_flush_relations(job)) return 0;
  if (job->batch_count == 0) {
    ds_put_u32(&job->batch, 0);
    job->batch_started = ds_now();
  }
  ds_put_bytes(&job->batch, job->record.data, job->record.size);
  if (job->batch.bad) return 0;
  ++job->batch_count;
  if (job->batch_count == DS_RELATION_BATCH_RECORDS)
    return ds_worker_flush_relations(job);
  return 1;
}

static int ds_worker_done(ds_worker_job *job, uint64_t id, uint32_t count) {
  ds_buf body = {0};
  int sent;
  ds_put_u64(&body, id);
  ds_put_u32(&body, count);
  ds_worker_append_queue_status(job, &body, 0);
  sent = ds_worker_send(job->peer, DS_DONE, &body);
  if (sent && count != 0) {
    ++job->stats.families;
    job->stats.polynomials += count;
  }
  ds_buf_clear(&body);
  return sent;
}

static int ds_worker_divisor(ds_worker_job *job) {
  uint32_t i;
  if (job->divisor_sent || !job->ctx.factor_found) return 1;
  for (i = 0; i < job->result.count; ++i) {
    mpz_srcptr value = job->result.values[i];
    if (mpz_cmp_ui(value, 1) > 0 && mpz_cmp(value, job->ctx.n) < 0 &&
        mpz_divisible_p(job->ctx.n, value)) {
      ds_buf body = {0};
      int sent;
      if (!ds_worker_flush_relations(job)) return 0;
      ds_put_mpz(&body, value);
      sent = ds_worker_send(job->peer, DS_DIVISOR, &body);
      ds_buf_clear(&body);
      job->divisor_sent = sent;
      return sent;
    }
  }
  return 0;
}

static int ds_worker_enqueue(ds_worker_job *job, ds_reader *reader) {
  siqs_ctx_t *ctx = &job->ctx;
  uint32_t i, previous = 0, q = ctx->params.q_count;
  uint32_t tail = (job->head + job->queued) % job->credit;
  ds_family *family = job->queue + tail;
  if (job->pausing || job->queued + job->assigned == job->credit) return 0;
  family->id = ds_get_u64(reader);
  family->limit = ds_get_u32(reader);
  if (family->id == 0 || family->id <= job->last_id || family->limit == 0 ||
      family->limit > (UINT32_C(1) << (q - 1U))) return 0;
  mpz_set_ui(job->A, 1);
  for (i = 0; i < q; ++i) {
    uint32_t index = ds_get_u32(reader);
    if (index <= previous || index >= ctx->params.fb_size ||
        ctx->fb[index].sqrt_kn == 0) return 0;
    family->indices[i] = index;
    mpz_mul_ui(job->A, job->A, ctx->fb[index].p);
    previous = index;
  }
  if (!ds_reader_done(reader) || mpz_cmp(job->A, job->min_A) < 0 ||
      mpz_cmp(job->A, job->max_A) > 0) return 0;
  if (job->paused) {
    job->paused = 0;
    psiqs_pool_set_publication_interval(job->pool, job->publication);
  }
  job->last_id = family->id;
  job->queued_polynomials += family->limit;
  ++job->queued;
  return 1;
}

static void ds_worker_dispatch(ds_worker_job *job) {
  psiqs_pool_t *pool = job->pool;
  uint32_t i;
  if (job->pausing || job->paused || job->ctx.factor_found) return;
  for (i = 0; i < pool->count; ++i) {
    psiqs_worker_t *worker = pool->workers + i;
    ds_active_family *active = job->active + i;
    int idle;
    if (!worker->started || (!active->id && !job->queued)) continue;
    pthread_mutex_lock(&pool->mutex);
    idle = worker->state == PSIQS_IDLE && worker->task == PSIQS_TASK_SIEVE;
    pthread_mutex_unlock(&pool->mutex);
    if (!idle) continue;
    if (active->id) {
      psiqs_prepare_publication(worker, active->limit - worker->family_polynomials);
    } else {
      const ds_family *family = job->queue + job->head;
      uint32_t j;
      mpz_set_ui(job->A, 1);
      for (j = 0; j < job->ctx.params.q_count; ++j)
        mpz_mul_ui(job->A, job->A, job->ctx.fb[family->indices[j]].p);
      mpz_mul_ui(job->DA, job->A, job->ctx.params.poly_d);
      psiqs_install_family(worker, family->indices, job->A, job->DA, family->limit);
      active->id = family->id;
      active->limit = family->limit;
      job->head = (job->head + 1U) % job->credit;
      job->queued_polynomials -= family->limit;
      --job->queued;
      ++job->assigned;
    }
    pthread_mutex_lock(&pool->mutex);
    worker->state = PSIQS_WORK;
    pthread_cond_signal(&worker->work);
    pthread_mutex_unlock(&pool->mutex);
  }
}

static int ds_worker_ready(ds_worker_job *job, int *remaining) {
  psiqs_pool_t *pool = job->pool;
  psiqs_worker_t *worker;
  ds_active_family *active;
  int ready;
  pthread_mutex_lock(&pool->mutex);
  ready = pool->queued != 0;
  pthread_mutex_unlock(&pool->mutex);
  *remaining = ready;
  if (!ready) return 1;
  worker = psiqs_pool_take(pool);
  active = job->active + worker->index;
  if (worker->task == PSIQS_TASK_GCD) {
    (void)psiqs_release_gcd_worker(&job->ctx, worker);
  } else {
    pool->merging_worker = worker;
    pool->merging_dispatched = 0;
    psiqs_merge_worker(&job->ctx, worker);
    pool->merging_worker = NULL;
    siqs_tlp_poll(&job->ctx);
  }
  if (job->ctx.distributed_failed || !ds_worker_divisor(job)) return 0;
  if (active->id && (job->ctx.factor_found || job->pausing ||
                     worker->family_polynomials == active->limit)) {
    uint64_t id = active->id;
    active->id = 0;
    --job->assigned;
    if (!ds_worker_done(job, id, worker->family_polynomials)) return 0;
  }
  return 1;
}

static int ds_worker_pause(ds_worker_job *job) {
  if (job->pausing || job->paused) return 0;
  job->pausing = 1;
  psiqs_pool_set_publication_interval(job->pool, 32);
  while (job->queued) {
    const ds_family *family = job->queue + job->head;
    job->head = (job->head + 1U) % job->credit;
    job->queued_polynomials -= family->limit;
    --job->queued;
    if (!ds_worker_done(job, family->id, 0)) return 0;
  }
  return 1;
}

static const char *ds_worker_control(ds_worker_job *job, const ds_frame *frame) {
  if (frame->type == DS_FAMILY) {
    ds_reader reader = {frame->data, frame->size, 0};
    return ds_worker_enqueue(job, &reader) ? NULL : "invalid family assignment";
  }
  if (frame->type == DS_PAUSE && frame->size == 0)
    return ds_worker_pause(job) ? NULL : "invalid pause";
  if (frame->type == DS_END && frame->size == 0) {
    job->ending = 1;
    return NULL;
  }
  return "unexpected worker command";
}

static int ds_worker_finish_pause(ds_worker_job *job) {
  psiqs_pool_t *pool = job->pool;
  ds_buf paused = {0};
  uint32_t i;
  int sent;
  if (!job->pausing) return 1;
  pthread_mutex_lock(&pool->mutex);
  for (i = 0; i < pool->count; ++i) {
    if (pool->workers[i].started && pool->workers[i].state != PSIQS_IDLE) {
      pthread_mutex_unlock(&pool->mutex);
      return 1;
    }
  }
  pthread_mutex_unlock(&pool->mutex);
  /* An earlier publication may already have parked a family when a divisor
   * from a different worker prevented another dispatch. */
  for (i = 0; i < pool->count; ++i) {
    ds_active_family *active = job->active + i;
    uint64_t id = active->id;
    if (!id) continue;
    active->id = 0;
    --job->assigned;
    if (!ds_worker_done(job, id, pool->workers[i].family_polynomials)) return 0;
  }
  siqs_tlp_flush(&job->ctx);
  if (job->ctx.distributed_failed || !ds_worker_divisor(job) ||
      !ds_worker_flush_relations(job)) return 0;
  /* The host can see PAUSED before the final relations on the bulk stream. */
  if (job->bulk != NULL) ds_put_u64(&paused, job->stats.relation_batches);
  sent = ds_worker_send(job->peer, DS_PAUSED, &paused);
  ds_buf_clear(&paused);
  if (!sent) return 0;
  job->pausing = 0;
  job->paused = 1;
  return 1;
}

static void ds_worker_job_clear(ds_worker_job *job) {
  if (job == NULL) return;
  /* Join assigned GCD jobs before freeing their storage. Ignore pending
   * output during teardown since either side has ended the attempt. */
  job->ctx.factor_found = 1;
  if (job->pool) psiqs_pool_destroy(job->pool);
  ds_worker_clear(&job->ctx, &job->result);
  mpz_clears(job->A, job->DA, job->min_A, job->max_A, NULL);
  ds_buf_clear(&job->batch);
  ds_buf_clear(&job->record);
  free(job);
}

static void ds_worker_timestamp(char stamp[32], time_t when) {
  struct tm utc;
  if (gmtime_r(&when, &utc) == NULL || strftime(stamp, 32, "%Y-%m-%dT%H:%M:%SZ", &utc) == 0)
    strcpy(stamp, "unknown time");
}

static void ds_worker_job_finish(ds_worker_job *job, const char *name, ds_buf *ended) {
  ds_worker_job_stats stats;
  ds_cpu_usage cpu;
  uint64_t peak_rss_bytes = 0;
  double elapsed;
  int report_peak;
  char stamp[32], cpu_text[128] = "CPU time unavailable";
  if (job == NULL) return;
  stats = job->stats;
  report_peak = ended != NULL && (job->capabilities & DS_CLAIM_PEAK_RSS);
  ds_worker_job_clear(job);
  elapsed = ds_now() - stats.started;
  if (ds_worker_job_cpu(&stats, &cpu, report_peak ? &peak_rss_bytes : NULL)) {
    double user, system;
    if (ended != NULL) {
      ds_put_u64(ended, cpu.user_us);
      ds_put_u64(ended, cpu.system_us);
      if (report_peak) ds_put_u64(ended, peak_rss_bytes);
      if (ended->bad) ds_buf_clear(ended);
    }
    user = (double)cpu.user_us / 1e6;
    system = (double)cpu.system_us / 1e6;
    snprintf(cpu_text, sizeof(cpu_text), "%.6f core-hours (%.3f s user, %.3f s system)",
             (user + system) / 3600.0, user, system);
  }
  ds_worker_timestamp(stamp, time(NULL));
  fprintf(stderr, "%s: %s job on worker %s in %.3f s, %llu families and %llu polynomials reported, "
          "%llu originals published, %s\n", stamp, ended ? "Completed" : "Interrupted", name, elapsed,
          (unsigned long long)stats.families, (unsigned long long)stats.polynomials,
          (unsigned long long)stats.originals, cpu_text);
  fflush(stderr);
}

/* The missing-table reply and families already sent by the host can cross
 * on the wire. Keep those assignments until their indices can be checked. */
static int ds_worker_receive_full_setup(ds_peer *peer, ds_peer *bulk, uint32_t threads,
                                       ds_frame *setup, ds_frame *families,
                                       uint32_t *count) {
  double deadline = ds_now() + 120.0;
  while (ds_now() < deadline && (bulk == NULL || ds_peer_alive(bulk))) {
    ds_frame frame = {0};
    int status = ds_peer_recv(peer, &frame, 1000);
    if (status < 0) return 0;
    if (status == 0) continue;
    if (frame.type == DS_SETUP) {
      *setup = frame;
      return 1;
    }
    if (frame.type == DS_FAMILY && *count < threads && frame.size >= 12U &&
        frame.size <= 12U + 4U * SIQS_MAX_A_PRIMES) {
      families[(*count)++] = frame;
      continue;
    }
    ds_frame_clear(&frame);
    return 0;
  }
  return 0;
}

static ds_worker_job *ds_worker_job_open(ds_peer *peer, ds_peer *bulk, const ds_frame *setup,
                                         uint32_t threads, uint8_t capabilities,
                                         const char *name, const char **error) {
  int compact = setup->type == DS_CLAIM_SETUP;
  ds_reader reader = { setup->data, setup->size, 0 };
  ds_frame staged[PSIQS_MAX_THREADS];
  uint32_t count = 0, factor, i;
  ds_worker_job *job = calloc(1, sizeof(*job));
  int status;
  if (job == NULL) {
    *error = DS_SETUP_RETRY_ERROR;
    return NULL;
  }
  job->stats.started = ds_now();
  job->stats.started_at = time(NULL);
  job->stats.have_cpu = ds_process_cpu(&job->stats.cpu_start);
  job->capabilities = capabilities;
  if (compact) (void)ds_get_u8(&reader);
  status = ds_worker_setup(&reader, &job->ctx, &job->result, threads, compact);
  if (status < 0) {
    ds_frame full = {0};
    fprintf(stderr, "dmsiqs: worker %s factor-base digest differs, requesting the full table\n", name);
    fflush(stderr);
    if (ds_worker_send(peer, DS_NEED_FACTOR_BASE, NULL) &&
        ds_worker_receive_full_setup(peer, bulk, threads, &full, staged, &count)) {
      ds_reader full_reader = { full.data, full.size, 0 };
      status = ds_worker_setup(&full_reader, &job->ctx, &job->result, threads, 0);
      ds_frame_clear(&full);
    }
  }
  if (status != 1) {
    *error = status < 0 ? "could not receive the full factor base" : "invalid sieve setup";
    free(job);
    job = NULL;
    goto done;
  }
  job->peer = peer;
  job->bulk = bulk;
  job->ctx.distributed_emit = ds_worker_emit;
  job->ctx.distributed_data = job;
  mpz_inits(job->A, job->DA, job->min_A, job->max_A, NULL);
  factor = siqs_A_maximum_factor(&job->ctx, job->ctx.params.q_count);
  if (factor == 0 || (job->pool = psiqs_pool_create(&job->ctx)) == NULL) {
    *error = factor == 0 ? "invalid sieve setup" : DS_SETUP_RETRY_ERROR;
    ds_worker_job_clear(job);
    job = NULL;
    goto done;
  }
  for (i = 0; !job->pool->workers[i].started; ++i) {}
  mpz_cdiv_q_ui(job->min_A, job->pool->workers[i].poly.target_A, factor);
  mpz_mul_ui(job->max_A, job->pool->workers[i].poly.target_A, factor);
  if (bulk != NULL && job->ctx.params.max_large_primes == 2U)
    psiqs_pool_set_publication_interval(job->pool, DS_SPLIT_2LP_PUBLICATION_POLYNOMIALS);
  job->publication = job->pool->publication_polynomials;
  job->credit = job->pool->live * 2U;
  /* In compact setup the host can send one wave at the configured count.
   * Leave it room even if the actual pool starts with fewer threads. */
  if (compact && job->credit < threads) job->credit = threads;
  for (i = 0; i < count; ++i) {
    ds_reader family = { staged[i].data, staged[i].size, 0 };
    if (!ds_worker_enqueue(job, &family)) {
      *error = "invalid family assignment";
      ds_worker_job_clear(job);
      job = NULL;
      break;
    }
  }

done:
  for (i = 0; i < count; ++i) ds_frame_clear(&staged[i]);
  return job;
}

static ds_worker_job *ds_worker_start_job(ds_worker_listener *server, ds_peer *peer, ds_peer *bulk,
                                          const ds_frame *frame, uint8_t capabilities,
                                          const char *name, const char **error) {
  ds_worker_job *job = ds_worker_job_open(peer, bulk, frame, server->threads,
                                         capabilities, name, error);
  if (job != NULL) {
    ds_buf body = {0};
    char stamp[32], setup[32];
    ds_worker_timestamp(stamp, job->stats.started_at);
    siqs_log_duration(setup, sizeof(setup), ds_now() - job->stats.started);
    gmp_fprintf(stderr, "%s: Started job on worker %s for %Zd (%u bits, %u-LP, %u sieve threads, setup %s)\n",
                stamp, name, job->ctx.n, job->ctx.params.bits,
                job->ctx.params.max_large_primes, job->pool->live, setup);
    if (server->verbose > 2) {
      if (job->ctx.block_prime_count != 0)
        fprintf(stderr, "%s: Worker %s sieve block %u bytes (max %u)\n", stamp, name,
                job->ctx.block_length, (unsigned)SIQS_SIEVE_BLOCK_SIZE);
      else
        fprintf(stderr, "%s: Worker %s sieve blocking disabled\n", stamp, name);
    }
    fflush(stderr);
    ds_put_u32(&body, job->credit);
    if (frame->type == DS_CLAIM_SETUP || bulk != NULL) ds_put_u32(&body, job->pool->live);
    if (!ds_worker_send(peer, DS_READY, &body)) *error = "could not publish worker capacity";
    ds_buf_clear(&body);
  }
  return job;
}

static void ds_worker_identity_field(ds_buf *body, const char *value) {
  size_t length;
  if (value == NULL || !*value) value = "unknown";
  length = strlen(value);
  if (length > 127U) length = 127U;
  ds_put_u8(body, (uint8_t)length);
  ds_put_bytes(body, value, length);
}

static int ds_worker_claim_valid(const ds_frame *frame) {
  unsigned flags, known = DS_CLAIM_CPU_CHECKPOINTS | DS_CLAIM_PEAK_RSS |
                          DS_CLAIM_SPLIT_TCP | DS_CLAIM_QUEUE_STATUS;
  if (frame->type == DS_CLAIM && frame->size == 0) return 1;
  if (!((frame->type == DS_CLAIM && frame->size == 1) ||
        (frame->type == DS_CLAIM_SETUP && frame->size > 1))) return 0;
  flags = frame->data[0];
  return (flags & DS_CLAIM_CPU_CHECKPOINTS) && !(flags & ~known);
}

static int ds_worker_managed_name(const char *name) {
  return ds_registry_name_valid(name) &&
      name[strspn(name, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")] == '\0';
}

/* The managed name includes the VM generation. Keep the empty marker in
 * the service working directory, and sync both it and the directory before
 * reporting deletion readiness. No marker on startup means a fresh worker. */
static int ds_worker_release_marker(const char *name, int create) {
  char marker[sizeof(DS_RELEASE_MARKER_PREFIX) + 127U];
  struct stat entry, opened;
  int fd = -1, result = -1, error, dir = open(".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  int flags = O_RDWR | (create ? O_CREAT | O_EXCL : O_NONBLOCK);
  if (dir < 0) return -1;
  snprintf(marker, sizeof(marker), DS_RELEASE_MARKER_PREFIX "%s", name);
  if (!create) {
    if (fstatat(dir, marker, &entry, AT_SYMLINK_NOFOLLOW) < 0) {
      if (errno == ENOENT) result = 0;
      goto done;
    }
    if (!S_ISREG(entry.st_mode)) { errno = EINVAL; goto done; }
  }
  fd = openat(dir, marker, flags | O_CLOEXEC, 0600);
  if (fd < 0 || fstat(fd, &opened) < 0) goto done;
  if (!S_ISREG(opened.st_mode) || opened.st_size != 0 ||
      (!create && (opened.st_dev != entry.st_dev || opened.st_ino != entry.st_ino))) {
    errno = EINVAL;
    goto done;
  }
  if (fsync(fd) == 0 && fsync(dir) == 0) result = 1;
done:
  error = errno;
  if (fd >= 0) close(fd);
  close(dir);
  errno = error;
  return result;
}

static int ds_worker_status(ds_worker_listener *server, ds_peer *peer,
                            const ds_frame *frame) {
  static const char failed[] = "could not save managed release state";
  ds_buf body = {0};
  enum ds_worker_release_state state;
  unsigned reply = DS_WORKER_ACTIVE;
  if (frame->type != DS_WORKER_STATUS || frame->size != 0) return 0;
  pthread_mutex_lock(&server->mutex);
  state = server->release_state;
  pthread_mutex_unlock(&server->mutex);
  if (state == DS_WORKER_RETIRE_FAILED) {
    reply = DS_ERROR;
    ds_put_bytes(&body, failed, sizeof(failed) - 1U);
  } else if (server->eager_release == DS_EAGER_RELEASE_MANAGED) {
    if (state == DS_WORKER_RETIRED) reply = DS_DELETE_READY;
    ds_put_bytes(&body, server->name, strlen(server->name));
  }
  if (ds_peer_send(peer, reply, &body)) (void)ds_peer_flush(peer, 250);
  ds_buf_clear(&body);
  return 1;
}

static const char *ds_worker_release(ds_worker_listener *server, ds_peer *peer) {
  if (server->eager_release == DS_EAGER_RELEASE_MANAGED) {
    int ready = ds_worker_release_marker(server->name, 1);
    pthread_mutex_lock(&server->mutex);
    server->release_state = ready > 0 ? DS_WORKER_RETIRED : DS_WORKER_RETIRE_FAILED;
    pthread_mutex_unlock(&server->mutex);
    if (ready <= 0) {
      fprintf(stderr, "dmsiqs: could not save managed release state for %s: %s\n",
              server->name, strerror(errno));
      return "could not save managed release state";
    }
  }
  if (ds_peer_send(peer, DS_RELEASED, NULL)) (void)ds_peer_flush(peer, 250);
  return NULL;
}

static int ds_worker_bulk_token(unsigned char token[DS_BULK_TOKEN_BYTES]) {
  int fd = open("/dev/urandom", O_RDONLY);
  size_t used = 0;
  if (fd < 0) return 0;
  while (used < DS_BULK_TOKEN_BYTES) {
    ssize_t count = read(fd, token + used, DS_BULK_TOKEN_BYTES - used);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) break;
    used += (size_t)count;
  }
  close(fd);
  return used == DS_BULK_TOKEN_BYTES;
}

/* Only the current manager can take the pending peer. Clearing the offer
 * consumes the token even when the control peer expires before attach. */
static ds_peer *ds_worker_take_bulk(ds_worker_listener *server, ds_peer *peer, int wait) {
  double deadline = wait ? ds_now() + 5.0 : 0;
  ds_peer *bulk;
  pthread_mutex_lock(&server->mutex);
  while (wait && !server->bulk_pending && !server->stopping &&
         ds_peer_alive(peer) && ds_now() < deadline) {
    struct timespec wake;
    int status;
    if (clock_gettime(CLOCK_REALTIME, &wake) != 0) break;
    wake.tv_nsec += 250000000L;
    if (wake.tv_nsec >= 1000000000L) {
      ++wake.tv_sec;
      wake.tv_nsec -= 1000000000L;
    }
    status = pthread_cond_timedwait(&server->bulk_changed, &server->mutex, &wake);
    if (status != 0 && status != ETIMEDOUT) break;
  }
  bulk = server->bulk_pending;
  server->bulk_pending = NULL;
  server->bulk_waiting = 0;
  pthread_mutex_unlock(&server->mutex);
  return bulk;
}

static int ds_worker_attach_bulk(ds_worker_listener *server, ds_peer *peer,
                                const ds_frame *frame) {
  int attached;
  if (frame->type != DS_BULK_ATTACH || frame->size != DS_BULK_TOKEN_BYTES) return 0;
  pthread_mutex_lock(&server->mutex);
  attached = server->bulk_waiting && server->bulk_pending == NULL &&
             memcmp(frame->data, server->bulk_token, DS_BULK_TOKEN_BYTES) == 0;
  if (attached) {
    server->bulk_pending = peer;
    pthread_cond_signal(&server->bulk_changed);
  }
  pthread_mutex_unlock(&server->mutex);
  return attached;
}

static int ds_worker_claim(ds_peer *peer, ds_worker_listener *server,
                           ds_frame *frame, uint8_t *capabilities, ds_peer **bulk,
                           const char **error) {
  ds_buf identity = {0};
  unsigned char token[DS_BULK_TOKEN_BYTES];
  int okay, split;
  int received = ds_peer_recv(peer, frame, 5000);
  if (received == 1 && ds_worker_status(server, peer, frame)) return 0;
  if (received != 1 || !ds_worker_claim_valid(frame)) {
    *error = "expected worker claim";
    return 0;
  }
  *capabilities = frame->size != 0 ? frame->data[0] : 0;
  split = (*capabilities & DS_CLAIM_SPLIT_TCP) != 0;
  if (split) {
    if (!ds_worker_bulk_token(token)) {
      *error = "could not create bulk connection token";
      return 0;
    }
    pthread_mutex_lock(&server->mutex);
    memcpy(server->bulk_token, token, sizeof(token));
    server->bulk_waiting = 1;
    pthread_mutex_unlock(&server->mutex);
  }
  ds_worker_identity_field(&identity, server->name ? server->name : server->system.nodename);
  ds_worker_identity_field(&identity, server->system.nodename);
  ds_worker_identity_field(&identity, server->system.sysname);
  ds_worker_identity_field(&identity, server->system.machine);
  ds_put_u32(&identity, server->threads);
  if (split) ds_put_bytes(&identity, token, sizeof(token));
  if (server->eager_release != DS_EAGER_RELEASE_NONE) ds_put_u8(&identity, 1);
  okay = ds_worker_send(peer, DS_GRANTED, &identity);
  ds_buf_clear(&identity);
  if (split) {
    *bulk = ds_worker_take_bulk(server, peer, okay);
    if (!okay || *bulk == NULL || !ds_peer_alive(peer) || !ds_peer_alive(*bulk)) {
      *error = "could not attach bulk connection";
      return 0;
    }
  }
  return okay;
}

static void *ds_worker_session_run(void *arg) {
  ds_worker_session *session = arg;
  ds_worker_listener *server = session->server;
  ds_peer *peer = session->peer;
  ds_peer *bulk = NULL;
  ds_worker_job *job = NULL;
  ds_frame claim = {0};
  uint8_t capabilities;
  int release_ready = 0;
  const char *error = NULL;
  const char *name = server->name ? server->name : server->system.nodename;
  if (!*name) name = "unknown";
  free(session);
  if (ds_worker_claim(peer, server, &claim, &capabilities, &bulk, &error)) {
    if (claim.type == DS_CLAIM_SETUP)
      job = ds_worker_start_job(server, peer, bulk, &claim, capabilities, name, &error);
    ds_frame_clear(&claim);
    while (!error && ds_peer_alive(peer) && (bulk == NULL || ds_peer_alive(bulk))) {
      ds_frame frame = {0};
      int ready = 0, status, close_after_end = 0;
      if (job) {
        if (!ds_worker_ready(job, &ready) || !ds_worker_finish_pause(job) ||
            (job->batch_count && ds_now() - job->batch_started >= DS_RELATION_BATCH_TIME &&
             !ds_worker_flush_relations(job))) {
          error = job->control_error;
          if (!job->ending) break;
          close_after_end = 1;
        } else {
          ds_worker_dispatch(job);
        }
      }
      if (!close_after_end) {
        status = ds_peer_recv(peer, &frame, ready ? 0 : job ? 2 : 1000);
        if (status < 0) break;
        if (status == 0) continue;
        if (frame.type == DS_RELEASE && frame.size == 0 && release_ready) {
          ds_frame_clear(&frame);
          error = ds_worker_release(server, peer);
          break;
        }
        if (frame.type == DS_SETUP && job == NULL) {
          release_ready = 0;
          job = ds_worker_start_job(server, peer, bulk, &frame, capabilities, name, &error);
        } else
          error = job != NULL ? ds_worker_control(job, &frame) : "unexpected worker command";
        ds_frame_clear(&frame);
      }
      if (job != NULL && job->ending) {
        ds_buf body = {0};
        release_ready = server->eager_release != DS_EAGER_RELEASE_NONE && job->paused && !close_after_end;
        ds_worker_job_finish(job, name, &body);
        job = NULL;
        if (!ds_worker_send(peer, DS_ENDED, &body)) error = "could not confirm attempt end";
        ds_buf_clear(&body);
        if (close_after_end) {
          /* END canceled a pending batch. Close the lease so queued bulk
           * frames cannot carry over to the next job. */
          if (error == NULL) (void)ds_peer_flush(peer, 250);
          break;
        }
      }
    }
  }
  ds_frame_clear(&claim);
  if (error && ds_peer_alive(peer)) {
    ds_buf body = {0};
    ds_put_bytes(&body, error, strlen(error));
    if (ds_peer_send(peer, DS_ERROR, &body)) (void)ds_peer_flush(peer, 250);
    ds_buf_clear(&body);
  }
  ds_worker_job_finish(job, name, NULL);
  ds_peer_close(peer);
  ds_peer_close(bulk);
  pthread_mutex_lock(&server->mutex);
  server->busy = 0;
  pthread_mutex_unlock(&server->mutex);
  return NULL;
}

static void ds_worker_registration_free(ds_worker_registration *registration) {
  free(registration->coordinator);
  free(registration->pool);
  free(registration->endpoint);
  free(registration);
}

static void *ds_worker_register_run(void *arg) {
  ds_worker_registration *registration = arg;
  ds_worker_listener *server = registration->server;
  const struct timespec interval = {3, 0};
  int previous = -1;
  for (;;) {
    int registered, stopping;
    pthread_mutex_lock(&server->mutex);
    stopping = server->stopping;
    pthread_mutex_unlock(&server->mutex);
    if (stopping) break;
    registered = ds_registry_register(registration->coordinator, registration->pool,
                                      registration->id, registration->endpoint);
    if (registered != previous) {
      if (registered)
        fprintf(stderr, "dmsiqs: worker %s registered at %s in pool %s\n",
                registration->id, registration->endpoint, registration->pool);
      else
        fprintf(stderr, "dmsiqs: worker %s could not register with %s, retrying\n",
                registration->id, registration->coordinator);
      previous = registered;
    }
    (void)nanosleep(&interval, NULL);
  }
  ds_worker_registration_free(registration);
  return NULL;
}

static int ds_worker_start_registration(ds_worker_listener *server,
                                        const pthread_attr_t *detached,
                                        const char *port, const char *coordinator,
                                        const char *pool, const char *endpoint) {
  ds_worker_registration *registration;
  pthread_t thread;
  if (!pool || !endpoint) return 0;
  registration = calloc(1, sizeof(*registration));
  if (!registration) return 0;
  registration->server = server;
  registration->coordinator = strdup(coordinator);
  registration->pool = strdup(pool);
  registration->endpoint = strdup(endpoint);
  if (server->name)
    snprintf(registration->id, sizeof(registration->id), "%s", server->name);
  else
    snprintf(registration->id, sizeof(registration->id), "%.121s:%u",
             server->system.nodename[0] ? server->system.nodename : "worker",
             (unsigned)strtoul(port, NULL, 10));
  if (registration->coordinator && registration->pool && registration->endpoint &&
      pthread_create(&thread, detached, ds_worker_register_run, registration) == 0)
    return 1;
  ds_worker_registration_free(registration);
  return 0;
}

static int ds_worker_server(int listener, int parent, const char *bind_address,
                            const char *port, uint32_t threads, const char *name,
                            const char *coordinator, const char *pool,
                            const char *advertise, int verbose, unsigned eager_release) {
  ds_worker_listener *server;
  pthread_attr_t detached;
  int status = 1, attributes_ready, bulk_ready, mutex_ready;
  int retired = 0;
  if (eager_release == DS_EAGER_RELEASE_MANAGED) {
    if (!ds_worker_managed_name(name) || coordinator != NULL) {
      fprintf(stderr, "dmsiqs: managed release requires a safe worker name and launcher registration\n");
      close(listener);
      return 1;
    }
    retired = ds_worker_release_marker(name, 0);
    if (retired < 0) {
      fprintf(stderr, "dmsiqs: could not load managed release state for %s: %s\n",
              name, strerror(errno));
      close(listener);
      return 1;
    }
  }
  server = calloc(1, sizeof(*server));
  if (server == NULL) {
    close(listener);
    return 1;
  }
  server->threads = threads;
  server->name = name;
  server->verbose = verbose;
  server->eager_release = eager_release;
  if (retired) server->release_state = DS_WORKER_RETIRED;
  if (uname(&server->system) != 0) memset(&server->system, 0, sizeof(server->system));
  mutex_ready = pthread_mutex_init(&server->mutex, NULL) == 0;
  bulk_ready = mutex_ready && pthread_cond_init(&server->bulk_changed, NULL) == 0;
  attributes_ready = bulk_ready && pthread_attr_init(&detached) == 0;
  if (!attributes_ready ||
      pthread_attr_setdetachstate(&detached, PTHREAD_CREATE_DETACHED) != 0) {
    fprintf(stderr, "dmsiqs: could not initialize worker manager\n");
    close(listener);
    if (attributes_ready) pthread_attr_destroy(&detached);
    if (bulk_ready) pthread_cond_destroy(&server->bulk_changed);
    if (mutex_ready) pthread_mutex_destroy(&server->mutex);
    free(server);
    return 1;
  }
  fprintf(stderr, "dmsiqs: worker %s listening on %s:%s with %u sieve threads\n",
          name ? name : server->system.nodename, bind_address, port, threads);
  fflush(stderr);
  if (coordinator && !ds_worker_start_registration(server, &detached, port,
                                                   coordinator, pool, advertise)) {
    fprintf(stderr, "dmsiqs: could not start worker registration\n");
    close(listener);
    pthread_attr_destroy(&detached);
    pthread_cond_destroy(&server->bulk_changed);
    pthread_mutex_destroy(&server->mutex);
    free(server);
    return 1;
  }
  if (parent >= 0 && write(parent, "R", 1) != 1) {
    close(listener);
    pthread_attr_destroy(&detached);
    pthread_cond_destroy(&server->bulk_changed);
    pthread_mutex_destroy(&server->mutex);
    free(server);
    return 1;
  }
  for (;;) {
    int busy, client;
    ds_peer *peer;
    ds_worker_session *session;
    pthread_t manager;
    if (parent >= 0) {
      struct pollfd fds[] = {{parent, POLLIN, 0}, {listener, POLLIN, 0}};
      if (poll(fds, 2, -1) < 0) {
        if (errno == EINTR) continue;
        perror("dmsiqs: worker poll");
        break;
      }
      /* The host sends no data. Closing its control socket ends our lifetime. */
      if (fds[0].revents != 0) {
        status = 0;
        break;
      }
    }
    client = accept(listener, NULL, NULL);
    if (client < 0) {
      if (errno == EINTR || errno == ECONNABORTED ||
          errno == EAGAIN || errno == EWOULDBLOCK) continue;
      perror("dmsiqs: accept");
      break;
    }
    peer = ds_peer_open(client);
    if (peer == NULL) continue;
    pthread_mutex_lock(&server->mutex);
    busy = server->busy || server->release_state != DS_WORKER_RUNNING;
    if (!busy) server->busy = 1;
    pthread_mutex_unlock(&server->mutex);
    if (busy) {
      ds_frame claim = {0};
      int attached = 0;
      if (ds_peer_recv(peer, &claim, 1000) == 1) {
        if (!ds_worker_status(server, peer, &claim)) {
          attached = ds_worker_attach_bulk(server, peer, &claim);
          if (!attached && ds_worker_claim_valid(&claim) && ds_peer_send(peer, DS_BUSY, NULL))
            (void)ds_peer_flush(peer, 250);
        }
      }
      ds_frame_clear(&claim);
      if (!attached) ds_peer_close(peer);
      continue;
    }
    session = malloc(sizeof(*session));
    if (session) {
      session->peer = peer;
      session->server = server;
      if (pthread_create(&manager, &detached, ds_worker_session_run, session) == 0)
        continue;
      free(session);
    }
    ds_peer_close(peer);
    pthread_mutex_lock(&server->mutex);
    server->busy = 0;
    pthread_mutex_unlock(&server->mutex);
  }
  pthread_mutex_lock(&server->mutex);
  server->stopping = 1;
  pthread_cond_broadcast(&server->bulk_changed);
  pthread_mutex_unlock(&server->mutex);
  close(listener);
  pthread_attr_destroy(&detached);
  /* Detached managers and registration can retain this state until exit. */
  return status;
}
