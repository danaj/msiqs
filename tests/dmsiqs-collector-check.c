/* Exercise the host's wire admission and retry loop without opening TCP
 * listeners. The optional factoring test joins real managers over socketpairs. */
#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE 1
#ifdef NDEBUG
# undef NDEBUG
#endif
#include <assert.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include "../dmsiqs_registry.h"
#include "../dmsiqs_wire.h"
#include "../lanczos.h"

static uint64_t *retry_lanczos(unsigned long, unsigned long, unsigned long,
                               const la_col_t *, uint64_t, uint64_t *, int, int,
                               uint32_t, la_lanczos_stats_t *);
static double test_ds_now(void);
#define la_block_lanczos_report retry_lanczos
#define ds_now test_ds_now
#include "../siqs.c"
#undef ds_now
#undef la_block_lanczos_report

typedef struct {
  ds_host_state *host;
  uint64_t before, after;
  unsigned failures;
  int ready_on_resume;
} retry_fixture;

static _Thread_local retry_fixture *retry_test;
static _Thread_local const ds_worker_report *deadline_report;

typedef struct {
  pthread_mutex_t mutex;
  int solver_started, release_sent;
  ds_worker_report *report;
  ds_peer *control, *bulk;
  ds_buf tail;
} release_fixture;

static release_fixture *release_test;

static void wait_for_release_flag(release_fixture *fixture, const int *flag) {
  double deadline = ds_now() + 5.0;
  for (;;) {
    pthread_mutex_lock(&fixture->mutex);
    int ready = *flag;
    pthread_mutex_unlock(&fixture->mutex);
    if (ready) return;
    assert(ds_now() < deadline);
    ds_host_idle();
  }
}

static double test_ds_now(void) {
  /* Let one frame be imported before the deadline expires. */
  if (deadline_report != NULL) return deadline_report->received == 0 ? 1.0 : 3.0;
  return ds_now();
}

static uint64_t *retry_lanczos(unsigned long rows, unsigned long dense_rows,
                               unsigned long cols, const la_col_t *entries,
                               uint64_t seed, uint64_t *mask, int retain_all_rows,
                               int verbose, uint32_t threads, la_lanczos_stats_t *stats) {
  if (release_test != NULL) {
    release_fixture *fixture = release_test;
    pthread_mutex_lock(&fixture->mutex);
    fixture->solver_started = 1;
    pthread_mutex_unlock(&fixture->mutex);
    wait_for_release_flag(fixture, &fixture->release_sent);
    *mask = 0;
    *stats = (la_lanczos_stats_t){.threads = threads, .attempts = 1};
    return NULL;
  }
  if (retry_test != NULL) {
    ds_host_state *host = retry_test->host;
    size_t i;
    assert(host != NULL);  /* A restart below the retry target must collect first. */
    if (retry_test->failures < 2) {
      if (retry_test->ready_on_resume) assert(host->count == 0 && host->drain_deadline == 0);
      for (i = 0; i < host->count; ++i)
        assert(host->remotes[i]->link == DS_LINK_PAUSING);
      if (retry_test->failures == 0) retry_test->before = host->next_id;
      assert(host->next_id == retry_test->before);
      assert(retain_all_rows == (int)retry_test->failures);
      ++retry_test->failures;
      *mask = 0;
      *stats = (la_lanczos_stats_t){.threads = threads, .attempts = 1};
      return NULL;
    }
    if (retry_test->after == 0) retry_test->after = host->next_id;
  }
  return la_block_lanczos_report(rows, dense_rows, cols, entries, seed,
                                  mask, retain_all_rows, verbose, threads, stats);
}

static void encode_triple(siqs_ctx_t *ctx, ds_buf *batch,
                          const unsigned long *roots, uint32_t count) {
  uint32_t i;
  mpz_t root;
  batch->size = 0;
  ds_put_u32(batch, count);
  mpz_init(root);
  for (i = 0; i < count; ++i) {
    siqs_raw_relation_t *relation;
    mpz_set_ui(root, roots[i]);
    relation = siqs_raw_relation_new3(ctx, root, NULL, 0, 13, 17, 19);
    assert(ds_encode_relation(batch, relation, ctx->params.fb_size));
    siqs_raw_relation_free(ctx, relation);
  }
  mpz_clear(root);
}

static int admit(ds_collection *collection, ds_remote *remote, ds_buf *batch) {
  const ds_frame frame = {DS_RELATIONS, batch->data, batch->size};
  return ds_host_frame(collection, remote, &frame);
}

static void check_relation_row_width(void) {
  static const struct { uint32_t row, wire_word; } cases[] = {
    { (1U << 21) - 1U, 0x005fffffU },
    { 1U << 21, 0x00a00000U },
  };
  siqs_ctx_t ctx = {0};
  mpz_t y;
  size_t i;
  mpz_init_set_ui(ctx.n, 10403);
  mpz_init_set_ui(y, 540);
  ctx.params.max_large_primes = 1;
  ctx.params.large_prime_bound = 100;
  ctx.largest_fb_prime = 73;
  for (i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
    siqs_factor_t factor = {cases[i].row, 2};
    ds_buf batch = {0};
    ds_reader encoded, reader;
    siqs_raw_relation_t *raw, *decoded;
    ctx.params.fb_size = factor.row;
    raw = siqs_raw_relation_new(&ctx, y, &factor, 1, 1, 79);
    assert(ds_encode_relation(&batch, raw, ctx.params.fb_size));
    encoded = (ds_reader){batch.data + batch.size - 4, 4, 0};
    assert(ds_get_u32(&encoded) == cases[i].wire_word);
    reader = (ds_reader){batch.data, batch.size, 0};
    decoded = ds_decode_relation(&ctx, &reader, y);
    assert(decoded != NULL && ds_reader_done(&reader));
    assert(decoded->nfactors == 1 && decoded->lp2 == 79);
    assert(siqs_raw_factor_row(decoded, 0) == factor.row);
    assert(siqs_raw_factor_exponent(decoded, 0) == factor.exponent);
    siqs_raw_relation_free(&ctx, decoded);
    siqs_raw_relation_free(&ctx, raw);
    ds_buf_clear(&batch);
  }
  siqs_raw_arena_clear(&ctx.raw_arena);
  mpz_clear(y);
  mpz_clear(ctx.n);
  puts("PASS relation codec: legacy 21-bit rows and wide 22-bit rows");
}

static int admit_cpu(ds_collection *collection, ds_remote *remote, ds_buf *batch,
                     uint64_t user_us, uint64_t system_us) {
  size_t relations_size = batch->size;
  int accepted;
  ds_put_u64(batch, user_us);
  ds_put_u64(batch, system_us);
  assert(!batch->bad);
  ds_frame frame = {DS_RELATIONS_CPU, batch->data, batch->size};
  accepted = ds_host_frame(collection, remote, &frame);
  batch->size = relations_size;
  return accepted;
}

static void check_split_flow(ds_collection *collection, ds_worker_report *report, unsigned long root) {
  ds_remote remote = {.endpoint = "split-drain", .link = DS_LINK_READY,
                      .report = report, .sieve_threads = 4,
                      .claim_features = DS_CLAIM_SPLIT_TCP | DS_CLAIM_QUEUE_STATUS |
                                        DS_CLAIM_CPU_CHECKPOINTS};
  ds_remote *remotes[] = {&remote};
  ds_host_state state = {.remotes = remotes, .count = 1};
  ds_collection drain = *collection;
  const uint64_t received = report->received, accepted = report->accepted;
  const uint32_t lp_free = siqs_relation_count(collection->ctx);
  const ds_queue_status stale = {.sequence = 1, .originals_published = 1};
  ds_peer *control_sender, *bulk_sender;
  ds_frame frame = {0};
  ds_buf body = {0};
  int control[2], bulk[2];
  double deadline;

  ds_host_note_queue_status(&remote, &(ds_queue_status){.sequence = 2,
                            .originals_published = DS_RELATION_BACKLOG_HIGH});
  assert(remote.backlog_blocked && report->backlog_pauses == 1);
  remote.job_originals_received = DS_RELATION_BACKLOG_HIGH - DS_RELATION_BACKLOG_LOW - 1;
  ds_host_note_queue_status(&remote, &stale);
  assert(remote.backlog_blocked && remote.queue_sequence == 2);
  ++remote.job_originals_received;
  ds_host_note_queue_status(&remote, &stale);
  assert(!remote.backlog_blocked && report->backlog_peak == DS_RELATION_BACKLOG_HIGH);
  ds_host_note_queue_status(&remote, &(ds_queue_status){.sequence = 3, .queued = 1, .active = 3,
                            .originals_published = DS_RELATION_BACKLOG_HIGH});
  assert(report->queue_snapshots == 1 && report->low_queue_snapshots == 1);

  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, control) == 0);
  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, bulk) == 0);
  remote.peer = ds_peer_open(control[0]);
  remote.bulk = ds_peer_open(bulk[0]);
  control_sender = ds_peer_open(control[1]);
  bulk_sender = ds_peer_open(bulk[1]);
  assert(remote.peer && remote.bulk && control_sender && bulk_sender);
  drain.state = &state;
  (void)ds_host_start_pause(&drain, 1, 0);
  assert(remote.link == DS_LINK_PAUSING);
  assert(ds_peer_recv(control_sender, &frame, 1000) == 1 && frame.type == DS_PAUSE);
  ds_frame_clear(&frame);
  ds_put_u64(&body, 1);
  assert(ds_peer_send(control_sender, DS_PAUSED, &body));
  deadline = ds_now() + 5.0;
  while (ds_peer_input_count(remote.peer) == 0 && ds_now() < deadline) ds_host_idle();
  assert(ds_peer_input_count(remote.peer) == 1);
  assert(remote.link == DS_LINK_PAUSING && remote.relation_batches == 0);
  encode_triple(collection->ctx, &body, &root, 1);
  ds_put_u64(&body, 16);  /* Worker CPU checkpoint. */
  ds_put_u64(&body, 4);
  ds_put_u64(&body, 1);  /* The earlier relation snapshot lagged the DONE snapshot. */
  ds_put_u64(&body, 0);
  ds_put_u64(&body, 0);
  ds_put_u32(&body, 0);
  ds_put_u32(&body, 0);
  ds_put_u64(&body, 1);
  assert(ds_peer_send(bulk_sender, DS_RELATIONS_CPU, &body));
  deadline = ds_now() + 5.0;
  while (ds_peer_input_count(remote.bulk) == 0 && ds_now() < deadline) ds_host_idle();
  assert(ds_peer_input_count(remote.bulk) == 1);
  assert(siqs_relation_count(collection->ctx) == lp_free && report->received == received);
  assert(!ds_host_service(&drain, &remote, NULL, NULL, 0, ds_now() - 1.0));
  assert(ds_peer_input_count(remote.peer) == 1 && ds_peer_input_count(remote.bulk) == 1);
  /* A solve can outlast the drain deadline; complete buffered frames still count. */
  ds_host_drain(&drain, 1, ds_now() - 1.0);
  assert(remote.link == DS_LINK_PAUSED && remote.relation_batches == 1 && remote.queue_sequence == 3);
  assert(siqs_relation_count(collection->ctx) == lp_free + 1);
  assert(report->received == received + 1 && report->accepted == accepted + 1);
  assert(report->cpu.user_us == 16 && report->cpu.system_us == 4 && report->checkpointed_jobs == 1);
  ds_buf_clear(&body);
  ds_host_close_peer(&remote);
  ds_peer_close(control_sender);
  ds_peer_close(bulk_sender);
  puts("PASS split host: deferred drain admits a buffered 3LP batch and CPU checkpoint after the cutoff");
}

typedef enum { LOSS_WITHOUT_CUTOFF, LOSS_DURING_OVERSIEVE, LOSS_SENDING_PAUSE } control_loss_case;

static void check_split_control_loss(siqs_ctx_t *ctx, unsigned long root, control_loss_case test_case) {
  const unsigned batches = 5;
  const unsigned imported = test_case == LOSS_WITHOUT_CUTOFF ? batches : test_case == LOSS_DURING_OVERSIEVE;
  uint64_t families = 0, polynomials = 0;
  ds_host_state state = {.reserved = 128};
  ds_collection collection = {ctx, &state, &families, &polynomials, NULL};
  ds_worker_report report = {.jobs = 1};
  ds_remote remote = {.endpoint = "split-control-loss", .link = DS_LINK_READY, .report = &report,
                      .outstanding = 1, .capacity = 1, .sieve_threads = 1,
                      .claim_features = DS_CLAIM_SPLIT_TCP | DS_CLAIM_QUEUE_STATUS |
                                        DS_CLAIM_CPU_CHECKPOINTS};
  ds_remote *remotes[] = {&remote};
  ds_buf body = {0};
  ds_peer *sender;
  int control[2], bulk[2];
  unsigned i;
  double deadline;

  remote.tickets = siqs_calloc(1, sizeof(*remote.tickets));
  remote.tickets[0] = (ds_ticket){1, 128};
  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, control) == 0);
  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, bulk) == 0);
  remote.peer = ds_peer_open(control[0]);
  remote.bulk = ds_peer_open(bulk[0]);
  sender = ds_peer_open(bulk[1]);
  assert(remote.peer && remote.bulk && sender);
  for (i = 1; i <= batches; ++i) {
    encode_triple(ctx, &body, &root, 1);
    ds_put_u64(&body, 16U * i);
    ds_put_u64(&body, 4U * i);
    ds_put_u64(&body, i);
    ds_put_u64(&body, 1);
    ds_put_u64(&body, 0);
    ds_put_u32(&body, 0);
    ds_put_u32(&body, 1);
    ds_put_u64(&body, i);
    assert(ds_peer_send(sender, DS_RELATIONS_CPU, &body));
  }
  deadline = ds_now() + 5.0;
  while (ds_peer_input_count(remote.bulk) < batches && ds_now() < deadline) ds_host_idle();
  assert(ds_peer_input_count(remote.bulk) == batches);
  close(control[1]);
  deadline = ds_now() + 5.0;
  while (ds_peer_alive(remote.peer) && ds_now() < deadline) ds_host_idle();
  assert(!ds_peer_alive(remote.peer));
  if (test_case == LOSS_SENDING_PAUSE) {
    state.remotes = remotes;
    state.count = 1;
    (void)ds_host_start_pause(&collection, 0, ds_now() - 1.0);
  } else {
    if (test_case == LOSS_DURING_OVERSIEVE) deadline_report = &report;
    assert(ds_host_service(&collection, &remote, NULL, NULL, 0, test_case == LOSS_DURING_OVERSIEVE ? 2.0 : 0.0));
    deadline_report = NULL;
  }
  assert(remote.peer == NULL && remote.bulk == NULL);
  assert(report.received == imported && report.cpu.user_us == 16U * imported &&
         report.cpu.system_us == 4U * imported);
  assert(report.checkpointed_jobs == (imported != 0) && report.timed_jobs == 0);
  assert(state.reserved == 0 && state.uncertain == 128 && polynomials == 128);
  ds_peer_close(sender);
  ds_buf_clear(&body);
  if (test_case == LOSS_SENDING_PAUSE)
    puts("PASS split host: a failed PAUSE send respects the expired oversieve deadline");
  else if (test_case == LOSS_DURING_OVERSIEVE)
    puts("PASS split host: control loss stops importing bulk frames at the oversieve deadline");
  else
    puts("PASS split host: control loss preserves queued relations and CPU checkpoints");
}

static void check_split_relation_loss(void) {
  siqs_ctx_t ctx = {0};
  siqs_factor_array_t result;
  uint64_t families = 0, polynomials = 0;
  ds_host_state state = {.reserved = 5U * 128U};
  ds_collection collection = {&ctx, &state, &families, &polynomials, NULL};
  ds_worker_report report = {.jobs = 1};
  ds_remote remote = {.endpoint = "split-relation-loss", .link = DS_LINK_PAUSING, .report = &report,
                      .outstanding = 5, .capacity = 5,
                      .claim_features = DS_CLAIM_SPLIT_TCP | DS_CLAIM_QUEUE_STATUS};
  ds_worker_job sender = {.capabilities = DS_CLAIM_QUEUE_STATUS, .last_id = 5};
  ds_buf body = {0};
  int control[2], bulk[2];
  double deadline;
  unsigned i;
  mpz_t divisor;

  mpz_init_set_ui(ctx.n, 10403);
  mpz_init_set_ui(divisor, 101);
  siqs_factor_array_init(&result, ctx.n);
  ctx.result = &result;
  remote.tickets = siqs_calloc(remote.capacity, sizeof(*remote.tickets));
  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, control) == 0);
  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, bulk) == 0);
  remote.peer = ds_peer_open(control[0]);
  remote.bulk = ds_peer_open(bulk[0]);
  sender.peer = ds_peer_open(control[1]);
  assert(remote.peer && remote.bulk && sender.peer);
  for (i = 0; i < 5; ++i) {
    remote.tickets[i] = (ds_ticket){i + 1U, 128};
    assert(ds_worker_done(&sender, i + 1U, i < 4 ? 128U : 0U));
  }
  ds_put_mpz(&body, divisor);
  assert(ds_peer_send(sender.peer, DS_DIVISOR, &body));
  deadline = ds_now() + 5.0;
  while (ds_peer_input_count(remote.peer) < 6 && ds_now() < deadline) ds_host_idle();
  assert(ds_peer_input_count(remote.peer) == 6);
  close(bulk[1]);
  deadline = ds_now() + 5.0;
  while (ds_peer_alive(remote.bulk) && ds_now() < deadline) ds_host_idle();
  assert(!ds_peer_alive(remote.bulk));
  assert(ds_host_service(&collection, &remote, NULL, NULL, 0, 0));
  assert(remote.peer == NULL && remote.bulk == NULL);
  assert(state.reserved == 0 && state.uncertain == 0 && polynomials == 512);
  assert(ctx.factor_found && result.count == 2);
  ds_peer_close(sender.peer);
  ds_buf_clear(&body);
  gmp_siqs_free(result.values, result.count);
  free(result.primality);
  mpz_clears(ctx.n, divisor, NULL);
  puts("PASS split host: relation loss preserves queued completions and divisor");
}

static void *flush_split_batch(void *arg) {
  ds_worker_job *job = arg;
  (void)ds_worker_flush_relations(job);
  return NULL;
}

static void check_split_backpressure(void) {
  psiqs_pool_t pool = {0};
  ds_worker_job job = {.pool = &pool, .credit = 2, .queued = 1, .queued_polynomials = 128,
                       .last_id = 1, .capabilities = DS_CLAIM_QUEUE_STATUS};
  ds_buf filler = {siqs_calloc(DS_FRAME_MAX, 1), DS_FRAME_MAX, DS_FRAME_MAX, 0};
  ds_peer *controller;
  ds_frame frame = {0};
  ds_reader reply;
  pthread_t manager;
  int control[2], bulk[2], buffer_size = 4096;
  size_t filled = 0;
  double started;

  job.queue[0].id = 1;
  job.queue[0].limit = 128;
  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, control) == 0);
  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, bulk) == 0);
  assert(setsockopt(bulk[0], SOL_SOCKET, SO_SNDBUF, &buffer_size, sizeof(buffer_size)) == 0);
  job.peer = ds_peer_open(control[0]);
  job.bulk = ds_peer_open(bulk[0]);
  controller = ds_peer_open(control[1]);
  assert(job.peer && job.bulk && controller);
  while (ds_peer_send(job.bulk, DS_RELATIONS, &filler)) {
    ++filled;
    assert(filled < DS_QUEUE_MAX / DS_FRAME_MAX);
  }
  assert(filled != 0);
  job.batch = filler;
  job.batch.size -= DS_QUEUE_STATUS_BYTES;
  job.batch_count = 1;
  assert(pthread_mutex_init(&pool.mutex, NULL) == 0);
  assert(pthread_create(&manager, NULL, flush_split_batch, &job) == 0);
  assert(ds_peer_send(controller, DS_PAUSE, NULL));
  assert(ds_peer_recv(controller, &frame, 2000) == 1 && frame.type == DS_DONE);
  reply = (ds_reader){frame.data, frame.size, 0};
  assert(ds_get_u64(&reply) == 1 && ds_get_u32(&reply) == 0);
  ds_frame_clear(&frame);
  started = ds_now();
  assert(ds_peer_send(controller, DS_END, NULL));
  assert(pthread_join(manager, NULL) == 0);
  assert(ds_now() - started < 2.0);
  assert(job.ending && job.pausing && job.queued == 0 && pool.publication_polynomials == 32);
  assert(job.stats.relation_batches == 0 && job.stats.originals == 0);
  pthread_mutex_destroy(&pool.mutex);
  ds_peer_close(controller);
  ds_peer_close(job.peer);
  ds_peer_close(job.bulk);
  close(bulk[1]);
  ds_buf_clear(&job.batch);
  puts("PASS split worker: PAUSE and END are handled while the bulk send queue is full");
}

static void check_partial_batch_storage(ds_collection *collection, ds_remote *remote) {
  /* 270^2 and 568^2 give 79 and 131 modulo 10403. Doubling the roots adds
   * the packed factor 2^2. Each new LP label is independent of the 3LP cycle. */
  const unsigned long roots[] = {540, 1136}, labels[] = {79, 131};
  const siqs_factor_t factor = {1, 2};
  siqs_ctx_t *ctx = collection->ctx;
  ds_buf batch = {0};
  siqs_raw_block_t *block = ctx->raw_arena.current;
  mpz_t y;
  unsigned i;
  assert(block != NULL && block->used == 0);
  mpz_init(y);
  ds_put_u32(&batch, DS_RELATION_BATCH_RECORDS);
  for (i = 0; i < DS_RELATION_BATCH_RECORDS; ++i) {
    siqs_raw_relation_t *raw;
    mpz_set_ui(y, roots[i % 2]);
    raw = siqs_raw_relation_new(ctx, y, &factor, 1, 1, labels[i % 2]);
    assert(ds_encode_relation(&batch, raw, ctx->params.fb_size));
    siqs_raw_relation_free(ctx, raw);
  }
  for (i = 0; i < 3; ++i) {
    assert(admit(collection, remote, &batch));
    assert(ctx->accepted_one_lp == 2);
    assert(ctx->raw_arena.current == block && block->used == 0);
  }
  ds_buf_clear(&batch);
  mpz_clear(y);
}

static void *release_worker_main(void *argument) {
  release_fixture *fixture = argument;
  ds_frame frame = {0};
  ds_buf body = {0};
  assert(ds_peer_recv(fixture->control, &frame, 5000) == 1 && frame.type == DS_PAUSE);
  ds_frame_clear(&frame);
  wait_for_release_flag(fixture, &fixture->solver_started);
  ds_put_u64(&body, 1);
  ds_put_u32(&body, 5);
  assert(ds_peer_send(fixture->control, DS_DONE, &body));
  body.size = 0;
  ds_put_u64(&body, 1);
  assert(ds_peer_send(fixture->control, DS_PAUSED, &body));
  assert(ds_peer_send(fixture->bulk, DS_RELATIONS_CPU, &fixture->tail));
  assert(ds_peer_recv(fixture->control, &frame, 5000) == 1 && frame.type == DS_END);
  ds_frame_clear(&frame);
  body.size = 0;
  ds_put_u64(&body, 20);
  ds_put_u64(&body, 6);
  ds_put_u64(&body, 3U * 1024U * 1024U);
  assert(ds_peer_send(fixture->control, DS_ENDED, &body));
  assert(ds_peer_flush(fixture->control, 5000));
  assert(ds_peer_recv(fixture->control, &frame, 5000) == 1 && frame.type == DS_RELEASE && frame.size == 0);
  ds_frame_clear(&frame);
  pthread_mutex_lock(&fixture->mutex);
  assert(fixture->solver_started && !fixture->release_sent);
  fixture->release_sent = 1;
  pthread_mutex_unlock(&fixture->mutex);
  assert(ds_peer_send(fixture->control, DS_RELEASED, NULL));
  assert(ds_peer_flush(fixture->control, 5000));
  ds_buf_clear(&body);
  return NULL;
}

static void check_release_during_solve(siqs_ctx_t *ctx, const la_col_t *columns,
                                       unsigned long rows, unsigned long cols, unsigned long root) {
  ds_host host = {0};
  ds_host_state *state = ds_host_get(&host);
  ds_remote *remote = ds_host_add_remote(state, "fixture:8012");
  uint64_t families = 0, polynomials = 0, mask = 0, elapsed_us = 0;
  uint32_t before = siqs_relation_count(ctx);
  ds_collection collection = {ctx, state, &families, &polynomials, NULL};
  release_fixture fixture = {.mutex = PTHREAD_MUTEX_INITIALIZER};
  la_lanczos_stats_t stats = {0};
  pthread_t worker;
  int control[2], bulk[2];

  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, control) == 0);
  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, bulk) == 0);
  remote->peer = ds_peer_open(control[0]);
  remote->bulk = ds_peer_open(bulk[0]);
  fixture.control = ds_peer_open(control[1]);
  fixture.bulk = ds_peer_open(bulk[1]);
  assert(remote->peer != NULL && remote->bulk != NULL && fixture.control != NULL && fixture.bulk != NULL);
  remote->link = DS_LINK_READY;
  remote->eager_release = 1;
  remote->claim_features = DS_CLAIM_SPLIT_TCP | DS_CLAIM_CPU_CHECKPOINTS | DS_CLAIM_PEAK_RSS;
  remote->capacity = remote->outstanding = 1;
  remote->tickets = siqs_malloc(sizeof(*remote->tickets));
  remote->tickets[0] = (ds_ticket){1, 10};
  fixture.report = remote->report = remote->reports = siqs_calloc(1, sizeof(*remote->report));
  strcpy(fixture.report->name, "fixture-worker");
  fixture.report->jobs = 1;
  state->reserved = 10;
  state->drain_families = &families;
  state->drain_polynomials = &polynomials;
  ctx->distributed = &host;
  encode_triple(ctx, &fixture.tail, &root, 1);
  ds_put_u64(&fixture.tail, 16);
  ds_put_u64(&fixture.tail, 4);
  release_test = &fixture;
  assert(pthread_create(&worker, NULL, release_worker_main, &fixture) == 0);
  state->drain_deadline = ds_host_start_pause(&collection, 0, 0);
  assert(ds_host_lanczos(ctx, rows, cols, columns, 1, &mask, 0, &stats, &elapsed_us) == NULL);
  assert(fixture.release_sent && state->reserved == 0);
  assert(!ctx->factor_found && families == 1 && polynomials == 5);
  assert(siqs_relation_count(ctx) == before + 1);
  assert(fixture.report->peak_rss_bytes == 3U * 1024U * 1024U);
  ds_host_finish_collection(ctx, &families, &polynomials);
  assert(pthread_join(worker, NULL) == 0);
  assert(remote->link == DS_LINK_DOWN && remote->peer == NULL && remote->bulk == NULL);
  assert(fixture.report->accepted == 1 && fixture.report->polynomials == 5);
  assert(fixture.report->timed_jobs == 1 && fixture.report->checkpointed_jobs == 0);
  assert(fixture.report->cpu.user_us == 20 && fixture.report->cpu.system_us == 6);
  ds_peer_close(fixture.control);
  ds_peer_close(fixture.bulk);
  dmsiqs_close(&host, NULL, 0);
  release_test = NULL;
  ctx->distributed = NULL;
  pthread_mutex_destroy(&fixture.mutex);
  ds_buf_clear(&fixture.tail);
  puts("PASS early release: END and final CPU arrive during Lanczos, leaving a late relation for retry");
}

static void check_cross_worker_combination(void) {
  static const uint32_t primes[] = {2, 3, 5, 7, 11};
  const unsigned long a = 991, b = 2948, invalid[] = {991, 1};
  siqs_ctx_t ctx = {0};
  siqs_factor_array_t result;
  ds_host_state host = {0};
  ds_remote peers[2] = {{0}};
  ds_worker_report reports[2] = {{0}};
  ds_collection_resources resources = {0};
  ds_collection collection = {&ctx, &host, NULL, NULL, &resources};
  ds_buf batch = {0};
  mpz_t n;
  la_col_t *columns;
  unsigned long rows, cols;
  uint64_t mask, *dependencies;
  size_t i;

  mpz_init_set_ui(n, 10403);
  mpz_init_set(ctx.n, n);
  mpz_init_set(ctx.kn, n);
  mpz_inits(ctx.eval.y, ctx.eval.q, ctx.eval.rest, ctx.tlp_upper, NULL);
  ctx.original_n = n;
  ctx.result = &result;
  ctx.params.fb_size = sizeof(primes) / sizeof(*primes);
  ctx.params.max_large_primes = 3;
  ctx.params.large_prime_bound = 1000;
  ctx.largest_fb_prime = 11;
  ctx.fb = siqs_calloc(ctx.params.fb_size, sizeof(*ctx.fb));
  for (i = 0; i < ctx.params.fb_size; ++i) ctx.fb[i].p = primes[i];
  ctx.factor_row_alloc = ctx.params.fb_size + 1;
  ctx.factor_counts = siqs_calloc(ctx.factor_row_alloc, sizeof(*ctx.factor_counts));
  ctx.factor_touched = siqs_calloc(ctx.factor_row_alloc, sizeof(*ctx.factor_touched));
  siqs_factor_array_init(&result, n);
  siqs_hashset_init(&ctx.relation_hashes, 64);
  siqs_lp_combiner_init(&ctx);
  for (i = 0; i < 2; ++i) {
    peers[i].link = DS_LINK_READY;
    peers[i].claim_features = DS_CLAIM_CPU_CHECKPOINTS | DS_CLAIM_PEAK_RSS;
    peers[i].report = reports + i;
    reports[i].jobs = 1;
  }

  encode_triple(&ctx, &batch, invalid, 2);
  assert(!admit_cpu(&collection, peers, &batch, 15, 4));
  assert(ctx.accepted_three_lp == 0 && reports[0].received == 0);
  assert(ctx.raw_arena.current->used == 0);
  assert(resources.received == 0 && resources.wire_bytes == 0);
  assert(reports[0].cpu.user_us == 0 && reports[0].checkpointed_jobs == 0);
  encode_triple(&ctx, &batch, &a, 1);
  assert(admit_cpu(&collection, peers, &batch, 8, 3));
  assert(reports[0].cpu.user_us == 8 && reports[0].cpu.system_us == 3);
  assert(reports[0].checkpointed_jobs == 1);
  assert(ctx.accepted_three_lp == 1 && siqs_relation_count(&ctx) == 0);
  assert(admit(&collection, peers + 1, &batch));
  assert(reports[1].received == 1 && reports[1].accepted == 0);
  check_split_flow(&collection, reports + 1, b);
  assert(ctx.accepted_three_lp == 2 && siqs_relation_count(&ctx) == 1);
  assert(reports[0].accepted == 1 && reports[1].accepted == 1);
  assert(resources.received == 3 && resources.wire_bytes == reports[0].bytes + reports[1].bytes);
  check_partial_batch_storage(&collection, peers);
  batch.size = 0;
  ds_put_u64(&batch, 13);
  ds_put_u64(&batch, 4);
  ds_put_u64(&batch, 3U * 1024U * 1024U);
  assert(ds_host_record_ended(peers, &(ds_frame){DS_ENDED, batch.data, batch.size}));
  assert(reports[0].cpu.user_us == 13 && reports[0].cpu.system_us == 4);
  assert(reports[0].timed_jobs == 1 && reports[0].checkpointed_jobs == 0);
  assert(reports[0].peak_rss_bytes == 3U * 1024U * 1024U);
  check_split_control_loss(&ctx, a, LOSS_WITHOUT_CUTOFF);
  check_split_control_loss(&ctx, a, LOSS_DURING_OVERSIEVE);
  check_split_control_loss(&ctx, a, LOSS_SENDING_PAUSE);

  columns = siqs_lp_combiner_matrix(&ctx, &rows, &cols);
  assert(rows == 6 && cols == 1 && columns[0].weight == 0);
  check_release_during_solve(&ctx, columns, rows, cols, 10403 - a);
  dependencies = la_dense_nullspace(rows, cols, columns, &mask);
  assert(dependencies != NULL && mask != 0);
  assert(siqs_test_dependencies(&ctx, columns, cols, dependencies, mask));
  assert(result.count == 2 && siqs_all_factors_prime(&result));
  siqs_verify_partition(n, &result);
  free(columns[0].data);
  free(columns);
  free(dependencies);
  ds_buf_clear(&batch);
  ds_worker_clear(&ctx, &result);
  mpz_clear(n);
  puts("PASS distributed collector: atomic frame rejection, duplicate attribution and exact cross-worker 3LP dependency");
}

typedef struct {
  uint64_t retry_end, ready_end, ready_relations;
} retry_checkpoints;

static void read_batch_progress(siqs_journal_t *journal, uint64_t *polynomials,
                                uint64_t *target, uint64_t *useful) {
  sj_reader r = sj_frame_reader(journal);
  size_t offset = (SJ_COUNTER_COUNT + 3U + 2U) * 8U;
  (void)sj_get64(&r);
  *polynomials = sj_get64(&r);
  assert(r.left >= offset);
  r.data += offset;
  r.left -= offset;
  *target = sj_get64(&r);
  *useful = sj_get64(&r);
}

static retry_checkpoints check_retry_journal(const char *path, uint64_t confirmed_polynomials) {
  siqs_journal_t *journal = gmp_siqs_journal_open(path, NULL);
  retry_checkpoints checkpoints = {0};
  uint64_t count_before_retry = 0, polynomials = 0;
  unsigned solves = 0;
  while (sj_peek(journal)) {
    if (journal->frame_type == SJ_BATCH) {
      uint64_t target, useful;
      read_batch_progress(journal, &polynomials, &target, &useful);
      if (solves == 0) {
        count_before_retry = useful;
      } else if (checkpoints.retry_end == 0) {
        /* The first checkpoint after failure precedes any drained relations. */
        assert(solves == 2 && journal->frame_count == 0);
        assert(useful == count_before_retry);
        assert(target == count_before_retry + SIQS_MATRIX_RETRY_BATCH_MAX);
        checkpoints.retry_end = sj_tell(journal);
      } else if (solves == 2 && useful >= target) {
        checkpoints.ready_end = sj_tell(journal);
        checkpoints.ready_relations = useful;
      }
    } else if (journal->frame_type == SJ_SOLVE) {
      ++solves;
    }
    sj_consume(journal);
  }
  assert(solves >= 3 && checkpoints.retry_end != 0 && checkpoints.ready_end > checkpoints.retry_end);
  assert(polynomials == confirmed_polynomials);
  gmp_siqs_journal_close(journal);
  return checkpoints;
}

static void check_retry_without_drain(const char *path, mpz_srcptr n, retry_checkpoints checkpoints) {
  static const char waiting[] = "# dmsiqs waiting for workers in coordinator pool ";
  int output[2], status;
  char line[512];
  int waiting_for_workers = 0, saved_retry = 0;
  unsigned solves = 0;
  assert(truncate(path, (off_t)checkpoints.ready_end) == 0);
  assert(pipe(output) == 0 && fflush(stdout) == 0);
  pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    ds_host host = {.coordinator = "unused"};
    retry_fixture failed = {.host = ds_host_get(&host), .ready_on_resume = 1};
    uint32_t count;
    close(output[0]);
    assert(dup2(output[1], STDOUT_FILENO) == STDOUT_FILENO);
    close(output[1]);
    alarm(30);
    /* Keep the pool empty without starting a registry thread. */
    failed.host->registry.next_poll = HUGE_VAL;
    retry_test = &failed;
    siqs_journal_t *journal = gmp_siqs_journal_open(path, n);
    (void)dmsiqs_factor(&host, n, &count, 2, 1, 2, SIQS_OPTION_3LP, journal);
    _exit(1);
  }
  close(output[1]);
  FILE *log = fdopen(output[0], "r");
  assert(log != NULL);
  while (fgets(line, sizeof(line), log) != NULL) {
    if (strncmp(line, waiting, sizeof(waiting) - 1) == 0) {
      waiting_for_workers = 1;
      assert(kill(child, SIGKILL) == 0);
      break;
    }
  }
  fclose(log);
  assert(waitpid(child, &status, 0) == child && waiting_for_workers && WIFSIGNALED(status));

  siqs_journal_t *journal = gmp_siqs_journal_open(path, NULL);
  while (sj_peek(journal)) {
    if (sj_tell(journal) > checkpoints.ready_end) {
      if (journal->frame_type == SJ_SOLVE) {
        ++solves;
      } else if (journal->frame_type == SJ_BATCH) {
        uint64_t polynomials, target, useful;
        read_batch_progress(journal, &polynomials, &target, &useful);
        assert(solves == 2 && journal->frame_count == 0 && useful == checkpoints.ready_relations);
        assert(target == useful + SIQS_MATRIX_RETRY_BATCH_MAX);
        saved_retry = 1;
      }
    }
    sj_consume(journal);
  }
  assert(solves == 2 && saved_retry);
  gmp_siqs_journal_close(journal);
  puts("PASS distributed retry: failed solve from a ready journal saves its next target before waiting for workers");
}

static void check_solve_retry(void) {
  static const char input[] =
    "1148829108227602429702806949260709092933481257528975829355909861594747665058507777";
  const char *endpoints[] = {"socketpair-one", "socketpair-two"};
  ds_host host = {.endpoints = endpoints, .count = 2};
  ds_worker_listener workers[2] = {{0}};
  pthread_t sessions[2];
  retry_fixture fixture = {.host = ds_host_get(&host)};
  mpz_t n, product;
  mpz_t *values;
  uint32_t count, i;
  uint64_t confirmed_polynomials = 0;
  char directory[] = "/tmp/dmsiqs-solve-retry-XXXXXX";
  char path[sizeof(directory) + sizeof("/retry.journal") - 1];
  siqs_journal_t *journal;

  for (i = 0; i < 2; ++i) {
    int fd[2];
    ds_worker_session *session = siqs_malloc(sizeof(*session));
    ds_remote *remote = fixture.host->remotes[i];
    ds_buf claim = { &remote->claim_features, 1, 1, 0 };
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    workers[i].threads = 2;
    workers[i].name = endpoints[i];
    assert(uname(&workers[i].system) == 0);
    assert(pthread_mutex_init(&workers[i].mutex, NULL) == 0);
    session->server = workers + i;
    session->peer = ds_peer_open(fd[0]);
    remote->peer = ds_peer_open(fd[1]);
    assert(session->peer != NULL && remote->peer != NULL);
    remote->link = DS_LINK_CLAIM;
    remote->tried = 1;
    remote->deadline = ds_now() + 10;
    assert(ds_peer_send(remote->peer, DS_CLAIM, &claim));
    assert(pthread_create(sessions + i, NULL, ds_worker_session_run, session) == 0);
  }
  assert(mpz_init_set_str(n, input, 10) == 0);
  assert(mkdtemp(directory) != NULL);
  snprintf(path, sizeof(path), "%s/retry.journal", directory);
  journal = gmp_siqs_journal_open(path, n);
  retry_test = &fixture;
  values = dmsiqs_factor(&host, n, &count, 2, 0, 2, SIQS_OPTION_3LP, journal);
  retry_test = NULL;
  assert(!host.failed && count == 2);
  assert(fixture.failures == 2 && fixture.before != 0 && fixture.after >= fixture.before);
  for (i = 0; i < 2; ++i) {
    const ds_worker_report *report = fixture.host->remotes[i]->report;
    assert(report->polynomials > 0 && report->jobs == 1 && report->timed_jobs == 1);
    assert(report->checkpointed_jobs == 0);
    confirmed_polynomials += report->polynomials;
  }
  mpz_init_set_ui(product, 1);
  for (i = 0; i < count; ++i) {
    assert(siqs_is_prob_prime(values[i]));
    mpz_mul(product, product, values[i]);
  }
  assert(mpz_cmp(n, product) == 0);
  gmp_siqs_free(values, count);
  dmsiqs_close(&host, journal, 0);
  gmp_siqs_journal_close(journal);
  for (i = 0; i < 2; ++i) {
    assert(pthread_join(sessions[i], NULL) == 0);
    assert(pthread_mutex_destroy(&workers[i].mutex) == 0);
  }
  retry_checkpoints checkpoints = check_retry_journal(path, confirmed_polynomials);
  check_retry_without_drain(path, n, checkpoints);
  /* Simulate a host restart as soon as the retry checkpoint commits. With
   * no workers available, recovery should leave the attempt open. */
  assert(truncate(path, (off_t)checkpoints.retry_end) == 0);
  ds_host no_workers = {0};
  retry_fixture reject_solve = {0};
  journal = gmp_siqs_journal_open(path, n);
  retry_test = &reject_solve;
  values = dmsiqs_factor(&no_workers, n, &count, 2, 0, 2, SIQS_OPTION_3LP, journal);
  retry_test = NULL;
  assert(no_workers.failed && count == 1 && mpz_cmp(values[0], n) == 0);
  gmp_siqs_free(values, count);
  dmsiqs_close(&no_workers, journal, 0);
  gmp_siqs_journal_close(journal);
  assert(unlink(path) == 0);
  assert(rmdir(directory) == 0);
  mpz_clears(n, product, NULL);
  puts("PASS distributed collector: workers pause during solve, meet a journaled retry target, and report final CPU");
}

static void check_progress_reporting(void) {
  static const char expected[] =
    "#   renamed sieving: 1.5 polys/s, 0.8 rels/s, last progress 1 s ago\n"
    "#   original disconnected: 0.5 polys/s, 0.3 rels/s\n"
    "#   idle:8012 ready\n"
    "#   pending:8012 waiting\n"
    "#   departed disconnected: 1.0 polys/s, 0.5 rels/s, last progress 12 s ago\n"
    "#   renamed sieving: 3.0 polys/s, 1.5 rels/s\n"
    "#   idle:8012 ready\n"
    "#   pending:8012 waiting\n"
    "#   renamed (active:8012) sieving: 1.5 polys/s, 0.5 rels/s, last progress 4 s ago, family credits 1/4 in use\n"
    "#   no journal checkpoint yet\n"
    "#   renamed setting up for 55.000s\n"
    "#   renamed (active:8012) sieving: 2.0 polys/s, 1.0 rels/s, family credits 1/4 in use\n"
    "#   renamed sieving: 1.0 polys/s, 0.5 rels/s, last progress 8 s ago\n"
    "#   renamed disconnected: 0.0 polys/s, 0.0 rels/s, last progress 68 s ago\n";
  ds_worker_report old = {.name = "original", .polynomials = 300, .accepted = 80};
  ds_worker_report recent = {.next = &old, .name = "renamed", .polynomials = 90, .accepted = 48};
  ds_worker_report departed = {.name = "departed", .polynomials = 500, .accepted = 200};
  ds_remote active = {.endpoint = "active:8012", .link = DS_LINK_READY, .configured = 1,
                      .outstanding = 1, .capacity = 4, .reports = &old, .report = &old};
  ds_remote idle = {.endpoint = "idle:8012", .link = DS_LINK_READY, .listed = 1};
  ds_remote pending = {.endpoint = "pending:8012", .configured = 1};
  ds_remote gone = {.endpoint = "gone:8012", .tried = 1, .listed = 1, .reports = &departed};
  ds_remote *remotes[] = {&active, &idle, &pending, &gone};
  ds_host_state state = {.remotes = remotes, .count = sizeof(remotes) / sizeof(*remotes)};
  siqs_journal_t empty_journal = {0};
  char output[sizeof(expected) + 256];
  size_t length;
  FILE *capture = tmpfile();
  int saved_stdout = dup(STDOUT_FILENO);
  assert(capture != NULL && saved_stdout != -1 && fflush(stdout) == 0);
  assert(dup2(fileno(capture), STDOUT_FILENO) == STDOUT_FILENO);

  ds_host_sample_progress(&state, 100.0, 0, 2);
  old.polynomials += 30;
  old.accepted += 18;
  active.reports = active.report = &recent;
  active.last_progress = 159.0;
  gone.listed = 0;
  gone.last_progress = 148.0;
  departed.polynomials += 60;
  departed.accepted += 30;
  ds_host_sample_progress(&state, 160.0, 60.0, 2);

  /* A new collection phase starts with a fresh baseline after the solve. */
  recent.polynomials += 720;
  recent.accepted += 180;
  ds_host_sample_progress(&state, 1000.0, 0, 2);
  recent.polynomials += 180;
  recent.accepted += 90;
  active.last_progress = 1059.05;
  ds_host_sample_progress(&state, 1060.0, 60.0, 2);

  active.configured = pending.configured = 0;
  active.link = idle.link = DS_LINK_DOWN;
  idle.listed = 0;
  ds_host_sample_progress(&state, 1120.0, 60.0, 2);

  ds_host_sample_progress(&state, 2000.0, 0, 3);
  active.link = DS_LINK_READY;
  active.configured = 1;
  recent.polynomials += 450;
  recent.accepted += 150;
  active.last_progress = 2296.0;
  ds_host_sample_progress(&state, 2300.0, 300.0, 3);
  ds_host_checkpoint_report(&empty_journal, 300, 2);

  state.count = 1;
  recent.next = NULL;
  active.link = DS_LINK_SETUP;
  active.setup_started = 2305.0;
  ds_host_sample_progress(&state, 2360.0, 60.0, 2);
  active.link = DS_LINK_READY;
  recent.polynomials += 60;
  recent.accepted += 30;
  active.last_progress = 2419.5;
  ds_host_sample_progress(&state, 2420.0, 60.0, 2);
  recent.polynomials += 120;
  recent.accepted += 60;
  active.last_progress = 2479.5;
  ds_host_sample_progress(&state, 2480.0, 60.0, 3);
  recent.polynomials += 60;
  recent.accepted += 30;
  active.last_progress = 2532.0;
  ds_host_sample_progress(&state, 2540.0, 60.0, 2);
  active.link = DS_LINK_DOWN;
  active.tried = 1;
  ds_host_sample_progress(&state, 2600.0, 60.0, 2);
  assert(fflush(stdout) == 0);
  assert(dup2(saved_stdout, STDOUT_FILENO) == STDOUT_FILENO);
  assert(close(saved_stdout) == 0);
  rewind(capture);
  length = fread(output, 1, sizeof(output) - 1, capture);
  assert(feof(capture) && !ferror(capture) && fclose(capture) == 0);
  output[length] = '\0';
  if (strcmp(output, expected) != 0) fprintf(stderr, "Unexpected worker progress output:\n%s", output);
  assert(strcmp(output, expected) == 0);
  puts("PASS distributed progress: worker changes, compact rows, checkpoint status, and a fresh baseline after solve");
}

static void check_collection_timing(void) {
  ds_collection_timing timing = {.since = 100.25, .phase = DS_PHASE_STARTUP};
  ds_host_change_phase(&timing, DS_PHASE_COLLECTION, 101.75);
  ds_host_change_phase(&timing, DS_PHASE_COLLECTION, 102.75);
  ds_host_change_phase(&timing, DS_PHASE_WAITING, 105.0);
  ds_host_change_phase(&timing, DS_PHASE_COLLECTION, 107.5);
  ds_host_change_phase(&timing, DS_PHASE_WAITING, 109.25);
  ds_host_change_phase(&timing, DS_PHASE_COLLECTION, 110.0);
  ds_host_change_phase(&timing, DS_PHASE_DRAIN, 111.0);
  ds_host_change_phase(&timing, DS_PHASE_COUNT, 111.5);

  assert(timing.us[DS_PHASE_STARTUP] == 1500000U);
  assert(timing.us[DS_PHASE_COLLECTION] == 6000000U);
  assert(timing.us[DS_PHASE_WAITING] == 3250000U);
  assert(timing.us[DS_PHASE_DRAIN] == 500000U);
  assert(timing.phase == DS_PHASE_COUNT);
  puts("PASS distributed timing: startup, collection, repeated worker waits, and drain");
}

static void *reply_to_pause(void *argument) {
  ds_peer *peer = argument;
  ds_frame frame = {0};
  ds_buf done = {0};
  assert(ds_peer_recv(peer, &frame, 1000) == 1 && frame.type == DS_PAUSE);
  ds_frame_clear(&frame);
  ds_put_u64(&done, 1);
  ds_put_u32(&done, 5);
  assert(ds_peer_send(peer, DS_DONE, &done));
  assert(ds_peer_send(peer, DS_PAUSED, NULL));
  assert(ds_peer_flush(peer, 1000));
  ds_buf_clear(&done);
  return NULL;
}

static void check_unattached_finish(void) {
  siqs_ctx_t ctx = {0};
  ds_worker_report reports[] = {{.name = "late", .jobs = 2, .timed_jobs = 1},
                                {.name = "attaching", .jobs = 1}};
  ds_remote workers[] = {
    {.endpoint = "late", .link = DS_LINK_SETUP, .compact_setup = 1,
     .claim_features = DS_CLAIM_SPLIT_TCP, .report = reports},
    {.endpoint = "attaching", .link = DS_LINK_SETUP, .compact_setup = 1,
     .claim_features = DS_CLAIM_SPLIT_TCP, .report = reports + 1}
  };
  ds_remote *remotes[] = {workers, workers + 1};
  ds_host_state state = {.remotes = remotes, .count = 2};
  uint64_t families = 0, polys = 0;
  ds_collection collection = {&ctx, &state, &families, &polys, NULL};
  int fd[2];
  assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
  workers[1].bulk = ds_peer_open(fd[0]);
  assert(workers[1].bulk != NULL);
  ds_host_pause(&collection, 1, 0);
  assert(workers[0].link == DS_LINK_DOWN && reports[0].jobs == reports[0].timed_jobs);
  assert(workers[1].link == DS_LINK_SETUP && reports[1].jobs == 1);
  assert(state.reserved == 0 && state.uncertain == 0 && polys == 0 && families == 0);
  ds_host_close_peer(workers + 1);
  close(fd[1]);
  puts("PASS split finish: cancel a never-attached job and retain an in-flight attach");
}

static void check_short_drain(void) {
  siqs_ctx_t ctx = {0};
  ds_worker_report reports[2] = {{.name = "responsive"}, {.name = "slow"}};
  ds_remote workers[2] = {{.endpoint = "responsive"}, {.endpoint = "slow"}};
  ds_remote *remotes[] = {workers, workers + 1};
  ds_peer *peers[2];
  ds_host_state state = {.remotes = remotes, .count = 2, .reserved = 20};
  uint64_t families = 0, polys = 0;
  ds_collection collection = {&ctx, &state, &families, &polys, NULL};
  pthread_t responsive;
  size_t i;
  for (i = 0; i < 2; ++i) {
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    peers[i] = ds_peer_open(fd[0]);
    workers[i].peer = ds_peer_open(fd[1]);
    assert(peers[i] != NULL && workers[i].peer != NULL);
    workers[i].link = DS_LINK_READY;
    workers[i].capacity = workers[i].outstanding = 1;
    workers[i].report = reports + i;
    workers[i].tickets = siqs_malloc(sizeof(*workers[i].tickets));
    workers[i].tickets[0] = (ds_ticket){1, 10};
  }
  assert(pthread_create(&responsive, NULL, reply_to_pause, peers[0]) == 0);
  ds_host_pause(&collection, 1, 0);
  assert(pthread_join(responsive, NULL) == 0);
  assert(workers[0].link == DS_LINK_PAUSED && workers[1].link == DS_LINK_DOWN);
  assert(!workers[1].rejected && !workers[1].stall_pending);
  assert(state.reserved == 0 && state.uncertain == 10 && polys == 15 && families == 1);
  assert(reports[0].polynomials == 5 && reports[1].polynomials == 0);
  for (i = 0; i < 2; ++i) {
    ds_host_close_peer(workers + i);
    ds_peer_close(peers[i]);
  }
  puts("PASS short drain: a slow worker is retired and reservations remain accounted for");
}

static void check_oversieve_plan(void) {
  uint64_t goal = 0;
  assert(ds_host_oversieve_wait(99999, 99999, 12000.0, &goal) == 0.0);
  assert(ds_host_oversieve_wait(154822, 154822, 0.0, &goal) == 0.0);
  assert(ds_host_oversieve_wait(154822, 154822, 5000.0, &goal) == 0.0);
  assert(ds_host_oversieve_wait(154822, 154822, 100000.0, &goal) == 0.0);
  assert(ds_host_oversieve_wait(154822, 154822, 11988.0, &goal) == 0.250);
  assert(goal == 157819);
  assert(ds_host_oversieve_wait(376694, 376694, 825.0, &goal) == 0.0);
  assert(ds_host_oversieve_wait(376694, 376694, 900.0, &goal) == 1.0);
  assert(goal == 377594);
  assert(ds_host_oversieve_wait(376694, 377694, 900.0, &goal) == 0.0);
  assert(fabs(ds_host_oversieve_wait(376694, 377694, 5000.0, &goal) - 0.3886) < 1e-9);
  assert(goal == 379637);
  assert(ds_host_oversieve_wait(376694, 379637, 5000.0, &goal) == 0.0);
  assert(ds_host_oversieve_wait(376694, 376662, 900.0, &goal) == 1.0);
  assert(goal == 377562);
  puts("PASS oversieve: rate gate, wait caps and relations already collected");
}

int main(int argc, char **argv) {
  check_relation_row_width();
  check_cross_worker_combination();
  check_split_relation_loss();
  check_split_backpressure();
  check_progress_reporting();
  check_collection_timing();
  check_unattached_finish();
  check_short_drain();
  check_oversieve_plan();
  if (argc == 2 && strcmp(argv[1], "--solve-retry") == 0) check_solve_retry();
  else if (argc != 1) return 1;
  return 0;
}
