/* Coordinator-owned relation journal. Included after the graph/chooser code.
 * See docs/JOURNAL.md. Nothing here is called by sieve workers. */

#include <errno.h>
#include <fcntl.h>
#include <time.h>
#ifdef _WIN32
# include <windows.h>
# include <io.h>
# include <sys/stat.h>
# include <share.h>
#else
# include <sys/statvfs.h>
# include <sys/types.h>
# include <unistd.h>
# include "siqs_journal_space_inc.c"
#endif

#ifndef SIQS_JOURNAL_BATCH_BYTES
# define SIQS_JOURNAL_BATCH_BYTES 262144U
#endif
#define SJ_TLP_BATCH_BYTES (16U * SIQS_JOURNAL_BATCH_BYTES)
#define SJ_MAX_FRAME (64U * 1024U * 1024U)
#define SJ_LEGACY_FACTOR_ROW_BITS 21U
#define SJ_MAX_FACTOR_ROW_BITS 24U
#define SJ_HEADER 56U
#define SJ_MAGIC UINT32_C(0x4b4c424a)
#define SJ_VERSION 2U
enum {
  SJ_INPUT = 1, SJ_CONTEXT, SJ_BATCH, SJ_ATTEMPT_END,
  SJ_RETURN, SJ_JOB_END, SJ_SOLVE, SJ_COLLECTION, SJ_ACCOUNTING, SJ_SPLIT
};
#define SJ_SOLVE_BYTES (7U * 8U + 6U * 4U)
#define SJ_COLLECTION_BYTES (4U * 8U)
#define SJ_ACCOUNTING_BYTES (8U * 8U + 4U)
enum { SJ_ACCOUNTING_HOST_CPU = 1U, SJ_ACCOUNTING_FINAL = 2U };
enum { SJ_RELATION = 1, SJ_FAMILY };
#ifdef DMSIQS
enum { SJ_CHECKPOINT_NONE, SJ_CHECKPOINT_UTC, SJ_CHECKPOINT_MONOTONIC };
#endif
static const unsigned char sj_preamble[16] = {
  'M','P','U','S','I','Q','J',0,
  (unsigned char)SJ_VERSION, (unsigned char)(SJ_VERSION >> 8),
  (unsigned char)(SJ_VERSION >> 16), (unsigned char)(SJ_VERSION >> 24),
  4,3,2,1
};
typedef struct { unsigned char *data; size_t size, alloc; } sj_buffer;
typedef struct { const unsigned char *data; size_t left; } sj_reader;
typedef struct {
  uint64_t worker_user_us, worker_system_us, host_user_us, host_system_us;
  uint64_t peak_rss_bytes, jobs, timed_jobs, checkpointed_jobs;
  uint32_t flags;
} sj_accounting;
#ifdef DMSIQS
typedef struct {
  sj_accounting usage;
  uint64_t runs, final_runs, host_cpu_runs, journal_runs;
} sj_accounting_totals;
#endif
struct siqs_journal_t {
  FILE *file;
  char *path;
  uint64_t sequence, append_offset, families;
  uint64_t run, mono_start, last_checkpoint;
  int have_run, writing_run, clock_started;
#ifdef DMSIQS
  uint64_t checkpoint_time;
  uint64_t saved_polynomials;
  uint32_t saved_target;
  int checkpoint_clock, defer_flush;
  sj_accounting_totals accounting;
  sj_accounting latest_accounting;
  uint64_t accounting_run;
  int have_accounting;
#endif
#ifdef _WIN32
  uint64_t clock_frequency;
#else
  sj_space_state space;
#endif
  unsigned char *frame;
  uint32_t frame_type, frame_size, frame_count;
  uint32_t previous_frame_type;
  uint64_t previous_frame_run;
  int reading, read_only, have_frame, replaying, need_position, announced;
  sj_buffer batch;
  uint32_t events;
  unsigned lp_bytes, factor_row_bits;
  mpz_t original;
};

static void sj_error(siqs_journal_t *j, const char *what) {
  croak("SIQS journal %s: %s", j->path, what);
}
static uint64_t sj_clock_us(siqs_journal_t *j, int monotonic) {
#ifdef _WIN32
  if (monotonic) {
    LARGE_INTEGER count, frequency;
    uint64_t seconds, remainder;
    if (j->clock_frequency == 0) {
      if (!QueryPerformanceFrequency(&frequency) || frequency.QuadPart <= 0)
        sj_error(j, "cannot read performance-counter frequency");
      j->clock_frequency = (uint64_t)frequency.QuadPart;
    }
    if (!QueryPerformanceCounter(&count) || count.QuadPart < 0)
      sj_error(j, "cannot read monotonic clock");
    seconds = (uint64_t)count.QuadPart / j->clock_frequency;
    remainder = (uint64_t)count.QuadPart % j->clock_frequency;
    if (seconds >= UINT64_MAX / UINT64_C(1000000) ||
        remainder > UINT64_MAX / UINT64_C(1000000))
      sj_error(j, "performance counter exceeds clock range");
    return seconds * UINT64_C(1000000) +
           remainder * UINT64_C(1000000) / j->clock_frequency;
  } else {
    FILETIME time;
    uint64_t ticks;
    GetSystemTimeAsFileTime(&time);
    ticks = ((uint64_t)time.dwHighDateTime << 32) | time.dwLowDateTime;
    if (ticks < UINT64_C(116444736000000000)) sj_error(j, "UTC clock predates Unix epoch");
    return (ticks - UINT64_C(116444736000000000)) / 10U;
  }
#else
  struct timespec time;
  if (clock_gettime(monotonic ? CLOCK_MONOTONIC : CLOCK_REALTIME, &time) != 0 ||
      time.tv_sec < 0 || (uint64_t)time.tv_sec >= UINT64_MAX / UINT64_C(1000000))
    sj_error(j, "cannot read journal clock");
  return (uint64_t)time.tv_sec * UINT64_C(1000000) + (uint64_t)time.tv_nsec / 1000U;
#endif
}
static void sj_lock(siqs_journal_t *j) {
#ifdef _WIN32
  /* The stream is opened with _SH_DENYWR: another writer is excluded while
   * read-only inspectors can still read every byte of the committed prefix. */
  (void)j;
#else
  struct flock lock;
  memset(&lock, 0, sizeof(lock));
  lock.l_type = j->read_only ? F_RDLCK : F_WRLCK;
  lock.l_whence = SEEK_SET;
  if (fcntl(fileno(j->file), F_SETLK, &lock) != 0)
    sj_error(j, j->read_only ? "cannot obtain shared journal lock"
                             : "cannot obtain exclusive journal lock");
#endif
}
static uint64_t sj_tell(siqs_journal_t *j) {
#ifdef _WIN32
  __int64 at = _ftelli64(j->file);
#else
  off_t at = ftello(j->file);
#endif
  if (at < 0) sj_error(j, "cannot obtain file position");
  return (uint64_t)at;
}
#ifndef _WIN32
static void sj_check_space(siqs_journal_t *j, uint64_t now, uint64_t next_frame_bytes) {
  struct statvfs stats;
  uint64_t available = UINT64_MAX, committed, checkpoint_bytes = SJ_TLP_BATCH_BYTES + SJ_HEADER;
  double minutes_left, bytes_per_minute;
  enum sj_space_warning warning;

  if (j->reading || j->read_only || !sj_space_due(&j->space, now)) return;
  if (fstatvfs(fileno(j->file), &stats) == 0) {
    uint64_t unit = stats.f_frsize != 0 ? stats.f_frsize : stats.f_bsize;
    if (unit != 0 && stats.f_bavail <= UINT64_MAX / unit)
      available = (uint64_t)stats.f_bavail * unit;
  }
  committed = j->need_position ? j->append_offset : sj_tell(j);
  if (next_frame_bytes > checkpoint_bytes) checkpoint_bytes = next_frame_bytes;
  warning = sj_space_update(&j->space, now, committed, available, checkpoint_bytes,
                            &minutes_left, &bytes_per_minute);
  if (warning == SJ_SPACE_WARN_RATE)
    fprintf(stderr, "SIQS journal %s: low disk space, %.1f MiB free, about %.1f min at %.1f MiB/min.\n",
            j->path, available / 1048576.0, minutes_left, bytes_per_minute / 1048576.0);
  else if (warning == SJ_SPACE_WARN_CHECKPOINT)
    fprintf(stderr, "SIQS journal %s: low disk space, %.1f MiB free, below the %.1f MiB checkpoint allowance.\n",
            j->path, available / 1048576.0, checkpoint_bytes / 1048576.0);
}
#endif
static void sj_position(siqs_journal_t *j) {
  if (!j->need_position) return;
  /* Discard only an incomplete final frame, never a complete bad checksum.
   * Seeking also supplies the required read/write stream transition. */
#ifdef _WIN32
  if (j->append_offset > INT64_MAX ||
      _chsize_s(_fileno(j->file), j->append_offset) != 0 ||
      _fseeki64(j->file, (__int64)j->append_offset, SEEK_SET) != 0)
#else
  if (j->append_offset > INT64_MAX ||
      ftruncate(fileno(j->file), (off_t)j->append_offset) != 0 ||
      fseeko(j->file, (off_t)j->append_offset, SEEK_SET) != 0)
#endif
    sj_error(j, "cannot position journal for append");
  j->need_position = 0;
}
static uint32_t sj_crc(uint32_t crc, const unsigned char *p, size_t n) {
  /* The immutable table permits independent concurrent journal sessions. */
  static const uint32_t table[16] = {
    0x00000000U,0x1db71064U,0x3b6e20c8U,0x26d930acU,
    0x76dc4190U,0x6b6b51f4U,0x4db26158U,0x5005713cU,
    0xedb88320U,0xf00f9344U,0xd6d6a3e8U,0xcb61b38cU,
    0x9b64c2b0U,0x86d3d2d4U,0xa00ae278U,0xbdbdf21cU
  };
  while (n-- != 0) {
    crc ^= *p++;
    crc = (crc >> 4) ^ table[crc & 15U];
    crc = (crc >> 4) ^ table[crc & 15U];
  }
  return crc;
}
static void sj_reserve(sj_buffer *b, size_t n) {
  size_t need, alloc;
  if (n > SJ_MAX_FRAME || b->size > SJ_MAX_FRAME - n)
    croak("SIQS journal: frame exceeds format size limit");
  need = b->size + n;
  if (need <= b->alloc) return;
  alloc = b->alloc ? b->alloc : 256U;
  while (alloc < need) alloc = alloc <= SJ_MAX_FRAME / 2 ? alloc * 2 : SJ_MAX_FRAME;
  b->data = (unsigned char *)siqs_realloc(b->data, alloc);
  b->alloc = alloc;
}
static void sj_bytes(sj_buffer *b, const void *p, size_t n) {
  sj_reserve(b, n);
  if (n != 0) memcpy(b->data + b->size, p, n);
  b->size += n;
}
static void sj_u32(sj_buffer *b, uint32_t x) {
  unsigned char p[4]; unsigned i;
  for (i = 0; i < 4; i++) p[i] = (unsigned char)(x >> (8U * i));
  sj_bytes(b, p, 4);
}
static void sj_u64(sj_buffer *b, uint64_t x) {
  unsigned char p[8]; unsigned i;
  for (i = 0; i < 8; i++) p[i] = (unsigned char)(x >> (8U * i));
  sj_bytes(b, p, 8);
}
static uint32_t sj_get32(sj_reader *r) {
  uint32_t x = 0; unsigned i;
  if (r->left < 4) croak("SIQS journal: short integer field");
  for (i = 0; i < 4; i++) x |= (uint32_t)r->data[i] << (8U * i);
  r->data += 4; r->left -= 4; return x;
}
static uint64_t sj_get64(sj_reader *r) {
  uint64_t x = 0; unsigned i;
  if (r->left < 8) croak("SIQS journal: short integer field");
  for (i = 0; i < 8; i++) x |= (uint64_t)r->data[i] << (8U * i);
  r->data += 8; r->left -= 8; return x;
}
/* Callers reserve the complete record once before using these encoders. */
static unsigned char *sj_put_uint(unsigned char *p, uint64_t x, unsigned bytes) {
  unsigned i;
  for (i = 0; i < bytes; i++) *p++ = (unsigned char)(x >> (8U * i));
  return p;
}
static uint64_t sj_get_uint(sj_reader *r, unsigned bytes) {
  uint64_t x = 0; unsigned i;
  if (r->left < bytes) croak("SIQS journal: short large-prime label");
  for (i = 0; i < bytes; i++) x |= (uint64_t)r->data[i] << (8U * i);
  r->data += bytes; r->left -= bytes; return x;
}
static unsigned char *sj_put_varint(unsigned char *p, uint32_t x) {
  while (x >= 128U) {
    *p++ = (unsigned char)((x & 127U) | 128U);
    x >>= 7;
  }
  *p++ = (unsigned char)x;
  return p;
}
static uint32_t sj_get_varint(sj_reader *r) {
  uint32_t x = 0; unsigned shift;
  for (shift = 0; shift <= 28U; shift += 7U) {
    unsigned byte;
    if (r->left == 0) croak("SIQS journal: short ULEB128 value");
    byte = *r->data++; r->left--;
    if (shift == 28U && byte > 15U)
      croak("SIQS journal: ULEB128 overflow");
    x |= (uint32_t)(byte & 127U) << shift;
    if ((byte & 128U) == 0) {
      if (shift != 0 && byte == 0) croak("SIQS journal: noncanonical ULEB128 value");
      return x;
    }
  }
  croak("SIQS journal: invalid ULEB128 value");
  return 0;
}
static void sj_mpz(sj_buffer *b, const mpz_t n) {
  size_t size = mpz_sgn(n) ? (mpz_sizeinbase(n, 2) + 7U) / 8U : 0, written = 0;
  if (mpz_sgn(n) < 0 || size > SJ_MAX_FRAME - 4U)
    croak("SIQS journal: invalid magnitude");
  sj_u32(b, (uint32_t)size); sj_reserve(b, size);
  if (size != 0) mpz_export(b->data + b->size, &written, 1, 1, 1, 0, n);
  if (size != written) croak("SIQS journal: magnitude size mismatch");
  b->size += size;
}
static void sj_get_mpz(sj_reader *r, mpz_t n, size_t maximum) {
  uint32_t size = sj_get32(r);
  if (size > maximum || size > r->left || (size != 0 && r->data[0] == 0))
    croak("SIQS journal: invalid magnitude length or encoding");
  mpz_import(n, size, 1, 1, 1, 0, r->data);
  r->data += size; r->left -= size;
}
static void sj_done(sj_reader *r) {
  if (r->left != 0) croak("SIQS journal: unexpected trailing payload");
}
static void sj_consume(siqs_journal_t *j) {
  j->previous_frame_type = j->frame_type;
  j->previous_frame_run = j->run;
  free(j->frame); j->frame = NULL; j->have_frame = 0;
}
#ifdef DMSIQS
static uint64_t sj_accounting_sum(uint64_t total, uint64_t sample) {
  return total > UINT64_MAX - sample ? UINT64_MAX : total + sample;
}
static void sj_merge_accounting(sj_accounting_totals *total, const sj_accounting *sample) {
  sj_accounting *usage = &total->usage;
  usage->worker_user_us = sj_accounting_sum(usage->worker_user_us, sample->worker_user_us);
  usage->worker_system_us = sj_accounting_sum(usage->worker_system_us, sample->worker_system_us);
  if (sample->flags & SJ_ACCOUNTING_HOST_CPU) {
    total->host_cpu_runs++;
    usage->host_user_us = sj_accounting_sum(usage->host_user_us, sample->host_user_us);
    usage->host_system_us = sj_accounting_sum(usage->host_system_us, sample->host_system_us);
  }
  if (sample->flags & SJ_ACCOUNTING_FINAL) total->final_runs++;
  if (sample->peak_rss_bytes > usage->peak_rss_bytes)
    usage->peak_rss_bytes = sample->peak_rss_bytes;
  usage->jobs = sj_accounting_sum(usage->jobs, sample->jobs);
  usage->timed_jobs = sj_accounting_sum(usage->timed_jobs, sample->timed_jobs);
  usage->checkpointed_jobs = sj_accounting_sum(usage->checkpointed_jobs, sample->checkpointed_jobs);
  usage->flags |= sample->flags;
  total->runs++;
}
static void sj_record_accounting(siqs_journal_t *j, const sj_accounting *sample) {
  /* One process writes each run in sequence. Keep its latest snapshot
   * separate so another snapshot can replace all of its counters. */
  if (j->have_accounting && j->accounting_run != j->run)
    sj_merge_accounting(&j->accounting, &j->latest_accounting);
  j->latest_accounting = *sample;
  j->accounting_run = j->run;
  j->have_accounting = 1;
}
#endif
static void sj_read_accounting(siqs_journal_t *j) {
  sj_reader r = {j->frame, j->frame_size};
  sj_accounting sample;
  if (j->frame_count != 1 || j->frame_size != SJ_ACCOUNTING_BYTES)
    sj_error(j, "invalid accounting snapshot size or count");
  sample.worker_user_us = sj_get64(&r);
  sample.worker_system_us = sj_get64(&r);
  sample.host_user_us = sj_get64(&r);
  sample.host_system_us = sj_get64(&r);
  sample.peak_rss_bytes = sj_get64(&r);
  sample.jobs = sj_get64(&r);
  sample.timed_jobs = sj_get64(&r);
  sample.checkpointed_jobs = sj_get64(&r);
  sample.flags = sj_get32(&r);
  if (sample.flags & ~(uint32_t)(SJ_ACCOUNTING_HOST_CPU | SJ_ACCOUNTING_FINAL))
    sj_error(j, "invalid accounting snapshot flags");
  if (!(sample.flags & SJ_ACCOUNTING_HOST_CPU) &&
      (sample.host_user_us != 0 || sample.host_system_us != 0))
    sj_error(j, "host CPU without accounting snapshot flag");
  if (sample.timed_jobs > sample.jobs ||
      sample.checkpointed_jobs > sample.jobs - sample.timed_jobs)
    sj_error(j, "invalid accounting snapshot job counts");
  if (!j->previous_frame_type || j->previous_frame_type == SJ_JOB_END ||
      (!(sample.flags & SJ_ACCOUNTING_FINAL) &&
       (j->previous_frame_type != SJ_BATCH || j->previous_frame_run != j->run)))
    sj_error(j, "unexpected accounting snapshot position");
#ifdef DMSIQS
  sj_record_accounting(j, &sample);
#endif
}
static int sj_read_frame(siqs_journal_t *j) {
  unsigned char header[SJ_HEADER];
  sj_reader h;
  uint64_t start, sequence, run, utc;
  uint32_t magic, header_crc, crc;
  size_t got; int incomplete = 0;
  if (j->have_frame) return 1;
  if (!j->reading) return 0;
  start = sj_tell(j);
  got = fread(header, 1, SJ_HEADER, j->file);
  incomplete = got != 0;
  if (ferror(j->file)) sj_error(j, "read failed");
  if (got != SJ_HEADER) goto tail;
  h.data = header; h.left = SJ_HEADER;
  magic = sj_get32(&h); j->frame_type = sj_get32(&h);
  sequence = sj_get64(&h); j->frame_size = sj_get32(&h);
  j->frame_count = sj_get32(&h); run = sj_get64(&h);
  utc = sj_get64(&h);
  (void)sj_get64(&h); /* Elapsed time is informational. */
  header_crc = sj_get32(&h); crc = sj_get32(&h);
  if ((sj_crc(UINT32_MAX, header, 48) ^ UINT32_MAX) != header_crc)
    sj_error(j, "frame header checksum mismatch");
  if (magic != SJ_MAGIC || sequence != j->sequence ||
      j->frame_size > SJ_MAX_FRAME || j->frame_type < SJ_INPUT || j->frame_type > SJ_SPLIT)
    sj_error(j, "invalid frame header, version, or sequence");
  j->frame = (unsigned char *)siqs_malloc(j->frame_size ? j->frame_size : 1U);
  got = fread(j->frame, 1, j->frame_size, j->file);
  if (ferror(j->file)) sj_error(j, "read failed");
  if (got != j->frame_size) { free(j->frame); j->frame = NULL; goto tail; }
  if ((sj_crc(sj_crc(UINT32_MAX, header, 52), j->frame, j->frame_size) ^ UINT32_MAX) != crc)
    sj_error(j, "checksum mismatch in a complete frame");
  if ((!j->have_run && run != 0) ||
      (j->have_run && run != j->run && (j->run == UINT64_MAX || run != j->run + 1)))
    sj_error(j, "invalid run counter sequence");
  j->run = run; j->have_run = 1;
  if (j->sequence == UINT64_MAX) sj_error(j, "frame sequence exhausted");
#ifdef DMSIQS
  if (j->frame_type == SJ_BATCH) {
    j->checkpoint_time = utc;
    j->checkpoint_clock = SJ_CHECKPOINT_UTC;
  }
#else
  (void)utc;
#endif
  j->sequence++; j->have_frame = 1; return 1;
tail:
  if (incomplete) fprintf(stderr, "# siqs journal: ignoring incomplete final frame in %s\n", j->path);
  clearerr(j->file); j->reading = 0; j->append_offset = start; j->need_position = 1;
  return 0;
}
static int sj_peek(siqs_journal_t *j) {
  while (sj_read_frame(j)) {
    if (j->frame_type != SJ_ACCOUNTING) return 1;
    sj_read_accounting(j);
    sj_consume(j);
  }
  return 0;
}
static void sj_write(siqs_journal_t *j, uint32_t type, uint32_t count, const sj_buffer *b) {
  sj_buffer header = {NULL, 0, 0}; uint32_t crc;
  uint64_t now, utc, elapsed;
  if (j->reading || j->have_frame) sj_error(j, "attempted append before replay completed");
  if (j->read_only) sj_error(j, "journal is read-only; appending is required");
  if (j->sequence == UINT64_MAX) sj_error(j, "frame sequence exhausted");
  sj_position(j);
  now = sj_clock_us(j, 1);
#ifndef _WIN32
  sj_check_space(j, now, SJ_HEADER + (uint64_t)b->size);
#endif
  if (!j->clock_started) {
    j->mono_start = now; j->last_checkpoint = now; j->clock_started = 1;
  }
  if (!j->writing_run) {
    if (j->have_run && j->run == UINT64_MAX) sj_error(j, "run counter exhausted");
    j->run = j->have_run ? j->run + 1 : 0;
    j->have_run = 1; j->writing_run = 1;
  }
  utc = sj_clock_us(j, 0);
  elapsed = now >= j->mono_start ? now - j->mono_start : 0;
  sj_u32(&header, SJ_MAGIC); sj_u32(&header, type); sj_u64(&header, j->sequence);
  sj_u32(&header, (uint32_t)b->size); sj_u32(&header, count);
  sj_u64(&header, j->run); sj_u64(&header, utc); sj_u64(&header, elapsed);
  sj_u32(&header, sj_crc(UINT32_MAX, header.data, header.size) ^ UINT32_MAX);
  crc = sj_crc(sj_crc(UINT32_MAX, header.data, header.size), b->data, b->size) ^ UINT32_MAX;
  sj_u32(&header, crc);
  if (fwrite(header.data, 1, header.size, j->file) != header.size ||
      fwrite(b->data, 1, b->size, j->file) != b->size || fflush(j->file) != 0) {
    int error = errno;
    if (j->sequence != 0 && (error == ENOSPC
#ifdef EDQUOT
                            || error == EDQUOT
#endif
                            ))
      croak("SIQS journal %s: write or flush failed: %s. Free space and resume with this journal.",
            j->path, strerror(error));
    croak("SIQS journal %s: write or flush failed: %s", j->path, strerror(error));
  }
  free(header.data); j->sequence++;
}
#ifdef DMSIQS
static void sj_write_accounting(siqs_journal_t *j, const sj_accounting *sample) {
  sj_buffer b = {NULL, 0, 0};
  if (j == NULL) return;
  sj_u64(&b, sample->worker_user_us);
  sj_u64(&b, sample->worker_system_us);
  sj_u64(&b, sample->host_user_us);
  sj_u64(&b, sample->host_system_us);
  sj_u64(&b, sample->peak_rss_bytes);
  sj_u64(&b, sample->jobs);
  sj_u64(&b, sample->timed_jobs);
  sj_u64(&b, sample->checkpointed_jobs);
  sj_u32(&b, sample->flags);
  sj_write(j, SJ_ACCOUNTING, 1, &b);
  free(b.data);
  sj_record_accounting(j, sample);
}
static void sj_get_accounting(siqs_journal_t *j, sj_accounting_totals *total) {
  if (j == NULL) {
    memset(total, 0, sizeof(*total));
    return;
  }
  /* A final snapshot can follow RETURN. Preserve the next nonmetadata
   * frame so the caller can still compare and consume JOB_END. */
  (void)sj_peek(j);
  *total = j->accounting;
  if (j->have_accounting) sj_merge_accounting(total, &j->latest_accounting);
  total->journal_runs = j->have_run ? j->run + 1 : 0;
}
#endif
static sj_reader sj_frame_reader(const siqs_journal_t *j) {
  sj_reader r; r.data = j->frame; r.left = j->frame_size; return r;
}

/* The readable prefix summarizes the same identity as the binary stream.
 * Use canonical LF line endings even on Windows (the file is open binary). */
static void sj_expect_text(siqs_journal_t *j, const char *text) {
  while (*text != '\0')
    if (fgetc(j->file) != (unsigned char)*text++)
      sj_error(j, "invalid or incomplete ASCII header");
}
static void sj_read_ascii(siqs_journal_t *j, mpz_srcptr n) {
  sj_buffer digits = {NULL, 0, 0};
  char expected_version[32], stored_version[32];
  mpz_t stored;
  int ch;
  sj_expect_text(j, "MPUSIQJ\nVersion: ");
  snprintf(expected_version, sizeof(expected_version), "%u\n", (unsigned)SJ_VERSION);
  if (fgets(stored_version, sizeof(stored_version), j->file) == NULL ||
      strcmp(stored_version, expected_version) != 0) {
    char message[96];
    snprintf(message, sizeof(message),
             "unsupported journal format version; this release uses version %u",
             (unsigned)SJ_VERSION);
    sj_error(j, message);
  }
  sj_expect_text(j, "Byte-order: little-endian\nN: ");
  while ((ch = fgetc(j->file)) != '\n') {
    unsigned char digit;
    if (ch < '0' || ch > '9') sj_error(j, "invalid or incomplete ASCII input number");
    digit = (unsigned char)ch;
    sj_bytes(&digits, &digit, 1);
  }
  if (digits.size == 0) sj_error(j, "missing ASCII input number");
  sj_bytes(&digits, "", 1);
  mpz_init(stored);
  if (mpz_set_str(stored, (const char *)digits.data, 10) != 0)
    sj_error(j, "invalid ASCII input number");
  free(digits.data);
  if (mpz_sgn(stored) <= 0) sj_error(j, "ASCII input must be positive");
  if (n != NULL && mpz_cmp(stored, n) != 0)
    sj_error(j, "input does not match ASCII journal header");
  mpz_set(j->original, stored);
  mpz_clear(stored);
  /* Optional notes are uninterpreted; only an exact -- line ends the header.
   * Scan without allocating a buffer for comments or long metadata lines. */
  {
    size_t bytes = 0;
    unsigned dashes = 0;
    int matches = 1;
    for (;;) {
      ch = fgetc(j->file);
      if (ch == EOF) sj_error(j, "incomplete ASCII header: missing -- line");
      if (++bytes > SJ_MAX_FRAME) sj_error(j, "ASCII header exceeds size limit");
      if (ch == '\n') {
        if (matches && dashes == 2U) break;
        dashes = 0; matches = 1;
      } else if (matches) {
        if (ch != '-' || dashes == 2U) matches = 0;
        else dashes++;
      }
    }
  }
}

siqs_journal_t *gmp_siqs_journal_open(const char *path, mpz_srcptr n) {
  siqs_journal_t *j; sj_buffer b = {NULL, 0, 0}; unsigned char preamble[16];
  if (path == NULL || *path == 0 || (n != NULL && mpz_sgn(n) <= 0))
    croak("SIQS journal: expected a path and an optional positive input");
  j = (siqs_journal_t *)siqs_calloc(1, sizeof(*j));
  j->factor_row_bits = SJ_LEGACY_FACTOR_ROW_BITS;
  j->path = (char *)siqs_malloc(strlen(path) + 1); strcpy(j->path, path);
  mpz_init(j->original);
  if (n != NULL) mpz_set(j->original, n);
#ifdef _WIN32
  j->file = _fsopen(path, "r+b", _SH_DENYWR);
#else
  j->file = fopen(path, "r+b");
#endif
  if (j->file == NULL && (errno == EACCES || errno == EPERM
#ifdef EROFS
                         || errno == EROFS
#endif
                         )) {
#ifdef _WIN32
    j->file = _fsopen(path, "rb", _SH_DENYWR);
#else
    j->file = fopen(path, "rb");
#endif
    if (j->file != NULL) j->read_only = 1;
  }
  if (j->file != NULL) {
    mpz_t stored; sj_reader r;
    sj_lock(j);
    j->reading = 1;
    sj_read_ascii(j, n);
    if (fread(preamble, 1, 16, j->file) != 16 || memcmp(preamble, sj_preamble, 16) != 0)
      sj_error(j, "invalid or unsupported journal version/header");
    if (!sj_peek(j) || j->frame_type != SJ_INPUT || j->frame_count != 1)
      sj_error(j, "missing input header");
    mpz_init(stored); r = sj_frame_reader(j);
    sj_get_mpz(&r, stored, SJ_MAX_FRAME);
    sj_done(&r);
    if (mpz_cmp(stored, j->original) != 0)
      sj_error(j, "ASCII and binary input headers do not match");
    mpz_clear(stored); sj_consume(j);
  } else {
    int fd;
    if (errno != ENOENT) sj_error(j, "cannot open journal");
    if (n == NULL) sj_error(j, "input omitted and journal does not exist");
#ifdef _WIN32
    fd = _sopen(path, _O_CREAT | _O_EXCL | _O_RDWR | _O_BINARY,
                 _SH_DENYWR, _S_IREAD | _S_IWRITE);
    if (fd < 0) sj_error(j, "cannot exclusively create journal");
    j->file = _fdopen(fd, "w+b");
#else
    fd = open(path, O_CREAT | O_EXCL | O_RDWR, 0644);
    if (fd < 0) sj_error(j, "cannot exclusively create journal");
    j->file = fdopen(fd, "w+b");
#endif
    if (j->file == NULL) sj_error(j, "cannot create journal stream");
    sj_lock(j);
    if (gmp_fprintf(j->file, "MPUSIQJ\nVersion: %u\nByte-order: little-endian\nN: %Zd\n--\n",
                    (unsigned)SJ_VERSION, n) < 0)
      sj_error(j, "cannot write ASCII header");
    if (fwrite(sj_preamble, 1, 16, j->file) != 16) sj_error(j, "cannot write file header");
    sj_mpz(&b, n);
    sj_write(j, SJ_INPUT, 1, &b); free(b.data);
  }
  return j;
}
void gmp_siqs_journal_input(const siqs_journal_t *j, mpz_t n) {
  mpz_set(n, j->original);
}
void gmp_siqs_journal_close(siqs_journal_t *j) {
  if (j == NULL) return;
  if (j->batch.size != 0) sj_error(j, "unflushed relation batch at close");
  if (sj_peek(j)) sj_error(j, "unconsumed calls remain in journal");
  if (fclose(j->file) != 0) sj_error(j, "close failed");
  mpz_clear(j->original); free(j->path); free(j->batch.data); free(j);
}

/* Fields are encoded individually: never write C structs, pointers, padding,
 * native mpz limbs, or native integer byte order. Floating fields use binary64. */
#define SJ_PARAMETER_U(X) \
 X(bits, uint32_t) X(policy_first_bits, uint32_t) X(policy_last_bits, uint32_t) \
 X(max_large_primes, uint32_t) X(fb_size, uint32_t) X(half_interval, uint32_t) \
 X(q_count, uint32_t) X(poly_d, uint32_t) X(target_relations, uint32_t) \
 X(sieve_start, uint32_t) X(sieve_free_units, uint32_t) \
 X(sieve_start_prime_floor, uint32_t) X(fb_floor, uint32_t) \
 X(relation_extra, uint32_t) X(multiplier_refine_divisor, uint32_t) \
 X(fixed_half_interval, uint32_t) \
 X(sieve_initial, uint8_t) X(stage1_bias, uint8_t) \
 X(sieve_raw_scores, uint8_t) X(sieve_saturating, uint8_t) \
 X(sieve_score_bound, uint16_t) X(large_prime_bound, uint64_t) \
 X(smooth_bound, uint64_t) X(tlp_cutoff, uint32_t)
#define SJ_PARAMETER_D(X) \
 X(lp_multiplier) X(residual_multiplier) X(sieve_start_index_exponent) \
 X(fb_coefficient) X(interval_scale) X(sieve_hit_exponent) \
 X(sieve_hit_bound_nominal) X(sieve_hit_residual_multiplier) X(sieve_hit_bound) X(log_scale) X(tlp_smooth_bound)
#define SJ_COUNTERS(X) \
 X(total_candidates) X(split_attempts) X(split_square) X(split_siqs) \
 X(split_squfof) X(split_ecm) X(split_fail) X(split_rejected) \
 X(tlp_candidates) X(tlp_batches) X(tlp_gcd_one) X(tlp_gcd_proper) X(tlp_gcd_whole) \
 X(tlp_completed) X(tlp_rejected)
#define SJ_COUNT_COUNTER(field) + 1
enum { SJ_COUNTER_COUNT = 0 SJ_COUNTERS(SJ_COUNT_COUNTER) };
#undef SJ_COUNT_COUNTER
static const char sj_tlp_policy_tag[] = ";tlp-policy-v1:r1:g1:e0:b0000000000000000";

static void sj_check_binary64(void) {
  if (sizeof(double) != sizeof(uint64_t) || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024)
    croak("SIQS journal: binary64 doubles required by this journal format");
}

static void sj_context(siqs_ctx_t *ctx, sj_buffer *b) {
  uint32_t i; size_t name = strlen(ctx->params.policy_name);
  size_t tag_size = ctx->tlp_policy != NULL ? sizeof(sj_tlp_policy_tag) - 1U : 0;
  sj_check_binary64();
  sj_mpz(b, ctx->n); sj_u64(b, ctx->multiplier);
  sj_u32(b, ctx->journal->factor_row_bits); sj_u32(b, (uint32_t)(name + tag_size));
  sj_bytes(b, ctx->params.policy_name, name);
  if (tag_size != 0) sj_bytes(b, sj_tlp_policy_tag, tag_size);
#define SJ_PUT_U(field, type) sj_u64(b, (uint64_t)ctx->params.field);
  SJ_PARAMETER_U(SJ_PUT_U)
#undef SJ_PUT_U
#define SJ_PUT_D(field) { uint64_t word; memcpy(&word, &ctx->params.field, 8); sj_u64(b, word); }
  SJ_PARAMETER_D(SJ_PUT_D)
#undef SJ_PUT_D
  sj_u32(b, ctx->params.fb_size);
  for (i = 0; i < ctx->params.fb_size; i++) {
    sj_u32(b, ctx->fb[i].p); sj_u32(b, ctx->fb[i].sqrt_kn);
    sj_u32(b, ctx->fb[i].logp);
  }
  /* Collection-start checkpoints must remain explicit if seeding changes.
   * Replay restores them before regenerating the first A selection. */
  sj_u64(b, ctx->la_rng.state); sj_u64(b, ctx->cofactor_rng.state);
  sj_u64(b, ctx->poly_rng.state);
}
static void sj_flush_checkpoint(siqs_ctx_t *ctx, int force) {
  siqs_journal_t *j = ctx->journal; sj_buffer b = {NULL, 0, 0};
  if (j == NULL || j->replaying) return;
  if (j->batch.size == 0 && !force) {
#ifdef DMSIQS
    if (ctx->distributed == NULL ||
        (*ctx->journal_poly_count == j->saved_polynomials &&
         ctx->matrix_next_target == j->saved_target)) return;
#else
    return;
#endif
  }
  /* The coordinator owns this accepted graph. Residual jobs have private
   * state and need not finish to checkpoint it. Unpublished work is omitted
   * and abandoned on restart, as are unfinished sieve worker buffers. */
  sj_u64(&b, j->families); sj_u64(&b, *ctx->journal_poly_count);
#define SJ_PUT_COUNTER(field) sj_u64(&b, ctx->field);
  SJ_COUNTERS(SJ_PUT_COUNTER)
#undef SJ_PUT_COUNTER
  sj_u64(&b, ctx->la_rng.state); sj_u64(&b, ctx->cofactor_rng.state);
  sj_u64(&b, ctx->poly_rng.state);
  sj_u64(&b, ctx->full_count);
  sj_u64(&b, ctx->params.max_large_primes == 3
              ? (uint64_t)ctx->raw_count + ctx->one_lp.count
              : (uint64_t)siqs_partial_count(ctx));
  sj_u64(&b, ctx->matrix_next_target);
  sj_u64(&b, siqs_relation_count(ctx));
  {
    unsigned i;
    for (i = 0; i < 8; i++) sj_u64(&b, ctx->journal_cycles[i]);
  }
  sj_bytes(&b, j->batch.data, j->batch.size);
  sj_write(j, SJ_BATCH, j->events, &b); free(b.data);
  j->batch.size = 0; j->events = 0;
  if (ctx->params.max_large_primes == 3)
    j->last_checkpoint = sj_clock_us(j, 1);
#ifdef DMSIQS
  j->saved_polynomials = *ctx->journal_poly_count;
  j->saved_target = ctx->matrix_next_target;
  j->checkpoint_time = ctx->params.max_large_primes == 3
                     ? j->last_checkpoint : sj_clock_us(j, 1);
  j->checkpoint_clock = SJ_CHECKPOINT_MONOTONIC;
  if (ctx->distributed != NULL) ds_host_checkpoint(ctx);
#endif
}

static void sj_flush(siqs_ctx_t *ctx) {
  sj_flush_checkpoint(ctx, 0);
}

#ifdef DMSIQS
/* Report the age of a committed batch, independently of the flush timer. */
static int sj_checkpoint_age(siqs_journal_t *j, uint64_t *age_us) {
  uint64_t now;
  if (j == NULL || j->checkpoint_clock == SJ_CHECKPOINT_NONE) return 0;
  now = sj_clock_us(j, j->checkpoint_clock == SJ_CHECKPOINT_MONOTONIC);
  *age_us = now >= j->checkpoint_time ? now - j->checkpoint_time : 0;
  return 1;
}

static void sj_write_collection(siqs_ctx_t *ctx, uint64_t startup_us,
                                uint64_t collection_us, uint64_t waiting_us,
                                uint64_t drain_us) {
  siqs_journal_t *j = ctx->journal;
  sj_buffer b = {NULL, 0, 0};
  if (j == NULL) return;
  sj_flush(ctx);
  sj_u64(&b, startup_us);
  sj_u64(&b, collection_us);
  sj_u64(&b, waiting_us);
  sj_u64(&b, drain_us);
  sj_write(j, SJ_COLLECTION, 1, &b);
  free(b.data);
}
#endif
/* TLP rows arrive in FB/LP batches. Checkpoint between publications using
 * a 4 MiB byte budget and a 20-second time target for sparse output.
 * Ordinary collection keeps its original byte and event limits. */
static int sj_batch_due(siqs_ctx_t *ctx) {
  siqs_journal_t *j = ctx->journal;
  if (ctx->params.max_large_primes != 3)
    return j->batch.size >= SIQS_JOURNAL_BATCH_BYTES || j->events >= 256U;
  if (j->batch.size >= SJ_TLP_BATCH_BYTES) return 1;
  return j->batch.size != 0 && j->clock_started &&
      sj_clock_us(j, 1) - j->last_checkpoint >= UINT64_C(20000000);
}
static void sj_maybe_flush(siqs_ctx_t *ctx) {
  siqs_journal_t *j = ctx->journal;
#ifdef DMSIQS
  if (j->defer_flush) return;
#endif
  if (ctx->tlp != NULL && ctx->tlp->flushing) return;
  if (!j->replaying && sj_batch_due(ctx))
    sj_flush(ctx);
}
static void siqs_journal_full(siqs_ctx_t *ctx, uint32_t length) {
  unsigned bin;
  if (ctx->journal == NULL) return;
  if (length == 0) sj_error(ctx->journal, "zero cycle length");
  bin = length >= 8 ? 7U : length - 1U;
  if (ctx->journal_cycles[bin] == UINT64_MAX)
    sj_error(ctx->journal, "invalid or exhausted cycle-length counter");
  ctx->journal_cycles[bin]++;
}
static void siqs_journal_family(siqs_ctx_t *ctx, const siqs_poly_t *poly) {
  siqs_journal_t *j = ctx->journal; uint32_t i;
  unsigned char event[2] = { SJ_FAMILY, (unsigned char)poly->q_count };
  if (j->replaying) return;
  if (j->families == UINT64_MAX) sj_error(j, "family counter exhausted");
  sj_bytes(&j->batch, event, sizeof(event));
  for (i = 0; i < poly->q_count; i++) sj_u32(&j->batch, poly->a_index[i]);
  j->families++; j->events++;
  if (sj_batch_due(ctx)) sj_flush(ctx);
}
static void siqs_journal_relation(siqs_ctx_t *ctx, const siqs_raw_relation_t *r) {
  siqs_journal_t *j = ctx->journal;
  sj_buffer *b = &j->batch;
  uint32_t i, previous = 0;
  unsigned labels = r->lp3 > 1 ? 3U : r->lp2 == 1 ? 0U : r->lp1 == 1 ? 1U : 2U;
  size_t size, written = 0, fixed;
  unsigned char *p;
  if (j->replaying) return;
  if (r->lp3 == 0 || r->lp1 == 0 || r->lp1 > r->lp2 ||
      r->lp2 > ctx->params.large_prime_bound ||
      (labels == 3U && (r->lp1 <= 1 || r->lp3 < r->lp2 ||
                       r->lp3 > ctx->params.large_prime_bound)))
    sj_error(j, "invalid large-prime labels");
  size = mpz_sgn(r->y) ? (mpz_sizeinbase(r->y, 2) + 7U) / 8U : 0;
  if (mpz_sgn(r->y) < 0 || size > SJ_MAX_FRAME - 26U)
    sj_error(j, "invalid relation magnitude");
  fixed = 10U + labels * j->lp_bytes + size;
  /* The row delta plus its flag takes at most four ULEB128 bytes and an
   * explicit exponent takes at most two. No per-factor reserves. */
  if (r->nfactors > (SJ_MAX_FRAME - fixed) / 6U)
    sj_error(j, "factor vector exceeds frame size limit");
  sj_reserve(b, fixed + 6U * r->nfactors);
  p = b->data + b->size;
  *p++ = SJ_RELATION; *p++ = (unsigned char)labels;
  if (labels >= 2U) p = sj_put_uint(p, r->lp1, j->lp_bytes);
  if (labels != 0) p = sj_put_uint(p, r->lp2, j->lp_bytes);
  if (labels == 3U) p = sj_put_uint(p, r->lp3, j->lp_bytes);
  p = sj_put_uint(p, (uint32_t)size, 4);
  if (size != 0) mpz_export(p, &written, 1, 1, 1, 0, r->y);
  if (written != size) sj_error(j, "magnitude size mismatch");
  p += size;
  p = sj_put_uint(p, r->nfactors, 4);
  for (i = 0; i < r->nfactors; i++) {
    uint32_t row = siqs_raw_factor_row(r, i);
    uint32_t exponent = siqs_raw_factor_exponent(r, i);
    (void)siqs_pack_raw_factor(row, exponent);
    if (exponent == 0 || (i != 0 && row <= previous))
      sj_error(j, "invalid factor vector");
    p = sj_put_varint(p, ((row - previous) << 1) | (exponent != 1U));
    if (exponent != 1U) p = sj_put_varint(p, exponent);
    previous = row;
  }
  b->size = (size_t)(p - b->data);
  j->events++;
}

static void sj_partition(sj_buffer *b, const mpz_t n, mpz_t *values, uint32_t count) {
  uint32_t i; sj_mpz(b, n); sj_u32(b, count);
  for (i = 0; i < count; i++) sj_mpz(b, values[i]);
}
static mpz_t *sj_get_partition(siqs_journal_t *j, sj_reader *r, const mpz_t expected,
                              uint32_t *count) {
  mpz_t n, product; mpz_t *values; uint32_t i;
  mpz_init(n); mpz_init_set_ui(product, 1);
  sj_get_mpz(r, n, SJ_MAX_FRAME);
  if (mpz_cmp(n, expected) != 0) sj_error(j, "cofactor call or attempt does not match");
  *count = sj_get32(r);
  /* Every factor is >1 except the permitted partition [1] of input 1. */
  if (*count == 0 || *count > mpz_sizeinbase(expected, 2) || *count > r->left / 5U)
    sj_error(j, "invalid partition count");
  values = (mpz_t *)siqs_malloc(siqs_array_size(*count, sizeof(mpz_t)));
  for (i = 0; i < *count; i++) {
    mpz_init(values[i]); sj_get_mpz(r, values[i], (mpz_sizeinbase(expected, 2) + 7U) / 8U);
    if (mpz_cmp_ui(values[i], 1) < 0 || (mpz_cmp_ui(values[i], 1) == 0 && mpz_cmp_ui(expected, 1) != 0))
      sj_error(j, "invalid partition factor");
    mpz_mul(product, product, values[i]);
    if (mpz_cmp(product, expected) > 0) sj_error(j, "partition product exceeds input");
  }
  if (mpz_cmp(product, expected) != 0) sj_error(j, "partition product mismatch");
  mpz_clear(n); mpz_clear(product); return values;
}
#ifdef DMSIQS
/* Save the split while the attempt can still receive drain checkpoints. */
static void sj_write_split(siqs_ctx_t *ctx) {
  siqs_journal_t *j = ctx->journal;
  sj_buffer b = {NULL, 0, 0};
  if (j == NULL) return;
  sj_partition(&b, ctx->original_n, ctx->result->values, ctx->result->count);
  sj_write(j, SJ_SPLIT, 1, &b);
  free(b.data);
}
#endif
static void sj_apply_attempt_partition(siqs_ctx_t *ctx, int saved_split) {
  siqs_journal_t *j = ctx->journal; sj_reader r = sj_frame_reader(j);
  int split = j->frame_type == SJ_SPLIT;
  uint32_t found = split ? 1U : sj_get32(&r), count;
  mpz_t *values = sj_get_partition(j, &r, ctx->original_n, &count);
  if (found > 1 || j->frame_count != 1 || (split && (saved_split || count < 2)))
    sj_error(j, "invalid attempt status");
  sj_done(&r);
  if (saved_split) {
    uint32_t i;
    /* A worker can report a further divisor while draining. The existing
     * factor slots retain their order as the partition is refined. */
    if (!found || count < ctx->result->count)
      sj_error(j, "attempt end differs from saved split");
    for (i = 0; i < ctx->result->count; i++)
      if (!mpz_divisible_p(ctx->result->values[i], values[i]))
        sj_error(j, "attempt end does not refine saved split");
  }
  /* Preserve the recorded partition order as well as its product. The front
   * end's pending-cofactor stack must make the same subsequent calls. */
  gmp_siqs_free(ctx->result->values, ctx->result->count);
  free(ctx->result->primality);
  ctx->result->values = values;
  ctx->result->count = ctx->result->alloc = count;
  ctx->result->primality = (uint8_t *)siqs_calloc(count, sizeof(uint8_t));
  ctx->factor_found = (int)found; sj_consume(j);
}
static void sj_replay_batch(siqs_ctx_t *ctx, siqs_poly_t *poly, uint64_t *families,
                             uint64_t *polynomials) {
  siqs_journal_t *j = ctx->journal; sj_reader r = sj_frame_reader(j);
  uint32_t saved_exp_max = UINT32_MAX >> j->factor_row_bits;
  uint64_t expected_families = sj_get64(&r), polys = sj_get64(&r);
  uint32_t event;
  mpz_t y;
  /* Counter snapshots precede events, but are applied after graph replay. */
  uint64_t counters[SJ_COUNTER_COUNT], la, cof, poly_rng, full, partials, target, useful, cycles[8];
  unsigned k = 0;
#define SJ_GET_COUNTER(field) counters[k++] = sj_get64(&r);
  SJ_COUNTERS(SJ_GET_COUNTER)
#undef SJ_GET_COUNTER
  la = sj_get64(&r); cof = sj_get64(&r); poly_rng = sj_get64(&r);
  if (la == 0 || cof == 0 || poly_rng == 0) sj_error(j, "invalid zero RNG state");
  full = sj_get64(&r); partials = sj_get64(&r); target = sj_get64(&r);
  useful = sj_get64(&r);
  for (k = 0; k < 8; k++) cycles[k] = sj_get64(&r);
  mpz_init(y);
  if (polys < *polynomials || polys > siqs_polynomial_limit(&ctx->params) ||
      j->frame_count > r.left / 2U)
    sj_error(j, "invalid progress or event count");
  for (event = 0; event < j->frame_count; event++) {
    unsigned kind = (unsigned)sj_get_uint(&r, 1);
    unsigned info = (unsigned)sj_get_uint(&r, 1);
    uint32_t i;
    if (kind == SJ_FAMILY) {
      uint32_t q = info;
      if (q != poly->q_count || q > r.left / 4U) sj_error(j, "invalid family factor count");
      /* Advance the chooser itself, without B/roots, sieving, or factoring.
       * This restores its cursor/RNG and A history, including q=1/2 cases. */
      for (i = 0; i < q; i++)
        if (poly->a_index[i] < ctx->params.fb_size) ctx->fb_in_a[poly->a_index[i]] = 0;
      if (!siqs_choose_A(ctx, poly)) sj_error(j, "recorded A sequence cannot be regenerated");
      for (i = 0; i < q; i++)
        if (sj_get32(&r) != poly->a_index[i]) sj_error(j, "A chooser differs from recorded sequence");
      if (j->families == UINT64_MAX) sj_error(j, "family counter exhausted");
      j->families++;
    } else if (kind == SJ_RELATION) {
      unsigned labels = info;
      uint64_t lp1, lp2, lp3;
      uint32_t count; siqs_factor_t *factors; siqs_raw_relation_t *raw;
      if (labels > 3U) sj_error(j, "invalid or unsupported large-prime count");
      if (labels > ctx->params.max_large_primes)
        sj_error(j, "relation exceeds the context's large-prime count");
      lp1 = labels >= 2U ? sj_get_uint(&r, j->lp_bytes) : 1;
      lp2 = labels != 0 ? sj_get_uint(&r, j->lp_bytes) : 1;
      lp3 = labels == 3U ? sj_get_uint(&r, j->lp_bytes) : 1;
      sj_get_mpz(&r, y, (mpz_sizeinbase(ctx->n, 2) + 7U) / 8U);
      if (mpz_cmp(y, ctx->n) >= 0 || lp1 > lp2 || lp2 > ctx->params.large_prime_bound ||
          (labels == 1U && lp2 <= 1) || (labels >= 2U && lp1 <= 1) ||
          (labels == 3U && (lp3 < lp2 || lp3 > ctx->params.large_prime_bound)))
        sj_error(j, "invalid relation magnitude or large-prime labels");
      count = sj_get32(&r);
      if (count > ctx->params.fb_size + 1U || count > r.left)
        sj_error(j, "invalid factor count");
      factors = (siqs_factor_t *)siqs_malloc(siqs_array_size(count ? count : 1U, sizeof(*factors)));
      for (i = 0; i < count; i++) {
        uint32_t code = sj_get_varint(&r), delta = code >> 1;
        uint32_t previous = i == 0 ? 0 : factors[i-1].row;
        uint32_t exponent = (code & 1U) ? sj_get_varint(&r) : 1;
        if (delta > ctx->params.fb_size - previous || (i != 0 && delta == 0) ||
            exponent == 0 || exponent > saved_exp_max ||
            ((code & 1U) != 0 && exponent == 1))
          sj_error(j, "invalid factor vector");
        if (exponent > SIQS_PACKED_FACTOR_EXP_MAX)
          sj_error(j, "saved factor exponent exceeds this build's packed storage limit");
        factors[i].row = previous + delta;
        factors[i].exponent = exponent;
      }
      raw = siqs_raw_relation_new3(ctx, y, factors, count, lp1, lp2, lp3);
      free(factors); siqs_accept_raw_relation(ctx, raw);
    } else sj_error(j, "unknown relation-batch event");
  }
  mpz_clear(y); sj_done(&r);
  if (partials != (ctx->params.max_large_primes == 3
                    ? (uint64_t)ctx->raw_count + ctx->one_lp.count
                    : (uint64_t)siqs_partial_count(ctx)) ||
      target > UINT32_MAX ||
      (ctx->lp_combiner == NULL && memcmp(cycles, ctx->journal_cycles, sizeof(cycles)) != 0))
    sj_error(j, "graph statistics do not match replayed relations");
  /* Version 2 stores retained originals separately from useful LP-free
   * combinations. Older ordinary-mode writers used a materialized graph,
   * so their stored and useful counts coincide. */
  if (full != ctx->full_count &&
      !(ctx->lp_combiner != NULL && ctx->params.max_large_primes != 3 && full == useful))
    sj_error(j, "stored relation count does not match replayed relations");
  if (useful != siqs_relation_count(ctx)) {
    /* The old collector discards a cycle when an LP inverse fails. The LP
     * kernel retains it and can discover the same proper divisor earlier.
     * Permit that difference only after verifying an actual split. */
    if (ctx->lp_combiner == NULL || !ctx->factor_found ||
        ctx->result->count < 2U || useful > siqs_relation_count(ctx))
      sj_error(j, "graph statistics do not match replayed relations");
    siqs_verify_partition(ctx->original_n, ctx->result);
  }
  if (ctx->lp_combiner != NULL) {
    /* Old graph and LP elimination choose different valid kernel bases.
     * Keep the producer's diagnostic histogram when replaying either, but
     * still check the producer's bins against its completed count. */
    uint64_t total = 0;
    for (k = 0; k < 8; ++k) {
      if (cycles[k] > UINT64_MAX - total) sj_error(j, "cycle counter overflow");
      total += cycles[k];
    }
    if (total != useful) sj_error(j, "cycle histogram does not match relation count");
    memcpy(ctx->journal_cycles, cycles, sizeof(cycles));
  }
#ifdef DMSIQS
  /* A distributed retry target is relative to the last solved matrix.
   * Restore that frontier even if all workers are gone at restart. */
  if (ctx->distributed != NULL && target != ctx->matrix_next_target &&
      target <= ctx->matrix_target_limit && target >= ctx->matrix_retry_batch)
    ctx->matrix_last_count = (uint32_t)target - ctx->matrix_retry_batch;
  j->saved_polynomials = polys;
  j->saved_target = (uint32_t)target;
#endif
  ctx->matrix_next_target = (uint32_t)target;
  if (j->families != expected_families) sj_error(j, "family progress does not match events");
  *families = j->families; *polynomials = polys; k = 0;
#define SJ_SET_COUNTER(field) ctx->field = counters[k++];
  SJ_COUNTERS(SJ_SET_COUNTER)
#undef SJ_SET_COUNTER
  ctx->la_rng.state = la; ctx->cofactor_rng.state = cof;
  ctx->poly_rng.state = poly_rng; sj_consume(j);
}
static void sj_write_solve(siqs_journal_t *j, const siqs_solve_report_t *report) {
  sj_buffer b = {NULL, 0, 0};
  sj_u64(&b, report->rows);
  sj_u64(&b, report->columns);
  sj_u64(&b, report->nonzeros);
  sj_u64(&b, report->matrix_us);
  sj_u64(&b, report->solver_us);
  sj_u64(&b, report->dependency_us);
  sj_u64(&b, report->iterations);
  sj_u32(&b, report->method);
  sj_u32(&b, report->threads);
  sj_u32(&b, report->attempts);
  sj_u32(&b, report->dependencies_returned);
  sj_u32(&b, report->dependencies_tested);
  sj_u32(&b, report->factor_found);
  sj_write(j, SJ_SOLVE, 1, &b);
  free(b.data);
}

static void sj_read_solve(siqs_journal_t *j) {
  sj_reader r = sj_frame_reader(j);
  uint32_t method, threads, attempts, returned, tested, found;
  if (j->frame_count != 1 || r.left != SJ_SOLVE_BYTES)
    sj_error(j, "invalid solve summary size or count");
  r.data += 7U * 8U;
  r.left -= 7U * 8U;
  method = sj_get32(&r);
  threads = sj_get32(&r);
  attempts = sj_get32(&r);
  returned = sj_get32(&r);
  tested = sj_get32(&r);
  found = sj_get32(&r);
  if (method < SIQS_SOLVE_DENSE || method > SIQS_SOLVE_LANCZOS_WIDE ||
      threads == 0 || (method == SIQS_SOLVE_DENSE ? attempts != 0 : attempts == 0) ||
      returned > 64 || tested > returned || found > 1)
    sj_error(j, "invalid solve summary fields");
  sj_consume(j);
}

static void sj_restore_factor_base(siqs_ctx_t *ctx, sj_reader *r) {
  siqs_journal_t *j = ctx->journal;
  uint32_t i, previous = 0, previous_weight = 0;
  uint32_t count = sj_get32(r);
  PR32_ITER(iter);

  if (count != ctx->params.fb_size || r->left != (size_t)count * 12U + 24U)
    sj_error(j, "invalid saved factor-base length");
  ctx->fb = siqs_calloc(count, sizeof(*ctx->fb));
  for (i = 0; i < count; i++) {
    uint32_t prime = sj_get32(r), root = sj_get32(r), weight = sj_get32(r);
    uint32_t prime_check;
    if (prime <= previous || prime >= UINT32_C(0x80000000) ||
        (i == 0 && prime != 2) || root >= prime ||
        weight == 0 || weight < previous_weight || weight >= SIQS_SIEVE_SCORE_TOP ||
        (uint64_t)root * root % prime != mpz_fdiv_ui(ctx->kn, prime))
      sj_error(j, "invalid saved factor-base entry");
    /* The residual splitter assumes all eligible primes through pmax are
     * represented. The first row is 2, so every skipped prime is odd. */
    while ((prime_check = pr32_iter_next(&iter)) != 0 && prime_check < prime) {
      uint32_t residue = (uint32_t)mpz_fdiv_ui(ctx->kn, prime_check);
      if (siqs_jacobi_reduced_odd_u32(residue, prime_check) >= 0)
        sj_error(j, "saved factor base omits an eligible prime");
    }
    if (prime_check != prime)
      sj_error(j, "invalid saved factor-base prime");
    ctx->fb[i].p = previous = prime;
    ctx->fb[i].sqrt_kn = root;
    ctx->fb[i].logp = (uint8_t)weight;
    previous_weight = weight;
  }
  pr32_iter_destroy(&iter);
  ctx->largest_fb_prime = previous;
  if (ctx->params.large_prime_bound < previous)
    sj_error(j, "saved large-prime bound is below the factor base");
}

/* Restore resolved geometry before the allocation of polynomial, sieve and
 * collector state. Leave the frame pending for sj_attach and RNG replay. */
static void sj_restore_context(siqs_ctx_t *ctx, int lp_mode) {
  siqs_journal_t *j = ctx->journal;
  siqs_parameters_t *p = &ctx->params;
  uint32_t bits = (uint32_t)mpz_sizeinbase(ctx->n, 2);
  uint32_t factor_row_bits;
  size_t i, name_length;
  const unsigned char *name;
  uint64_t multiplier;
  sj_reader r = sj_frame_reader(j);
  mpz_t saved_n;
  int same_n;

  if (j->frame_count != 1)
    sj_error(j, "invalid saved context count");
  sj_check_binary64();
  mpz_init(saved_n);
  sj_get_mpz(&r, saved_n, (bits + 7U) / 8U);
  same_n = mpz_cmp(saved_n, ctx->n) == 0;
  mpz_clear(saved_n);
  if (!same_n)
    sj_error(j, "saved context cofactor differs from the current attempt");
  multiplier = sj_get64(&r);
  if (multiplier == 0 || multiplier > 4095U || !siqs_squarefree_small((uint32_t)multiplier))
    sj_error(j, "invalid saved multiplier");
  ctx->multiplier = (unsigned long)multiplier;
  mpz_mul_ui(ctx->kn, ctx->n, ctx->multiplier);
  factor_row_bits = sj_get32(&r);
  if (factor_row_bits < SJ_LEGACY_FACTOR_ROW_BITS || factor_row_bits > SJ_MAX_FACTOR_ROW_BITS)
    sj_error(j, "invalid saved packed-factor row width");
  if (factor_row_bits > SIQS_PACKED_FACTOR_ROW_BITS)
    croak("SIQS journal %s: this build cannot resume %u-bit packed factor rows (supports up to %u bits)",
          j->path, factor_row_bits, SIQS_PACKED_FACTOR_ROW_BITS);
  j->factor_row_bits = factor_row_bits;
  name_length = sj_get32(&r);
  if (name_length == 0 || name_length > r.left)
    sj_error(j, "invalid saved policy name length");
  name = r.data;
  r.data += name_length;
  r.left -= name_length;

#define SJ_GET_U(field, type) do { \
    uint64_t word = sj_get64(&r); \
    p->field = (type)word; \
    if ((uint64_t)p->field != word) sj_error(j, "invalid saved " #field); \
  } while (0);
  SJ_PARAMETER_U(SJ_GET_U)
#undef SJ_GET_U
#define SJ_GET_D(field) do { \
    uint64_t word = sj_get64(&r); \
    memcpy(&p->field, &word, sizeof(word)); \
    if (!isfinite(p->field)) sj_error(j, "invalid saved " #field); \
  } while (0);
  SJ_PARAMETER_D(SJ_GET_D)
#undef SJ_GET_D

  if (p->bits != bits || p->policy_first_bits > bits || p->policy_last_bits < bits ||
      p->max_large_primes < 1 || p->max_large_primes > 3 ||
      (bits > MPU_SIQS_MAX_2LP_BITS && p->max_large_primes != 3) ||
      p->q_count == 0 || p->q_count > SIQS_MAX_A_PRIMES ||
      p->fb_size <= p->q_count || p->fb_size >= (1U << factor_row_bits) ||
      p->poly_d != (mpz_fdiv_ui(ctx->kn, 8) == 1 ? 2U : 1U) ||
      p->half_interval < SIQS_SIEVE_ALIGN || p->half_interval > SIQS_HALF_INTERVAL_MAX ||
      (p->half_interval & (SIQS_SIEVE_ALIGN - 1U)) != 0 ||
      p->target_relations != (uint64_t)p->fb_size + 1U + p->relation_extra ||
      p->target_relations > (p->max_large_primes == 3 ? UINT32_MAX - 1024U :
                             p->fb_size + 1U + SIQS_MAX_EXTRA_RELS) ||
      p->large_prime_bound > SIQS_LP_MAX || p->smooth_bound == 0)
    sj_error(j, "invalid saved SIQS parameters");
  if (p->sieve_start == 0 || p->sieve_start >= p->fb_size ||
      p->sieve_start > SIQS_POSTFILTER_MAX_SMALL ||
      p->sieve_free_units >= SIQS_SIEVE_SCORE_TOP || p->sieve_initial >= SIQS_SIEVE_SCORE_TOP ||
      p->sieve_raw_scores > 1 || p->sieve_saturating > p->sieve_raw_scores ||
      (!p->sieve_raw_scores && (uint32_t)p->sieve_initial + p->stage1_bias > SIQS_SIEVE_SCORE_MAX) ||
      p->sieve_score_bound > SIQS_SIEVE_SCORE_MAX + 1U || p->log_scale <= 0.0 ||
      p->sieve_hit_bound_nominal <= 0.0 || p->sieve_hit_bound < p->sieve_hit_bound_nominal)
    sj_error(j, "invalid saved sieve parameters");

  if (lp_mode == SIQS_OPTION_2LP && p->max_large_primes > 2)
    sj_error(j, "saved large-prime mode conflicts with --2lp");
  if (lp_mode == SIQS_OPTION_3LP && p->max_large_primes != 3 && siqs_tlp_policy_band(bits) != NULL)
    sj_error(j, "saved large-prime mode conflicts with --3lp");

  if (p->max_large_primes == 3) {
    const size_t tag_length = sizeof(sj_tlp_policy_tag) - 1U;
    if (name_length <= tag_length ||
        memcmp(name + name_length - tag_length, sj_tlp_policy_tag, tag_length) != 0)
      sj_error(j, "unsupported saved 3LP cofactor policy");
    name_length -= tag_length;
  }
  for (i = 0; i < name_length; i++)
    if (name[i] < 0x20U || name[i] > 0x7eU)
      sj_error(j, "invalid saved policy name");
  ctx->saved_policy_name = siqs_malloc(name_length + 1U);
  memcpy(ctx->saved_policy_name, name, name_length);
  ctx->saved_policy_name[name_length] = '\0';
  p->policy_name = ctx->saved_policy_name;
  p->fb_scale = p->lp_scale = p->r2_scale = 1.0;
  ctx->active_sieve_initial = p->sieve_initial;

  sj_restore_factor_base(ctx, &r);
  if (p->max_large_primes == 3) {
    double upper = p->tlp_smooth_bound;
    if (p->tlp_cutoff <= ctx->largest_fb_prime)
      sj_error(j, "saved 3LP prime cutoff is below or at the factor base");
    siqs_tlp_set_upper(ctx);
    if (p->tlp_smooth_bound != upper)
      sj_error(j, "invalid saved 3LP bounds");
    siqs_tlp_policy_init(ctx);
  } else if (p->tlp_cutoff != 0 || p->tlp_smooth_bound != 0.0) {
    sj_error(j, "saved 3LP bounds outside 3LP mode");
  }
}

/* Return 1 only for a previously completed attempt; otherwise EOF has been
 * reached and the caller can continue collection and append new frames. */
static int sj_attach(siqs_ctx_t *ctx, siqs_poly_t *poly, uint64_t *families,
                      uint64_t *polynomials) {
  siqs_journal_t *j = ctx->journal; sj_buffer b = {NULL, 0, 0};
  int ended = 0, saved_split = 0, existing, have_context; uint64_t relations_before;
  if (j == NULL) return 0;
  j->lp_bytes = 1;
  {
    uint64_t bound = ctx->params.large_prime_bound;
    while ((bound >>= 8) != 0) j->lp_bytes++;
  }
  existing = j->reading;
  ctx->journal_poly_count = polynomials; j->families = 0;
#ifdef DMSIQS
  j->saved_polynomials = *polynomials;
  j->saved_target = ctx->matrix_next_target;
#endif
  have_context = sj_peek(j);
  if (!have_context) {
    j->factor_row_bits = ctx->params.fb_size < (1U << SJ_LEGACY_FACTOR_ROW_BITS)
                       ? SJ_LEGACY_FACTOR_ROW_BITS : SIQS_PACKED_FACTOR_ROW_BITS;
  }
  sj_context(ctx, &b);
  if (have_context) {
    sj_reader rng;
    if (j->frame_type != SJ_CONTEXT || j->frame_count != 1 ||
        b.size != j->frame_size || memcmp(b.data, j->frame, b.size - 24U) != 0)
      sj_error(j, "resolved parameters, factor base, or attempt differs");
    rng.data = j->frame + b.size - 24U; rng.left = 24U;
    ctx->la_rng.state = sj_get64(&rng);
    ctx->cofactor_rng.state = sj_get64(&rng);
    ctx->poly_rng.state = sj_get64(&rng);
    if (ctx->la_rng.state == 0 || ctx->cofactor_rng.state == 0 ||
        ctx->poly_rng.state == 0) sj_error(j, "invalid zero RNG state");
    sj_consume(j);
  } else sj_write(j, SJ_CONTEXT, 1, &b);
  free(b.data); j->replaying = 1;
  relations_before = ctx->accepted_smooth + ctx->accepted_one_lp + ctx->accepted_two_lp + ctx->accepted_three_lp;
  while (sj_peek(j)) {
    if (j->frame_type == SJ_BATCH) sj_replay_batch(ctx, poly, families, polynomials);
    else if (j->frame_type == SJ_SOLVE) sj_read_solve(j);
    else if (j->frame_type == SJ_COLLECTION) {
      if (j->frame_count != 1 || j->frame_size != SJ_COLLECTION_BYTES)
        sj_error(j, "invalid collection summary size or count");
      sj_consume(j);
    } else if (j->frame_type == SJ_SPLIT || j->frame_type == SJ_ATTEMPT_END) {
      ended = j->frame_type == SJ_ATTEMPT_END;
      sj_apply_attempt_partition(ctx, saved_split);
      if (ended) break;
      saved_split = 1;
    } else sj_error(j, "unexpected frame inside collection attempt");
  }
  j->replaying = 0;
  if (ctx->verbose > 0 && existing) {
    printf("# siqs journal replayed %llu accepted relations, %llu A families%s\n",
      (unsigned long long)(ctx->accepted_smooth + ctx->accepted_one_lp + ctx->accepted_two_lp + ctx->accepted_three_lp - relations_before),
      (unsigned long long)*families, ended ? " (attempt complete)" : "; appending new work");
    fflush(stdout);
  }
  return ended;
}
static void sj_begin_attempt(siqs_ctx_t *ctx) {
  siqs_journal_t *j = ctx->journal;
  if (j == NULL || j->clock_started) return;
  /* Time new work after replay, including the first batch. This only starts
   * the run clock: it neither appends nor consumes a run number, and later
   * recovery attempts/cofactors retain the same time origin. */
  j->mono_start = sj_clock_us(j, 1); j->last_checkpoint = j->mono_start; j->clock_started = 1;
}
static void sj_end_attempt(siqs_ctx_t *ctx) {
  siqs_journal_t *j = ctx->journal; sj_buffer b = {NULL, 0, 0};
  if (j == NULL) return;
  /* Attempt completion must include pending results; periodic checkpoints
   * only save accepted work and leave residual jobs running. */
  siqs_tlp_flush(ctx);
  sj_flush(ctx); sj_u32(&b, (uint32_t)ctx->factor_found);
  sj_partition(&b, ctx->original_n, ctx->result->values, ctx->result->count);
  sj_write(j, SJ_ATTEMPT_END, 1, &b); free(b.data);
}
static mpz_t *sj_cached_call(siqs_journal_t *j, const mpz_t n, uint32_t *count) {
  sj_reader r; mpz_t *values;
  if (j == NULL || !sj_peek(j) || j->frame_type != SJ_RETURN) return NULL;
  if (j->frame_count != 1) sj_error(j, "invalid return frame count");
  r = sj_frame_reader(j); values = sj_get_partition(j, &r, n, count);
  sj_done(&r); sj_consume(j); return values;
}
static void sj_finish_call(siqs_journal_t *j, const mpz_t n, mpz_t *values, uint32_t count) {
  sj_buffer b = {NULL, 0, 0}; uint32_t old_count, i; mpz_t *old;
  if (j == NULL) return;
  if (sj_peek(j)) {
    old = sj_cached_call(j, n, &old_count);
    if (old == NULL) sj_error(j, "expected completed cofactor call");
    if (old_count != count) sj_error(j, "return partition differs from completed attempt");
    for (i = 0; i < count; i++)
      if (mpz_cmp(old[i], values[i]) != 0)
        sj_error(j, "return partition order differs from completed attempt");
    gmp_siqs_free(old, old_count);
  } else {
    sj_partition(&b, n, values, count); sj_write(j, SJ_RETURN, 1, &b); free(b.data);
  }
}
void gmp_siqs_journal_finish(siqs_journal_t *j, mpz_t *values,
                            size_t count, int complete) {
  sj_buffer b = {NULL, 0, 0};
  if (j == NULL) return;
  if (count > UINT32_MAX) sj_error(j, "too many final factors");
  if (j->batch.size != 0) sj_error(j, "unflushed relation batch at job end");
  sj_u32(&b, complete != 0);
  sj_partition(&b, j->original, values, (uint32_t)count);
  if (sj_peek(j)) {
    if (j->frame_type != SJ_JOB_END || j->frame_count != 1 ||
        j->frame_size != b.size || memcmp(j->frame, b.data, b.size) != 0)
      sj_error(j, "final job status or partition differs");
    sj_consume(j);
  } else sj_write(j, SJ_JOB_END, 1, &b);
  free(b.data);
}
#undef SJ_PARAMETER_U
#undef SJ_PARAMETER_D
#undef SJ_COUNTERS
