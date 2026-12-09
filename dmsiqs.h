#ifndef DMSIQS_H
#define DMSIQS_H

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>
#include <gmp.h>

#include "siqs.h"

#define DMSIQS_MIN_BITS 270U
#define DMSIQS_MAX_BITS MPU_SIQS_MAX_BITS
#define DMSIQS_DEFAULT_WORKER_STALL_SECONDS 600U
#define DMSIQS_DEFAULT_WORKER_REPORT_SECONDS 60U

enum ds_connection_mode { DS_CONNECTION_DEFAULT, DS_CONNECTION_SINGLE, DS_CONNECTION_SPLIT };

typedef struct {
  const char *const *endpoints;
  size_t count;
  void *state;
  int failed;
  const char *coordinator, *pool;
  uint32_t worker_stall_seconds;
  uint32_t worker_report_seconds;
  enum ds_connection_mode connection_mode;
} ds_host;

typedef struct {
  pid_t pid;
  int control;
  char endpoint[sizeof("127.0.0.1:65535")];
} ds_local_worker;

mpz_t *dmsiqs_factor(ds_host *, const mpz_t, uint32_t *, uint32_t,
                     int, uint32_t, uint32_t, siqs_journal_t *);
void dmsiqs_close(ds_host *, siqs_journal_t *, int);
int dmsiqs_worker(const char *, const char *, uint32_t, const char *,
                  const char *, const char *, const char *, int, unsigned);
int dmsiqs_local_start(ds_local_worker *, uint32_t, int);
void dmsiqs_local_stop(ds_local_worker *);

#endif
