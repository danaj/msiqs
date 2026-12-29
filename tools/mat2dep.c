/*
 * mat2dep: standalone msieve-compatible GF(2) block-Lanczos solver.
 *
 * Reads a msieve binary matrix (*.mat) or LCMAT001 (*.lcmat), solves it with
 * msiqs's block-Lanczos engine (Metal GPU on Apple Silicon, Vulkan GPU on
 * Linux with --gpu / SIQS_LANCZOS_VULKAN=1, or 1D-striped pthreads CPU),
 * independently verifies A*X = 0 and linear independence by streaming the
 * input file, atomically writes a msieve-format .dep file (ncols little-endian
 * uint64_t values), and prints the msieve -nc3 command to finish the GNFS
 * square root.
 *
 * Build: make mat2dep
 */

#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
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
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../lanczos.c"
#define mlz_croak croak
#ifndef NLA_MAX_THREADS
#define NLA_MAX_THREADS 1U
#endif

typedef enum {
  MLZ_FMT_MSIEVE = 0,
  MLZ_FMT_LCMAT = 1
} mlz_fmt_t;

typedef enum {
  MLZ_BACKEND_AUTO = 0,
  MLZ_BACKEND_CPU = 1,
  MLZ_BACKEND_GPU = 2
} mlz_backend_t;

typedef struct {
  mlz_fmt_t fmt;
  uint32_t nrows;
  uint32_t dense_rows;
  uint32_t ncols;
  uint64_t sparse_nnz;
  uint64_t total_nnz;
  la_col_t *cols;
  uint32_t *pool;
} mlz_input_t;

static double mlz_wall_s(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
    mlz_croak("mat2dep: clock_gettime failed");
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double mlz_cpu_s(void) {
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) != 0)
    mlz_croak("mat2dep: getrusage failed");
  return (double)ru.ru_utime.tv_sec + (double)ru.ru_stime.tv_sec +
         ((double)ru.ru_utime.tv_usec + (double)ru.ru_stime.tv_usec) * 1e-6;
}

static uint64_t mlz_max_rss_bytes(void) {
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) != 0)
    return 0;
#ifdef __APPLE__
  return (uint64_t)ru.ru_maxrss;
#else
  return (uint64_t)ru.ru_maxrss * UINT64_C(1024);
#endif
}

static uint32_t mlz_default_threads(void) {
#ifdef _SC_NPROCESSORS_ONLN
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  if (n > 0) {
    if ((unsigned long)n > (unsigned long)NLA_MAX_THREADS)
      return (uint32_t)NLA_MAX_THREADS;
    return (uint32_t)n;
  }
#endif
  return 1U;
}

static uint32_t mlz_popcount32(uint32_t x) {
  x = x - ((x >> 1) & 0x55555555U);
  x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);
  x = (x + (x >> 4)) & 0x0f0f0f0fU;
  return (x * 0x01010101U) >> 24;
}

static uint32_t mlz_dense_words(uint32_t dense_rows) {
  return (dense_rows / 32U) + ((dense_rows & 31U) != 0U ? 1U : 0U);
}

static uint32_t mlz_u32_le(const unsigned char *b) {
  return (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
         ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static int mlz_read_u32(FILE *f, uint32_t *out) {
  unsigned char b[4];
  if (fread(b, 1U, 4U, f) != 4U)
    return 0;
  *out = mlz_u32_le(b);
  return 1;
}

static int mlz_read_u32_vec(FILE *f, uint32_t *dst, size_t n) {
  size_t i;
  if (n == 0)
    return 1;
  if (fread(dst, 4U, n, f) != n)
    return 0;
  for (i = 0; i < n; i++) {
    unsigned char b[4];
    memcpy(b, dst + i, 4U);
    dst[i] = mlz_u32_le(b);
  }
  return 1;
}

static size_t mlz_checked_need(uint32_t w, uint32_t dense_words,
                               const char *path) {
  size_t max_elems = ((size_t)-1) / (2U * sizeof(uint32_t));
  if ((size_t)dense_words > max_elems ||
      (size_t)w > max_elems - (size_t)dense_words)
    mlz_croak("mat2dep: column entry count overflow in %s", path);
  return (size_t)w + (size_t)dense_words;
}

static void mlz_probe_header(FILE *f, const char *path, mlz_fmt_t *fmt,
                             uint32_t *nrows, uint32_t *dense_rows,
                             uint32_t *ncols) {
  unsigned char hdr[20];
  if (fread(hdr, 1U, 12U, f) != 12U)
    mlz_croak("mat2dep: truncated header in %s", path);
  if (memcmp(hdr, "LCMAT001", 8U) == 0) {
    if (fread(hdr + 12U, 1U, 8U, f) != 8U)
      mlz_croak("mat2dep: truncated LCMAT001 header in %s", path);
    *fmt = MLZ_FMT_LCMAT;
    *nrows = mlz_u32_le(hdr + 8U);
    *ncols = mlz_u32_le(hdr + 12U);
    *dense_rows = mlz_u32_le(hdr + 16U);
    if (*dense_rows != 0U)
      mlz_croak("mat2dep: unsupported nonzero dense_rows in LCMAT001 %s", path);
  } else {
    *fmt = MLZ_FMT_MSIEVE;
    *nrows = mlz_u32_le(hdr + 0U);
    *dense_rows = mlz_u32_le(hdr + 4U);
    *ncols = mlz_u32_le(hdr + 8U);
  }
  if (*nrows == 0U || *ncols == 0U || *dense_rows > *nrows)
    mlz_croak("mat2dep: invalid matrix header (%u rows, %u dense, %u cols) in %s",
              *nrows, *dense_rows, *ncols, path);
}

/* Two-pass flat-arena loader: exact pool allocation with zero per-column malloc. */
static void mlz_load_matrix(const char *path, mlz_input_t *inp) {
  FILE *f;
  char *iobuf;
  uint32_t dense_words, c, i;
  uint32_t *scratch = NULL;
  size_t scratch_cap = 0;
  uint64_t pos = 0;
  uint64_t max_pool = (uint64_t)(((size_t)-1) / sizeof(*inp->pool));

  memset(inp, 0, sizeof(*inp));
  f = fopen(path, "rb");
  if (f == NULL)
    mlz_croak("mat2dep: cannot open %s: %s", path, strerror(errno));
  iobuf = (char *)malloc(262144U);
  if (iobuf != NULL)
    setvbuf(f, iobuf, _IOFBF, 262144U);

  mlz_probe_header(f, path, &inp->fmt, &inp->nrows, &inp->dense_rows, &inp->ncols);
  dense_words = mlz_dense_words(inp->dense_rows);

  /* Pass 1: count exact expanded nonzeros and validate bounds/EOF. */
  for (c = 0; c < inp->ncols; c++) {
    uint32_t w = 0, orig = 0, dw = 0, sw = 0;
    size_t need;
    if (!mlz_read_u32(f, &w))
      mlz_croak("mat2dep: truncated weight at column %u of %s", c, path);
    if (inp->fmt == MLZ_FMT_LCMAT && !mlz_read_u32(f, &orig))
      mlz_croak("mat2dep: truncated orig at column %u of %s", c, path);
    need = mlz_checked_need(w, dense_words, path);
    if (need > scratch_cap) {
      size_t ncap = need < 4096U ? 4096U : need * 2U;
      free(scratch);
      scratch = (uint32_t *)malloc(ncap * sizeof(*scratch));
      if (scratch == NULL)
        mlz_croak("mat2dep: out of memory reading %s", path);
      scratch_cap = ncap;
    }
    if (!mlz_read_u32_vec(f, scratch, need))
      mlz_croak("mat2dep: truncated column %u of %s", c, path);
    if (dense_words > 0U) {
      const uint32_t *db = scratch + w;
      uint32_t rem = inp->dense_rows & 31U;
      for (i = 0; i < dense_words; i++) {
        uint32_t word = db[i];
        if (i + 1U == dense_words && rem != 0U)
          word &= (UINT32_C(1) << rem) - 1U;
        dw += mlz_popcount32(word);
      }
      for (i = 0; i < w; i++) {
        uint32_t r = scratch[i];
        if (r >= inp->nrows)
          mlz_croak("mat2dep: column %u row %u >= nrows %u", c, r, inp->nrows);
        if (r < inp->dense_rows && (db[r >> 5] & (UINT32_C(1) << (r & 31U))))
          continue;
        sw++;
      }
    } else {
      for (i = 0; i < w; i++) {
        if (scratch[i] >= inp->nrows)
          mlz_croak("mat2dep: column %u row %u >= nrows %u", c, scratch[i], inp->nrows);
      }
      sw = w;
    }
    if ((uint64_t)dw + (uint64_t)sw > (uint64_t)UINT32_MAX)
      mlz_croak("mat2dep: column %u expanded weight overflows uint32", c);
    if ((uint64_t)dw + (uint64_t)sw > max_pool - inp->total_nnz)
      mlz_croak("mat2dep: total nonzeros exceed addressable memory in %s", path);
    inp->sparse_nnz += w;
    inp->total_nnz += (uint64_t)dw + (uint64_t)sw;
  }
  if (fgetc(f) != EOF)
    fprintf(stderr, "warning: trailing bytes after column %u in %s\n", inp->ncols, path);

  inp->cols = (la_col_t *)nla_calloc((size_t)inp->ncols, sizeof(*inp->cols));
  inp->pool = (uint32_t *)nla_malloc((size_t)(inp->total_nnz ? inp->total_nnz : 1U),
                                     sizeof(*inp->pool));

  /* Pass 2: expand dense_bits + sparse rows into the flat pool. */
  if (fseek(f, inp->fmt == MLZ_FMT_LCMAT ? 20L : 12L, SEEK_SET) != 0)
    mlz_croak("mat2dep: fseek failed on %s: %s", path, strerror(errno));
  for (c = 0; c < inp->ncols; c++) {
    uint32_t w = 0, orig = c, out_w = 0;
    size_t need;
    uint32_t *dst = inp->pool + pos;
    if (!mlz_read_u32(f, &w))
      mlz_croak("mat2dep: unexpected EOF on pass 2 at column %u", c);
    if (inp->fmt == MLZ_FMT_LCMAT && !mlz_read_u32(f, &orig))
      mlz_croak("mat2dep: unexpected EOF on pass 2 orig at column %u", c);
    need = mlz_checked_need(w, dense_words, path);
    if (need > scratch_cap)
      mlz_croak("mat2dep: input file changed during read at column %u", c);
    if (!mlz_read_u32_vec(f, scratch, need))
      mlz_croak("mat2dep: unexpected EOF on pass 2 data at column %u", c);
    if (dense_words > 0U) {
      const uint32_t *db = scratch + w;
      for (i = 0; i < inp->dense_rows; i++) {
        if (db[i >> 5] & (UINT32_C(1) << (i & 31U))) {
          if (pos + (uint64_t)out_w >= inp->total_nnz)
            mlz_croak("mat2dep: input file changed during read (overflow at col %u)", c);
          dst[out_w++] = i;
        }
      }
      for (i = 0; i < w; i++) {
        uint32_t r = scratch[i];
        if (r >= inp->nrows)
          mlz_croak("mat2dep: input file changed during read (row %u >= %u)", r, inp->nrows);
        if (r < inp->dense_rows && (db[r >> 5] & (UINT32_C(1) << (r & 31U))))
          continue;
        if (pos + (uint64_t)out_w >= inp->total_nnz)
          mlz_croak("mat2dep: input file changed during read (overflow at col %u)", c);
        dst[out_w++] = r;
      }
    } else if (w > 0U) {
      if ((uint64_t)w > inp->total_nnz - pos)
        mlz_croak("mat2dep: input file changed during read (overflow at col %u)", c);
      for (i = 0; i < w; i++) {
        if (scratch[i] >= inp->nrows)
          mlz_croak("mat2dep: input file changed during read (row %u >= %u)",
                    scratch[i], inp->nrows);
      }
      memcpy(dst, scratch, (size_t)w * sizeof(*dst));
      out_w = w;
    }
    inp->cols[c].data = dst;
    inp->cols[c].weight = out_w;
    inp->cols[c].orig = orig;
    pos += out_w;
  }
  if (pos != inp->total_nnz)
    mlz_croak("mat2dep: input file changed during read (count mismatch)");

  free(scratch);
  fclose(f);
  free(iobuf);
}

static void mlz_free_input(mlz_input_t *inp) {
  free(inp->pool);
  free(inp->cols);
  inp->pool = NULL;
  inp->cols = NULL;
}

/* Stream the input file from disk to verify A*X = 0 and linear independence
 * of all active mask lanes without holding a second matrix copy in RAM. */
static uint32_t mlz_verify_file(const char *path, mlz_fmt_t fmt,
                                uint32_t nrows, uint32_t dense_rows,
                                uint32_t ncols, const uint64_t *deps,
                                uint64_t mask, uint32_t *min_cols_out,
                                uint32_t *max_cols_out) {
  FILE *f;
  char *iobuf;
  mlz_fmt_t vfmt;
  uint32_t vnrows = 0, vdense = 0, vncols = 0;
  uint32_t dense_words = mlz_dense_words(dense_rows);
  uint64_t *parity, used = 0, basis[64];
  uint32_t col_counts[64];
  uint32_t *scratch = NULL;
  size_t scratch_cap = 0;
  uint32_t c, i, indep = 0, mask_bits = 0, min_c = UINT32_MAX, max_c = 0;

  f = fopen(path, "rb");
  if (f == NULL)
    mlz_croak("mat2dep: cannot reopen %s for verification: %s",
              path, strerror(errno));
  iobuf = (char *)malloc(262144U);
  if (iobuf != NULL)
    setvbuf(f, iobuf, _IOFBF, 262144U);
  mlz_probe_header(f, path, &vfmt, &vnrows, &vdense, &vncols);
  if (vfmt != fmt || vnrows != nrows || vdense != dense_rows || vncols != ncols)
    mlz_croak("mat2dep: input file header changed before verification");

  parity = (uint64_t *)nla_calloc((size_t)nrows, sizeof(*parity));
  memset(basis, 0, sizeof(basis));
  memset(col_counts, 0, sizeof(col_counts));

  for (c = 0; c < ncols; c++) {
    uint32_t w = 0, orig = 0;
    size_t need;
    uint64_t bits = deps[c];
    if ((bits & ~mask) != 0)
      mlz_croak("mat2dep: verification failed (mask mismatch at col %u)", c);
    if (!mlz_read_u32(f, &w))
      mlz_croak("mat2dep: truncated file during verification at col %u", c);
    if (fmt == MLZ_FMT_LCMAT && !mlz_read_u32(f, &orig))
      mlz_croak("mat2dep: truncated orig during verification at col %u", c);
    need = mlz_checked_need(w, dense_words, path);
    if (need > scratch_cap) {
      size_t ncap = need < 4096U ? 4096U : need * 2U;
      free(scratch);
      scratch = (uint32_t *)malloc(ncap * sizeof(*scratch));
      if (scratch == NULL)
        mlz_croak("mat2dep: out of memory during verification");
      scratch_cap = ncap;
    }
    if (!mlz_read_u32_vec(f, scratch, need))
      mlz_croak("mat2dep: truncated column data during verification at col %u", c);

    if (bits == 0)
      continue;
    used |= bits;
    {
      uint64_t v = bits;
      for (i = 0; i < 64U; i++) {
        if (bits & (UINT64_C(1) << i))
          col_counts[i]++;
        if (v & (UINT64_C(1) << i)) {
          if (basis[i]) v ^= basis[i];
          else { basis[i] = v; indep++; v = 0; }
        }
      }
    }
    if (dense_words > 0U) {
      const uint32_t *db = scratch + w;
      for (i = 0; i < dense_rows; i++) {
        if (db[i >> 5] & (UINT64_C(1) << (i & 31U)))
          parity[i] ^= bits;
      }
      for (i = 0; i < w; i++) {
        uint32_t r = scratch[i];
        if (r >= nrows)
          mlz_croak("mat2dep: verification failed (row %u >= %u at col %u)", r, nrows, c);
        if (r < dense_rows && (db[r >> 5] & (UINT32_C(1) << (r & 31U))))
          continue;
        parity[r] ^= bits;
      }
    } else {
      for (i = 0; i < w; i++) {
        uint32_t r = scratch[i];
        if (r >= nrows)
          mlz_croak("mat2dep: verification failed (row %u >= %u at col %u)", r, nrows, c);
        parity[r] ^= bits;
      }
    }
  }

  free(scratch);
  fclose(f);
  free(iobuf);

  for (i = 0; i < nrows; i++) {
    if (parity[i] != 0) {
      free(parity);
      mlz_croak("mat2dep: VERIFICATION FAILED (A*X != 0 at row %u)", i);
    }
  }
  free(parity);

  for (i = 0; i < 64U; i++) {
    if (mask & (UINT64_C(1) << i)) {
      mask_bits++;
      if (col_counts[i] < min_c) min_c = col_counts[i];
      if (col_counts[i] > max_c) max_c = col_counts[i];
    }
  }
  if (used == 0 || used != mask || indep == 0U || indep != mask_bits)
    mlz_croak("mat2dep: VERIFICATION FAILED (%u independent of %u active slots)",
              indep, mask_bits);

  *min_cols_out = min_c;
  *max_cols_out = max_c;
  return indep;
}

static int mlz_path_exists(const char *path) {
  struct stat st;
  return lstat(path, &st) == 0;
}

/* Atomically write ncols little-endian uint64_t values (msieve .dep format). */
static void mlz_write_dep_atomic(const char *out_path, const uint64_t *deps,
                                 uint32_t ncols, int force) {
  size_t plen = strlen(out_path);
  char *tmp_path = (char *)malloc(plen + 40U);
  int fd;
  FILE *f;
  unsigned char buf[4096U * 8U];
  uint32_t c = 0;

  if (tmp_path == NULL)
    mlz_croak("mat2dep: out of memory");
  sprintf(tmp_path, "%s.tmp.%lu", out_path, (unsigned long)getpid());
  fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL, 0666);
  if (fd < 0) {
    int err = errno;
    free(tmp_path);
    mlz_croak("mat2dep: cannot create temp file for %s: %s", out_path, strerror(err));
  }
  f = fdopen(fd, "wb");
  if (f == NULL) {
    int err = errno;
    close(fd);
    unlink(tmp_path);
    free(tmp_path);
    mlz_croak("mat2dep: fdopen failed for %s: %s", out_path, strerror(err));
  }
  while (c < ncols) {
    uint32_t chunk = ncols - c;
    uint32_t i;
    if (chunk > 4096U) chunk = 4096U;
    for (i = 0; i < chunk; i++) {
      uint64_t v = deps[c + i];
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
    if (fwrite(buf, 8U, (size_t)chunk, f) != (size_t)chunk) {
      int err = errno;
      fclose(f);
      unlink(tmp_path);
      free(tmp_path);
      mlz_croak("mat2dep: write failed for %s: %s", out_path, strerror(err));
    }
    c += chunk;
  }
  if (fclose(f) != 0) {
    int err = errno;
    unlink(tmp_path);
    free(tmp_path);
    mlz_croak("mat2dep: close failed for %s: %s", out_path, strerror(err));
  }
  if (!force) {
    if (link(tmp_path, out_path) == 0) {
      unlink(tmp_path);
      free(tmp_path);
      return;
    }
    if (errno == EEXIST) {
      unlink(tmp_path);
      free(tmp_path);
      mlz_croak("mat2dep: output file already exists: %s (use --force to overwrite)",
                out_path);
    }
    /* Fall back to rename only if filesystem lacks hard links. */
    if (errno != EPERM && errno != EACCES && errno != EXDEV
#ifdef EOPNOTSUPP
        && errno != EOPNOTSUPP
#endif
#ifdef ENOSYS
        && errno != ENOSYS
#endif
    ) {
      int err = errno;
      unlink(tmp_path);
      free(tmp_path);
      mlz_croak("mat2dep: link to %s failed: %s", out_path, strerror(err));
    }
  }
  if (rename(tmp_path, out_path) != 0) {
    int err = errno;
    unlink(tmp_path);
    free(tmp_path);
    mlz_croak("mat2dep: rename to %s failed: %s", out_path, strerror(err));
  }
  free(tmp_path);
}

static char *mlz_default_dep_path(const char *in_path) {
  size_t len = strlen(in_path);
  char *out;
  if (len > 4U && strcmp(in_path + len - 4U, ".mat") == 0) {
    out = (char *)malloc(len + 1U);
    if (out == NULL) mlz_croak("mat2dep: out of memory");
    memcpy(out, in_path, len - 4U);
    memcpy(out + len - 4U, ".dep", 5U);
    return out;
  }
  if (len > 6U && strcmp(in_path + len - 6U, ".lcmat") == 0) {
    out = (char *)malloc(len + 1U);
    if (out == NULL) mlz_croak("mat2dep: out of memory");
    memcpy(out, in_path, len - 6U);
    memcpy(out + len - 6U, ".dep", 5U);
    return out;
  }
  out = (char *)malloc(len + 5U);
  if (out == NULL) mlz_croak("mat2dep: out of memory");
  memcpy(out, in_path, len);
  memcpy(out + len, ".dep", 5U);
  return out;
}

static void mlz_print_sh_arg(const char *s) {
  const char *p;
  int safe = (*s != '\0');
  for (p = s; *p != '\0'; p++) {
    unsigned char ch = (unsigned char)*p;
    if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
          (ch >= '0' && ch <= '9') || ch == '/' || ch == '.' ||
          ch == '_' || ch == '-' || ch == '+')) {
      safe = 0;
      break;
    }
  }
  if (safe) {
    fputs(s, stdout);
    return;
  }
  putchar('\'');
  for (p = s; *p != '\0'; p++) {
    if (*p == '\'')
      fputs("'\\''", stdout);
    else
      putchar(*p);
  }
  putchar('\'');
}

static char *mlz_join_path(const char *dir, const char *name) {
  size_t dl = strlen(dir), nl = strlen(name);
  char *p = (char *)malloc(dl + nl + 2U);
  if (p == NULL) return NULL;
  if (strcmp(dir, "/") == 0) {
    p[0] = '/';
    memcpy(p + 1U, name, nl + 1U);
  } else {
    memcpy(p, dir, dl);
    p[dl] = '/';
    memcpy(p + dl + 1U, name, nl + 1U);
  }
  return p;
}

static void mlz_print_finish_hint(const char *out_path) {
  const char *slash = strrchr(out_path, '/');
  size_t dir_len = slash ? (size_t)(slash - out_path) : 0U;
  const char *base = slash ? (slash + 1) : out_path;
  size_t base_len = strlen(base);
  char *dir = NULL, *save = NULL, *rel_path = NULL, *cyc_path = NULL, *fb_path = NULL;
  int has_rel, has_cyc, has_fb, custom_save;

  if (base_len <= 4U || strcmp(base + base_len - 4U, ".dep") != 0) {
    printf("\nTo finish the GNFS square root:\n");
    printf("  Copy ");
    mlz_print_sh_arg(out_path);
    printf(" to <jobdir>/msieve.dat.dep (with msieve.dat, .cyc, msieve.fb, worktodo.ini),\n");
    printf("  then run: msieve -nc3 -v\n");
    return;
  }

  if (dir_len == 0U && slash != NULL) {
    dir = (char *)malloc(2U);
    if (dir == NULL) return;
    strcpy(dir, "/");
  } else if (dir_len > 0U) {
    dir = (char *)malloc(dir_len + 1U);
    if (dir == NULL) return;
    memcpy(dir, out_path, dir_len);
    dir[dir_len] = '\0';
  } else {
    dir = (char *)malloc(2U);
    if (dir == NULL) return;
    strcpy(dir, ".");
  }

  save = (char *)malloc(base_len - 3U);
  if (save == NULL) { free(dir); return; }
  memcpy(save, base, base_len - 4U);
  save[base_len - 4U] = '\0';

  rel_path = mlz_join_path(dir, save);
  fb_path = mlz_join_path(dir, "msieve.fb");
  {
    char *cyc_name = (char *)malloc(strlen(save) + 5U);
    if (cyc_name != NULL) {
      sprintf(cyc_name, "%s.cyc", save);
      cyc_path = mlz_join_path(dir, cyc_name);
      free(cyc_name);
    }
  }
  if (rel_path == NULL || fb_path == NULL || cyc_path == NULL) {
    free(cyc_path); free(fb_path); free(rel_path); free(save); free(dir);
    return;
  }

  has_rel = mlz_path_exists(rel_path);
  has_cyc = mlz_path_exists(cyc_path);
  has_fb = mlz_path_exists(fb_path);
  custom_save = (strcmp(save, "msieve.dat") != 0);

  printf("\nTo finish the GNFS square root:\n");
  if (!has_rel || !has_cyc || !has_fb) {
    printf("  (Ensure companion files are in %s:", dir);
    if (!has_rel) printf(" %s [raw relations]", save);
    if (!has_cyc) printf(" %s.cyc", save);
    if (!has_fb)  printf(" msieve.fb");
    printf(")\n");
  }
  fputs("  ", stdout);
  if (strcmp(dir, ".") != 0) {
    fputs("cd ", stdout);
    mlz_print_sh_arg(dir);
    fputs(" && ", stdout);
  }
  fputs("msieve ", stdout);
  if (custom_save) {
    fputs("-s ", stdout);
    mlz_print_sh_arg(save);
    putchar(' ');
  }
  fputs("-nc3 -v\n", stdout);

  free(cyc_path);
  free(fb_path);
  free(rel_path);
  free(save);
  free(dir);
}

static uint64_t mlz_parse_u64(const char *s) {
  const char *orig = s;
  uint64_t v = 0;
  if (s == NULL || *s == '\0')
    mlz_croak("mat2dep: invalid integer");
  while (*s != '\0') {
    uint64_t d;
    if (*s < '0' || *s > '9')
      mlz_croak("mat2dep: invalid integer: %s", orig);
    d = (uint64_t)(*s - '0');
    if (v > (UINT64_MAX - d) / UINT64_C(10))
      mlz_croak("mat2dep: integer overflow: %s", orig);
    v = v * UINT64_C(10) + d;
    s++;
  }
  return v;
}

static void mlz_usage(void) {
  fprintf(stderr,
    "Usage: mat2dep [options] INPUT.mat\n"
    "Solve a msieve .mat (or LCMAT001) matrix over GF(2) and write a msieve .dep file.\n"
    "\n"
    "Options:\n"
    "  -o, --output FILE   Output .dep path (default: replace .mat with .dep)\n"
    "  -f, --force         Overwrite an existing output .dep file\n"
    "  -t, --threads N     CPU thread count (default: %u online CPUs)\n"
    "  --gpu               Force GPU solver (Metal on macOS, Vulkan on Linux)\n",
    mlz_default_threads());
  fprintf(stderr,
    "  --metal, --vulkan   Aliases for --gpu\n"
    "  --cpu, --nogpu      Force CPU pthread solver (disable GPU auto-dispatch)\n"
    "  --seed N            SplitMix64 RNG seed (default: 1)\n"
    "  --no-verify         Skip post-solve disk-streaming A*X=0 verification\n"
    "  -v, --verbose       Detailed solver & GPU stripe diagnostics\n"
    "  -q, --quiet         Suppress iteration progress lines\n"
    "  -h, --help          Show this help\n");
}

int main(int argc, char **argv) {
  const char *in_path = NULL;
  const char *out_arg = NULL;
  char *out_owned = NULL;
  const char *out_path = NULL;
  mlz_backend_t backend = MLZ_BACKEND_AUTO;
  uint32_t req_threads = mlz_default_threads();
  int threads_explicit = 0;
  uint64_t seed = UINT64_C(1);
  int force = 0, verify = 1, verbose = 2;
  int i;

  mlz_input_t inp;
  nla_matrix_t matrix;
  la_lanczos_stats_t stats;
  uint64_t *deps = NULL;
  uint64_t mask = 0, rng_state;
  const char *used_backend = "CPU";
  uint32_t actual_threads = 1U;
  unsigned int attempt;
  double t_load0, t_load, t_solve0, t_solve, c_solve0, c_solve;
  double t_ver0, t_ver = 0.0;
  uint32_t indep = 0, min_c = 0, max_c = 0;

  for (i = 1; i < argc; i++) {
    if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) && i + 1 < argc)
      out_arg = argv[++i];
    else if (strcmp(argv[i], "--matrix") == 0 && i + 1 < argc)
      in_path = argv[++i];
    else if (strcmp(argv[i], "-f") == 0 || strcmp(argv[i], "--force") == 0)
      force = 1;
    else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--threads") == 0) && i + 1 < argc) {
      uint64_t v = mlz_parse_u64(argv[++i]);
      if (v < UINT64_C(1) || v > (uint64_t)NLA_MAX_THREADS)
        mlz_croak("mat2dep: --threads must be 1..%u", (unsigned)NLA_MAX_THREADS);
      req_threads = (uint32_t)v;
      threads_explicit = 1;
    } else if (strcmp(argv[i], "--gpu") == 0 || strcmp(argv[i], "--metal") == 0 ||
               strcmp(argv[i], "--vulkan") == 0)
      backend = MLZ_BACKEND_GPU;
    else if (strcmp(argv[i], "--cpu") == 0 || strcmp(argv[i], "--nogpu") == 0)
      backend = MLZ_BACKEND_CPU;
    else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
      seed = mlz_parse_u64(argv[++i]);
    else if (strcmp(argv[i], "--no-verify") == 0)
      verify = 0;
    else if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0)
      verbose = 3;
    else if (strcmp(argv[i], "-q") == 0 || strcmp(argv[i], "--quiet") == 0)
      verbose = 0;
    else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
      mlz_usage();
      return 0;
    } else if (argv[i][0] != '-' && in_path == NULL) {
      in_path = argv[i];
    } else {
      mlz_usage();
      mlz_croak("mat2dep: unknown or incomplete option: %s", argv[i]);
    }
  }

  if (in_path == NULL) {
    mlz_usage();
    return 1;
  }
  if (out_arg != NULL) {
    out_path = out_arg;
  } else {
    out_owned = mlz_default_dep_path(in_path);
    out_path = out_owned;
  }
  if (!force && mlz_path_exists(out_path)) {
    free(out_owned);
    mlz_croak("mat2dep: output file already exists: %s (use --force to overwrite)",
              out_path);
  }

  t_load0 = mlz_wall_s();
  mlz_load_matrix(in_path, &inp);
  t_load = mlz_wall_s() - t_load0;

  printf("Input: %s (%s)\n", in_path,
         inp.fmt == MLZ_FMT_MSIEVE ? "msieve .mat" : "LCMAT001");
  printf("Matrix: %u rows (%u dense) x %u cols, %lu sparse / %lu total entries (%.2f/col, loaded in %.2fs)\n",
         inp.nrows, inp.dense_rows, inp.ncols,
         (unsigned long)inp.sparse_nnz, (unsigned long)inp.total_nnz,
         (double)inp.total_nnz / (double)inp.ncols, t_load);
  fflush(stdout);

  memset(&stats, 0, sizeof(stats));
  rng_state = seed;
  t_solve0 = mlz_wall_s();
  c_solve0 = mlz_cpu_s();

  {
    uint32_t eff_threads = req_threads;
    int try_gpu = 0;
    uint32_t init_threads;

#ifdef PSIQS
    if (eff_threads > 1U && NLA_MAX_THREADS > 1U)
      eff_threads = nla_max_threads_for_size(inp.ncols, inp.total_nnz, eff_threads);
    else
      eff_threads = 1U;
#else
    eff_threads = 1U;
#endif

    if (backend == MLZ_BACKEND_GPU) {
      try_gpu = 1;
    } else if (backend == MLZ_BACKEND_AUTO) {
#if NLA_USE_METAL
      try_gpu = nla_metal_want_auto(inp.ncols, threads_explicit ? req_threads : eff_threads);
#elif NLA_USE_VULKAN
      try_gpu = nla_vk_want_auto(inp.ncols, threads_explicit ? req_threads : eff_threads);
#else
      (void)threads_explicit;
      try_gpu = 0;
#endif
    }

    init_threads = (try_gpu && eff_threads <= 1U) ? 2U : eff_threads;
    nla_matrix_init(&matrix, inp.nrows, 0UL, inp.ncols, inp.cols,
                    NLA_POST_ROWS, init_threads, verbose);
    if (matrix.ncols <= matrix.active_rows) {
      unsigned long ar = matrix.active_rows, nc = matrix.ncols;
      nla_matrix_clear(&matrix);
      mlz_free_input(&inp);
      free(out_owned);
      mlz_croak("mat2dep: matrix has no column excess (%lu active rows, %lu cols)",
                ar, nc);
    }

    if (try_gpu) {
#if NLA_USE_METAL
      if (matrix.packed || matrix.dense_bits == NULL) {
        if (backend == MLZ_BACKEND_GPU) {
          nla_matrix_clear(&matrix);
          mlz_free_input(&inp);
          free(out_owned);
          mlz_croak("mat2dep: matrix too small for Metal GPU solver (use --cpu)");
        }
      } else {
        nla_metal_ctx_t mctx;
        if (nla_metal_init_device(&mctx, verbose) &&
            nla_metal_upload_matrix(&mctx, &matrix, verbose)) {
          int hw_error = 0;
          used_backend = "Metal GPU";
          stats.threads = 1U;
          if (verbose > 0) {
            printf("Solver: Metal GPU\n");
            fflush(stdout);
          }
          for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
            deps = nla_metal_lanczos_once(&matrix, &mctx, &rng_state, &mask,
                                          verbose, &stats, &hw_error);
            if (deps != NULL && mask != 0) break;
            free(deps);
            deps = NULL;
            if (hw_error) break;
          }
          nla_metal_ctx_destroy(&mctx);
          if (hw_error) {
            if (backend == MLZ_BACKEND_GPU) {
              nla_matrix_clear(&matrix);
              mlz_free_input(&inp);
              free(out_owned);
              mlz_croak("mat2dep: Metal GPU execution failed");
            }
            fprintf(stderr, "warning: Metal GPU error; falling back to CPU\n");
            deps = NULL;
            mask = 0;
            rng_state = seed;
            memset(&stats, 0, sizeof(stats));
          }
        } else {
          nla_metal_ctx_destroy(&mctx);
          if (backend == MLZ_BACKEND_GPU) {
            nla_matrix_clear(&matrix);
            mlz_free_input(&inp);
            free(out_owned);
            mlz_croak("mat2dep: Metal GPU unavailable or upload failed");
          }
        }
      }
#elif NLA_USE_VULKAN
      if (matrix.packed || matrix.dense_bits == NULL) {
        if (backend == MLZ_BACKEND_GPU) {
          nla_matrix_clear(&matrix);
          mlz_free_input(&inp);
          free(out_owned);
          mlz_croak("mat2dep: matrix too small for Vulkan GPU solver (use --cpu)");
        }
      } else {
        nla_vk_ctx_t vctx;
        if (nla_vk_init_device(&vctx, verbose) &&
            nla_vk_upload_matrix(&vctx, &matrix, verbose)) {
          int hw_error = 0;
          used_backend = "Vulkan GPU";
          stats.threads = 1U;
          if (verbose > 0) {
            printf("Solver: Vulkan GPU\n");
            fflush(stdout);
          }
          for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
            deps = nla_vk_lanczos_once(&matrix, &vctx, &rng_state, &mask,
                                       verbose, &stats, &hw_error);
            if (deps != NULL && mask != 0) break;
            free(deps);
            deps = NULL;
            if (hw_error) break;
          }
          nla_vk_ctx_destroy(&vctx);
          if (hw_error) {
            if (backend == MLZ_BACKEND_GPU) {
              nla_matrix_clear(&matrix);
              mlz_free_input(&inp);
              free(out_owned);
              mlz_croak("mat2dep: Vulkan GPU execution failed");
            }
            fprintf(stderr, "warning: Vulkan GPU error; falling back to CPU\n");
            deps = NULL;
            mask = 0;
            rng_state = seed;
            memset(&stats, 0, sizeof(stats));
          }
        } else {
          nla_vk_ctx_destroy(&vctx);
          if (backend == MLZ_BACKEND_GPU) {
            nla_matrix_clear(&matrix);
            mlz_free_input(&inp);
            free(out_owned);
            mlz_croak("mat2dep: Vulkan GPU unavailable or upload failed");
          }
        }
      }
#else
      if (backend == MLZ_BACKEND_GPU) {
        nla_matrix_clear(&matrix);
        mlz_free_input(&inp);
        free(out_owned);
        mlz_croak("mat2dep: built without GPU support");
      }
#endif
    }

    if (deps == NULL) {
      used_backend = "CPU";
#ifdef PSIQS
      matrix.pool = nla_pool_create(&matrix, eff_threads);
      if (matrix.pool != NULL)
        actual_threads = matrix.pool->nthreads;
#endif
      stats.threads = actual_threads;
      if (verbose > 0) {
        printf("Solver: CPU (%u thread%s)\n", actual_threads,
               actual_threads == 1U ? "" : "s");
        fflush(stdout);
      }
      for (attempt = 0; attempt < NLA_MAX_ATTEMPTS; attempt++) {
        deps = nla_block_lanczos_once(&matrix, &rng_state, &mask, verbose, &stats);
        if (deps != NULL && mask != 0) break;
        free(deps);
        deps = NULL;
      }
#ifdef PSIQS
      nla_pool_destroy(matrix.pool);
#endif
    }
    nla_matrix_clear(&matrix);
    mlz_free_input(&inp);
  }

  c_solve = mlz_cpu_s() - c_solve0;
  t_solve = mlz_wall_s() - t_solve0;

  if (deps == NULL || mask == 0) {
    free(deps);
    free(out_owned);
    mlz_croak("mat2dep: Lanczos failed to recover dependencies");
  }

  if (verify) {
    t_ver0 = mlz_wall_s();
    indep = mlz_verify_file(in_path, inp.fmt, inp.nrows, inp.dense_rows,
                            inp.ncols, deps, mask, &min_c, &max_c);
    t_ver = mlz_wall_s() - t_ver0;
  } else {
    uint32_t k;
    for (k = 0; k < 64U; k++)
      if (mask & (UINT64_C(1) << k))
        indep++;
  }

  mlz_write_dep_atomic(out_path, deps, inp.ncols, force);
  free(deps);

  printf("\nDone (%s): %.3fs wall, %.3fs CPU, %lu iterations, %u attempt(s), %.1f MiB peak RSS\n",
         used_backend, t_solve, c_solve, (unsigned long)stats.iterations,
         stats.attempts, (double)mlz_max_rss_bytes() / (1024.0 * 1024.0));
  if (verify)
    printf("Verified: %u independent null vectors (%u..%u cols/dep, checked in %.2fs)\n",
           indep, min_c, max_c, t_ver);
  else
    printf("Dependencies: %u slots (verification skipped)\n", indep);
  printf("Wrote: %s (%lu bytes)\n", out_path, (unsigned long)inp.ncols * 8UL);

  if (inp.fmt == MLZ_FMT_MSIEVE)
    mlz_print_finish_hint(out_path);
  free(out_owned);
  return 0;
}
