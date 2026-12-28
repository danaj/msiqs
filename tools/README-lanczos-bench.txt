BLOCK-LANCZOS SCALING BENCHMARK
==============================

Build and run commands below assume the repository root.

Build only (does not run a large benchmark):
  make bench-lanczos

Or compile directly with a C compiler:
  cc -O3 -march=native -falign-loops=32 -DPSIQS -pthread \
    -o bench-lanczos tools/lanczos-bench.c -lm

The benchmark and solver have no GMP or SIQS host-adapter dependency.
Diagnostic verbosity is passed explicitly. Requires POSIX pthreads,
clock_gettime(CLOCK_MONOTONIC), and getrusage.

Example full-size run using the production thread policy:
  ./bench-lanczos --max-threads 64 --repeat 3 --output lanczos-110.tsv

To measure forced worker counts beyond the policy's selected limits:
  ./bench-lanczos --force-threads --max-threads 64 --repeat 3 --output lanczos-forced.tsv

To run exact thread counts on a realistic preset (no serial solve required):
  ./bench-lanczos --preset rsa120 --threads 8,16 --repeat 3

Quick functional/small scaling check:
  ./bench-lanczos --rows 33000 --max-threads 8 --output lanczos-small.tsv

Thread selection: --max-threads N sweeps 1, 2, 4, 8, ... up to N (including
the exact maximum if not a power of two). Alternatively, --threads LIST runs
exact comma-separated thread counts (e.g. --threads 16 or --threads 8,16);
it cannot be combined with --max-threads. On Apple Silicon (macOS arm64,
NLA_VBITS=128) and Linux with Vulkan (NLA_VBITS=128), --gpu (aliases --metal,
--vulkan) benchmarks the pure-C GPU solver (alone if neither --threads nor
--max-threads is given, or appended alongside CPU counts with bit-for-bit
verification against CPU; --output TSV records 0 for requested_threads and
effective_threads on GPU rows); --nogpu (aliases --nometal, --novulkan)
explicitly disables GPU benchmarking. Counts include the caller,
as in the production solver. Repeated sweeps alternate ascending/descending order;
the summary gives median, min/max, median CPU, and wall speedup against the
serial median (or "-" if 1 thread was not run). TSV records every solve and
is flushed after each result. Existing output files are not replaced.
--verbose adds the solver's iteration diagnostics. --help lists all options.

The tool defaults to 183590 rows and 183654 columns (with --weight fitted to
--rows automatically when omitted). Named presets (--preset rsa100, rsa110,
rsa120, rsa130, rsa140, rsa150) select observed reduced-matrix dimensions and
mean entries/column; explicit --rows, --weight, or --head override a preset.

Generator v3 models real SIQS 2LP and 3LP reduced matrices observed in the
captured RSA-100..140 matrices:
  - Ultra-dense head rows 0..47 tapering from 50% down to the plateau level.
  - A flat A-factor prime plateau on rows 48..head-1, with default width
    ~1.7*sqrt(rows) (~487 at RSA-100, ~668 at RSA-110, ~1043 at RSA-120,
    ~1401 at RSA-130, ~1775 at RSA-140) and mod-2 parity saturation
    p(m) = 0.5*(1 - exp(-l*m)), placing ~62% of entries in [0..head) for 2LP
    and ~48% for 3LP so multi-slab dense packing ratios match real solves.
  - A 1/r logarithmic-bucket sparse tail on rows head..rows-1 (with 1/16
    uniform hits and two deterministic coverage hits per column so every tail
    row has degree >= 2).
  - Column-weight skew blending 2LP (SD/mean ~0.57 at weight <= 100) into
    heavy-tailed 3LP cycle lengths (SD/mean ~1.15 at weight >= 250).

--weight specifies the target mean total entries per column; when omitted
without a preset, it is piecewise-linearly fitted from --rows against captured
2LP/3LP matrices (40 at 10k, 58 at 33k, 72 at 82k, 306 at 155k, 360 at 376k,
502 at 679k, 661 at 1.09M, 870 at 1.44M). --head overrides the head+plateau
width, and --seed generates another matrix. Columns are generated in parallel
using independent per-column SplitMix64 streams and sorted identically to
la_reduce_matrix, so output is deterministic for a given seed regardless of
generation thread count. Generation is not timed.

The log identifies generator v3 and reports generation time, column-weight
range and SD/mean, and ranked incidence in rows 0..47, 48..111, and 48..head-1.
Synthetic results track real solver wall times closely across 2LP and 3LP
sizes; --matrix supplies exact real workloads for checking conclusions.

Timed work includes the normal matrix conversion, pool creation, complete
block-Lanczos iteration, dependency extraction/verification inside the solver,
retries, and pool/storage teardown. It does not include matrix generation or
the harness's independent validation. Each solve uses identical matrix data
and the fixed SplitMix64 seed 0x83d2e5b79a4c610f. The local RNG state advances
across solver retries. Outside the timer, the harness checks A*X=0, nonempty and
independent dependency lanes, and bit-for-bit equality with a reference using
the same internal matrix format. Packed and unpacked solves may return
different valid dependencies. This finds dependencies, not integer factors.

The harness includes lanczos.c to observe actual thread count and execute its
unchanged private recurrence. Its small setup/retry wrapper mirrors the public
entry point. No production sources, algorithms, or pool policies are changed.
By default the harness applies the production size/entry-count policy, which
selects at most 64 workers. --force-threads bypasses that policy and selects
unpacked format for parallel solves, including matrices below the serial
packing cutoff. Serial solves use the architecture's normal packing cutoff:
zero on x86 and 18432 columns otherwise, overrideable at compilation with
-DNLA_PACK_MAX_COLS=N. Small matrices also avoid conversion overhead.
The harness defaults NLA_MAX_THREADS to 256 so --force-threads can explore
higher counts; the production pool's configurable hard limit remains 64.
Override the harness cap at compilation with -DNLA_MAX_THREADS=N if desired.
Out-of-range requests are rejected. Actual pool size is recorded. A request
limited to one worker is marked serial, and a lower parallel count is marked
capped. Failed pool creation also falls back to serial. A summary actual count
of zero means pool size varied between repeats; consult the per-solve TSV.

These are solver scaling results, not predictions of overall factoring time.
Synthetic matrices cannot capture every QS incidence/rank/cache peculiarity.
For a reliable choice, use several seeds/densities on the target hardware,
with no competing work. On smaller pools, each solver worker allocates a
private row buffer (at the default size, roughly 2.8 MiB per worker at
NLA_VBITS=128 in addition to shared matrix/solver storage). Once a pool uses at
least 2 threads and those private row buffers would reach 8 MiB (e.g., 4+
threads on the default size, or larger matrices), the solver instead builds a
transposed CSR copy (using hybrid uint16_t/uint32_t slab CSC and CSR on large
matrices unless disabled with -DNLA_USE_U16_SLABS=0) unless CSR is disabled
with -DNLA_USE_CSR=0 or capped with -DNLA_CSR_MAX_BYTES=N. Oversubscribed CPUs and
NUMA placement can strongly change results. The tool does not pin threads. The
reported speedup uses the serial median, which can use a different format;
absolute wall times are the primary comparison for choosing the fastest solve.

Exact reduced matrices
----------------------

Use --matrix FILE to benchmark actual reduced columns without generation:
  ./bench-lanczos --matrix /private/tmp/d80-s1.matrix --max-threads 8 --repeat 3 --output real-matrix.tsv

--matrix rejects explicit --preset, --rows, --weight, --head, and --seed.
Existing --max-threads, --threads, --force-threads, --repeat, --output,
--write-dep, and --verbose options remain available. --write-dep FILE writes
the first verified dependency block in msieve's .dep format (ncols little-endian
uint64 values, no header), suitable for external null-space verification or
msieve square-root consumption.
The stored row and column counts are used exactly, including empty rows and
column counts that differ from rows + 64. Columns retain their supplied order,
weights, original identifiers, and repeated indices. The solver still uses
its fixed RNG seed and independently verifies all dependency vectors.

LCMAT001 is a regular binary file: eight ASCII bytes LCMAT001, followed by
little-endian uint32 row count, column count, and dense-row count (must be zero).
Each ordered column contains uint32 weight, original column identifier, then
weight uint32 row indices. Dimensions must be nonzero; indices must be less
than the row count. Invalid magic, bitmap rows, allocation-size overflow,
truncation, and trailing bytes are rejected before solving. This is the output
format of the disposable reduced-matrix capture tools; no journal replay or
SIQS work is performed by this benchmark.

Loading and hashing happen before solver timers. The log records the path,
exact dimensions, entry count, and FNV-1a 64-bit hash of every input byte.
TSV target_weight, head, and seed are zero for --matrix inputs because these
synthetic-generation parameters do not apply.
