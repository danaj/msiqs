# Using the GF(2) matrix solvers

The interfaces below apply to both the frozen embedded edition and the
main project. Build examples use the embedded edition unless stated otherwise.

The solvers find subsets of matrix columns whose XOR is zero. They return
dependencies, which a factoring program can use in its square-root step.
They can also be used for binary matrices unrelated to factoring.

Compile lanczos.c with lanczos.h and ptypes.h alongside it. No GMP, libm,
128-bit type, initialization, or shutdown call is needed. For a host program
my-nullspace.c, build from the repository root with:

```sh
cc -O3 -Iembedded -o my-nullspace my-nullspace.c embedded/lanczos.c
```

## Matrix representation

Include `lanczos.h`, which defines each column as:

```c
typedef struct {
  uint32_t *data;
  uint32_t weight;
  uint32_t orig;
} la_col_t;
```

For the ordinary format, `data[0..weight-1]` contains the row indices where
that column has a one. Each index must be less than `nrows`, and occur only
once in that column. Reduce integer entries modulo two first. Sorting the
indices is useful but not required. An empty column has weight zero and may
have `data = NULL`. Row and column counts must fit in `uint32_t`.

`orig` identifies the original column; initialize it to the column number
if using the optional reducer. Solver results follow the supplied column
array's order, rather than `orig` order.

The solvers leave the columns and their data unchanged. Keep them alive
until the call returns; they may be static, stack, or heap allocations.
Separate calls can run concurrently with their own result and mask storage,
and may share an immutable input matrix.

## Calling a solver

Given `unsigned long nrows, ncols` and a `la_col_t *cols`:

```c
uint64_t mask = 0;
uint64_t seed = UINT64_C(0x83d2e5b79a4c610f);
uint64_t *deps = la_block_lanczos(nrows, 0, ncols, cols, seed, &mask, 0);
```

The second argument, `dense_rows`, is zero for ordinary row lists. The final
argument is verbosity: zero is quiet, with increasing diagnostics through
level three. Dense elimination has no verbosity argument.

For dense elimination, replace the call with:

```c
uint64_t *deps = la_dense_nullspace(nrows, ncols, cols, &mask);
```

For another Lanczos dependency sample, use `la_block_lanczos_wide` with the
same arguments as ordinary Lanczos. It retains all rows during iteration,
including frequent rows that the ordinary solver may defer until recovery.
It uses the same result format and does not guarantee more dependencies.
Free an earlier result before replacing it with another solver's output.

Choose the solver explicitly. SIQS uses dense elimination through 1536
reduced columns, then Lanczos; that measured crossover is not a correctness
limit or necessarily the best setting for another application. Dense
elimination returns up to 64 independent dependencies. Lanczos returns a
sample of up to 64, rather than the complete nullspace. Any seed is valid,
including zero; Lanczos uses a private SplitMix64 state across retries.

## Reading and releasing dependencies

A successful result contains `ncols` words. Bit `d` of `deps[c]` says whether
column `c` participates in dependency `d`. The set bits in `mask` identify
the valid dependencies:

```c
if (deps != NULL && mask != 0) {
  for (unsigned int d = 0; d < 64; d++) {
    if (!(mask & (UINT64_C(1) << d))) continue;
    printf("dependency %u:", d);
    for (unsigned long c = 0; c < ncols; c++)
      if (la_get_null_entry(deps, c, d)) printf(" %lu", c);
    putchar('\n');
  }
}
free(deps);
```

This example needs stdio.h and stdlib.h. Use ordinary `free` with a compatible
C runtime. The caller still owns the input column array and its data.
Returned dependencies are checked against the matrix; in a factoring
application, a valid dependency can still produce only trivial factors.

`NULL` with `mask = 0` means no dependencies were returned, not proof that
the nullspace is empty. Try another seed or solver, or collect more relations,
with a bound on retries. Dense elimination can also return NULL on allocation
or size failure. Other allocation/invariant failures use ptypes.h's fatal
handler; a NULL return is not a general allocation-error contract.

## Optional matrix reduction

```c
la_reduce_matrix(&nrows, &ncols, cols, 0);
```

The reducer is tailored to factoring: it peels singleton rows and trims
heavy excess columns. Trimming can discard dependencies, so skip it when
the full nullspace of a general matrix is needed.

Unlike the solvers, reduction modifies the column array and frees discarded
columns' data. Each column's data must be a separate allocation compatible
with `free`; do not pass stack arrays, static data, or slices of one shared
allocation. It compacts surviving columns into `cols[0..ncols-1]` and sets
trailing data pointers to NULL. The caller frees the surviving data and
column array when finished.

`ncols` is updated, but `nrows` remains the original row-index bound; rows
are not renumbered. Do not replace it with the printed active-row count.
Distinct `orig` values preserve the mapping: after solving, column `c` in
the result corresponds to original column `cols[c].orig`. Never reduce a
matrix while another call is using it.

## Packed dense rows

Lanczos also accepts a packed dense head when `dense_rows > 0`. After each
column's `weight` sparse row indices, append `ceil(dense_rows / 32)` uint32_t
words. Bit `r % 32` in word `r / 32` describes row `r`, for rows below
`dense_rows`. Sparse indices must then be at least `dense_rows`, and unused
high bits in the final packed word must be zero. `dense_rows` must not
exceed `nrows`.

Ordinary, wide, and threaded Lanczos accept this format. Dense elimination
and the reducer do not; expand the packed head into explicit row indices
before calling either. This is separate from automatic internal packing.

## Parallel Lanczos from the main project

Use the main project's lanczos.c, lanczos.h, ptypes.h, planczos_inc.c,
mlanczos_inc.c, vlanczos_inc.c, and vlanczos_spv.inc.h, compiling caller and
solver with `-DPSIQS -pthread`. Do not compile the `*_inc.c` files separately.
Serial builds using the main project's lanczos.c also include mlanczos_inc.c
on macOS arm64 (unless `-DNLA_USE_METAL=0`) and vlanczos_inc.c on modern Linux
(unless `-DNLA_USE_VULKAN=0`). No GMP, libm, Xcode, Objective-C, Vulkan SDK,
`-framework`, or `-lvulkan` linker flags are needed. The serial entry points
remain available, and the threaded call is:

```c
uint64_t *deps = la_block_lanczos_threaded(nrows, 0, ncols, cols, seed, &mask, 0, 0, 4);
```

The last arguments are `retain_all_rows`, verbosity, and total threads.
Set `retain_all_rows = 1` for the wide behavior. The count includes the
calling thread; workers are joined before the call returns. Each call owns
its pool, so concurrent calls can oversubscribe CPU and memory.

The size/entry-count policy caps requests at 1, 4, 8, 16, 32, 48, or 64
workers; the requested count remains an upper bound. For example, a request
for 2 can select 2 workers. Worker selection precedes internal format
selection. The solver defaults to 128-bit block Lanczos (`-DNLA_VBITS=128`,
with 64 deferred post rows recovering up to 64 independent dependencies in
the same `uint64_t` return format); compile with `-DNLA_VBITS=64` (32 post
rows) for the 64-bit block width. Serial packing defaults to disabled on x86
and a cutoff of 18432 columns otherwise; `-DNLA_PACK_MAX_COLS=N` overrides
that cutoff. Parallel solves use the unpacked format. For unpacked matrices,
the solver also dynamically bit-packs additional 64-row dense slabs beyond
the first 64 iteration rows while slab occupancy stays at least
`1 / NLA_DENSE_MIN_OCC_DENOM` (default 9, ~11.1%), capped at
`ncols / NLA_DENSE_COLS_PER_SLAB` slabs (default 8192 columns per slab at
`NLA_VBITS=128`, 4096 at `NLA_VBITS=64`); set `-DNLA_DENSE_MIN_OCC_DENOM=0`
to keep a single 64-row slab. Failed pool setup falls back to serial
execution.

The first column counts selecting each cap are:

| Default | 4 workers | 8 workers | 16 workers | 32 workers | 48 workers | 64 workers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| x86 | 6144 | 12288 | 49152 | 131072 | 327680 | 524288 |
| Other | 6144 | 24576 | 49152 | 131072 | 327680 | 524288 |

Smaller matrices select one worker. Other targets also select one worker
at 450000 entries or fewer. On x86, matrices with 8192–12287 columns and
at least 900000 entries select the 8-worker cap early. Entries count original
sparse indices and set dense-head bits. These are coarse measured defaults;
the larger 16/32/48/64-worker steps come from AMD/ARM large-matrix measurements.

The pool's additional hard limit is `NLA_MAX_THREADS`, normally 64; override
it when compiling the solver if needed. On smaller pools, each thread allocates
roughly `16 * nrows` bytes (`8 * nrows` at `NLA_VBITS=64`) of private row
scratch for scatter-and-reduce forward multiplies. Once a pool uses at least
`NLA_CSR_MIN_THREADS` (default 2) and those private row buffers would reach
`NLA_CSR_MIN_ROW_BYTES` (default 8 MiB, roughly 65k rows/columns at 8 threads,
131k at 4 threads, or 262k at 2 threads with 128-bit vectors), the pool instead
builds a transposed CSR copy so forward SpMV gathers disjoint rows directly
without private row scratch or a reduction barrier, falling back to scatter
automatically if allocation fails.

For large unpacked matrices (`sparse_rows > NLA_U16_SLAB_SIZE`, default 32768
at `NLA_VBITS=128` or 65535 at `NLA_VBITS=64`), the solver automatically uses
hybrid `uint16_t`-head / `uint32_t`-tail CSC: leading slabs averaging at least
`NLA_U16_CSC_SLAB_MIN_AVG` entries/column (default 16) stay in L2-resident
`uint16_t` slabs while sparser trailing slabs collapse into one flat `uint32_t`
tail pass. Setting `-DNLA_U16_CSC_SLAB_MIN_AVG=0` keeps all slabs in `uint16_t`
when average sparse entries per `(slab, column)` reach `NLA_U16_CSC_MIN_AVG`
(default 2 at slab size `<= 32768`, 4 otherwise). Likewise, the transposed CSR
copy puts high-degree rows (`degree >= NLA_U16_CSR_MIN_SLAB_ENTRIES *
col_slabs`, default 16 entries per column slab) into `uint16_t` column slabs
while keeping low-degree sparse tail rows in `uint32_t` CSR. Both keep active
vector slices at 512 KiB (L2-resident) while substantially cutting sparse
CSR+CSC memory. Compile with `-DNLA_USE_U16_SLABS=0` to keep plain `uint32_t`
CSC/CSR, `-DNLA_USE_CSR=0` to disable the CSR copy (scatter fallback is capped
at 24 workers), or `-DNLA_CSR_MAX_BYTES=N` to cap the CSR allocation before
falling back to scatter. On multi-million-row matrices (once the `uint32_t`
tail exceeds `NLA_U32_STRIPE_MIN_ELEMS`, default 1048576 = 16 MiB at
`NLA_VBITS=128`), the `uint32_t` CSC and CSR tails are 1D-striped in chunks of
`NLA_U32_STRIPE_ELEMS` elements (default 524288 = 8 MiB, capped so each stripe
averages at least `NLA_U32_STRIPE_MIN_AVG` = 2 entries per row/column) so
random vector gathers stay L2/L3-resident; set `-DNLA_U32_STRIPE_ELEMS=0` to
disable striping.

On Apple Silicon (macOS arm64, `NLA_VBITS=128`), `mlanczos_inc.c` adds an
automatic pure-C Metal GPU backend (loaded dynamically via `dlopen` with no
Xcode, Objective-C, or `-framework` linker flags), falling back silently to
CPU if no Metal GPU is available or if any GPU operation fails. Auto-dispatch
is chip-aware via `machdep.cpu.brand_string`: Max/Ultra (or unrecognized)
chips use Metal from `NLA_METAL_MIN_COLS` columns (default 49152), Pro chips
from `NLA_METAL_MIN_COLS_PRO` (default 98304) when using 4+ CPU threads (or
`NLA_METAL_MIN_COLS` below 4 threads), and base M-series chips keep 4+ thread
solves on CPU while using Metal from `NLA_METAL_MIN_COLS` below 4 threads.
Disable at compile time with `-DNLA_USE_METAL=0` or at runtime with
`SIQS_LANCZOS_NO_METAL=1` (or force it for any matrix with
`SIQS_LANCZOS_METAL=1`).

On Linux (`NLA_VBITS=128`, 64-bit little-endian, glibc ≥ 2.34 or musl),
`vlanczos_inc.c` compiles in a pure-C Vulkan Compute GPU backend (loaded
dynamically via `dlopen` of `libvulkan.so.1` with precompiled SPIR-V shaders
in `vlanczos_spv.inc.h`, rebuilt from `tools/vk-shaders/*.comp` via
`tools/vk-shaders/build-spv.sh`). Because Linux integrated GPU performance
varies widely, the Vulkan backend is **opt-in at runtime** (leaving CPU-only
and weak-iGPU systems untouched by default): set `SIQS_LANCZOS_VULKAN=1` or
`SIQS_LANCZOS_GPU=1` to enable it for matrices of at least
`NLA_VULKAN_MIN_COLS` columns (default 65536), or `=force` for any unpacked
matrix (or pass `--gpu` / `--vulkan` in `bench-lanczos`). It prefers discrete
then integrated GPUs, ignores CPU/software devices such as `llvmpipe`, uses
Vulkan 1.3 `subgroupSizeControl` (`wave32`) when available, and falls back
silently to CPU if no compatible Vulkan GPU is present or any GPU operation
fails. Disable at compile time with `-DNLA_USE_VULKAN=0` or at runtime with
`SIQS_LANCZOS_NO_VULKAN=1` / `SIQS_LANCZOS_NO_GPU=1`. For scaling
measurements, see [the Lanczos benchmark](../tools/README-lanczos-bench.txt).
