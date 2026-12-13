# msiqs

msiqs is a portable C implementation of the Self-Initializing Quadratic
Sieve for integer factoring, using GMP for large-integer arithmetic.
It began in Math::Prime::Util::GMP and is now developed independently.
Dana Jacobsen wrote it in late 2026, using OpenAI Codex to write parts
of the code, tests, and tools.

Both SIQS and the block Lanczos solver can be embedded in another C
project in addition to their use in the included standalone program.
Optional pthreads accelerate both relation collection and block Lanczos
linear algebra.  The sieve and matrix solvers use portable C without
hand-written assembly or explicit SIMD intrinsics.

The included dmsiqs program supports distributed sieving across multiple
machines using standard TCP sockets.  Workers can join or leave during
collection, and the factoring host performs the final linear algebra.
The largest input successfully factored with dmsiqs so far is RSA-140 (140 decimal digits, 463 bits).

## Installation and use

Building requires a C compiler and GMP (6.2 or newer recommended).
The Makefile uses Perl.  The direct compiler command requires only
a C compiler and GMP.

### Standalone program

From the repository root:

```sh
make
./msiqs 22095311209999409685885162322219
```

With a pthread build, request eight workers and periodic progress reports:

```sh
./msiqs -t 8 -vv 22095311209999409685885162322219
```

The Makefile detects pthread support automatically.  The default is one
factoring thread, and very small inputs may stay serial even when more
are requested.  `-v` shows the policy range, sieve parameters, collection
and solve timings, and the outcome of each solve. Collection summaries give
accepted originals per second for the round.
`-vv` adds roughly minute-by-minute progress during collection and long
Lanczos runs. Collection reports start with the elapsed time and, when
available, an estimated total collection time for the current round.
They show LP-free relations ready for the matrix and all accepted originals
(`orig`).
Use `-vvv` for the policy name, the work-based collection trace, and
detailed tuning, LP, and solver diagnostics. Use `-vvvv` to trace
matrix readiness checks during collection.
With no integers on the command line, `msiqs` reads whitespace or newline
separated inputs from stdin.
See [build and API notes](docs/IMPLEMENTATION.md#build-and-api-notes) for
compiler options and serial-only builds.

Three-large-prime collection is selected automatically for post-trial
cofactors of 361 bits and larger.  Smaller cofactors use the ordinary policies.

The command-line options override that selection:

```sh
./msiqs --2lp -t 8 -vv INTEGER
./msiqs --3lp -t 8 -vv INTEGER
```

`--2lp` forces the ordinary policies for post-trial cofactors through
512 bits. `--3lp` selects the separate `3lp_...` policy table for cofactors
of 270 through 596 bits. Smaller cofactors use the ordinary policies.
Recovery policies and internal cofactor-splitter calls retain their
existing selection.

For large inputs, `--2lp` can reduce peak memory.  Factoring may take longer.

3LP uses batch GCDs and shared large-prime combination before constructing
the factor-base matrix.  Pthread builds enable residual-first screening by
default and recover exact factor vectors only for accepted records.
The batch cutoff trades some relation yield for memory.
Use `-vv` for collection progress and `-vvv` for diagnostic counts, including
the pending queue and batch statistics when collecting 3LP locally.
`make check-3lp` runs the component checks. `make check-3lp-integration` also
factors a 270-bit semiprime, interrupts and resumes a journal,
and verifies every saved relation and completed replay.

### Distributed collection

Build the distributed program with `make dmsiqs`. The [dmsiqs guide](DMSIQS.md)
covers workers, coordinator discovery, SSH forwarding, and the Axion tools.

### Local journals

To save relation collection and resume it later, use an optional journal:

```sh
./msiqs -t 8 --journal job.journal 22095311209999409685885162322219
./msiqs -t 8 --journal job.journal
python3 tools/journal-info.py --follow --eta job.journal
```

The [journal guide](docs/JOURNAL.md) describes restart behavior, inspection and
the file format. Journalling is off unless requested. On restart, the journal
supplies the LP mode and resolved SIQS parameters for the saved attempt.
This release reads and writes version 2 journals.

### Embedding in C

The independent [embedded package](embedded/README.md) supplies a frozen,
serial GMP-based SIQS, a GMP-free TinySIQS128, and GF(2) matrix solvers,
with build and API instructions. Updates are manual.

The [matrix solvers](docs/LANCZOS-USE.md) can also be embedded independently,
without GMP, and are not tied to this SIQS implementation.

## SIQS Performance at a glance

All runs used the built-in SIQS parameter policies, with no per-input tuning.

Representative approximate timing results on an Apple M5 Max, using
multiple balanced semiprimes and a December 2026 SIQS build.

| Decimal digits | Median time <br> 1 thread | Median time <br> 8 threads | Peak RSS <br> 1 thread |
| ---: | ---: | ---: | ---: |
| 30 | 0.52 ms | 0.45 ms | 3.5 MiB |
| 40 | 3.6 ms | 1.3 ms | 3.7 MiB |
| 60 | 0.28 s | 0.053 s | 13 MiB |
| 80 | 23 s | 3.7 s | 62 MiB |
| 100 | 23 min | 4 min | 430 MiB |

With 8 threads on a 2021 MacBook M1 Pro, RSA-100 completed in 4m 3.8s,
RSA-110 in 36m 46s.  With 18 threads on a 2026 MacBook M5 Max they are
respectively 2m 5.7s and 17m 58s.

December 2026 timing results on two larger configurations:

msiqs ran with 48 threads on a 48-core AMD EPYC 9B45 (Turin, Zen 5, 4.1 GHz).

dmsiqs ran with eight 64-core Axion instances as sieve workers.
A MacBook M5 Max contributed another 16 sieve threads and acted as the host,
handling coordination, journaling, and linear algebra.

| Input    | Bits  | AMD 48T<br>wall | AMD 48T<br>Core-hours | Distributed<br>wall | Distributed<br>Core-hours |
| :---:    | ---:  | ---:            | ---:                  | ---:                | ---: |
| RSA-100  |  330  |           31.7s |       0.40            |               9.33s |     0.93 |
| RSA-110  |  364  |        5m 10s   |       3.8             |           1m 10.7s  |     7.69 |
| RSA-120  |  397  |       32m  6s   |      24.5             |           7m 25.0s  |    48.91 |
| RSA-130  |  430  |    3h 41m       |     175               |          39m 17.4s  |   274.16 |
| RSA-140  |  463  |             —   |         —             |       5h 32m 6s     |  2704.61 |

On 48-core AMD EPYC 9B45 instances, msiqs had shorter wall times than
YAFU main (Nov 20, Dec 4) on RSA-100 through RSA-130.
For RSA-110 through RSA-130, msiqs' default policy is 3LP, while
YAFU defaults to 2LP for all of these input sizes.

As of December 2026, the distributed runs had lower wall times than the
[published cuda-mpqs results](https://github.com/drjanosch42/cuda-mpqs#performance) for RSA-100 through RSA-140.
See the [distributed benchmark results](DMSIQS.md#distributed-benchmark-results) for additional details, including
matrix sizes and Lanczos timings.

Older benchmarks including comparisons with multiple other packages can be seen in the [benchmarks document](docs/BENCHMARKS.md).

### Supported range

The `msiqs` and `dmsiqs` policies cover post-trial cofactors through 596 bits.
The 513–596-bit band uses 3-LP and starts from the 512-bit policy
coefficients. Complete factorizations have been verified through 430 bits
with `msiqs` and 463 bits (RSA-140) with `dmsiqs`. Larger inputs have had
component testing. The design expectation of msiqs is to factor all composite
inputs within its size range. Composites with multiple factors are usually
fully factored, but this is not guaranteed.

msiqs implements the Self-Initializing Quadratic Sieve, using small ECM
internally to split relation cofactors.  It does not offer general-purpose
ECM or NFS factoring, which can be more practical choices for some inputs.
While it works well from 1 to at least 430 bits, typically SIQS is one part
of a generic factoring package, as in a general-purpose factoring routine, or in
[YAFU](http://sourceforge.net/projects/yafu/).

## Further reading

- [implementation details](docs/IMPLEMENTATION.md)
- [evolution and history](docs/EVOLUTION.md)
- [benchmark comparisons and methodology](docs/BENCHMARKS.md)
- [benchmark graphs](docs/graphs/).

## Checks and license

`make check` runs the SIQS checks, including the shared large-prime combiner
and the 3LP component checks. Additional targets are
`make check-embedded`, `make check-pr32`, `make check-autotune`,
`make check-journal`, and `make check-3lp-integration`. Developer checks use
core Perl and Python 3.

Current sources are [MIT licensed](LICENSE). See [source history](docs/history/README.md)
for the extraction, original commit maps, and historical notices.
