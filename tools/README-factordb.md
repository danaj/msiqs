# FactorDB worker

`factordb.py` fetches composite inputs from FactorDB, factors them locally,
and submits verified results. It uses the Python 3 standard library and calls
the selected factoring executable.

## Configuration

From the msiqs repository root, copy the example configuration.

```sh
cp tools/factordb.example.json factordb.json
```

Set `fdb_user_token` to your 32-character FactorDB API token, or use the
`FDB_USER_TOKEN` environment variable to override that field. You can select a
different configuration file with `--config`. Executable paths and `work_dir` in
the configuration are relative to the configuration file. The example's
`_comments` object holds notes ignored by the worker.

| `method` | Executable setting | Default `mode` |
| --- | --- | --- |
| `msiqs` | `exec_msiqs` | `new` |
| `yafu` | `exec_yafu` | `new` |
| `mpu` | `exec_mpu` | `parallel` |

Set `mode` in the JSON configuration or override it with `--mode`. Leaving
it out selects the default for the method in use, including when you switch
methods with `--method`.

| `mode` | Behavior with `--threads 8` |
| --- | --- |
| `new` | Start a new eight-thread process for each input, one input at a time. |
| `persistent` | Reuse one eight-thread process for successive inputs. |
| `parallel` | Run up to eight single-threaded processes, giving the next input to each available worker. |

Persistent processes can handle multiple batches. For `parallel`, queue
at least as many inputs as workers to keep them busy. MPU handles one
thread per process, so use `--threads 1` with `new` or `persistent`.
Only multithreaded msiqs jobs require a pthread build.

Each YAFU process has its own temporary directory and uses `yafu.ini` from
beside the executable when present. Relative paths to external factoring tools
and NFS parameters resolve from that file's directory. The worker omits
`one`, `pretest`, and factor-count and factor-size stop conditions from its
temporary copy so YAFU can finish factoring. It preserves pretest tuning
and time limits. The installed file stays unchanged.

YAFU's `persistent` and `parallel` modes read one JSON record per input
using `-jsonlog` and a POSIX FIFO. On Windows use `new` or run the worker
and Linux YAFU under WSL. In every mode, the worker sends any remaining
composite cofactors back to YAFU. It reports the original input only once
all factors are classified as prime or probable prime and their product
matches the input. If YAFU cannot split a cofactor, the original input
stays queued for a later run.

To use `mpu`, build the executable against a Math-Prime-Util-GMP source checkout.

```sh
python3 tools/build-factordb-batch-worker.py --mpu-src ../Math-Prime-Util-GMP
```

## Running a worker

Run one batch with the configured method, or choose a method on the command line.
The worker prints the active settings at startup. Compact output is the
default. Existing commands with `--compact` still work.

```text
msiqs parallel 16 threads, digits 73-90, batch size 160
Work: C74 C73 C74 S120 C74 C74
```

`C74` marks the start of a 74-digit job. `S120` means FactorDB acknowledged
all 120 results in a background report, even if it took several HTTP requests.
Use `-v` or `--verbose` for individual inputs, full factorizations, job times
and report timings. Both modes show retries, errors, batch timings and details
of any final submission.

```sh
python3 tools/factordb.py --once
python3 tools/factordb.py --method yafu --mode parallel --threads 16 --once
python3 tools/factordb.py --method msiqs --mode persistent --threads 8 -v
python3 tools/factordb.py --method mpu --threads 8 --min-digits 19 --max-digits 50
```

To finish the saved queue without downloading any more work, run

```sh
python3 tools/factordb.py --drain
```

`--drain` submits pending results first, then factors **all queued inputs**,
including sizes outside the current digit limits. It submits after each timed
batch and exits when the queue is empty. The usual `STOP` file still applies.
Use `--once` for a single batch, which can fetch work if the queue has no
eligible inputs. The two options are mutually exclusive.

With the default `run` command, the worker resumes its saved queue. Each fetch
requests enough composites to fill `batch_size` in one [FactorDB download](https://factordb.com/api.php).
For a range, `random_last` starts at `min_digits`, takes the smaller sizes
first, and randomly samples the final digit size needed to fill the batch.
FactorDB accepts only a lower bound in this mode, so the worker skips results
above `max_digits`. When both limits are equal, the worker uses `random` to
request only that exact size.

The worker saves valid, previously unseen inputs in ascending order. If
FactorDB returns a partial batch, the worker processes the available inputs
and submits the results before fetching again.

`Fetched` counts inputs returned before filtering. The queue count covers the
configured digit range. A suffix such as `(+12 out of range)` counts saved
inputs outside that range. Downloads taking over two seconds show elapsed
time, including retries and excluding any delay before the first request.

`batch_time` limits how long the worker starts jobs in a factoring batch.
Jobs already running finish first. Zero allows every job in the batch to start.
After an underfilled fetch, `short_download_delay` sets the minimum interval
before the next fetch. Factoring and submission count toward it. The default
is 3 seconds and can be overridden with `--short-download-delay`.

You can fetch or submit saved results as separate operations.

```sh
python3 tools/factordb.py fetch
python3 tools/factordb.py submit
```

To stop a continuous run, create a `STOP` file in its work directory. The
worker finishes active jobs and submits their results. Remove the file before
resuming.

```sh
touch factordb-work/STOP
```

The work directory defaults to `factordb-work`. It stores queued inputs,
pending factors, and recently acknowledged inputs in `state.json`. The worker
checks the factor product and retains multiplicities before submission.

## Reporting while factoring

`batch_size` controls how much work to queue and defaults to 160.
`report_interval` defaults to 60 seconds. The first interval starts when
factoring begins. Once it elapses, the worker can send a background report
as soon as it has at least one result. The next interval starts when that
report starts. Set `report_interval` to zero to disable background reports.

`report_batch_size` caps each HTTP POST at 800 results by default (range
1–1,000). Reaching this count does not trigger a report. For example, if
1,500 results are ready at the interval, the worker sends 800 then 700
while factoring continues. New completions wait for the next report.

The final submission shows how many results remain and, when applicable,
how many FactorDB already acknowledged in the background.

```text
Submitting 127 factorizations (2273 sent async).
Submitted 127 in 1.8s (batch total 5 POSTs, 2401 RPCs).
2400 total: 800 small, 513 uncr (24 noID), 1087 credited.
```

The time covers the final submission. The totals include all HTTP POSTs and
RPCs attempted during the batch, including the download, background reports
and retries. A download counts as one RPC per attempt and a report counts as
one RPC per result per attempt. If a download feeds several factoring batches,
only the first includes the download. Counts reset after the final submission.

The last line counts each acknowledged input once, including background
reports. An input counts as `credited` even if several factors earned credit.
Under [FactorDB's credit rules](https://factordb.com/api.php), the smaller
side of a split must be a prime or probable prime of at least 30 digits.
`small` means none of the supplied factors could meet that size requirement
as the smaller side. The remaining inputs with no credit count as `uncr`.
Of those, `noID` counts replies that explicitly list no newly created IDs.
This alone cannot tell who reported a factor first. If a reply lacks enough
detail to classify an input, the line also shows an `unknown` count.

Only one HTTP request runs at a time. The worker reuses the connection
across a report's POSTs and closes it after the background report. It saves
each acknowledgment before sending the next chunk and retries transient
failures after `sleepseconds`. On restart, `submit` resumes from saved results.

At the end of a factoring batch the worker finishes any report in progress
and submits remaining results without waiting for the interval. It does this
before fetching more work or exiting, including with `--once`, `--drain`
and the `STOP` file.

`http_timeout` defaults to 30 seconds and covers connection setup, request
sends, and download replies. `http_report_timeout` covers reads of report
replies and defaults to 180 seconds, or `http_timeout` if that is higher.
Set `http_report_timeout` in the JSON config to give slow report batches
more time. A read timeout closes the connection, and the next attempt
uses a new one.
