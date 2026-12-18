#!/usr/bin/env python3
"""Fetch FactorDB work, factor a batch, and report verified partitions.

Adapted from James Heinrich's factordb.php (2026-10-24).
Uses Python's standard library; no PHP, curl, or third-party modules.
"""

import argparse
import ast
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
import http.client
import json
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import socket
import ssl
from statistics import median
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit


MAX_REPORT_BATCH_SIZE = 1000
REPORT_POST_INTERVAL = 0.5
MODES = ('new', 'persistent', 'parallel')
MAX_RESULT = 65536


class Error(Exception):
    pass


class Retryable(Error):
    pass


class Stopped(Exception):
    pass


_progress_width = 0


def finish_progress():
    global _progress_width
    if _progress_width:
        _progress_width = 0
        print(flush=True)


def work_progress(token):
    global _progress_width
    token = ' ' + token
    if _progress_width + len(token) > 78:
        finish_progress()
    if not _progress_width:
        token = 'Work:' + token
    print(token, end='', flush=True)
    _progress_width += len(token)


def say(message):
    finish_progress()
    print(time.strftime('%Y-%m-%d %H:%M:%S'), message, flush=True)


def duration(seconds, sep=' '):
    return f'{seconds * 1000:.3g}{sep}ms' if seconds < 1 else f'{seconds:.3g}{sep}s'


def number(value):
    """Handle the API's occasional expression despite terms=false, without eval."""
    if type(value) not in (int, str):
        raise Error('FactorDB returned a non-integer work item')
    text = str(value).strip()
    if re.fullmatch(r'[0-9]{1,1300}', text):
        result = int(text)
    else:
        try:
            if len(text) > 5000:
                raise ValueError('expression too large')
            tree = ast.parse(text.replace('^', '**'), mode='eval')
            if sum(1 for _ in ast.walk(tree)) > 128:
                raise ValueError('expression too large')

            def evaluate(node, depth=0):
                if depth > 32:
                    raise ValueError('expression too deep')
                if isinstance(node, ast.Constant) and type(node.value) is int:
                    answer = node.value
                elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                    answer = evaluate(node.operand, depth + 1)
                    if isinstance(node.op, ast.USub):
                        answer = -answer
                elif isinstance(node, ast.BinOp):
                    a, b = evaluate(node.left, depth + 1), evaluate(node.right, depth + 1)
                    if isinstance(node.op, ast.Add):
                        answer = a + b
                    elif isinstance(node.op, ast.Sub):
                        answer = a - b
                    elif isinstance(node.op, ast.Mult):
                        answer = a * b
                    elif isinstance(node.op, (ast.Div, ast.FloorDiv)) and b and a % b == 0:
                        answer = a // b
                    elif isinstance(node.op, ast.Pow) and 0 <= b <= 4096 and a.bit_length() * b <= 8192:
                        answer = a ** b
                    else:
                        raise ValueError('unsupported arithmetic')
                else:
                    raise ValueError('unsupported expression')
                if answer.bit_length() > 8192:
                    raise ValueError('expression too large')
                return answer

            result = evaluate(tree.body)
        except (SyntaxError, ValueError, ZeroDivisionError, RecursionError) as exc:
            raise Error('FactorDB returned an unsupported integer expression') from exc
    if result < 2:
        raise Error('Work items must be integers greater than one')
    return str(result)


def checked_factors(n, factors):
    if type(n) not in (str, int) or not re.fullmatch(r'[0-9]+', str(n)):
        raise Error('Invalid factorization target')
    if not isinstance(factors, list) or len(factors) < 2:
        raise Error('Factoring backend did not return a proper split')
    if any(type(f) not in (str, int) or not re.fullmatch(r'[0-9]+', str(f)) for f in factors):
        raise Error('Non-integer factor in result')
    values = list(map(int, factors))
    if any(f <= 1 or f >= int(n) for f in values) or math.prod(values) != int(n):
        raise Error('Factor product does not match the input')
    return list(map(str, sorted(values)))


def _kill(process):
    if os.name == 'posix':
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.kill()


def _dispose(process):
    if process.stdin is not None:
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        _kill(process)
        process.wait()
    for pipe in (process.stdout, process.stderr):
        if pipe is not None:
            pipe.close()


_YAFU_FACTOR = re.compile(r'(PRP|P|C|U)[0-9]+\s*=\s*([0-9]+)')


def _yafu_factors(stdout):
    _, marker, block = stdout.rpartition('***factors found***')
    if not marker:
        raise Error('Could not find the YAFU factors block')
    primes, composites = [], []
    for line in block.lstrip().splitlines():
        match = _YAFU_FACTOR.fullmatch(line.strip())
        if match is None:
            break
        kind, factor = match.groups()
        if kind == 'U':
            raise Error('YAFU returned an unclassified factor')
        (composites if kind == 'C' else primes).append(factor)
    return primes, composites


def _yafu_record(n, line):
    """YAFU's JSON log retains factor types and expands multiplicities."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise Error('Malformed YAFU JSON result') from exc
    if not isinstance(record, dict) or record.get('input-decimal') != n:
        raise Error('YAFU result does not match the input')
    primes = record.get('factors-prime', [])
    prps = record.get('factors-prp', [])
    composites = record.get('factors-composite', [])
    if not all(isinstance(group, list) for group in (primes, prps, composites)):
        raise Error('Malformed YAFU factor list')
    return primes + prps, composites


def _read_yafu_record(process, fd):
    # We keep the FIFO open across YAFU's per-result opens and closes.
    # Our own write handle prevents EOF, so also watch for child exit.
    data = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while not data.endswith(b'\n'):
            if not selector.select(timeout=0.25):
                if process.poll() is not None:
                    raise Error(f'YAFU exited before returning a result (code {process.returncode})')
                continue
            chunk = os.read(fd, MAX_RESULT + 1)
            if not chunk or len(data) + len(chunk) > MAX_RESULT:
                raise Error('Invalid YAFU result length')
            data.extend(chunk)
    return data.decode('ascii')


def _mpu_record(n, line):
    fields = line.rstrip('\n').split('\t')
    if len(fields) != 4 or fields[:2] != ['ok', n]:
        raise Error('MPU-GMP worker returned an unexpected result')
    factors = fields[2].split()
    if fields[3] != 'p' * len(factors):
        raise Error('MPU-GMP worker returned an incomplete factorization')
    return checked_factors(n, factors)


def _copy_yafu_ini(executable, directory, *, streaming=False):
    source = Path(executable).with_name('yafu.ini')
    if not source.is_file():
        return
    # Rebase tool and parameter paths while keeping relative job files local.
    paths = {'ggnfs_dir', 'cado_dir', 'convert_poly_path', 'ecm_path', 'nfs_params', 'cuda_sieve'}
    # Ask for a full factorization even if the installation normally stops
    # at a partial split. Leave resource limits and pretest tuning intact.
    omit = {'one', 'pretest', 'stoplt', 'stople', 'stopeq', 'stopgt', 'stopge', 'stopk'}
    if streaming:
        # Keep one JSON record per input and reserve our result pipe.
        omit.update(('jsonpretty', 'of', 'op', 'ou'))
    destination = Path(directory) / 'yafu.ini'
    options = dict(encoding='utf-8', errors='surrogateescape', newline='')
    with source.open('r', **options) as original, destination.open('w', **options) as copy:
        for line in original:
            setting = line.rstrip('\r\n')
            key, _, value = setting.partition('=')
            if key in omit:
                continue
            if key in paths and value and not os.path.isabs(value):
                line = f'{key}={os.path.join(source.parent, value)}' + line[len(setting):]
            copy.write(line)


def default_mode(method):
    return 'parallel' if method == 'mpu' else 'new'


class FactorSlot:
    """At most one active call per slot. The controller can cancel it."""

    def __init__(self, cfg):
        self.method, self.executable = cfg['method'], cfg['executable']
        self.mode = cfg.get('mode', default_mode(self.method))
        self.threads = 1 if self.mode == 'parallel' else cfg['threads']
        self.lock = threading.Lock()
        self.process = None
        self.active = self.closed = False

    def _launch(self, command, data):
        persistent = self.mode != 'new'
        env = os.environ.copy()
        env.pop('FDB_USER_TOKEN', None)
        cwd = None
        stdout = subprocess.PIPE
        with ExitStack() as resources:
            if self.method == 'yafu':
                cwd = Path(resources.enter_context(tempfile.TemporaryDirectory(prefix='factordb-yafu-')))
                _copy_yafu_ini(self.executable, cwd, streaming=persistent)
                if persistent:
                    # YAFU buffers the console but closes its JSON log after each input.
                    path = cwd / 'results'
                    os.mkfifo(path)
                    self.results_fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
                    resources.callback(os.close, self.results_fd)
                    stdout = subprocess.DEVNULL
            process = subprocess.Popen(
                command, cwd=cwd, env=env,
                stdin=subprocess.PIPE if persistent or data is not None else subprocess.DEVNULL,
                stdout=stdout, stderr=None if persistent else subprocess.PIPE,
                text=True, encoding='utf-8', errors='replace',
                start_new_session=(os.name == 'posix'),
            )
            resources.callback(_dispose, process)
            self.resources = resources.pop_all()
            return process

    def _start(self, command, *, data=None):
        with self.lock:
            if self.closed:
                raise Error('Factoring worker interrupted')
            if self.process is not None and self.process.poll() is not None:
                self.resources.close()
                self.process = None
            if self.process is None:
                self.process = self._launch(command, data)
            self.active = True
            return self.process

    def _finish(self, keep=False):
        with self.lock:
            self.active = False
            if keep and not self.closed:
                return
            self.process = None
        self.resources.close()

    def close(self, interrupt=False):
        with self.lock:
            self.closed = True
            process = self.process
            if process is None:
                return
            if interrupt:
                _kill(process)
            if self.active:
                # The active caller owns the pipes through its final read.
                return
            self.process = None
        self.resources.close()

    def _stream(self, command, n, data):
        process = self._start(command)
        keep = False
        try:
            process.stdin.write(data)
            process.stdin.flush()
            if self.method == 'yafu':
                result = _yafu_record(n, _read_yafu_record(process, self.results_fd))
            else:
                line = process.stdout.readline(MAX_RESULT + 1)
                if not line.endswith('\n') or len(line) > MAX_RESULT:
                    raise Error(f'{self.method} worker exited or returned a truncated result')
                if self.method == 'mpu':
                    result = _mpu_record(n, line)
                else:
                    target, _, values = line.partition(':')
                    if target != n:
                        raise Error('msiqs result does not match the input')
                    result = checked_factors(n, values.split())
            keep = True
            return result
        except OSError as exc:
            raise Error(f'{self.method} worker pipe failed: {exc}') from exc
        finally:
            self._finish(keep)

    def _run_once(self, command, *, data=None):
        process = self._start(command, data=data)
        try:
            stdout, stderr = process.communicate(data)
            if process.returncode:
                tail = (stderr.strip() or stdout.strip())[-800:]
                raise Error(f'{self.method} exited with code {process.returncode}: {tail}')
            return stdout
        finally:
            self._finish()

    def _factor_yafu(self, n):
        pending, factors = [n], []
        while pending:
            target = pending.pop()
            if self.mode == 'new':
                expr = f'factor({target})'
                # Unix YAFU reads expressions from stdin when it is a pipe.
                stdout = self._run_once([self.executable, expr, '-threads', str(self.threads)], data=expr + '\n')
                primes, composites = _yafu_factors(stdout)
            else:
                command = [self.executable, 'factor(@)', '-threads', str(self.threads),
                           '-jsonlog', 'results', '-logfile', os.devnull, '-session', os.devnull]
                primes, composites = self._stream(command, target, target + '\n')

            # Require a proper split before following any cofactor. This also
            # stops a backend returning the target itself from looping.
            checked_factors(target, primes + composites)
            factors.extend(primes)
            pending.extend(str(int(c)) for c in composites)
        return checked_factors(n, factors)

    def factor(self, n):
        if not re.fullmatch(r'[0-9]+', n):
            raise Error('Expected a decimal integer')
        if self.method == 'mpu':
            command = [self.executable, '--mode', 'factor']
            data = f'factor\t{n}\n'
            if self.mode == 'new':
                return _mpu_record(n, self._run_once(command, data=data))
            return self._stream(command, n, data)
        if self.method == 'yafu':
            return self._factor_yafu(n)
        thread_args = ['-t', str(self.threads)] if self.threads > 1 else []
        if self.mode != 'new':
            return self._stream([self.executable, *thread_args], n, n + '\n')
        stdout = self._run_once([self.executable, *thread_args, n])
        lines = [line for line in stdout.splitlines() if line.startswith(n + ':')]
        if len(lines) != 1:
            raise Error('Could not identify the msiqs result line')
        return checked_factors(n, lines[0].split(':', 1)[1].split())


def timed_factor(slot, n):
    start = time.monotonic()
    factors = slot.factor(n)
    return factors, time.monotonic() - start


class Client:
    """One reusable HTTP connection; all report calls in a batch share a POST."""

    def __init__(self, cfg):
        self.url = urlsplit(cfg['api_url'])
        if self.url.scheme not in ('http', 'https') or not self.url.hostname or self.url.username:
            raise Error('api_url must be an HTTP or HTTPS endpoint')
        self.token, self.timeout = cfg['fdb_user_token'], cfg['http_timeout']
        self.report_timeout = cfg['http_report_timeout']
        self.download_mode = 'random' if cfg['min_digits'] == cfg['max_digits'] else 'random_last'
        self.connection = None
        self.response_socket = None
        self.sequence = 0

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def interrupt(self):
        # Wake a background response read before joining the executor.
        connection = self.connection
        sock = self.response_socket
        if sock is None and connection is not None:
            sock = connection.sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def call(self, method, params):
        self.sequence += 1
        return dict(jsonrpc='2.0', id=self.sequence, method=method, params=params)

    def exchange(self, payload, *, report=False):
        operation = 'report' if report else 'download'
        phase = f'connecting or sending the {operation} request'
        timeout = self.timeout
        try:
            if self.connection is None:
                cls = http.client.HTTPSConnection if self.url.scheme == 'https' else http.client.HTTPConnection
                kwargs = dict(timeout=self.timeout)
                if self.url.scheme == 'https':
                    kwargs['context'] = ssl.create_default_context()
                self.connection = cls(self.url.hostname, self.url.port, **kwargs)
            elif self.connection.sock is not None:
                self.connection.sock.settimeout(self.timeout)
            path = self.url.path or '/'
            if self.url.query:
                path += '?' + self.url.query
            self.connection.request('POST', path, json.dumps(payload).encode('utf-8'), {
                'Content-Type': 'application/json', 'Accept': 'application/json',
                'User-Agent': 'msiqs-factordb/1.0', 'X-Fdb-User-Token': self.token,
            })
            phase = f'waiting for the {operation} response'
            if report:
                timeout = self.report_timeout
                self.connection.sock.settimeout(timeout)
            # With Connection: close, getresponse() detaches the socket
            # from HTTPConnection before the body has arrived.
            self.response_socket = self.connection.sock
            try:
                with self.connection.getresponse() as response:
                    data = response.read()
            finally:
                self.response_socket = None
            if response.status != 200:
                self.close()
                cls = Retryable if response.status == 429 or response.status >= 500 else Error
                raise cls(f'FactorDB HTTP {response.status} {response.reason}')
        except ssl.SSLCertVerificationError as exc:
            self.close()
            raise Error('FactorDB TLS certificate verification failed') from exc
        except socket.timeout as exc:
            self.close()
            raise Retryable(f'FactorDB timed out after {timeout:g}s {phase}') from exc
        except (OSError, http.client.HTTPException) as exc:
            self.close()
            raise Retryable(f'FactorDB connection failed: {exc}') from exc
        try:
            replies = json.loads(data)
        except (ValueError, UnicodeError) as exc:
            self.close()
            raise Retryable('FactorDB returned invalid JSON') from exc
        requests = payload if isinstance(payload, list) else [payload]
        replies = replies if isinstance(replies, list) else [replies]
        if not all(isinstance(r, dict) and r.get('jsonrpc') == '2.0' for r in replies):
            raise Error('Invalid FactorDB JSON-RPC response')
        for reply in replies:
            if reply.get('error') is not None:
                message = json.dumps(reply['error']).replace(self.token, '<token>')[:300]
                raise Error('FactorDB RPC error: ' + message)
            if 'result' not in reply:
                raise Error('FactorDB response has no result')
        if not all(type(r.get('id')) is int for r in replies):
            raise Error('Invalid FactorDB response ID')
        if len(replies) != len(requests) or {r['id'] for r in replies} != {r['id'] for r in requests}:
            raise Error('FactorDB response IDs do not match the request')
        return {r['id']: r['result'] for r in replies}

    def download(self, digits, count):
        params = dict(table='C', digits=digits, count=count, terms=False)
        params[self.download_mode] = True
        call = self.call('download', params)
        result = self.exchange(call)[call['id']]
        if not isinstance(result, dict) or not isinstance(result.get('numbers'), list):
            raise Error('FactorDB download response has no numbers array')
        if result.get('partial'):
            say('FactorDB reached its time limit and returned a partial batch')
        return result['numbers']

    def submit(self, results):
        calls = [self.call('report_factors', dict(target={'expr': r['n']}, factors=r['factors'], credit=True)) for r in results]
        replies = self.exchange(calls, report=True)
        return [replies[call['id']] for call in calls]


@contextmanager
def worker_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'worker.lock').open('a+b') as lock:
        try:
            if os.name == 'nt':
                import msvcrt
                if lock.tell() == 0:
                    lock.write(b'0'); lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Error('Another worker is using this work directory') from exc
        yield


class CreditStats:
    """Count acknowledged inputs across all reports in a factoring batch."""

    def __init__(self):
        self.small = self.uncredited = self.no_id = self.credited = self.unknown = 0

    def add(self, result, reply):
        details = reply if isinstance(reply, dict) else {}
        credit = details.get('credited', 0)
        if type(credit) is int and credit > 0:
            self.credited += 1
            return

        # Any supplied prime could be the smaller side of a qualifying split,
        # even when the input also has tiny factors.
        n = int(result['n'])
        if not any(p >= 10**29 and p * p <= n for p in map(int, result['factors'])):
            self.small += 1
        elif type(credit) is int and credit == 0 and isinstance(details.get('created_ids'), list):
            self.uncredited += 1
            if not details['created_ids']:
                self.no_id += 1
        else:
            self.unknown += 1

    def summary(self):
        total = self.small + self.uncredited + self.credited + self.unknown
        extra = f', {self.unknown} unknown' if self.unknown else ''
        return (f'{total} total: {self.small} small, {self.uncredited} uncr '
                f'({self.no_id} noID){extra}, {self.credited} credited.')


class Report:
    """One snapshot of the pending queue. Only the HTTP call runs off-thread."""

    def __init__(self, worker, *, background=False):
        self.worker = worker
        self.background = background
        self.compact = background and worker.cfg['compact']
        self.started = time.monotonic()
        self.attempts = 0
        self.future = None
        self.retry_at = 0.0
        pending = worker.state['pending'][:]
        self.count = len(pending)
        size = worker.cfg['report_batch_size']
        self.chunks = (pending[i:i + size] for i in range(0, self.count, size))
        self.batch = next(self.chunks)
        if not self.compact:
            plural = 's' if self.count != 1 else ''
            extra = ''
            if background:
                extra = ' in background'
            elif worker.sent_async:
                extra = f' ({worker.sent_async} sent async)'
            say(f'Submitting {self.count} factorization{plural}{extra}.')

    def acknowledge(self, replies):
        worker = self.worker
        state = worker.state
        acknowledged = {r['n'] for r in self.batch}
        for result in self.batch:
            n = result['n']
            if n not in worker.reported:
                state['reported'].append(n)
                worker.reported.add(n)
        state['reported'] = state['reported'][-worker.cfg.get('reported_limit', 10000):]
        worker.reported = set(state['reported'])
        state['queue'] = [n for n in state['queue'] if n not in acknowledged]
        # New completions may have been appended while this POST was in flight.
        state['pending'] = state['pending'][len(self.batch):]
        worker.save()
        if not isinstance(replies, list) or len(replies) != len(self.batch):
            replies = [None] * len(self.batch)
        for result, reply in zip(self.batch, replies):
            worker.credits.add(result, reply)
        self.batch = next(self.chunks, None)
        if self.batch is not None:
            return
        elapsed = duration(time.monotonic() - self.started, sep='')
        if self.background:
            worker.sent_async += self.count
            if self.compact:
                work_progress(f'S{self.count}')
            else:
                attempts = '1 POST attempt' if self.attempts == 1 else f'{self.attempts} POST attempts'
                say(f'Submitted {self.count} in {elapsed} (background, {attempts}).')
            worker.client.close()
        else:
            posts = '1 POST' if worker.batch_posts == 1 else f'{worker.batch_posts} POSTs'
            rpcs = '1 RPC' if worker.batch_rpcs == 1 else f'{worker.batch_rpcs} RPCs'
            say(f'Submitted {self.count} in {elapsed} (batch total {posts}, {rpcs}).')
            say(worker.credits.summary())
            worker.batch_posts = worker.batch_rpcs = worker.sent_async = 0
            worker.credits = CreditStats()

    def _begin_post(self):
        self.attempts += 1
        self.worker.count_post(len(self.batch))
        self.worker.post_due = time.monotonic() + REPORT_POST_INTERVAL

    def start_post(self, executor):
        """Schedule at most one request, without sleeping in the factoring loop."""
        if time.monotonic() < max(self.retry_at, self.worker.post_due):
            return
        self._begin_post()
        self.future = executor.submit(self.worker.client.submit, self.batch)

    def receive(self):
        future, self.future = self.future, None
        try:
            replies = future.result()
        except Retryable as exc:
            seconds = self.worker.cfg['sleepseconds']
            say(f'{exc}; retrying in {seconds:g}s')
            self.retry_at = time.monotonic() + seconds
        else:
            self.acknowledge(replies)

    def _post_blocking(self):
        delay = self.worker.post_due - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._begin_post()
        return self.worker.client.submit(self.batch)

    def finish(self):
        """Finish a background cycle or send a standalone report synchronously."""
        if self.future is not None:
            self.receive()
        while self.batch is not None:
            delay = self.retry_at - time.monotonic()
            if delay > 0:
                self.worker.wait(delay)
            replies = self.worker.retry(self._post_blocking)
            self.acknowledge(replies)


class Worker:
    def __init__(self, cfg, client):
        self.cfg, self.client = cfg, client
        self.directory = cfg['work_dir']
        self.path, self.stop = self.directory / 'state.json', self.directory / 'STOP'
        self.download_due = 0.0
        self.post_due = 0.0
        self.batch_posts = self.batch_rpcs = self.sent_async = 0
        self.credits = CreditStats()
        self.state = json.loads(self.path.read_text()) if self.path.exists() else dict(version=1, queue=[], pending=[])
        if not isinstance(self.state, dict) or self.state.get('version') != 1 or not all(isinstance(self.state.get(k), list) for k in ('queue', 'pending')):
            raise Error('Unrecognized worker state file')
        if any(type(n) is not str or not re.fullmatch(r'[0-9]+', n) or int(n) < 2 for n in self.state['queue']):
            raise Error('Invalid number in saved queue')
        for result in self.state['pending']:
            result['factors'] = checked_factors(result['n'], result['factors'])
            result['n'] = str(int(result['n']))
        reported = self.state.setdefault('reported', [])
        if not isinstance(reported, list) or any(type(n) is not str or not re.fullmatch(r'[0-9]+', n) or int(n) < 2 for n in reported):
            raise Error('Invalid reported-input history')
        limit = cfg.get('reported_limit', 10000)
        # Keep the newest occurrence of each input, bounded across restarts.
        self.state['reported'] = list(reversed(list(dict.fromkeys(reversed(reported)))[:limit]))
        self.reported = set(self.state['reported'])
        queue = self.state['queue']
        self.state['queue'] = list(dict.fromkeys(n for n in queue if n not in self.reported))
        removed = len(queue) - len(self.state['queue'])
        if removed:
            say(f'Removed {removed} duplicate/already-reported queued inputs')
        if removed or reported != self.state['reported']:
            self.save()

    def save(self):
        name = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.directory, delete=False) as f:
                name = f.name
                json.dump(self.state, f, indent=2)
                f.write('\n')
            os.replace(name, self.path)
        finally:
            if name and os.path.exists(name):
                os.unlink(name)

    def wait(self, seconds):
        end = time.monotonic() + seconds
        while not self.stop.exists() and time.monotonic() < end:
            time.sleep(min(1.0, max(0, end - time.monotonic())))
        if self.stop.exists():
            raise Stopped()

    def count_post(self, calls):
        self.batch_posts += 1
        self.batch_rpcs += calls

    def _download(self, digits, count):
        self.count_post(1)
        return self.client.download(digits, count)

    def retry(self, function, *args):
        while True:
            try:
                return function(*args)
            except Retryable as exc:
                say(f'{exc}; retrying in {self.cfg["sleepseconds"]:g}s')
                self.wait(self.cfg['sleepseconds'])

    def queued_inputs(self, drain=False):
        # Completed jobs are removed from the live queue during each batch.
        if drain:
            return self.state['queue'][:]
        minimum, maximum = self.cfg['min_digits'], self.cfg['max_digits']
        return [n for n in self.state['queue'] if minimum <= len(n) <= maximum]

    def fetch(self):
        delay = self.download_due - time.monotonic()
        if delay > 0:
            self.wait(delay)
        known = set(self.state['queue']) | {r['n'] for r in self.state['pending']} | self.reported
        minimum, maximum = self.cfg['min_digits'], self.cfg['max_digits']
        have = sum(minimum <= len(n) <= maximum for n in self.state['queue'])
        fetched = 0
        fetch_seconds = 0.0
        skipped_reported = skipped_duplicate = above_maximum = rejected = 0
        if not self.stop.exists() and have < self.cfg['batch_size']:
            start = time.monotonic()
            numbers = self.retry(self._download, minimum, self.cfg['batch_size'] - have)
            fetch_seconds = time.monotonic() - start
            fetched = len(numbers)
            for value in numbers:
                try:
                    n = number(value)
                except Error:
                    rejected += 1
                    continue
                # random_last takes only a lower bound. An exact-size random
                # request, however, should never return a different size.
                if minimum < maximum and len(n) > maximum:
                    above_maximum += 1
                    continue
                if not minimum <= len(n) <= maximum:
                    rejected += 1
                    continue
                if n in self.reported:
                    skipped_reported += 1
                    continue
                if n in known:
                    skipped_duplicate += 1
                    continue
                if have < self.cfg['batch_size']:
                    self.state['queue'].append(n)
                    known.add(n)
                    have += 1
            self.state['queue'].sort(key=lambda n: (len(n), n))
            self.save()
        if have < self.cfg['batch_size'] and not self.stop.exists():
            self.download_due = time.monotonic() + self.cfg['short_download_delay']
        skipped = []
        if skipped_reported:
            skipped.append(f'{skipped_reported} already reported')
        if skipped_duplicate:
            skipped.append(f"{skipped_duplicate} duplicate{'s' if skipped_duplicate != 1 else ''}")
        if above_maximum:
            skipped.append(f'{above_maximum} above max_digits')
        message = f'Fetched {fetched}'
        if fetch_seconds > 2:
            message += f' in {fetch_seconds:.1f}s'
        if skipped:
            message += ', skipped ' + ', '.join(skipped)
        if rejected:
            message += f", rejected {rejected} invalid item{'s' if rejected != 1 else ''}"
        outside = len(self.state['queue']) - have
        suffix = f' (+{outside} out of range)' if outside else ''
        say(f'{message}.  {have} queued{suffix}.')

    def submit(self):
        if self.state['pending']:
            Report(self).finish()

    def factor_batch(self, executor, slots, inputs):
        # Factoring can outlast the server's keep-alive timeout. Reconnect
        # on the first report and reuse that connection across report chunks.
        self.client.close()
        remaining = iter(inputs)
        batch_time = self.cfg['batch_time']
        start = time.monotonic()
        deadline = start + batch_time if batch_time else math.inf
        interval = self.cfg['report_interval']
        next_report = start + interval if interval else math.inf
        report = None
        idle = slots[:]
        running = {}
        job_times = []
        while True:
            while idle and not self.stop.exists():
                # Even a very short deadline must allow the first job to start.
                if (running or job_times) and time.monotonic() >= deadline:
                    break
                n = next(remaining, None)
                if n is None:
                    break
                if self.cfg['compact']:
                    work_progress(f'C{len(n)}')
                else:
                    say(f'Factoring C{len(n)}: {n}')
                slot = idle.pop()
                running[executor.submit(timed_factor, slot, n)] = slot, n
            if not running:
                elapsed = time.monotonic() - start
                if report is not None:
                    report.finish()
                if job_times:
                    count = len(job_times)
                    say(f'Factored {count} in {duration(elapsed)} '
                        f'({duration(elapsed / count)}/factor wall, {duration(median(job_times))} median job)')
                return
            if report is None and self.state['pending'] and time.monotonic() >= next_report:
                report = Report(self, background=True)
                next_report = report.started + interval
            if report is not None and report.future is None:
                report.start_post(executor)

            waiting = list(running)
            if report is not None and report.future is not None:
                waiting.append(report.future)
            completed, _ = wait(waiting, timeout=0.1, return_when=FIRST_COMPLETED)
            failure = None
            for future in completed:
                if future not in running:
                    continue
                slot, n = running.pop(future)
                idle.append(slot)
                try:
                    factors, elapsed = future.result()
                except (Error, OSError, ValueError) as exc:
                    if failure is None:
                        failure = n, exc
                    continue
                self.state['pending'].append(dict(n=n, factors=factors))
                self.state['queue'].remove(n)
                self.save()
                job_times.append(elapsed)
                if not self.cfg['compact']:
                    say(f'{n} = {" * ".join(factors)} ({duration(elapsed)})')
            if report is not None and report.future in completed:
                report.receive()
                if report.batch is None:
                    report = None
            if failure is not None:
                n, exc = failure
                raise Error(f'Factoring failed for {n}. {exc}') from exc

    def run(self, once=False, *, drain=False):
        if drain:
            # A pending-only drain needs no local factoring executable.
            self.submit()
            if not self.state['queue']:
                return
        if not self.cfg.get('executable'):
            method = self.cfg['method']
            raise Error(f'Cannot find the {method} executable. Set exec_{method} in the configuration')
        nslots = self.cfg['threads'] if self.cfg['mode'] == 'parallel' else 1
        slots = [FactorSlot(self.cfg) for _ in range(nslots)]
        # The extra thread is for one outstanding POST. FactorSlot limits
        # factoring concurrency to the requested thread budget.
        with ThreadPoolExecutor(max_workers=nslots + 1) as executor:
            try:
                if not drain:
                    self.submit()
                while True:
                    if self.stop.exists():
                        raise Stopped()
                    inputs = self.queued_inputs(drain)
                    if not inputs:
                        if drain:
                            return
                        self.fetch()
                        inputs = self.queued_inputs()
                    if not inputs:
                        if once:
                            return
                        if not self.cfg['short_download_delay']:
                            self.wait(self.cfg['sleepseconds'])
                        continue
                    self.factor_batch(executor, slots, inputs)
                    self.submit()
                    if once:
                        return
            except BaseException:
                for slot in slots:
                    slot.close(interrupt=True)
                self.client.interrupt()
                raise
            finally:
                for slot in slots:
                    slot.close()


def configuration(args):
    path = (args.config or Path('factordb.json')).resolve()
    if args.config and not path.exists():
        raise Error(f'Configuration file does not exist: {path}')
    cfg = dict(api_url='https://factordb.com:4059/rpc', min_digits=90, max_digits=100,
               threads=1, batch_size=160, report_batch_size=800, report_interval=60, batch_time=600,
               sleepseconds=300, short_download_delay=3,
               http_timeout=30, work_dir='factordb-work', fdb_user_token='', reported_limit=10000,
               method='msiqs', exec_msiqs='', exec_yafu='', exec_mpu='')
    if path.exists():
        supplied = json.loads(path.read_text())
        if not isinstance(supplied, dict):
            raise Error('Configuration must be a JSON object')
        cfg.update(supplied)
    for key in ('min_digits', 'max_digits', 'threads', 'method', 'mode', 'short_download_delay'):
        override = getattr(args, key, None)
        if override is not None:
            cfg[key] = override
    cfg['compact'] = not args.verbose
    methods = {'msiqs': 'msiqs', 'yafu': 'yafu', 'mpu': 'factordb-batch-worker'}
    method = cfg['method']
    if not isinstance(method, str) or method not in methods:
        raise Error('method must be msiqs, yafu, or mpu')
    mode = cfg.setdefault('mode', default_mode(method))
    if mode not in MODES:
        raise Error('mode must be new, persistent, or parallel')
    cfg['fdb_user_token'] = os.environ.get('FDB_USER_TOKEN') or cfg['fdb_user_token']
    if not isinstance(cfg['fdb_user_token'], str) or not re.fullmatch(r'[0-9a-fA-F]{32}', cfg['fdb_user_token']):
        raise Error('Set fdb_user_token in the config or FDB_USER_TOKEN to your 32-character FactorDB token')
    for key in ('min_digits', 'max_digits', 'threads', 'batch_size', 'report_batch_size', 'reported_limit'):
        if type(cfg[key]) is not int:
            raise Error(f'{key} must be an integer')
    if not 2 <= cfg['min_digits'] <= cfg['max_digits'] or not 1 <= cfg['threads'] <= 256 or not 1 <= cfg['batch_size'] <= 10000:
        raise Error('Invalid digit range, thread count (1-256), or batch size (1-10000)')
    if not 1 <= cfg['report_batch_size'] <= MAX_REPORT_BATCH_SIZE:
        raise Error(f'report_batch_size must be between 1 and {MAX_REPORT_BATCH_SIZE}')
    if cfg['reported_limit'] < 1:
        raise Error('reported_limit must be at least one')
    for key, minimum in (('batch_time', 0), ('report_interval', 0), ('sleepseconds', 1), ('short_download_delay', 0),
                         ('http_timeout', 1), ('http_report_timeout', 1)):
        if key == 'http_report_timeout' and key not in cfg:
            continue
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
            raise Error(f'Invalid {key}')
    cfg.setdefault('http_report_timeout', max(180, cfg['http_timeout']))
    if cfg.get('sleep_during') or cfg.get('pause_while_running'):
        raise Error('sleep_during and pause_while_running are not supported by this worker; use its STOP file instead')
    cfg['work_dir'] = (path.parent / cfg['work_dir']).resolve()
    if args.command == 'run':
        if method == 'mpu' and mode != 'parallel' and cfg['threads'] != 1:
            raise Error(f'mpu in {mode} mode requires --threads 1. Use --mode parallel for multiple workers.')
        if method == 'yafu' and mode != 'new' and not hasattr(os, 'mkfifo'):
            raise Error('Persistent YAFU workers require POSIX pipes. Use --mode new or run under WSL.')
        key = f'exec_{method}'
        executable = cfg[key]
        override = args.msiqs if method == 'msiqs' else None
        if method == 'msiqs':
            executable = override or executable or cfg.get('msiqs_executable')
        if executable:
            base = Path.cwd() if override else path.parent
            candidate = base / executable
            if os.name == 'nt' and not candidate.suffix and not candidate.is_file():
                candidate = candidate.with_suffix('.exe')
            resolved = str(candidate.resolve()) if candidate.is_file() else shutil.which(executable)
        else:
            name = methods[method] + ('.exe' if os.name == 'nt' else '')
            candidates = [Path.cwd() / name, Path(__file__).resolve().parent / name, Path(__file__).resolve().parents[1] / name]
            resolved = next((str(p.resolve()) for p in candidates if p.is_file()), shutil.which(name))
        cfg['executable'] = resolved
    return cfg


def startup_summary(cfg, command, drain):
    if command == 'submit':
        return f"submit, report batch size {cfg['report_batch_size']}"
    low, high = cfg['min_digits'], cfg['max_digits']
    digits = str(low) if low == high else f'{low}-{high}'
    batch = f"digits {digits}, batch size {cfg['batch_size']}"
    if command == 'fetch':
        return f'fetch, {batch}'
    threads = cfg['threads']
    backend = f"{cfg['method']} {cfg['mode']} {threads} thread{'s' if threads != 1 else ''}"
    return f"{backend}, {'draining all queued inputs' if drain else batch}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', choices=['run', 'fetch', 'submit'], default='run')
    parser.add_argument('--config', type=Path, help='JSON configuration (default: ./factordb.json)')
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--compact', action='store_true', help='show digit sizes on a shared progress line (default)')
    output.add_argument('-v', '--verbose', action='store_true', help='show each input and its full factorization')
    parser.add_argument('--method', choices=['msiqs', 'yafu', 'mpu'], help='factor with exec_msiqs, exec_yafu, or exec_mpu')
    parser.add_argument('--mode', choices=MODES,
                        help='new process per input (default for msiqs and yafu), one persistent process, '
                             'or parallel single-threaded processes (default for mpu)')
    parser.add_argument('--msiqs', help='msiqs executable; run mode only')
    parser.add_argument('--short-download-delay', type=float, metavar='SECONDS', help='wait after an underfilled fetch (default: 3)')
    parser.add_argument('--threads', type=int, help='threads per job, or worker count in parallel mode')
    parser.add_argument('--min-digits', type=int)
    parser.add_argument('--max-digits', type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--once', action='store_true', help='run one batch, then exit')
    mode.add_argument('--drain', action='store_true',
                      help='submit pending results and finish all queued sizes without fetching more')
    args = parser.parse_args()
    if args.drain and args.command != 'run':
        parser.error('--drain is only valid with run')
    client = None
    try:
        cfg = configuration(args)
        client = Client(cfg)
        with worker_lock(cfg['work_dir']):
            worker = Worker(cfg, client)
            print(startup_summary(cfg, args.command, args.drain), flush=True)
            if args.command == 'run':
                worker.run(once=args.once, drain=args.drain)
            else:
                getattr(worker, args.command)()
    except Stopped:
        say('Stopped; remaining work and unsent factors are saved')
    except KeyboardInterrupt:
        say('Interrupted; remaining work and unsent factors are saved')
        return 130
    except (Error, OSError, ValueError, KeyError, TypeError) as exc:
        finish_progress()
        print(f'factordb: {exc}', file=sys.stderr)
        return 1
    finally:
        finish_progress()
        if client is not None:
            client.close()
    return 0


def interrupt(signum, frame):
    raise KeyboardInterrupt()


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
