#!/usr/bin/env python3
"""Offline checks for the FactorDB worker and its executable protocols."""

from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import factordb


FACTORS = {'77': ['7', '11'], '91': ['7', '13'], '143': ['11', '13'],
           '169': ['13', '13'], '1001': ['7', '11', '13']}
BACKEND = r"""
import json
import os
from pathlib import Path
import sys

factors = {'77': '7 11', '91': '7 13', '143': '11 13',
           '169': '13 13', '1001': '7 11 13'}

def yafu_split(n):
    if n == '3000108000297':
        return ['3'], ['1000036000099']
    if n == '1000036000099':
        return ['1000003', '1000033'], []
    if n == '363':
        return ['3'], ['121']
    if n == '121':
        return [], ['121']
    return factors[n].split(), []

assert 'FDB_USER_TOKEN' not in os.environ
method = Path(sys.argv[0]).stem
threads = os.environ.get('FACTORDB_TEST_THREADS', '2')
with open(os.environ['FACTORDB_TEST_TRACE'], 'a') as trace:
    print(method, file=trace)
if method == 'msiqs':
    args = sys.argv[1:]
    if args[:1] == ['-t']:
        assert args[1] == threads
        args = args[2:]
    else:
        assert threads == '1'
    for line in args or sys.stdin:
        n = line.strip()
        print('77: 3 3 11' if n == '99' else n + ': ' + factors[n], flush=True)
elif method == 'yafu' and '-jsonlog' in sys.argv:
    assert 'factor(@)' in sys.argv
    assert sys.argv[sys.argv.index('-threads') + 1] == threads
    output = Path(sys.argv[sys.argv.index('-jsonlog') + 1])
    for line in sys.stdin:
        n = line.strip()
        if n == '85':
            sys.exit(0)
        with output.open('a') as results:
            if n == '99':
                print('{"input-decimal":"77","factors-prime":["3","3","11"]}', file=results)
            elif n == '87':
                print('{"input-decimal":"87","factors-prime":"329"}', file=results)
            else:
                primes, composites = yafu_split(n)
                record = {'input-decimal': n, 'factors-prime': primes[:-1],
                          'factors-prp': primes[-1:], 'factors-composite': composites}
                print(json.dumps(record), file=results)
elif method == 'yafu':
    expr = sys.stdin.readline().strip()
    assert sys.argv[1:] == [expr, '-threads', threads]
    assert expr.startswith('factor(') and expr.endswith(')')
    n = expr[7:-1]
    print('***factors found***')
    primes, composites = yafu_split(n)
    for p in primes:
        print('P' + str(len(p)) + ' = ' + p)
    for c in composites:
        print('C' + str(len(c)) + ' = ' + c)
else:
    assert sys.argv[1:] == ['--mode', 'factor']
    for line in sys.stdin:
        job, n = line.strip().split('\t')
        assert job == 'factor'
        print('ok', n, factors[n], 'p' * len(factors[n].split()), sep='\t', flush=True)
"""


class WorkerTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.trace = self.base / 'trace'
        self.config_path = self.base / 'factordb.json'
        for method in ('msiqs', 'yafu', 'mpu'):
            (self.base / f'{method}.py').write_text(BACKEND, encoding='utf-8')
        self.output = io.StringIO()
        capture = redirect_stdout(self.output)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)
        self.addCleanup(factordb.finish_progress)

        environment = patch.dict(os.environ, {'FDB_USER_TOKEN': '0' * 32,
                                             'FACTORDB_TEST_TRACE': str(self.trace)})
        environment.start()
        self.addCleanup(environment.stop)

        # Use the Python interpreter to launch the stand-ins on every platform.
        popen = subprocess.Popen
        launch = patch.object(factordb.subprocess, 'Popen',
                              lambda argv, **kwargs: popen([sys.executable, *argv], **kwargs))
        launch.start()
        self.addCleanup(launch.stop)

    def configuration(self, method='msiqs', command='run', **overrides):
        saved = dict(min_digits=2, max_digits=3, batch_size=5, threads=2,
                     exec_msiqs='./msiqs.py', exec_yafu='./yafu.py', exec_mpu='./mpu.py',
                     work_dir='work', sleepseconds=9, _comments={'threads': 'Test workers'})
        saved.update(overrides)
        self.config_path.write_text(json.dumps(saved), encoding='utf-8')
        args = SimpleNamespace(config=self.config_path, command=command, method=method,
                               verbose=False, msiqs=None)
        cfg = factordb.configuration(args)
        cfg['work_dir'].mkdir(exist_ok=True)
        return cfg

    def test_download_requests_random_inputs_for_exact_digit_count(self):
        client = factordb.Client(self.configuration(command='fetch', max_digits=2))

        def exchange(payload):
            self.assertEqual(payload['method'], 'download')
            self.assertEqual(payload['params'],
                             dict(table='C', digits=2, count=5, random=True, terms=False))
            return {payload['id']: {'numbers': ['77']}}

        client.exchange = exchange
        self.assertEqual(client.download(2, 5), ['77'])

    def test_range_fetch_requests_random_last_and_enforces_both_bounds(self):
        cfg = self.configuration(command='fetch', max_digits=4)
        client = factordb.Client(cfg)
        client.exchange = Mock(return_value={1: {'numbers': ['8', '91', '7*11', '1001', '10^4']}})
        worker = factordb.Worker(cfg, client)
        worker.fetch()
        client.exchange.assert_called_once_with(dict(
            jsonrpc='2.0', id=1, method='download',
            params=dict(table='C', digits=2, count=5, random_last=True, terms=False)))
        self.assertEqual(json.loads(worker.path.read_text())['queue'], ['77', '91', '1001'])
        self.assertIn('Fetched 5, skipped 1 above max_digits, rejected 1 invalid item.  3 queued.', self.output.getvalue())

    def test_fetch_summary_counts_downloaded_inputs_before_filtering(self):
        cases = [
            (0, 0, 'Fetched 800.  800 queued.'),
            (2, 0, 'Fetched 800, skipped 2 already reported.  798 queued.'),
            (0, 1, 'Fetched 800, skipped 1 duplicate.  799 queued.'),
            (0, 3, 'Fetched 800, skipped 3 duplicates.  797 queued.'),
            (2, 3, 'Fetched 800, skipped 2 already reported, 3 duplicates.  795 queued.'),
        ]
        for reported, duplicates, expected in cases:
            with self.subTest(reported=reported, duplicates=duplicates):
                inputs = [str(1000 + 2*i) for i in range(800 - duplicates)]
                cfg = self.configuration(command='fetch', max_digits=4, batch_size=800,
                                         work_dir=f'fetch-{reported}-{duplicates}')
                client = Mock()
                client.download.return_value = inputs + inputs[reported:reported + duplicates]
                worker = factordb.Worker(cfg, client)
                worker.reported.update(inputs[:reported])
                worker.fetch()
                self.assertTrue(self.output.getvalue().splitlines()[-1].endswith(expected))

    def test_range_fetch_counts_only_eligible_queue_and_skips_known_inputs(self):
        cfg = self.configuration(command='fetch', batch_size=7)
        download = Mock(return_value=['77', '91', '143', '13^2', '169', '221'])
        worker = factordb.Worker(cfg, SimpleNamespace(download=download))
        worker.state['queue'] = ['77', '1001']
        worker.state['pending'] = [{'n': '91', 'factors': FACTORS['91']}]
        worker.reported.add('143')
        worker.fetch()
        download.assert_called_once_with(2, 6)
        self.assertEqual(worker.state['queue'], ['77', '169', '221', '1001'])
        self.assertIn('Fetched 6, skipped 1 already reported, 3 duplicates.  3 queued (+1 out of range).',
                      self.output.getvalue())

    def test_fetch_summary_times_only_slow_downloads(self):
        for seconds, expected in [(2, 'Fetched 1.  1 queued.'), (2.5, 'Fetched 1 in 2.5s.  1 queued.')]:
            with self.subTest(seconds=seconds):
                cfg = self.configuration(command='fetch', work_dir=f'fetch-time-{seconds}')
                client = Mock()
                worker = factordb.Worker(cfg, client)
                worker.download_due = 10
                now = 0

                def advance(delay):
                    nonlocal now
                    now += delay

                def download(digits, count):
                    advance(seconds)
                    return ['77']

                client.download.side_effect = download
                with patch.object(factordb.time, 'monotonic', side_effect=lambda: now), \
                     patch.object(worker, 'wait', side_effect=advance):
                    worker.fetch()
                self.assertTrue(self.output.getvalue().splitlines()[-1].endswith(expected))

    def test_submit_reports_factors_in_one_rpc_batch(self):
        client = factordb.Client(self.configuration(command='submit'))
        results = [{'n': n, 'factors': FACTORS[n]} for n in ('77', '169')]
        with patch.object(client, 'exchange', return_value={1: None, 2: None}) as exchange:
            client.submit(results)

        exchange.assert_called_once_with([
            dict(jsonrpc='2.0', id=1, method='report_factors',
                 params=dict(target={'expr': '77'}, factors=['7', '11'], credit=True)),
            dict(jsonrpc='2.0', id=2, method='report_factors',
                 params=dict(target={'expr': '169'}, factors=['13', '13'], credit=True)),
        ], report=True)

    def test_submission_counts_inputs_in_request_order_across_posts(self):
        cfg = self.configuration(command='submit', report_batch_size=2)
        client = factordb.Client(cfg)
        worker = factordb.Worker(cfg, client)
        # 29, 30, 30 and 32 digits. A tiny factor needn't rule out a later split.
        a, b, c, d = 10**29 - 27, 10**29 + 319, 10**29 + 1027, 10**31 + 33
        worker.state['pending'] = [
            dict(n=str(math.prod(factors)), factors=list(map(str, factors)))
            for factors in [(a, d), (b, b), (3, b, c), (b, c, d)]
        ]
        replies = [
            {2: dict(id=50, created_ids=[]), 1: dict(id=51, created_ids=[52])},
            {4: dict(id=60, created_ids=[61, 62, 63], credited=2),
             3: dict(id=64, created_ids=[65], credited=0)},
        ]
        with patch.object(client, 'exchange', side_effect=replies), \
             patch.object(factordb, 'REPORT_POST_INTERVAL', 0):
            worker.submit()
        lines = self.output.getvalue().splitlines()
        self.assertIn('Submitted 4 ', lines[-2])
        self.assertTrue(lines[-1].endswith('4 total: 1 small, 2 uncr (1 noID), 1 credited.'))
        self.assertEqual(worker.state['pending'], [])

    def test_missing_credit_details_do_not_requeue_or_imply_no_id(self):
        cfg = self.configuration(command='submit')
        client = Mock()
        client.submit.return_value = [None, {}, dict(created_ids=[], credited='invalid')]
        worker = factordb.Worker(cfg, client)
        p, q = 10**29 + 319, 10**29 + 1027
        worker.state['pending'] = [dict(n=str(a * b), factors=[str(a), str(b)])
                                   for a, b in [(p, p), (p, q), (q, q)]]
        worker.submit()
        self.assertEqual(worker.state['pending'], [])
        self.assertIn('3 total: 0 small, 0 uncr (0 noID), 3 unknown, 0 credited.', self.output.getvalue())

    def test_report_read_timeout_is_scoped_to_the_response(self):
        cfg = self.configuration(command='submit', api_url='http://example.invalid/rpc',
                                 http_timeout=11, http_report_timeout=123)
        client = factordb.Client(cfg)
        self.addCleanup(client.close)
        sock = Mock(timeout=11)
        sock.settimeout.side_effect = lambda timeout: setattr(sock, 'timeout', timeout)
        write_timeouts, read_timeouts = [], []
        sock.sendall.side_effect = lambda _data: write_timeouts.append(sock.timeout)
        replies = iter(((1, None), (2, {'numbers': ['91']})))

        def response_file(*_args):
            read_timeouts.append(sock.timeout)
            sequence, result = next(replies)
            body = json.dumps(dict(jsonrpc='2.0', id=sequence, result=result)).encode()
            headers = f'HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n'.encode()
            return io.BytesIO(headers + body)

        sock.makefile.side_effect = response_file
        with patch('socket.create_connection', return_value=sock) as connect:
            client.submit([{'n': '77', 'factors': FACTORS['77']}])
            self.assertEqual(client.download(2, 1), ['91'])

        connect.assert_called_once()
        self.assertEqual(connect.call_args[0][1], 11)
        self.assertEqual(set(write_timeouts), {11})
        self.assertEqual(read_timeouts, [123, 11])

    def test_interrupt_reaches_detached_report_socket(self):
        client = factordb.Client(self.configuration(api_url='http://example.invalid/rpc'))
        self.addCleanup(client.close)
        sock = Mock()
        stream = io.BytesIO(b'HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 100\r\n\r\n')
        sock.makefile.return_value = stream

        def interrupt_read(*args):
            self.assertIsNone(client.connection.sock)
            client.interrupt()
            sock.shutdown.assert_called_once_with(socket.SHUT_RDWR)
            raise OSError('interrupted')

        with patch('socket.create_connection', return_value=sock), \
             patch.object(stream, 'read', side_effect=interrupt_read), \
             self.assertRaises(factordb.Retryable):
            client.submit([{'n': '77', 'factors': FACTORS['77']}])
        self.assertIsNone(client.response_socket)

    def test_factoring_closes_download_connection_then_report_chunks_share_one(self):
        cfg = self.configuration(batch_size=2, report_batch_size=1)
        client = factordb.Client(cfg)
        self.addCleanup(client.close)
        download, reports = MagicMock(), MagicMock()
        reply = download.getresponse.return_value.__enter__.return_value
        reply.status = 200
        reply.read.return_value = b'{"jsonrpc":"2.0","id":1,"result":{"numbers":["77","91"]}}'
        reply = reports.getresponse.return_value.__enter__.return_value
        reply.status = 200
        reply.read.side_effect = [b'[{"jsonrpc":"2.0","id":2,"result":null}]',
                                  b'[{"jsonrpc":"2.0","id":3,"result":null}]']

        def factor(slot, n):
            download.close.assert_called_once_with()
            self.assertIsNone(client.connection)
            return FACTORS[n], 0.01

        with patch.object(factordb.http.client, 'HTTPSConnection', side_effect=[download, reports]) as connect, \
             patch.object(factordb, 'timed_factor', side_effect=factor), \
             patch.object(factordb, 'REPORT_POST_INTERVAL', 0):
            worker = factordb.Worker(cfg, client)
            worker.run(once=True)
        self.assertEqual(connect.call_count, 2)
        self.assertEqual(download.request.call_count, 1)
        self.assertEqual(reports.request.call_count, 2)
        self.assertEqual(worker.state['reported'], ['77', '91'])

    def test_report_read_timeout_closes_connection_before_retry(self):
        client = factordb.Client(self.configuration(command='submit'))
        self.addCleanup(client.close)
        first, second = MagicMock(), MagicMock()
        first_read = first.getresponse.return_value.__enter__.return_value
        first_read.read.side_effect = socket.timeout('The read operation timed out')
        second_read = second.getresponse.return_value.__enter__.return_value
        second_read.status = 200
        second_read.read.return_value = b'{"jsonrpc":"2.0","id":2,"result":null}'
        results = [{'n': '77', 'factors': FACTORS['77']}]
        with patch.object(factordb.http.client, 'HTTPSConnection', side_effect=[first, second]):
            with self.assertRaisesRegex(factordb.Retryable, r'180s waiting for the report response'):
                client.submit(results)
            first.close.assert_called_once()
            first.getresponse.return_value.__exit__.assert_called_once()
            self.assertIsNone(client.connection)
            client.submit(results)

    def test_report_timeout_default_preserves_a_longer_existing_timeout(self):
        cfg = self.configuration(command='submit', http_timeout=240)
        self.assertEqual(cfg['http_report_timeout'], 240)
        cfg = self.configuration(command='submit', http_timeout=240, http_report_timeout=120)
        self.assertEqual(cfg['http_report_timeout'], 120)

    def test_serial_msiqs_does_not_pass_thread_option(self):
        slot = factordb.FactorSlot(self.configuration(threads=1))
        with patch.object(slot, '_run_once', return_value='77: 7 11\n') as run:
            self.assertEqual(slot.factor('77'), FACTORS['77'])
        run.assert_called_once_with([slot.executable, '77'])

    def test_yafu_uses_installation_ini_in_isolated_working_directory(self):
        slot = factordb.FactorSlot(self.configuration('yafu'))
        ini = self.base / 'yafu.ini'
        keep = 'threads=4\nggnfs_dir=relative nfs/\nB1ecm=2000\npretest_ratio=0.25\nsiqsT=20\n'
        source = keep + 'one\npretest=15\nstopk=2\nstople=20\n'
        ini.write_text(source, encoding='utf-8')

        launch = factordb.subprocess.Popen

        def run(command, **kwargs):
            cwd = Path(kwargs['cwd'])
            self.assertNotEqual(cwd.resolve(), self.base.resolve())
            staged = (cwd / 'yafu.ini').read_text(encoding='utf-8')
            tool_path = os.path.join(self.base.resolve(), 'relative nfs/')
            self.assertEqual(staged, keep.replace('relative nfs/', tool_path))
            return launch(command, **kwargs)

        with patch.object(factordb.subprocess, 'Popen', side_effect=run) as started:
            self.assertEqual(slot.factor('77'), FACTORS['77'])
        self.assertFalse(Path(started.call_args.kwargs['cwd']).exists())
        self.assertEqual(ini.read_text(encoding='utf-8'), source)

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'Persistent YAFU requires FIFOs')
    def test_yafu_stream_rejects_early_exit_and_invalid_record(self):
        slot = factordb.FactorSlot(self.configuration('yafu', mode='persistent'))
        self.addCleanup(slot.close)
        for n, message in [('85', 'exited'), ('87', 'factor list')]:
            with self.subTest(n=n), self.assertRaisesRegex(factordb.Error, message):
                slot.factor(n)

    def test_yafu_finishes_composite_cofactors_or_retains_the_original(self):
        modes = factordb.MODES if hasattr(os, 'mkfifo') else ('new',)
        n = '3000108000297'
        for mode in modes:
            with self.subTest(mode=mode):
                os.environ['FACTORDB_TEST_THREADS'] = '1' if mode == 'parallel' else '2'
                cfg = self.configuration('yafu', mode=mode, work_dir=mode)
                client = Mock()
                worker = factordb.Worker(cfg, client)
                worker.state['queue'] = [n]
                worker.run(drain=True)
                client.submit.assert_called_once_with([dict(n=n, factors=['3', '1000003', '1000033'])])
                client.reset_mock()
                worker.state['queue'] = ['363']
                worker.save()
                with self.assertRaisesRegex(factordb.Error, '363'):
                    worker.run(drain=True)
                saved = json.loads(worker.path.read_text())
                self.assertEqual(saved['queue'], ['363'])
                self.assertEqual(saved['pending'], [])
                client.submit.assert_not_called()

    def test_each_backend_factors_a_mixed_batch_from_one_download(self):
        # Method, optional explicit mode, thread budget, expected process starts.
        cases = [('msiqs', None, 2, 5), ('yafu', None, 2, 5), ('mpu', None, 2, 2),
                 ('msiqs', 'persistent', 2, 1), ('msiqs', 'parallel', 2, 2),
                 ('mpu', 'new', 1, 5), ('mpu', 'persistent', 1, 1)]
        if hasattr(os, 'mkfifo'):
            cases.extend([('yafu', 'persistent', 2, 1), ('yafu', 'parallel', 2, 2)])
        for method, mode, threads, starts in cases:
            with self.subTest(method=method, mode=mode):
                self.output.seek(0)
                self.output.truncate()
                self.trace.write_text('', encoding='utf-8')
                os.environ['FACTORDB_TEST_THREADS'] = str(1 if mode == 'parallel' else threads)
                calls = []

                def download(digits, count):
                    calls.append(('download', digits, count))
                    return ['91', '7*11', '169', '143', '1001']

                def submit(results):
                    calls.append(('submit', {r['n']: r['factors'] for r in results}))

                options = {'mode': mode} if mode else {}
                cfg = self.configuration(method, max_digits=4, threads=threads,
                                         work_dir=f'{method}-{mode}', **options)
                worker = factordb.Worker(cfg, Mock(download=download, submit=submit))
                worker.run(once=True)
                self.assertEqual(calls, [
                    ('download', 2, 5),
                    ('submit', FACTORS),
                ])
                self.assertEqual(worker.state['queue'], [])
                self.assertEqual(worker.state['pending'], [])
                self.assertCountEqual(worker.state['reported'], FACTORS.keys())
                output = self.output.getvalue()
                self.assertIn('Work: C2 C2 C3 C3 C4\n', output)
                self.assertIn('Fetched 5.  5 queued.', output)
                self.assertIn('Factored 5', output)
                self.assertIn('Submitting 5 factorizations.', output)
                self.assertIn('(batch total 2 POSTs, 6 RPCs).', output)
                self.assertIn('Submitted 5', output)
                self.assertNotIn('\n\n', output)
                self.assertNotIn('77 =', output)
                self.assertEqual(self.trace.read_text().splitlines(), [method] * starts)

    def test_parallel_jobs_use_distinct_slots_concurrently(self):
        worker = factordb.Worker(self.configuration(mode='parallel'), Mock())
        worker.state['queue'] = ['77', '91']
        ready = threading.Barrier(2, timeout=5)

        def factor(slot, n):
            ready.wait()
            return FACTORS[n], 0

        with patch.object(factordb, 'timed_factor', side_effect=factor) as jobs:
            worker.run(drain=True)
        self.assertEqual(len({call.args[0] for call in jobs.call_args_list}), 2)

    def test_report_interval_settings(self):
        self.assertEqual(self.configuration()['report_interval'], 60)
        self.assertEqual(self.configuration(report_interval=1.5)['report_interval'], 1.5)
        for value in (-1, float('inf'), float('nan'), True, '60'):
            with self.subTest(value=value), self.assertRaisesRegex(factordb.Error, 'report_interval'):
                self.configuration(report_interval=value)

    def test_zero_report_interval_only_flushes_after_factoring(self):
        cfg = self.configuration(report_interval=0, report_batch_size=1)
        client = Mock()
        worker = factordb.Worker(cfg, client)
        worker.state['queue'] = ['77', '91']
        now = 100

        def factor(slot, n):
            nonlocal now
            client.submit.assert_not_called()
            now += 120
            return FACTORS[n], 120

        with patch.object(factordb.time, 'monotonic', side_effect=lambda: now), \
             patch.object(factordb, 'timed_factor', side_effect=factor), \
             patch.object(factordb, 'REPORT_POST_INTERVAL', 0):
            worker.run(once=True)
        self.assertEqual(client.submit.call_count, 2)
        self.assertIn('Submitted 2', self.output.getvalue())
        self.assertNotIn(' S1', self.output.getvalue())

    def test_background_report_snapshots_and_acknowledges_while_factoring(self):
        cfg = self.configuration(max_digits=4, report_batch_size=2, report_interval=60)
        client = Mock()
        worker = factordb.Worker(cfg, client)
        inputs = list(FACTORS)
        worker.state['queue'] = inputs.copy()
        now = 100
        started, fourth_saved, acknowledged = threading.Event(), threading.Event(), threading.Event()
        sent = []

        def factor(slot, n):
            nonlocal now
            if n == '169':
                # Three results are ready, exceeding the per-POST limit.
                # Cross the deadline while this sole factor slot is busy.
                self.assertFalse(started.is_set())
                now = 160
                self.assertTrue(started.wait(5))
            elif n == '1001':
                fourth_saved.set()
                self.assertTrue(acknowledged.wait(5))
            return FACTORS[n], 1

        def submit(results):
            sent.append([r['n'] for r in results])
            if len(sent) == 1:
                started.set()
                self.assertTrue(fourth_saved.wait(5))
            saved = json.loads(worker.path.read_text())
            pending = [r['n'] for r in saved['pending']]
            if len(sent) == 1:
                self.assertEqual(pending, inputs[:4])
            elif len(sent) == 2:
                self.assertEqual(saved['reported'], inputs[:2])
                self.assertEqual(pending, inputs[2:4])
                acknowledged.set()
            else:
                self.assertEqual(pending, inputs[3:])
            return [dict(created_ids=[]) for r in results]

        client.submit.side_effect = submit
        with patch.object(factordb.time, 'monotonic', side_effect=lambda: now), \
             patch.object(factordb, 'timed_factor', side_effect=factor), \
             patch.object(factordb, 'REPORT_POST_INTERVAL', 0):
            worker.run(once=True)
        self.assertEqual(sent, [inputs[:2], inputs[2:3], inputs[3:]])
        self.assertEqual(worker.state['reported'], inputs)
        self.assertEqual(worker.state['pending'], [])
        self.assertEqual(self.output.getvalue().count(' S3'), 1)
        self.assertIn('Submitting 2 factorizations (3 sent async).', self.output.getvalue())
        self.assertIn('(batch total 3 POSTs, 5 RPCs).', self.output.getvalue())
        self.assertIn('Submitted 2', self.output.getvalue())
        self.assertEqual(self.output.getvalue().count(' total:'), 1)
        self.assertIn('5 total: 5 small, 0 uncr (0 noID), 0 credited.', self.output.getvalue())
        client.download.assert_not_called()

    def test_background_retry_preserves_start_to_start_interval(self):
        cfg = self.configuration(report_interval=60, sleepseconds=1)
        cfg['compact'] = False
        client = Mock()
        worker = factordb.Worker(cfg, client)
        worker.state['queue'] = ['77', '91', '143']
        now = 100
        first_done, second_done = threading.Event(), threading.Event()
        sent = []

        def clock():
            nonlocal now
            if len(sent) == 1:  # Advance through the retry delay.
                now += 1
            return now

        def factor(slot, n):
            nonlocal now
            if n == '91':
                now = 160
                self.assertTrue(first_done.wait(5))
            elif n == '143':
                now = 220  # 60 seconds from the start, only 30 from completion.
                self.assertTrue(second_done.wait(5))
            return FACTORS[n], 1

        def submit(results):
            nonlocal now
            sent.append([r['n'] for r in results])
            if len(sent) == 1:
                raise factordb.Retryable('temporary failure')
            if len(sent) == 2:
                now = 190
            return [dict(created_ids=[]) for r in results]

        def close():
            if len(sent) == 2:
                first_done.set()
            elif len(sent) == 3:
                second_done.set()

        client.submit.side_effect = submit
        client.close.side_effect = close
        with patch.object(factordb.time, 'monotonic', side_effect=clock), \
             patch.object(factordb, 'REPORT_POST_INTERVAL', 0), \
             patch.object(factordb, 'timed_factor', side_effect=factor):
            worker.run(once=True)
        self.assertEqual(sent, [['77'], ['77'], ['91'], ['143']])
        self.assertEqual(worker.state['reported'], ['77', '91', '143'])
        output = self.output.getvalue()
        self.assertIn('temporary failure', output)
        self.assertIn('2 POST attempts', output)
        self.assertEqual(output.count('Submitted 1 '), 3)
        self.assertIn('Submitting 1 factorization (2 sent async).', output)
        self.assertIn('(batch total 4 POSTs, 4 RPCs).', output)
        self.assertEqual(output.count('batch total'), 1)
        self.assertEqual(output.count(' total:'), 1)
        self.assertIn('3 total: 3 small, 0 uncr (0 noID), 0 credited.', output)
        self.assertNotIn(' S1', output)

    def test_partial_batch_is_processed_before_the_next_delayed_fetch(self):
        now = 10.0
        calls = []

        def wait(seconds):
            nonlocal now
            now += seconds

        def exchange(payload):
            params = payload['params']
            calls.append(('download', params['digits'], params['count'], now))
            if len(calls) == 1:
                return {payload['id']: dict(numbers=['77'], partial=True)}
            worker.stop.touch()
            return {payload['id']: dict(numbers=[])}

        def submit(results):
            calls.append(('submit', len(results), now))

        cfg = self.configuration()
        client = factordb.Client(cfg)
        client.exchange = exchange
        client.submit = submit
        worker = factordb.Worker(cfg, client)
        with patch.object(factordb.time, 'monotonic', side_effect=lambda: now), \
             patch.object(worker, 'wait', side_effect=wait) as mock_wait, \
             self.assertRaises(factordb.Stopped):
            worker.run()
        self.assertIn('partial batch', self.output.getvalue())
        mock_wait.assert_called_once_with(3)
        self.assertEqual(calls, [
            ('download', 2, 5, 10.0),
            ('submit', 1, 10.0), ('download', 2, 5, 13.0),
        ])

    def test_drain_reports_pending_and_finishes_all_sizes_across_batch_deadlines(self):
        cfg = self.configuration(batch_time=1, mode='persistent')
        client = Mock()
        client.download.side_effect = AssertionError('drain must not download')
        worker = factordb.Worker(cfg, client)
        worker.state['pending'] = [{'n': '77', 'factors': FACTORS['77']}]
        worker.state['queue'] = ['91', '1001']  # C4 is outside the current C2-C3 range.
        worker.save()
        now = 0
        events = []

        def factor(slot, n):
            nonlocal now
            events.append(('factor', n))
            now += 2
            return slot.factor(n), 2

        def submit(results):
            events.append(('submit', [r['n'] for r in results]))

        client.submit.side_effect = submit
        with patch.object(sys, 'argv', ['factordb.py', '--config', str(self.config_path), '--drain']), \
             patch.object(factordb, 'Client', return_value=client), \
             patch.object(factordb, 'timed_factor', side_effect=factor), \
             patch.object(factordb.time, 'monotonic', side_effect=lambda: now):
            self.assertEqual(factordb.main(), 0)
        self.assertEqual(events, [('submit', ['77']), ('factor', '91'), ('submit', ['91']),
                                  ('factor', '1001'), ('submit', ['1001'])])
        self.assertEqual(self.trace.read_text().splitlines(), ['msiqs'])
        saved = json.loads(worker.path.read_text())
        self.assertEqual(saved['queue'], [])
        self.assertEqual(saved['pending'], [])
        self.assertEqual(saved['reported'], ['77', '91', '1001'])
        client.download.assert_not_called()

    def test_drain_empty_and_pending_only_need_no_backend(self):
        cfg = self.configuration(exec_msiqs='missing/msiqs')
        client = Mock()
        client.download.side_effect = AssertionError('drain must not download')
        worker = factordb.Worker(cfg, client)
        worker.run(drain=True)
        client.submit.assert_not_called()
        pending = [{'n': '77', 'factors': FACTORS['77']}]
        worker.state['pending'] = pending
        worker.run(drain=True)
        client.submit.assert_called_once_with(pending)
        client.download.assert_not_called()
        self.assertEqual(json.loads(worker.path.read_text())['pending'], [])

    def test_drain_honors_stop_after_reporting_pending(self):
        client = Mock()
        worker = factordb.Worker(self.configuration(), client)
        worker.state['queue'] = ['91']
        worker.state['pending'] = [{'n': '77', 'factors': FACTORS['77']}]
        worker.stop.touch()
        with self.assertRaises(factordb.Stopped):
            worker.run(drain=True)
        client.download.assert_not_called()
        client.submit.assert_called_once()
        self.assertEqual(json.loads(worker.path.read_text())['queue'], ['91'])
        self.assertFalse(self.trace.exists())

    def test_drain_rejects_conflicting_commands_before_contacting_factordb(self):
        for other in ('--once', 'fetch', 'submit'):
            with self.subTest(other=other), patch.object(sys, 'argv', ['factordb.py', '--drain', other]), \
                 patch.object(sys, 'stderr', io.StringIO()), patch.object(factordb, 'Client') as client:
                with self.assertRaises(SystemExit) as error:
                    factordb.main()
                self.assertEqual(error.exception.code, 2)
                client.assert_not_called()

    def test_once_leaves_other_sizes_and_interrupted_drain_resumes_submission(self):
        cfg = self.configuration()
        client = Mock()
        client.download.side_effect = AssertionError('saved work should suffice')
        worker = factordb.Worker(cfg, client)
        worker.state['queue'] = ['77', '1001']
        worker.run(once=True)
        self.assertEqual(worker.state['queue'], ['1001'])
        client.submit.side_effect = [KeyboardInterrupt(), None]
        with self.assertRaises(KeyboardInterrupt):
            worker.run(drain=True)
        resumed = factordb.Worker(cfg, client)
        self.assertEqual(resumed.state['pending'], [{'n': '1001', 'factors': FACTORS['1001']}])
        resumed.run(drain=True)
        self.assertEqual(resumed.state['reported'], ['77', '1001'])
        self.assertEqual(self.trace.read_text().splitlines(), ['msiqs', 'msiqs'])
        client.download.assert_not_called()

    def test_fetch_saves_valid_items_around_bad_download_items(self):
        download = Mock(return_value=['77', 'unsupported(5)', '143', '91'])
        worker = factordb.Worker(self.configuration(max_digits=2), SimpleNamespace(download=download))
        worker.fetch()
        self.assertEqual(worker.state['queue'], ['77', '91'])
        self.assertEqual(json.loads(worker.path.read_text())['queue'], ['77', '91'])
        self.assertIn('rejected 2 invalid items', self.output.getvalue())

    def test_submission_retries_saved_results_and_counts_post_attempts(self):
        submit = Mock(side_effect=[factordb.Retryable('temporary failure'), None])
        client = Mock(download=lambda digits, count: ['77'], submit=submit)
        worker = factordb.Worker(self.configuration(max_digits=2), client)
        pending = [{'n': '77', 'factors': FACTORS['77']}]

        def wait(seconds):
            self.assertEqual(seconds, 9)
            self.assertEqual(json.loads(worker.path.read_text())['pending'], pending)

        with patch.object(worker, 'wait', side_effect=wait) as mock_wait:
            worker.run(once=True)
        mock_wait.assert_called_once()
        self.assertEqual(submit.call_count, 2)
        for call in submit.call_args_list:
            self.assertEqual(call.args, (pending,))
        self.assertIn('Submitting 1 factorization.', self.output.getvalue())
        self.assertIn('(batch total 3 POSTs, 3 RPCs).', self.output.getvalue())
        self.assertEqual(worker.state['pending'], [])
        self.assertEqual(worker.state['reported'], ['77'])

    def test_download_retries_count_only_toward_first_factoring_batch(self):
        cfg = self.configuration(batch_time=1)
        client = Mock()
        client.download.side_effect = [factordb.Retryable('temporary failure'), ['77', '91']]
        worker = factordb.Worker(cfg, client)
        now = 100

        def factor(slot, n):
            nonlocal now
            now += 2
            return FACTORS[n], 2

        with patch.object(worker, 'wait'), \
             patch.object(factordb.time, 'monotonic', side_effect=lambda: now), \
             patch.object(factordb, 'timed_factor', side_effect=factor):
            worker.run(once=True)
            worker.run(once=True)
        totals = [line.split(' (batch total ')[1] for line in self.output.getvalue().splitlines()
                  if ' (batch total ' in line]
        self.assertEqual(totals, ['3 POSTs, 3 RPCs).', '1 POST, 1 RPC).'])
        self.assertEqual(self.output.getvalue().count('1 total: 1 small, 0 uncr (0 noID), 0 credited.'), 2)

    def test_submission_chunks_two_thousand_pending_results(self):
        self.config_path.write_text('{}', encoding='utf-8')
        cfg = factordb.configuration(SimpleNamespace(config=self.config_path, command='submit', verbose=False))
        cfg['work_dir'].mkdir()
        self.assertEqual(cfg['batch_size'], 160)
        self.assertEqual(cfg['report_batch_size'], 800)
        pending = [{'n': str(2 * n), 'factors': ['2', str(n)]} for n in range(1000, 3000)]
        targets = [result['n'] for result in pending]
        submitted = []

        def submit(results):
            offset = len(submitted)
            saved = json.loads(worker.path.read_text())
            self.assertEqual(saved['pending'], pending[offset:])
            self.assertEqual(saved['reported'], targets[:offset])
            self.assertEqual(saved['queue'], targets[offset:] + ['77'])
            self.assertEqual(results, pending[offset:offset + 800])
            submitted.extend(result['n'] for result in results)

        worker = factordb.Worker(cfg, SimpleNamespace(submit=submit))
        worker.state.update(queue=targets + ['77'], pending=pending.copy())
        worker.save()
        with patch.object(factordb.time, 'sleep'):
            worker.submit()
        self.assertEqual(submitted, targets)
        self.assertIn('Submitting 2000 factorizations.', self.output.getvalue())
        self.assertIn('(batch total 3 POSTs, 2000 RPCs).', self.output.getvalue())
        saved = json.loads(worker.path.read_text())
        self.assertEqual(saved['pending'], [])
        self.assertEqual(saved['reported'], targets)
        self.assertEqual(saved['queue'], ['77'])

    def test_interrupted_submission_resumes_at_unacknowledged_chunk(self):
        cfg = self.configuration(command='submit', report_batch_size=2)
        pending = [dict(n=n, factors=factors) for n, factors in FACTORS.items()]
        submit = Mock(side_effect=[None, factordb.Retryable('temporary failure'),
                                   factordb.Retryable('temporary failure')])
        worker = factordb.Worker(cfg, SimpleNamespace(submit=submit))
        worker.state['pending'] = pending.copy()
        worker.save()
        with patch.object(factordb.time, 'sleep'), \
             patch.object(worker, 'wait', side_effect=[None, factordb.Stopped()]), \
             self.assertRaises(factordb.Stopped):
            worker.submit()
        self.assertEqual([call.args[0] for call in submit.call_args_list],
                         [pending[:2], pending[2:4], pending[2:4]])
        saved = json.loads(worker.path.read_text())
        self.assertEqual(saved['pending'], pending[2:])
        self.assertEqual(saved['reported'], [r['n'] for r in pending[:2]])

        resumed_submit = Mock()
        resumed = factordb.Worker(cfg, SimpleNamespace(submit=resumed_submit))
        with patch.object(factordb.time, 'sleep'):
            resumed.submit()
        self.assertEqual([call.args[0] for call in resumed_submit.call_args_list],
                         [pending[2:4], pending[4:]])
        saved = json.loads(resumed.path.read_text())
        self.assertEqual(saved['pending'], [])
        self.assertEqual(saved['reported'], list(FACTORS))

    def test_report_batch_size_has_independent_rpc_limit(self):
        for value in (1, 1000):
            with self.subTest(value=value):
                cfg = self.configuration(command='submit', batch_size=5000, report_batch_size=value)
                self.assertEqual(cfg['report_batch_size'], value)
        for value in (0, 1001, 5.5, True):
            with self.subTest(value=value), self.assertRaisesRegex(factordb.Error, 'report_batch_size'):
                self.configuration(command='submit', report_batch_size=value)

    def test_factor_failure_keeps_input_and_saves_pending_results(self):
        cases = [('msiqs', 'new'), ('msiqs', 'persistent')]
        if hasattr(os, 'mkfifo'):
            cases.append(('yafu', 'persistent'))
        for method, mode in cases:
            with self.subTest(method=method, mode=mode):
                # The second response has a valid product but echoes the previous target.
                client = Mock(download=lambda digits, count: ['77', '99'] if digits == 2 else [])
                cfg = self.configuration(method, mode=mode, work_dir=f'{method}-{mode}')
                worker = factordb.Worker(cfg, client)
                with self.assertRaisesRegex(factordb.Error, '99'):
                    worker.run(once=True)
                saved = json.loads(worker.path.read_text())
                self.assertEqual(saved['queue'], ['99'])
                self.assertEqual(saved['pending'], [{'n': '77', 'factors': FACTORS['77']}])
                client.submit.assert_not_called()

    def test_cli_progress_defaults_to_compact(self):
        for flag in (None, '--compact', '-v', '--verbose'):
            with self.subTest(flag=flag):
                self.output.seek(0)
                self.output.truncate()
                self.configuration(work_dir=f'output-{flag}')
                argv = ['factordb.py', '--config', str(self.config_path), '--once']
                if flag:
                    argv.append(flag)
                client = Mock()
                client.download.return_value = ['77', '91']
                with patch.object(sys, 'argv', argv), patch.object(factordb, 'Client', return_value=client):
                    self.assertEqual(factordb.main(), 0)
                output = self.output.getvalue()
                verbose = flag in ('-v', '--verbose')
                self.assertEqual('Work: C2 C2\n' in output, not verbose)
                self.assertEqual('Factoring C2: 77' in output, verbose)
                self.assertEqual('77 = 7 * 11 (' in output, verbose)
                self.assertIn('Factored 2 in ', output)
                self.assertIn('Submitted 2', output)

    def test_cli_rejects_conflicting_output_flags(self):
        with patch.object(sys, 'argv', ['factordb.py', '--compact', '-v']), \
             patch.object(sys, 'stderr', io.StringIO()), patch.object(factordb, 'Client') as client:
            with self.assertRaises(SystemExit) as error:
                factordb.main()
            self.assertEqual(error.exception.code, 2)
            client.assert_not_called()

    def test_startup_summary_uses_effective_settings_once(self):
        self.configuration('mpu', batch_size=160)
        argv = ['factordb.py', '--config', str(self.config_path), '--once', '--compact',
                '--method', 'msiqs', '--mode', 'parallel', '--threads', '16',
                '--min-digits', '73', '--max-digits', '90']
        client = Mock()
        client.download.return_value = []
        with patch.object(sys, 'argv', argv), patch.object(factordb, 'Client', return_value=client):
            self.assertEqual(factordb.main(), 0)
        lines = self.output.getvalue().splitlines()
        summary = 'msiqs parallel 16 threads, digits 73-90, batch size 160'
        self.assertEqual(lines[0], summary)
        self.assertEqual(lines.count(summary), 1)

    def test_startup_summary_describes_the_requested_work(self):
        cfg = self.configuration('yafu', min_digits=74, max_digits=74, threads=1)
        summary = factordb.startup_summary
        self.assertEqual(summary(cfg, 'run', False), 'yafu new 1 thread, digits 74, batch size 5')
        self.assertEqual(summary(cfg, 'run', True), 'yafu new 1 thread, draining all queued inputs')
        self.assertEqual(summary(cfg, 'fetch', False), 'fetch, digits 74, batch size 5')
        self.assertEqual(summary(cfg, 'submit', False), 'submit, report batch size 800')
        cfg.update(method='msiqs', mode='persistent', threads=256, min_digits=1000,
                   max_digits=1300, batch_size=10000)
        self.assertLessEqual(len(summary(cfg, 'run', False)), 80)

    def test_mode_validation_and_cli_override(self):
        for mode in ('new', 'persistent'):
            with self.subTest(mode=mode), self.assertRaisesRegex(factordb.Error, 'mpu'):
                self.configuration('mpu', threads=2, mode=mode)
        with self.assertRaisesRegex(factordb.Error, 'mode'):
            self.configuration(mode='unknown')
        self.configuration(mode='new')
        argv = ['factordb.py', '--config', str(self.config_path),
                '--method', 'mpu', '--mode', 'parallel', '--once']
        with patch.object(sys, 'argv', argv), patch.object(factordb, 'Client'), \
             patch.object(factordb, 'Worker') as worker:
            self.assertEqual(factordb.main(), 0)
            self.assertEqual(worker.call_args.args[0]['mode'], 'parallel')

    def test_configuration_only_resolves_the_chosen_backend_in_run_mode(self):
        cfg = self.configuration('yafu', exec_msiqs='missing/msiqs', exec_mpu='missing/mpu')
        self.assertEqual(Path(cfg['executable']), (self.base / 'yafu.py').resolve())
        cfg = self.configuration('mpu', command='submit', exec_mpu='missing/mpu')
        self.assertNotIn('executable', cfg)

    def test_windows_suffix_for_explicit_executable_path(self):
        executable = self.base / 'factordb-batch-worker.exe'
        executable.touch()
        with patch.object(factordb, 'os', SimpleNamespace(name='nt', environ=os.environ)):
            cfg = self.configuration('mpu', exec_mpu='./factordb-batch-worker')
        self.assertEqual(Path(cfg['executable']), executable.resolve())


if __name__ == '__main__':
    unittest.main()
