#!/usr/bin/env python3
"""Exercise dmsiqs leases, framing, 3LP factorization, and journal recovery."""

import argparse
from contextlib import ExitStack, contextmanager
import errno
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import zlib


# The same known-factor 270-bit fixture as tests/journal/test-tlp.py.
N = 1148829108227602429702806949260709092933481257528975829355909861594747665058507777
P = 27062981639101571779863334701788273295629
Q = 42450204620755190797397639599411846697413

# Synthetic balanced 499-bit composite for setup and bounded collection.
LARGE_P = 1130782121458165970933310400475467850129589694000396133197827968827276669067
LARGE_Q = 1356938545749799165119972480570561420155507632800475359837393562592732042417
RSA_110 = 35794234179725868774991807832568455403003778024228226193532908190484670252364677411513516111204504060317568667
RSA_160 = 2152741102718889701896015201312825429257773588845675980170497676778133145218859135673011059773491059602497907111585214302079314665202840140619946994927570407753
# Balanced 596-bit composite with a factor base exceeding the legacy row width.
WIDE_N = 170194974504884476813985478784207781584494864994318700976384382663093181718107560692178215394484201743463960273931585516699403276001081794459064508787260301606529625781139227492583

CLAIM, GRANTED, BUSY, SETUP, FAMILY, ERROR, PING, PONG = 1, 2, 3, 4, 6, 14, 15, 16
READY, DONE, RELATIONS, DIVISOR, PAUSE, PAUSED, END, ENDED = 5, 7, 8, 9, 10, 11, 12, 13
REGISTER, REGISTERED, LIST, LISTED = 17, 18, 19, 20
RELATIONS_CPU = 21
REPORT_STALL, REGISTER_MANAGED, STALLED, REPAIRED = 22, 23, 24, 25
CLAIM_SETUP, NEED_FACTOR_BASE = 26, 27
BULK_ATTACH = 28
WITHDRAW_MANAGED = 40
CHECKPOINT_CLAIM = b"\x01"
CHECKPOINT_RSS_CLAIM = b"\x03"
SPLIT_CLAIM = b"\x27"
BULK_TOKEN_BYTES = 16
SETUP_RETRY_ERROR = b"temporarily unable to start sieve pool"
HEADER = struct.Struct("!4sHHI")
CPU_USAGE = struct.Struct("!QQ")
CPU_RSS_USAGE = struct.Struct("!QQQ")
QUEUE_STATUS = struct.Struct("!QQQIIQ")
JOURNAL_V2 = b"MPUSIQJ\0" + struct.pack("<II", 2, 0x01020304)
JOURNAL_FRAME = struct.Struct("<4sIQIIQQQII")
JOURNAL_BATCH, JOURNAL_JOB_END, JOURNAL_SOLVE, JOURNAL_COLLECTION = 3, 6, 7, 8
JOURNAL_ACCOUNTING, JOURNAL_SPLIT = 9, 10
# BATCH progress stores the count of retained 3LP originals at u64 index 20.
JOURNAL_ORIGINALS_OFFSET = 20 * 8
ROOT = Path(__file__).resolve().parents[1]
COORDINATOR_PROGRAM = ROOT / "tools" / "dmsiqs-coordinator.py"


def read_exact(sock, length):
    pending = bytearray()
    while len(pending) < length:
        part = sock.recv(length - len(pending))
        if not part:
            raise EOFError("worker closed the connection")
        pending.extend(part)
    return bytes(pending)


def send(sock, kind, body=b"", version=1):
    sock.sendall(HEADER.pack(b"DMSQ", version, kind, len(body)) + body)


def receive(sock, deadline=None):
    original_timeout = sock.gettimeout()
    try:
        while True:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("waiting for worker frame")
                sock.settimeout(remaining)
            magic, version, kind, length = HEADER.unpack(read_exact(sock, HEADER.size))
            maximum = (40 if kind == SETUP else 1) * 1024 * 1024
            assert magic == b"DMSQ" and version == 1 and length <= maximum
            body = read_exact(sock, length)
            if kind != PING:
                return kind, body
            assert not body
            send(sock, PONG)
    finally:
        if deadline is not None:
            sock.settimeout(original_timeout)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def worker(executable, name, threads, *, log=None, registry=None, pool="default",
           bind=None, external=None, verbose=False, args=(), cwd=None):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    endpoint = ("127.0.0.1", port)
    with ExitStack() as stack:
        if cwd is None and "--eager-release-managed" in args:
            cwd = stack.enter_context(tempfile.TemporaryDirectory(prefix="dmsiqs-managed-worker-"))
        errors = log if log is not None else stack.enter_context(tempfile.TemporaryFile(mode="w+t"))
        command = [str(Path(executable).resolve()), "--mode", "worker", "--name", name, "-t", str(threads), *args]
        if verbose:
            command.append("-vvv")
        command.extend(("--port", str(port)) if bind is None else ("--bind", f"{bind}:{port}"))
        if registry is not None:
            command.extend(("--pool", pool))
            if bind is None:
                command.extend(("--coordinator", registry, "--advertise", "127.0.0.1"))
            else:
                command.extend(("--coord", registry))
                if external is not None:
                    command.extend(("--external", external))
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors, cwd=cwd)
        try:
            yield endpoint, process
        except Exception:
            errors.seek(0)
            print(errors.read()[-2400:], end="")
            raise
        finally:
            stop(process)


def claim(endpoint, process, *, fragmented=False, features=b"", compact_setup=None):
    deadline = time.monotonic() + 10
    while process.poll() is None and time.monotonic() < deadline:
        try:
            sock = socket.create_connection(endpoint, timeout=1)
        except ConnectionRefusedError:
            time.sleep(0.025)
            continue
        sock.settimeout(5)
        try:
            if compact_setup is not None:
                send(sock, CLAIM_SETUP, compact_setup)
            elif fragmented:
                header = HEADER.pack(b"DMSQ", 1, CLAIM, len(features))
                sock.sendall(header[:3])
                time.sleep(0.025)
                sock.sendall(header[3:] + features)
            else:
                send(sock, CLAIM, features)
            kind, reply = receive(sock)
            if kind == GRANTED:
                return sock, reply
            assert (kind, reply) == (BUSY, b"")
        except BaseException:
            sock.close()
            raise
        sock.close()
        time.sleep(0.025)
    raise RuntimeError(f"worker {endpoint} failed to grant a lease")


def identity(body):
    fields = []
    for _ in range(4):
        length = body[0]
        assert 0 < length <= 127 and len(body) >= 1 + length
        fields.append(body[1:1 + length].decode("ascii", errors="replace"))
        body = body[1 + length:]
    return fields, struct.unpack("!I", body)[0]


def protocol(executable):
    with worker(executable, "check-lease", 2) as (endpoint, process):
        first, report = claim(endpoint, process, fragmented=True)
        with first:
            fields, threads = identity(report)
            assert fields[0] == "check-lease" and all(fields) and threads == 2
            with socket.create_connection(endpoint, timeout=5) as second:
                send(second, CLAIM, CHECKPOINT_RSS_CLAIM)
                assert receive(second) == (BUSY, b"")
            send(first, SETUP, b"\x00")
            assert receive(first) == (ERROR, b"invalid sieve setup")
        second, _ = claim(endpoint, process)
        with second:
            send(second, FAMILY)
            kind, error = receive(second)
            assert kind == ERROR and error
        # A version mismatch is rejected before either side reads the payload.
        third, _ = claim(endpoint, process)
        with third:
            send(third, SETUP, version=2)
            try:
                read_exact(third, 1)
            except (EOFError, ConnectionResetError):
                pass
            else:
                raise AssertionError("worker accepted the wrong protocol version")
        replacement, _ = claim(endpoint, process)
        replacement.close()
    print("PASS distributed protocol: identity, fragmented claim, exclusive lease, invalid setup and version, reacquire")


def mock_family(kind, body):
    assert kind == FAMILY and len(body) > 12 and len(body) % 4 == 0
    family_id, limit = struct.unpack_from("!QI", body)
    assert family_id > 0 and limit > 0
    return family_id, limit, body[12:]


def grant_mock(sock, name, threads=1, token=b""):
    fields = (name.encode("ascii"), b"loopback", b"mock", b"mock")
    identity_body = b"".join(bytes((len(field),)) + field for field in fields)
    send(sock, GRANTED, identity_body + struct.pack("!I", threads) + token)


def claim_compact_mock(sock, name):
    kind, setup = receive(sock)
    assert kind == CLAIM_SETUP and setup[:1] == CHECKPOINT_RSS_CLAIM, (kind, setup[:1])
    grant_mock(sock, name)
    return setup, mock_family(*receive(sock))


def claim_mock(sock, name, deadline):
    grant_mock(sock, name)
    kind, setup = receive(sock, deadline)
    assert kind == SETUP and setup
    return setup


def setup_mock(sock, name, timeout=20):
    deadline = time.monotonic() + timeout
    setup = claim_mock(sock, name, deadline)
    send(sock, READY, struct.pack("!I", 2))
    assigned = [mock_family(*receive(sock, deadline)) for _ in range(2)]
    return setup, assigned


def finish_mock(sock, assigned, cpu=b""):
    divisor = P.to_bytes((P.bit_length() + 7) // 8, "big")
    send(sock, DIVISOR, bytes((len(divisor),)) + divisor)
    assert receive(sock) == (PAUSE, b"")
    for family_id, _, _ in assigned:
        send(sock, DONE, struct.pack("!QI", family_id, 1))
    send(sock, PAUSED)
    assert receive(sock) == (END, b"")
    send(sock, ENDED, cpu)


@contextmanager
def mock_listener():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(20)
        yield listener, f"127.0.0.1:{listener.getsockname()[1]}"


@contextmanager
def accept_legacy_claim(listener, features=CHECKPOINT_RSS_CLAIM, *, silent=False):
    for attempt in range(2):
        with listener.accept()[0] as peer:
            peer.settimeout(20)
            kind, body = receive(peer)
            if attempt == 0 and kind == CLAIM_SETUP:
                assert body[:1] == CHECKPOINT_RSS_CLAIM
                if not silent:
                    send(peer, ERROR, b"expected worker claim")
                continue
            assert (kind, body) == (CLAIM, features)
            yield peer
            return


def check_split_worker(endpoint, process, setup, family, compact):
    control, hello = claim(endpoint, process, compact_setup=compact)
    family_id, = struct.unpack_from("!Q", family)
    with control, socket.create_connection(endpoint, timeout=5) as bulk:
        _, threads = identity(hello[:-BULK_TOKEN_BYTES])
        assert threads == 1
        send(bulk, BULK_ATTACH, hello[-BULK_TOKEN_BYTES:])
        send(control, FAMILY, family)
        deadline = time.monotonic() + 60
        assert receive(control, deadline) == (NEED_FACTOR_BASE, b"")
        send(control, SETUP, setup)
        assert receive(control, deadline) == (READY, struct.pack("!II", 2, threads))
        kind, body = receive(control, deadline)
        assert kind == DONE and body[:-QUEUE_STATUS.size] == family[:12]
        # Leave bulk unread until PAUSED has arrived on control. Its announced
        # batch count is what permits the host to finish draining the job.
        send(control, PAUSE)
        kind, body = receive(control, deadline)
        assert kind == PAUSED
        batches, = struct.unpack("!Q", body)
        assert batches > 0
        count = 0
        checkpoints = []
        sequences = []
        for _ in range(batches):
            kind, body = receive(bulk, deadline)
            assert kind == RELATIONS_CPU
            records, = struct.unpack_from("!I", body)
            count += records
            seq, last_id, _, _, _, published = QUEUE_STATUS.unpack_from(
                body, len(body) - QUEUE_STATUS.size)
            assert records > 0 and last_id == family_id and published == count
            sequences.append(seq)
            checkpoints.append(CPU_USAGE.unpack_from(
                body, len(body) - QUEUE_STATUS.size - CPU_USAGE.size))
        assert all(a < b for a, b in zip(sequences, sequences[1:]))
        send(control, END)
        kind, body = receive(control, deadline)
        assert kind == ENDED
        user, system, rss = CPU_RSS_USAGE.unpack(body)
        assert user > 0 and rss > 0
        for earlier, later in zip(checkpoints, checkpoints[1:] + [(user, system)]):
            assert all(a <= b for a, b in zip(earlier, later)), (earlier, later)

        send(control, SETUP, setup)
        assert receive(control, deadline) == (READY, struct.pack("!II", 2, threads))
        send(control, FAMILY, family)
        kind, body = receive(control, deadline)
        assert kind == DONE and body[:-QUEUE_STATUS.size] == family[:12]
        send(control, PAUSE)
        kind, body = receive(control, deadline)
        assert kind == PAUSED and struct.unpack("!Q", body)[0] > 0
        kind, body = receive(bulk, deadline)
        assert kind == RELATIONS_CPU and QUEUE_STATUS.unpack_from(
            body, len(body) - QUEUE_STATUS.size)[-1] == struct.unpack_from("!I", body)[0]
        bulk.close()
        # The control socket is still open locally. A fresh claim must be
        # possible once the worker notices loss of its relation socket.
        replacement, _ = claim(endpoint, process)
        replacement.close()
    print(f"PASS split worker: factor-base fallback, {batches} 3LP batches drained, CPU accounted, lease reclaimed after bulk loss")


def check_compact_setup(executable):
    with mock_listener() as (listener, endpoint), tempfile.TemporaryFile(mode="w+t") as log:
        host = subprocess.Popen([str(executable), "--worker", endpoint, "--3lp", str(N)],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            with listener.accept()[0] as peer:
                peer.settimeout(20)
                compact, first = claim_compact_mock(peer, "check-compact-host")
                # Hold READY until the host sends a family and the full fallback.
                send(peer, NEED_FACTOR_BASE)
                kind, setup = receive(peer)
                assert kind == SETUP and setup
                fb_size, = struct.unpack_from("!I", setup, 1 + setup[0] + 4)
                header_size = len(setup) - 9 * fb_size
                assert 0 < header_size < len(compact) < len(setup) // 8
                assert compact[1:1 + header_size] == setup[:header_size]
                send(peer, READY, struct.pack("!II", 2, 1))
                second = mock_family(*receive(peer))
                assert second[0] > first[0] and second[2] != first[2], (first, second)
                finish_mock(peer, [first, second], CPU_RSS_USAGE.pack(0, 0, 0))
            assert host.wait(timeout=20) == 0
            log.seek(0)
            assert f"{N}: {P} {Q}" in log.read().splitlines()
        except Exception:
            stop(host)
            log.seek(0)
            print(log.read()[-3000:], end="")
            raise
        finally:
            stop(host)

    mismatched = bytearray(compact)
    mismatched[1 + header_size] ^= 1
    family_id, limit, indices = first
    budget = min(limit, 128)
    assignment = struct.pack("!QI", family_id, budget) + indices
    with worker(executable, "check-compact-worker", 1) as (endpoint, process):
        for mismatch, claim_body in ((False, compact), (True, bytes(mismatched))):
            peer, report = claim(endpoint, process, compact_setup=claim_body)
            with peer:
                fields, threads = identity(report)
                assert fields[0] == "check-compact-worker" and threads == 1
                send(peer, FAMILY, assignment)
                deadline = time.monotonic() + 20
                if mismatch:
                    assert receive(peer, deadline) == (NEED_FACTOR_BASE, b"")
                    send(peer, SETUP, setup)
                assert receive(peer, deadline) == (READY, struct.pack("!II", 2, 1))
                for expected in ((DONE, struct.pack("!QI", family_id, budget)), (PAUSED, b"")):
                    while True:
                        kind, body = receive(peer, deadline)
                        if kind == expected[0]:
                            assert body == expected[1]
                            break
                        assert kind == RELATIONS_CPU, kind
                    if kind == DONE:
                        send(peer, PAUSE)
                send(peer, END)
                kind, body = receive(peer, deadline)
                assert kind == ENDED and len(body) == CPU_RSS_USAGE.size
        check_split_worker(endpoint, process, setup, assignment, SPLIT_CLAIM + mismatched[1:])
    print("PASS compact startup: family before READY, same-lease factor-base fallback, and staged work preserved")


def wait_for_host_log(process, path, matches):
    deadline = time.monotonic() + 10
    while process.poll() is None and time.monotonic() < deadline:
        output = path.read_text()
        if matches(output):
            return
        time.sleep(0.05)
    raise AssertionError("host did not reach the expected state\n" + path.read_text()[-3000:])


@contextmanager
def local_worker_host(executable, log_path, *args, stdin=None):
    with log_path.open("w") as log:
        process = subprocess.Popen([str(executable), *args], stdin=stdin, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield process
        except Exception:
            print(log_path.read_text()[-3000:], end="")
            # Clean up the whole test group even if the managed worker leaks.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
        finally:
            stop(process)


def local_worker_endpoint(output, threads):
    banner = re.search(r"^dmsiqs: worker local listening on 127\.0\.0\.1:(\d+) "
                       rf"with {threads} sieve threads$", output, re.M)
    assert banner, output[-3000:]
    return ("127.0.0.1", int(banner[1]))


def check_local_worker_stopped(output, threads):
    endpoint = local_worker_endpoint(output, threads)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(endpoint, timeout=0.25):
                pass
        except ConnectionRefusedError:
            return
        time.sleep(0.05)
    raise AssertionError(f"local worker still listening at {endpoint}")


def check_local_worker(executable):
    for args in (("--local", "0", str(N)), ("--local", "-1", str(N)),
                 ("--local", "bad", str(N)), ("--local", "1", "--local", "2", str(N)),
                 ("--mode", "worker", "--local", "1")):
        result = subprocess.run([str(executable), *args], text=True, capture_output=True, timeout=5)
        assert result.returncode == 2 and "usage:" in result.stderr, (args, result.stderr)

    with tempfile.TemporaryDirectory(prefix="dmsiqs-local-") as directory:
        log_path = Path(directory) / "host.log"
        with mock_listener() as (listener, endpoint), local_worker_host(
            executable, log_path, "--local", "2", "--worker", endpoint, "-t", "3", "-vvv",
            "--worker-report", "1", "--3lp", str(N),
        ) as process:
            with accept_legacy_claim(listener) as peer:
                _, assigned = setup_mock(peer, "check-extra-worker")
                wait_for_host_log(process, log_path, lambda output: re.search(
                    r"^#   local \(127\.0\.0\.1:\d+\) sieving: [\d.]+ polys/s, [1-9][\d.]* rels/s",
                    output, re.M,
                ))
                finish_mock(peer, assigned, CPU_RSS_USAGE.pack(0, 0, 0))
            assert process.wait(timeout=20) == 0
            output = log_path.read_text()
            assert f"{N}: {P} {Q}" in output.splitlines()
            assert "# dmsiqs remote collection, up to 3 solver threads" in output
            assert re.search(r"^# dmsiqs worker local \(127\.0\.0\.1:\d+\) ready: 2 sieve threads", output, re.M)
            report = next(line for line in output.splitlines() if line.startswith("# dmsiqs worker local (")
                          and "families with confirmed work" in line)
            assert "1/1 jobs reported" in report, report
            if sys.platform in ("darwin", "linux"):
                assert "peak RSS" in report, report
            check_local_worker_stopped(output, 2)

        with local_worker_host(executable, log_path, "--local", "1", "-vv", str(RSA_110)) as process:
            wait_for_host_log(process, log_path, lambda output: re.search(
                r"^# dmsiqs worker local \(127\.0\.0\.1:\d+\) ready: 1 sieve threads", output, re.M,
            ))
            process.kill()
            assert process.wait(timeout=10) == -signal.SIGKILL
            check_local_worker_stopped(log_path.read_text(), 1)

        journal = Path(directory) / "suspended.journal"
        with local_worker_host(executable, log_path, "--local", "1", "--journal", str(journal), "-",
                               stdin=subprocess.PIPE) as process:
            wait_for_host_log(process, log_path, lambda output: "worker local listening" in output)
            endpoint = local_worker_endpoint(log_path.read_text(), 1)
            # Wait until the worker has passed its startup handshake. Stop its
            # isolated process group and resume only the host.
            with socket.create_connection(endpoint, timeout=5) as peer:
                send(peer, PING)
                assert receive(peer) == (PONG, b"")
            os.killpg(process.pid, signal.SIGSTOP)
            os.kill(process.pid, signal.SIGCONT)
            process.communicate(b"invalid\n", timeout=5)
            output = log_path.read_text()
            assert process.returncode == 2 and "--journal requires one input on stdin" in output
            check_local_worker_stopped(output, 1)
    print("PASS local worker: CLI validation, mixed collection, accounting, and process cleanup")


@contextmanager
def coordinator(port=None, ttl=12, *, bind=None):
    command = [sys.executable, str(COORDINATOR_PROGRAM), "--ttl", str(ttl)]
    if bind is None and port is None:
        bind = "127.0.0.1:0"
    if bind is not None:
        command.extend(("--bind", bind))
    if port is not None:
        command.extend(("--port", str(port)))
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True) as process:
        try:
            assert select.select([process.stderr], [], [], 5)[0], "coordinator did not start"
            line = process.stderr.readline().strip()
            assert line.startswith("dmsiqs coordinator listening on "), line
            yield line.split()[-1], process
        finally:
            stop(process)


def registry_request(registry, kind, pool, *, name=None, endpoint=None):
    host, port = registry.rsplit(":", 1)
    pool = pool.encode("ascii")
    body = bytes((len(pool),)) + pool
    if name is not None:
        name = name.encode("ascii")
        body += bytes((len(name),)) + name
    if endpoint is not None:
        endpoint = endpoint.encode("ascii")
        body += struct.pack("!I", len(endpoint)) + endpoint
    with socket.create_connection((host.strip("[]"), int(port)), timeout=5) as sock:
        send(sock, kind, body)
        return receive(sock)


def registry_listing(*endpoints):
    return (LISTED, struct.pack("!I", len(endpoints)) + b"".join(
        struct.pack("!I", len(endpoint)) + endpoint.encode("ascii") for endpoint in sorted(endpoints)))


def check_managed_withdrawal():
    first, moved = "127.0.0.1:5001", "127.0.0.1:5002"
    with coordinator() as (registry, _):
        def request(kind, name=None, endpoint=None, pool="fleet"):
            return registry_request(registry, kind, pool, name=name, endpoint=endpoint)

        accepted = (REGISTERED, b"")
        assert request(REGISTER_MANAGED, "worker", first) == accepted
        assert request(REGISTER_MANAGED, "worker", moved) == accepted
        assert request(WITHDRAW_MANAGED, "worker", first)[0] == ERROR
        assert request(WITHDRAW_MANAGED, "worker", "invalid")[0] == ERROR
        host, port = registry.rsplit(":", 1)
        identity = b"\x05fleet\x06worker" + struct.pack("!I", len(moved)) + moved.encode("ascii")
        for malformed in (identity[:-1], identity + b"extra"):
            with socket.create_connection((host, int(port)), timeout=5) as peer:
                send(peer, WITHDRAW_MANAGED, malformed)
                assert receive(peer)[0] == ERROR
        assert request(LIST) == registry_listing(moved)
        assert request(REGISTER, "ordinary", first) == accepted
        assert request(WITHDRAW_MANAGED, "ordinary", first)[0] == ERROR
        assert request(REGISTER_MANAGED, "replacement", moved) == accepted
        assert request(REGISTER_MANAGED, "worker", moved, "other") == accepted
        assert request(WITHDRAW_MANAGED, "worker", moved) == accepted
        assert request(WITHDRAW_MANAGED, "worker", moved) == accepted
        assert request(LIST) == registry_listing(first, moved)
        assert request(LIST, pool="other") == registry_listing(moved)
        assert request(WITHDRAW_MANAGED, "replacement", moved) == accepted
        assert request(LIST) == registry_listing(first)
    print("PASS coordinator: idempotent exact withdrawal preserves moved, ordinary and unrelated workers")


def wait_for_listing(registry, pool, listing):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        if registry_request(registry, LIST, pool) == (LISTED, listing):
            return
        time.sleep(0.05)
    raise AssertionError("coordinator listing did not converge")


def check_coordinator_bind():
    cases = [(None, 0, "127.0.0.1"), ("127.0.0.1:0", 0, "127.0.0.1")]
    ipv6 = False
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        pass
    else:
        ipv6 = True
        cases.extend((("[::1]:0", None, "[::1]"), ("::1", 0, "[::1]")))
    for bind, port, address in cases:
        with coordinator(port=port, bind=bind) as (endpoint, _):
            host, published_port = endpoint.rsplit(":", 1)
            assert host == address and 1 <= int(published_port) <= 65535, endpoint
            assert registry_request(endpoint, LIST, "bind-check") == (LISTED, struct.pack("!I", 0))
    for arguments in (("--bind", "127.0.0.1:"),
                      ("--bind", "[::1"),
                      ("--bind", "127.0.0.1:65536"),
                      ("--bind", "127.0.0.1:0", "--port", "65535")):
        result = subprocess.run([sys.executable, str(COORDINATOR_PROGRAM), *arguments],
                                capture_output=True, text=True, timeout=5)
        assert result.returncode == 2, (arguments, result.returncode, result.stderr)
    coverage = " including bracketed and bare IPv6" if ipv6 else " (IPv6 loopback unavailable)"
    print("PASS coordinator bind: legacy port, duplicate ports, and invalid endpoints" + coverage)


def check_registration(executable):
    cases = (("axion", "127.0.0.1", None), ("external", "0.0.0.0", "127.0.0.1"),
             ("legacy", None, None))
    with coordinator(ttl=2) as (registry, _):
        for pool, bind, external in cases:
            with worker(executable, "check-registration", 1, registry=registry, pool=pool,
                        bind=bind, external=external) as (endpoint, _):
                address = f"{endpoint[0]}:{endpoint[1]}".encode("ascii")
                wait_for_listing(registry, pool, struct.pack("!II", 1, len(address)) + address)

        invalid = subprocess.run([str(executable), "--mode", "worker", "--coord", registry,
                                  "--bind", f"0.0.0.0:{endpoint[1]}"],
                                 text=True, capture_output=True, timeout=5)
        assert invalid.returncode == 2 and "--external" in invalid.stderr, invalid.stderr
        assert registry_request(registry, LIST, "other") == (LISTED, struct.pack("!I", 0))
        for advertised in ("127.0.0.1:5001", "127.0.0.1:5002"):
            assert registry_request(registry, REGISTER, "other", name="test", endpoint=advertised) == (REGISTERED, b"")
        assert registry_request(registry, LIST, "other") == (LISTED, struct.pack("!II", 1, len(advertised)) + advertised.encode("ascii"))
        for pool, _, _ in cases:
            wait_for_listing(registry, pool, struct.pack("!I", 0))
    print("PASS coordinator: real worker registration, pool isolation, and expiry")


def check_registry_lifecycle():
    first, second = "127.0.0.1:5001", "127.0.0.1:5002"
    with coordinator(ttl=1) as (registry, process):
        for endpoint in (first, first, second):
            assert registry_request(registry, REGISTER, "axion", name="worker", endpoint=endpoint) == (REGISTERED, b"")
        # Leave the registry idle. A LIST would itself expire old leases.
        time.sleep(2)
        stop(process)
        lines = process.stderr.read().splitlines()

    expected = (f"worker active in pool axion at {first}",
                f"worker moved in pool axion from {first} to {second}",
                f"worker lease expired in pool axion at {second}")
    assert len(lines) == len(expected), lines
    for line, message in zip(lines, expected):
        assert line.endswith(message), lines
    print("PASS coordinator: activation, address changes, quiet renewal, and idle expiry logs")


def check_discovery(executable):
    original = struct.pack("!IBBBI", 1, 1, 1, 0, 0)
    pool = "discover"
    waiting = f"waiting for workers in coordinator pool {pool}"
    with ExitStack() as stack:
        registry, broker = stack.enter_context(coordinator())
        first_listener, first_address = stack.enter_context(mock_listener())
        next_listener, next_address = stack.enter_context(mock_listener())
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="dmsiqs-discovery-")))
        log_path = directory / "host.log"
        log = stack.enter_context(log_path.open("w"))
        process = subprocess.Popen([str(executable), "--coord", registry, "--pool", pool,
                                    "-v", "--3lp", str(N)], stdout=log, stderr=subprocess.STDOUT)
        stack.callback(stop, process)
        try:
            wait_for_host_log(process, log_path, lambda output: waiting in output)
            assert registry_request(registry, REGISTER, pool, name="slot",
                                    endpoint=first_address) == (REGISTERED, b"")
            with accept_legacy_claim(first_listener) as first:
                setup, assigned = setup_mock(first, "check-first")
                send(first, RELATIONS, original)
                stop(broker)
                unavailable = f"coordinator {registry} unavailable"
                wait_for_host_log(process, log_path, lambda output: unavailable in output)
                send(first, DONE, struct.pack("!QI", assigned[0][0], 1))
                assigned.append(mock_family(*receive(first)))
            first_listener.close()
            # The same factoring host must wait again with no live workers.
            resumed, _ = stack.enter_context(coordinator(port=int(registry.split(":")[-1])))
            assert resumed == registry
            assert registry_request(registry, LIST, pool) == (LISTED, struct.pack("!I", 0))
            reachable = f"coordinator {registry} reachable"
            wait_for_host_log(process, log_path,
                              lambda output: output.count(waiting) >= 2 and reachable in output)
            assert registry_request(registry, REGISTER, pool, name="slot",
                                    endpoint=next_address) == (REGISTERED, b"")
            with accept_legacy_claim(next_listener) as second:
                setup_again, replacement = setup_mock(second, "check-second")
                assert setup_again == setup
                assert min(item[0] for item in replacement) > max(item[0] for item in assigned)
                assert not {item[2] for item in replacement} & {item[2] for item in assigned}
                send(second, RELATIONS, original)
                finish_mock(second, replacement)
            assert process.wait(timeout=20) == 0
            output = log_path.read_text()
            assert re.search(r"^# dmsiqs worker check-first: .*1 originals accepted", output, re.M)
            assert re.search(r"^# dmsiqs worker check-second: .*0/1 originals accepted/received", output, re.M)
            assert f"{N}: {P} {Q}" in output.splitlines()
        except Exception:
            stop(process)
            print(log_path.read_text()[-3000:], end="")
            raise
    print("PASS coordinator: late worker, work during outage, empty-pool wait, and replacement at a new address")


def check_reconnect(executable):
    # A valid smooth original with y=1 and an empty factor vector lets us
    # test the host's admission history without waiting to sieve a factor.
    trivial_original = struct.pack("!IBBBI", 1, 1, 1, 0, 0)
    with socket.socket() as listener, tempfile.TemporaryFile(mode="w+t") as log:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(20)
        endpoint = f"127.0.0.1:{listener.getsockname()[1]}"
        process = subprocess.Popen(
            [str(executable), "--worker", endpoint, "-v", "--3lp", str(N)],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            with accept_legacy_claim(listener) as first:
                setup, lost = setup_mock(first, "check-loss")
                for user_us in (900_000_000, 2_700_000_000):
                    send(first, RELATIONS_CPU, trivial_original + CPU_USAGE.pack(user_us, 900_000_000))
                # A truncated combined frame must leave the previous totals intact.
                body = trivial_original + CPU_USAGE.pack(5_400_000_000, 1_800_000_000)
                first.sendall(HEADER.pack(b"DMSQ", 1, RELATIONS_CPU, len(body)) + body[:-1])
            with accept_legacy_claim(listener) as old_worker:
                send(old_worker, ERROR, b"expected worker claim")
            with accept_legacy_claim(listener, CHECKPOINT_CLAIM) as second:
                setup_again, replacement = setup_mock(second, "check-reconnect")
                assert setup == setup_again
                assert min(item[0] for item in replacement) > max(item[0] for item in lost)
                assert not {item[2] for item in replacement} & {item[2] for item in lost}
                send(second, RELATIONS_CPU, trivial_original + CPU_USAGE.pack(3_600_000_000, 1_800_000_000))
                finish_mock(second, replacement, CPU_USAGE.pack(5_400_000_000, 1_800_000_000))
            assert process.wait(timeout=20) == 0
            log.seek(0)
            output = log.read()
            assert re.search(r"^# dmsiqs worker check-loss: .*1/2 originals accepted/received.*"
                             r"1\.0000 core-hours \(0/1 jobs reported, 1 checkpoint-only\)$", output, re.M)
            assert re.search(r"^# dmsiqs worker check-reconnect: .*0/1 originals accepted/received.*"
                             r"2\.0000 core-hours$", output, re.M)
            spent = sum(item[1] for item in lost)
            assert f"2 confirmed polys, {spent} unconfirmed polys charged after disconnect" in output
            assert re.search(r"^# dmsiqs CPU: 3\.0000 worker core-hours \(1/2 jobs reported, 1 checkpoint-only\).*partial total core-hours$", output, re.M)
            assert f"{N}: {P} {Q}" in output.splitlines()
        except Exception:
            log.seek(0)
            print(log.read()[-3000:], end="")
            raise
        finally:
            stop(process)
    print("PASS host reconnect: retains originals and CPU checkpoints, assigns fresh A families, settles pause")


def check_setup_retry(executable):
    with mock_listener() as (listener, endpoint), tempfile.TemporaryFile(mode="w+t") as log:
        process = subprocess.Popen([str(executable), "--worker", endpoint, "-v", "--3lp", str(N)],
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            with accept_legacy_claim(listener) as first:
                setup = claim_mock(first, "check-setup-retry", time.monotonic() + 20)
                failed_at = time.monotonic()
                send(first, ERROR, SETUP_RETRY_ERROR)
            with accept_legacy_claim(listener) as second:
                assert time.monotonic() - failed_at >= 1.5, "setup retry did not back off"
                setup_again, assigned = setup_mock(second, "check-setup-retry")
                assert setup_again == setup
                finish_mock(second, assigned, CPU_RSS_USAGE.pack(0, 0, 0))
            assert process.wait(timeout=20) == 0
            log.seek(0)
            output = log.read()
            assert "could not start sieve pool; retrying setup" in output
            assert "(1/2 jobs reported)" in output
            assert f"{N}: {P} {Q}" in output.splitlines()
        except Exception:
            log.seek(0)
            print(log.read()[-3000:], end="")
            raise
        finally:
            stop(process)
    print("PASS temporary setup failure retries the same worker and completes with fresh assignments")


def check_setup_rejection_accounting(executable):
    for rejection in (b"invalid sieve setup", None):
        with mock_listener() as (listener, endpoint), tempfile.TemporaryFile(mode="w+t") as log:
            process = subprocess.Popen([str(executable), "--worker", endpoint, "-v", "--3lp", str(N)],
                                       stdout=log, stderr=subprocess.STDOUT)
            try:
                with listener.accept()[0] as peer:
                    peer.settimeout(20)
                    _, (_, limit, _) = claim_compact_mock(peer, "check-setup-rejection")
                    if rejection is not None:
                        send(peer, ERROR, rejection)
                        assert peer.recv(1) == b""
                assert process.wait(timeout=20) != 0
                log.seek(0)
                output = log.read()
                if rejection is None:
                    assert f"0 confirmed polys, {limit} unconfirmed polys charged after disconnect" in output
                else:
                    assert "rejected this session" in output
                    assert "unconfirmed polys charged" not in output
            except Exception:
                log.seek(0)
                print(log.read()[-3000:], end="")
                raise
            finally:
                stop(process)
    print("PASS setup accounting: explicit rejection releases reservations and silent disconnect charges them")


def check_split_fallback(executable):
    token = bytes(range(BULK_TOKEN_BYTES))
    for failure in ("old worker", "attach rejected", "bulk disconnected"):
        with mock_listener() as (listener, endpoint), tempfile.TemporaryFile(mode="w+t") as log:
            process = subprocess.Popen([str(executable), "--worker", endpoint, "-vvv", str(N)],
                                       stdout=log, stderr=subprocess.STDOUT)
            try:
                abandoned = None
                with listener.accept()[0] as first:
                    first.settimeout(20)
                    kind, split_setup = receive(first)
                    assert kind == CLAIM_SETUP and split_setup[:1] == SPLIT_CLAIM
                    if failure == "old worker":
                        send(first, ERROR, b"expected worker claim")
                        assert first.recv(1) == b""
                    else:
                        grant_mock(first, "check-split-fallback", token=token)
                        with listener.accept()[0] as bulk:
                            bulk.settimeout(20)
                            assert receive(bulk) == (BULK_ATTACH, token)
                            abandoned = mock_family(*receive(first))
                            if failure == "attach rejected":
                                send(first, ERROR, b"could not attach bulk connection")
                            else:
                                bulk.shutdown(socket.SHUT_RDWR)
                            assert first.recv(1) == b""
                with listener.accept()[0] as fallback:
                    fallback.settimeout(20)
                    single_setup, first_family = claim_compact_mock(fallback, "check-split-fallback")
                    assert single_setup[1:] == split_setup[1:]
                    if abandoned is not None:
                        assert first_family[0] > abandoned[0] and first_family[2] != abandoned[2]
                    send(fallback, READY, struct.pack("!II", 2, 1))
                    second_family = mock_family(*receive(fallback))
                    finish_mock(fallback, [first_family, second_family], CPU_RSS_USAGE.pack(0, 0, 0))
                assert process.wait(timeout=20) == 0
                log.seek(0)
                output = log.read()
                uncertain = failure == "bulk disconnected"
                charged = abandoned[1] if uncertain else 0
                assert f"2 confirmed polys, {charged} unconfirmed polys charged after disconnect" in output
                cpu = next(line for line in output.splitlines() if line.startswith("# dmsiqs CPU:"))
                assert f"(1/{2 if uncertain else 1} jobs reported)" in cpu, cpu
                assert cpu.endswith(" partial total core-hours") == uncertain, cpu
                assert f"{N}: {P} {Q}" in output.splitlines()
            except Exception:
                stop(process)
                log.seek(0)
                print(log.read()[-3000:], end="")
                raise
            finally:
                stop(process)
    print("PASS default 2LP falls back to compact single setup with consistent work and CPU accounting")


def check_legacy_replacement(executable):
    with mock_listener() as (listener, endpoint), tempfile.TemporaryFile(mode="w+t") as log:
        process = subprocess.Popen([str(executable), "--worker", endpoint, "--3lp", str(N)],
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            with listener.accept()[0] as first:
                first.settimeout(20)
                compact, first_family = claim_compact_mock(first, "check-modern")
                send(first, READY, struct.pack("!II", 2, 1))
                second_family = mock_family(*receive(first))
            # A legacy replacement may close on unknown claim contents without
            # sending an explicit error. Fall back even after a prior lease.
            for features in (CHECKPOINT_RSS_CLAIM, CHECKPOINT_CLAIM):
                with accept_legacy_claim(listener, features, silent=True):
                    pass
            with accept_legacy_claim(listener, b"") as legacy:
                _, assigned = setup_mock(legacy, "check-legacy")
                assert min(item[0] for item in assigned) > max(first_family[0], second_family[0])
            with listener.accept()[0] as current:
                current.settimeout(20)
                setup_again, third_family = claim_compact_mock(current, "check-modern-again")
                assert setup_again == compact
                assert third_family[0] > max(item[0] for item in assigned)
                send(current, READY, struct.pack("!II", 2, 1))
                fourth_family = mock_family(*receive(current))
                finish_mock(current, [third_family, fourth_family], CPU_RSS_USAGE.pack(0, 0, 0))
            assert process.wait(timeout=20) == 0
            log.seek(0)
            assert f"{N}: {P} {Q}" in log.read().splitlines()
        except Exception:
            log.seek(0)
            print(log.read()[-3000:], end="")
            raise
        finally:
            stop(process)
    print("PASS worker replacement: legacy fallback on silent close and compact setup on the next lease")


def check_worker_stall(executable):
    original = struct.pack("!IBBBI", 1, 1, 1, 0, 0)
    pool = "stall"
    with ExitStack() as stack:
        registry, _ = stack.enter_context(coordinator(ttl=60))
        first_listener, first_address = stack.enter_context(mock_listener())
        next_listener, next_address = stack.enter_context(mock_listener())
        next_listener.settimeout(8)
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="dmsiqs-stall-")))
        log_path = directory / "host.log"
        log = stack.enter_context(log_path.open("w"))
        assert registry_request(registry, REGISTER_MANAGED, pool, name="slot",
                                endpoint=first_address) == (REGISTERED, b"")
        command = [str(executable), "--coord", registry, "--pool", pool, "--worker-stall", "2",
                   "--worker", first_address, "-v", "--3lp", str(N)]
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        stack.callback(stop, process)
        try:
            with accept_legacy_claim(first_listener) as first:
                setup, lost = setup_mock(first, "check-stalled")
                send(first, RELATIONS_CPU, original + CPU_USAGE.pack(2_700_000_000, 900_000_000))
                # Keep the connection responsive while doing no work on outstanding families.
                deadline = time.monotonic() + 10
                replies = 0
                while time.monotonic() < deadline:
                    try:
                        send(first, PING)
                        assert receive(first, deadline) == (PONG, b"")
                        send(first, PONG)
                    except (EOFError, BrokenPipeError, ConnectionResetError):
                        break
                    replies += 1
                    time.sleep(0.1)
                else:
                    raise AssertionError("host kept the stalled worker connected")
                assert replies > 0, "worker disconnected before completing a heartbeat"
            wait_for_host_log(process, log_path, lambda output: "made no sieve progress" in output)
            wait_for_listing(registry, pool, struct.pack("!I", 0))
            assert registry_request(registry, REGISTER_MANAGED, pool, name="slot",
                                    endpoint=first_address) == (STALLED, b"")
            # The old address was also specified directly. Skip its normal two-second retry.
            assert not select.select([first_listener], [], [], 3)[0], "host redialed the stalled worker"
            assert process.poll() is None
            assert registry_request(registry, REPAIRED, pool, endpoint=first_address) == (REGISTERED, b"")
            assert registry_request(registry, REGISTER_MANAGED, pool, name="slot",
                                    endpoint=first_address) == (REGISTERED, b"")
            assert registry_request(registry, REGISTER_MANAGED, pool, name="slot",
                                    endpoint=next_address) == (REGISTERED, b"")
            assert registry_request(registry, REPORT_STALL, pool, endpoint=first_address) == (REGISTERED, b"")
            with accept_legacy_claim(next_listener) as second:
                setup_again, replacement = setup_mock(second, "check-unstalled")
                assert setup_again == setup
                assert min(item[0] for item in replacement) > max(item[0] for item in lost)
                assert not {item[2] for item in replacement} & {item[2] for item in lost}
                send(second, RELATIONS_CPU, original + CPU_USAGE.pack(3_600_000_000, 1_800_000_000))
                finish_mock(second, replacement, CPU_RSS_USAGE.pack(5_400_000_000, 1_800_000_000, 5 << 19))
            assert process.wait(timeout=20) == 0
            output = log_path.read_text()
            assert re.search(r"^# dmsiqs worker check-stalled: .*1 originals accepted.*"
                             r"1\.0000 core-hours \(0/1 jobs reported, 1 checkpoint-only\)$", output, re.M)
            assert re.search(r"^# dmsiqs worker check-unstalled: .*0/1 originals accepted/received.*"
                             r"2\.0000 core-hours, peak RSS 2\.5 MiB$", output, re.M)
            spent = sum(item[1] for item in lost)
            assert f"2 confirmed polys, {spent} unconfirmed polys charged after disconnect" in output
            assert f"{N}: {P} {Q}" in output.splitlines()
        except Exception:
            stop(process)
            print(log_path.read_text()[-3000:], end="")
            raise
    print("PASS worker stall: live heartbeat, directory notice, repair clearance, and fresh work at a new address")


def reject_bad_batch(executable):
    # The y=1 record satisfies the congruence. The y=2 record does not. A
    # transport batch must pass complete validation before admission.
    batch = struct.pack("!IBBBIBBBI", 2, 1, 1, 0, 0, 1, 2, 0, 0)
    with socket.socket() as listener, tempfile.TemporaryFile(mode="w+t") as log:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(20)
        endpoint = f"127.0.0.1:{listener.getsockname()[1]}"
        process = subprocess.Popen(
            [str(executable), "--worker", endpoint, "-v", "--3lp", str(N)],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            for features in (CHECKPOINT_RSS_CLAIM, CHECKPOINT_CLAIM):
                with accept_legacy_claim(listener, features, silent=True):
                    # Workers predating feature flags close on a nonempty claim.
                    pass
            with accept_legacy_claim(listener, b"") as peer:
                setup_mock(peer, "check-bad-batch")
                send(peer, RELATIONS, batch)
                assert process.wait(timeout=20) != 0
            log.seek(0)
            output = log.read()
            assert "sent an invalid frame" in output
            assert re.search(r"^# dmsiqs worker check-bad-batch: .*0 originals accepted", output, re.M)
            assert "[incomplete]" in output
        except Exception:
            log.seek(0)
            print(log.read()[-3000:], end="")
            raise
        finally:
            stop(process)
    print("PASS legacy claim fallback and host relation validation: a bad congruence rejects the complete batch")


def integration(executable, other_worker, timeout):
    identities = {}
    with ExitStack() as stack:
        registry, _ = stack.enter_context(coordinator())
        command = [str(executable), "--3lp", "-vvv", "-t", "2", "--coordinator", registry]
        for name, binary in (("check-alpha", executable), ("check-beta", other_worker)):
            discover = name == "check-alpha"
            endpoint, process = stack.enter_context(worker(binary, name, 2, registry=registry if discover else None))
            ready, hello = claim(endpoint, process)
            ready.close()
            fields, threads = identity(hello)
            assert fields[0] == name and threads == 2
            identities[name] = fields[1:]
            if not discover:
                command.extend(("--worker", f"{endpoint[0]}:{endpoint[1]}"))
        command.append(str(N))
        result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    assert result.returncode == 0, result.stderr[-3000:] + result.stdout[-3000:]
    assert P * Q == N
    lines = result.stdout.splitlines()
    assert f"{N}: {P} {Q}" in lines, result.stdout[-3000:]
    static = command[command.index("--worker") + 1]
    assert f"# dmsiqs configured workers: {static}" in lines
    assert f"# dmsiqs discovering workers at {registry}, pool default" in lines
    if sys.platform in ("darwin", "linux"):
        phases = re.findall(r"^# dmsiqs host peak RSS (.+): ([\d.]+) MiB \(process high-water\)$",
                            result.stdout, re.M)
        assert [phase for phase, _ in phases[:3]] == [
            "before matrix construction", "after matrix reduction", "after Lanczos"], result.stdout[-3000:]
        peaks = [float(value) for _, value in phases]
        assert peaks[0] > 0 and peaks == sorted(peaks), peaks
    shares = []
    accounted = []
    for name, (hostname, system, machine) in identities.items():
        worker_prefix = f"# dmsiqs worker {name} ("
        beginning = next(line for line in lines if line.startswith(worker_prefix) and
                         " starting setup at " in line)
        ready = next(line for line in lines if line.startswith(worker_prefix) and " ready: " in line)
        assert beginning.endswith(" bytes queued)") and ", setup " in ready
        assert lines.index(beginning) < lines.index(ready)
        prefix = f"# dmsiqs worker {name} ({hostname}, {system} {machine}, 2 threads, "
        report = next((line for line in result.stdout.splitlines() if line.startswith(prefix)), "")
        totals = re.search(r"(\d+) families with confirmed work, (\d+) confirmed polynomials "
                           r"\(([\d.]+)%\), (\d+)/(\d+) originals accepted/received", report)
        assert totals and all(float(value) > 0 for value in totals.groups()), result.stdout[-3000:]
        assert re.search(r", peak receive queue [1-9]\d* bytes", report), report
        shares.append(float(totals[3]))
        cpu = re.search(r", ([\d.]+) core-hours \(1/1 jobs reported\)(?:, peak RSS ([\d.]+) MiB)?$", report)
        if name == "check-alpha" or other_worker == executable:
            assert cpu and float(cpu[1]) > 0, result.stdout[-3000:]
            assert cpu[2] and float(cpu[2]) > 0, result.stdout[-3000:]
        if cpu:
            accounted.append(float(cpu[1]))
    assert abs(sum(shares) - 100.0) <= 0.1, shares
    cpu = re.search(r"^# dmsiqs CPU: ([\d.]+) worker core-hours \((\d+)/2 jobs reported\), ([\d.]+) host core-hours, ([\d.]+) (partial )?total core-hours$", result.stdout, re.M)
    assert cpu and int(cpu[2]) == len(accounted) and bool(cpu[5]) == (len(accounted) < 2), result.stdout[-3000:]
    assert abs(float(cpu[1]) - sum(accounted)) <= 0.000002, result.stdout[-3000:]
    assert float(cpu[3]) > 0 and abs(float(cpu[1]) + float(cpu[3]) - float(cpu[4])) <= 0.000002
    progress = [line for line in result.stdout.splitlines() if line.startswith("# siqs relations ")]
    assert progress and all(", pending " not in line for line in progress), result.stdout[-3000:]
    assert re.search(r"^# siqs accepted .* [1-9]\d* three-LP$", result.stdout, re.M), result.stdout[-3000:]
    assert "# siqs 3LP batches:" not in result.stdout, result.stdout[-3000:]
    machines = " + ".join(fields[2] for fields in identities.values())
    print(f"PASS distributed integration: complete forced-3LP factorization with one discovered and one static worker ({machines})")


def journal_frames(data):
    """Return complete CRC-verified v2 frames, including their byte ranges."""
    delimiter = data.find(b"\n--\n")
    binary = delimiter + 4
    offset = binary + len(JOURNAL_V2)
    if delimiter < 0 or offset > len(data):
        return []
    assert data[binary:offset] == JOURNAL_V2
    frames = []
    while offset + JOURNAL_FRAME.size <= len(data):
        magic, kind, sequence, size, _, _, _, _, header_crc, crc = JOURNAL_FRAME.unpack_from(data, offset)
        assert magic == b"JBLK" and sequence == len(frames)
        assert header_crc == zlib.crc32(data[offset:offset + 48])
        payload = offset + JOURNAL_FRAME.size
        end = payload + size
        if end > len(data):
            break
        assert crc == zlib.crc32(data[payload:end], zlib.crc32(data[offset:offset + 52]))
        frames.append((kind, payload, end))
        offset = end
    return frames


def reject_initial_worker(command, journal):
    with socket.socket() as listener, tempfile.TemporaryFile(mode="w+t") as log:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(20)
        address = f"127.0.0.1:{listener.getsockname()[1]}"
        host = subprocess.Popen(command + ["--worker", address, str(N)],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            with accept_legacy_claim(listener) as peer:
                send(peer, ERROR, b"initial worker rejected this test job")
                status = host.wait(timeout=20)
            log.seek(0)
            output = log.read()
            assert status != 0 and "no compatible workers available" in output, output[-3000:]
        finally:
            stop(host)
    saved = journal.read_bytes()
    frames = journal_frames(saved)
    assert [kind for kind, _, _ in frames] == [1, 2, JOURNAL_COLLECTION, JOURNAL_ACCOUNTING]
    assert frames[-1][2] == len(saved), "initial worker rejection should leave an open attempt"
    return saved


def interrupt_collection(command, journal, log_path, timeout):
    with log_path.open("w") as log:
        host = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + timeout
            while host.poll() is None and time.monotonic() < deadline:
                if journal.exists():
                    data = journal.read_bytes()
                    frames = journal_frames(data)
                    if any(kind == JOURNAL_BATCH and
                           struct.unpack_from("<Q", data, payload + JOURNAL_ORIGINALS_OFFSET)[0] and
                           next_kind == JOURNAL_ACCOUNTING
                           for (kind, payload, _), (next_kind, _, _) in zip(frames, frames[1:])):
                        break
                time.sleep(0.05)
            else:
                raise AssertionError("no committed relation batch before interruption\n" +
                                     log_path.read_text()[-3000:])
            host.kill()
            assert host.wait(timeout=10) == -signal.SIGKILL
        finally:
            stop(host)
    interrupted = journal.read_bytes()
    frames = journal_frames(interrupted)
    assert frames and frames[-1][0] in (JOURNAL_BATCH, JOURNAL_ACCOUNTING), \
        "host finished collection before interruption"
    _, payload, _ = next(frame for frame in reversed(frames) if frame[0] == JOURNAL_BATCH)
    end = frames[-1][2]
    families, = struct.unpack_from("<Q", interrupted, payload)
    originals, = struct.unpack_from("<Q", interrupted, payload + JOURNAL_ORIGINALS_OFFSET)
    assert families > 0 and originals > 0
    committed = interrupted[:end]
    if len(committed) == len(interrupted):
        # If the real kill left no short frame, simulate a torn header.
        with journal.open("ab") as file:
            file.write(b"JBLK")
    return committed, families, originals


def resume_with_replacement(command, log_path, registry, pool, name, address, timeout):
    with log_path.open("w") as log:
        host = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + timeout
            while host.poll() is None and time.monotonic() < deadline:
                output = log_path.read_text()
                if (f"# dmsiqs waiting for workers in coordinator pool {pool}" in output and
                        re.search(r"^#   journal checkpoint .+ ago$", output, re.M)):
                    break
                time.sleep(0.05)
            else:
                raise AssertionError("resumed host did not report its checkpoint while waiting\n" +
                                     log_path.read_text()[-3000:])
            progress = [line for line in output.splitlines() if line.startswith("# siqs ") and
                        "LP-free/s" in line]
            assert progress and all(re.match(r"^# siqs \d+[hms](?: \d+[ms])* elapsed\. "
                                             r"\d+/\d+ LP-free, \S+ orig, \S+ accounted polys\.", line)
                                    for line in progress), output[-3000:]
            assert registry_request(registry, REGISTER, pool, name=name,
                                    endpoint=address) == (REGISTERED, b"")
            assert host.wait(timeout=timeout) == 0, log_path.read_text()[-3000:]
        finally:
            stop(host)
    output = log_path.read_text()
    assert f"worker {name} ({address}) ready" in output, output[-3000:]
    return output


def check_journal_accounting(data, frames, output):
    snapshots = {}
    for kind, payload, end in frames:
        if kind == JOURNAL_ACCOUNTING:
            run = JOURNAL_FRAME.unpack_from(data, payload - JOURNAL_FRAME.size)[5]
            snapshots[run] = struct.unpack("<8QI", data[payload:end])
    assert sorted(snapshots) == [0, 1, 2], snapshots
    assert [snapshot[8] & 2 for snapshot in snapshots.values()] == [2, 0, 2]
    assert all(sum(snapshots[run][:2]) > 0 for run in (1, 2))
    worker_hours = sum(sum(snapshot[:2]) for snapshot in snapshots.values()) / 3_600_000_000
    host_hours = sum(sum(snapshot[2:4]) for snapshot in snapshots.values()) / 3_600_000_000
    cpu = re.search(r"^# dmsiqs journal CPU: ([\d.]+) worker core-hours .*?, "
                    r"([\d.]+) host core-hours, ([\d.]+) partial total core-hours "
                    r"\(3/3 invocations recorded, 2 final\)$", output, re.M)
    assert cpu, output[-3000:]
    for value, expected in zip(cpu.groups(), (worker_hours, host_hours, worker_hours + host_hours)):
        assert abs(float(value) - expected) <= 0.000001
    if sys.platform in ("darwin", "linux"):
        peak = max(snapshot[4] for snapshot in snapshots.values())
        assert peak > 0 and any(f"# dmsiqs {label}host peak RSS: {peak / 1024**2:.1f} MiB" in output
                                for label in ("", "journal "))


def check_journal_disk_full(executable, fault_executable, journal, prefix, endpoint, timeout):
    journal.write_bytes(prefix)
    options = ["-v", "-t", "2", "--3lp", "--journal", str(journal),
               "--worker", f"{endpoint[0]}:{endpoint[1]}"]
    factorization = f"{N}: {P} {Q}"
    cases = [
        ("batch-header", JOURNAL_BATCH, 11, errno.EFBIG),
        ("batch-payload", JOURNAL_BATCH, JOURNAL_FRAME.size + 19, errno.ENOSPC),
        ("accounting-payload", JOURNAL_ACCOUNTING, JOURNAL_FRAME.size + 19, errno.ENOSPC),
    ]
    for mode, interrupted_kind, tail_size, error in cases:
        previous = journal_frames(prefix)
        env = dict(os.environ, DMSIQS_TEST_JOURNAL_WRITE_FAULT=mode)
        result = subprocess.run([str(fault_executable), *options], env=env,
                                capture_output=True, text=True, timeout=timeout)
        assert result.returncode == 3 and os.strerror(error) in result.stderr, \
            result.stderr[-3000:] + result.stdout[-3000:]
        if error == errno.ENOSPC:
            assert "Free space and resume with this journal" in result.stderr, result.stderr
        assert factorization not in result.stdout.splitlines(), result.stdout[-3000:]
        data = journal.read_bytes()
        assert data.startswith(prefix), "write failure changed committed bytes"
        frames = journal_frames(data)
        if interrupted_kind == JOURNAL_ACCOUNTING:
            assert frames[:-1] == previous and frames[-1][0] == JOURNAL_BATCH
        else:
            assert frames == previous
        complete_end = frames[-1][2]
        assert len(data) == complete_end + tail_size, (mode, len(data) - complete_end)
        assert struct.unpack_from("<4sI", data, complete_end) == (b"JBLK", interrupted_kind)
        prefix = data[:complete_end]
        print(f"PASS distributed journal {mode}: preserved committed frames after {errno.errorcode[error]}")

    _, payload, _ = next(frame for frame in reversed(frames) if frame[0] == JOURNAL_BATCH)
    families, = struct.unpack_from("<Q", prefix, payload)
    originals, = struct.unpack_from("<Q", prefix, payload + JOURNAL_ORIGINALS_OFFSET)
    replayed = f"# siqs journal replayed {originals} accepted relations, {families} A families; appending new work"
    env = dict(os.environ, SIQS_TEST_JOURNAL_LOW_SPACE="1")
    result = subprocess.run([str(fault_executable), *options], env=env,
                            capture_output=True, text=True, timeout=timeout)
    assert result.returncode == 0 and factorization in result.stdout.splitlines(), \
        result.stderr[-3000:] + result.stdout[-3000:]
    assert "ignoring incomplete final frame" in result.stderr and replayed in result.stdout, \
        result.stderr[-3000:] + result.stdout[-3000:]
    warning = f"SIQS journal {journal}: low disk space, 0.0 MiB free"
    assert result.stderr.count(warning) == 1, result.stderr[-3000:]
    completed = journal.read_bytes()
    assert completed.startswith(prefix)
    kind, _, end = journal_frames(completed)[-1]
    assert kind == JOURNAL_JOB_END and end == len(completed)
    replay = subprocess.run([str(executable), *options], capture_output=True, text=True, timeout=timeout)
    assert replay.returncode == 0 and factorization in replay.stdout.splitlines(), \
        replay.stderr[-3000:] + replay.stdout[-3000:]
    assert journal.read_bytes() == completed
    print("PASS distributed journal disk-full recovery: resumed from committed batch and verified factors")
    print("PASS distributed journal space warning: reported once and continued to completion")


def recovery(executable, timeout, fault_executable=None):
    pool = "recovery"
    name = "check-recovery"
    factorization = f"{N}: {P} {Q}"
    with tempfile.TemporaryDirectory(prefix="dmsiqs-recovery-") as directory:
        journal = Path(directory) / "run.journal"
        first_log = Path(directory) / "first.log"
        resumed_log = Path(directory) / "resumed.log"
        base_command = [str(executable), "-t", "2", "-vvv", "--worker-report", "1",
                        "--3lp", "--journal", str(journal)]
        empty_attempt = reject_initial_worker(base_command, journal)
        with worker(executable, name, 1) as (first_endpoint, first_worker):
            with coordinator(ttl=2 * timeout) as (registry, _):
                ready, _ = claim(first_endpoint, first_worker)
                ready.close()
                first_address = f"{first_endpoint[0]}:{first_endpoint[1]}"
                assert registry_request(registry, REGISTER, pool, name=name,
                                        endpoint=first_address) == (REGISTERED, b"")
                command = base_command + ["--coord", registry, "--pool"]
                committed, families, originals = interrupt_collection(
                    command + [pool], journal, first_log, timeout)
                assert committed.startswith(empty_attempt), "resume rewrote the initial context"

            # Bind the replacement before stopping the original, so its port differs.
            with worker(executable, name, 4) as (next_endpoint, next_worker):
                assert next_endpoint != first_endpoint
                stop(first_worker)
                ready, _ = claim(next_endpoint, next_worker)
                ready.close()
                next_address = f"{next_endpoint[0]}:{next_endpoint[1]}"
                with coordinator(port=int(registry.split(":")[-1]), ttl=2 * timeout) as (resumed_registry, _):
                    assert resumed_registry == registry
                    output = resume_with_replacement(command + [pool], resumed_log, registry, pool,
                                                     name, next_address, timeout)
                    replayed = (f"# siqs journal replayed {originals} accepted relations, "
                                f"{families} A families; appending new work")
                    assert replayed in output.splitlines(), output[-3000:]
                    assert P * Q == N and factorization in output.splitlines(), output[-3000:]
                    completed = journal.read_bytes()
                    assert completed.startswith(committed), "resume rewrote committed bytes"
                    frames = journal_frames(completed)
                    kind, _, end = frames[-1]
                    assert kind == JOURNAL_JOB_END and end == len(completed), "resume did not seal the journal"
                    check_journal_accounting(completed, frames, output)
                    collections = [(end, struct.unpack("<4Q", completed[payload:end]))
                                   for kind, payload, end in frames if kind == JOURNAL_COLLECTION]
                    assert len(collections) >= 3 and "# dmsiqs phases:" in output
                    journal_growth = [(int(delta), int(total)) for delta, total in re.findall(
                        r"^# dmsiqs collection resources: .*?, \+(\d+) journal bytes \((\d+) total\)$", output, re.M)]
                    collection_ends = []
                    collecting_drain = False
                    for kind, _, end in frames:
                        if end <= len(committed):
                            continue
                        if kind == JOURNAL_SOLVE:
                            collecting_drain = True
                        elif kind == JOURNAL_COLLECTION and collecting_drain:
                            collection_ends.append(end)
                            collecting_drain = False
                    assert [total for _, total in journal_growth] == collection_ends
                    assert all(0 < delta <= total - len(committed) for delta, total in journal_growth)
                    assert collections[0][1][1:3] == (0, 0), "initial rejection had no usable worker"
                    assert collections[1][1][0] >= 1_000_000, "resumed host waited for the replacement"
                    pre_solve_end, (_, collection_us, _, _) = collections[-2]
                    post_solve_end, (*phases, drain_us) = collections[-1]
                    assert collection_us > 0
                    assert phases == [0, 0, 0] and drain_us > 0
                    solves = [struct.unpack("<7Q6I", completed[payload:end])
                              for kind, payload, end in frames if kind == JOURNAL_SOLVE]
                    assert solves, "missing solve summary"
                    (rows, columns, entries, _, solver_us, _, iterations,
                     method, threads, attempts, returned, tested, found) = solves[-1]
                    assert 0 < rows < columns and entries > 0 and solver_us > 0
                    assert method in (2, 3) and iterations > 0 and 1 <= threads <= 2 and attempts > 0
                    assert 1 <= tested <= returned <= 64 and found == 1
                    solve_end = next(end for kind, _, end in reversed(frames) if kind == JOURNAL_SOLVE)
                    split_end, = [end for kind, _, end in frames if kind == JOURNAL_SPLIT]
                    assert pre_solve_end < solve_end < split_end < post_solve_end
                    split_path = Path(directory) / "split.journal"
                    split_path.write_bytes(completed[:split_end])
                    for path in (split_path, journal):
                        logged = subprocess.run([sys.executable, "-B", str(ROOT / "tools" / "journal-info.py"),
                                                 "--json", "--strict", str(path)],
                                                capture_output=True, text=True, timeout=timeout, check=True)
                        info = json.loads(logged.stdout)
                        split = info["contexts"][-1]["split"]
                        assert split["n"] == str(N) and set(split["factors"]) == {str(P), str(Q)}
                        assert (info["job_end"] is None) == (path == split_path)
                    split_resume = subprocess.run(
                        [str(executable), "--worker", "127.0.0.1:1", "-vv", "--journal", str(split_path)],
                        capture_output=True, text=True, timeout=timeout)
                    assert split_resume.returncode == 0 and factorization in split_resume.stdout.splitlines(), \
                        split_resume.stderr[-3000:] + split_resume.stdout[-3000:]
                    assert "building matrix" not in split_resume.stdout, split_resume.stdout[-3000:]
                    split_completed = split_path.read_bytes()
                    assert split_completed.startswith(completed[:split_end])
                    assert journal_frames(split_completed)[-1][0] == JOURNAL_JOB_END
                    replay = subprocess.run(command + ["recovery-empty"],
                                            capture_output=True, text=True, timeout=timeout)
                    assert replay.returncode == 0 and factorization in replay.stdout.splitlines(), \
                        replay.stderr[-3000:] + replay.stdout[-3000:]
                    check_journal_accounting(completed, frames, replay.stdout)
                    assert journal.read_bytes() == completed, "completed replay rewrote journal"
                if fault_executable is not None:
                    check_journal_disk_full(executable, fault_executable, Path(directory) / "disk-full.journal",
                                            committed, next_endpoint, timeout)
    print("PASS distributed recovery: initial worker rejection, 3LP host kill, torn-tail replay, new-address worker, and verified factors")


def bounded_setup(executable, n, bits, *, force_3lp=False, force_fb_fallback=False):
    assert n.bit_length() == bits
    compact = None
    # Capture a regular host's authoritative setup and one SAR assignment.
    # A raw connection to a real worker can then cap the polynomial budget
    # and exercise collection and drain without attempting a solve.
    with socket.socket() as listener, tempfile.TemporaryFile(mode="w+t") as log:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(120)
        endpoint = f"127.0.0.1:{listener.getsockname()[1]}"
        command = [str(executable), "--worker", endpoint, str(n)]
        if force_3lp:
            command.insert(1, "--3lp")
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            if bits > 512:
                with listener.accept()[0] as capture:
                    capture.settimeout(120)
                    compact, assignment = claim_compact_mock(capture, "capture-large")
                    send(capture, NEED_FACTOR_BASE)
                    kind, setup = receive(capture)
                    assert kind == SETUP and setup
            else:
                with accept_legacy_claim(listener) as capture:
                    setup, assignments = setup_mock(capture, "capture-large", timeout=120)
                    assignment = assignments[0]
            assert int.from_bytes(setup[1:1 + setup[0]], "big") == n
            # Setup starts with N, k, then FB size, M, q, d, and LP count.
            _, fb_size, _, _, _, lp_count = struct.unpack_from("!6I", setup, 1 + setup[0])
            assert lp_count == 3
            if force_fb_fallback:
                assert fb_size >= 1 << 21 and len(setup) > 16 * 1024 * 1024
                header_size = len(setup) - 9 * fb_size
                mismatched = bytearray(compact)
                mismatched[1 + header_size] ^= 1
                compact = bytes(mismatched)
        except Exception:
            stop(process)
            log.seek(0)
            print(log.read()[-3000:], end="")
            raise
        finally:
            stop(process)

    with tempfile.TemporaryFile(mode="w+t") as log, worker(executable, "check-bounded", 1,
                                                           log=log, verbose=force_3lp) as (endpoint, process):
        real, _ = claim(endpoint, process, features=CHECKPOINT_RSS_CLAIM, compact_setup=compact)
        with real:
            family_id, limit, indices = assignment
            budget = min(limit, 128)
            family = struct.pack("!QI", family_id, budget) + indices
            if compact is None:
                send(real, SETUP, setup)
                assert receive(real, time.monotonic() + 120) == (READY, struct.pack("!I", 2))
            started = time.monotonic()
            send(real, FAMILY, family)
            if compact is not None:
                deadline = time.monotonic() + 120
                if force_fb_fallback:
                    assert receive(real, deadline) == (NEED_FACTOR_BASE, b"")
                    send(real, SETUP, setup)
                assert receive(real, deadline) == (READY, struct.pack("!II", 2, 1))
            records = 0
            checkpoints = []
            for end_kind, end_body in ((DONE, struct.pack("!QI", family_id, budget)), (PAUSED, b"")):
                deadline = time.monotonic() + 60
                while True:
                    kind, body = receive(real, deadline)
                    if kind == end_kind:
                        assert body == end_body
                        break
                    assert kind == RELATIONS_CPU, (kind, body[:200])
                    checkpoints.append(CPU_USAGE.unpack_from(body, len(body) - CPU_USAGE.size))
                    count, = struct.unpack_from("!I", body)
                    assert count > 0
                    records += count
                if end_kind == DONE:
                    send(real, PAUSE)
            if force_3lp:
                assert checkpoints, "bounded 3LP collection returned no relation batches"
            send(real, END)
            kind, body = receive(real, time.monotonic() + 60)
            assert kind == ENDED
            user, system, peak_rss = CPU_RSS_USAGE.unpack(body)
            assert peak_rss > 0
            final = (user, system)
            assert sum(final) > 0
            for earlier, later in zip(checkpoints, checkpoints[1:] + [final]):
                assert all(a <= b for a, b in zip(earlier, later)), (earlier, later)
            elapsed = time.monotonic() - started
            if force_3lp:
                send(real, SETUP, setup)
                assert receive(real, time.monotonic() + 60) == (READY, struct.pack("!I", 2))
        if force_3lp:
            replacement, _ = claim(endpoint, process, features=CHECKPOINT_CLAIM)
            with replacement:
                deadline = time.monotonic() + 60
                send(replacement, SETUP, setup)
                assert receive(replacement, deadline) == (READY, struct.pack("!I", 2))
                send(replacement, PAUSE)
                assert receive(replacement, deadline) == (PAUSED, b"")
                send(replacement, END)
                kind, body = receive(replacement, deadline)
                assert kind == ENDED and len(body) == CPU_USAGE.size
        log.seek(0)
        output = log.read()
        for event in ("Started", "Completed", "Interrupted") if force_3lp else ("Started", "Completed"):
            assert re.search(rf"^\d{{4}}-\d\d-\d\dT\d\d:\d\d:\d\dZ.*{event} job", output, re.M), output[-2500:]
        assert re.search(r"Started job on worker check-bounded .*?, setup [^)\n]+\)$", output, re.M), output[-2500:]
        assert ("Worker check-bounded sieve block" in output) == force_3lp, output[-2500:]
        assert "core-hours" in output, output[-2500:]
    if compact is not None and not force_fb_fallback:
        setup_summary = f"{len(compact):,} compact setup bytes"
    else:
        setup_kind = "fallback " if force_fb_fallback else ""
        setup_summary = f"{len(setup):,} {setup_kind}setup bytes"
    print(f"PASS {bits}-bit 3LP, {setup_summary}, {budget} polynomials and {records} originals in {elapsed:.2f}s with worker CPU accounting")


def check_2lp_cofactor_size_limit(executable):
    # Two primes with a 513-bit product, just beyond the forced 2LP limit.
    n = (2**256 - 189) * (2**257 - 93)
    with mock_listener() as (listener, endpoint):
        result = subprocess.run([str(executable), "--worker", endpoint, "--2lp", str(n)],
                                capture_output=True, text=True, timeout=10)
        assert result.returncode != 0 and "--2lp supports cofactors through 512 bits" in result.stderr, result.stderr
        assert not select.select([listener], [], [], 0)[0], "host contacted a worker for an unsupported 2LP cofactor"
    print("PASS distributed 2LP limit: 513-bit composite is rejected before contacting a worker")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=ROOT / "dmsiqs")
    parser.add_argument("--other-worker", type=Path, help="use a second binary for one integration worker")
    parser.add_argument("--write-fault-executable", type=Path, help="exercise journal short writes and ENOSPC")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="skip full factorizations")
    mode.add_argument("--recovery-only", action="store_true", help="run only the distributed journal recovery test")
    parser.add_argument("--large", action="store_true", help="also check bounded worker collection through 596 bits")
    parser.add_argument("--timeout", type=int, default=600, help="timeout for the full solve in seconds")
    args = parser.parse_args()
    executable = args.executable.resolve()
    version = subprocess.run([str(executable), "--version"], text=True, capture_output=True,
                             timeout=5, check=True)
    assert re.fullmatch(r"dmsiqs version 1(?:, git [0-9a-f]{8} \d{1,2} [A-Z][a-z]{2} \d{4})?\n",
                        version.stdout), version.stdout
    fault_executable = args.write_fault_executable.resolve() if args.write_fault_executable else None
    if args.recovery_only:
        recovery(executable, args.timeout, fault_executable)
        return
    no_worker = subprocess.run([str(executable), str(N)], text=True, capture_output=True, timeout=5)
    assert no_worker.returncode == 2 and "--worker" in no_worker.stderr
    check_2lp_cofactor_size_limit(executable)
    check_local_worker(executable)
    protocol(executable)
    check_compact_setup(executable)
    check_coordinator_bind()
    check_registration(executable)
    check_managed_withdrawal()
    check_registry_lifecycle()
    check_discovery(executable)
    check_reconnect(executable)
    check_setup_retry(executable)
    check_setup_rejection_accounting(executable)
    check_split_fallback(executable)
    check_legacy_replacement(executable)
    check_worker_stall(executable)
    reject_bad_batch(executable)
    bounded_setup(executable, N, 270, force_3lp=True)
    if not args.quick:
        other_worker = args.other_worker.resolve() if args.other_worker else executable
        integration(executable, other_worker, args.timeout)
        recovery(executable, args.timeout, fault_executable)
    if args.large:
        bounded_setup(executable, RSA_110, 364)
        bounded_setup(executable, LARGE_P * LARGE_Q, 499)
        bounded_setup(executable, RSA_160, 530)
        bounded_setup(executable, WIDE_N, 596, force_fb_fallback=True)


if __name__ == "__main__":
    main()
