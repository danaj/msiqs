#!/usr/bin/env python3
"""Check eager release, worker restart and journal recovery on localhost."""

import argparse
import importlib
from pathlib import Path
import re
import socket
import struct
import subprocess
from tempfile import TemporaryDirectory
import time
import zlib


fixture = importlib.import_module("dmsiqs-check")
RELEASE, RELEASED, WORKER_STATUS, DELETE_READY, WORKER_ACTIVE = range(35, 40)
ACCOUNTING = struct.Struct("<8QI")
FINAL_ACCOUNTING = 2
# Snapshot slots from tools/journal-info.py PROGRESS and sj_flush_checkpoint.
POLYNOMIALS_OFFSET = 8
TARGET_OFFSET = fixture.JOURNAL_ORIGINALS_OFFSET + 16
USEFUL_OFFSET = TARGET_OFFSET + 8
SNAPSHOT_BYTES = USEFUL_OFFSET + 9 * 8


def worker_status(address):
    deadline = time.monotonic() + 5
    while True:
        try:
            peer = socket.create_connection(address, timeout=5)
            break
        except ConnectionRefusedError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.025)
    with peer:
        fixture.send(peer, WORKER_STATUS)
        return fixture.receive(peer)


def wait_for_release(process, name, address, log, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        reply = worker_status(address)
        if reply == (DELETE_READY, name.encode("ascii")):
            return
        assert reply == (WORKER_ACTIVE, name.encode("ascii")), reply
        if process.poll() is not None:
            break
        time.sleep(0.1)
    raise AssertionError(f"worker never reported delete-ready\n{log.read_text()[-3000:]}")


def capture_setup(executable):
    with fixture.mock_listener() as (listener, endpoint):
        command = [str(executable), "--worker", endpoint, "--3lp", str(fixture.N)]
        host = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            with fixture.accept_legacy_claim(listener) as peer:
                setup, _ = fixture.setup_mock(peer, "capture-eager-setup")
                return setup
        finally:
            fixture.stop(host)


def expect_busy(endpoint):
    with socket.create_connection(endpoint, timeout=5) as peer:
        fixture.send(peer, fixture.CLAIM)
        assert fixture.receive(peer) == (fixture.BUSY, b"")


def check_eager_worker(executable, setup, *, managed, cwd=None):
    flag = "--eager-release-managed" if managed else "--eager-release"
    name = "eager-worker"
    active = (WORKER_ACTIVE, name.encode("ascii") if managed else b"")
    with fixture.worker(executable, name, 1, args=(flag,), cwd=cwd) as (endpoint, process):
        peer, grant = fixture.claim(endpoint, process, features=fixture.CHECKPOINT_RSS_CLAIM)
        with peer:
            assert grant[-1:] == b"\1"
            assert fixture.identity(grant[:-1])[0][0] == name
            assert worker_status(endpoint) == active
            fixture.send(peer, RELEASE)
            assert fixture.receive(peer)[0] == fixture.ERROR

        peer, _ = fixture.claim(endpoint, process, features=fixture.CHECKPOINT_RSS_CLAIM)
        with peer:
            fixture.send(peer, fixture.SETUP, setup)
            assert fixture.receive(peer) == (fixture.READY, struct.pack("!I", 2))
            fixture.send(peer, fixture.END)
            assert fixture.receive(peer)[0] == fixture.ENDED
            fixture.send(peer, RELEASE)
            assert fixture.receive(peer)[0] == fixture.ERROR
        assert worker_status(endpoint) == active

        features = fixture.SPLIT_CLAIM if managed else fixture.CHECKPOINT_RSS_CLAIM
        peer, grant = fixture.claim(endpoint, process, features=features)
        with peer:
            if managed:
                token = grant[-1 - fixture.BULK_TOKEN_BYTES:-1]
                with socket.create_connection(endpoint, timeout=5) as bulk:
                    fixture.send(bulk, fixture.BULK_ATTACH, token)
                    drain_and_release(peer, setup, split=True)
                    assert bulk.recv(1) == b""
            else:
                drain_and_release(peer, setup, split=False)
            assert peer.recv(1) == b""

        if managed:
            assert worker_status(endpoint) == (DELETE_READY, name.encode("ascii"))
            expect_busy(endpoint)
        else:
            assert worker_status(endpoint) == (WORKER_ACTIVE, b"")
            peer, grant = fixture.claim(endpoint, process)
            with peer:
                assert grant[-1:] == b"\1"


def check_managed_worker_restart(executable, setup):
    flags = ("--eager-release-managed",)
    name = "eager-worker"
    replacement = "eager-worker-replacement"
    with TemporaryDirectory(prefix="dmsiqs-managed-restart-") as cwd:
        check_eager_worker(executable, setup, managed=True, cwd=cwd)
        with fixture.worker(executable, name, 1, args=flags, cwd=cwd) as (endpoint, _):
            assert worker_status(endpoint) == (DELETE_READY, name.encode("ascii"))
            expect_busy(endpoint)
        with fixture.worker(executable, replacement, 1, args=flags, cwd=cwd) as (endpoint, process):
            peer, grant = fixture.claim(endpoint, process)
            with peer:
                assert fixture.identity(grant[:-1])[0][0] == replacement
                assert worker_status(endpoint) == (WORKER_ACTIVE, replacement.encode("ascii"))


def check_managed_release_write_failure(executable, setup):
    flags = ("--eager-release-managed",)
    name = "eager-worker-write-failure"
    error = (fixture.ERROR, b"could not save managed release state")
    with TemporaryDirectory(prefix="dmsiqs-managed-write-failure-") as cwd, \
            fixture.worker(executable, name, 1, args=flags, cwd=cwd) as (endpoint, process):
        peer, _ = fixture.claim(endpoint, process, features=fixture.CHECKPOINT_RSS_CLAIM)
        with peer:
            (Path(cwd) / f".dmsiqs-release-{name}").mkdir()
            drain_and_release(peer, setup, split=False, expected=error)
        assert worker_status(endpoint) == error
        expect_busy(endpoint)


def drain_and_release(peer, setup, *, split, expected=(RELEASED, b"")):
    fixture.send(peer, fixture.SETUP, setup)
    credit = struct.pack("!II", 2, 1) if split else struct.pack("!I", 2)
    assert fixture.receive(peer) == (fixture.READY, credit)
    fixture.send(peer, fixture.PAUSE)
    assert fixture.receive(peer) == (fixture.PAUSED, bytes(8) if split else b"")
    fixture.send(peer, fixture.END)
    kind, cpu = fixture.receive(peer)
    assert kind == fixture.ENDED and len(cpu) == fixture.CPU_RSS_USAGE.size
    fixture.send(peer, RELEASE)
    assert fixture.receive(peer) == expected


def journal_frame(kind, sequence, count, clock, payload):
    header = bytearray(fixture.JOURNAL_FRAME.pack(b"JBLK", kind, sequence, len(payload), count, *clock, 0, 0))
    struct.pack_into("<I", header, 48, zlib.crc32(header[:48]))
    struct.pack_into("<I", header, 52, zlib.crc32(payload, zlib.crc32(header[:52])))
    return bytes(header) + payload


def accounting_frames(data, frames):
    return [ACCOUNTING.unpack(data[start:end]) for kind, start, end in frames
            if kind == fixture.JOURNAL_ACCOUNTING]


def retry_prefix(data, frames):
    # Simulate a failed matrix solve by saving a new target on the collected
    # graph, with release accounting but no dependency or factor result.
    solve_index = next(i for i, (kind, _, _) in enumerate(frames) if kind == fixture.JOURNAL_SOLVE)
    _, start, _ = next(frame for frame in reversed(frames[:solve_index]) if frame[0] == fixture.JOURNAL_BATCH)
    snapshot = bytearray(data[start:start + SNAPSHOT_BYTES])
    useful, = struct.unpack_from("<Q", snapshot, USEFUL_OFFSET)
    polynomials, = struct.unpack_from("<Q", snapshot, POLYNOMIALS_OFFSET)
    struct.pack_into("<Q", snapshot, TARGET_OFFSET, useful + 128)
    _, previous, end = frames[solve_index - 1]
    clock = fixture.JOURNAL_FRAME.unpack_from(data, previous - fixture.JOURNAL_FRAME.size)[5:8]
    release = next(account for account in accounting_frames(data, frames)
                   if account[5:8] == (1, 1, 0) and not account[8] & FINAL_ACCOUNTING)
    retry = journal_frame(fixture.JOURNAL_BATCH, solve_index, 0, clock, bytes(snapshot))
    checkpoint = journal_frame(fixture.JOURNAL_ACCOUNTING, solve_index + 1, 1, clock, ACCOUNTING.pack(*release))
    return data[:end] + retry + checkpoint, polynomials


def check_local_retry(command, journal, data, frames, timeout):
    prefix, before = retry_prefix(data, frames)
    journal.write_bytes(prefix)
    result = subprocess.run([*command, "--local", "2", "--journal", str(journal)],
                            capture_output=True, text=True, timeout=timeout)
    assert result.returncode == 0, result.stderr[-2000:] + result.stdout[-3000:]
    fixture.check_local_worker_stopped(result.stderr, 2)
    assert f"{fixture.N}: {fixture.P} {fixture.Q}" in result.stdout.splitlines(), result.stdout[-3000:]
    completed = journal.read_bytes()
    assert completed.startswith(prefix)
    resumed = fixture.journal_frames(completed)
    assert resumed[-1][2] == len(completed)
    checkpoint = next(start for kind, start, _ in reversed(resumed) if kind == fixture.JOURNAL_BATCH)
    assert struct.unpack_from("<Q", completed, checkpoint + POLYNOMIALS_OFFSET)[0] > before
    print("PASS eager-release retry resumes with an explicit local worker")


def run_host(executable, registry, journal, log, pool, name, address, timeout):
    endpoint = f"{address[0]}:{address[1]}"
    assert fixture.registry_request(registry, fixture.REGISTER_MANAGED, pool, name=name,
                                    endpoint=endpoint) == (fixture.REGISTERED, b"")
    listing = fixture.registry_listing(endpoint)
    assert fixture.registry_request(registry, fixture.LIST, pool) == listing
    command = [str(executable), "--coord", registry, "--pool", pool, "--3lp", "-t", "2", "-vv"]
    with log.open("w") as output, subprocess.Popen([*command, "--journal", str(journal), str(fixture.N)],
                                                   stdout=output, stderr=subprocess.STDOUT) as host:
        try:
            wait_for_release(host, name, address, log, timeout)
            checkpoint = journal.read_bytes()
            accounts = accounting_frames(checkpoint, fixture.journal_frames(checkpoint))
            assert any(sum(account[:2]) > 0 and account[5:8] == (1, 1, 0)
                       and not account[8] & FINAL_ACCOUNTING
                       for account in accounts), accounts[-3:]
            assert fixture.registry_request(registry, fixture.LIST, pool) == listing
            assert fixture.registry_request(registry, fixture.WITHDRAW_MANAGED, pool, name=name,
                                            endpoint=endpoint) == (fixture.REGISTERED, b"")
            assert fixture.registry_request(registry, fixture.LIST, pool) == fixture.registry_listing()
            assert host.wait(timeout=timeout) == 0, log.read_text()[-3000:]
        finally:
            fixture.stop(host)
    output = log.read_text()
    assert f"{fixture.N}: {fixture.P} {fixture.Q}" in output.splitlines(), output[-3000:]
    assert re.search(r"worker core-hours \(1/1 jobs reported\)", output), output[-3000:]
    data = journal.read_bytes()
    frames = fixture.journal_frames(data)
    assert frames[-1][2] == len(data)
    final = accounting_frames(data, frames)[-1]
    assert sum(final[:2]) > 0 and final[5:8] == (1, 1, 0) and final[8] & FINAL_ACCOUNTING, final
    assert any(kind == fixture.JOURNAL_JOB_END for kind, _, _ in frames)
    print("PASS eager release, exact withdrawal, verified factors and CPU checkpoint before release")
    return command, data, frames


def check_release(executable, timeout):
    pool = "check-fleet"
    name = "axion-siqs-check-1-000000000001"
    ttl = max(120, timeout * 2)
    with TemporaryDirectory(prefix="dmsiqs-release-check-") as temporary, \
            fixture.worker(executable, name, 4, args=("--eager-release-managed",)) as (address, worker):
        directory = Path(temporary)
        endpoint = f"{address[0]}:{address[1]}"
        ready, hello = fixture.claim(address, worker)
        ready.close()
        assert hello[-1:] == b"\1" and fixture.identity(hello[:-1])[0][0] == name
        with fixture.coordinator(ttl=ttl) as (registry, _):
            command, data, frames = run_host(executable, registry, directory / "job.journal",
                                             directory / "host.log", pool, name, address, timeout)
        with fixture.coordinator(port=int(registry.rsplit(":", 1)[1]), ttl=ttl) as (restarted, _):
            assert restarted == registry
            assert worker_status(address) == (DELETE_READY, name.encode("ascii"))
            assert fixture.registry_request(registry, fixture.WITHDRAW_MANAGED, pool, name=name,
                                            endpoint=endpoint) == (fixture.REGISTERED, b"")
            assert fixture.registry_request(registry, fixture.LIST, pool) == fixture.registry_listing()
            print("PASS worker release status and idempotent withdrawal survive coordinator restart")
            fixture.stop(worker)
            check_local_retry(command, directory / "retry.journal", data, frames, timeout)


def check_release_divisor(executable):
    pool = "check-divisor"
    name = "axion-siqs-check-1-000000000002"
    with TemporaryDirectory(prefix="dmsiqs-release-divisor-") as temporary, \
            fixture.coordinator(ttl=120) as (registry, _), \
            fixture.mock_listener() as (listener, endpoint):
        journal = Path(temporary) / "divisor.journal"
        log = Path(temporary) / "divisor.log"
        cpu = fixture.CPU_RSS_USAGE.pack(3_600_000, 60_000, 0)
        assert fixture.registry_request(registry, fixture.REGISTER_MANAGED, pool, name=name,
                                        endpoint=endpoint) == (fixture.REGISTERED, b"")
        command = [str(executable), "--coord", registry, "--pool", pool,
                   "--3lp", "-vv", "--journal", str(journal), str(fixture.N)]
        with log.open("w") as output, subprocess.Popen(command, stdout=output,
                                                        stderr=subprocess.STDOUT) as host:
            try:
                with fixture.accept_legacy_claim(listener) as worker:
                    fixture.grant_mock(worker, name, token=b"\1")
                    kind, setup = fixture.receive(worker)
                    assert kind == fixture.SETUP and setup
                    fixture.send(worker, fixture.READY, struct.pack("!I", 2))
                    assigned = [fixture.mock_family(*fixture.receive(worker)) for _ in range(2)]
                    fixture.finish_mock(worker, assigned, cpu)
                    assert fixture.receive(worker) == (RELEASE, b"")
                    checkpoint = journal.read_bytes()
                    checkpoint_frames = fixture.journal_frames(checkpoint)
                    account = accounting_frames(checkpoint, checkpoint_frames)[-1]
                    assert account[:2] == (3_600_000, 60_000), account
                    assert account[5:8] == (1, 1, 0) and not account[8] & FINAL_ACCOUNTING, account
                    assert any(kind == fixture.JOURNAL_SPLIT for kind, _, _ in checkpoint_frames)
                    fixture.send(worker, RELEASED)
                assert host.wait(timeout=20) == 0, log.read_text()[-3000:]
            finally:
                fixture.stop(host)
        assert f"{fixture.N}: {fixture.P} {fixture.Q}" in log.read_text().splitlines()
        data = journal.read_bytes()
        frames = fixture.journal_frames(data)
        assert frames[-1][2] == len(data)
        assert all(kind != fixture.JOURNAL_SOLVE for kind, _, _ in frames)
        assert sum(kind == fixture.JOURNAL_SPLIT for kind, _, _ in frames) == 1
        accounting = [ACCOUNTING.unpack(data[start:end]) for kind, start, end in frames
                      if kind == fixture.JOURNAL_ACCOUNTING]
        assert accounting[-1][0:2] == (3_600_000, 60_000), accounting[-1]
        assert accounting[-1][5:8] == (1, 1, 0), accounting[-1]
        journal.write_bytes(checkpoint[:checkpoint_frames[-1][2]])
        resumed = subprocess.run(command, capture_output=True, text=True, timeout=20)
        assert resumed.returncode == 0, resumed.stderr + resumed.stdout[-3000:]
        assert f"{fixture.N}: {fixture.P} {fixture.Q}" in resumed.stdout.splitlines()
        print("PASS collection-time divisor checkpoints split and CPU before worker release")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=Path("./dmsiqs"))
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    executable = args.executable.resolve()
    fixture.check_managed_withdrawal()
    setup = capture_setup(executable)
    check_eager_worker(executable, setup, managed=False)
    check_managed_worker_restart(executable, setup)
    check_managed_release_write_failure(executable, setup)
    print("PASS eager release: reusable lease, managed identity, restart and failed marker write")
    check_release_divisor(executable)
    check_release(executable, args.timeout)


if __name__ == "__main__":
    main()
