#!/usr/bin/env python3
"""Build both modes and run journal, recovery, and existing SIQS checks."""
from pathlib import Path
import json
import struct
import zlib
import subprocess
import sys
import os
sys.dont_write_bytecode = True

from _support import ROOT, BUILD, RESULTS
FIXTURES = Path(__file__).resolve().parent
EXE = RESULTS/'msiqs'
os.environ['SIQS_JOURNAL_TEST_DIR'] = str(RESULTS)
os.environ['SIQS_JOURNAL_TEST_EXECUTABLE'] = str(EXE)
SOURCES = ['msiqs.c','siqs.c','lanczos.c','pr32_iter.c','tinyecm64.c']


def step(name, command, cwd=ROOT):
    print('START', name, flush=True)
    with (RESULTS/(name+'.log')).open('w') as log:
        p = subprocess.run(command,cwd=cwd,stdout=log,stderr=subprocess.STDOUT)
    if p.returncode:
        print('FAILED',name,'see',RESULTS/(name+'.log'),flush=True)
        raise SystemExit(p.returncode)
    print('PASS',name,flush=True)


def splitter_counter_compatibility(data, proof):
    # V2 retains SQUFOF and ECM in words 6 and 7 of the 32-word snapshot.
    # The latter word was the always-zero rho counter in historical journals.
    assert proof['split_ecm'] > 0
    for mode in ('legacy', 'mixed'):
        changed = bytearray(data)
        at = changed.index(b'\n--\n') + 20
        while at < len(changed):
            fields = struct.unpack_from('<IIQIIQQQII', changed, at)
            end = at + 56 + fields[3]
            if fields[1] == 3:
                progress = list(struct.unpack_from('<32Q', changed, at + 56))
                progress[3] += 7
                progress[6] += 7
                if mode == 'legacy':
                    progress[6] += progress[7]
                    progress[7] = 0
                struct.pack_into('<32Q', changed, at + 56, *progress)
                crc = zlib.crc32(changed[at + 56:end], zlib.crc32(changed[at:at + 52]))
                struct.pack_into('<I', changed, at + 52, crc)
            at = end
        assert at == len(changed)
        path = RESULTS / ('graph-' + mode + '-counters.journal')
        path.write_bytes(changed)
        name = 'graph-' + mode + '-counters'
        step(name, [str(RESULTS / 'journal-graph'), str(path)])
        lines = (RESULTS / (name + '.log')).read_text().splitlines()
        replay = json.loads(next(line for line in lines if line.startswith('{')))
        expected = dict(proof)
        expected['split_squfof'] += 7
        if mode == 'legacy':
            expected['split_squfof'] += expected['split_ecm']
            expected['split_ecm'] = 0
        assert replay == expected and path.read_bytes() == changed
        step(name + '-info', [sys.executable, str(BUILD / 'tools/journal-info.py'),
                             '--json', '--verify-relations', str(path)])
        summary = json.loads((RESULTS / (name + '-info.log')).read_text())
        counters = summary['contexts'][-1]['snapshot']
        for key in ('split_squfof', 'split_ecm'):
            assert counters[key] == expected[key]
        assert 'split_rho' not in counters


RESULTS.mkdir(exist_ok=True)
print('Journal test artifacts:', RESULTS, flush=True)
step('eta-model',[sys.executable,'-u',str(FIXTURES/'test-eta.py')])
step('build-space-check',['cc','-O1','-o',str(RESULTS/'journal-space-check'),
                          str(FIXTURES/'journal-space-check.c')])
step('journal-space-check',[str(RESULTS/'journal-space-check')])
step('build',['perl','tools/build-siqs.pl','--output',str(EXE)]+SOURCES,BUILD)
step('build-serial',['perl','tools/build-siqs.pl','--serial','--output',str(RESULTS/'msiqs-serial'),
                     '--cflags','-O2 -falign-loops=32']+SOURCES,BUILD)
step('journal-tests',[sys.executable,'-u',str(FIXTURES/'test-journal.py'),
                      '--executable',str(EXE),'--serial-executable',str(RESULTS/'msiqs-serial')])
step('build-seeds',['cc','-O1','-o',str(RESULTS/'journal-seeds'),
                    str(FIXTURES/'journal-seeds.c'),str(BUILD/'lanczos.c'),
                    str(BUILD/'pr32_iter.c'),str(ROOT/'tinyecm64.c'),'-lgmp','-lm'])
path=RESULTS/'seeds.journal'
if path.exists():path.unlink()
step('seed-record',[str(RESULTS/'journal-seeds'),str(path)])
data=path.read_bytes()
step('seed-replay',[str(RESULTS/'journal-seeds'),str(path)])
assert path.read_bytes()==data
assert (RESULTS/'seed-record.log').read_bytes()==(RESULTS/'seed-replay.log').read_bytes()
step('seed-info',[sys.executable,str(BUILD/'tools/journal-info.py'),'--json',str(path)])
assert json.loads((RESULTS/'seed-info.log').read_text())['contexts'][0]['initial_rng']==dict(
    lanczos=0x1a6b50f924d38ce7,cofactor=0x8e721c06a9b5d43f,polynomial=0xc3f9821d4076ab5e)
step('build-attempts',['cc','-O1','-o',str(RESULTS/'journal-attempts'),
                       str(FIXTURES/'journal-attempts.c'),str(BUILD/'lanczos.c'),
                       str(BUILD/'pr32_iter.c'),str(ROOT/'tinyecm64.c'),'-lgmp','-lm'])
step('build-lp-divisor',['cc','-O1','-o',str(RESULTS/'journal-lp-divisor'),
                         str(FIXTURES/'journal-lp-divisor.c'),str(BUILD/'lanczos.c'),
                         str(BUILD/'pr32_iter.c'),str(ROOT/'tinyecm64.c'),'-lgmp','-lm'])
path=RESULTS/'lp-divisor.journal'
if path.exists():path.unlink()
step('lp-divisor-record',[str(RESULTS/'journal-lp-divisor'),str(path)])
data=path.read_bytes()
step('lp-divisor-replay',[str(RESULTS/'journal-lp-divisor'),str(path)])
assert path.read_bytes()==data
step('event-headers',[sys.executable,'-u',str(FIXTURES/'test-event-headers.py'),str(RESULTS/'journal-attempts')])
step('solve-flush',[sys.executable,'-u',str(FIXTURES/'test-solve-flush.py'),str(RESULTS/'journal-attempts')])
step('run-clock',[sys.executable,'-u',str(FIXTURES/'test-journal-timing.py'),str(RESULTS/'journal-attempts')])
step('codecs',[str(RESULTS/'journal-attempts'),'--codecs'])
path=RESULTS/'attempts.journal'
if path.exists():path.unlink()
step('attempt-record',[str(RESULTS/'journal-attempts'),str(path)])
data=path.read_bytes()
step('attempt-replay',[str(RESULTS/'journal-attempts'),str(path)])
assert path.read_bytes()==data
step('attempt-info',[sys.executable,str(BUILD/'tools/journal-info.py'),'--json',str(path)])
path = RESULTS/'retired-recovery.journal'
if path.exists():path.unlink()
step('retired-recovery-record',[str(RESULTS/'journal-attempts'),'--retired-recovery',str(path)])
data = path.read_bytes()
step('retired-recovery-resume',[str(EXE),'--journal',str(path)])
assert path.read_bytes().startswith(data)
assert (RESULTS/'retired-recovery-resume.log').read_text().strip() == '307973812251397: 15106783 20386459'
path = RESULTS/'setup-recovery.journal'
if path.exists():path.unlink()
step('setup-recovery-record',[str(RESULTS/'journal-attempts'),'--setup-recovery',str(path)])
data = path.read_bytes()
step('setup-recovery-info',[sys.executable,str(BUILD/'tools/journal-info.py'),'--json',str(path)])
setup_recovery = json.loads((RESULTS/'setup-recovery-info.log').read_text())
assert len(setup_recovery['contexts']) == len(setup_recovery['returned_partitions']) == 1
step('setup-recovery-replay',[str(EXE),'--journal',str(path)])
assert (RESULTS/'setup-recovery-replay.log').read_text().strip() == '551903297279: 257 2147483647'
assert path.read_bytes() == data
step('build-graph',['perl','tools/build-siqs.pl','--cflags','-O2',
                    '--output',str(RESULTS/'journal-graph'),str(FIXTURES/'journal-graph.c'),
                    str(BUILD/'lanczos.c'),str(BUILD/'pr32_iter.c'),
                    str(ROOT/'tinyecm64.c')],BUILD)
path=RESULTS/'graph.journal'
if path.exists():path.unlink()
proof=[]
for mode in ('record','replay'):
    step('graph-'+mode,[str(RESULTS/'journal-graph'),str(path)])
    lines=(RESULTS/('graph-'+mode+'.log')).read_text().splitlines()
    proof.append(json.loads(next(line for line in lines if line.startswith('{'))))
assert proof[0]==proof[1]
step('graph-info',[sys.executable,str(BUILD/'tools/journal-info.py'),'--json','--verify-relations',str(path)])
splitter_counter_compatibility(path.read_bytes(), proof[0])
data=path.read_bytes(); at=data.index(b'\n--\n')+4+16
while at<len(data):
    _,kind,_,length,_,_,_,_,_,_=struct.unpack_from('<IIQIIQQQII',data,at)
    if kind==4:break
    at+=56+length
prefix=RESULTS/'graph-without-result.journal';prefix.write_bytes(data[:at])
n='57896044618658097711785492504343953899242261795684735710927136105699223797919'
step('graph-solve',[str(EXE),'-v','-t','1','--journal',str(prefix),n])
assert '170141183460469231731687303715884105727 340282366920938463463374607431768211297' in (RESULTS/'graph-solve.log').read_text()
(RESULTS/'graph-proof.json').write_text(json.dumps({'live':proof[0],'replayed':proof[1],
    'solved_without_saved_partition':True},indent=2)+'\n')
path=RESULTS/'wide-header.journal'
if path.exists():path.unlink()
step('wide-header-record',[str(RESULTS/'journal-attempts'),str(path),'--wide'])
data=path.read_bytes()
step('wide-header-replay',[str(RESULTS/'journal-attempts'),str(path),'--wide'])
assert path.read_bytes()==data
step('wide-header-info',[sys.executable,str(BUILD/'tools/journal-info.py'),'--json',str(path)])

path = RESULTS/'extended-context.journal'
if path.exists():path.unlink()
extended_context = [str(RESULTS/'journal-attempts'), '--extended-context', str(path)]
step('extended-context-record', extended_context)
data = path.read_bytes()
step('extended-context-replay', extended_context)
assert path.read_bytes() == data
step('extended-context-info',[sys.executable,str(BUILD/'tools/journal-info.py'),'--json',str(path)])
extended = json.loads((RESULTS/'extended-context-info.log').read_text())
context, = extended['contexts']
assert context['bits'] == 596 and context['parameters']['max_large_primes'] == 3
assert context['factor_row_bits'] == 21 and extended['job_end'] is None
for args in ([extended['n']], ['--journal', str(path)]):
    rejected = subprocess.run([str(EXE), '--2lp', *args], capture_output=True, text=True, timeout=10)
    assert rejected.returncode != 0 and '--2lp supports cofactors through 512 bits' in rejected.stderr, rejected.stderr
assert path.read_bytes() == data
batch = subprocess.run([str(EXE), '--2lp'], input=extended['n'] + '\n15\n',
                       capture_output=True, text=True, timeout=10)
assert batch.returncode != 0 and '15: 3 5' in batch.stdout.splitlines(), batch.stderr
print('PASS --2lp rejects 596-bit cofactors, preserves an active journal, and continues stdin batches', flush=True)

for mode in ('2lp', '3lp'):
    name = f'legacy-{mode}-fb'
    path = RESULTS/f'{name}.journal'
    if path.exists():path.unlink()
    step(f'{name}-record',[str(RESULTS/'journal-attempts'),f'--{name}',str(path)])
    data = path.read_bytes()
    step(f'{name}-replay',[str(EXE),'--journal',str(path)])
    assert path.read_bytes() == data
    assert (RESULTS/f'{name}-record.log').read_bytes() == (RESULTS/f'{name}-replay.log').read_bytes()

path = RESULTS/'interrupted-geometry.journal'
if path.exists():path.unlink()
step('interrupted-geometry-record',[str(RESULTS/'journal-attempts'),'--interrupted-geometry',str(path)])
expected = (RESULTS/'interrupted-geometry-record.log').read_text().strip()
data = path.read_bytes()
step('interrupted-geometry-info',[sys.executable,str(BUILD/'tools/journal-info.py'),'--json',str(path)])
interrupted = json.loads((RESULTS/'interrupted-geometry-info.log').read_text())
assert interrupted['job_end'] is None and len(interrupted['contexts']) == 1
saved = interrupted['contexts'][0]
assert saved['families'] == 1 and interrupted['relation_count'] > 0
step('saved-geometry-resume',[str(EXE),'--journal',str(path)])
assert path.read_bytes().startswith(data)
assert (RESULTS/'saved-geometry-resume.log').read_text().strip() == expected
step('saved-geometry-info',[sys.executable,str(BUILD/'tools/journal-info.py'),
                           '--json','--verify-relations',str(path)])
resumed = json.loads((RESULTS/'saved-geometry-info.log').read_text())
assert resumed['job_end']['complete'] and len(resumed['contexts']) == 1
assert resumed['contexts'][0]['parameters'] == saved['parameters']
assert resumed['contexts'][0]['families'] > saved['families']
assert resumed['relation_congruences_verified'] == resumed['relation_count']

fresh = RESULTS/'fresh-geometry.journal'
if fresh.exists():fresh.unlink()
step('fresh-geometry-factor',[str(EXE),'--journal',str(fresh),interrupted['n']])
assert (RESULTS/'fresh-geometry-factor.log').read_text().strip() == expected
step('fresh-geometry-info',[sys.executable,str(BUILD/'tools/journal-info.py'),'--json',str(fresh)])
params = json.loads((RESULTS/'fresh-geometry-info.log').read_text())['contexts'][0]['parameters']
for field in ('fb_coefficient', 'fb_size', 'half_interval'):
    assert params[field] != saved['parameters'][field], field

step('existing-check-siqs',['make','check'],BUILD)
step('journal-info',[sys.executable,'-u',str(FIXTURES/'test-journal-info.py')])
print('All journal, recovery and existing SIQS checks passed.',flush=True)
