#!/usr/bin/env python3
"""Fast deterministic ETA checks; no factor jobs or journal writes."""
import importlib.util
import math
from pathlib import Path
import sys

sys.dont_write_bytecode=True
tool=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'tools/journal-info.py'
spec=importlib.util.spec_from_file_location('journal_info',tool)
info=importlib.util.module_from_spec(spec);spec.loader.exec_module(info)


def samples(function, stop=300, step=10):
    return [(t*1000000,2*int(function(t)),int(function(t))) for t in range(0,stop+1,step)]


def close(actual, expected):
    assert abs(actual-expected)<1e-7*max(1,abs(expected)),(actual,expected)


linear=samples(lambda t:3*t)
result=info.collection_eta(linear,60)
assert result['model']=='linear';close(result['seconds'],20)
print('PASS constant velocity retains the measured linear ETA')

accelerating=samples(lambda t:t+t*t/20)
result=info.collection_eta(accelerating,2040)
assert result['model']=='quadratic';close(result['seconds'],60)
close(result['current_rate'],31);close(result['quadratic_coefficient'],.05)
close(result['linear_seconds'],127.5)
print('PASS local quadratic recovers positive acceleration and its future root')

covered=31*300+.05*300*300
remaining=covered+(31+2*.05*300)*600
result=info.collection_eta(accelerating,remaining)
close(result['seconds'],900);close(result['acceleration_horizon_seconds'],300)
short=info.collection_eta(accelerating,remaining,horizon=60)
assert short['seconds']>result['seconds'];close(short['acceleration_horizon_seconds'],60)
print('PASS acceleration ends at the horizon and shorter horizons are conservative')

slowing=samples(lambda t:60*t-t*t/20)
result=info.collection_eta(slowing,450)
assert result['model']=='linear';close(result['seconds'],10)
print('PASS negative curvature falls back to the measured linear rate')

assert info.collection_eta(accelerating[:5],100)['model']=='linear'
assert info.collection_eta(samples(lambda t:0),100)['seconds'] is None
assert info.collection_eta([],0)['seconds']==0
assert info.collection_eta([(0,1,1),(0,2,2)],100)['seconds'] is None
assert info.collection_eta(accelerating,2040,model='linear')['model']=='linear'
print('PASS short, flat, duplicate-time and explicit-linear cases are handled')

offset=1<<60
translated=[(t+offset,raw+offset,full+offset) for t,raw,full in accelerating]
close(info.collection_eta(translated,2040)['seconds'],60)
print('PASS integer centering preserves accuracy with large clocks and counters')

bursty=sorted(accelerating+[accelerating[10]]*1000)
close(info.collection_eta(bursty,2040)['seconds'],60)
print('PASS bursts of frames preserve the quadratic after time binning')

noisy=accelerating[:]
t,raw,full=noisy[-1];noisy[-1]=(t,raw+100,full+50)
result=info.collection_eta(noisy,500)
assert result['model']=='quadratic'
h=result['seconds']
close(result['current_rate']*h+result['quadratic_coefficient']*h*h,500)
print('PASS forecasts anchor to the actual current count rather than the fitted intercept')

short_window=info.collection_eta(accelerating,2040,window=120)
assert short_window['model']=='quadratic'
close(short_window['seconds'],60);close(short_window['fit_span_seconds'],120)
print('PASS the selected window bounds both fit history and acceleration horizon')

def context(seconds=1482, span=120, full=200, single=100, large_primes=2):
    return dict(rate=dict(collection_eta_seconds=seconds,window_seconds=span),
                parameters=dict(max_large_primes=large_primes),
                snapshot=dict(full_relations=full,length_1=single))


assert info.collection_eta_text(None)=='waiting for more data'
assert info.collection_eta_text(dict(rate=None))=='waiting for more data'
assert info.collection_eta_text(context(seconds=None))=='waiting for more data'
print('PASS unavailable estimates still wait for more data')

assert info.collection_eta_text(context(span=59))=='roughly 25 minutes'
assert info.collection_eta_text(context(span=60))=='24.7 minutes'
print('PASS the legacy display keeps its one-minute rough threshold')

assert info.collection_eta_text(context(single=101))=='roughly 25 minutes'
assert info.collection_eta_text(context(single=100))=='24.7 minutes'
assert info.collection_eta_text(context(single=99))=='24.7 minutes'
print('PASS half the completed relations must come from combined partials')

assert info.collection_eta_text(context(single=200,large_primes=0))=='24.7 minutes'
assert info.collection_eta_text(context(span=20,single=200,large_primes=0))=='roughly 25 minutes'
print('PASS smooth-only operation skips the graph cue but still needs history')

assert info.collection_eta_text(context(span=30),window=30)=='24.7 minutes'
assert info.collection_eta_text(context(span=29),window=30)=='roughly 25 minutes'
print('PASS a shorter selected window also shortens the display history requirement')

assert info.collection_eta_text(context(seconds=24.7,span=10))=='roughly 25 seconds'
assert info.collection_eta_text(context(seconds=.2,span=10))=='roughly 1 second'
assert info.collection_eta_text(context(seconds=60,span=10))=='roughly 1 minute'
assert info.collection_eta_text(context(seconds=61,span=10))=='roughly 1 minute 1 second'
assert info.collection_eta_text(context(seconds=72.4,span=10))=='roughly 1 minute 12 seconds'
assert info.collection_eta_text(context(seconds=119.8,span=10))=='roughly 2 minutes'
assert info.collection_eta_text(context(seconds=599,span=10))=='roughly 9 minutes 59 seconds'
assert info.collection_eta_text(context(seconds=631,span=10))=='roughly 11 minutes'
assert info.collection_eta_text(context(seconds=0,span=10))=='0.0 seconds'
print('PASS rough ETAs keep seconds below ten minutes and round longer times')

import copy
ctx=context(single=150)
before=copy.deepcopy(ctx)
assert info.collection_eta_text(ctx)=='roughly 25 minutes'
assert ctx==before
print('PASS display formatting leaves numerical estimates and progress unchanged')

recent = [(600, 82), (800, 138), (900, 172), (1000, 210)]
remaining, intervals = info.eta_recent_work(recent, 252)
close(remaining, 100)
assert intervals >= 2
assert info.eta_recent_work([(600, 82), (750, 123), (1000, 210)], 252)[0] is None
assert info.eta_recent_work([(600, 82), (800, 138), (1000, 210)], 252) == (None, 1)
print('PASS recent yield integration uses measured intervals and anchors at the last count')

# For full = 0.0004 * originals**2, the marginal yield reaches one
# after 250 additional originals and contributes 225 full relations.
capped = [(600, 144), (850, 289), (900, 324), (1000, 400)]
close(info.eta_recent_work(capped, 642)[0], 267)
decreasing = [(800, 200), (900, 250), (1000, 280)]
close(info.eta_recent_work(decreasing, 320)[0], 100)
print('PASS the recent fit caps yield at one and uses the mean when yield declines')


def duplicate_curve(originals):
    return originals + 0.95*1750*math.expm1(-originals/1750)


close(info.eta_duplicate_work(1000, duplicate_curve(1000), 50, duplicate_curve(1250)), 250)
close(info.eta_duplicate_work(1000, 50, 50, 60), 200)
assert info.eta_duplicate_work(1000, 0, 0, 60) is None
print('PASS 1-LP integrates the duplicate curve and handles smooth-only progress')


def hybrid_context(bits=363, policy='two_lp_high_q12_interval_finish'):
    return dict(bits=bits, policy=policy, parameters=dict(
        max_large_primes=2, policy_first_bits=361, policy_last_bits=400,
        target_relations=100), snapshot=dict(length_1=10), eta_work=info.EtaWork())


close(info.eta_history(hybrid_context())[0], 17.468219)
close(info.eta_history(hybrid_context(380))[0], 18.333647)
assert info.eta_history(hybrid_context(397))[1]
assert info.eta_history(hybrid_context(policy='custom_policy'))[0] is None
print('PASS historical lookup uses the recorded policy and flags extrapolation')

for name, bits, old_band, new_band in (
        ('3lp_q12_high_level', 423, (401, 430), (401, 423)),
        ('3lp_q13_vhigh', 431, (431, 512), (424, 512))):
    old = hybrid_context(bits, name + ';' + info.ETA_TLP_POLICY)
    old['parameters'].update(max_large_primes=3,
                             policy_first_bits=old_band[0], policy_last_bits=old_band[1])
    new = {**old, 'parameters': {**old['parameters'],
                                 'policy_first_bits': new_band[0], 'policy_last_bits': new_band[1]}}
    assert info.eta_history(old)[0] is not None
    assert info.eta_history(new) == info.eta_history(old)
assert info.eta_history({**old, 'bits': 424})[0] is None
assert info.eta_history({**new, 'bits': 424})[0] is not None
print('PASS both crossover bands retain their historical fits')

ctx = hybrid_context()
hybrid_samples = []


def update_hybrid(at, originals, full, target=100):
    hybrid_samples.append((at*1000000, originals, full))
    ctx['eta_work'].record(originals, full, target, 2)
    return info.hybrid_eta(hybrid_samples, target, ctx)


update_hybrid(0, 400, 20)
early = update_hybrid(60, 500, 50)
assert early['model'] == 'hybrid' and early['live_weight'] == 0
assert early['live_originals'] is None
work = 100*17.468219 - 500
close(early['historical_originals'], work)
close(early['remaining_originals'], work)
close(early['seconds'], work/(100/60))
first_fit = update_hybrid(120, 600, 55)
assert first_fit['live_originals'] is not None
assert first_fit['live_weight'] == 0
close(first_fit['remaining_originals'], first_fit['historical_originals'])
blend = update_hybrid(180, 650, 60)
weight = blend['live_weight']
assert 0 < weight < 1
close(blend['remaining_originals'],
      (1-weight)*blend['historical_originals'] + weight*blend['live_originals'])
print('PASS a late first fit starts the handoff gradually and blends in original-count units')

sparse = update_hybrid(240, 900, 65)
assert sparse['historical_originals'] is not None
assert sparse['live_originals'] is None and sparse['seconds'] is None
retry = update_hybrid(300, 970, 69, target=120)
assert retry['historical_originals'] is None
assert retry['live_weight'] == 1 and retry['live_originals'] > 0
print('PASS sparse checkpoints wait after the handoff starts and a retry drops the initial-target prior')

stalled = info.hybrid_eta([(0, 500, 50), (60_000_000, 500, 50)], 100, ctx)
assert stalled['seconds'] is None
done = info.hybrid_eta([(0, 1200, 100), (60_000_000, 1200, 100)], 100, ctx)
assert done['seconds'] == 0
print('PASS hybrid estimates require progress and stop at the target')

ctx = hybrid_context()
exhausted = info.hybrid_eta([(0, 1700, 15), (60_000_000, 1800, 20)], 100, ctx)
assert exhausted['historical_originals'] is None and exhausted['seconds'] is None
print('PASS an exhausted historical budget waits for a supported live estimate')

ctx = hybrid_context(246, 'two_lp_q11_geometry_ramp')
ctx['parameters'].update(policy_first_bits=246, policy_last_bits=269, target_relations=1000)
hybrid_samples = []
for originals in range(0, 10961, 20):
    before = update_hybrid(originals, originals, originals//20, 1000)
after = update_hybrid(10980, 10980, 549, 1000)
assert 0 < before['live_weight'] < after['live_weight'] < 1
close(after['historical_originals'], 451)
assert abs(after['seconds'] - before['seconds']) < 20 and after['rough']
print('PASS exhausting the historical budget preserves a supported blend')

ctx['eta_work'] = info.EtaWork()
hybrid_samples = []
for full in range(401):
    before = update_hybrid(full*28, full*28, full, 1000)
after = update_hybrid(401*28, 401*28, 401, 1000)
close(before['seconds'], 16800)
close(after['seconds'], 16772)
assert before['live_weight'] == after['live_weight'] == 1.
assert before['historical_originals'] is None and after['historical_originals'] is None

# A fresh scan only asks for the ETA after replaying all checkpoints.
ctx['eta_work'] = info.EtaWork()
for _, originals, full in hybrid_samples:
    ctx['eta_work'].record(originals, full, 1000, 2)
assert info.hybrid_eta(hybrid_samples, 1000, ctx) == after
print('PASS history exhausted before handoff stays out of live and replayed estimates')

ctx['eta_work'] = info.EtaWork()
hybrid_samples = []
for originals in range(0, 8001, 20):
    drought = update_hybrid(originals, originals, min(originals//5, 800), 1000)
    if originals == 4000:
        close(drought['live_originals'], 1000)
    if originals == 4500:
        assert drought['live_originals'] > 1000
    if originals == 5000:
        assert drought['fit_points'] >= 2 and drought['seconds'] is None
assert drought['fit_points'] >= 2 and drought['historical_originals'] is not None
assert drought['live_originals'] is None and drought['seconds'] is None
recovery = update_hybrid(8020, 8020, 804, 1000)
assert recovery['live_weight'] == 1 and recovery['seconds'] > 0
print('PASS a recent window with zero yield suspends the ETA until completions resume')

ctx = hybrid_context(310, 'two_lp_q12_safety_bridge')
ctx['parameters'].update(policy_first_bits=300, policy_last_bits=310)
ctx['snapshot']['full_relations'] = 20
ctx['snapshot']['length_1'] = 19
steady = [(0, 0, 0), (5_000_000, 300, 10), (11_000_000, 660, 20)]
changing = [(0, 0, 0), (5_000_000, 150, 10), (11_000_000, 660, 20)]
for samples, rough in ((steady, False), (changing, True), (steady[-2:], True)):
    prediction = info.hybrid_eta(samples, 100, ctx)
    assert prediction['rough'] is rough
    ctx['rate'] = dict(eta=prediction, window_seconds=11,
                       collection_eta_seconds=prediction['seconds'])
    assert info.collection_eta_text(ctx).startswith('roughly ') is rough
print('PASS the hybrid rough label clears on short steady runs and returns for an unsettled pace')

print('28/28 ETA checks passed.')
