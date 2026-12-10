#!/usr/bin/env python3
"""Read-only SIQS journal summary, detailed inspection and live collection estimates."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import zlib

FRAME = struct.Struct('<IIQIIQQQII')
SOLVE = struct.Struct('<7Q6I')
COLLECTION = struct.Struct('<4Q')
ACCOUNTING = struct.Struct('<8QI')
ACCOUNTING_FIELDS = ('worker_user_us','worker_system_us','host_user_us','host_system_us',
                     'peak_rss_bytes','jobs','timed_jobs','checkpointed_jobs')
ACCOUNTING_HOST_CPU, ACCOUNTING_FINAL = 1, 2
SPLIT = 10
SOLVE_METHODS = {1: 'dense', 2: 'Lanczos', 3: 'Lanczos (all rows)'}
PREAMBLE = b'MPUSIQJ\0'+struct.pack('<II',2,0x01020304)
MAX_FRAME = 64*1024*1024
RELATION_NAMES = ('smooth','one_lp','two_lp','three_lp','four_lp')


def recent_samples(samples, window):
    samples=list(samples)
    if len(samples)<2:return samples
    minimum=samples[-1][0]-window*1e6
    first=next((i for i,v in enumerate(samples[:-1]) if v[0]>=minimum),len(samples)-2)
    return samples[first:]


def collection_eta(samples, remaining, window=300, model='quadratic', horizon=None):
    """Forecast from full counts; measured display rates remain unchanged."""
    samples=recent_samples(samples,window)
    result=dict(seconds=None,linear_seconds=None,model='linear',fit_points=0)
    if remaining<=0:
        result.update(seconds=0.0,linear_seconds=0.0)
        return result
    if len(samples)<2:return result
    first,last=samples[0],samples[-1]
    span=(last[0]-first[0])/1e6
    if span<=0:return result
    average=(last[2]-first[2])/span
    if average<=0:return result
    result.update(seconds=remaining/average,linear_seconds=remaining/average)
    if model=='linear' or len(samples)<6 or span<min(60.0,window):return result

    # Equal-duration bins prevent dense frame bursts dominating OLS. Average
    # x, x*x and y separately so binning preserves an exact quadratic.
    bins={}
    for timestamp,_,full in samples:
        x=(timestamp-last[0])/(last[0]-first[0])
        index=min(29,max(0,int((x+1)*30)))
        sums=bins.setdefault(index,[0.0,0.0,0.0,0])
        sums[0]+=x;sums[1]+=x*x;sums[2]+=full-last[2];sums[3]+=1
    points=[(x/n,q/n,y/n) for x,q,y,n in bins.values()]
    result['fit_points']=len(points)
    if len(points)<6:return result
    mx,mq,my=(math.fsum(p[i] for p in points)/len(points) for i in range(3))
    xx=math.fsum((x-mx)**2 for x,_,_ in points)
    if xx<=1e-12:return result
    xy=math.fsum((x-mx)*(y-my) for x,_,y in points)
    xq=math.fsum((x-mx)*(q-mq) for x,q,_ in points)
    q_slope=xq/xx
    # Orthogonalize x*x against 1 and x instead of inverting normal equations.
    orth=[(q-mq-q_slope*(x-mx),y-my) for x,q,y in points]
    qq=math.fsum(q*q for q,_ in orth)
    if qq<=1e-12:return result
    a=math.fsum(q*y for q,y in orth)/qq
    b=xy/xx-a*q_slope
    if not all(map(math.isfinite,(a,b))) or b<=0 or a<=1e-10*max(1.0,abs(b)):
        return result
    velocity=b/span;coefficient=a/(span*span)
    limit=min(span,window) if horizon is None else min(span,window,horizon)
    if limit<=0:return result
    covered=velocity*limit+coefficient*limit*limit
    if remaining<=covered:
        seconds=2*remaining/(velocity+math.sqrt(velocity*velocity+4*coefficient*remaining))
    else:
        # Acceleration is local: extend it by at most one observed window,
        # then hold the resulting rate constant for the remaining forecast.
        seconds=limit+(remaining-covered)/(velocity+2*coefficient*limit)
    if math.isfinite(seconds) and seconds>=0:
        result.update(seconds=seconds,model='quadratic',current_rate=velocity,
                      quadratic_coefficient=coefficient,acceleration_horizon_seconds=limit,
                      fit_span_seconds=span)
    return result


# Originals per target relation, fitted to first crossings in the December 2
# journal corpus with one observation per modulus and policy. Each row gives
# the declared band, observed bit range, ratio at the first observed bit,
# slope per bit, and number of distinct moduli. The two singleton default
# 3-LP bands borrow a slope from the adjacent default bands.
ETA_HISTORY = {
    'one_lp_q9_upper_ramp': (1, 198, 218, 199, 218, 4.065466, .003325, 20),
    'one_lp_k48_q10_geometry_ramp': (1, 219, 236, 219, 236, 4.818518, -.000514, 18),
    'one_lp_k72_q10_fb_taper': (1, 237, 245, 237, 245, 5.312713, .020002, 7),
    'two_lp_q11_geometry_ramp': (2, 246, 269, 246, 269, 11.414950, .002278, 24),
    'two_lp_mid_fb_release': (2, 270, 299, 270, 299, 11.387969, .079184, 30),
    'two_lp_q12_safety_bridge': (2, 300, 310, 300, 310, 13.220305, .080932, 12),
    'two_lp_high_q12_interval_rise': (2, 311, 330, 311, 330, 14.112688, .030825, 21),
    'two_lp_high_q12_interval_bridge': (2, 331, 360, 331, 360, 14.816474, .081381, 30),
    'two_lp_high_q12_interval_finish': (2, 361, 400, 363, 380, 17.468219, .05090753, 2),
    '3lp_mid_fb_release': (3, 270, 299, 270, 299, 12.447577, .082646, 30),
    '3lp_q12_safety_bridge': (3, 300, 310, 300, 310, 15.565211, .101868, 11),
    '3lp_high_q12_interval_rise': (3, 311, 330, 311, 330, 17.851609, .041218, 20),
    '3lp_high_q12_interval_bridge': (3, 331, 360, 331, 342, 19.520300, .076022, 12),
    '3lp_high_q12_interval_finish': (3, 361, 400, 361, 397, 23.436704, .060158, 8),
    '3lp_q12_high_level': (3, 401, 430, 430, 430, 27.161420, .047243, 1),
    '3lp_q13_vhigh': (3, 431, 512, 463, 463, 28.382285, .036996, 1),
}
# Use the original fits for both generations of these policy bands.
ETA_HISTORY_BAND_ALIASES = {
    ('3lp_q12_high_level', 401, 423): (401, 430),
    ('3lp_q13_vhigh', 424, 512): (431, 512),
}
ETA_TLP_POLICY = 'tlp-policy-v1:r1:g1:e0:b0000000000000000'
ETA_BLEND = {2: (.40, .75), 3: (.45, .65)}


def eta_history(context):
    name, _, tuning = context['policy'].partition(';')
    params = context['parameters']
    mode = params['max_large_primes']
    if tuning != (ETA_TLP_POLICY if mode == 3 else ''):
        return None, True
    first, last = params['policy_first_bits'], params['policy_last_bits']
    bits = context['bits']
    if not first <= bits <= last:
        return None, True
    fitted_band = ETA_HISTORY_BAND_ALIASES.get((name, first, last), (first, last))
    row = ETA_HISTORY.get(name)
    if row is None or row[:3] != (mode, *fitted_band):
        return None, True
    _, _, _, observed_first, observed_last, base, slope, count = row
    return base + slope * (bits - observed_first), count < 3 or not observed_first <= bits <= observed_last


def eta_recent_work(points, target):
    """Fit marginal yield to actual checkpoint intervals, in units of originals."""
    if len(points) < 3:
        return None, 0
    originals, full = points[-1]
    # Include the interval that straddles the start of the last fifth.
    cutoff = (4 * originals + 4) // 5
    start = max(0, bisect_right(points, (cutoff, full)) - 1)
    count = len(points) - start - 1
    if count < 2:
        return None, count
    intervals = []
    previous_x, previous_y = points[start]
    for x, y in points[start + 1:]:
        dx = x - previous_x
        midpoint = ((x - originals) + (previous_x - originals)) * .5
        intervals.append((dx, midpoint, y - previous_y))
        previous_x, previous_y = x, y

    total = originals - points[start][0]
    mean_x = math.fsum(dx * x for dx, x, _ in intervals) / total
    mean_y = (full - points[start][1]) / total
    variance = math.fsum(dx * (x - mean_x)**2 for dx, x, _ in intervals)
    covariance = math.fsum((x - mean_x) * (dy - dx * mean_y) for dx, x, dy in intervals)
    slope = max(0., covariance / variance) if variance > 0 else 0.
    rate = min(1., max(0., mean_y - slope * mean_x))
    needed = max(0, target - full)
    if rate == 0.:
        return None, count
    if slope == 0.:
        return needed / rate, count
    # Integrate the growing yield until it reaches its ceiling, then hold
    # it at one. The stable quadratic root avoids cancellation near zero.
    cap = (1. - rate) / slope
    before_cap = cap * (rate + 1.) * .5
    if needed > before_cap:
        return cap + needed - before_cap, count
    return 2. * needed / (rate + math.sqrt(rate**2 + 2. * slope * needed)), count


def eta_duplicate_work(originals, full, single, target):
    """1-LP yield from direct completions and repeat large-prime labels."""
    if not 0 <= single <= full <= originals or full == 0:
        return None
    needed = max(0, target - full)
    if full == originals:
        return float(needed)
    if full == single:
        return needed * originals / single
    repeat_fraction = (full - single) / (originals - single)
    if repeat_fraction == 1.:
        return float(needed)
    lower, upper = 0., 1. / (1. - repeat_fraction)
    for _ in range(40):
        middle = (lower + upper) * .5
        if 1. + math.expm1(-middle) / middle < repeat_fraction:
            lower = middle
        else:
            upper = middle
    scaled = (lower + upper) * .5
    scale = originals / scaled
    unseen = (1. - single / originals) * math.exp(-scaled)
    lower, upper = 0., needed / (1. - unseen)
    for _ in range(40):
        middle = (lower + upper) * .5
        if middle + unseen * scale * math.expm1(-middle / scale) < needed:
            lower = middle
        else:
            upper = middle
    return (lower + upper) * .5


class EtaWork:
    """Keep work samples and handoff state on the journal's checkpoint clock."""
    def __init__(self):
        self.points = []
        self.target = None
        self.blend_start = None
        self.handoff_excess = None

    def record(self, originals, full, target, mode):
        if self.target != target:
            self.target = target
            self.blend_start = None
            self.handoff_excess = None
        if mode not in ETA_BLEND or not target:
            return
        point = (originals, full)
        if self.points and originals == self.points[-1][0]:
            self.points[-1] = point
        else:
            self.points.append(point)
            # Coarsen old samples to retain the work span of long runs and
            # higher resolution in the recent part of the curve.
            if len(self.points) >= 4096:
                self.points[:2048] = self.points[:2048:2]
        if (self.blend_start is None and len(self.points) >= 3
                and self.points[-2][0] > (4 * originals + 4) // 5
                and full > self.points[-3][1]):
            self.blend_start = max(ETA_BLEND[mode][0], full / target)
        if (self.handoff_excess is None and self.blend_start is not None
                and full / target >= self.blend_start):
            self.handoff_excess = originals - full

    def estimate(self, target, mode):
        work, count = eta_recent_work(self.points, target)
        if work is None or self.blend_start is None:
            return work, count, 0.
        lo, hi = ETA_BLEND[mode]
        progress = self.points[-1][1] / target
        weight = min(1., max(0., (progress - self.blend_start) / (hi - lo)))
        return work, count, weight


def eta_pace_settled(samples, window):
    if len(samples) < 3:
        return False
    first, last = samples[0], samples[-1]
    midpoint = first[0] + (last[0] - first[0] + 1) // 2
    middle = samples[min(bisect_left(samples, (midpoint,)), len(samples) - 2)]
    before, after = middle[0] - first[0], last[0] - middle[0]
    minimum = min(5., window / 4) * 1e6
    if min(before, after) < minimum:
        return False
    early_rate = (middle[1] - first[1]) / before
    late_rate = (last[1] - middle[1]) / after
    slower = min(early_rate, late_rate)
    return slower > 0 and slower >= .9 * max(early_rate, late_rate)


def hybrid_eta(samples, target, context, window=300):
    """Forecast collection work, then convert it using recent original throughput."""
    result = collection_eta(samples, max(0, target - samples[-1][2]) if samples else target,
                            window, model='linear')
    params = context['parameters']
    mode = params['max_large_primes']
    if mode not in (1, 2, 3):
        return result
    result['model'] = 'hybrid'
    if not samples:
        return result
    _, originals, full = samples[-1]
    needed = max(0, target - full)
    recent = recent_samples(samples, window)
    span = (recent[-1][0] - recent[0][0]) / 1e6
    rate = (originals - recent[0][1]) / span if span > 0 else 0.
    ratio, rough = eta_history(context)
    initial_target = target == params['target_relations']
    historical = ratio * target - originals if ratio is not None and initial_target else None
    weight, count = 0., 0
    wait_for_live = False
    blend_history = False
    handoff_due = mode in ETA_BLEND and full >= target * ETA_BLEND[mode][0]
    if mode == 1:
        single = context['snapshot']['length_1']
        live = eta_duplicate_work(originals, full, single, target)
        weight = float(live is not None)
    else:
        curve = context['eta_work']
        live, count, weight = curve.estimate(target, mode)
        # A zero-yield window or loss of support during the handoff takes
        # away the live forecast. Wait for new evidence in either case.
        handoff_started = curve.blend_start is not None and full / target > curve.blend_start
        wait_for_live = live is None and handoff_due and (count >= 2 or handoff_started)
        if historical is not None and curve.handoff_excess is not None:
            # Use the same prior eligibility for all estimates after handoff.
            blend_history = curve.handoff_excess <= (ratio - 1.) * target
            if not blend_history:
                historical = None
    if historical is not None and historical < needed:
        if blend_history and live is not None:
            # Preserve the handoff when the prior runs out. Its contribution
            # is now only the physical minimum, with a rough forecast.
            historical, rough = float(needed), True
        else:
            historical = None
    if needed == 0:
        work = 0.
    elif wait_for_live:
        work, weight = None, 0.
    elif live is None or (historical is None and initial_target and mode in ETA_BLEND and not handoff_due):
        work, weight = historical, 0.
    elif historical is None:
        work, weight = live, 1.
    else:
        work = historical + weight * (live - historical)
    seconds = 0. if needed == 0 else work / rate if work is not None and rate > 0 else None
    result.update(seconds=seconds, remaining_originals=work,
                  historical_originals=historical, live_originals=live,
                  live_weight=weight, fit_points=count,
                  rough=(not eta_pace_settled(recent, window) or (weight < 1. and rough)
                         or (handoff_due and live is None)))
    return result
UNSIGNED = '''bits policy_first_bits policy_last_bits max_large_primes fb_size
half_interval q_count poly_d target_relations sieve_start sieve_free_units
sieve_start_prime_floor fb_floor relation_extra multiplier_refine_divisor
fixed_half_interval sieve_initial stage1_bias sieve_raw_scores sieve_saturating
sieve_score_bound large_prime_bound smooth_bound tlp_cutoff'''.split()
DOUBLES = '''lp_multiplier residual_multiplier sieve_start_index_exponent
fb_coefficient interval_scale sieve_hit_exponent sieve_hit_bound_nominal
sieve_hit_residual_multiplier sieve_hit_bound log_scale tlp_smooth_bound'''.split()
PROGRESS = '''families polynomials candidates split_attempts split_square split_siqs
split_squfof split_ecm split_fail split_rejected
tlp_candidates tlp_batches tlp_gcd_one tlp_gcd_proper tlp_gcd_whole tlp_completed tlp_rejected
la_rng cofactor_rng poly_rng stored_relations retained_partials collection_target full_relations'''.split()
PROGRESS += ['length_'+str(i) for i in range(1,8)]+['length_8plus']


class InvalidJournal(Exception):
    pass


class FrameChecksumError(InvalidJournal):
    """A live reader may retry this frame once before reporting corruption."""


def require(condition, message):
    if not condition:
        raise InvalidJournal(message)


class Payload:
    def __init__(self, data):
        self.data=data
        self.at=0

    def take(self, count):
        require(0<=count<=len(self.data)-self.at,'truncated payload field')
        result=self.data[self.at:self.at+count]
        self.at+=count
        return result

    def u32(self):
        return struct.unpack('<I',self.take(4))[0]

    def u8(self):
        return self.take(1)[0]

    def u64(self):
        return struct.unpack('<Q',self.take(8))[0]

    def magnitude(self, maximum=MAX_FRAME):
        size=self.u32()
        require(size<=maximum,'oversized magnitude')
        raw=self.take(size)
        require(not raw or raw[0]!=0,'noncanonical magnitude')
        return int.from_bytes(raw,'big')

    def varint(self):
        data, at = self.data, self.at
        try:
            byte = data[at]
            if byte < 128:
                self.at = at + 1
                return byte
            value = byte & 127
            for shift in (7, 14, 21, 28):
                at += 1
                byte = data[at]
                if shift == 28 and byte > 15:
                    raise InvalidJournal('ULEB128 overflow')
                value |= (byte & 127) << shift
                if byte < 128:
                    if byte == 0:
                        raise InvalidJournal('noncanonical ULEB128')
                    self.at = at + 1
                    return value
        except IndexError:
            raise InvalidJournal('truncated payload field') from None
        raise InvalidJournal('unterminated ULEB128')

    def done(self):
        require(self.at==len(self.data),'unexpected trailing payload')


def utc_text(value):
    try:
        date=datetime.fromtimestamp(value//1000000,timezone.utc)+timedelta(microseconds=value%1000000)
        return date.isoformat(timespec='microseconds')
    except (ValueError,OverflowError,OSError):
        return 'outside supported date range'


class Journal:
    def __init__(self, path, verify=False, detail=True):
        self.path=Path(path)
        self.file=self.path.open('rb')
        self.verify=verify
        self.detail=detail or verify
        self.sequence=0
        self.contexts=[]
        self.active=None
        self.primes=[]
        self.runs=[]
        self.records=Counter()
        self.verified=0
        self.factor_entries=0
        self.warnings=[]
        self.warning_count=0
        self.tail=None
        self.previous_clock=None
        self.last_type=None
        self.returned=[]
        self.solves=[]
        self.collections=[]
        self.accounting_snapshots={}
        self.job_end=None
        self.bytes=Counter()
        self.read_prefix()
        self.committed=self.file.tell()
        self.bytes['prefix']=self.committed

    def close(self):
        self.file.close()

    def warn(self, message):
        self.warning_count+=1
        if message not in self.warnings and len(self.warnings)<100:
            self.warnings.append(message)

    def read_prefix(self):
        def line():
            result=self.file.readline(MAX_FRAME+1)
            require(len(result)<=MAX_FRAME and result.endswith(b'\n'),'incomplete or oversized ASCII header')
            return result
        require(line()==b'MPUSIQJ\n','invalid ASCII magic')
        require(line()==b'Version: 2\n','unsupported ASCII version')
        require(line()==b'Byte-order: little-endian\n','unsupported ASCII byte order')
        number=line()
        require(number.startswith(b'N: ') and number[3:-1].isdigit(),'invalid ASCII input')
        self.n=int(number[3:-1])
        require(self.n>0,'input must be positive')
        size=0
        while True:
            note=line();size+=len(note)
            require(size<=MAX_FRAME,'optional ASCII header exceeds size limit')
            if note==b'--\n':break
        require(self.file.read(16)==PREAMBLE,'invalid or incomplete binary preamble')

    def context(self, r, count):
        require(count==1,'invalid context item count')
        require(self.active is None or self.active['ended'],'new context before previous attempt ended')
        n=r.magnitude()
        require(n>0 and self.n%n==0,'context cofactor does not divide original input')
        multiplier=r.u64()
        require(1<=multiplier<=2047,'invalid multiplier')
        factor_row_bits=r.u32()
        require(21<=factor_row_bits<=24,'invalid packed-factor row width')
        name=r.take(r.u32()).decode('ascii')
        params={name:r.u64() for name in UNSIGNED}
        for key in DOUBLES:
            value=struct.unpack('<d',r.take(8))[0]
            require(math.isfinite(value),'non-finite parameter')
            params[key]=value
        fb_count=r.u32()
        require(fb_count==params['fb_size'] and 0<fb_count<(1<<factor_row_bits),'invalid factor-base size')
        require(1<=params['q_count']<=16 and params['poly_d'] in (1,2),'invalid polynomial geometry')
        require(params['max_large_primes']<=4,'unsupported large-prime mode')
        primes=[]
        previous=1
        for _ in range(fb_count):
            prime,root,log=r.u32(),r.u32(),r.u32()
            require(prime>previous and root<prime,'invalid ordered factor-base entry')
            primes.append(prime);previous=prime
        initial_rng={name:r.u64() for name in ('lanczos','cofactor','polynomial')}
        require(all(initial_rng.values()),'invalid zero RNG state')
        r.done()
        self.bytes['factor_base']+=12*fb_count
        self.bytes['context_metadata']+=len(r.data)-12*fb_count
        self.primes=primes
        self.active=dict(id=len(self.contexts)+1,n=str(n),bits=n.bit_length(),factor_row_bits=factor_row_bits,
                         multiplier=multiplier,policy=name,parameters=params,
                         pmax=primes[-1],initial_rng=initial_rng,relations=Counter(),families=0,raw_count=0,
                         snapshot=None,ended=False,samples=deque(maxlen=5000),sample_run=None,
                         eta_work=EtaWork(),eta_pace_start=None)
        self.contexts.append(self.active)

    def batch_events(self, r, count, ctx):
        params=ctx['parameters'];width=max(1,(params['large_prime_bound'].bit_length()+7)//8)
        n=int(ctx['n']);magnitude_limit=(n.bit_length()+7)//8
        exponent_max=(1<<(32-ctx['factor_row_bits']))-1
        for _ in range(count):
            kind,info=r.u8(),r.u8()
            if kind==2:
                q=info
                require(q==params['q_count'],'family factor count differs from context')
                indices=[r.u32() for _ in range(q)]
                require(len(set(indices))==q and all(v<len(self.primes) for v in indices),'invalid A-family indices')
                ctx['families']+=1
                self.bytes['family_records']+=2+4*q
                continue
            require(kind==1,'unknown batch event')
            labels=info
            require(labels<=4,'invalid large-prime count')
            require(labels<=params['max_large_primes'],"relation exceeds the context's large-prime count")
            large_primes=[int.from_bytes(r.take(width),'little') for _ in range(labels)]
            require(all(1<p<=params['large_prime_bound'] for p in large_primes) and
                    large_primes==sorted(large_primes),'invalid large-prime labels')
            start=r.at;y=r.magnitude(magnitude_limit)
            require(y<n,'relation y is not reduced')
            self.bytes['y_magnitude_and_length']+=r.at-start
            factors=r.u32()
            require(factors<=params['fb_size']+1 and factors<=len(r.data)-r.at,'invalid factor count')
            start=r.at;row=0
            rhs=math.prod(large_primes)%n if self.verify else 0
            for i in range(factors):
                code=r.varint();delta=code>>1
                exponent=r.varint() if code&1 else 1
                require(1<=exponent<=exponent_max and (not (code&1) or exponent!=1),'invalid exponent')
                require(i==0 or delta>0,'rows are not strictly increasing')
                row+=delta
                require(row<=params['fb_size'],'factor row outside factor base')
                if self.verify:
                    prime=-1 if row==0 else self.primes[row-1]
                    rhs=rhs*pow(prime,exponent,n)%n
            if self.verify:
                require(y*y%n==rhs,'relation congruence failed')
                self.verified+=1
            self.bytes['factor_varints']+=r.at-start
            self.factor_entries+=factors
            self.bytes['relation_tags_and_counts']+=6
            self.bytes['large_prime_labels']+=labels*width
            kind=RELATION_NAMES[labels]
            ctx['relations'][kind]+=1;self.records[kind]+=1
        r.done()

    def batch(self, r, count, run, elapsed, bad_clock):
        ctx=self.active
        require(ctx is not None and not ctx['ended'],'batch outside an active context')
        snapshot={name:r.u64() for name in PROGRESS}
        require(all(snapshot[name] for name in ('la_rng','cofactor_rng','poly_rng')),
                'invalid zero RNG state')
        require(count<=(len(r.data)-r.at)//2,'invalid batch event count')
        self.bytes['batch_snapshots']+=8*len(PROGRESS)
        before=ctx['raw_count']
        if not self.detail:
            # Version 2 batches contain only family and relation events. The
            # frame count and the snapshot's family delta give the raw count.
            new_families=snapshot['families']-ctx['families']
            require(0<=new_families<=count,'invalid batch family delta')
            ctx['families']=snapshot['families']
            raw=before+count-new_families
            self.bytes['undecoded_batch_events']+=len(r.data)-r.at
        else:
            self.batch_events(r,count,ctx)
            raw=sum(ctx['relations'].values())
        ctx['raw_count']=raw
        require(snapshot['families']==ctx['families'],'family progress differs from events')
        full=snapshot['full_relations'];hist=[snapshot[key] for key in PROGRESS[-8:]]
        require(sum(hist)==full,'cycle histogram does not sum to completed relations')
        require(full<=snapshot['stored_relations']<=raw,
                'invalid stored/useful relation counts')
        require(snapshot['retained_partials']<=raw,'invalid retained-partial count')
        require(snapshot['collection_target']<=0xffffffff,'collection target out of range')
        old=ctx['snapshot']
        if old:
            for key in ('families','polynomials','candidates','full_relations'):
                require(snapshot[key]>=old[key],'decreasing '+key+' within context')
            require(all(snapshot[k]>=old[k] for k in PROGRESS[-8:]),'decreasing cycle histogram')
        ctx['snapshot']=snapshot
        initial_target=ctx['parameters']['target_relations']
        target=snapshot['collection_target'] or initial_target
        ctx['eta_work'].record(raw,full,target,ctx['parameters']['max_large_primes'])
        if ctx['sample_run']!=run:
            ctx['samples'].clear();ctx['sample_run']=run
            ctx['eta_pace_start']=None
            # A resumed run starts after replay, with these saved counters.
            # Older journals may start at zero, leaving no first interval.
            if not bad_clock and elapsed>0:
                ctx['samples'].append((0,before,old['full_relations'] if old else 0))
        elif bad_clock:
            ctx['samples'].clear()
            ctx['eta_pace_start']=None
        elif old and target!=(old['collection_target'] or initial_target):
            ctx['eta_pace_start']=elapsed
        if not bad_clock:
            ctx['samples'].append((elapsed,raw,full))
        self.runs[-1]['relations']+=raw-before

    def partition(self, r):
        n=r.magnitude()
        require(n>0 and self.n%n==0,'returned input does not divide original input')
        count=r.u32()
        require(count<=n.bit_length() and count<=(len(r.data)-r.at)//5,'invalid partition length')
        values=[r.magnitude() for _ in range(count)]
        require(all(v>=2 or (n==1 and v==1) for v in values) and math.prod(values)==n,'invalid multiplicative partition')
        return dict(n=str(n),factors=[str(v) for v in values])

    def solve(self, count, payload, run):
        require(self.active is not None and not self.active['ended'],'SOLVE outside active context')
        require(count==1 and len(payload)==SOLVE.size,'invalid SOLVE count or payload size')
        (rows, columns, nonzeros, matrix_us, solver_us, dependency_us, iterations, method,
         threads, attempts, returned, tested, found)=SOLVE.unpack(payload)
        require(method in SOLVE_METHODS,'invalid SOLVE method')
        require(threads>0 and (attempts==0 if method==1 else attempts>0),'invalid SOLVE threads or attempts')
        require(tested<=returned<=64 and found in (0,1),'invalid SOLVE dependency counts or result')
        self.solves.append(dict(context=self.active['id'],run=run,method=method,
                                method_name=SOLVE_METHODS[method],rows=rows,columns=columns,
                                nonzeros=nonzeros,matrix_us=matrix_us,solver_us=solver_us,
                                dependency_us=dependency_us,iterations=iterations,threads=threads,
                                attempts=attempts,dependencies_returned=returned,
                                dependencies_tested=tested,factor_found=bool(found)))
        self.bytes['solve_metadata']+=len(payload)

    def collection(self, count, payload, run):
        require(self.active is not None and not self.active['ended'],'COLLECTION outside active context')
        require(count==1 and len(payload)==COLLECTION.size,'invalid COLLECTION count or payload size')
        startup,collection,waiting,drain=COLLECTION.unpack(payload)
        self.collections.append(dict(context=self.active['id'],run=run,startup_us=startup,
                                     collection_us=collection,waiting_us=waiting,drain_us=drain))
        self.bytes['collection_metadata']+=len(payload)

    def read_accounting(self, count, payload, run):
        require(count==1 and len(payload)==ACCOUNTING.size,'invalid ACCOUNTING count or payload size')
        *values,flags=ACCOUNTING.unpack(payload)
        require(not flags&~(ACCOUNTING_HOST_CPU|ACCOUNTING_FINAL),'invalid ACCOUNTING flags')
        snapshot=dict(zip(ACCOUNTING_FIELDS,values))
        require(flags&ACCOUNTING_HOST_CPU or not (snapshot['host_user_us'] or snapshot['host_system_us']),
                'ACCOUNTING contains host times without host CPU flag')
        require(snapshot['timed_jobs']+snapshot['checkpointed_jobs']<=snapshot['jobs'],
                'invalid ACCOUNTING job counts')
        require(flags&ACCOUNTING_FINAL or (self.last_type==3 and self.previous_clock[0]==run),
                'ACCOUNTING checkpoint outside BATCH boundary')
        snapshot['flags']=flags
        self.accounting_snapshots[run]=snapshot
        self.bytes['accounting_metadata']+=len(payload)

    def consume(self, kind, count, payload, run, elapsed, bad_clock):
        require(self.job_end is None,'frame after final job record')
        if kind==7:
            self.solve(count,payload,run)
            return
        if kind==8:
            self.collection(count,payload,run)
            return
        if kind==9:
            self.read_accounting(count,payload,run)
            return
        r=Payload(payload)
        if kind==1:
            require(self.sequence==0 and count==1,'misplaced INPUT')
            require(r.magnitude()==self.n,'ASCII and binary inputs differ');r.done()
            self.bytes['input_and_returns']+=len(payload)
        elif kind==2:
            self.context(r,count)
            # A later context shares the run clock but starts its own counts.
            self.active['sample_run']=run
            if not bad_clock:self.active['samples'].append((elapsed,0,0))
        elif kind==3:
            self.batch(r,count,run,elapsed,bad_clock)
        elif kind==4:
            require(self.active is not None and not self.active['ended'],'attempt end outside context')
            found=r.u32()
            require(count==1 and found in (0,1),'invalid attempt-end flag')
            part=self.partition(r);r.done()
            split=self.active.get('split')
            if split is not None:
                require(found==1 and part['n']==split['n'] and len(part['factors'])>=len(split['factors']) and
                        all(int(old)%int(new)==0 for old,new in zip(split['factors'],part['factors'])),
                        'attempt end does not refine saved split')
            self.active['ended']=True
            self.bytes['input_and_returns']+=len(payload)
        elif kind==5:
            require(count==1,'invalid RETURN item count')
            require(self.active is None or self.active['ended'],'RETURN before attempt ended')
            part=self.partition(r);r.done();self.returned.append(part)
            self.bytes['input_and_returns']+=len(payload)
        elif kind==6:
            require(count==1,'invalid job-end item count')
            require(self.active is None or self.active['ended'],'job end before attempt ended')
            complete=r.u32()
            require(complete in (0,1),'invalid job-end status')
            part=self.partition(r);r.done()
            require(part['n']==str(self.n),'job-end input differs from original input')
            self.job_end=dict(complete=bool(complete),partition=part)
            self.bytes['input_and_returns']+=len(payload)
        elif kind==SPLIT:
            require(self.active is not None and not self.active['ended'],'SPLIT outside active context')
            require(count==1 and 'split' not in self.active,'invalid or duplicate SPLIT')
            part=self.partition(r);r.done()
            require(int(part['n']) % int(self.active['n'])==0 and len(part['factors'])>=2,
                    'saved split does not match active context')
            self.active['split']=part
            self.bytes['input_and_returns']+=len(payload)
        else:
            raise InvalidJournal('unknown frame type')

    def scan(self):
        self.tail=None
        self.file.seek(self.committed)
        require(os.fstat(self.file.fileno()).st_size>=self.committed,'file was truncated inside validated prefix')
        added=0
        while True:
            at=self.file.tell();header=self.file.read(FRAME.size)
            if not header:break
            if len(header)!=FRAME.size:
                self.tail='incomplete final frame header';self.file.seek(at);break
            magic,kind,seq,length,count,run,utc,elapsed,hcrc,crc=FRAME.unpack(header)
            if zlib.crc32(header[:48])!=hcrc:
                self.file.seek(at);raise FrameChecksumError('frame header checksum mismatch at byte '+str(at))
            require(magic==0x4b4c424a and seq==self.sequence and 1<=kind<=SPLIT,'invalid frame magic/type/sequence')
            require(self.sequence!=0 or kind==1,'first frame must be INPUT')
            require(length<=MAX_FRAME,'frame exceeds size limit')
            payload=self.file.read(length)
            if len(payload)!=length:
                self.tail='incomplete final frame payload';self.file.seek(at);break
            if zlib.crc32(payload,zlib.crc32(header[:52]))!=crc:
                self.file.seek(at);raise FrameChecksumError('frame checksum mismatch at byte '+str(at))
            if not self.runs:
                require(run==0,'first run counter must be zero')
            else:
                require(run in (self.runs[-1]['id'],self.runs[-1]['id']+1),'run counter decreased or skipped')
            if not self.runs or run!=self.runs[-1]['id']:
                self.runs.append(dict(id=run,frames=0,relations=0,first_utc_us=utc,last_utc_us=utc,elapsed_us=elapsed))
            bad_clock=False
            # Solve, timing and accounting records do not measure collection work.
            metadata_only=kind in (7,8,9,SPLIT)
            if not metadata_only and self.previous_clock:
                prev_run,prev_utc,prev_elapsed=self.previous_clock
                if utc<prev_utc:self.warn('UTC timestamp moved backwards (run '+str(run)+')')
                if run==prev_run and elapsed<prev_elapsed:
                    self.warn('elapsed timestamp moved backwards (run '+str(run)+'); affected rate interval excluded')
                    bad_clock=True
                    if self.active is not None:self.active['samples'].clear()
            self.consume(kind,count,payload,run,elapsed,bad_clock)
            self.runs[-1]['frames']+=1;self.runs[-1]['last_utc_us']=utc;self.runs[-1]['elapsed_us']=elapsed
            if not metadata_only:self.previous_clock=(run,utc,elapsed)
            self.bytes['frame_headers']+=FRAME.size
            self.last_type=kind;self.sequence+=1;added+=1;self.committed=self.file.tell()
        require(self.sequence>0,'missing complete INPUT frame')
        return added

    def accounting_summary(self):
        snapshots=self.accounting_snapshots.values()
        if not snapshots:
            return None
        totals={field:sum(snapshot[field] for snapshot in snapshots)
                for field in ACCOUNTING_FIELDS if field!='peak_rss_bytes'}
        total_runs,recorded=len(self.runs),len(snapshots)
        final=sum(1 for snapshot in snapshots if snapshot['flags']&ACCOUNTING_FINAL)
        host_cpu=sum(1 for snapshot in snapshots if snapshot['flags']&ACCOUNTING_HOST_CPU)
        partial=recorded!=total_runs or final!=recorded or host_cpu!=recorded or totals['timed_jobs']!=totals['jobs']
        return dict(totals,peak_rss_bytes=max(snapshot['peak_rss_bytes'] for snapshot in snapshots),
                    runs=recorded,final_runs=final,host_cpu_runs=host_cpu,journal_runs=total_runs,partial=partial)

    def summary(self, window, eta_model='hybrid', eta_horizon=None):
        contexts=[]
        for ctx in self.contexts:
            item={key:value for key,value in ctx.items() if key not in
                  ('samples','sample_run','raw_count','eta_work','eta_pace_start')}
            item['relations']=dict(ctx['relations'])
            rate=None
            samples=recent_samples(ctx['samples'],window)
            if len(samples)>=2:
                first,last=samples[0],samples[-1]
                seconds=(last[0]-first[0])/1e6
                if seconds>0:
                    raw=(last[1]-first[1])/seconds;full=(last[2]-first[2])/seconds
                    target=ctx['snapshot']['collection_target'] or ctx['parameters']['target_relations']
                    remaining=max(0,target-last[2])
                    if eta_model=='hybrid':
                        pace_start=ctx['eta_pace_start']
                        eta_samples=samples if pace_start is None else [s for s in samples if s[0]>=pace_start]
                        if ctx is self.active and ctx['sample_run']!=self.runs[-1]['id']:
                            eta_samples=[]
                        prediction=hybrid_eta(eta_samples,target,ctx,window)
                    else:
                        prediction=collection_eta(samples,remaining,window,eta_model,eta_horizon)
                    rate=dict(run=ctx['sample_run'],window_seconds=seconds,raw_per_second=raw,
                              full_per_second=full,eta=prediction,
                              collection_eta_seconds=prediction['seconds'] if not ctx['ended'] and 'split' not in ctx else None)
            item['rate']=rate
            contexts.append(item)
        runs=[dict(v,first_utc=utc_text(v['first_utc_us']),last_utc=utc_text(v['last_utc_us'])) for v in self.runs]
        size=os.fstat(self.file.fileno()).st_size;total=sum(ctx['raw_count'] for ctx in self.contexts)
        require(sum(self.bytes.values())==self.committed,'internal byte accounting mismatch')
        return dict(path=str(self.path),n=str(self.n),bits=self.n.bit_length(),file_bytes=size,
                    validated_bytes=self.committed,frames=self.sequence,tail=self.tail,
                    relations=dict(self.records),relation_count=total,
                    factor_entries=self.factor_entries,
                    bytes_per_relation=self.committed/total if total else None,
                    byte_breakdown=dict(self.bytes),contexts=contexts,runs=runs,
                    relation_congruences_verified=self.verified,warnings=self.warnings,
                    warning_count=self.warning_count,last_frame_type=self.last_type,
                    returned_partitions=self.returned,job_end=self.job_end,
                    solves=self.solves,collections=self.collections,accounting=self.accounting_summary())


def duration(seconds, rough=False):
    if seconds is None:return 'insufficient progress'
    if rough and seconds<3600:
        if seconds>=600:
            return f'{round(seconds/60)} minutes'
        minutes,remainder=divmod(max(1,round(seconds)),60)
        parts=[f'{value} {unit}'+('s' if value!=1 else '')
               for value,unit in ((minutes,'minute'),(remainder,'second')) if value]
        return ' '.join(parts)
    if seconds<60:return f'{seconds:.1f} seconds'
    if seconds<3600:return f'{seconds/60:.1f} minutes'
    return f'{seconds/3600:.1f} hours'


def collection_eta_text(ctx, window=300):
    rate=ctx['rate'] if ctx else None
    seconds=rate['collection_eta_seconds'] if rate else None
    if seconds is None:return 'waiting for more data'
    if seconds<=0:return duration(seconds)
    eta=rate.get('eta',{})
    if eta.get('model')=='hybrid':
        rough=eta.get('rough',False)
    else:
        rough=rate['window_seconds']<min(60.0,window)
        snapshot=ctx['snapshot']
        if ctx['parameters']['max_large_primes']>0 and snapshot:
            # The earlier estimators infer work from the completed graph.
            full=snapshot['full_relations']
            rough=rough or 2*(full-snapshot['length_1'])<full
    return ('roughly ' if rough else '')+duration(seconds,rough)


def display(info, eta, window=300, detail=True):
    print('Journal: '+info['path'])
    print('N: '+info['n'])
    print(f"{info['bits']} bits; {info['frames']:,} valid frames; writing runs: {len(info['runs'])}; {info['validated_bytes']:,}/{info['file_bytes']:,} validated bytes")
    raw=f"Stored raw relations: {info['relation_count']:,}"
    if detail:
        counts=info['relations']
        breakdown=', '.join(f"{counts.get(name,0):,} {label}" for i,(name,label) in
                           enumerate(zip(RELATION_NAMES,('smooth','1LP','2LP','3LP','4LP')))
                           if i<=2 or counts.get(name,0))
        raw+=f" ({breakdown})"
    print(raw)
    if info['bytes_per_relation'] is not None:print(f"Whole-prefix bytes/relation: {info['bytes_per_relation']:.2f}")
    if detail:
        print('Checksums and structure: OK for the complete prefix')
        print('Storage bytes by field')
        for name, size in info['byte_breakdown'].items():
            if size:print(f"  {name.replace('_',' ')} {size:,}")
    else:
        print('Frame checksums and progress OK')
    if info['relation_congruences_verified']:print(f"Verified congruences: {info['relation_congruences_verified']:,} OK")
    accounting=info['accounting']
    if accounting:
        workers=(accounting['worker_user_us']+accounting['worker_system_us'])/3600000000
        host=(accounting['host_user_us']+accounting['host_system_us'])/3600000000
        host_text=f"{host:.6f} host core-hours" if accounting['host_cpu_runs'] else 'host CPU unavailable'
        status='partial' if accounting['partial'] else 'complete'
        print(f"CPU accounting ({status}) {workers:.6f} worker core-hours, {host_text}, "
              f"{workers+host:.6f} total core-hours")
        rss=accounting['peak_rss_bytes']
        peak=f", peak host RSS {rss/(1<<20):.1f} MiB" if rss else ''
        print(f"  Worker jobs {accounting['timed_jobs']}/{accounting['jobs']} final "
              f"({accounting['checkpointed_jobs']} checkpoint-only), journal runs "
              f"{accounting['runs']}/{accounting['journal_runs']} recorded "
              f"({accounting['final_runs']} final, {accounting['host_cpu_runs']} with host CPU){peak}")
    for ctx in info['contexts']:
        p=ctx['parameters'];s=ctx['snapshot']
        print(f"Context {ctx['id']}: {ctx['bits']} bits, {ctx['policy']}, k={ctx['multiplier']}, FB={p['fb_size']:,} (pmax={ctx['pmax']}), M={p['half_interval']}, q={p['q_count']}, d={p['poly_d']}")
        print(f"  LP={p['large_prime_bound']}, residual={p['smooth_bound']}, K_L={p['lp_multiplier']:g}, K_R={p['residual_multiplier']:g}, initial target={p['target_relations']:,}" + ('; attempt ended' if ctx['ended'] else ''))
        if s:
            print(f"  Full={s['full_relations']:,}, retained partials={s['retained_partials']:,}, current target={s['collection_target']:,}, families={s['families']:,}, polys={s['polynomials']:,}")
            print('  Lengths (raw records/full), 1–7,8+: '+', '.join(str(s[k]) for k in PROGRESS[-8:]))
        rate=ctx['rate']
        if rate:
            print(f"  Run {rate['run']} recent rates: {rate['raw_per_second']:.3f} raw/s, {rate['full_per_second']:.3f} full/s over {rate['window_seconds']:.1f}s")
        if eta and not ctx['ended'] and 'split' not in ctx:
            print('  Collection ETA: '+collection_eta_text(ctx,window))
    for collection in info['collections']:
        print(f"Collection (context {collection['context']}, run {collection['run']}) "
              f"startup {collection['startup_us']/1e6:.3f}s, collection {collection['collection_us']/1e6:.3f}s, "
              f"waiting {collection['waiting_us']/1e6:.3f}s, drain {collection['drain_us']/1e6:.3f}s")
    for solve in info['solves']:
        print(f"Solve (context {solve['context']}, run {solve['run']}) {solve['method_name']}, "
              f"{solve['rows']:,} x {solve['columns']:,}, {solve['nonzeros']:,} nonzeros, {solve['threads']} threads")
        print(f"  Matrix {solve['matrix_us']/1e6:.3f}s, solver {solve['solver_us']/1e6:.3f}s, "
              f"dependencies {solve['dependency_us']/1e6:.3f}s, {solve['iterations']:,} iterations, "
              f"{solve['attempts']} attempts, {solve['dependencies_tested']}/{solve['dependencies_returned']} dependencies tested"
              + (', factor found' if solve['factor_found'] else ''))
    for run in info['runs']:
        print(f"Run {run['id']}: {run['frames']:,} frames, {run['relations']:,} raw relations; {run['first_utc']} to {run['last_utc']}; elapsed {run['elapsed_us']/1e6:.3f}s")
    if info['job_end'] is not None and info['job_end']['complete']:
        print('Factors: '+' '.join(info['job_end']['partition']['factors']))
    if info['tail']:print('Tail: '+info['tail']+'; validated prefix remains usable')
    for warning in info['warnings']:print('Warning: '+warning)


def display_eta(info, previous, window=300, detail=True):
    ctx=info['contexts'][-1] if info['contexts'] else None
    snapshot=ctx['snapshot'] if ctx else None
    target=(snapshot['collection_target'] if snapshot else ctx['parameters']['target_relations']) if ctx else None
    context=ctx['id'] if ctx else None
    if previous is None:
        print('Journal: '+info['path'])
        print('N: '+info['n'])
        print(f"{info['bits']} bits; {info['frames']:,} valid frames; {info['validated_bytes']:,}/{info['file_bytes']:,} validated bytes; writing runs: {len(info['runs'])}")
        checked='checksums and structure OK' if detail else 'frame checksums and progress OK'
        print(f"Stored raw relations: {info['relation_count']:,}; {checked}")
    if ctx and (previous is None or previous['context']!=context):
        p=ctx['parameters']
        print(f"Context {context}: {ctx['policy']}, k={ctx['multiplier']}, FB={p['fb_size']:,}, M={p['half_interval']:,}, q={p['q_count']}, d={p['poly_d']}")
        print(f"LP={p['large_prime_bound']:,}, residual={p['smooth_bound']:,}, K_L={p['lp_multiplier']:g}, K_R={p['residual_multiplier']:g}")
    if previous is None or previous['context']!=context or previous['target']!=target:
        print(f"Current target: {target:,} relations" if target is not None else 'Current target: no collection context')
    if previous is None or previous['warnings']!=info['warning_count']:
        for warning in info['warnings']:print('Warning: '+warning)
    if info['tail'] and (previous is None or previous['tail']!=info['tail']):
        print('Tail: '+info['tail']+'; validated prefix remains usable')
    print()
    s=snapshot or dict(full_relations=0,retained_partials=0,families=0,polynomials=0)
    print(f"{s['full_relations']:,} full, {s['retained_partials']:,} partials    {s['families']:,} families, {s['polynomials']:,} polys")
    rate=ctx['rate'] if ctx else None
    if rate:
        print(f"recent rates: {rate['raw_per_second']:.3f} raw/s, {rate['full_per_second']:.3f} full/s over {rate['window_seconds']:.1f}s")
    else:print('recent rates: waiting for more data')
    if info['job_end'] is None and not (ctx and (ctx['ended'] or 'split' in ctx)):
        seconds=rate['collection_eta_seconds'] if rate else None
        print('ETA: '+collection_eta_text(ctx,window)+' until collection complete' if seconds is not None else 'ETA: waiting for more data')
    return dict(context=context,target=target,warnings=info['warning_count'],tail=info['tail'])


def main():
    ap=argparse.ArgumentParser(description=__doc__,
        epilog='Text output checks frame checksums and progress by default. '
               '--json, --strict and --verify-relations imply --detail.')
    ap.add_argument('journal',type=Path)
    ap.add_argument('--detail',action='store_true',help='decode and validate all records and show detailed counts and storage use')
    ap.add_argument('--verify-relations',action='store_true',help='also check every relation congruence')
    ap.add_argument('--json',action='store_true',help='emit structured results; JSON lines in follow mode')
    ap.add_argument('--eta',action='store_true',help='show compact progress with a collection ETA')
    ap.add_argument('--window',type=float,default=300,help='recent rate window in seconds (default: 300)')
    ap.add_argument('--eta-model',choices=('hybrid','quadratic','linear'),
                    help='ETA forecast model (default: policy history and recent yield)')
    ap.add_argument('--eta-horizon',type=float,
                    help='maximum seconds of future acceleration (default: one observed window)')
    ap.add_argument('--follow',action='store_true',help='follow appended frames until a final job record, without locking the writer')
    ap.add_argument('--interval',type=float,default=2,help='follow polling interval in seconds (default: 2)')
    ap.add_argument('--strict',action='store_true',help='reject an incomplete final frame')
    args=ap.parse_args()
    if not math.isfinite(args.window) or args.window<=0 or not math.isfinite(args.interval) or args.interval<=0:
        ap.error('window and interval must be positive finite values')
    if args.eta_horizon is not None and (not math.isfinite(args.eta_horizon) or args.eta_horizon<=0):
        ap.error('ETA horizon must be a positive finite value')
    if args.eta_model=='hybrid' and args.eta_horizon is not None:
        ap.error('--eta-horizon applies to the quadratic ETA model')
    eta_model=args.eta_model or ('quadratic' if args.eta_horizon is not None else 'hybrid')
    detail=args.detail or args.json or args.verify_relations or args.strict
    journal=None;retry=None;first=True;previous=None
    try:
        journal=Journal(args.journal,args.verify_relations,detail=detail)
        while True:
            try:
                added=journal.scan();retry=None
            except FrameChecksumError as error:
                if not args.follow or str(error)==retry:raise
                retry=str(error);time.sleep(args.interval);continue
            if args.strict and journal.tail:raise InvalidJournal(journal.tail)
            if first or added:
                info=journal.summary(args.window,eta_model,args.eta_horizon)
                if args.json:print(json.dumps(info,sort_keys=True),flush=True)
                else:
                    if args.eta:previous=display_eta(info,previous,args.window,detail=detail)
                    else:display(info,False,args.window,detail=detail)
                    if info['job_end'] is not None:
                        print('Collection completed.' if info['job_end']['complete'] else 'Job ended without a complete factorization.')
                    sys.stdout.flush()
                first=False
            if not args.follow or journal.job_end is not None:break
            time.sleep(args.interval)
        return 0
    except KeyboardInterrupt:
        return 0
    except (InvalidJournal,OSError,UnicodeError,ValueError,struct.error) as error:
        print('journal-info: '+str(error),file=sys.stderr)
        return 1
    finally:
        if journal is not None:journal.close()


if __name__=='__main__':
    raise SystemExit(main())
