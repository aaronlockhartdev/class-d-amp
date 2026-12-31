"""Fixed-priority search for autonomous switched-Rf protection. No audio FFT here."""
import argparse
import csv
import multiprocessing
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit
from scipy.linalg import expm

from .generation import run
from .paired import TARGET, amp, build, delays
from .paired_check import picks

# Index 0 is ground, 1 is reference, 2 is the filter capacitor, then op-amp outputs.
# Differential window + optional peak memory; one detector tick to actuate.
SEEDS = range(8311, 8319)
N = 10
GENERATIONS = 16


@njit(cache=True)
def simulate(maps, initial, delay_steps, dt, signal, onset, release, policy, headroom, slew, width,
             channels=0, comparator=0, dead_us=0., readouts=None, loss=None, wired=False, limits=None,
             settling=False):
    """dt and all timing parameters in us. Delay line carries the live comparator command."""
    plus, minus, high, low, tau = policy
    decay = np.exp(-.25/tau) if tau else 0.
    x, y = initial.copy(), initial.copy()
    if not channels and not wired:
        channels = (len(x)-3)//2
    if not comparator:
        comparator = 2*channels
    if readouts is not None:
        channels = 0  # A fitted loop has no identifiable individual amplifier outputs.
    taps = np.zeros(3+channels)
    previous = -1
    blank = int(np.ceil(dead_us/dt-1e-12)) if dead_us else 0
    remaining = 0
    q = np.full(delay_steps, -1, np.int64)  # first rising decision arrives after the delay
    bridge, age, reduced, next_mode = -1, 1., 0, 0
    peak, clock, last_off = 0., .125, 0.
    visits = deferred = 0
    limited = False
    clipped_us = slew_us = 0.
    edges = tail = 0
    worst_error = settled_us = 0.
    last_edge = gap = 0.
    held = True
    first = -1.
    tail_steps = round(60./dt)
    for i in range(len(signal)):
        t = i*dt
        ref = signal[i]
        if t >= clock:
            reduced = next_mode
            taps[1], taps[2] = ref, x[1]
            for j in range(channels):
                taps[j+3] = x[2+2*j]
            peak = max(peak*decay, abs(x[-2]) if wired else abs(taps[int(plus)]-taps[int(minus)]))
            if reduced and peak < low:
                next_mode = 0
                last_off = clock+.25
            elif not reduced and peak > high:
                next_mode = 1
                visits += 1
                if first < 0:
                    first = clock+.25
            clock += .25
        slot = i % delay_steps
        wanted = q[slot]
        sensed = x[comparator] if readouts is None else np.dot(readouts[reduced], x)
        q[slot] = 1 if not i or sensed < (0. if wired else ref) else -1
        if wanted != bridge and age+1e-12 >= width:
            bridge = wanted
            remaining = blank
            if loss is not None:
                loss[0] += 1
            age = 0.
        if wanted != bridge and not limited:
            deferred += 1
        limited = wanted != bridge
        # Both switches off: freewheel through the diode set by inductor current.
        # Keep gate timing distinct from the actual switch node used by the plant.
        node = bridge
        if remaining:
            node = -1 if x[0] > 0 else (1 if x[0] < 0 else previous)
            remaining -= 1
            if loss is not None:
                loss[3] += abs(x[0])*dt
        elif loss is not None and previous != node:
            loss[1] += 1
            loss[2] += abs(x[0])
        if previous != node and i >= len(signal)-tail_steps:
            edges += 1
            gap = max(gap, t-last_edge)
            last_edge = t
        previous = node
        age += dt
        if release-5 <= t < release and abs(ref) > 1. and node*ref < 0:
            held = False
        if i == len(signal)-tail_steps:
            last_edge = t
            gap = 0.
        if settling and t >= release and abs(x[1]-ref) >= .06:
            settled_us = t-release+dt
        if i >= len(signal)-tail_steps:
            worst_error = max(worst_error, abs(x[1]-ref))
            tail += reduced
        matrix = maps[reduced]
        for j in range(len(x)):
            value = matrix[j, -2]*node+matrix[j, -1]*ref
            for k in range(len(x)):
                value += matrix[j, k]*x[k]
            y[j] = value
        clipped = slewing = False
        for j in range(2, 2*channels+1, 2):
            delta = y[j]-x[j]
            if abs(delta) > slew*dt:
                y[j] = x[j]+np.copysign(slew*dt, delta)
                slewing = True
                if limits is not None:
                    limits[j//2-1, 1] += dt
            if abs(y[j]) > headroom:
                y[j] = np.copysign(headroom, y[j])
                clipped = True
                if limits is not None:
                    limits[j//2-1, 0] += dt
        clipped_us += clipped*dt
        slew_us += slewing*dt
        x, y = y, x
    gap = max(gap, len(signal)*dt-last_edge)
    exit_us = max(0., last_off-release) if not reduced else len(signal)*dt-release
    # Strict training also times output recovery, even without detector visits.
    return np.array([float(visits), first-onset if visits else -1., max(exit_us, settled_us), float(deferred),
                     clipped_us, slew_us, int(held), int(tail == 0 and not next_mode),
                     edges/(2*tail_steps*dt), gap, worst_error])


@lru_cache(maxsize=32)
def plant(forms, coords, trim, load, scale, ns):
    x = np.fromstring(coords, sep=' ')
    delay = 1e6*delays(x)*scale
    ticks = round(delay*1e3/ns)
    dt = delay/ticks
    mask = 6 if forms == 'LFLL' else 7
    normal = amp(forms, 'same', x, load, False, trim, scale)
    point = min(normal.solve(0.).points, key=lambda p: abs(p.frequency_hz-TARGET))
    assert point.stable and point.frequency_hz > 700e3 and point.state.bridge == -1
    maps = []
    for active in (False, True):
        a, b, _ = build(forms, 'same', x[None], load, active, trim, mask=mask)
        matrix = np.pad(np.column_stack((a[0], b[0])), ((0, 2), (0, 0)))
        maps.append(expm(matrix*dt*1e-6)[:-2])
    return np.array(maps), point.state.x, ticks, dt


def case(r, load, scale, ns, kind, level, hold, post, phase):
    system = plant(r['forms'], r['coordinates'], float(r['trim']), load, scale, ns)
    return stimulus(system, kind, level, hold, post, phase)


def stimulus(system, kind, level, hold, post, phase):
    onset = 12+phase
    release = onset+hold
    t = np.arange(0., release+260, system[-1])
    if kind == 'step':
        wave = np.where(t < onset, 0., np.where(t < release, level, post))
    else:
        # Raised amplitude for the burst. Phase continues through the return.
        wave = np.sin(2*np.pi*.012*(t-onset))
        if kind == 'two':
            wave = .5*(np.sin(2*np.pi*.019*t)+np.sin(2*np.pi*.020*t))
        wave *= np.clip((t-onset)/50, 0., 1.)*np.where(t < release, level, post)
    return *system, wave, onset, release


def panel(r, test=False, ns=5.):
    rng = np.random.default_rng(8432 if test else 8431)
    if test:
        patterns = [('step', 1.12, 110, -.4), ('step', -1.85, 285, .75), ('step', 1.45, 150, 0.),
                    ('step', -1.25, 90, -.75), ('burst', 1.4, 325, .65), ('two', 1.6, 225, .6),
                    ('clean', .84, 95, .84), ('two', .84, 95, .84)]
        corners = [(load, scale) for load in (4., 8., np.inf) for scale in (.95, 1., 1.05)]
    else:
        patterns = [('step', 1.5, 160, 0.), ('step', -1.1, 80, .4), ('burst', 1.3, 170, .5),
                    ('clean', .84, 100, .84)]
        corners = [(4., 1.), (np.inf, 1.)]
    return [(kind, level, load, scale, case(r, load, scale, ns, kind, level, hold, post, rng.random()))
            for load, scale in corners for kind, level, hold, post in patterns]


FIELDS = ('visits', 'entry_us', 'exit_us', 'deferred', 'sat_us', 'slew_us', 'rail', 'normal',
          'carrier_mhz', 'gap_us', 'error')
DEVICE = (1.25, 20., .08)


def evaluate(cases, policy, device=DEVICE, *, channels=0, comparator=0, dead_us=0., readouts=None, wired=False,
             strict=False):
    values = np.stack([simulate(*args, policy, *device, channels, comparator, dead_us, readouts, wired=wired,
                                settling=strict)
                       for _, _, _, _, args in cases])
    clean = np.array([abs(level) <= 1 for _, level, _, _, _ in cases])
    step = np.array([kind == 'step' for kind, *_ in cases])
    visits, entry, off, deferred, sat, slew, rail, normal, hz, gap, error = values.T
    ok = ((hz >= .2) & (hz <= 1.1) & (gap < 6) & (error < .06) & (normal == 1)
          & (~step | (rail == 1)) & (~clean | (visits == 0)) & ((visits == 0) | (entry >= 0)))
    if strict:
        ok &= np.isfinite(values).all(axis=1) & (~clean | ((sat == 0) & (slew == 0)))
    # Fixed parent ranking. No trading a qualification miss for a faster handoff.
    score = (int((~ok).sum()), deferred.sum(), off.max(), (sat+slew).sum(), visits.sum())
    return score, values, ok


def implementation_rank(score):
    misses, deferred, off, limiting, visits = score
    return misses, visits, deferred, off, limiting


def breed(parent, rng, taps):
    a, b, high, low, tau = parent
    if rng.random() < .3:
        a, b = rng.choice(taps, 2, replace=False)
    ratio = np.clip(low/high*np.exp(.45*rng.normal()), .04, .95)
    high = np.clip(high*np.exp(.45*rng.normal()), .05, 1.6)
    if rng.random() < .1:
        tau = 0.
    else:
        tau = np.clip((tau or 20.)*np.exp(.4*rng.normal()), 1., 90.)
    return np.array([max(a, b), min(a, b), high, ratio*high, tau])


def search(task):
    r, seed = task
    rng = np.random.default_rng(seed)
    train = panel(r)
    taps = len(r['forms'])+3
    initial = [[1, 0, 1., .8, 0.], [1, 0, 1., .8, 50.], [2, 1, .25, .06, 30.],
               [3, 1, .2, .04, 35.], [taps-1, 1, .4, .08, 25.]]
    pool = [np.array(p) for p in initial]
    for _ in range(N-len(initial)):
        a, b = rng.choice(taps, 2, replace=False)
        high = rng.uniform(.1, 1.2)
        pool.append(np.array([max(a, b), min(a, b), high, .25*high, rng.uniform(5., 60.)]))
    archive = []
    for step in range(GENERATIONS+1):
        if step:
            parents = sorted(archive, key=lambda item: item[0])[:5]
            pool = [breed(parents[rng.integers(5)][1], rng, taps) for _ in range(N)]
        for policy in pool:
            archive.append((evaluate(train, policy)[0], policy, step))
    score, policy, step = min(archive, key=lambda item: implementation_rank(item[0]))
    return [{'forms': r['forms'], 'seed': seed, 'step': step, 'policy': ' '.join(map(str, policy)),
             'misses': score[0], 'deferred': score[1], 'off_us': score[2], 'limiting_us': score[3], 'visits': score[4]}]


def confirm(r, ns):
    # Separately frozen after the quiet reranking. Different cases and phases,
    # same pilot hardware assumptions. Never enter population selection.
    rng = np.random.default_rng(8461)
    patterns = [('step', -1.06, 70, .7), ('step', 1.95, 360, -.65), ('step', -1.3, 190, 0.),
                ('burst', -1.6, 287, -.72), ('two', 1.25, 340, .7), ('clean', -.82, 115, -.82)]
    return [(kind, level, load, scale, case(r, load, scale, ns, kind, level, hold, post, rng.random()))
            for load, scale in ((4., .95), (8., 1.), (np.inf, 1.05))
            for kind, level, hold, post in patterns]


def check(task):
    r, winner, fresh = task
    policy = np.fromstring(winner['policy'], sep=' ')
    rows = []
    for ns in (5., 2.5, 1.25):
        cases = confirm(r, ns) if fresh else panel(r, True, ns)
        _, values, ok = evaluate(cases, policy)
        for index, ((kind, level, load, scale, _), trial, passed) in enumerate(zip(cases, values, ok, strict=True)):
            row = {'forms': r['forms'], 'policy': winner['policy'], 'ns': ns, 'scenario': index, 'kind': kind,
                   'level': level, 'load': load, 'scale': scale, 'passed': int(passed)}
            row.update(zip(FIELDS, trial, strict=True))
            rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--confirm', action='store_true')
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    designs = {r['forms']: r for label, r in picks(args.source).items() if label.endswith('-down-same')}
    path = args.source.with_name('fixed-priorities.csv')
    tasks = ((r, seed) for seed in SEEDS for r in designs.values())
    if not args.confirm:
        run(search, tasks, path, 14)
    with path.open() as f:
        distinct = {(w['forms'], w['policy']): w for w in csv.DictReader(f)}
    for forms in designs:
        for policy in ('1 0 10 1 0', '1 0 1 .8 0', '1 0 1 .8 180', '3 1 .2 .04 35'):
            distinct[forms, policy] = {'policy': policy}
    out = 'fixed-priorities-confirm' if args.confirm else 'fixed-priorities-check'
    run(check, ((designs[f], w, args.confirm) for (f, _), w in distinct.items()), path.with_stem(out), 14)
