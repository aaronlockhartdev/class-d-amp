"""One-generation diagnostic only. No selection, nonlinear replays or saved parents."""
import csv
import json
import multiprocessing
from collections import Counter
from pathlib import Path

import numpy as np
from numba import njit

from .challenge import aim, frequencies, in_band, modal, physical
from .evolution import DRAWS, STEPS
from .generation import radius, residual, root, run, track
from .graph import screen_metrics
from .islands import Trial
from .loaded import ARCH, ARMS, ISLANDS, SEEDS, STRUCTURED, prepare
from .loaded_diagnosis import DATA
from .parts import proposals
from .parts_check import winners
from .parts_plant import compile_net
from .scratch import draw
from .structured import graft
from .study import BASE
from .study_plant import Corner

# Fixed frequencies, not the selected switching rate. A shape proxy even when no carrier exists.
ANCHORS = np.array([1e3, 12e3, 14e3, 16e3, 18e3, 20e3, 500e3])


def paths(a, b, c, freq):
    lhs = (2j*np.pi*freq[:, None, None])*np.eye(a.shape[-1])-a[:, None]
    return c[:, :-2] @ np.linalg.solve(lhs, b[:, None])+c[:, -2:]


def shapes(h):
    # Avoid reporting a large ratio from an absent bridge path.
    with np.errstate(divide='ignore', invalid='ignore'):
        db = 20*np.log10(abs(h))
        contrast = np.minimum(db[:, 0], db[:, -2])-db[:, -1]
        rise = db[:, 1:-1].max(axis=1)-db[:, 0]
    supported = np.isfinite(db).all(axis=1) & (h[:, 0].real > 0)
    return supported & (contrast >= 48), supported & (rise >= 6)


@njit(cache=True)
def scan_delay(poles, weights, bases, targets):
    """Furthest 4 Ω RUN stage, delay and within-stage merit. Stop at first sweep pass."""
    best = np.zeros(len(poles), np.int64)
    delays = np.full(len(poles), np.nan)
    merit = np.full(len(poles), -np.inf)
    size = poles.shape[1]-1
    matrix = np.empty((size, size), np.complex128)
    for i in range(len(poles)):
        p, c = poles[i], weights[i]
        model = p, c, bases[i], np.linalg.norm(c)
        for hz in targets:
            lo = 53e-9
            left = residual(p, c, .5, hz, lo)
            for hi in np.linspace(53e-9, 200e-9, 9)[1:]:
                right = residual(p, c, .5, hz, hi)
                if best[i] == 0:
                    # Scale-free edge mismatch. Increasing delay moves the sample
                    # earlier, so a falling residual indicates the right polarity.
                    slope = (left-right)/((hi-lo)*2*np.pi*hz)
                    gap = min(abs(left), abs(right))
                    if gap or slope:
                        merit[i] = max(merit[i], -np.arctan2(gap, slope))
                if left*right <= 0:
                    delay = root(p, c, .5, 0., lo, hi, left, hz)
                    rho = radius(model, .5, hz, delay, matrix)
                    stage, score = 1, 1. if left > right else 0.
                    if np.isfinite(rho):
                        stage, score = 2, -rho
                    if rho < 1:
                        worst = track(model, hz, delay, rho, matrix)
                        stage, score = (4, -worst) if worst < 1 else (3, -rho)
                    if (stage, score) > (best[i], merit[i]):
                        best[i], delays[i], merit[i] = stage, delay, score
                    if stage == 4:
                        break
                lo, left = hi, right
            if best[i] == 4:
                break
    return best, delays, merit


def retime(poles, weights, bases):
    return scan_delay(poles, weights, bases, np.linspace(450e3, 550e3, 21))[0]


def tally(group, n, x, raw=None):
    counts = []
    if len(x):
        a, b, c = compile_net(n, x, Corner(4.), False, loaded=True)
        high, peak = shapes(paths(a, b, c, ANCHORS)[:, :, 0, 0])
    else:
        high = peak = np.zeros(0, bool)

    def record(stage, ids):
        counts.append({'group': group, 'n': n, 'stage': stage, 'count': len(ids), 'high': high[ids].sum(),
                       'peak': peak[ids].sum(), 'both': (high[ids] & peak[ids]).sum()})

    ids = np.arange(len(x))
    if raw is None:
        record('eligible', ids)
        return counts
    record('valid', ids)
    f = 'A'*n
    for safe in (False, True):
        if len(ids):
            poles = modal(f, ARCH, x[ids], 4., safe)[0]
            ids = ids[poles.real.max(axis=1) < 0]
    record('poles', ids)
    inspect = ids[high[ids]]
    best = np.zeros(len(inspect), int)
    if len(inspect):
        best = retime(*modal(f, ARCH, x[inspect], 4., False))
    for j, label in enumerate(('root', 'waveform', 'stable', 'sweep'), 1):
        record('retimed-'+label, inspect[best >= j])
    normal = np.zeros((len(x), 3))
    initial = ids

    def idle(keep, rows):
        if not any(r['stage'] == 'idle' for r in counts):
            record('idle', initial[keep[rows[:, 1] > 0]])

    for safe in (False, True):

        hz = frequencies(f, ARCH, x[ids], safe, observe=None if safe else idle)
        if not safe and not len(ids):
            record('idle', ids)
        if not safe:
            normal[ids] = hz
        for j, load in enumerate(('4', '8', 'open')):
            record(('safe-' if safe else 'run-')+load, ids[hz[:, j] > 0])
        ids = ids[hz.min(axis=1) > 0]
    ids = ids[in_band(normal[ids])]
    record('window', ids)
    if len(ids):
        m = screen_metrics(f, ARCH, x[ids], raw, 'probe')
        Trial().refine(f, ARCH, x, ids, m)
        ids = ids[np.isfinite(m).all(axis=1)]
    record('finite', ids)
    return counts


def draw_batch(task):
    group, n, seed, parent = task
    rng, wire, extra = (np.random.default_rng([17001, seed, k]) for k in range(3))
    pool = [] if parent is None else [(None, None, parent, BASE)]
    # Discard the four random immigrants from a parent batch.
    u, _, origins = proposals(n, 1, 256+4*bool(pool), pool, None, BASE, 'fresh', draw, rng, wire, loaded=True)
    u = u[-256:]
    ops = ['new' if j is None else 'wire' for j in origins[-256:]]
    valid = prepare(u, ops, extra)
    if group == 'insert':
        for i, x in enumerate(u):
            result = graft(x, extra)
            valid[i] = result is not None
            if valid[i]:
                u[i] = result[0]
    ids = np.flatnonzero(valid)
    u = np.stack(u)
    odd = ids[ids % 2 == 1]
    if len(odd) and group != 'insert':
        block = u[odd]
        p, w, _ = modal('A'*n, ARCH, physical(block), 4., False)
        aim(p, w, rng.uniform(475e3, 535e3, len(block)), block[:, -3])
        u[odd] = block
    return physical(u[ids])


def sample(task):
    group, n, seed, _ = task
    return tally(group, n, draw_batch(task), seed)


def tasks():
    for seed in range(128):
        yield 'fresh', 2+seed % 4, seed, None
    for i, r in enumerate(winners(DATA/STRUCTURED.name, arms=ARMS, seeds=SEEDS, steps=STEPS, draws=DRAWS, arch=ARCH)):
        x = np.fromstring(r['coordinates'], sep=' ')
        x[-3] *= 89/147
        for j in range(4):
            for group in ('mutate', 'insert'):
                yield group, int(x[-1]), 128+4*i+j, x


def report(path):
    totals = {}
    with path.open() as file:
        rows = list(csv.DictReader(file))
    for source in (ISLANDS, STRUCTURED):
        with (DATA/source.name).open() as file:
            eligible = [np.fromstring(p['coordinates'], sep=' ') for r in csv.DictReader(file)
                        for p in json.loads(r['eligible'])]
        for n in range(2, 6):
            x = [v for v in eligible if v[-1] == n]
            if x:
                rows.extend(tally(source.stem, n, np.stack(x)))
    for r in rows:
        counts = totals.setdefault((r['group'], r['stage']), Counter())
        counts.update({k: int(r[k]) for k in ('count', 'high', 'peak', 'both')})
    print('group stage count high peak both')
    for key, counts in totals.items():
        print(*key, *counts.values())


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    path = Path('runs/shape-funnel.csv')
    run(sample, tasks(), path, 8)
    report(path)
