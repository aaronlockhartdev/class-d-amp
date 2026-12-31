"""No-donor RC graphs with a loaded output, paired with/without recovery pressure."""
import argparse
import json
import multiprocessing
from pathlib import Path

import numpy as np

from .challenge import WINDOW, in_band, physical
from .generation import run
from .parts import bounds, connected, valid_signal_paths
from .parts_plant import PINS, C, R, links
from .study import encode

ARCH = 'net:loaded'
ARMS = ('range', 'recovery')
SEEDS = range(14001, 14009)
OUT = Path('runs/loaded.csv')
ISLANDS = OUT.with_stem('islands')
STRUCTURED = OUT.with_stem('structured')


def band_error(hz):
    """No preference for the center, or for either edge of the legal interval."""
    return np.max(abs(np.log2(hz/np.clip(hz, *WINDOW))))


def adjust(x, radius, rng):
    """Antithetic steps in one or several physical values, at fixed topology."""
    a = links(x)
    choices = np.r_[0, 1, len(x)-3, 5+4*np.flatnonzero(a[:, 2])]
    size = rng.choice([1, 1, 2, 4])
    indices = rng.choice(choices, size=size, replace=False)
    lo, hi = np.zeros_like(x), np.ones_like(x)
    links(lo)[:, 3], links(hi)[:, 3] = bounds(a)
    delta = radius*rng.choice([-1, 1], size=size)/np.sqrt(size)
    pair = np.stack((x, x))
    pair[:, indices] = np.clip(x[indices]+np.stack((delta, -delta)), lo[indices], hi[indices])
    return pair


def branch(x, rng):
    """One arbitrary loaded tap, or power-scale edit. No prescribed RC pair."""
    y = x.copy()
    a = links(y)
    free = np.flatnonzero(a[:, 2] == 0)
    if not len(free):
        return x
    i = free[0]
    if rng.random() < .5:
        pin = rng.integers(5, PINS+1)
        other = rng.choice([-1, 0, *range(5, PINS+1)])
    else:
        n = int(x[-1])
        pin = rng.integers(1, PINS+2*n+1)
        other = rng.integers(-4-n, PINS+2*n+1)
    a[i, :3] = pin, other, rng.choice([R, C])
    lo, hi = bounds(a[i:i+1])
    a[i, 3] = rng.uniform(lo[0], hi[0])
    return y if connected(y) else x


def prepare(u, ops, rng):
    for i, x in enumerate(u):
        x[-5:-3] = 0.  # Reserved for the legacy damper, never used by this plant.
        if ops[i] in ('wire', 'value', 'new') and rng.random() < .25:
            y = branch(x, rng)
            if y is not x:
                u[i], ops[i] = y, 'branch'
    return np.array([valid_signal_paths(x) for x in u])


def outcomes(trace):
    """Save every eligible replay, not just a scalar winner, for offline Pareto analysis."""
    rows = []
    for i, ((loss, hz, u, detector), score) in trace.results.items():
        if not score[0] and in_band(hz):
            m = trace.metrics[i]
            rows.append({'index': int(i), 'performance': float(m[0]), 'loss': float(loss), 'settling_us': float(score[2]),
                         'thd50': float(m[1]), 'thd84': float(m[2]), 'imd': float(m[3]), 'mohm': float(m[4]),
                         'reject_db': float(m[5]), 'trim': float(m[8]), 'coordinates': encode(physical(u[None])[0]),
                         'policy': encode(detector)})
    return json.dumps(rows, allow_nan=False, separators=(',', ':'))


def frontier(rows):
    """Non-dominated training designs, not additional held-out attempts."""
    front = []
    for r in rows:
        for p in json.loads(r['eligible']):
            cost = np.array([p['thd50'], p['thd84'], p['imd'], p['mohm'], -p['reject_db'], p['settling_us']])
            if any(np.all(other <= cost) for other, _ in front):
                continue
            front = [(other, q) for other, q in front if not np.all(cost <= other)]
            front.append((cost, {**{k: r[k] for k in ('arm', 'seed', 'step')}, **p}))
    return [p for _, p in front]


if __name__ == '__main__':
    from functools import partial

    from .evolution import evolve, remaining
    multiprocessing.set_start_method('spawn')
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--islands', action='store_true')
    mode.add_argument('--structured', action='store_true')
    args = parser.parse_args()
    path = STRUCTURED if args.structured else ISLANDS if args.islands else OUT
    pending = remaining(path, arms=ARMS, seeds=SEEDS, arch=ARCH)
    if pending:
        run(partial(evolve, families=args.islands, structured=args.structured), pending, path, 14, append=path.exists())
