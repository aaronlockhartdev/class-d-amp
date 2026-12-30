"""Target selection and multi-load delay construction on fresh paired RC draws."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from .circuits import plant, sample
from .generation import (
    GRAPHS,
    MAX_DELAY,
    MIN_DELAY,
    evaluate,
    modes,
    residual,
    root,
    run,
)

TARGETS = (450, 500, 525, 550, 575, 600, 625, 640)
SEEDS = (410, 411, 412)
COUNT = 128


@njit(cache=True)
def delays(p, c, targets):
    out = np.full(len(p), np.nan)
    for i, hz in enumerate(targets):
        a = residual(p[i], c[i], .5, hz, MIN_DELAY)
        b = residual(p[i], c[i], .5, hz, MAX_DELAY)
        if a*b <= 0:
            out[i] = root(p[i], c[i], .5, 0., MIN_DELAY, MAX_DELAY, a, hz)
    return out


@njit(cache=True)
def shared(p, c, margin=0.):
    # Partition delay by each band-edge root; require a carrier bracket
    # on every load at the midpoint. This proposes, never certifies, an orbit.
    cuts = [MIN_DELAY, MAX_DELAY]
    for j in range(len(p)):
        for hz in (400e3, 650e3):
            a = residual(p[j], c[j], .5, hz, MIN_DELAY)
            b = residual(p[j], c[j], .5, hz, MAX_DELAY)
            if a*b < 0:
                cuts.append(root(p[j], c[j], .5, 0., MIN_DELAY, MAX_DELAY, a, hz))
    cuts.sort()
    width, pick = 0., np.nan
    for k in range(1, len(cuts)):
        lo, hi = cuts[k-1]/(1-margin), cuts[k]/(1+margin)
        span = hi-lo
        if span <= width:
            continue
        t = (lo+hi)/2
        for j in range(len(p)):
            if residual(p[j], c[j], .5, 400e3, t)*residual(p[j], c[j], .5, 650e3, t) > 0:
                break
        else:
            width, pick = span, t
    return pick


def multi_delay(build, margin=0.):
    models = [modes(build(load, slice(None))) for load in (4., 8., np.inf)]
    p, c = (np.stack([m[i] for m in models], axis=1) for i in (0, 1))
    return np.array([shared(x, y, margin) for x, y in zip(p, c, strict=True)])


def trial(idx):
    graph = GRAPHS[idx]
    rows = []
    for seed in (*SEEDS, 413):
        u = np.random.default_rng([seed, idx]).random((COUNT, sum(map(len, graph))+1))
        r, c = sample(graph, u[:, :-1], True)

        def build(load, keep, r=r, c=c):
            return plant(graph, (r[keep], c[keep]), load)

        arms = (575, 600, 625, 640, 'multi', 'guard') if seed == 413 else (*TARGETS, 'uniform', 'multi')
        for arm in arms:
            start = perf_counter()
            if arm in ('multi', 'guard'):
                delay = multi_delay(build, .05 if arm == 'guard' else 0.)
            else:
                target = 400e3+250e3*u[:, -1] if arm == 'uniform' else np.full(COUNT, arm*1e3)
                delay = delays(*modes(build(4., slice(None)))[:2], target)
            counts, _, worst, passed, hz = evaluate(build, 0, u[:, -1], delay)
            pick = np.argmin(np.where(passed, worst, np.inf)) if passed.any() else None
            rows.append(dict(graph=idx, seed=seed, arm=arm, **counts,
                             seconds=round(perf_counter()-start, 6), pick=pick,
                             radius=worst[pick] if pick is not None else None,
                             hz=hz[pick] if pick is not None else None,
                             delay_s=delay[pick] if pick is not None else None))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--out', type=Path, default=Path('runs/conditioning.csv'))
    args = parser.parse_args()
    trial(0)
    run(trial, range(len(GRAPHS)), args.out, args.workers)
