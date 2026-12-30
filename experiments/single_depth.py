"""Vary the THD or IMD search level, never the 84% operating requirement."""
import argparse
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from socd._files import run_directory
from socd.opt.benchmark import _csv
from socd.opt.screen import DEFAULT_TESTS

from .decomposition import winners
from .joint_filter import (
    PEAK,
    PROFILE_HZ,
    TONES,
    compute_args,
    pool_for,
    replay,
    search,
    verify,
)
from .speakers import holdout

ARMS = ('control', '50', '60', '70', '75', '80', '84')
SEEDS, PANELS = (1465, 1466), (1467, 1469)
IMD_ARMS = ('control', '40', '50', '60', '70', '80', '84')
IMD_SEEDS, IMD_PANELS = (1470, 1471), (1472, 1473)
IMD_PROBES = (.30, .42)  # Per tone, in addition to the standard .15 and .20.
GENERATIONS = 12


def measurements(arm, *, imd=False):
    if imd:
        tests = measurements('50')
        return tests if arm == 'control' else replace(tests, imd_levels=(int(arm)/200,))
    if arm == 'control':
        return DEFAULT_TESTS
    return replace(DEFAULT_TESTS, thd=tuple((hz, int(arm)/100) for hz in PROFILE_HZ))


def optimize(task, *, imd=False):
    family, center, arm, seed = task
    return search((family, center, arm, seed, PEAK, GENERATIONS), measurements=measurements(arm, imd=imd))


def summarize(row, checks):
    labels = [str(hz) for hz in TONES] + [f'{hz}_at_{PEAK:g}' for hz in PROFILE_HZ]
    passed = [v[f'track_{k}'] for v in checks for k in labels]
    return dict(row, loads=len(checks), screen=sum(v['screen'] for v in checks),
                standard=sum(v['distortion_db'] <= 0 for v in checks),
                worst_excess_db=np.max([v['distortion_db'] for v in checks]),
                misses=len(passed)-sum(passed),
                worst_peak_db=np.max([v[f'peak_thd_{k}_db'] for v in checks for k in labels]))


def validate(pool, frozen, loads, *, imd=False):
    measure = partial(verify, imd_probes=IMD_PROBES) if imd else verify
    return replay(pool, frozen, loads, PEAK, (PEAK,), measure)


def run(root, workers, *, imd=False, gpu_workers=0):
    arms, seeds, panels = (IMD_ARMS, IMD_SEEDS, IMD_PANELS) if imd else (ARMS, SEEDS, PANELS)
    picks = winners()
    run_directory(root, 'imd-depth' if imd else 'single-depth', {
        'seeds': seeds, 'validation': panels, 'arms': arms, 'peak': PEAK, 'tones': TONES + PROFILE_HZ,
        'gpu_workers': gpu_workers, 'generations': GENERATIONS, 'designs': {f: x.tolist() for f, x in picks.items()}})
    jobs = [(f, x, arm, seed) for (f, x), seed, arm in product(picks.items(), seeds, arms)]
    with pool_for(workers, gpu_workers) as pool:
        batches = list(pool.map(partial(optimize, imd=imd), jobs))
        _csv(root/'search.csv', [r for batch in batches for r in batch])
        # Keep both seeds, rather than letting one lucky search decide an arm.
        frozen = [min((r for r in batch if r['feasible']), key=lambda r: r['cost']) for batch in batches]
        _csv(root/'frozen.csv', frozen)
        print(f'Frozen {len(frozen)} picks', flush=True)
    with pool_for(workers) as pool:
        report(root, pool, frozen, panels, imd=imd)


def report(root, pool, frozen, panels, *, imd):
    checks, summary = [], []
    for panel in panels:
        loads = tuple(holdout((4., 8.), seed=panel))
        for row, cases in validate(pool, frozen, loads, imd=imd):
            labels = {k: row[k] for k in ('arm', 'seed', 'budget', 'min_delay_ns', 'delay_s') if k in row}
            checks.extend(dict(v, panel=panel, **labels) for v in cases)
            stats = dict(summarize(row, cases), panel=panel)
            if imd:
                for k in ('standard_imd_db', 'standard_thd_db', 'imd_60_db', 'imd_84_db'):
                    stats[k] = np.max([v[k] for v in cases])
                    stats[k + '_misses'] = sum(not np.isfinite(v[k]) for v in cases)
            summary.append(stats)
    _csv(root/'validation.csv', checks)
    _csv(root/'summary.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    compute_args(parser)
    parser.add_argument('--imd', action='store_true', help='vary combined two-tone depth; hold THD at 50%')
    args = parser.parse_args()
    run(args.out, args.workers, imd=args.imd, gpu_workers=args.gpu_workers)
