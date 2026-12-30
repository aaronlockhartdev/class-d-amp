"""Matched full-domain controller and LC searches, without a parent design."""
import argparse
from concurrent.futures import as_completed
from dataclasses import replace
from itertools import product
from pathlib import Path

from socd._files import run_directory
from socd.opt import Plant
from socd.opt.benchmark import _csv

from .joint_filter import FILTER, PEAK, compute_args, pool_for, search
from .single_depth import measurements, report

LEVELS = {'A': (50, 40), 'B': (50, 60), 'C': (70, 40), 'D': (70, 60), 'E': (84, 84)}
FAMILIES = ('broad', 'current', 'ideal')
SEEDS, PANELS = (1476, 1477, 1478), (1479, 1480)
GENERATIONS = 48
LONG_SEEDS = SEEDS + (1482, 1483)
LONG_PANELS = (1484, 1485)
BUDGETS = (1536, 3072, 6144)


def optimize(family, seed, arm, *, extended=False, max_delay=True, min_delay_ns=None):
    thd, imd = LEVELS[arm]
    tests = replace(measurements(str(thd)), imd_levels=(imd/200,))
    generations = BUDGETS[-1]//32 if extended else GENERATIONS
    extra = (Plant(None, delay_s=157.5e-9),) if max_delay else ()
    return search((family, None, arm, seed, PEAK, generations), measurements=tests,
                  extra_plants=extra, min_delay_ns=min_delay_ns)


def checkpoint(rows, budget):
    eligible = (r for r in rows[:budget] if r['feasible'])
    return min(eligible, key=lambda r: r['cost'], default=None)


def run(root, workers, *, extended=False, max_delay=True, gpu_workers=0, min_delay_ns=None):
    seeds, panels = (LONG_SEEDS, LONG_PANELS) if extended else (SEEDS, PANELS)
    levels = {a: LEVELS[a] for a in ('A', 'E')} if extended else LEVELS
    budgets = BUDGETS if extended else (32*GENERATIONS,)
    run_directory(root, 'global-depth', {
        'seeds': seeds, 'validation': panels, 'levels': levels, 'peak': PEAK,
        'families': FAMILIES, 'filter': FILTER, 'population': 32, 'generations': budgets[-1]//32,
        'gpu_workers': gpu_workers, 'budgets': budgets, 'max_delay_open': max_delay, 'min_delay_ns': min_delay_ns})
    jobs = list(product(FAMILIES, seeds, levels))
    with pool_for(workers, gpu_workers) as pool:
        futures = {pool.submit(optimize, *job, extended=extended, max_delay=max_delay,
                               min_delay_ns=min_delay_ns): job for job in jobs}
        starts, best = {}, {}
        for future in as_completed(futures):
            family, seed, arm = job = futures[future]
            rows = future.result()
            assert len(rows) == budgets[-1]
            start = [(r['coordinates'], r['f0_hz'], r['z0_ohm'], r.get('delay_s')) for r in rows[:32]]
            assert start == starts.setdefault((family, seed), start)
            _csv(root/f'{family}-{seed}-{arm}.csv', rows)
            for budget in budgets:
                pick = checkpoint(rows, budget)
                if pick is not None:
                    best[job, budget] = dict(pick, budget=budget) if extended else pick
                print(*job, budget, 'best index:', pick['index'] if pick else None, flush=True)
        frozen = [best[key] for key in product(jobs, budgets) if key in best]
        if not frozen:
            raise RuntimeError('No feasible designs')
        _csv(root/'frozen.csv', frozen)
    with pool_for(workers) as pool:
        report(root, pool, frozen, panels, imd=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    compute_args(parser)
    parser.add_argument('--extended', action='store_true', help='compare A and E at three search budgets')
    parser.add_argument('--min-delay-ns', type=float, nargs='?', const=50.,
                        help='optimize nominal propagation delay from this floor (default with flag: 50 ns)')
    corners = parser.add_mutually_exclusive_group()
    corners.add_argument('--max-delay', action='store_true', help='legacy alias for --extended with maximum delay')
    corners.add_argument('--legacy-nominal-open', action='store_true',
                         help='replay the original nine-condition study without the 157.5 ns open circuit')
    args = parser.parse_args()
    run(args.out, args.workers, extended=args.extended or args.max_delay,
        max_delay=not args.legacy_nominal_open, gpu_workers=args.gpu_workers, min_delay_ns=args.min_delay_ns)
