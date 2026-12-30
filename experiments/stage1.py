"""Full-domain architecture/order baseline before physical realization."""
import argparse
from concurrent.futures import as_completed
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

from socd._files import run_directory
from socd.opt import Architecture, Measurements, Plant, RealPole, Space
from socd.opt.benchmark import _csv

from . import joint_filter as joint
from .pilot_validation import read
from .representations import space

FAMILIES = ('constrained', 'independent', 'broad', 'ideal', 'leaky', 'current', 'coupled', 'hybrid')
ORDERS = tuple(range(4, 13))
SEEDS = (1490, 1491, 1492)
GENERATIONS = 48
FLOOR = 50.
TESTS = Measurements(thd=tuple(product(joint.PROFILE_HZ, (.5, joint.PEAK))), imd_levels=(.2, joint.PEAK/2))
EXTRA = (Plant(None, delay_s=157.5e-9), Plant(4., delay_s=157.5e-9))


def model(order, family):
    if family == 'constrained':
        return Space(order, reference='error')
    base = space(order, 'current' if family == 'hybrid' else family)
    voltage, *others = base.paths
    if family == 'hybrid':
        # Spend one existing real voltage pole on integration, not an extra state.
        poles = list(voltage.poles)
        i = max(i for i, p in enumerate(poles) if isinstance(p, RealPole))
        poles[i] = RealPole(0)
        voltage = replace(voltage, poles=poles)
    return Architecture.from_paths(replace(voltage, reference='error'), *others, links=base.links)


def optimize(order, family, seed):
    return joint.search((family, None, 'combined', seed, joint.PEAK, GENERATIONS),
                        model=model(order, family), measurements=TESTS, extra_plants=EXTRA, min_delay_ns=FLOOR)


def summarize(rows, order):
    if len(rows) != 32*GENERATIONS:
        raise ValueError('incomplete population history')
    feasible = [r for r in rows if str(r['feasible']) == 'True']
    best = min(feasible or rows, key=lambda r: float(r['cost']))
    return dict(best, order=order, feasible_rows=len(feasible),
                **{f'cost_{n}': min(float(r['cost']) for r in rows[:n]) for n in (384, 768, 1152, 1536)})


def run(root, workers, gpu_workers, resume):
    run_directory(root, 'stage1', {
        'families': FAMILIES, 'orders': ORDERS, 'seeds': SEEDS, 'generations': GENERATIONS,
        'tests': asdict(TESTS), 'plants': [p.config() for p in joint.envelope()[0]+EXTRA],
        'min_delay_ns': FLOOR, 'filter': joint.FILTER, 'cuda': bool(gpu_workers), 'reference': 'error',
    }, resume=resume)
    jobs = {(n, f, seed): root/f'{n}-{f}-{seed}.csv' for seed, n, f in product(SEEDS, ORDERS, FAMILIES)}
    picks = {}
    with joint.pool_for(workers, gpu_workers) as pool:
        futures = {}
        for job, path in jobs.items():
            if path.exists():
                picks[job] = summarize(read(path), job[0])
            else:
                futures[pool.submit(optimize, *job)] = job
        for future in as_completed(futures):
            job = futures[future]
            rows = future.result()
            picks[job] = summarize(rows, job[0])
            _csv(jobs[job], rows)
            print(f'{len(picks)}/{len(jobs)}', *job, picks[job]['feasible_rows'], picks[job]['cost'], flush=True)
    _csv(root/'summary.csv', [picks[j] for j in jobs])
    _csv(root/'frozen.csv', [picks[j] for j in jobs if picks[j]['feasible_rows']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    joint.compute_args(parser)
    args = parser.parse_args()
    run(args.out, args.workers, args.gpu_workers, args.resume)
