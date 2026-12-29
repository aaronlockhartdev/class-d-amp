"""Paired objective ablation for the restricted voltage family."""
import argparse
from dataclasses import replace
from pathlib import Path

import moocore
import numpy as np

from socd._files import run_directory
from socd.opt import DEFAULT_OPTIONS, Objective
from socd.opt.benchmark import schedule
from socd.opt.search import Front, Search

from .convergence import study

ORDERS = (3, 6, 10)
SEEDS = range(229, 234)
POPULATION = 128
GENERATIONS = 16


def problems(order):
    base = study(order)
    _, gain = base.objectives
    # The fixed voltage family has unity DC feedback. The raw DC residual
    # would be scale-dependent for controllers with a free overall gain.
    return {
        'gain': replace(base, objectives=(gain,)),
        'estimate': base,
        'dc': replace(base, objectives=(Objective('peak_dc_nonlinearity', 0, .001), gain)),
        'ripple': replace(base, objectives=(Objective('gain_ripple_db', 0, 20), gain)),
    }


def shortlist(values, scales, count=8):
    """Use diverse front members; fill short fronts in descending gain order."""
    lo, hi = np.array(list(scales.values())).T
    f = (values-lo)/(hi-lo)
    ids = np.flatnonzero(moocore.is_nondominated(f))
    selected = Front(ids, f[ids]).shortlist(count)
    extra = f[:, -1].argsort(kind='stable')
    return np.r_[selected, extra[~np.isin(extra, selected)]][:count]


def search(job):
    order, seed, name, output, options = job
    path = output / f'{order}-{seed}-{name}.npz'
    if path.exists():
        return path.stem
    problem = problems(order)[name]
    common = study(order)
    engine = Search(problem, 'nsga2', population=POPULATION, seed=seed)
    rows = []
    for _ in range(GENERATIONS):
        points = engine.ask()
        ev = problem.evaluate(points, options=options)
        engine.tell(points, ev)
        rows.append(np.column_stack((points, *ev.objectives.values(),
                                     *(ev.diagnostics[k] for k in common.scales)))[ev.feasible])
    rows = np.vstack(rows)
    n = problem.space.dimension
    _, indices = np.unique(rows[:, :n], axis=0, return_index=True)
    rows = rows[np.sort(indices)]
    if len(rows) < 8:
        raise ValueError(f'{path.stem}: fewer than eight distinct feasible candidates')
    # Compare search objectives both with their own selector and with an
    # identical downstream gain/distortion selector across all four runs.
    own = shortlist(rows[:, n:-2], problem.scales)
    shared = shortlist(rows[:, -2:], common.scales)
    ids = np.union1d(own, shared)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, points=rows[ids, :n], own=np.isin(ids, own), shared=np.isin(ids, shared),
                 feasible=engine.passed, screen=rows[ids, -2:])
    tmp.replace(path)
    return path.stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', dest='output', required=True, type=Path)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run_directory(args.output, 'formulations', {'backend': args.backend, 'orders': ORDERS,
                                               'population': POPULATION, 'generations': GENERATIONS,
                                               'seeds': list(SEEDS)}, resume=args.resume)
    options = replace(DEFAULT_OPTIONS, backend=args.backend)
    jobs = [(order, seed, name, args.output, options)
            for seed in SEEDS for order in reversed(ORDERS) for name in problems(order)]
    for done in schedule(search, jobs, 4 if args.backend == 'cuda' else 1):
        print(done, flush=True)


if __name__ == '__main__':
    main()
