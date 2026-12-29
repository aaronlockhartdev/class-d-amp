"""Replay four independent pilot populations separately or in larger CUDA batches."""
import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from socd.opt import Resources
from socd.opt.benchmark import _load

from .convergence import study
from .global_pilot import GENERATIONS, JOBS, envelope
from .impedance import BAND
from .performance import _check
from .representations import space
from .speakers import SCREEN


def combined(results):
    return replace(results[0], **{
        group: {key: np.concatenate([getattr(row, group)[key] for row in results]) for key in columns}
        for group, columns in vars(results[0]).items()
    })


def evaluate(task):
    problem, points = task
    return problem.evaluate(points, options=replace(SCREEN, backend='cuda'))


def replay(args, pool, kind):
    train, _, _ = envelope()
    for family in args.family:
        problem = replace(study(args.order), space=space(args.order, family), plants=train, requirements=BAND)
        populations, expected = [], []
        for seed, name, order, method in JOBS:
            if (name, order) != (family, args.order):
                continue
            path = args.directory/f'{order}-{name}-{seed}-{method}'/f'screen/{args.generation:06d}.npz'
            with np.load(path, allow_pickle=False) as data:
                x = data['points']
            populations.append(x)
            expected.append(_load(path, x)[0])
        points = np.concatenate(populations)
        reference = combined(expected)
        for batches in (4, 2, 1) if kind == 'threads' else (4,):
            tasks = [(problem, x) for x in np.split(points, batches)]
            times = []
            for _ in range(args.repeats + 1):
                start = perf_counter()
                results = list(pool.map(evaluate, tasks))
                times.append(perf_counter()-start)
                _check(combined(results), reference)
            seconds = median(times[1:])
            print(f'{family},{kind},{batches},{len(points)//batches},'
                  f'{seconds:.3f},{len(points)/seconds:.2f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--order', type=int, choices=(6, 8, 10), default=8)
    parser.add_argument('--generation', type=int, choices=range(1, GENERATIONS+1), default=GENERATIONS)
    parser.add_argument('--family', nargs='+', choices=sorted({job[1] for job in JOBS}),
                        default=['broad', 'ideal', 'leaky', 'current'])
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('need positive repeats')
    print('family,pool,workers,batch,seconds,rows_per_s', flush=True)
    resources = Resources(4, 4)
    for kind in ('processes', 'threads'):
        with resources._analysis_pool(kind == 'processes') as pool:
            replay(args, pool, kind)


if __name__ == '__main__':
    main()
