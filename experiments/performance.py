"""Replay actual convergence populations. Fail before timing a changed result."""
import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from socd.opt import DEFAULT_OPTIONS
from socd.opt.benchmark import _load
from socd.opt.verify import switching

from .convergence import study


def _check(actual, expected):
    np.testing.assert_array_equal(actual.feasible, expected.feasible)
    for group, columns in vars(expected).items():
        for key, values in columns.items():
            np.testing.assert_allclose(getattr(actual, group)[key], values, rtol=1e-7, atol=1e-8,
                                       err_msg=f"{group}/{key}")


def replay(path, problem, options, repeats, finalists):
    with np.load(path, allow_pickle=False) as data:
        x = data['points']
    expected, original = _load(path, x)
    _check(problem.evaluate(x, options=options), expected)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = problem.evaluate(x, options=options)
        times.append(perf_counter() - start)
    _check(result, expected)
    elapsed = median(times)
    print(f"{path.parent.name}/{path.stem} {len(x)} rows, {sum(result.feasible)} feasible: "
          f"{1e3*elapsed:.1f} ms ({len(x)/elapsed:.0f}/s), checkpoint {1e3*original:.1f} ms", flush=True)
    if finalists:
        ids = np.flatnonzero(expected.feasible)
        chosen = ids[np.argsort(expected.objectives['distortion_db'][ids])[:finalists]]
        if chosen.size:
            def verify(i):
                return switching(problem.space, x[i], problem.plants[0], problem.requirements,
                                 options, measurements=problem.measurements)

            verify(chosen[0])
            start = perf_counter()
            good = sum(verify(i)['status'] == 'ok' for i in chosen)
            print(f"  switching: {good}/{len(chosen)} on target in {perf_counter()-start:.2f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--order', type=int, nargs='+', default=[3, 6, 10])
    p.add_argument('--generation', type=int, nargs='+', default=[1, 64])
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--finalists', type=int, default=0)
    args = p.parse_args()
    if args.repeats < 1 or args.finalists < 0 or min(args.generation) < 1:
        p.error('need positive repeats and generations, nonnegative finalists')
    options = replace(DEFAULT_OPTIONS, backend=args.backend)
    for order in args.order:
        for generation in args.generation:
            path = args.directory / f'{order}-231-nsga2' / f'screen/{generation:06}.npz'
            replay(path, study(order), options, args.repeats, args.finalists)


if __name__ == '__main__':
    main()
