"""Global 4–8 Ω pilot. Search on nine conditions; reserve new loads for verification."""
import argparse
import csv
import json
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path
from time import perf_counter

from socd._files import run_directory
from socd.opt import Plant
from socd.opt.benchmark import _csv, optimize, schedule, worker_count

from .convergence import study
from .frontier import FAMILIES
from .impedance import BAND, conditions, subset
from .representations import space
from .speakers import SCREEN, holdout

POPULATION, GENERATIONS = 64, 8
JOBS = tuple(product((951, 952), FAMILIES, (6, 8, 10), ('nsga2', 'moead')))


def envelope():
    fit, _, grid = conditions()
    # For each rating: resistor, driver, crossover shunt and a joint LC/delay corner.
    block = len(fit) // 3
    train = tuple(fit[i] for i in (0, 1, 3, 5, block, block+2, block+4, block+6)) + (Plant(None),)
    unseen = tuple(p for p in subset(grid, 2) if p not in train) + tuple(holdout((4., 8.), seed=1426))
    stress = tuple(p for p in grid if p.load_ohm == 2.)
    assert len(set(train + unseen + stress)) == len(train + unseen + stress)
    assert {p.load_ohm for p in train + unseen} == {4., 8., None}
    return train, unseen, stress


def prepare(root, backend, resume, *, population=POPULATION, generations=GENERATIONS):
    run_directory(root, 'global-pilot', {'backend': backend, 'population': population,
                                         'generations': generations}, resume=resume)
    train, unseen, stress = envelope()
    plants = [{'role': role, 'plant': json.dumps(p.config())}
              for role, group in zip(('train', 'unseen', 'stress'), (train, unseen, stress), strict=True)
              for p in group]
    path = root/'plants.csv'
    if path.exists():
        with path.open() as file:
            if list(csv.DictReader(file)) != plants:
                raise ValueError('plant list changed')
    else:
        _csv(path, plants)
    options = replace(SCREEN, backend=backend, cuda_workspace_mib=512)

    return partial(_search, root=root, train=train, options=options, resume=resume,
                   population=population, generations=generations)


def _search(job, *, root, train, options, resume, population, generations):
    seed, family, order, method = job
    model = space(order, family)
    problem = replace(study(order), space=model, plants=train, requirements=BAND)
    directory = root / f'{order}-{family}-{seed}-{method}'
    result = optimize(directory, problem, method, population=population, generations=generations,
                      seed=seed, options=options, resume=resume)
    return dict(result, family=family)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', dest='directory', required=True, type=Path)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    workers = worker_count(parser, args)
    root = args.directory
    run = prepare(root, args.backend, args.resume)
    jobs = JOBS
    start = perf_counter()
    results = []
    for row in schedule(run, jobs, workers):
        results.append(row)
        _csv(root/'searches.csv', results)
        print(f'{len(results)}/{len(jobs)} {perf_counter()-start:.1f}s', row, flush=True)
    assert sum(r['evaluations'] for r in results) == len(jobs)*POPULATION*GENERATIONS


if __name__ == '__main__':
    main()
