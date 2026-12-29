"""Retune nominal finalists on joint corners, then verify on the full frozen-design grid."""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from socd._files import output as artifact
from socd._files import run_directory
from socd.opt import Plant
from socd.opt.benchmark import _csv
from socd.opt.search import Search

from .convergence import study
from .frontier import front
from .representations import space
from .robustness import (
    DATA,
    assess,
    candidates,
    condition,
    identity,
    measure,
    stages,
    summarize,
)

# Three local searches per order, centered on archived nominal finalists.
PARENTS = {
    5: [('independent', 942, 1), ('independent', 943, 0), ('independent', 944, 4)],
    6: [('ideal', 944, 1), ('leaky', 944, 2), ('ideal', 945, 0)],
    7: [('ideal', 942, 3), ('leaky', 943, 4), ('independent', 941, 1)],
    8: [('ideal', 945, 1), ('leaky', 944, 1), ('independent', 945, 2)],
}
TRAIN = (Plant(), *(Plant(r, *corner) for r, corner in product(
    (2., 8.), ((27e-6, 646e-9, 142.5e-9), (33e-6, 714e-9, 157.5e-9)))))
HELD_OUT = tuple(plant for _, plants in stages() for plant in plants if plant not in TRAIN)
POPULATION, GENERATIONS = 32, 12


def tune(parent):
    n, family, seed, index = identity(parent)
    model = space(int(n), family)
    problem = replace(study(int(n)), space=model, plants=TRAIN)
    search = Search(problem, 'nsga2', population=POPULATION, seed=int(seed))
    center = np.array(json.loads(parent['coordinates']))
    # Give the lead pole extra travel to bring idle frequency back inside the band.
    radius = np.full(model.dimension, .06)
    radius[0] = .20
    lo, hi = np.maximum(0, center-radius), np.minimum(1, center+radius)
    for _ in range(GENERATIONS):
        x = search.ask()
        search.tell(x, problem.evaluate(lo + x*(hi-lo)))
    points = lo + search.front.shortlist(3)*(hi-lo)
    print(identity(parent), search.passed, 'feasible,', len(points), 'shortlisted', flush=True)
    return [{'order': n, 'family': family, 'seed': seed, 'candidate': str(i), 'parent': index,
             'coordinates': json.dumps(point.tolist(), separators=(',', ':'))}
            for i, point in enumerate(points)]


def verify(job):
    row, plants = job
    records = []
    for rec, task in assess([row], plants, 'cpu'):
        if task is not None:
            rec.update(measure(task))
        records.append(rec)
    return records


def replay(rows, checks):
    trained = summarize(rows, [r for r in checks if condition(r) in TRAIN], TRAIN, include_prior=False)
    final = summarize(trained, [r for r in checks if condition(r) not in TRAIN], HELD_OUT)
    return trained, final


def benchmark():
    """Recover the order-11 benchmark on exactly the same 45 plants."""
    key = ('11', 'ideal', '941', '4')
    nominal = next(r for r in candidates() if identity(r) == key)
    with gzip.open(DATA/'robustness.csv.gz', 'rt') as file:
        checks = [r for r in csv.DictReader(file) if identity(r) == key]
    reference, = summarize([nominal], checks, TRAIN[1:] + HELD_OUT)
    return reference


def plot(path, final):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    ax.axhline(0, color='.4', lw=1, ls='--')
    for n, color in zip(PARENTS, ('#99551a', '#317187', '#853d87', '#008262'), strict=True):
        group = [r for r in final if int(r['order']) == n]
        if group:
            ax.scatter([r['gain_db'] for r in group], [r['measured_db'] for r in group],
                       color=color, label=f'Order {n}', s=34)
    best = sorted(front(final), key=lambda r: r['gain_db'])
    ax.plot([r['gain_db'] for r in best], [r['measured_db'] for r in best], color='.25', lw=1)
    ref = benchmark()
    ax.scatter(ref['gain_db'], ref['measured_db'], marker='*', s=190, color='#222222', label='Frozen order 11')
    ax.set(title='Retuned controllers · 45 operating conditions',
           xlabel='Minimum audio loop gain (dB)  → better',
           ylabel='Worst simulated distortion above target (dB)  ·  lower is better')
    ax.grid(alpha=.15)
    ax.legend(fontsize=9)
    with artifact(path, force=True) as temp:
        fig.savefig(temp, dpi=160)
    plt.close(fig)


def run(root, pool):
    base = {identity(r): r for r in candidates()}
    parents = [base[tuple(map(str, (n, *key)))] for n, keys in PARENTS.items() for key in keys]
    rows = [r for batch in pool.map(tune, parents) for r in batch]
    _csv(root/'shortlist.csv', rows)
    return rows


def validate(root, rows, pool):
    checks = []
    active = rows
    for plants in (TRAIN, HELD_OUT):
        jobs = [(r, plants[j:j+3]) for r in active for j in range(0, len(plants), 3)]
        stage = []
        for i, batch in enumerate(pool.map(verify, jobs), 1):
            stage.extend(batch)
            if i % 20 == 0:
                print(i, '/', len(jobs), flush=True)
        checks.extend(stage)
        _csv(root/'checks.csv', checks)
        active = summarize(active, stage, plants, include_prior=plants is not TRAIN)
        print(len(active), 'passed', flush=True)
        if not active:
            break
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', dest='directory', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--plot', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--archived', action='store_true')
    mode.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    root = args.directory
    run_directory(root, 'robust-search', {'archived': args.archived}, resume=args.verify_only)
    if args.archived:
        with (DATA/'robust-shortlist.csv').open() as file:
            rows = list(csv.DictReader(file))
        with gzip.open(DATA/'robust-checks.csv.gz', 'rt') as file:
            checks = list(csv.DictReader(file))
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
            if args.verify_only:
                with (root/'shortlist.csv').open() as file:
                    rows = list(csv.DictReader(file))
            else:
                rows = run(root, pool)
            checks = validate(root, rows, pool)
    trained, final = replay(rows, checks)
    print(len(rows), 'screened finalists,', len(trained), 'passed training,', len(final), 'passed all 45')
    if final:
        _csv(root/'worst.csv', sorted(final, key=lambda r: r['measured_db']))
        best = front(final)
        for r in best + [benchmark()]:
            print(*identity(r), 'gain / THD / IMD (dB):', *(round(r[k], 2) for k in ('gain_db', 'thd_db', 'imd_db')))
        if args.plot:
            plot(root/'robust-front.png', final)


if __name__ == '__main__':
    main()
