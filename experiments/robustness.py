"""Frozen-controller robustness checks on the verified nominal order frontier."""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import cache
from itertools import groupby, product
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from socd._files import run_directory
from socd.opt import DEFAULT_OPTIONS, Plant
from socd.opt.benchmark import _csv
from socd.opt.verify import switching

from .convergence import study
from .frontier import DATA
from .representations import space

KEY = ('order', 'family', 'seed', 'candidate')
OPTIONS = replace(DEFAULT_OPTIONS, harmonics=1500, cuda_workspace_mib=2048)
LOADS = (2., 4., 8.)


@cache
def references():
    with (DATA / 'frontier-references.csv').open() as file:
        return list(csv.DictReader(file))


def beats_references(row):
    return all(float(row['thd_db']) < float(ref['thd_db']) and float(row['imd_db']) < float(ref['imd_db'])
               and float(row['gain_db']) > float(ref['gain_db']) for ref in references())


def candidates():
    with gzip.open(DATA / 'frontier.csv.gz', 'rt') as file:
        return [r for r in csv.DictReader(file) if r['status'] == 'ok' and beats_references(r)]


def identity(row):
    return tuple(row[k] for k in KEY)


def condition(row):
    return Plant(**{k: float(row[k]) for k in Plant().config()})


def stages():
    lc = [Plant(r, l, c) for r, l, c in product(LOADS, (27e-6, 33e-6), (646e-9, 714e-9))]
    nominal = [Plant(r) for r in LOADS]
    yield 'load', [p for p in nominal if p != Plant()]
    yield 'filter', lc
    yield 'delay', [replace(p, delay_s=d) for p, d in product(nominal + lc, (142.5e-9, 157.5e-9))]


def measure(task):
    row, point, plant = task
    n = int(row['order'])
    problem = study(n)
    record = switching(space(n, row['family']), point, plant, problem.requirements, OPTIONS,
                       measurements=problem.measurements)
    return {k: record[k] for k in ('status', 'thd_db', 'imd_db', 'startup', 'clip_positive', 'clip_negative')}


def assess(rows, plants, backend):
    """Yield each adaptive result and its optional switching task."""
    options = replace(OPTIONS, backend=backend)
    for (order, family), members in groupby(sorted(rows, key=identity), lambda r: identity(r)[:2]):
        group = list(members)
        model = space(int(order), family)
        points = [json.loads(r['coordinates']) for r in group]
        for plant in plants:
            problem = replace(study(int(order)), space=model, plants=(plant,))
            result = problem.evaluate(points, mode='adaptive', options=options)
            diag = result.diagnostics
            for i, row in enumerate(group):
                failed = ';'.join(k for k, values in result.constraints.items() if not values[i] <= 0)
                rec = {**{k: row[k] for k in KEY}, **plant.config(), 'failed': failed,
                       'idle_hz': diag['idle_hz'][i], 'radius': diag['normal_max_radius'][i],
                       'stable_depth': diag['stable_modulation'][i], 'gain_db': diag['audio_gain_db'][i],
                       'estimate_db': diag['distortion_db'][i], 'status': 'rejected',
                       'thd_db': np.nan, 'imd_db': np.nan, 'startup': '', 'clip_positive': '', 'clip_negative': ''}
                yield rec, (row, points[i], plant) if result.feasible[i] else None


def check(rows, plants, backend, pool):
    checks, tasks = [], []
    for rec, task in assess(rows, plants, backend):
        checks.append(rec)
        if task is not None:
            tasks.append((rec, pool.submit(measure, task)))
    print(len(checks), 'corners,', len(tasks), 'switching checks', flush=True)
    for rec, task in tasks:
        rec.update(task.result())
    return checks


def summarize(rows, checks, plants, *, include_prior=True):
    """Accumulate worst cases, including nominal. No partial or duplicate grids."""
    by_design = {identity(r): [r] for r in rows}
    for r in checks:
        by_design[identity(r)].append(r)
    passed = []
    for group in by_design.values():
        prior, *corners = group
        observed = {condition(r) for r in corners}
        if observed != set(plants) or len(corners) != len(plants):
            raise ValueError(f'incomplete or duplicate corners: {identity(prior)}')
        if any(r['status'] != 'ok' for r in corners):
            continue
        worst = dict(prior, status='ok')
        if not include_prior:
            group = corners
        for field in ('thd_db', 'imd_db', 'radius', 'gain_db', 'stable_depth'):
            reduce = min if field in ('gain_db', 'stable_depth') else max
            worst[field] = reduce(float(r[field]) for r in group)
        worst['measured_db'] = study(int(prior['order'])).measurements.distortion(worst['thd_db'], worst['imd_db'])
        for scenario in ('startup', 'clip_positive', 'clip_negative'):
            worst[scenario] = 'recovered' if all(r[scenario] == 'recovered' for r in group) else 'failed'
        passed.append(worst)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', dest='directory', required=True, type=Path)
    parser.add_argument('--backend', default='cpu', choices=('cpu', 'cuda'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--archived', action='store_true', help='report from the saved measurements only')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    rows = candidates()
    run_directory(args.directory, 'robustness', {
        'backend': args.backend, 'archived': args.archived, 'options': asdict(OPTIONS),
        'candidates': [(identity(r), r['coordinates']) for r in rows],
        'stages': {stage: [p.config() for p in plants] for stage, plants in stages()},
    }, resume=args.resume)
    archive = {}
    if args.archived:
        with gzip.open(DATA / 'robustness.csv.gz', 'rt') as file:
            for r in csv.DictReader(file):
                archive.setdefault(r.pop('stage'), []).append(r)
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        for stage, plants in stages():
            path = args.directory / f'{stage}.csv'
            if args.archived:
                checks = archive[stage]
            elif path.exists():
                with path.open() as file:
                    checks = list(csv.DictReader(file))
            else:
                checks = check(rows, plants, args.backend, pool)
                _csv(path, checks)
            rows = summarize(rows, checks, plants)
            print(stage, len(rows), 'survived,', sum(beats_references(r) for r in rows), 'ahead of references,',
                  sum(r['measured_db'] <= 0 for r in rows), 'meet targets', flush=True)
            if not rows:
                break
            fields = (*KEY, 'gain_db', 'thd_db', 'imd_db', 'measured_db', 'radius', 'stable_depth',
                      'startup', 'clip_positive', 'clip_negative')
            _csv(args.directory / f'{stage}-worst.csv', [{k: r[k] for k in fields} for r in rows])


if __name__ == '__main__':
    main()
