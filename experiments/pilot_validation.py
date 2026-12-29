"""Recheck every global-pilot Pareto row. Keep the 2-ohm stress results separate."""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import groupby
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from socd._files import run_directory
from socd.opt import Plant
from socd.opt.benchmark import _csv
from socd.opt.screen import DEFAULT_TESTS
from socd.opt.verify import switching

from .convergence import study
from .global_pilot import GENERATIONS, POPULATION, envelope
from .impedance import BAND
from .representations import space
from .speakers import SCREEN

OPTIONS = replace(SCREEN, frequency_points=500, harmonics=1000, cuda_workspace_mib=1024)

# Keep four hardware threads available for the independent characterization pool.
SWITCHING_WORKERS = min(28, max(1, (os.process_cpu_count() or 1) - 4))


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def finalists(root, searches=None, *, evaluations=POPULATION*GENERATIONS):
    if searches is None:
        searches = read(root/'searches.csv')
    for row in searches:
        name = '{order}-{family}-{seed}-{method}'.format(**row)
        n, family = int(row['order']), row['family']
        width = space(n, family).dimension
        front = read(root/name/'pareto.csv')
        if len(front) != int(row['front']) or int(row['evaluations']) != evaluations:
            raise ValueError(f'incomplete search: {name}')
        for i, item in enumerate(front):
            yield {'design': f'{name}-{i}', 'order': n, 'family': family, 'seed': row['seed'], 'method': row['method'],
                   'coordinates': json.dumps([float(item[f'x{k}']) for k in range(width)]),
                   'estimate_db': item['distortion_db'], 'screen_gain_db': item['audio_gain_db']}


def predictions(result):
    bw = DEFAULT_TESTS.bandwidth_hz
    thd = np.maximum.reduce([result.estimate_distortion(f, a, bandwidth_hz=bw).thd_db for f, a in DEFAULT_TESTS.thd])
    imd = np.maximum.reduce([result.estimate_imd(DEFAULT_TESTS.imd_tones, (a, a), bandwidth_hz=bw).imd_db
                             for a in DEFAULT_TESTS.imd_levels])
    return thd, imd


def scan(job, *, predict=False):
    group, index, plant, backend = job
    model = space(group[0]['order'], group[0]['family'])
    x = np.array([json.loads(r['coordinates']) for r in group])
    if hasattr(model, 'screen_batch'):
        loop, rejected = model.screen_batch(x, plant)
    else:
        loop, rejected = model.decode(x, plant), np.zeros(len(x), bool)
    result = loop.characterize(BAND.stability_duty_range, target_frequency_hz=BAND.target_frequency_hz,
                               duty_points=81, mode='screen', options=replace(OPTIONS, backend=backend),
                               include_branches=False)
    lo, hi = BAND.idle_frequency_range_hz
    checks = []
    for j, row in enumerate(group):
        idle = result.idle_frequency_hz[j]
        radius = result.max_spectral_radius[j]
        failed = []
        if rejected[j] or not result.full_duty_coverage[j] or not result.converged[j]:
            failed.append('unresolved')
        if not result.sweep.stable[j].all():
            failed.append('unstable' if radius >= 1 else 'unverified_stability')
        if np.isfinite(idle) and not lo <= idle <= hi:
            failed.append('idle')
        checks.append({'design': row['design'], 'plant': index, 'idle_hz': idle, 'radius': radius,
                       'gain_db': result.min_audio_loop_gain_db[j], 'failed': ';'.join(failed),
                       'status': 'rejected' if failed else 'safety', 'thd_db': np.nan, 'imd_db': np.nan,
                       'startup': '', 'clip_positive': '', 'clip_negative': ''})
    if predict:
        loaded = plant.load_ohm is not None
        if loaded:
            thd, imd = predictions(result)
        for j, check in enumerate(checks):
            check.update(pred_thd=thd[j] if loaded else np.nan, pred_imd=imd[j] if loaded else np.nan)
            if loaded and not check['failed']:
                check['status'] = 'unmeasured'
    return checks


def measure(task):
    row, plant = task
    result = switching(space(row['order'], row['family']), json.loads(row['coordinates']), plant, BAND, OPTIONS)
    return {k: result[k] for k in ('status', 'thd_db', 'imd_db', 'startup', 'clip_positive', 'clip_negative')}


def validate(root, backend, workers, *, resume=False):
    plants = read(root/'plants.csv')
    expected = [(role, p) for role, group in zip(('train', 'unseen', 'stress'), envelope(), strict=True)
                for p in group]
    if [(r['role'], Plant(**json.loads(r['plant']))) for r in plants] != expected:
        raise ValueError('plant list changed')
    rows = list(finalists(root))
    if len({r['design'] for r in rows}) != len(rows) or not rows:
        raise ValueError('missing or duplicate designs')
    out = root/'validation'
    run_directory(out, 'validation', {'backend': backend}, resume=resume)
    if (out/'finalists.csv').exists() and read(out/'finalists.csv') != [
            {k: str(v) for k, v in r.items()} for r in rows]:
        raise ValueError('finalists changed')
    _csv(out/'finalists.csv', rows)
    groups = [list(g) for _, g in groupby(sorted(rows, key=key), key)]
    print(len(rows), 'designs x', len(plants), 'plants', flush=True)
    start = perf_counter()
    ctx = get_context('spawn')
    with (ProcessPoolExecutor(min(workers, 4), mp_context=ctx) as scans,
          ProcessPoolExecutor(workers, mp_context=ctx) as measurements):
        pending = []
        for index, (role, plant) in enumerate(expected):
            path = out/f'{index:03}.csv'
            if path.exists():
                continue
            jobs = [(g, index, plant, backend) for g in groups]
            pending.append((path, role, plant, [scans.submit(scan, job) for job in jobs]))
        for path, role, plant, batches in pending:
            checks, tasks = [], []
            for group, batch in zip(groups, batches, strict=True):
                for row, check in zip(group, batch.result(), strict=True):
                    checks.append(check)
                    if not check['failed'] and plant.load_ohm is not None:
                        tasks.append((check, measurements.submit(measure, (row, plant))))
            for check, task in tasks:
                check.update(task.result())
            _csv(path, checks)
            print(path.stem, role, sum(c['status'] in ('ok', 'safety') for c in checks),
                  'passed', round(perf_counter()-start, 1), 's', flush=True)


def key(row):
    return row['order'], row['family']


def report(root):
    out = root/'validation'
    designs = read(out/'finalists.csv')
    groups = {r['design']: {} for r in designs}
    grid = read(root/'plants.csv')
    for i, plant in enumerate(grid):
        checks = read(out/f'{i:03}.csv')
        if (len(checks) != len(groups) or {c['design'] for c in checks} != groups.keys()
                or any(int(c['plant']) != i for c in checks)):
            raise ValueError(f'incomplete or duplicate results: plant {i}')
        loaded = json.loads(plant['plant'])['load_ohm'] is not None
        for c in checks:
            passed = c['status'] == ('ok' if loaded else 'safety')
            groups[c['design']][i] = (plant['role'], passed, c)

    summary = []
    for design in designs:
        records = groups[design['design']]
        failed = {role: sum(not passed for r, passed, _ in records.values() if r == role)
                  for role in ('train', 'unseen', 'stress')}
        passes = not (failed['train'] or failed['unseen'])
        row = {**design, **{f'{r}_failures': count for r, count in failed.items()}, 'qualified': passes}
        loaded = [c for role, ok, c in records.values() if role != 'stress' and ok and c['status'] == 'ok']
        for metric, reduce in [('thd_db', max), ('imd_db', max), ('gain_db', min)]:
            row[metric] = reduce(float(c[metric]) for c in loaded) if passes else np.nan
        row['excess_db'] = study(int(design['order'])).measurements.distortion(row['thd_db'], row['imd_db'])
        for scenario in ('startup', 'clip_positive', 'clip_negative'):
            row[scenario] = passes and all(c[scenario] == 'recovered' for c in loaded)
        summary.append(row)
    _csv(out/'summary.csv', summary)
    for order, subset in groupby(sorted(summary, key=lambda r: r['order']), lambda r: r['order']):
        rows = list(subset)
        passed = [r for r in rows if r['qualified']]
        print(f'Order {order}: {len(passed)}/{len(rows)} qualified,',
              sum(r['excess_db'] <= 0 for r in passed), 'meet both targets,',
              sum(not r['stress_failures'] for r in passed), 'also pass 2 ohms')
        if passed:
            print('Lowest worst-case excess:', min(passed, key=lambda r: r['excess_db']))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--workers', type=int, default=SWITCHING_WORKERS,
                        help='CPU switching processes (default: reserve four threads for scans, at most 28)')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    validate(args.directory, args.backend, args.workers, resume=args.resume)
    report(args.directory)
