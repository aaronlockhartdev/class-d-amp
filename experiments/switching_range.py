"""Paired idle-frequency searches with the previous crossover failures in training."""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from socd._files import run_directory
from socd.opt.benchmark import _csv

from .robustness import DATA, identity
from .speakers import LIMITS, envelope, holdout, search, summarize, verify

BANDS = {
    'original': LIMITS,
    'ceiling': replace(LIMITS, idle_frequency_range_hz=(400e3, 625e3), target_frequency_hz=500e3),
    'wide': replace(LIMITS, idle_frequency_range_hz=(350e3, 650e3)),
}


def conditions(ratings):
    train, extra = envelope(ratings)
    previous = tuple(holdout(ratings))
    mixed = tuple(p for p in extra if p.speaker and p.delay_s != train[0].delay_s)
    crossover = tuple(p for p in previous if p.parallel_rc and p.load_ohm == min(ratings))
    fit = train + mixed + (next(p for p in extra if p.parallel_rc),) + crossover
    probes = tuple(p for p in extra if p not in mixed)[::5]
    probes = tuple(p for p in probes if p not in fit)
    fresh = tuple(holdout(ratings, seed=1424))
    return fit, probes, train + extra + previous + fresh, fresh


def run(root, ratings, workers):
    fit, probes, grid, fresh = conditions(ratings)
    with (DATA/'speaker-shortlist.csv').open() as f:
        saved = list(csv.DictReader(f))
    parents = [r for r in saved if r['phase'] == 'initial' and r['candidate'] == '0']
    _csv(root/'plants.csv', [{'index': i, 'plant': json.dumps(p.config()), 'training': p in fit,
                              'probe': p in probes, 'fresh': p in fresh}
                             for i, p in enumerate(grid)])
    rows = [dict(r, phase='frozen') for r in saved if r['phase'] == 'refit']
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        jobs = [(name, pool.submit(search, (r, fit, probes), limits=limits))
                for r in parents for name, limits in BANDS.items()]
        searches = []
        for name, job in jobs:
            info, picks = job.result()
            searches.append(dict(info, phase=name))
            rows.extend(dict(r, phase=name) for r in picks)
        _csv(root/'searches.csv', searches)
        _csv(root/'shortlist.csv', rows)
        print(len(rows), 'designs x', len(grid), 'conditions', flush=True)
        # Verify everyone against the wider envelope so all limits can be scored post hoc.
        tasks = ((r, i, p) for r in rows for i, p in enumerate(grid))
        checks = list(pool.map(partial(verify, limits=BANDS['wide']), tasks, chunksize=3))
        for row, check in zip((r for r in rows for _ in grid), checks, strict=True):
            check['phase'] = row['phase']
        _csv(root/'checks.csv', checks)
    return rows, checks


def results(rows, checks, grid):
    """Reapply narrower idle limits without refitting or discarding any failed corner."""
    groups = {(r['phase'], identity(r)): [] for r in rows}
    for check in checks:
        groups[check['phase'], identity(check)].append(check)
    for row in rows:
        phase = row['phase']
        group = groups[phase, identity(row)]
        summary, = summarize([row], group, grid)
        idle = [float(r['idle_hz']) for r in group]
        low, high = min(idle), max(idle)
        summary.update(phase=phase, low_hz=low, high_hz=high,
                       startup_timeouts=sum(r['startup'] == 'timeout' for r in group),
                       meets_targets=summary['thd_db'] <= -110 and summary['imd_db'] <= -115)
        for name, limits in BANDS.items():
            lo, hi = limits.idle_frequency_range_hz
            summary[f'passes_{name}'] = not summary['failed'] and lo <= low and high <= hi
        yield summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', dest='directory', required=True, type=Path)
    parser.add_argument('--ohms', type=float, nargs='+')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--archived', action='store_true', help='replay the saved 2/4/8 ohm comparison')
    args = parser.parse_args()
    if args.archived and args.ohms:
        parser.error('archived data uses 2, 4 and 8 ohms')
    ratings = args.ohms or (2., 4., 8.)
    root = args.directory
    run_directory(root, 'switching-range', {'archived': args.archived, 'ohms': ratings})
    if args.archived:
        with (DATA/'range-shortlist.csv').open() as f:
            rows = list(csv.DictReader(f))
        with gzip.open(DATA/'range-checks.csv.gz', 'rt') as f:
            checks = list(csv.DictReader(f))
    else:
        rows, checks = run(root, ratings, args.workers)
    report = list(results(rows, checks, conditions(ratings)[2]))
    _csv(root/'worst.csv', report)
    for phase in ('frozen', *BANDS):
        picks = [r for r in report if r['phase'] == phase]
        if not picks:
            print(f'{phase}: no finalists')
            continue
        for band in BANDS:
            passed = [r for r in picks if r[f'passes_{band}']]
            print(f"{phase} under {band}: {len(passed)}/{len(picks)} passed, "
                  f"{sum(r['meets_targets'] for r in passed)} also met both distortion targets")


if __name__ == '__main__':
    main()
