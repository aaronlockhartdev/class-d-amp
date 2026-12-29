"""Corner-aware searches with configurable nominal loudspeaker ratings."""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from socd.opt import DEFAULT_OPTIONS, Plant, Requirements, Speaker, speaker_loads
from socd.opt.benchmark import _csv
from socd.opt.search import Search, scores
from socd.opt.verify import switching

from .convergence import study
from .representations import space
from .robust_search import benchmark
from .robustness import DATA, identity

# Stay above the lossless open-circuit LC pole. This is a wanted-mode study.
SCREEN = replace(DEFAULT_OPTIONS, frequency_range_hz=(60e3, 1e6), frequency_points=128, harmonics=350)
LIMITS = Requirements(characterization_duty_range=(.1, .9), max_spectral_radius=1.)


def envelope(ratings):
    train = speaker_loads(ratings)
    resistors = [p for p in train if not p.speaker and not p.parallel_rc and p.load_ohm is not None]
    ends = {min(p.load_ohm for p in resistors), max(p.load_ohm for p in resistors)}
    for r in sorted(ends):
        train += (Plant(r, 27e-6, 646e-9, 142.5e-9), Plant(r, 33e-6, 714e-9, 157.5e-9))
    extra = [p for p in speaker_loads(ratings, verification=True) if p not in train]
    # Opposite component directions on speaker curves not seen in training.
    for r in sorted(ends):
        driver = next(p for p in extra if p.load_ohm == r and p.speaker)
        extra.extend((replace(driver, inductance_h=27e-6, capacitance_f=714e-9, delay_s=157.5e-9),
                      replace(driver, inductance_h=33e-6, capacitance_f=646e-9, delay_s=142.5e-9)))
    return train, tuple(extra)


def holdout(ratings, *, seed=1423):
    """New driver curves and shunt corners, never used to generate constraints."""
    rng = np.random.default_rng(seed)
    for r in ratings:
        for i in range(16):
            l, c, d = rng.uniform([27e-6, 646e-9, 142.5e-9], [33e-6, 714e-9, 157.5e-9])
            if i < 12:
                le, f, q, dc, peak, loss = rng.uniform([.08e-3, 30, 1, .75, 3, 2], [.9e-3, 150, 6, .95, 8, 30])
                yield Plant(r, l, c, d, speaker=Speaker(le*r/4, f, q, dc, peak, loss*r))
            else:
                yield Plant(r, l, c, d, parallel_rc=(3*r, 1/(2*np.pi*3*r*rng.uniform(1e3, 20e3))))


def search(job, *, limits=LIMITS):
    row, train, challenges = job
    n, family, seed, _ = identity(row)
    problem = replace(study(int(n)), space=space(int(n), family), plants=train, requirements=limits)
    center = np.array(json.loads(row['coordinates']))
    radius = np.full(len(center), .06)
    radius[0] = .2
    lo, hi = np.maximum(0, center-radius), np.minimum(1, center+radius)
    result = {'order': n, 'family': family, 'seed': seed, 'parent': row['candidate']}
    for stage in range(2):
        algo = Search(problem.space, 'nsga2', population=16, seed=int(seed)+stage, scales=problem.scales)
        best = np.inf
        for _ in range(6):
            x = algo.ask()
            points = lo + x*(hi-lo)
            ev = problem.evaluate(points, options=SCREEN)
            algo.tell(x, ev)
            _, cost = scores(ev, list(problem.scales), problem.scales)
            if cost.min() < best:
                best, probe = cost.min(), points[cost.argmin()]
        result[f'passed{stage}'] = algo.passed
        front = lo + algo.front.shortlist(2)*(hi-lo)
        print(identity(row), stage, algo.passed, 'passed, min violation', round(best, 5), flush=True)
        if not stage:
            # Re-score the next population from scratch: never mix different constraint sets.
            trial = front if len(front) else [probe]
            violations = []
            for plant in challenges:
                check = replace(problem, plants=(plant,)).evaluate(trial, options=SCREEN)
                _, cv = scores(check, list(problem.scales), problem.scales)
                violations.append(cv.max())
            result['added'] = int(np.argmax(violations)) if max(violations) > 0 else -1
            if result['added'] >= 0:
                problem = replace(problem, plants=(*train, challenges[result['added']]))
            center = trial[0]
            lo, hi = np.maximum(lo, center-radius/2), np.minimum(hi, center+radius/2)
    return result, [dict(result, candidate=i, coordinates=json.dumps(p.tolist())) for i, p in enumerate(front)]


def verify(job, *, limits=LIMITS):
    row, index, plant = job
    n = int(row['order'])
    model = space(n, row['family'])
    point = json.loads(row['coordinates'])
    amp = model.amplifier(point, plant)
    options = replace(SCREEN, frequency_points=500, harmonics=1000)
    result = amp.characterize((.1, .9), target_frequency_hz=500e3, duty_points=81,
                              mode='screen', options=options, include_branches=False)
    idle = result.idle_frequency_hz
    failed = []
    if not result.full_duty_coverage or not result.converged:
        failed.append('unresolved')
    if not result.sweep.stable.all():
        failed.append('not_stable')
    if not limits.idle_frequency_range_hz[0] <= idle <= limits.idle_frequency_range_hz[1]:
        failed.append('idle')
    record = {k: row[k] for k in ('order', 'family', 'seed', 'candidate')}
    record.update(plant=index, idle_hz=idle, radius=result.max_spectral_radius,
                  gain_db=result.min_audio_loop_gain_db, failed=';'.join(failed),
                  status='rejected' if failed else 'safety', thd_db=np.nan, imd_db=np.nan,
                  startup='', clip_positive='', clip_negative='')
    if not failed and plant.load_ohm is not None:
        check = switching(model, point, plant, limits, options)
        for key in ('status', 'thd_db', 'imd_db', 'startup', 'clip_positive', 'clip_negative'):
            record[key] = check[key]
    return record


def summarize(rows, checks, plants):
    """Every operating point must pass. Never score a partial set of measurements."""
    groups = {identity(row): {} for row in rows}
    for check in checks:
        group = groups[identity(check)]
        index = int(check['plant'])
        if index in group:
            raise ValueError('duplicate plant')
        group[index] = check
    for key, group in groups.items():
        if group.keys() != set(range(len(plants))):
            raise ValueError('incomplete envelope')
        failed = [i for i, p in enumerate(plants)
                  if group[i]['status'] != ('safety' if p.load_ohm is None else 'ok')]
        summary = dict(zip(('order', 'family', 'seed', 'candidate'), key, strict=True))
        loaded = [r for r in group.values() if r['status'] == 'ok']
        summary.update(failed=';'.join(map(str, failed)), gain_db=np.nan, thd_db=np.nan, imd_db=np.nan)
        if not failed:
            summary.update(gain_db=min(float(r['gain_db']) for r in loaded),
                           thd_db=max(float(r['thd_db']) for r in loaded),
                           imd_db=max(float(r['imd_db']) for r in loaded))
        yield summary


def run(root, ratings, workers):
    train, extra = envelope(ratings)
    grid = train + extra
    blind = tuple(holdout(ratings))
    with (DATA/'robust-shortlist.csv').open() as f:
        parents = [r for r in csv.DictReader(f) if r['order'] in ('6', '8') and r['candidate'] == '0']
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        for phase in ('initial', 'refit'):
            plants = grid if phase == 'initial' else grid + blind
            probes = extra[::5]
            if phase == 'refit':
                # First-pass failures: mixed LC/delay with inductive loads, and the lowest RC corner.
                mixed = tuple(p for p in extra if p.speaker and p.delay_s != Plant().delay_s)
                train += (*mixed, next(p for p in extra if p.parallel_rc))
                probes = tuple(p for p in extra if p not in mixed)[::5]
            batches = list(pool.map(search, [(r, train, probes) for r in parents]))
            rows = [r for _, group in batches for r in group]
            _csv(root/f'{phase}-searches.csv', [summary for summary, _ in batches])
            if not rows:
                print(f'{phase}: no feasible designs')
                break
            _csv(root/f'{phase}-shortlist.csv', rows)
            if phase == 'initial':
                parents = [r for r in rows if r['candidate'] == 0]
                rows.append(benchmark())
            jobs = ((r, i, p) for r in rows for i, p in enumerate(plants))
            checks = list(pool.map(verify, jobs))
            _csv(root/f'{phase}-checks.csv', checks)
            report(root, phase, rows, checks, plants)


def report(root, phase, rows, checks, plants):
    _csv(root/f'{phase}-plants.csv', [{'index': i, 'plant': json.dumps(p.config())}
                                    for i, p in enumerate(plants)])
    results = list(summarize(rows, checks, plants))
    _csv(root/f'{phase}-worst.csv', results)
    for r in results:
        print(phase, identity(r), r['failed'] or (r['gain_db'], r['thd_db'], r['imd_db']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--ohms', type=float, nargs='+', help='target ratings (default: 2 4 8)')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--archived', action='store_true', help='replay the default study without simulation')
    args = parser.parse_args()
    if args.archived and args.ohms:
        parser.error('archived data uses 2, 4 and 8 ohms')
    root = args.directory
    if not args.archived:
        root.mkdir(parents=True)
        run(root, args.ohms or (2., 4., 8.), args.workers)
        return
    root.mkdir(exist_ok=True, parents=True)
    ratings = (2., 4., 8.)
    train, extra = envelope(ratings)
    with (DATA/'speaker-shortlist.csv').open() as f:
        rows = list(csv.DictReader(f))
    with gzip.open(DATA/'speaker-checks.csv.gz', 'rt') as f:
        checks = list(csv.DictReader(f))
    for phase in ('initial', 'refit'):
        designs = [r for r in rows if r['phase'] == phase]
        if phase == 'initial':
            designs.append(benchmark())
        plants = train + extra + (tuple(holdout(ratings)) if phase == 'refit' else ())
        report(root, phase, designs, [c for c in checks if c['phase'] == phase], plants)


if __name__ == '__main__':
    main()
