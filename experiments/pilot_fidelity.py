"""Compare held-out slew estimates and shorter speaker windows to frozen pilot checks."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import groupby
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from socd.opt import Measurements, Plant
from socd.opt.benchmark import _csv, schedule

from .impedance import BAND
from .pilot_validation import OPTIONS, SWITCHING_WORKERS, finalists, key, read
from .representations import space
from .speakers import SCREEN

TESTS = Measurements()


def estimates(job):
    rows, plant, backend = job
    model = space(*key(rows[0]))
    x = np.array([json.loads(r['coordinates']) for r in rows])
    if hasattr(model, 'screen_batch'):
        loop, _ = model.screen_batch(x, plant)
    else:
        loop = model.decode(x, plant)
    result = loop.characterize(BAND.stability_duty_range, target_frequency_hz=BAND.target_frequency_hz,
                               mode='screen', options=replace(SCREEN, backend=backend, stability=False),
                               include_branches=False)
    bw = TESTS.bandwidth_hz
    thd = np.maximum.reduce([result.estimate_distortion(f, a, bandwidth_hz=bw).thd_db for f, a in TESTS.thd])
    imd = np.maximum.reduce([result.estimate_imd(TESTS.imd_tones, (a, a), bandwidth_hz=bw).imd_db
                             for a in TESTS.imd_levels])
    return [(r['design'], t, m) for r, t, m in zip(rows, thd, imd, strict=True)]


def windows(job):
    row, plant, check = job
    amp = space(*key(row)).amplifier(json.loads(row['coordinates']), plant)
    idle = amp.at_idle(target_frequency_hz=BAND.target_frequency_hz, options=replace(OPTIONS, harmonics=1500))
    gain = abs(idle.response([f for f, _ in TESTS.thd] + list(TESTS.imd_tones)))
    data = {'design': row['design'], 'plant': check['plant']}
    for cycles in (16, 8, 4, None):
        opts = {'cycles': cycles, 'bandwidth_hz': TESTS.bandwidth_hz}
        start = perf_counter()
        thd = [idle.distortion(f, a/gain[i], **opts).thd_db for i, (f, a) in enumerate(TESTS.thd)]
        elapsed = perf_counter()-start
        imd = [idle.imd(TESTS.imd_tones, a/gain[-2:], **opts).imd_db for a in TESTS.imd_levels]
        data[f'thd_{cycles}'] = max(thd)
        data[f'imd_{cycles}'] = max(imd)
        data[f'thd_s_{cycles}'] = elapsed
        data[f'imd_s_{cycles}'] = perf_counter()-start-elapsed
    np.testing.assert_allclose([data['thd_16'], data['imd_16']],
                               [float(check['thd_db']), float(check['imd_db'])], atol=1e-5, rtol=0)
    return data


def run(root, backend, workers):
    out = root/'validation'
    designs = list(finalists(root))
    groups = [list(g) for _, g in groupby(sorted(designs, key=key), key)]
    cases, samples = [], []
    for i, entry in enumerate(read(root/'plants.csv')):
        if entry['role'] == 'stress':
            continue
        plant = Plant(**json.loads(entry['plant']))
        if plant.load_ohm is None:
            continue
        checks = {r['design']: r for r in read(out/f'{i:03}.csv')}
        cases.append((plant, checks))
        if plant.speaker:
            for d in designs:
                c = checks[d['design']]
                if c['status'] == 'ok':
                    samples.append((d, plant, c))
    # Include the hardest-to-measure cases as well as a random sample.
    rng = np.random.default_rng(941)
    selected = sorted(samples, key=lambda s: float(s[2]['thd_db']))[:48]
    selected.extend(samples[i] for i in rng.choice(len(samples), 192, replace=False))
    selected = list({(d['design'], r['plant']): (d, p, r) for d, p, r in selected}.values())
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        measurements = [pool.submit(windows, job) for job in selected]
        jobs = [(g, p, backend) for p, _ in cases for g in groups]
        results = []
        for i, batch in enumerate(schedule(estimates, jobs, 4 if backend == 'cuda' else 1)):
            plant, checks = cases[i//len(groups)]
            for name, t, m in batch:
                results.append(dict(checks[name], speaker=plant.speaker is not None, pred_thd=t, pred_imd=m))
        _csv(out/'estimates.csv', results)
        print(len(results), 'pairs', flush=True)
        _csv(out/'windows.csv', [f.result() for f in measurements])
        print(len(selected), 'window comparisons', flush=True)


def shortlist(group, count):
    """Nominal plus the worst predicted loads for each metric. Never skip unknowns."""
    picked = {'0'}
    for metric in ('pred_thd', 'pred_imd'):
        known = []
        for row in group:
            if np.isfinite(float(row[metric])):
                known.append(row)
            else:
                picked.add(row['plant'])
        worst = sorted(known, key=lambda r: float(r[metric]), reverse=True)[:count]
        picked.update(r['plant'] for r in worst)
    return [r for r in group if r['plant'] in picked]


def score(rows, *, predicted=False):
    thd, imd = ('pred_thd', 'pred_imd') if predicted else ('thd_db', 'imd_db')
    return TESTS.distortion(np.array([float(r[thd]) for r in rows]), np.array([float(r[imd]) for r in rows]))


def report(root):
    out = root/'validation'
    checks = read(out/'estimates.csv')
    # Only designs passing the independent stability and idle checks enter this replay.
    by_design = {}
    for r in checks:
        by_design.setdefault(r['design'], []).append(r)
    expected = {str(i) for i, p in enumerate(read(root/'plants.csv'))
                if p['role'] != 'stress' and json.loads(p['plant'])['load_ohm'] is not None}
    summary = read(out/'summary.csv')
    open_failures = {r['design'] for i, p in enumerate(read(root/'plants.csv'))
                     if p['role'] != 'stress' and json.loads(p['plant'])['load_ohm'] is None
                     for r in read(out/f'{i:03}.csv') if r['status'] != 'safety'}
    if set(by_design) != {d['design'] for d in summary} or any(
        len(g) != len(expected) or {r['plant'] for r in g} != expected for g in by_design.values()
    ):
        raise ValueError('incomplete or duplicate design/plant records')
    for speaker in ('True', 'False'):
        ok = [r for r in checks if r['speaker'] == speaker and r['status'] == 'ok']
        measured, pred = score(ok), score(ok, predicted=True)
        finite = np.isfinite(pred)
        print('speaker', speaker, 'paired', finite.sum(), '/', len(ok), 'abs dB p50/p95/max',
              np.percentile(abs(measured[finite]-pred[finite]), [50, 95, 100]),
              'pass changes', np.count_nonzero(finite & ((measured <= 0) != (pred <= 0))))
    for count in (1, 2, 4):
        tested, missed, losses = 0, 0, []
        for d in summary:
            group = by_design[d['design']]
            if d['design'] in open_failures or any(r['failed'] for r in group):
                continue
            chosen = shortlist(group, count)
            tested += len(chosen)
            if any(r['status'] != 'ok' for r in chosen):
                continue
            if d['qualified'] != 'True':
                missed += 1
                continue
            losses.append(float(d['excess_db'])-max(score(chosen)))
        print(count, 'per metric:', tested, 'switching checks,', missed, 'false qualifications,',
              len(losses), 'verified designs, max missed dB', max(losses, default=np.nan))
    sample = read(out/'windows.csv')
    for metric in ('thd', 'imd'):
        for cycles in (None, 4, 8, 16):
            errors = [abs(float(r[f'{metric}_{cycles}'])-float(r[f'{metric}_16'])) for r in sample]
            seconds = [float(r[f'{metric}_s_{cycles}']) for r in sample]
            print(metric, cycles, 'mean seconds', np.mean(seconds), 'abs dB p95/max', np.percentile(errors, [95, 100]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--workers', type=int, default=SWITCHING_WORKERS)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if not args.report_only:
        run(args.directory, args.backend, args.workers)
    report(args.directory)
