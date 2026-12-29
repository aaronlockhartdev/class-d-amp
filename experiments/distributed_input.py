"""Compare reference taps on frozen controllers without adding poles or zeros."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from socd._files import run_directory
from socd.opt.benchmark import _csv
from socd.opt.screen import DEFAULT_TESTS

from .decomposition import OPTIONS, panel, trial, winners
from .input_synthesis import Input, fit, fixed, output, recovery
from .pilot_validation import OPTIONS as SCAN
from .pilot_validation import read
from .speakers import holdout


def basis(family, x, plant, hz):
    # Columns: voltage error, comparator, cascade midpoint, then modal state drives.
    eye = np.eye(Input(family, (1., 0.)).order+1)
    return np.column_stack([output(Input(family, w), x, plant, hz) for w in eye])


def routes(family, x):
    hz = np.r_[0., np.geomspace(20., 20e3, 65)]
    h = np.vstack([basis(family, x, p, hz) for p in panel()[:8]])
    error, _, middle = np.eye(h.shape[1])[:3]
    matrix = np.vstack((h.real, h.imag))
    target = np.r_[np.ones(len(h)), np.zeros(len(h))]
    residual = target-matrix[:, 0]

    def solve(columns, tolerance):
        # Expected squared error for independent zero-mean gain errors on the added taps.
        m = matrix[:, columns]
        penalty = np.diag(tolerance*np.linalg.norm(m, axis=0))
        v = error.copy()
        v[columns] = np.linalg.lstsq(np.vstack((m, penalty)), np.r_[residual, np.zeros(len(columns))], rcond=None)[0]
        return v

    single = min((solve([i], .01) for i in range(1, len(error))),
                 key=lambda v: np.linalg.norm(np.sum(matrix*v, axis=1)-target))
    # The midpoint is redundant once the direct term and every state drive are free.
    cols = [1, *range(3, len(error))]
    removed = len(Input(family, error).pair(x, panel()[0])[2])
    return {'error': error, 'middle': middle, 'mix': np.r_[fit(family, x), error[2:]], 'single': single,
            'all': solve(cols, 0.), 'robust': solve(cols, .01), 'correction': solve(cols[-removed:], 0.)}


def response(task):
    family, x, policies, i, plant = task
    hz = np.r_[0., np.geomspace(20., 20e3, 257)]
    matrix = basis(family, x, plant, hz)
    rows = []
    for name, w in policies.items():
        normal, bypass, _ = Input(family, w).pair(x, plant, capacitor=True)
        h = normal.response(hz, target_frequency_hz=500e3, options=SCAN)
        dc = bypass.response(0., target_frequency_hz=550e3, options=OPTIONS).real
        np.testing.assert_allclose(h, np.sum(matrix*w, axis=1), atol=1e-9, rtol=1e-9)
        # Keep primary reference calibration fixed; vary only additional gains.
        added = np.flatnonzero(w)[1:]
        corners = np.array(list(product((-.01, .01), repeat=len(added))))
        perturbed = h + np.einsum('fc,sc->sf', matrix[:, added]*w[added], corners)
        rows.append({'family': family, 'route': name, 'plant': i, 'extras': len(added),
                     'bypass_dc': dc, 'peak_db': np.max(abs(20*np.log10(abs(h)))), 'peak_complex': np.max(abs(h-1)),
                     'corner_db': np.max(abs(20*np.log10(abs(perturbed)))),
                     'corner_complex': np.max(abs(perturbed-1))})
    return rows


def diagnose(task):
    family, x, policies, i, plant = task
    # Cross the two routes and try an oracle precharge of just the disconnected states.
    circuits = {k: Input(family, policies[k]).pair(x, plant) for k in ('error', 'all')}
    starts = {k: max(amp.solve(0., options=OPTIONS).points, key=lambda p: p.frequency_hz)
              for k, (amp, _, _) in circuits.items()}
    rows = []
    for voltage in (.4, .7):
        targets = {k: amp.solve(voltage, options=OPTIONS) for k, (amp, _, _) in circuits.items()}
        driven = {k: max(pts.points, key=lambda p: p.frequency_hz) for k, pts in targets.items()}
        assert all(p.stable and p.frequency_hz > 200e3 for p in driven.values())
        offset = driven['all'].state.x - driven['error'].state.x
        for full, reduced, charge in [('error', 'all', False), ('all', 'error', False),
                                      ('all', 'all', True), ('all', 'error', True)]:
            normal, _, inactive = circuits[full]
            bypass = circuits[reduced][1]
            for level in (-2., 2.):
                result = trial(normal, bypass, inactive, targets[full], starts[full], 20,
                               'sync_charge2' if charge else 'sync_bleed', level, driven=driven[full],
                               preset=offset[-len(inactive):]/voltage)
                rows.append(dict(family=family, full=full, bypass=reduced, charge=charge, plant=i, **result))
    return rows


def summarize(root):
    datasets = [read(root/f'{name}.csv') for name in ('response', 'fixed', 'recovery')]
    summary = read(root/'weights.csv')
    for row in summary:
        gains, tests, clips = [[r for r in rows if (r['family'], r['route']) == (row['family'], row['route'])]
                               for rows in datasets]
        assert len(gains) == len(tests) == 32 and len(clips) == 192
        row['extras'] = gains[0]['extras']
        row['min_bypass_dc'] = min(float(r['bypass_dc']) for r in gains)
        row['max_bypass_dc'] = max(float(r['bypass_dc']) for r in gains)
        for key in ('peak_db', 'corner_db', 'peak_complex', 'corner_complex'):
            row[key] = max(float(r[key]) for r in gains)
        ok = [r for r in tests if r['tracking'] == 'True']
        row['tracked'] = len(ok)
        row['passed'] = sum(DEFAULT_TESTS.distortion(float(r['thd_db']), float(r['imd_db'])) <= 0 for r in ok)
        for key in ('thd_db', 'imd_db'):
            row[key] = max(float(r[key]) for r in ok) if len(ok) == 32 else ''
        row['short'] = sum(r['short'] == 'True' for r in clips)
        row['no_edge'] = sum(r['end'] == 'NO_EDGE' for r in clips)
        for key, idle in [('idle', True), ('nonzero', False)]:
            events = [r for r in clips if (float(r['return']) == 0) == idle]
            row[key+'_carrier'] = sum(r['carrier'] == 'True' for r in events)
            row[key+'_confirmed'] = sum(float(r['confirmed_s']) <= .002 for r in events)
    _csv(root/'summary.csv', summary)
    crosses = read(root/'diagnosis.csv')
    keys = ('family', 'full', 'bypass', 'charge')
    results = []
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in crosses):
        cases = [r for r in crosses if tuple(r[k] for k in keys) == key]
        assert len(cases) == 128
        results.append(dict(zip(keys, key, strict=True), carrier=sum(r['carrier'] == 'True' for r in cases),
                            confirmed=sum(float(r['confirmed_s']) <= .002 for r in cases)))
    _csv(root/'crosses.csv', results)


def run(root, workers):
    run_directory(root, 'distributed-input', {})
    plants = tuple(holdout((4., 8.), seed=1440))
    frozen = [(family, x, routes(family, x)) for family, x in winners().items()]
    _csv(root/'weights.csv', [{'family': f, 'route': name, 'weights': json.dumps(w.tolist())}
                              for f, _, policies in frozen for name, w in policies.items()])
    audits = [(f, x, policies, i, p) for f, x, policies in frozen for i, p in enumerate(plants)]
    jobs = [(f, x, k, w, i, p) for f, x, policies in frozen for k, w in policies.items()
            for i, p in enumerate(plants)]
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        _csv(root/'response.csv', [r for batch in pool.map(response, audits) for r in batch])
        _csv(root/'fixed.csv', list(pool.map(fixed, jobs)))
        _csv(root/'recovery.csv', [r for batch in pool.map(recovery, jobs) for r in batch])
        _csv(root/'diagnosis.csv', [r for batch in pool.map(diagnose, audits) for r in batch])
    summarize(root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', dest='directory', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.directory, args.workers)
