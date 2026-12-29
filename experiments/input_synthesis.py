"""Freeze a duty-optimized feedback loop before fitting the reference injection."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from socd.opt import Architecture
from socd.opt.benchmark import _csv
from socd.opt.screen import DEFAULT_TESTS
from socd.opt.verify import switching

from .decomposition import FINAL, OPTIONS, architecture, circuits, panel, trial, winners
from .local_refinement import problem
from .pilot_validation import BAND, read, scan
from .pilot_validation import OPTIONS as SCAN
from .speakers import SCREEN, holdout


def route(model, reference):
    return Architecture.from_paths(replace(model.paths[0], reference=reference), *model.paths[1:])


def feedback(task):
    family, parent = task
    model = architecture(family)
    study = problem({'order': model.order, 'family': family}, promote=True)
    draws = qmc.Sobol(len(parent), seed=1001).random_base2(5)
    x = np.vstack((parent, np.clip(parent+.01*(draws-.5), 0., 1.)))
    # A driven origin pole needs a DC counterterm even for prescribed duty.
    bare, error = [replace(study, space=route(model, ref)).evaluate(x, options=SCREEN)
                   for ref in ('none', 'error')]
    singular = any(p.frequency == 0 for p in model.paths[0].poles)
    if singular:
        assert not bare.feasible.any()
    else:
        np.testing.assert_array_equal(bare.feasible, error.feasible)
        for key in bare.objectives:
            np.testing.assert_allclose(bare.objectives[key][bare.feasible], error.objectives[key][bare.feasible],
                                       atol=1e-5, rtol=0.)
    result = error if singular else bare
    gain = result.objectives['audio_gain_db']
    score = result.objectives['distortion_db']
    eligible = result.feasible & (gain >= gain[0]-1)
    assert eligible[0]
    pick = np.argmin(np.where(eligible, score, np.inf))
    return {'family': family, 'bare': int(bare.feasible.sum()), 'balanced': int(error.feasible.sum()),
            'eligible': int(eligible.sum()), 'pick': int(pick), 'initial_db': score[0], 'estimate_db': score[pick],
            'gain_db': gain[pick], 'coordinates': json.dumps(x[pick].tolist())}


class Input:
    def __init__(self, family, weights):
        self.model = route(architecture(family), 'error')
        self.order = self.model.order
        self.split = FINAL[family]
        self.weights = weights

    def pair(self, x, plant, *, capacitor=False):
        return circuits(plant, self.model, x, self.split, injection=self.weights, capacitor=capacitor)

    def amplifier(self, x, plant):
        return self.pair(x, plant)[0]


def output(model, x, plant, hz):
    amp = model.pair(x, plant, capacitor=True)[0]
    return amp.response(hz, target_frequency_hz=BAND.target_frequency_hz, options=SCAN)


def fit(family, x):
    hz = np.r_[0., np.geomspace(20., 20e3, 65)]
    basis = []
    for weights in ((1., 0.), (0., 1.)):
        model = Input(family, weights)
        basis.append(np.concatenate([output(model, x, p, hz) for p in panel()[:8]]))
    # Linear superposition holds for the averaged response around a fixed idle cycle.
    matrix = np.column_stack(basis)
    rhs = np.ones(len(matrix))
    return np.linalg.lstsq(np.vstack((matrix.real, matrix.imag)), np.r_[rhs, 0*rhs], rcond=None)[0]


def fixed(task):
    family, x, name, weights, i, plant = task
    amp = Input(family, weights).pair(x, plant, capacitor=True)[0]
    row = {'family': family, 'route': name, 'plant': i, 'tracking': False, 'level_error': np.nan,
           'thd_db': np.nan, 'imd_db': np.nan, 'failure': ''}
    try:
        bench = amp.at_idle(target_frequency_hz=BAND.target_frequency_hz, options=SCAN)
        tests = DEFAULT_TESTS
        args = {'cycles': 16, 'bandwidth_hz': tests.bandwidth_hz}
        # Fixed source voltage, no per-tone or per-plant sensitivity correction.
        thd = [bench.distortion(f, a, **args) for f, a in tests.thd]
        imd = [bench.imd(tests.imd_tones, (a, a), **args) for a in tests.imd_levels]
        errors = [abs(r.amplitudes[0]/a-1) for r, (_, a) in zip(thd, tests.thd, strict=True)]
        errors.extend(abs(r.amplitudes[:2]/a-1).max() for r, a in zip(imd, tests.imd_levels, strict=True))
        idle = bench.branches[0].refined_frequency_hz.item()
        locked = all(r.switching_frequency_hz > idle/2 and r.max_switching_gap_s < 5/idle for r in thd+imd)
        row.update(tracking=locked and max(errors) <= .01, level_error=max(errors),
                   thd_db=max(r.thd_db for r in thd), imd_db=max(r.imd_db for r in imd))
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        row['failure'] = str(exc)
    return row


def check(task):
    family, x, name, weights, i, plant = task
    model = Input(family, weights)
    response = output(model, x, plant, np.r_[0., np.geomspace(20., 20e3, 257)])
    bench = switching(model, x, plant, BAND, SCAN)
    row = dict(family=family, route=name, plant=i, alpha=weights[0], beta=weights[1],
               response_db=np.max(abs(20*np.log10(abs(response)))), phase_deg=np.max(abs(np.angle(response, deg=True))),
               **bench)
    return row, recovery(task, late=True)


def recovery(task, *, late=False):
    family, x, name, weights, i, plant = task
    normal, bypass, inactive = Input(family, weights).pair(x, plant)
    points = normal.solve(0., options=OPTIONS)
    start = max(points.points, key=lambda p: p.frequency_hz)
    assert start.stable and 400e3 <= start.frequency_hz <= 650e3
    clips = []
    for voltage in (0., .4, .7):
        targets = points if voltage == 0 else normal.solve(voltage, options=OPTIONS)
        target = max(targets.points, key=lambda p: p.frequency_hz)
        assert target.stable and target.frequency_hz > 200e3
        for level in (-2., 2.):
            result = trial(normal, bypass, inactive, targets, start, 20, 'sync_bleed', level, driven=target, late=late)
            clips.append(dict(family=family, route=name, plant=i, short=result['after_entry_ns'] < plant.delay_s*1e9,
                              **result))
    return clips


def tasks(frozen):
    fresh = tuple(holdout((4., 8.), seed=1439))
    jobs = []
    audit = []
    for row in frozen:
        family = row['family']
        x = np.array(json.loads(row['coordinates']))
        label = row.get('design', family)
        design = dict(row, order=architecture(family).order, design=label)
        audit.extend(([design], i, p, 'cpu') for i, p in enumerate(panel()+fresh))
        routes = {'error': (1., 0.), 'fit': fit(family, x)}
        if family != 'ideal':
            routes['direct'] = (0., 1.)
        print(family, routes, flush=True)
        jobs.extend((family, x, name if label == family else 'parent_'+name, weights, i, p)
                    for name, weights in routes.items() for i, p in enumerate(fresh))
    return jobs, audit


def experiment(pool, root, frozen):
    jobs, audit = tasks(frozen)
    _csv(root/'audit.csv', [r for batch in pool.map(scan, audit) for r in batch])
    _csv(root/'fixed.csv', list(pool.map(fixed, jobs)))
    checks, clips = [], []
    for row, results in pool.map(check, jobs):
        checks.append(row)
        clips.extend(results)
    _csv(root/'checks.csv', checks)
    _csv(root/'clips.csv', clips)


def summarize(root):
    audit, checks, fixed_rows, clips = [read(root/f'{name}.csv') for name in ('audit', 'checks', 'fixed', 'clips')]
    summary = []
    for family, name in dict.fromkeys((r['family'], r['route']) for r in checks):
        design = 'parent_current' if name.startswith('parent_') else family
        failures = [r for r in audit if r['design'] == design and r['failed']]
        bridge, source, events = [[r for r in rows if (r['family'], r['route']) == (family, name)]
                                  for rows in (checks, fixed_rows, clips)]
        assert len(bridge) == len(source) == 32 and len(events) == 192
        row = {'design': design, 'route': name.removeprefix('parent_'),
               'audit_failures': len(failures), 'fresh_failures': sum(int(r['plant']) >= 205 for r in failures),
               'alpha': bridge[0]['alpha'], 'beta': bridge[0]['beta'],
               'response_db': max(float(r['response_db']) for r in bridge),
               'unassisted': sum(r['clip_positive'] == r['clip_negative'] == 'recovered' for r in bridge)}
        for key, valid in [('bridge', [r for r in bridge if r['status'] == 'ok']),
                           ('fixed', [r for r in source if r['tracking'] == 'True'])]:
            row[key+'_tracked'] = len(valid)
            row[key+'_passed'] = sum(DEFAULT_TESTS.distortion(float(r['thd_db']), float(r['imd_db'])) <= 0
                                     for r in valid)
            for metric in ('thd_db', 'imd_db'):
                row[key+'_'+metric] = max(float(r[metric]) for r in valid) if len(valid) == 32 else ''
        for key, idle in [('idle', True), ('nonzero', False)]:
            cases = [r for r in events if (float(r['return']) == 0) == idle]
            row[key+'_confirmed'] = sum(float(r['confirmed_s']) <= .002 for r in cases)
            row[key+'_target'] = sum(r['end'] == 'TARGET' for r in cases)
        summary.append(row)
    _csv(root/'summary.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True)
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        frozen = list(pool.map(feedback, winners().items()))
        _csv(root/'feedback.csv', frozen)
        control = {'family': 'current', 'design': 'parent_current',
                   'coordinates': json.dumps(winners()['current'].tolist())}
        experiment(pool, root, frozen+[control])
    summarize(root)
