"""Frozen-design sensitivity pilot. No retuning of controller coefficients or LC."""
import argparse
from collections import defaultdict
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from socd.opt.benchmark import _csv
from socd.sim import Amplifier

from . import joint_filter as joint
from . import stage1
from . import stage1_validation as validation
from .pilot_validation import OPTIONS, read

# Sensitivity probes, not specifications of a selected hardware implementation.
DCR, ESR, POLE_HZ = .030, .010, 10e6
CASES = {'ideal': (0., 0., None), 'dcr': (DCR, 0., None), 'esr': (0., ESR, None),
         'passives': (DCR, ESR, None), 'pole': (0., 0., POLE_HZ), 'combined': (DCR, ESR, POLE_HZ)}


def shortlist(rows):
    """One repeatable order per family, plus the simplest repeatable alternative."""
    groups = defaultdict(list)
    for row in rows:
        if row['passed'] == 'True':
            groups[row['family'], int(row['order'])].append(row)
    eligible = {k: v for k, v in groups.items() if len({r['seed'] for r in v}) >= 2}

    def rank(key):
        picks = eligible[key]
        rated = [stage1.TESTS.distortion(float(r['rated_thd_db']), float(r['rated_imd_db'])) for r in picks]
        return -len(picks), np.median(rated), key[1]

    if not eligible:
        raise ValueError('no repeatable order')
    chosen = {min((k for k in eligible if k[0] == f), key=rank) for f, _ in eligible}
    chosen.add(min(eligible, key=lambda k: (k[1], rank(k))))
    return [r for k in sorted(chosen) for r in eligible[k]]


def perturb(amp, plant, dcr, esr, pole_hz):
    """Apply series losses and one finite-bandwidth pole after the error summer."""
    a, b, c, d = validation.matrices(amp)
    # v_out = v_C + ESR * C * dv_C/dt. Eliminate the instantaneous load conductance.
    tau = esr * plant.capacitance_f
    delta = tau * a[1] / (1. - tau*a[1, 1])
    a += np.outer(a[:, 1], delta)
    c += c[1] * delta
    a[0, 0] -= dcr / plant.inductance_h
    terminal = delta.copy()
    terminal[1] += 1.
    if pole_hz is not None:
        w = 2*np.pi*pole_hz
        a = np.block([[a, np.zeros((len(a), 1))], [w*c[None], np.array([[-w]])]])
        b = np.vstack((b, w*d))
        c, d = np.r_[np.zeros_like(c), 1.], np.zeros(2)
        terminal = np.r_[terminal, 0.]
    return Amplifier(a, b, [c, terminal], [d, [0., 0.]], plant.delay_s)


def probe(task, *, options=OPTIONS, cases=CASES):
    row, case, index = task
    model, x, components = validation.design(row)
    plant = joint.retune(validation.panel()[0][index], *components)
    out = {k: row[k] for k in ('family', 'order', 'seed')}
    out.update(case=case, plant=index, delay_ns=plant.delay_s*1e9, minimal=None, idle_hz=np.nan, radius=np.nan,
               min_pulse_ns=np.nan, steady=False, tracking=None, peak_db=np.nan, error='')
    try:
        base = model.amplifier(x, plant)
        out['minimal'] = base.minimality().minimal
        amp = perturb(base, plant, *cases[case])
        band = joint.BAND.with_modulation(joint.PEAK)
        result = amp.characterize(band.stability_duty_range, duty_points=33, mode='screen',
                                  target_frequency_hz=band.target_frequency_hz, options=options, include_branches=False)
        sw = result.sweep
        lo, hi = band.idle_frequency_range_hz
        steady = (result.full_duty_coverage and result.converged and not result.selection_required
                  and sw.stable.all() and lo <= result.idle_frequency_hz <= hi
                  and result.min_edge_slope > 0 and result.min_threshold_clearance > 0)
        pulses = np.minimum(sw.duties, 1.-sw.duties) / sw.refined_frequency_hz
        out.update(idle_hz=result.idle_frequency_hz, radius=result.max_spectral_radius,
                   min_pulse_ns=1e9*np.min(pulses), steady=bool(steady))
        if steady and index == 0 and case == 'combined':
            bench = amp.at_idle(target_frequency_hz=band.target_frequency_hz, options=OPTIONS)
            tones = [joint.sustained(bench, hz, joint.PEAK) for hz in joint.TONES + joint.PROFILE_HZ]
            ok = all(tracks and np.isfinite(db) for tracks, db in tones)
            out.update(tracking=ok, peak_db=max(db for _, db in tones) if ok else np.nan)
    except validation.FAILURES as exc:
        out['error'] = f'{type(exc).__name__}: {exc}'
    return out


def run(root, workers):
    rows = read(root/'validation.csv')
    frozen = read(root/'frozen.csv')
    keys = ('family', 'order', 'seed', 'coordinates', 'l_h', 'c_f', 'delay_s')
    if [[r[k] for k in keys] for r in rows] != [[r[k] for k in keys] for r in frozen]:
        raise ValueError('validation must cover all frozen designs in search order')
    picks = shortlist(rows)
    # Keep the single best terminal result as an explicitly exploratory comparison.
    best = min((r for r in rows if r['passed'] == 'True'), key=lambda r: float(r['peak_db']))
    if best not in picks:
        picks.append(best)
    # Nominal 4 and 8 ohms, then open and plain 4 ohms at maximum delay.
    tasks = list(product(picks, CASES, (0, 4, 9, 10)))
    with joint.pool_for(workers) as pool:
        results = list(pool.map(probe, tasks))
    _csv(root/'physical.csv', results)


def confirm(root, workers):
    """Post-hoc resolution check and independent ESR/bandwidth variation on order 7."""
    rows = {(r['family'], r['order'], r['seed']): r for r in read(root/'validation.csv')}
    cases = {f'{e}mOhm-{f}MHz': (DCR, e*1e-3, f*1e6) for e, f in product((5, 10, 15), (8, 10, 12))}
    picks = [rows['independent', '7', str(seed)] for seed in stage1.SEEDS]
    tasks = list(product(picks, cases, (0, 4, 9, 10)))
    lo, hi = joint.BAND.idle_frequency_range_hz
    for r in read(root/'physical.csv'):
        if r['steady'] == 'False' and lo <= float(r['idle_hz']) <= hi and float(r['radius']) < 1:
            tasks.append((rows[r['family'], r['order'], r['seed']], r['case'], int(r['plant'])))
    finer = replace(OPTIONS, frequency_points=1000, harmonics=4000)
    with joint.pool_for(workers) as pool:
        results = list(pool.map(partial(probe, options=finer, cases=cases | CASES), tasks))
    _csv(root/'physical-confirm.csv', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--confirm', action='store_true', help='check borderline cases and cross ESR with bandwidth')
    args = parser.parse_args()
    if args.confirm:
        confirm(args.out, args.workers)
    else:
        run(args.out, args.workers)
