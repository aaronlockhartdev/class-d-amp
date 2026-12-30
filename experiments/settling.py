"""Measure post-clip electrical settling separately from full orbit confirmation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from socd._files import run_directory
from socd.opt.benchmark import _csv
from socd.sim import TransientStatus

from .clip_release import carrier_at_deadline
from .decomposition import OPTIONS, handover, winners
from .handover import POLICIES
from .input_synthesis import Input
from .speakers import holdout

SEED, CHALLENGE = 1443, 1444
ARMS = {'full': None, 'natural200': (200, 'sync'), 'fixed20': POLICIES['fixed20'],
        'gated': POLICIES['gated'], 'fixed100': (100, 'sync_bleed'), 'fixed200': POLICIES['fixed200']}
CHALLENGE_ARMS = {'fixed20': POLICIES['fixed20'], 'fixed200': POLICIES['fixed200'], 'fixed400': (400, 'sync_bleed')}


def cycle_voltage(plant, idle, edges, final):
    """Replay the physical plant across both controller switches; times are relative to release."""
    a, b = plant.matrices(1, 2)
    poles, modes = np.linalg.eig(a[0])
    n = len(poles)
    x, force = np.linalg.solve(modes, np.column_stack((idle.x[:n], b[0]))).T
    dt = np.diff(np.r_[-.001, edges, .002])
    drive = idle.bridge * (-1.)**(np.arange(len(dt)) % 2)
    step = np.expm1(dt[:, None]*poles)
    kick = step*(force/poles)*drive[:, None]
    current = np.empty(len(dt))
    for i, (change, offset) in enumerate(zip(step, kick, strict=True)):
        x += change*x + offset
        current[i] = (modes[0] @ x).real
    np.testing.assert_allclose((modes @ x).real, final.x[:n], atol=1e-8, rtol=1e-7)
    rises = np.flatnonzero((edges >= 0) & (drive[1:] == 1))
    times = edges[rises]
    high = edges[rises[:-1]+1] - times[:-1]
    # L di/dt = bridge - capacitor voltage. Integrate over whole rising-to-rising cycles.
    volts = (2*high - plant.inductance_h*np.diff(current[rises]))/np.diff(times) - 1
    return times, volts


def settled(times, error, tolerance):
    """Start of the final in-band interval, requiring at least four complete cycles."""
    bad = np.flatnonzero(error > tolerance)
    first = bad[-1]+1 if len(bad) else 0
    return times[first]*1e6 if len(error)-first >= 4 else np.nan


def probe(task):
    family, x, i, plant, challenge = task
    voltages = (0., .3, -.3, .6, -.6, .75, -.75) if challenge else (0., .4, .7)
    arms = CHALLENGE_ARMS if challenge else ARMS
    amp, bypass, inactive = Input(family, (1., 0.)).pair(x, plant)
    points = {v: amp.solve(v, options=OPTIONS) for v in voltages}
    targets = {v: max(pts.points, key=lambda p: p.frequency_hz) for v, pts in points.items()}
    assert all(p.stable and p.frequency_hz > 200e3 for p in targets.values())
    idle = targets[0.]
    rows = []
    for level in (-2., 2.):
        if not challenge:
            full = amp.transient(.001, initial=idle, input_voltage=[(0., 0.), (.0005, level)])
            assert full.status == TransientStatus.OK
        for voltage, target in targets.items():
            results = {}
            for arm, settings in arms.items():
                row = {'family': family, 'plant': i, 'level': level, 'voltage': voltage, 'arm': arm,
                       'hold_us': np.nan, 'carrier': False, 'one_pct_us': np.nan, 'tenth_pct_us': np.nan,
                       'last_error': np.nan, 'confirmed_ms': None, 'short': False, 'late': ''}
                results[arm] = row
                if settings is None:
                    restart, hold, prior = full.final_state, 0., full.switching_times_s-.001
                else:
                    switch = handover(amp, bypass, inactive, idle, voltage, *settings, level)
                    if switch is None:
                        continue
                    restart, hold, prior = switch
                trace = amp.transient(.002-hold, initial=restart, input_voltage=voltage)
                assert trace.status == TransientStatus.OK
                edges = np.r_[prior, trace.switching_times_s+hold]
                row.update(hold_us=hold*1e6, carrier=carrier_at_deadline(trace, target.frequency_hz, hold),
                           short=np.any(np.diff(edges)[edges[1:] >= -.000495] < plant.delay_s))
                times, volts = cycle_voltage(plant, idle.state, edges, trace.final_state)
                error = abs(volts-voltage)
                if len(error) >= 4 and .002-times[-1] < 1.01/target.frequency_hz:
                    row.update(one_pct_us=settled(times, error, .01), tenth_pct_us=settled(times, error, .001),
                               last_error=max(error[-4:]))
                if not challenge and arm == 'fixed200':
                    check = amp.recovery(target, [voltage], initial=restart, duration=.6-hold, max_events=900_000)
                    assert check.status.item() == TransientStatus.OK
                    row['confirmed_ms'] = (hold+check.confirmation_s.item())*1e3
                if challenge and arm == 'fixed200' and not row['carrier']:
                    late = amp.transient(.6-hold, initial=restart, input_voltage=voltage, max_events=900_000)
                    assert late.status == TransientStatus.OK
                    row['late'] = points[voltage].classify(late, target_frequency_hz=target.frequency_hz).outcome.name
            rows.extend(results.values())
            if challenge:
                # Replay the decision using only the clipping sign and the returning command.
                rows.append(dict(results[reversal_hold(level, voltage)], arm='reversal'))
    return rows


def reversal_hold(level, voltage):
    return 'fixed200' if level*voltage < 0 and abs(voltage) >= .5 else 'fixed20'


def summarize(rows):
    for arm in dict.fromkeys(r['arm'] for r in rows):
        cases = [r for r in rows if r['arm'] == arm]
        result = {'arm': arm, 'cases': len(cases), 'no_edge': sum(np.isnan(r['hold_us']) for r in cases),
                  'short': sum(r['short'] for r in cases), 'carrier': sum(r['carrier'] for r in cases),
                  'both': sum(r['carrier'] and np.isfinite(r['tenth_pct_us']) for r in cases),
                  'late_competing': sum(r['late'] == 'COMPETING' for r in cases)}
        for key in ('one_pct_us', 'tenth_pct_us', 'confirmed_ms'):
            measured = [r[key] for r in cases if r[key] is not None]
            values = [v for v in measured if np.isfinite(v)]
            result[key+'_count'] = len(values) if measured else ''
            if values:
                result[key+'_median'], result[key+'_p95'], result[key+'_max'] = np.percentile(values, [50, 95, 100])
            else:
                result[key+'_median'] = result[key+'_p95'] = result[key+'_max'] = np.nan
        yield result


def run(root, workers):
    designs = winners()
    run_directory(root, 'settling', {'seeds': [SEED, CHALLENGE], 'arms': ARMS, 'challenge': CHALLENGE_ARMS,
                                     'designs': {k: v.tolist() for k, v in designs.items()}})
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        for seed, prefix in ((SEED, ''), (CHALLENGE, 'challenge-')):
            plants = tuple(holdout((4., 8.), seed=seed))
            tasks = [(f, x, i, p, seed == CHALLENGE)
                     for f, x in designs.items() for i, p in enumerate(plants) if p.speaker]
            rows = [r for batch in pool.map(probe, tasks) for r in batch]
            _csv(root/f'{prefix}traces.csv', rows)
            _csv(root/f'{prefix}summary.csv', list(summarize(rows)))
    print(f'Saved {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.out, args.workers)
