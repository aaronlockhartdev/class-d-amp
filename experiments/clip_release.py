"""Compare controller reset, zero bridge voltage and fallback feedback on overload release."""
import json
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from socd._files import output
from socd.opt.benchmark import _csv
from socd.sim import Amplifier, TransientStatus

from .exchange_validation import panel
from .local_refinement import PARENTS
from .pilot_validation import read
from .recovery_search import CLIPS, VERIFY
from .representations import space
from .speakers import DATA, holdout


def release(plant, order, state, duration, *, brake):
    a, b = plant.matrices(1, 2)
    physical = np.r_[0:2, order:len(state.x)]
    x = np.zeros_like(state.x)
    if brake:
        # The override cancels pending commands and holds bridge voltage at zero.
        x[physical] = expm(a[0]*duration) @ state.x[physical]
        return replace(state, x=x, pending_s=np.empty(0), threshold=0., input_voltage=0.)
    # Temporary comparator: capacitor voltage + 4 ohms times inductor current.
    c = np.zeros((2, len(physical)))
    c[0, :2], c[1, 1] = [4., 1.], 1.
    fallback = Amplifier(a[0], np.c_[b[0], np.zeros(len(physical))], c, [[0., -1.], [0., 0.]], plant.delay_s)
    trace = fallback.transient(duration, input_voltage=0., initial=replace(state, x=state.x[physical]))
    assert trace.status == TransientStatus.OK
    x[physical] = trace.final_state.x
    return replace(trace.final_state, x=x)


def carrier_at_deadline(trace, hz, hold):
    rises = trace.switching_times_s[trace.switching_levels == 1]
    last = rises[rises <= .002-hold][-5:]
    return (len(last) == 5 and .002-hold-last[-1] < 1.01/hz
            and np.all(np.abs(1/np.diff(last)/hz - 1) <= .01))


def probe(task):
    row, i, plant = task
    order, family, *_ = row['parent'].split('-')
    order = int(order)
    amp = space(order, family).amplifier(row['coordinates'], plant)
    points = amp.solve(0., options=replace(VERIFY, frequency_range_hz=(1e3, 1e6), frequency_points=512))
    target = min(points.points, key=lambda p: abs(p.frequency_hz-500e3))
    assert target.stable and 400e3 <= target.frequency_hz <= 650e3
    results = []
    for clip in CLIPS:
        overload = amp.transient(.001, input_voltage=clip[:2], initial=target, options=VERIFY)
        assert overload.status == TransientStatus.OK
        state = overload.final_state
        x = state.x.copy()
        x[2:order] = 0.
        actions = [('fallback', release(plant, order, state, 100e-6, brake=False), 100e-6)]
        if row.get('arm') != 'exchange':
            actions.extend([('normal', state, 0.), ('reset', replace(state, x=x), 0.),
                            ('brake', release(plant, order, state, 100e-6, brake=True), 100e-6)])
        for action, initial, hold in actions:
            result = amp.recovery(target, [0.], initial=initial, duration=.002-hold, options=VERIFY)
            for horizon in (.1, .3, .6):
                trace = amp.transient(horizon-hold, input_voltage=0., initial=initial, options=VERIFY, max_events=900_000)
                assert trace.status == TransientStatus.OK
                end = points.classify(trace, target_frequency_hz=500e3)
                if end.outcome.name not in ('UNSETTLED', 'PERIODIC_OTHER'):
                    break
            # A near-target carrier need not mean the slow driver states have settled.
            hz = target.frequency_hz
            carrier = carrier_at_deadline(trace, hz, hold)
            results.append({'parent': row['parent'], 'plant': i, 'level': clip[1][1], 'action': action,
                            'status': TransientStatus(result.status.item()).name,
                            'confirmed_s': hold+result.confirmation_s.item(), 'carrier_2ms': carrier,
                            'end_s': horizon, 'end': end.outcome.name, 'target_hz': hz,
                            'end_hz': np.mean(trace.frequency_hz[-4:]) if trace.frequency_hz.size >= 4 else np.nan})
    return results


def stress(task):
    """Change pulse width and amplitude without tuning the fallback to either."""
    row, i, plant = task
    amp = space(8, 'current').amplifier(row['coordinates'], plant)
    target = min(amp.solve(0., options=VERIFY).points, key=lambda p: abs(p.frequency_hz-500e3))
    assert target.stable and 400e3 <= target.frequency_hz <= 650e3
    results = []
    for width in (50e-6, .002):
        for level in (-2., -1.1, 1.1, 2.):
            clip = [(0., 0.), (.5e-3, level)]
            trace = amp.transient(.5e-3+width, input_voltage=clip, initial=target, options=VERIFY)
            assert trace.status == TransientStatus.OK
            for hold in (0., 100e-6):
                initial = trace.final_state
                if hold:
                    initial = release(plant, 8, initial, hold, brake=False)
                tail = amp.transient(.002-hold, input_voltage=0., initial=initial, options=VERIFY)
                assert tail.status == TransientStatus.OK
                results.append({'plant': i, 'width_s': width, 'level': level, 'fallback': bool(hold),
                                'carrier_2ms': carrier_at_deadline(tail, target.frequency_hz, hold)})
    return results


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    rows = [dict(r, coordinates=json.loads(r['coordinates'])) for r in read(DATA/'local-refinement.csv')
            if r['parent'] in PARENTS[:3] and r['method'] == 'de' and r['train'] == '12']
    assert len(rows) == 3
    plants = panel()[:8] + tuple(holdout((4., 8.), seed=1434))
    tasks = [(row, i, plant) for row in rows for i, plant in enumerate(plants)]
    with (output(args.out, force=args.force) as primary,
          output(args.out.with_suffix('.stress.csv'), force=args.force) as stress_path,
          output(args.out.with_suffix('.exchange.csv'), force=args.force) as exchange_path,
          ProcessPoolExecutor(args.workers) as pool):
        _csv(primary, [r for batch in pool.map(probe, tasks) for r in batch])
        lead = next(r for r in rows if r['parent'] == PARENTS[1])
        tasks = [(lead, i, p) for i, p in enumerate(holdout((4., 8.), seed=1435))]
        _csv(stress_path, [r for batch in pool.map(stress, tasks) for r in batch])
        winner = next(r for r in read(DATA/'exchange.csv') if r['parent'] == PARENTS[1] and r['arm'] == 'exchange')
        winner['coordinates'] = json.loads(winner['coordinates'])
        tasks = [(winner, i, p) for i, p in enumerate(panel()) if p.load_ohm is not None]
        _csv(exchange_path, [r for batch in pool.map(probe, tasks) for r in batch])
    print(f'Saved {args.out} and its stress and exchange tables')
