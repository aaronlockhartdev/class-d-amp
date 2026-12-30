"""Compare fixed and duty-qualified handover with plain voltage-error drive."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from socd._files import run_directory
from socd.opt.benchmark import _csv
from socd.sim import TransientStatus

from .clip_release import carrier_at_deadline
from .decomposition import OPTIONS, handover, winners
from .input_synthesis import Input
from .speakers import holdout

SEEDS = (1441, 1442)
POLICIES = {'fixed20': (20, 'sync_bleed'), 'fixed50': (50, 'sync_bleed'), 'fixed200': (200, 'sync_bleed'),
            'rising20': (20, 'sync_rising'), 'gated': (20, 'sync_gated')}


def measure(amp, target, plant, switch):
    row = {'hold_us': np.nan, 'carrier': False, 'confirmed': False, 'short': False,
           'voltage_error': np.nan, 'load_miss': False, 'filter_miss': False, 'controller_miss': False}
    if switch is None:
        return row
    restart, hold, prior = switch
    voltage = target.state.input_voltage
    check = amp.recovery(target, [voltage], initial=restart, duration=.002-hold)
    trace = amp.transient(.002-hold, initial=restart, input_voltage=voltage)
    assert check.status.item() == trace.status == TransientStatus.OK
    edges = np.r_[prior, trace.switching_times_s+hold]
    row.update(hold_us=hold*1e6, carrier=carrier_at_deadline(trace, target.frequency_hz, hold),
               confirmed=check.recovered.item(), short=np.any(np.diff(edges)[edges[1:] >= -.000495] < plant.delay_s))
    if row['carrier']:
        # Same comparator phase and coordinate tolerances as recovery, not a replacement pass criterion.
        ref = target.state.x
        error = abs(trace._rise_states - ref)
        assert len(error) == 5
        miss = np.any(error > 1e-10 + 1e-4*abs(ref), axis=0)
        cut = 5 if plant.speaker else 3
        row.update(voltage_error=error[:, 1].max(), load_miss=miss[2:cut].any(),
                   filter_miss=miss[:2].any(), controller_miss=miss[cut:].any())
    return row


def probe(task):
    seed, family, x, i, plant = task
    amp, bypass, inactive = Input(family, (1., 0.)).pair(x, plant)
    rows = []
    for voltage in (0., .01, .4, .7):
        target = max(amp.solve(voltage, options=OPTIONS).points, key=lambda p: p.frequency_hz)
        assert target.stable and target.frequency_hz > 200e3
        case = {'seed': seed, 'family': family, 'plant': i, 'load': 'driver' if plant.speaker else 'shunt',
                'voltage': voltage}
        if voltage == 0.:
            idle = target
        else:
            clean = measure(amp, target, plant, (idle.state, 0., []))
            rows.append(dict(case, policy='step', level=0., **clean))
        if voltage == .01:
            continue
        for level in (-2., 2.):
            for name, (hold, policy) in POLICIES.items():
                switch = handover(amp, bypass, inactive, idle, voltage, hold, policy, level)
                rows.append(dict(case, policy=name, level=level, **measure(amp, target, plant, switch)))
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = row['seed'], row['policy'], row['load'], row['voltage']
        groups.setdefault(key, []).append(row)
    for (seed, policy, load, voltage), cases in groups.items():
        captured = [r for r in cases if r['carrier']]
        holds = [r['hold_us'] for r in cases if np.isfinite(r['hold_us'])]
        yield {'seed': seed, 'policy': policy, 'load': load, 'voltage': voltage,
               'cases': len(cases), 'no_edge': len(cases)-len(holds),
               'max_us': max(holds, default=np.nan), 'short': sum(r['short'] for r in cases), 'carrier': len(captured),
               'confirmed': sum(r['confirmed'] for r in cases), 'load_miss': sum(r['load_miss'] for r in captured),
               'filter_miss': sum(r['filter_miss'] for r in captured),
               'controller_miss': sum(r['controller_miss'] for r in captured),
               'max_voltage_error': max((r['voltage_error'] for r in captured), default=np.nan)}


def clamped_error(plant):
    """Fractional motional-inductor current error 2 ms after an ideal terminal voltage step."""
    # In units of final DC current, both inductors settle at 1 and motional voltage at 0.
    load = plant.matrices(1, 2)[0][0, 2:, 2:]
    return abs((expm(.002*load) @ [1., 0., 1.])[-1])


def run(root, workers):
    picks = winners()
    panels = {seed: tuple(holdout((4., 8.), seed=seed)) for seed in SEEDS}
    run_directory(root, 'handover', {'seeds': SEEDS, 'policies': POLICIES,
                                     'designs': {k: v.tolist() for k, v in picks.items()}})
    _csv(root/'clamped.csv', [{'seed': seed, 'plant': i, 'fractional_error': clamped_error(p)}
                              for seed, plants in panels.items() for i, p in enumerate(plants) if p.speaker])
    tasks = [(seed, f, x, i, p) for seed, plants in panels.items()
             for f, x in picks.items() for i, p in enumerate(plants)]
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        rows = [row for batch in pool.map(probe, tasks) for row in batch]
    _csv(root/'traces.csv', rows)
    _csv(root/'summary.csv', list(summarize(rows)))
    print(f'Saved {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.out, args.workers)
