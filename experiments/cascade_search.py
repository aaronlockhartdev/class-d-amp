"""Select a switched lead section and compare one- and two-step correction restoration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from socd._files import run_directory
from socd.opt.benchmark import _csv
from socd.sim import TransientStatus

from .clip_release import carrier_at_deadline
from .decomposition import FINAL, OPTIONS, circuits, factors, handover, subsets, winners
from .input_synthesis import Input
from .settling import cycle_voltage, reversal_hold, settled
from .speakers import holdout

TRAIN, TEST, CONFIRM = 1446, 1447, 1448
GRID = tuple(product((250, 400, 600, 850), (15, 30, 60, 90)))
DWELL_US = 20


def candidates(family, x):
    model = Input(family, (1., 0.)).model
    p, z, _ = factors(model, x)[0]
    _, pole, _, _ = FINAL[family]
    for zero, top in enumerate(subsets(z)):
        if top.sum() != 1:
            continue
        for lead in (None, *GRID):
            yield zero, lead, None
        for i, pm in enumerate(subsets(p)):
            for j, zm in enumerate(subsets(z)):
                if not (pole & i or zero & j) and 0 < pm.sum() == zm.sum() < len(p)-1:
                    yield zero, None, (i, j)


def restore(pair, idle, voltage, budget, level):
    normal, bypass, off, *middle = pair
    first = budget-DWELL_US if middle else budget
    switch = handover(normal, bypass, off, idle, voltage, first, 'sync_bleed', level)
    if switch is None or not middle:
        return switch
    state, hold, prior = switch
    stage, = middle
    n = len(stage._systems[0].a)
    initial = replace(state, x=state.x[:n])
    # Synchronize both switches, targeting the same final deadline as direct restoration.
    wait = budget*1e-6-hold
    if wait <= 0:
        return None
    probe = stage.transient(wait+20e-6, initial=initial, input_voltage=voltage)
    assert probe.status == TransientStatus.OK
    edges = probe.switching_times_s
    after = edges[edges >= wait]
    if not after.size:
        return None
    dt = after[0]+200e-9
    run = stage.transient(dt, initial=initial, input_voltage=voltage)
    assert run.status == TransientStatus.OK
    # Only the final section is still isolated and discharging.
    tail = state.x[n:]
    tail = expm(off[-len(tail):, -len(tail):]*dt) @ tail * np.exp(-dt/5e-6)
    restart = replace(run.final_state, x=np.r_[run.final_state.x, tail])
    return restart, hold+dt, np.r_[prior, run.switching_times_s+hold]


def probe(task):
    family, x, config, index, plant, phase = task
    zero, lead, middle = config
    kind, pole, _, sense = FINAL[family]
    model = Input(family, (1., 0.)).model
    pair = circuits(plant, model, x, (kind, pole, zero, sense), middle=middle, recovery_khz=lead)
    normal, bypass = pair[:2]
    idle_scan = bypass.solve(0., options=OPTIONS)
    modes = [p.frequency_hz for p in idle_scan.points if p.stable]
    safe = (len(modes) == 1 and 300e3 <= modes[0] <= 800e3 and not idle_scan.rails and not idle_scan.unresolved)
    voltages = {'screen': (0., -.75, .75), 'validation': (0., -.75, .75, -.4, .4),
                'confirm': (0., -.3, .3, -.6, .6, -.75, .75)}[phase]
    budgets = (50, 200, 400) if phase == 'validation' else (50,)
    targets = {v: max(normal.solve(v, options=OPTIONS).points, key=lambda p: p.frequency_hz) for v in voltages}
    assert all(t.stable and t.frequency_hz > 200e3 for t in targets.values())
    rows = []
    for budget, level, v in product(budgets, (-2., 2.), voltages):
        if phase == 'confirm' and reversal_hold(level, v) == 'fixed200':
            budget = 200
        row = {'family': family, 'zero': zero, 'pole_khz': lead[0] if lead else '', 'zero_khz': lead[1] if lead else '',
               'middle': ':'.join(map(str, middle)) if middle else '', 'plant': index, 'budget': budget, 'level': level,
               'voltage': v, 'idle_ok': safe, 'idle_hz': max(modes, default=0.), 'actual_us': np.nan, 'short': False,
               'carrier': False, 'settled_us': np.nan}
        rows.append(row)
        if not safe and phase == 'screen':
            continue
        switch = restore(pair, targets[0.], v, budget, level)
        if switch is None:
            continue
        restart, hold, prior = switch
        trace = normal.transient(.002-hold, initial=restart, input_voltage=v)
        assert trace.status == TransientStatus.OK
        edges = np.r_[prior, trace.switching_times_s+hold]
        row.update(actual_us=hold*1e6, carrier=carrier_at_deadline(trace, targets[v].frequency_hz, hold),
                   short=np.any(np.diff(edges)[edges[1:] >= -.000495] < plant.delay_s))
        if row['carrier']:
            times, volts = cycle_voltage(plant, targets[0.].state, edges, trace.final_state)
            row['settled_us'] = settled(times, abs(volts-v), .001)
    return rows


def summarize(rows):
    result = {k: rows[0][k] for k in ('family', 'zero', 'pole_khz', 'zero_khz', 'middle', 'budget')}
    times = [r['settled_us'] for r in rows if np.isfinite(r['settled_us']) and not r['short']]
    return dict(result, cases=len(rows), unsafe=len({r['plant'] for r in rows if not r['idle_ok']}),
                no_edge=sum(r['idle_ok'] and np.isnan(r['actual_us']) for r in rows),
                short=sum(r['short'] for r in rows), carrier=sum(r['carrier'] for r in rows), passed=len(times),
                median_us=np.median(times) if times else np.nan, p95_us=np.percentile(times, 95) if times else np.nan)


def rank(row):
    return row['unsafe'], row['short'], -row['passed'], row['p95_us'] if row['passed'] else np.inf


def panel(seed):
    return [(i, p) for i, p in enumerate(holdout((4., 8.), seed=seed)) if p.speaker]


def comparisons(frozen):
    # Hold the real zero fixed when isolating the effect of the switched lead and staging.
    for (f, arm), (zero, lead, _) in frozen.items():
        if arm != 'direct':
            continue
        yield (f, 'native'), (zero, None, None)
        staged_zero, _, middle = frozen[f, 'staged']
        if zero == staged_zero:
            yield (f, 'combined'), (zero, lead, middle)


def run(root, workers):
    picks = winners()
    run_directory(root, 'cascade-search', {'seeds': [TRAIN, TEST, CONFIRM], 'grid_khz': GRID, 'dwell_us': DWELL_US,
                                           'designs': {f: x.tolist() for f, x in picks.items()}})
    training = panel(TRAIN)[::3]
    configs = [(f, c) for f, x in picks.items() for c in candidates(f, x)]
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        def evaluate(configs, loads, phase):
            tasks = [(f, picks[f], c, i, p, phase) for f, c in configs for i, p in loads]
            grouped = {key: [] for key in configs}
            for (f, _, c, *_), rows in zip(tasks, pool.map(probe, tasks), strict=True):
                grouped[f, c].extend(rows)
            _csv(root/f'{phase}.csv', [r for group in grouped.values() for r in group])
            return grouped

        screen = evaluate(configs, training, 'screen')
        scores = {key: summarize(rows) for key, rows in screen.items()}
        _csv(root/'candidates.csv', list(scores.values()))
        frozen = {}
        for f in picks:
            frozen[f, 'baseline'] = (FINAL[f][2], None, None)
            for arm in ('direct', 'staged'):
                options = [key for key in configs if key[0] == f and bool(key[1][2]) == (arm == 'staged')]
                best = min(options, key=lambda key: rank(scores[key]))
                frozen[f, arm] = best[1]
        _csv(root/'frozen.csv', [dict(arm=arm, **scores[f, c]) for (f, arm), c in frozen.items()])
        frozen.update(dict(comparisons(frozen)))
        configs = list(dict.fromkeys((f, c) for (f, _), c in frozen.items()))
        validation = evaluate(configs, panel(TEST), 'validation')
        report = []
        for (f, arm), c in frozen.items():
            cases = validation[f, c]
            for budget in (50, 200, 400):
                report.append(dict(arm=arm, **summarize([r for r in cases if r['budget'] == budget])))
        direct = [(f, frozen[f, 'direct']) for f in picks]
        confirm = evaluate(direct, panel(CONFIRM), 'confirm')
        for rows in confirm.values():
            report.append(dict(summarize(rows), arm='adaptive', budget='50/200'))
        _csv(root/'summary.csv', report)
    print(f'Saved {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.out, args.workers)
