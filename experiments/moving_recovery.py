"""Bridge-only overload detection and continuous audio returns on frozen cascade designs."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from socd._files import run_directory
from socd.opt.benchmark import _csv

from .cascade_search import panel
from .decomposition import FINAL, OPTIONS, circuits, winners
from .explore_recovery import amplifier
from .explore_tracking import GAP, measure, protect, simulate
from .input_synthesis import Input
from .pilot_validation import read
from .speakers import DATA

SCREEN, TEST, PAIRED = 1449, 1450, 1451
COMMON = (400, 60)


def frozen():
    return {r['family']: (int(r['zero']), (int(r['pole_khz']), int(r['zero_khz'])))
            for r in read(DATA/'cascade-frozen.csv') if r['arm'] == 'direct'}


def paths(pair, hz, delay, *, isolated=None):
    """Use a common state layout: plant, retained, correction, sine, cosine."""
    normal, bypass, off = pair
    size = len(normal._systems[0].a)+2
    result = []
    for path in (normal, bypass):
        m, = path._systems
        n = len(m.a)
        a = np.zeros((size, size))
        b, c = np.zeros((2, size))
        a[:n, :n] = m.a*m.scale[:, None]/m.scale
        b[:n], c[:n] = m.b*m.scale, m.c/m.scale
        a[:n, -2], c[-2] = m.input_b*m.scale, m.input_d
        a[-2, -1], a[-1, -2] = 2*np.pi*hz, -2*np.pi*hz
        if path is bypass:
            a[n:-2, n:-2] = off - np.eye(len(off))/5e-6 if isolated is None else isolated
        result.append(amplifier(a, b, c, delay))
    return result


def cases(rng, screen):
    if screen:
        for hz in (1000, 10000, 20000):
            for level, phase in product((-2., 2.), np.arange(4)*np.pi/2):
                yield 'step', hz, (level, .0005, .6, phase)
            for level in (1.1, 1.5):
                yield 'burst', hz, (level, .001, .6, np.pi/2)
            for amplitude in (.6, .85):
                yield 'clean', hz, (0., 0., amplitude, 0.)
    else:
        for kind in ('step', 'burst', 'clean'):
            for sign in (-1, 1):
                for _ in range(2):
                    hz = int(rng.integers(1, 21))*1000
                    if kind == 'clean':
                        yield kind, hz, (0., 0., rng.uniform(.1, .85), 0. if sign > 0 else np.pi)
                    else:
                        width = rng.uniform(20e-6, .0005) if kind == 'step' else .001
                        yield kind, hz, (sign*rng.uniform(1.05, 2.), width, rng.uniform(.1, .85), rng.uniform(0., 2*np.pi))


def trial(plant, source, tone, idle, last, hz, case, hold):
    bridge = [last]
    events, check, age, _ = protect(source, tone, idle, case, GAP if hold else np.inf, hold*1e-6, bridge=bridge)
    return assess(plant, hz, case, hold, bridge, events, check, age)


def assess(plant, hz, case, hold, bridge, events, check, age):
    pulses = np.diff(bridge)
    short = np.asarray(bridge[1:])[pulses < plant.delay_s]
    row = {'hold_us': hold, 'visits': (len(events)+1)//2, 'entry_us': events[0]*1e6 if events else np.nan,
           'return_us': (events[-1]-case[1])*1e6 if events and check is not None else np.nan,
           'short': bool(len(short)), 'after_entry_short': bool(events and np.any(short >= events[0])),
           'entry_short': bool(events and np.any((short >= events[0]) & (short <= events[0]+1e-6))),
           'error': np.nan, 'rate_hz': np.nan, 'gap_us': np.nan, 'status': 'held'}
    if check is not None:
        a, b = plant.matrices(1, 2)
        error, rate, gap = measure((a[0], b[0]), hz, check, age, n=len(b[0]))
        status = 'slow' if rate < 200e3 or gap > GAP else 'off' if error > .05 else 'ok'
        row.update(error=error, rate_hz=rate, gap_us=gap*1e6, status=status)
    return row


def probe(task):
    family, x, config, i, plant, seed, holds = task
    zero, lead = config
    kind, pole, _, sense = FINAL[family]
    model = Input(family, (1., 0.)).model
    pair = circuits(plant, model, x, (kind, pole, zero, sense), recovery_khz=lead)
    normal = pair[0]
    idle = max(normal.solve(0., options=OPTIONS).points, key=lambda p: p.frequency_hz)
    assert idle.stable and idle.frequency_hz > 200e3
    rng = np.random.default_rng([seed, i])
    sources = {0: paths(pair, 0, plant.delay_s)}
    rows = []
    for j, (stimulus, hz, case) in enumerate(cases(rng, seed == SCREEN)):
        if hz not in sources:
            sources[hz] = paths(pair, hz, plant.delay_s)
        tone = sources[hz]
        source = tone if stimulus == 'burst' else sources[0]
        pre = simulate(normal, idle, (4+rng.random())/idle.frequency_hz)
        last = pre.switching_times_s[-1]-pre.duration_s
        for hold in (0, *holds):
            r = trial(plant, source, tone, pre.final_state, last, hz, case, hold)
            if not hold:
                control = r['status'] == 'ok'
            rows.append(dict(r, family=family, plant=i, case=j, stimulus=stimulus, hz=hz, level=case[0],
                             width_s=case[1], amplitude=case[2], phase=case[3], control_ok=control))
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['family'], row['stimulus'], row['hold_us']].append(row)
    for (family, case, hold), group in groups.items():
        good = [r for r in group if r['status'] == 'ok']
        yield {'family': family, 'stimulus': case, 'hold_us': hold, 'cases': len(group), 'ok': len(good),
               'slow': sum(r['status'] == 'slow' for r in group), 'held': sum(r['status'] == 'held' for r in group),
               'off': sum(r['status'] == 'off' for r in group), 'tripped': sum(r['visits'] > 0 for r in group),
               'repeat': sum(r['visits'] > 1 for r in group), 'rescued': sum(not r['control_ok'] for r in good),
               'trip_on_pass': sum(r['control_ok'] and r['visits'] > 0 for r in group),
               'short': sum(r['short'] for r in group), 'after_entry_short': sum(r['after_entry_short'] for r in group),
               'entry_short': sum(r['entry_short'] for r in group),
               'passed': sum(not r['after_entry_short'] for r in good),
               'ok_no_short': sum(not r['short'] for r in good)}


def run(root, workers):
    picks, configs = winners(), frozen()
    run_directory(root, 'moving-recovery', {'seeds': [SCREEN, TEST, PAIRED], 'gap_s': GAP, 'configs': configs,
                                            'common_khz': COMMON,
                                            'designs': {k: x.tolist() for k, x in picks.items()}})
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        holds = (50, 200)
        summaries = []
        for phase, seed, loads in [('screen', SCREEN, panel(SCREEN)[::3]), ('test', TEST, panel(TEST)),
                                   ('paired', PAIRED, panel(PAIRED)), ('common', PAIRED, panel(PAIRED))]:
            settings = configs if phase != 'common' else {f: (z, COMMON) for f, (z, _) in configs.items()}
            tasks = [(f, x, settings[f], i, p, seed, holds) for f, x in picks.items() for i, p in loads]
            rows = [r for batch in pool.map(probe, tasks) for r in batch]
            _csv(root/f'{phase}.csv', rows)
            report = list(summarize(rows))
            summaries.extend(dict(phase=phase, **r) for r in report)
            if phase == 'screen':
                def score(hold, report=report):
                    group = [r for r in report if r['hold_us'] == hold]
                    return sum(r['passed'] for r in group), -sum(r['repeat'] for r in group), -hold
                holds = (max(holds, key=score),)
                print(f'Frozen hold: {holds[0]} us', flush=True)
    _csv(root/'summary.csv', summaries)
    print(f'Saved {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.out, args.workers)
