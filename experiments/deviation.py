"""Compare inner-loop model deviation with a bridge watchdog on moving returns."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from socd._files import run_directory
from socd.opt import Plant
from socd.opt.benchmark import _csv
from socd.sim._backends.cpu.transient import sample_feedback

from .cascade_search import panel
from .decomposition import FINAL, OPTIONS, circuits, winners
from .explore_tracking import generator, simulate
from .input_synthesis import Input
from .moving_recovery import COMMON, assess, cases, frozen, paths, trial

SCREEN, TEST, TUNE, CONFIRM = 1452, 1453, 1454, 1455
DECAYS_US = (3, 10, 30, 60)
RATE = 4e6
LIMIT = .002
POLICIES = ('reset', 'isolate', 'clamp')
WINDOWS = ((.12, .04), (.25, .06), (.5, .08))


def cascade(family, x, zero, plant, lead=None):
    kind, pole, _, sense = FINAL[family]
    model = Input(family, (1., 0.)).model
    return circuits(plant, model, x, (kind, pole, zero, sense), capacitor=True, recovery_khz=lead)


def fit(inner):
    # Fit 1/K = (1 + s*tau)/gain on the nominal load, not the test speaker.
    hz = np.geomspace(20., 20e3, 64)
    response = inner.response(hz, target_frequency_hz=500e3, options=OPTIONS)
    w = 2*np.pi*hz
    inv = 1/response
    gain = 1/inv.real.mean()
    tau = gain*(w @ inv.imag)/(w @ w)
    assert gain > 0 and tau > 0
    return float(gain), float(tau)


def expected(model, initial, oscillator, hz, times):
    gain, tau = model
    w = 2*np.pi*hz
    amplitude = gain*(oscillator[0]-1j*oscillator[1])/(1+1j*w*tau)
    if not tau:
        return (amplitude*np.exp(1j*w*times)).real
    return (amplitude*np.exp(1j*w*times)).real + (initial-amplitude.real)*np.exp(-times/tau)


def observer(plant):
    # Reconstruct only the sensed capacitor voltage, using the actual bridge events.
    a, b = plant.matrices(1, 2)
    poles, modes = np.linalg.eig(a[0])
    scale = -np.linalg.solve(modes, b[0])/poles
    return poles, modes[1]*scale, np.linalg.inv(modes)/scale[:, None]


def deviation(sensor, run, hz, model, initial, times):
    p, c, transform = sensor
    state = run.initial_state
    x = transform @ state.x[:len(p)]
    measured = sample_feedback(p, c, x, state.bridge, run.switching_times_s, times)
    predicted = expected(model, initial, state.x[-2:], hz, times)
    return abs(measured-predicted)


def detect(error, envelope, threshold, reduced, decay_us=3):
    # A leaky peak detector rejects momentary zero crossings without timing the bypass.
    decay = np.exp(-1/(RATE*decay_us*1e-6))
    for i, value in enumerate(error):
        envelope = max(value, envelope*decay)
        if (envelope < threshold if reduced else envelope > threshold):
            return i, envelope
    return None, envelope


def protect(plant, sensor, source, tone, off, idle, last, hz, case, model, window, policy, decay_us, shift, burst):
    level, width, amplitude, phase = case
    bridge, events = [last], []
    t = predicted = envelope = 0.
    tick = 1
    reduced = False
    correction = slice(-2-len(off), -2)
    for limit, paths_at_hz, freq, amp, angle in ((width, source, hz if burst else 0, level, np.pi/2),
                                                (width+.00025, tone, hz, amplitude, phase)):
        if not limit:
            continue
        state = generator(idle, amp, angle)
        while t < limit:
            path = paths_at_hz[reduced]
            end = min(t+80e-6, limit)
            run = simulate(path, state, end-t)
            times = (np.arange(tick, int(np.floor(end*RATE+shift))+1)-shift)/RATE-t
            error = deviation(sensor, run, freq, model, predicted, times)
            hit, envelope = detect(error, envelope, window[reduced], reduced, decay_us)
            if hit is not None:
                end = (tick+hit-shift)/RATE
                run = simulate(path, state, end-t)
            tick += len(times) if hit is None else hit+1
            predicted = expected(model, predicted, state.x[-2:], freq, end-t)
            bridge.extend(t+run.switching_times_s)
            state, t = run.final_state, end
            if hit is None:
                continue
            reduced = not reduced
            x = state.x.copy()
            if reduced and policy == 'reset':
                x[correction] = 0.
            elif reduced and policy == 'clamp':
                x[correction] = np.clip(x[correction], -LIMIT, LIMIT)
            elif not reduced and policy == 'isolate':
                # Isolated coordinates cannot affect the bridge. Apply their exact free evolution once.
                x[correction] = expm(off*(t-events[-1])) @ x[correction]
            state = replace(state, x=x)
            events.append(t)
        idle = replace(state, x=state.x[:-2])
    age = t-bridge[-1]
    check = None if reduced else simulate(tone[0], state, .001)
    if check is not None:
        bridge.extend(t+check.switching_times_s)
    row = assess(plant, hz, case, None, bridge, events, check, age)
    if check is not None:
        times = (np.arange(tick, int(np.floor((t+.001)*RATE+shift))+1)-shift)/RATE-t
        error = deviation(sensor, check, hz, model, predicted, times)
        if np.any(error > window[0]):
            row['status'] = 'retrip'
    return row


def probe(task):
    family, x, zero, model, index, plant, seed, configs = task
    pair = cascade(family, x, zero, plant)
    common = cascade(family, x, zero, plant, COMMON)
    normal = pair[0]
    idle = max(normal.solve(0., options=OPTIONS).points, key=lambda p: p.frequency_hz)
    assert idle.stable and idle.frequency_hz > 200e3
    sensor = observer(plant)
    rng = np.random.default_rng([seed, index])
    sources, rows = {}, []
    for j, (stimulus, hz, case) in enumerate(cases(rng, False)):
        pre = simulate(normal, idle, (4+rng.random())/idle.frequency_hz)
        last = pre.switching_times_s[-1]-pre.duration_s
        shift = rng.random() if seed in (TUNE, CONFIRM) else 0.
        info = {'family': family, 'plant': index, 'case': j, 'stimulus': stimulus, 'hz': hz, 'shift': shift,
                'level': case[0], 'width_s': case[1], 'amplitude': case[2], 'phase': case[3]}
        for freq in (0, hz):
            if freq not in sources:
                sources[freq] = (paths(pair, freq, plant.delay_s, isolated=0.), paths(pair, freq, plant.delay_s),
                                 paths(common, freq, plant.delay_s))
        source = sources[hz if stimulus == 'burst' else 0]
        tone = sources[hz]
        for name, k, hold in [('full', 1, 0), ('watchdog', 1, 200), ('common', 2, 200)]:
            r = trial(plant, source[k], tone[k], pre.final_state, last, hz, case, hold)
            if not hold:
                info['control_ok'] = r['status'] == 'ok'
            rows.append(dict(info, detector=name, policy='', high='', low='', decay_us='', **r))
        for window, policy, decay_us in configs:
            for name, predictor in [('model', model), ('raw', (1., 0.))]:
                r = protect(plant, sensor, source[0], tone[0], pair[2], pre.final_state, last, hz, case,
                            predictor, window, policy, decay_us, shift, stimulus == 'burst')
                rows.append(dict(info, detector=name, policy=policy, high=window[0], low=window[1],
                                 decay_us=decay_us, **r))
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['detector'], r['policy'], r['high'], r['low'], r['decay_us']].append(r)
    for (name, policy, high, low, decay), group in groups.items():
        good = [r for r in group if r['status'] == 'ok']
        entries = [r['entry_us'] for r in group if r['stimulus'] == 'step' and r['visits']]
        exits = [r['return_us'] for r in good if r['stimulus'] == 'step' and r['visits']]
        yield {'detector': name, 'policy': policy, 'high': high, 'low': low, 'decay_us': decay,
               'cases': len(group), 'ok': len(good),
               'overload_ok': sum(r['stimulus'] != 'clean' for r in good),
               'repeat': sum(r['visits'] > 1 for r in group), 'retrip': sum(r['status'] == 'retrip' for r in group),
               'trip_on_pass': sum(r['control_ok'] and r['visits'] > 0 for r in group),
               'after_entry_short': sum(r['after_entry_short'] for r in group),
               'passed': sum(not r['after_entry_short'] for r in good), 'no_short': sum(not r['short'] for r in good),
               'step_entry_us': np.median(entries) if entries else '', 'step_exit_us': np.median(exits) if exits else ''}


def run(root, workers):
    picks = winners()
    zeros = {f: z for f, (z, _) in frozen().items()}
    models = {f: fit(cascade(f, x, zeros[f], Plant(4.))[1]) for f, x in picks.items()}
    run_directory(root, 'deviation', {'seeds': [SCREEN, TEST, TUNE, CONFIRM], 'models': models, 'zeros': zeros,
                                      'rate': RATE, 'windows': WINDOWS, 'limit': LIMIT, 'decays_us': DECAYS_US,
                                      'designs': {f: x.tolist() for f, x in picks.items()}})
    configs = list(product(WINDOWS, POLICIES, (3,)))
    report = []
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        for phase, seed, stride in [('screen', SCREEN, 4), ('test', TEST, 1), ('tune', TUNE, 3), ('confirm', CONFIRM, 1)]:
            loads = panel(seed)[::stride]
            tasks = [(f, x, zeros[f], models[f], i, p, seed, configs) for f, x in picks.items() for i, p in loads]
            rows = [r for batch in pool.map(probe, tasks) for r in batch]
            _csv(root/f'{phase}.csv', rows)
            scores = list(summarize(rows))
            report.extend(dict(phase=phase, **r) for r in scores)
            if phase in ('screen', 'tune'):
                best = max((r for r in scores if r['detector'] == 'model'),
                           key=lambda r: (r['no_short'], r['passed'], -r['trip_on_pass'], -r['repeat']))
                window = best['high'], best['low']
                policy = best['policy']
                print('Frozen selection:', best, flush=True)
                if phase == 'screen':
                    configs = list(product((window,), POLICIES, (3,)))
                else:
                    configs = [(window, policy, d) for d in dict.fromkeys((3, best['decay_us']))]
            elif phase == 'test':
                configs = [(window, policy, d) for d in DECAYS_US]
    _csv(root/'summary.csv', report)
    print(f'Saved {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.out, args.workers)
