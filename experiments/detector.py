"""Select an observable detector tap independently of the switched comparator tap."""
import argparse
import csv
import multiprocessing
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from socd.sim import TransientStatus

from .carrier_check import finalists
from .generation import run
from .multimode import paths

RATE = 4_000_000
PER_US = RATE // 1_000_000


def advance(amp, state, ticks, voltage):
    result = amp.transient(ticks/RATE, initial=state, input_voltage=voltage)
    if result.status != TransientStatus.OK:
        raise ArithmeticError(result.status.name)
    return result


def monitor(models, state, schedule, high, low, tau_us):
    """Sample the live node. Keep the peak, clock and pending edges across handoffs."""
    decay = np.exp(-1/(PER_US*tau_us))
    peak, tick, events, edges = 0., 0, [], []
    for ticks, voltage in schedule:
        end = tick+ticks
        while tick < end:
            reduced = len(events) % 2
            amp = models['lead' if reduced else 'bare']
            n = min(end-tick, 40*PER_US)
            trace = advance(amp, state, n, voltage)
            samples = trace.sample(RATE).output[:n]
            if len(samples) != n or not np.isfinite(samples).all():
                raise ArithmeticError('sensor')
            # Decisions take effect at the next clock edge. Never commit any
            # speculative switching after that edge, including the delay queue.
            for j, value in enumerate(samples):
                peak = max(abs(value), peak*decay)
                if peak < low if reduced else peak > high:
                    n = j+1
                    trace = advance(amp, state, n, voltage)
                    events.append(tick+n)
                    if len(events) > 12:
                        raise ArithmeticError('chatter')
                    break
            edges.extend(tick/RATE+trace.switching_times_s)
            state = trace.final_state
            tick += n
    return state, events, np.asarray(edges)


def clean_peak(idle, hz):
    # A clean reference and a ramp at the detector sample rate. No switch until
    # the first trip, so the nominal peak suffices for the no-trip criterion.
    n = int(np.ceil(2*RATE/hz))
    time = np.arange(n)/RATE
    v = .84*np.minimum(time*hz, 1.)*np.sin(2*np.pi*hz*time)
    trace = advance(idle.amp, idle._tone_states[0][0], n, np.column_stack((time, v)))
    return max(abs(trace.sample(RATE).output))


def replay(task):
    r, label, scale, load, sensor = task
    idle, models = paths(r, scale, load, sensor=sensor)
    hz = idle.branches[0].refined_frequency_hz.item()
    clean = max(clean_peak(idle, f) for f in (6000, 20000))
    tuning = scale == 1.
    phase = .25 if tuning else .73
    init = idle.amp.transient(phase/hz, initial=idle._tone_states[0][0])
    if init.status != TransientStatus.OK:
        raise ArithmeticError('phase')
    cases = [(1.5, 160, 0.), (1.1, 80, .4)] if tuning else [(2., 500, -.4), (1.15, 100, 0.)]
    thresholds = [(1., .8)] if sensor == 'reference' else [(.25, .06), (.9, .08), (1.5, .1)]
    rows = []
    for (level, width, v), sign in product(cases, (-1, 1)):
        voltage = sign*v
        points = idle.amp.solve(voltage, options=replace(idle.options, harmonics=512))
        fast = min(points.points, key=lambda p: abs(p.frequency_hz-hz))
        if not fast.stable or fast.frequency_hz < .7*hz or abs(2*fast.duty-1-voltage) > .02:
            raise ArithmeticError('wrong target')
        schedule = [(10*PER_US, 0.), (width*PER_US, sign*level), (500*PER_US, voltage)]
        for (high, low), tau in product(thresholds, (15, 30, 50)):
            row = {'label': label, 'scale': scale, 'load': load, 'sensor': sensor, 'high': high,
                   'low': low, 'tau_us': tau, 'clean_peak': clean, 'level': sign*level, 'hold_us': width,
                   'return': voltage, 'outcome': '', 'visits': 0, 'entry_us': None, 'exit_us': None,
                   'short': 0, 'rail': 0}
            rows.append(row)
            try:
                state, events, edges = monitor(models, init.final_state, schedule, high, low, tau)
                release = 10+width
                row['visits'] = (len(events)+1)//2
                row['short'] = int(np.any(np.diff(edges) < float(r['delay'])*scale))
                before = edges[edges < release*1e-6]
                row['rail'] = int(init.final_state.bridge*(-1)**len(before) == sign and
                                  (not len(before) or before[-1] < (release-5)*1e-6))
                if events:
                    row['entry_us'] = events[0]/PER_US-10
                    row['exit_us'] = events[-1]/PER_US-release
                if len(events) % 2:
                    row['outcome'] = 'BYPASS'
                    continue
                tail = advance(idle.amp, state, 500*PER_US, voltage)
                if max(abs(tail.sample(RATE).output)) > high:
                    row['outcome'] = 'RETRIP'
                else:
                    row['outcome'] = points.classify(tail, target_frequency_hz=fast.frequency_hz, rtol=.001).outcome.name
            except (ValueError, ArithmeticError) as exc:
                row['outcome'] = str(exc)
    return rows


def passed(row):
    return (row['outcome'] == 'TARGET' and int(row['rail']) and float(row['clean_peak']) <= float(row['high'])
            and (not row['entry_us'] or float(row['entry_us']) >= 0))


def report(path):
    groups = defaultdict(lambda: defaultdict(list))
    with path.open() as f:
        for row in csv.DictReader(f):
            key = row['sensor'], row['high'], row['low'], row['tau_us']
            groups[row['label']][key].append(row)
    for label, configs in groups.items():
        def rank(key, configs=configs):
            train = [v for v in configs[key] if float(v['scale']) == 1.]
            if len(train) != 12:
                raise ValueError('incomplete training panel')
            return (-sum(map(passed, train)), sum(int(v['short']) for v in train),
                    sum(int(v['visits']) for v in train), sum(float(v['exit_us'] or 0) for v in train))

        for sensor in dict.fromkeys(key[0] for key in sorted(configs, key=rank)):
            key = min((k for k in configs if k[0] == sensor), key=rank)
            test = [v for v in configs[key] if float(v['scale']) != 1.]
            if len(test) != 24:
                raise ValueError('incomplete test panel')
            print(label, key, -rank(key)[0], sum(map(passed, test)), sum(int(v['short']) for v in test),
                  sum(int(v['visits']) > 1 for v in test))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if args.report:
        report(args.source)
    else:
        multiprocessing.set_start_method('spawn')
        tasks = ((r, label, scale, load, sensor) for r, label, scale in finalists(args.source)
                 if label.endswith('light-1000') for load in (4., 8., np.inf)
                 for sensor in ['reference', 'capacitor', *(f'stage{i+1}' for i in range(len(r['forms'])))])
        run(replay, tasks, args.source.with_stem(args.source.stem+'-detector'), 14)
