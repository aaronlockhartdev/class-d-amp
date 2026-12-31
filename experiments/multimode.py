"""Compare clip-only comparator paths on frozen, mode-count-blind finalists."""
import argparse
import multiprocessing
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from socd.sim import Amplifier, TransientStatus

from .carrier import BANDS, circuit
from .carrier_check import finalists
from .directed_growth import TIMEOUT, clip_state
from .generation import run
from .generation_check import OPTIONS

POLICIES = [('bare', 0), *product(('lead', 'current'), (20, 60, 120))]
PANEL = ((1.5, 160, .25),)
EXTRA = ((1.1, 80, .07), (2., 500, .78))


def paths(r, scale, load, *, sensor=None):
    _, kind, ceiling = r['arm'].split('-')
    x = np.fromstring(r['coordinates'], sep=' ')
    delay = float(r['delay'])*scale
    a, b, c = circuit(r['forms'], kind, x[None], load, float(r['trim']))
    if sensor is not None:
        # The observer stays wired to the same physical node during bypass.
        # State 1 is the filter capacitor; stage outputs precede their RC states.
        c[0, 1] = 0.
        c[0, 1, -1] = -1.
        if sensor == 'capacitor':
            c[0, 1, 1] = 1.
        elif sensor != 'reference':
            stage = int(sensor.removeprefix('stage'))
            if not 1 <= stage <= len(r['forms']):
                raise ValueError('invalid stage tap')
            c[0, 1, 2*stage-r['forms'][:stage-1].count('R')] = 1.
    # All states continue to evolve. Switch only the high-impedance comparator tap.
    def make(obs):
        return Amplifier(a[0], b[0], obs[:, :-2], obs[:, -2:], delay)

    if r['forms'][0] != 'L':
        raise ValueError('first stage must be lead')
    models = {'bare': make(c[0])}
    for path in ('lead', 'current'):
        obs = c[0].copy()
        obs[0] = 0
        if path == 'lead':
            obs[0, 2] = 1  # first op amp, bypass the rest
        else:
            # Ideal inductor current sense, 0.5 V/A. Overdrive the reference
            # by 25% on the fallback path so 1.1 still holds a 4 ohm load.
            obs[0, :2] = .5, 1.
        obs[0, -1] = -1.25 if path == 'current' else -1.
        models[path] = make(obs)
    target = sum(BANDS[int(ceiling)])/2
    opts = replace(OPTIONS, harmonics=1500)
    idle = models['bare'].at_idle(target_frequency_hz=target, options=opts)
    return idle, models


def trial(idle, models, level, hold_us, phase, path, linger_us):
    # Ideal |reference| > 1 detector with retriggerable off-delay. For one
    # rectangular pulse the only detector transitions are onset and release.
    amp = idle.amp
    fallback = models[path] if abs(level) > 1 else amp
    state, rail = clip_state(amp, idle, fallback, level, hold_us*1e-6, phase)
    linger = linger_us*1e-6 if fallback is not amp else 0.
    peak = 0.
    if linger:
        trace = fallback.transient(linger, input_voltage=0., initial=state)
        if trace.status != TransientStatus.OK:
            raise ArithmeticError('handoff')
        peak = np.max(trace.frequency_hz, initial=0.)
        state = trace.final_state
    outcome = amp.recovery(idle.branches[0], [0.], duration=TIMEOUT-linger, initial=state, rtol=1e-3)
    if outcome.status[0] != TransientStatus.OK:
        raise ArithmeticError('release')
    return int(rail), linger_us+outcome.confirmation_s[0]*1e6, peak


def replay(task):
    (r, label, scale), load, panel, policies = task
    idle, models = paths(r, scale, load)
    amp = idle.amp
    hz = idle.branches[0].refined_frequency_hz.item()
    # Post-hoc inventory only, never used to rank, select or modify a policy.
    others = [b.refined_frequency_hz.item() for b in amp.loop.solve(options=idle.options).branches
              if b.stable.item() and abs(b.refined_frequency_hz.item()/hz-1) > .001]
    start = amp.recovery(idle.branches[0], [0.], duration=TIMEOUT, initial='rest', rtol=1e-3)
    rows = []
    for (level, hold, phase), sign, (path, linger) in product(panel, (-1, 1), policies):
        row = {'label': label, 'step': r['step'], 'load': load, 'scale': scale, 'hz': hz,
               'other_hz': ' '.join(map(str, others)), 'startup_us': start.confirmation_s[0]*1e6,
               'level': sign*level, 'hold_us': hold, 'phase': phase, 'path': path, 'linger_us': linger,
               'status': 'ok', 'rail': 0, 'us': None, 'fallback_peak_hz': None}
        try:
            row['rail'], row['us'], row['fallback_peak_hz'] = trial(
                idle, models, sign*level, hold, phase, path, linger)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            row['status'] = str(exc)
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--extra', action='store_true')
    group.add_argument('--timing', action='store_true')
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    if args.timing:
        panel, policies, suffix = PANEL+EXTRA, [('lead', 160)], '-timing'
    else:
        panel = EXTRA if args.extra else PANEL
        policies, suffix = POLICIES, '-extra' if args.extra else '-recovery'
    tasks = product(finalists(args.source), (4., 8., np.inf), [panel], [policies])
    run(replay, tasks, args.source.with_stem(args.source.stem+suffix), 14)
