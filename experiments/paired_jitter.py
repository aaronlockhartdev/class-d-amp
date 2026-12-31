"""Fresh forced-entry and handoff timing stress, no autonomous detector."""
import argparse
import multiprocessing
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from .carrier import SCALES
from .generation import run
from .generation_check import OPTIONS
from .paired import TARGET, amp, delays
from .paired_check import picks, transient


def stress(task):
    (label, r), scale, load, key, hold_center = task
    forms, x = r['forms'], np.fromstring(r['coordinates'], sep=' ')
    # LFLL: only shunt stages 2 and 3. LFF retains all three switch actions.
    mask = 6 if forms == 'LFLL' else 7
    normal, safe = (amp(forms, 'same', x, load, flag, float(r['trim']), scale, mask=mask)
                    for flag in (False, True))
    idle = normal.at_idle(target_frequency_hz=TARGET, options=replace(OPTIONS, harmonics=1500))
    hz = idle.branches[0].refined_frequency_hz.item()
    rng = np.random.default_rng(key)
    rows = []
    for v in (0., .4, -.4, .75, -.75):
        target = normal.solve(v, options=replace(OPTIONS, harmonics=512))
        fast = min(target.points, key=lambda p: abs(p.frequency_hz-hz))
        if not fast.stable or abs(2*fast.duty-1-v) > .02 or fast.frequency_hz < .4*hz:
            raise ArithmeticError('wrong target')
        for sign in (-1, 1):
            phase = rng.random()
            level = rng.uniform(1.1, 2.)*sign
            hold = rng.uniform(80, 500)
            latency = rng.uniform(.05, 1.)
            us = rng.uniform(hold_center-5., hold_center+5.)
            state = idle._tone_states[0][0]
            sequence = [(normal, (3+phase)*1e6/hz, 0.), (normal, latency, level),
                        (safe, hold-latency, level), (safe, us, v), (normal, 2000-us, v)]
            edges, short, t = [], [], 0.
            for i, (model, width, command) in enumerate(sequence):
                trace = transient(model, state, width, command)
                times = t+trace.switching_times_s
                short.append(int(np.any(np.diff(np.r_[edges[-1:], times]) < delays(x)*scale)))
                edges.extend(times)
                state = trace.final_state
                t += width*1e-6
                if i == 2:
                    rail = int(state.bridge == sign and edges[-1] < t-5e-6)
            outcome = target.classify(trace, target_frequency_hz=fast.frequency_hz, rtol=.001).outcome.name
            rows.append({'label': label, 'mask': mask, 'scale': scale, 'load': load, 'seed': key,
                         'phase': phase, 'level': level, 'hold_us': hold, 'latency_us': latency,
                         'linger_us': us, 'post': v, 'rail': rail, 'final': outcome,
                         'entry_short': max(short[:3]), 'release_short': short[3], 'handoff_short': short[4]})
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--hold', type=int, choices=(40, 80, 120, 160), default=40)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    items = [p for p in picks(args.source).items() if p[0].endswith('-down-same')]
    tasks = product(items, SCALES, (4., 8., np.inf), range(8231, 8235), (args.hold,))
    suffix = '' if args.hold == 40 else f'-{args.hold}'
    run(stress, tasks, args.source.with_stem(args.source.stem+'-jitter'+suffix), 10)
