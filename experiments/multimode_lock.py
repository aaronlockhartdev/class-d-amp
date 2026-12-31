"""Classify sustained lock after restoring full feedback, including nonzero returns."""
import argparse
import multiprocessing
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from socd.sim import TransientStatus

from .carrier_check import finalists
from .directed_growth import clip_state
from .generation import run
from .multimode import EXTRA, PANEL, paths


def replay(task):
    (r, label, scale), load = task
    idle, models = paths(r, scale, load)
    amp = idle.amp
    hz = idle.branches[0].refined_frequency_hz.item()
    references = {}
    for v in (0., -.4, .4):
        solutions = amp.solve(v, options=replace(idle.options, harmonics=512))
        fast = min(solutions.points, key=lambda p: abs(p.frequency_hz-hz))
        if not fast.stable or fast.frequency_hz < .7*hz or abs(2*fast.duty-1-v) > .02:
            raise ArithmeticError(f'wrong target for {label} at {v}')
        references[v] = solutions, fast
    rows = []
    for (level, hold, phase), sign, path in product(PANEL+EXTRA, (-1, 1), ('bare', 'lead')):
        saved, rail = clip_state(amp, idle, models[path], sign*level, hold*1e-6, phase)
        linger = 160e-6 if path == 'lead' else 0.
        for v, (solutions, fast) in references.items():
            state = saved
            if linger:
                bypass = models[path].transient(linger, initial=state, input_voltage=v)
                if bypass.status != TransientStatus.OK:
                    raise ArithmeticError('handoff')
                state = bypass.final_state
            trace = amp.transient(.002-linger, initial=state, input_voltage=v)
            result = solutions.classify(trace, target_frequency_hz=fast.frequency_hz, rtol=.001)
            rows.append({'label': label, 'step': r['step'], 'load': load, 'scale': scale,
                         'level': sign*level, 'hold_us': hold, 'phase': phase, 'path': path,
                         'linger_us': linger*1e6, 'rail': int(rail), 'return': v,
                         'target_hz': fast.frequency_hz, 'outcome': result.outcome.name,
                         'last_hz': trace.frequency_hz[-1] if len(trace.frequency_hz) else None})
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    tasks = product(finalists(args.source), (4., 8., np.inf))
    run(replay, tasks, args.source.with_stem(args.source.stem+'-lock'), 14)
