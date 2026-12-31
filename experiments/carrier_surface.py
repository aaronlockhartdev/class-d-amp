"""Look for mode jumps between the original corner samples on standard finalists."""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np

from .carrier import BANDS, model
from .carrier_check import finalists, trace
from .generation import run
from .generation_check import OPTIONS

DUTIES = np.linspace(.08, .5, 169)
SCALES = np.linspace(.95, 1.05, 11)
CONDUCTANCE = np.linspace(0., .25, 9)


def surface(task):
    row, label = task
    _, kind, ceiling = row['arm'].split('-')
    band = BANDS[int(ceiling)]
    x = np.fromstring(row['coordinates'], sep=' ')
    hz = np.zeros((len(SCALES), len(CONDUCTANCE), len(DUTIES)))
    result = {'label': label, 'passed': 0, 'min_khz': None, 'max_khz': None, 'spare_ns': None,
              'duty_error': None, 'delay_error': None, 'load_error': None}
    spare = np.inf
    for i, scale in enumerate(SCALES):
        delay = float(row['delay'])*scale
        for j, g in enumerate(CONDUCTANCE):
            load = 1/g if g else np.inf
            amp = model(row['forms'], kind, x, delay, load, float(row['trim']))
            branches = amp.loop.solve(DUTIES, options=OPTIONS).branches
            if len(branches) != 1 or not np.array_equal(branches[0].duties, DUTIES):
                continue
            branch = branches[0]
            freq = branch.refined_frequency_hz
            diag = trace(branch, delay)
            if not (branch.stable.all() and band[0] <= freq[-1] <= band[1] and diag['smooth']):
                continue
            result['passed'] += 1
            hz[i, j] = freq
            spare = min(spare, diag['spare_ns'])
    if result['passed'] == len(SCALES)*len(CONDUCTANCE):
        result.update(min_khz=hz.min()/1e3, max_khz=hz.max()/1e3, spare_ns=spare)
        for axis, key in enumerate(('delay_error', 'load_error', 'duty_error')):
            f = np.moveaxis(hz, axis, 0)
            result[key] = np.max(abs((f[:-2:2]+f[2::2])/(2*f[1::2])-1))
    return [result]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('runs'))
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    tasks = [(r, label) for name in ('carrier', 'damping', 'limited')
             for r, label, scale in finalists(args.folder/f'{name}.csv')
             if scale == 1 and r['arm'].startswith('standard-')]
    run(surface, tasks, args.folder/'carrier-surface.csv', 11)
