"""Replay frozen winners with the same trim at nine delay/load combinations."""
import argparse
import multiprocessing
from functools import partial
from pathlib import Path

import numpy as np

from .active_check import verify, winners
from .carrier import BANDS, SCALES, model
from .generation import run

GRID = np.linspace(.08, .5, 85)


def trace(branch, delay):
    hz = branch.refined_frequency_hz
    # Withhold odd half-steps, then compare to linear interpolation from neighbours.
    residual = (hz[::2][1:]+hz[::2][:-1])/(2*hz[1::2])-1
    step = np.max(abs(np.diff(np.log(hz))))
    error = max(abs(residual))
    width = min(branch.duties/hz)
    return {'min_hz': min(hz), 'max_hz': max(hz), 'step_log': step, 'midpoint_error': error,
            'smooth': int(step <= .10 and error <= .01), 'pulse_ns': width*1e9, 'spare_ns': (width-delay)*1e9,
            'sweep_hz': ' '.join(f'{v:.2f}' for v in hz)}


def replay(task, *, multimode=False):
    r, label, scale = task
    _, kind, ceiling = r['arm'].split('-')
    shifted = dict(r, delay=float(r['delay'])*scale, shunt=0)

    def build(forms, *args, **kwargs):
        return model(forms, kind, *args, **kwargs)

    band = BANDS[int(ceiling)]
    rows = verify((shifted, label), build=build, grid=GRID, band=band, diagnostic=trace,
                  target=sum(band)/2 if multimode else None)
    for row in rows:
        row['scale'] = scale
        for key in ('min_hz', 'max_hz', 'step_log', 'midpoint_error', 'smooth', 'pulse_ns', 'spare_ns', 'sweep_hz'):
            row.setdefault(key, None)
    return rows


def finalists(source):
    best = {}
    for r, label in winners(source):
        if r['arm'] not in best or float(r['score']) < float(best[r['arm']][0]['score']):
            best[r['arm']] = r, label
    for r, label in best.values():
        for scale in SCALES:
            yield r, label, scale


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--multimode', action='store_true')
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    worker = partial(replay, multimode=args.multimode)
    run(worker, finalists(args.source), args.source.with_stem(args.source.stem+'-check'), 14)
