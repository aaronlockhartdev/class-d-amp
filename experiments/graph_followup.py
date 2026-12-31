"""Exploratory reuse of the panel: restore error drive and isolate the 8626 return."""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np

from .generation import run
from .graph import metrics, wires
from .graph_check import CORNERS, audio, check, freeze, paths
from .study import encode


def followups(winners):
    for r in winners:
        for _, name, x in paths(r):
            if name == 'error':
                yield dict(r, arm='restore', coordinates=encode(x))
        if (r['arm'], r['seed'], r['forms']) != ('graph', '8626', 'LFF'):
            continue
        for label, remove in [('no_return', [1]), ('return_only', [0, 2]), ('plain', [0, 1, 2])]:
            y = np.fromstring(r['coordinates'], sep=' ')
            wires(y, 3)[remove, :5] = 0.
            yield dict(r, arm=label, coordinates=encode(y))


def calibrate(r):
    x = np.fromstring(r['coordinates'], sep=' ')
    m = metrics(r['forms'], r['arch'], x[None])[0]
    return dict(r, trim=m[-1], mohm=m[4], reject_db=m[5])


def replay(task):
    r, _ = task
    row, = check(task)
    return [dict(row, trim=r['trim'], nominal_mohm=r['mohm'], nominal_reject_db=r['reject_db'])]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    picks = [calibrate(r) for r in followups(freeze(args.source))]
    run(replay, ((r, c) for r in picks for c in CORNERS), args.source.with_stem('graph-extra'), 7)
    run(audio, (next(paths(r)) for r in picks if r['arm'] != 'restore'), args.source.with_stem('graph-cuts'), 3)
