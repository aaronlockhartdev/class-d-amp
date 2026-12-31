"""Frozen after specifying the component search; never imported by the optimizer."""
import argparse
import csv
import multiprocessing
from functools import partial
from pathlib import Path

import numpy as np

from .generation import run
from .graph_check import Corner, audio, check
from .parts import ARCH, ARMS, SEEDS, STEPS, N, connected

CORNERS = tuple(Corner(r, scale=d) for r in (4., 8., np.inf) for d in (.95, 1., 1.05)) + (
    Corner(4., 120e-6, .95, 10511), Corner(8., 320e-6, 1.05, 10512),
    Corner(4., 450e-6, 1.05, 10513), Corner(np.inf, scale=.95, lot=10514))
PATTERNS = (
    ('step', 1.08, 86., -.7, .15), ('step', -1.92, 435., .72, .62),
    ('step', -1.54, 201., 0., .35), ('step', 1.39, 271., .38, .79),
    ('burst', -1.55, 343., -.72, .23), ('two', 1.49, 325., .74, .78),
    ('clean', .84, 218., .84, .55), ('two', -.84, 229., -.84, .96))


def winners(source, *, arms=ARMS, seeds=SEEDS, steps=STEPS, draws=N, arch=ARCH):
    remaining = {(arm, s, j) for s in seeds for arm in arms for j in range(steps)}
    picks = {}
    with source.open() as file:
        for r in csv.DictReader(file):
            k = r['arm'], int(r['seed'])
            batch = (*k, int(r['step']))
            if batch not in remaining or int(r['draws']) != draws or r['arch'] != arch:
                raise ValueError('invalid search batch')
            remaining.remove(batch)
            if not r['loss']:
                continue
            x = np.fromstring(r['coordinates'], sep=' ')
            if not connected(x) or int(r['channels']) != x[-1] or r['forms'] != 'A'*int(x[-1]):
                raise ValueError('invalid netlist')
            if k not in picks or float(r['loss']) < float(picks[k]['loss']):
                picks[k] = r
    if remaining:
        raise ValueError('missing batches')
    return list(picks.values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    picks = winners(args.source)
    print(len(picks), 'frozen finalists', flush=True)
    run(partial(check, patterns=PATTERNS), ((r, c) for r in picks for c in CORNERS),
        args.source.with_stem('parts-check'), 12)
    run(partial(audio, patterns=PATTERNS), ((r, 'own', np.fromstring(r['coordinates'], sep=' ')) for r in picks),
        args.source.with_stem('parts-audio'), 12)
