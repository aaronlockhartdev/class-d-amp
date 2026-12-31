"""Frozen held-out panel for the variable-topology study. Never imported by search."""
import argparse
import multiprocessing
from functools import partial
from pathlib import Path

import numpy as np

from .generation import run
from .graph_check import Corner, audio, check, freeze
from .mesh import ARMS, STEPS, N

CORNERS = tuple(Corner(r, scale=d) for r in (4., 8., np.inf) for d in (.95, 1., 1.05)) + (
    Corner(4., 110e-6, .95, 9931), Corner(8., 330e-6, 1.05, 9932),
    Corner(4., 460e-6, 1.05, 9933), Corner(np.inf, scale=.95, lot=9934))
PATTERNS = (
    ('step', -1.11, 83., .7, .17), ('step', 1.89, 427., -.71, .53),
    ('step', 1.52, 205., 0., .33), ('step', -1.41, 275., -.37, .68),
    ('burst', 1.54, 339., .73, .19), ('two', -1.46, 311., -.72, .81),
    ('clean', -.84, 219., -.84, .46), ('two', .84, 234., .84, .97))


def winners(path):
    return freeze(path, arms=ARMS, steps=STEPS, draws=N)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    picks = winners(args.source)
    print(len(picks), 'frozen finalists', flush=True)
    run(partial(check, patterns=PATTERNS), ((r, c) for r in picks for c in CORNERS),
        args.source.with_stem('mesh-check'), 14)
    run(partial(audio, patterns=PATTERNS), ((r, 'own', np.fromstring(r['coordinates'], sep=' ')) for r in picks),
        args.source.with_stem('mesh-audio'), 14)
