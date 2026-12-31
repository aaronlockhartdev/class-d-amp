"""New lots and onset phases for the pruned circuit only. No tuning or ranking."""
import multiprocessing
from functools import partial
from pathlib import Path

import numpy as np

from .generation import run
from .graph_check import Corner, check
from .parts_check import winners
from .parts_probe import prune

# Balance four load types and both delay extremes across 32 different component lots.
CORNERS = tuple(Corner(r, h, d, 10701+8*i+2*j+k)
                for i in range(4)
                for j, (r, h) in enumerate(((4., 0.), (4., 125e-6), (8., 325e-6), (np.inf, 0.)))
                for k, d in enumerate((.95, 1.05)))
PATTERNS = (
    ('step', -1.09, 91., .69, .18), ('step', 1.91, 453., -.73, .66),
    ('step', 1.48, 187., 0., .41), ('step', -1.37, 292., -.42, .82),
    ('burst', 1.52, 336., .74, .27), ('two', -1.47, 334., -.71, .75),
    ('clean', -.84, 221., -.84, .57), ('two', .84, 231., .84, .95))


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    picks = winners(Path('experiments/data/parts.csv'))
    r, = [r for r in picks if (r['arm'], r['seed']) == ('open', '8624')]
    cut = prune(r)
    run(partial(check, patterns=PATTERNS), ((cut, c) for c in CORNERS), Path('runs/parts-confirm.csv'), 8)
