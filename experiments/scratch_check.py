"""Frozen scratch-only panel. Never import from the search."""
import multiprocessing
from functools import partial

import numpy as np

from .generation import run
from .graph_check import Corner, audio, check
from .mesh_lots import sensitivity
from .parts_check import winners
from .scratch import DRAWS, OUT, SEEDS, STEPS

CORNERS = tuple(Corner(r, scale=d) for r in (4., 8., np.inf) for d in (.95, 1., 1.05)) + (
    Corner(4., 115e-6, .95, 11101), Corner(8., 335e-6, 1.05, 11102),
    Corner(4., 460e-6, 1.05, 11103), Corner(np.inf, scale=.95, lot=11104))
PATTERNS = (
    ('step', 1.09, 89., -.71, .19), ('step', -1.93, 441., .73, .64),
    ('step', -1.53, 194., 0., .33), ('step', 1.4, 279., .39, .81),
    ('burst', -1.54, 348., -.73, .26), ('two', 1.5, 328., .73, .73),
    ('clean', .84, 224., .84, .58), ('two', -.84, 226., -.84, .92))
LOTS = (0, *range(11201, 11265))


def freeze(path):
    return winners(path, arms=('fresh',), seeds=SEEDS, steps=STEPS, draws=DRAWS)


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    picks = freeze(OUT)
    print(len(picks), 'frozen finalists from', len(SEEDS), 'seeds', flush=True)
    run(partial(check, patterns=PATTERNS), ((r, c) for r in picks for c in CORNERS), OUT.with_stem('scratch-check'), 14)
    run(partial(sensitivity, lots=LOTS), picks, OUT.with_stem('scratch-lots'), 14)
    run(partial(audio, patterns=PATTERNS), ((r, 'own', np.fromstring(r['coordinates'], sep=' ')) for r in picks),
        OUT.with_stem('scratch-audio'), 14)
