"""Does the new shared detector/compensation switch matter after pruning?"""
import multiprocessing
from pathlib import Path

import numpy as np

from . import parts_check, parts_confirm
from .generation import run
from .graph_check import check
from .parts import connected
from .parts_plant import SAFE, links
from .parts_probe import prune
from .study import encode


def variants(r):
    x = np.fromstring(r['coordinates'], sep=' ')
    j, = np.flatnonzero((links(x)[:, :3] == (3, 6, SAFE)).all(axis=1))
    # Leave C and off leakage intact, with ~100 MΩ also in recovery.
    links(x)[j, 3] = np.log10(1e8-5)
    yield dict(r, arm='held_open', coordinates=encode(x))
    # Remove the device including its parasitics. Preserve the other slot indices.
    links(x)[j] = 0.
    if not connected(x):
        raise ValueError('floating pin after cut')
    yield dict(r, arm='removed', coordinates=encode(x))


def replay(task):
    r, c, patterns = task
    return check((r, c), patterns=patterns)


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    picks = parts_check.winners(Path('experiments/data/parts.csv'))
    r, = [r for r in picks if (r['arm'], r['seed']) == ('open', '8624')]
    run(replay, ((v, c, panel.PATTERNS) for v in variants(prune(r))
                 for panel in (parts_check, parts_confirm) for c in panel.CORNERS), Path('runs/parts-cut.csv'), 8)
