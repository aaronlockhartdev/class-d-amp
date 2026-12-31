"""Frozen validation; no imports into the evolutionary search."""
import multiprocessing
from functools import partial

import numpy as np

from .challenge import DEAD_US
from .evolution import ARMS, DRAWS, OUT, SEEDS, STEPS
from .generation import run
from .graph_check import Corner, audio, check
from .mesh_lots import sensitivity
from .parts import connected, topology
from .parts_check import winners
from .parts_plant import PINS, links
from .parts_report import reachable
from .priorities import DEVICE, simulate, stimulus
from .study import ERRORS, encode
from .study_panel import GRIDS_NS, detector
from .study_plant import system

CORNERS = tuple(Corner(r, scale=d) for r in (4., 8., np.inf) for d in (.95, 1., 1.05)) + (
    Corner(4., 135e-6, .95, 12101), Corner(8., 340e-6, 1.05, 12102),
    Corner(4., 455e-6, 1.05, 12103), Corner(np.inf, scale=.95, lot=12104))
PATTERNS = (
    ('step', 1.11, 92., -.72, .21), ('step', -1.94, 447., .74, .63),
    ('step', -1.52, 198., 0., .37), ('step', 1.41, 281., .38, .82),
    ('burst', -1.56, 345., -.71, .28), ('two', 1.51, 332., .74, .71),
    ('clean', .84, 225., .84, .59), ('two', -.84, 228., -.84, .91))
LOTS = (0, *range(12201, 12265))


def prune(x, *, loaded=False):
    """Retain all loaded nodes, even input pads of discarded amplifiers."""
    live = reachable(x, loaded=loaded)
    y = x.copy()
    a = links(y)
    pins = a[:, :2]
    a[~np.isin(pins, [i for i in live if i > 0]).any(axis=1)] = 0
    if loaded and np.any(links(x)[:, :2] == -3) and not np.any(pins == -3):
        return x.copy()  # Removing the last sensor also removes its series shunt.
    spare = sorted(set(range(5, PINS+1))-live)
    count = 0
    original = pins.copy()
    for j in range(int(x[-1])):
        output = -5-j
        pair = (PINS+2*j+1, PINS+2*j+2)
        if output in live:
            pins[original == output] = -5-count
            for i, pin in enumerate(pair):
                pins[original == pin] = PINS+2*count+1+i
            count += 1
        else:
            for pin in pair:
                if pin in live:
                    if not spare:
                        return x.copy()  # Do not delete a live pad to make the circuit fit.
                    pins[original == pin] = spare.pop()
    y[-1] = count
    if not connected(y):
        raise ValueError('invalid pruned net')
    return y


def freeze(path, *, arms=ARMS, seeds=SEEDS, steps=STEPS, arch='net:parts'):
    picks = winners(path, arms=arms, seeds=seeds, steps=steps, draws=DRAWS, arch=arch)
    for r in picks:
        x = np.fromstring(r['coordinates'], sep=' ')
        y = prune(x, loaded=arch == 'net:loaded')
        n = int(y[-1])
        r.update(original_amps=int(x[-1]), original_parts=len(topology(x)), channels=str(n), forms='A'*n,
                 coordinates=encode(y))
    return picks


def qualify(task, *, patterns=PATTERNS):
    r, corner = task
    row, = check(task, patterns=patterns)
    row.update(headroom=0, clip_by_amp='', slew_by_amp='', limit_error='')
    n = len(r['forms'])
    x = np.fromstring(r['coordinates'], sep=' ')
    policy = detector(np.fromstring(r['policy'], sep=' '), corner)
    limits = np.zeros((n, 2))
    try:
        for ns in GRIDS_NS:
            plant = system(r['forms'], r['arch'], x, corner, float(r['trim']), ns)
            for pattern in patterns[-2:]:
                case = stimulus(plant, *pattern)
                values = simulate(*case, policy, *DEVICE, n, -1, DEAD_US, wired=True, limits=limits)
                if not np.isfinite(values).all():
                    raise ArithmeticError('unresolved clean replay')
        row.update(headroom=int(not limits.any()), clip_by_amp=encode(limits[:, 0]), slew_by_amp=encode(limits[:, 1]))
    except ERRORS as exc:
        row['limit_error'] = str(exc) or type(exc).__name__
    return [row]


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    picks = freeze(OUT)
    print(len(picks), 'frozen finalists from', len(SEEDS)*len(ARMS), 'starts', flush=True)
    run(qualify, ((r, c) for r in picks for c in CORNERS), OUT.with_stem('evolution-check'), 14)
    run(partial(sensitivity, lots=LOTS), picks, OUT.with_stem('evolution-lots'), 14)
    run(partial(audio, patterns=PATTERNS), ((r, 'own', np.fromstring(r['coordinates'], sep=' ')) for r in picks),
        OUT.with_stem('evolution-audio'), 14)
