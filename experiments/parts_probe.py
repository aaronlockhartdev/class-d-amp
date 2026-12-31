"""Post-selection diagnostics: an orphan amplifier and near-miss time resolution."""
import multiprocessing
from functools import partial
from pathlib import Path

import numpy as np

from .challenge import DEAD_US
from .generation import run
from .graph_check import audio, check
from .parts import connected
from .parts_check import CORNERS, PATTERNS, winners
from .parts_plant import PINS, links
from .parts_report import unused
from .priorities import FIELDS
from .study import encode
from .study_check import detector, identity
from .study_plant import system, trials


def prune(r):
    x = np.fromstring(r['coordinates'], sep=' ')
    if unused(x) != [2] or r['forms'] != 'AAAA':
        raise ValueError('expected the isolated second amplifier of open 8624')
    a = links(x)
    pins = a[:, :2]
    a[np.isin(pins, (PINS+3, PINS+4, -6)).any(axis=1)] = 0
    pins[pins < -6] += 1
    pins[pins > PINS+4] -= 2
    x[-1] -= 1
    if not connected(x):
        raise ValueError('invalid cut')
    return dict(r, arm='pruned', channels='3', forms='AAA', coordinates=encode(x))


def replay(task):
    r, corner, index, ns = task
    x = np.fromstring(r['coordinates'], sep=' ')
    p = detector(np.fromstring(r['policy'], sep=' '), corner)
    plant = system(r['forms'], r['arch'], x, corner, float(r['trim']), ns)
    _, values, passed = trials(plant, corner, [PATTERNS[index]], p, len(r['forms']), dead_us=DEAD_US, wired=True)
    return [dict(**identity(r, corner), pattern=index, ns=ns, actual_ns=plant[-1]*1e3, passed=int(passed[0]),
                 **dict(zip(FIELDS, values[0], strict=True)))]


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    path = Path('runs/parts.csv')
    picks = {(r['arm'], r['seed']): r for r in winners(path)}
    cut = prune(picks['open', '8624'])
    run(partial(check, patterns=PATTERNS), ((cut, c) for c in CORNERS), path.with_stem('parts-pruned'), 6)
    run(partial(audio, patterns=PATTERNS), [(cut, 'own', np.fromstring(cut['coordinates'], sep=' '))],
        path.with_stem('parts-pruned-audio'), 1)
    cases = [('8624', CORNERS[9], 6), ('8625', CORNERS[8], 1), ('8625', CORNERS[11], 0)]
    run(replay, ((picks['fixed', seed], c, i, ns) for seed, c, i in cases
                 for ns in (2.5, 1.25, .625, .3125, .15625)), path.with_stem('parts-replay'), 6)
