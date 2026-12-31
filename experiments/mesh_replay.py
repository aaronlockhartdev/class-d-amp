"""Diagnose the common clean-tone miss, without replacing any validation result."""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np

from .challenge import DEAD_US
from .generation import run
from .mesh_check import CORNERS, PATTERNS, winners
from .priorities import FIELDS
from .study_check import detector, identity
from .study_plant import system, trials


def replay(task):
    r, ns = task
    corner = next(c for c in CORNERS if c.lot == 9931)
    policy = detector(np.fromstring(r['policy'], sep=' '), corner)
    x = np.fromstring(r['coordinates'], sep=' ')
    plant = system(r['forms'], r['arch'], x, corner, float(r['trim']), ns)
    patterns = [(*PATTERNS[6][:-1], phase) for phase in (PATTERNS[6][-1], *np.arange(8)/8)]
    _, values, passed = trials(plant, corner, patterns, policy, len(r['forms']), dead_us=DEAD_US)
    return [dict(**identity(r, corner), ns=ns, actual_ns=plant[-1]*1e3, phase=p[-1], passed=int(ok),
                 **dict(zip(FIELDS, v, strict=True))) for p, v, ok in zip(patterns, values, passed, strict=True)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    selected = [r for r in winners(args.source) if r['forms'] == 'LFF' and
                (r['seed'] == '8624' or (r['arm'], r['seed']) == ('diverse', '8625'))]
    run(replay, ((r, ns) for r in selected for ns in (2.5, 1.25, .625, .3125, .15625)),
        args.source.with_stem('mesh-replay'), 12)
