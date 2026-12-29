"""Matched distortion, idle-mode and direct recovery objectives on archived parents."""
import json
from dataclasses import replace

import numpy as np

from socd.sim import TransientStatus

from .exchange import arguments, optimize, run
from .local_refinement import PARENTS, problem
from .pilot_validation import OPTIONS, read
from .speakers import DATA, SCREEN

STARTS = PARENTS[:3] + ('8-constrained-952-nsga2-1', '8-ideal-952-moead-0', '10-leaky-952-nsga2-1')
ARMS = ('distortion', 'modes', 'direct')
CLIPS = [[(0., 0.), (.5e-3, sign*2.), (.001, 0.)] for sign in (1, -1)]
VERIFY = replace(OPTIONS, harmonics=1500)


def risk(amp, arm, speaker):
    if arm == 'modes':
        branches = amp.loop.solve(options=replace(SCREEN, frequency_range_hz=(1e3, 1e6))).branches
        stable = [b.refined_frequency_hz.item() for b in branches if b.stable.item()]
        if not any(400e3 <= f <= 650e3 for f in stable):
            return 100.
        return 20. if len(stable) > 1 else 0.
    idle, = amp.at_idle(target_frequency_hz=500e3, options=VERIFY).branches
    startup = amp.recovery(idle, [0.], initial='rest', duration=.03 if speaker else .003, options=VERIFY)
    clips = amp.recovery(idle, CLIPS, initial='target', duration=.003, options=VERIFY)
    if not all(np.all(r.status == TransientStatus.OK) for r in (startup, clips)):
        return 100.
    return 10.*np.count_nonzero(~clips.recovered) + 5.*np.count_nonzero(~startup.recovered)


def search(task):
    row, arm, backend = task
    model = problem(row, True)
    x = np.array(json.loads(row['coordinates']))

    def penalty(point):
        try:
            return sum(risk(model.space.amplifier(point, p), arm, p.speaker is not None) for p in model.plants[:2])
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            return 200.

    cost, point, score, idle, radius = optimize(model, x, x, replace(SCREEN, backend=backend), 982,
                                               penalty=None if arm == 'distortion' else penalty, generations=8)
    return [{'parent': row['design'], 'arm': arm, 'coordinates': json.dumps(point.tolist()),
             'estimate_db': score, 'idle_gap_hz': idle, 'radius_gap': radius, 'penalty_db': cost-score}]


if __name__ == '__main__':
    args = arguments('recovery-search')
    parents = {r['design']: r for r in read(DATA/'global-pilot.csv')}
    run(search, [(parents[n], arm, args.backend) for n in STARTS for arm in ARMS],
        args.directory/'search.csv', args.workers)
