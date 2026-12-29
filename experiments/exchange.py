"""Compare fixed training with two rounds of adversarial load promotion."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc

from socd._files import run_directory
from socd.opt import Plant, Speaker
from socd.opt.benchmark import _csv

from .impedance import BAND
from .local_refinement import PARENTS, problem
from .pilot_validation import read
from .speakers import DATA, SCREEN

ARMS = ('fixed9', 'fixed12', 'exchange', 'margin', 'reserve')
LC = [(27e-6, 33e-6), (646e-9, 714e-9), (142.5e-9, 157.5e-9)]
DRIVER = [(.08e-3, .9e-3), (30., 150.), (1., 6.), (.75, .95), (3., 8.), (2., 30.)]
IDLE_BUFFER, RADIUS_BUFFER = 5000., .00005


def load(rating, z):
    l, c, d, *curve = z
    if len(curve) == 1:
        r = 3*rating
        return Plant(rating, l, c, d, parallel_rc=(r, 1/(2*np.pi*r*curve[0])))
    le, f, q, dc, peak, loss = curve
    return Plant(rating, l, c, d, speaker=Speaker(le*rating/4, f, q, dc, peak, loss*rating))


def gaps(result):
    c = result.constraints
    low, high = BAND.idle_frequency_range_hz
    return np.minimum(-low*c['idle_low'], -high*c['idle_high']), -c['radius_excess']


def challenge(model, point, options, seed):
    """Attack each rating and topology separately; keep both kinds of limiting load."""
    trials = []
    for rating, bounds in product((4., 8.), (LC+DRIVER, LC+[(1e3, 20e3)])):
        def attack(z, rating=rating):
            plant = load(rating, z)
            result = replace(model, plants=(plant,)).evaluate(point[None], options=options)
            idle, radius = (a.item() for a in gaps(result))
            # Unknown modes must not look like large positive margins.
            if not np.isfinite([idle, radius]).all() or (not result.feasible.item() and min(idle, radius) > 0):
                idle = radius = -np.inf
            trials.append((idle, radius, plant))
            return max(-1e6, min(idle/IDLE_BUFFER, radius/RADIUS_BUFFER))

        draws = qmc.Sobol(len(bounds), seed=seed).random_base2(3)
        draws[:, :3] = list(product((0., 1.), repeat=3))
        initial = qmc.scale(draws, *np.transpose(bounds))
        differential_evolution(attack, bounds, init=initial, maxiter=3, polish=False, rng=seed, tol=0.)
    return [min(trials, key=lambda t: t[i]) for i in (0, 1)]


def optimize(model, x, start, options, seed, *, margin=None, penalty=None, generations=4):
    low, high = np.maximum(0., x-.04), np.minimum(1., x+.04)
    base = model.evaluate(x[None], options=options)
    floor = base.objectives['audio_gain_db'].item()-1
    if not np.isfinite(floor):
        raise ValueError('parent has no finite gain on the active loads')
    trials = []

    def loss(batch):
        points = batch.T
        result = model.evaluate(points, options=options)
        idle, radius = gaps(result)
        gain = result.objectives['audio_gain_db']
        excess = result.objectives['distortion_db']
        valid = result.feasible & (gain >= floor)
        cost = excess.copy()
        if margin is not None:
            hz, gap = margin
            cost += 5*(np.maximum(0., 1-idle/hz) + np.maximum(0., 1-radius/gap))
        if penalty:
            for i in np.flatnonzero(valid):
                cost[i] += penalty(points[i])
        trials.extend((cost[i], points[i].copy(), excess[i], idle[i], radius[i]) for i in np.flatnonzero(valid))
        return np.where(valid, cost, 1000.)

    init = low + qmc.Sobol(len(x), seed=seed).random_base2(4)*(high-low)
    init[0] = start
    if not np.array_equal(start, x):
        init[1] = x
    differential_evolution(loss, list(zip(low, high, strict=True)), init=init, maxiter=generations-1,
                           updating='deferred', vectorized=True, polish=False, rng=seed, tol=0.)
    if not trials:
        raise ValueError('no eligible point on the active loads')
    return min(trials, key=lambda t: t[0])


def search(task):
    row, arm, backend = task
    model = problem(row, arm == 'fixed12')
    options = replace(SCREEN, backend=backend)
    x = start = np.array(json.loads(row['coordinates']))
    history = []
    margin = {'margin': (IDLE_BUFFER, RADIUS_BUFFER), 'reserve': (20e3, .00015)}.get(arm)
    for step in range(3):
        _, start, score, idle, radius = optimize(model, x, start, options, 981+step, margin=margin)
        history.append({'parent': row['design'], 'arm': arm, 'step': step, 'plants': len(model.plants),
                        'coordinates': json.dumps(start.tolist()), 'estimate_db': score, 'idle_gap_hz': idle,
                        'radius_gap': radius, 'added': ''})
        if step < 2 and (arm == 'exchange' or margin is not None):
            worst = challenge(model, start, options, 991+step)
            added = tuple(dict.fromkeys(p for _, _, p in worst if p not in model.plants))
            history[-1]['added'] = json.dumps([asdict(p) for p in added])
            model = replace(model, plants=model.plants+added)
    return history


def run(search, tasks, path, workers):
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        rows = []
        for history in pool.map(search, tasks):
            rows.extend(history)
            _csv(path, rows)
            print(history[-1]['parent'], history[-1]['arm'], history[-1]['estimate_db'], flush=True)


def arguments(kind):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', dest='directory', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    run_directory(args.directory, kind, {'backend': args.backend})
    return args


if __name__ == '__main__':
    args = arguments('exchange')
    parents = {r['design']: r for r in read(DATA/'global-pilot.csv')}
    run(search, [(parents[n], arm, args.backend) for n in PARENTS for arm in ARMS],
        args.directory/'search.csv', args.workers)
