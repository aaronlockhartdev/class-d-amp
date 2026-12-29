"""Equal-budget local probes around archived 4–8 Ω designs; no live search inputs."""
import argparse
import functools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc

from socd._files import run_directory
from socd.opt.benchmark import _csv

from .convergence import study
from .global_pilot import envelope
from .impedance import BAND
from .pilot_fidelity import score, shortlist
from .pilot_modes import capture
from .pilot_validation import measure, read, scan
from .representations import space
from .speakers import SCREEN, holdout

PARENTS = ('6-broad-952-moead-0', '8-current-951-nsga2-1', '6-ideal-951-moead-0',
           '8-leaky-952-moead-2', '10-current-951-moead-2', '6-independent-952-moead-0')
METHODS = ('sobol', 'de', 'cma', 'cobyqa', 'lbfgsb')
BUDGET, SEED = 128, 971


def problem(row, promote):
    n = int(row['order'])
    train, other, _ = envelope()
    if promote:
        # Greedy cover of the baseline picks' failures on the original 109 plants only.
        grid = train + other
        train += tuple(grid[i] for i in (46, 14, 42))
    return replace(study(n), space=space(n, row['family']), plants=train, requirements=BAND)


def refine(task):
    row, method, promote = task
    model = problem(row, promote)
    x = np.array(json.loads(row['coordinates']))
    low, high = np.maximum(0., x-.04), np.minimum(1., x+.04)
    bounds = list(zip(low, high, strict=True))
    base = model.evaluate(x[None], options=SCREEN)
    initial = base.objectives['distortion_db'].item()
    floor = base.objectives['audio_gain_db'].item() - 1
    assert base.feasible.item()
    if not promote:
        assert abs(initial-float(row['estimate_db'])) < 1e-5
    trials = []

    class BudgetReached(Exception):
        pass

    def loss(points):
        if len(trials) >= BUDGET:
            raise BudgetReached
        batch = np.atleast_2d(points)[:BUDGET-len(trials)]
        result = model.evaluate(batch, options=SCREEN)
        excess = result.objectives['distortion_db']
        gain = result.objectives['audio_gain_db']
        ok = result.feasible & (gain >= floor)
        trials.extend(zip(excess, gain, ok, batch.copy(), strict=True))
        # A hard screen failure is worse than any feasible parent; guide small gain deficits back.
        cost = np.where(result.feasible, excess + 10*np.maximum(0., floor-gain), 100.)
        return cost if np.ndim(points) == 2 else cost.item()

    if method in ('sobol', 'de'):
        net = qmc.Sobol(len(x), seed=SEED).random_base2(7)
        draws = low + net*(high-low)
        if method == 'sobol':
            loss(draws)
        else:
            differential_evolution(lambda z: loss(z.T), bounds, init=draws[:16], x0=x, maxiter=7,
                                   updating='deferred', vectorized=True, polish=False, rng=SEED, tol=0.)
    elif method == 'cma':
        import cma
        es = cma.CMAEvolutionStrategy(x, .012, {'seed': SEED, 'popsize': 16, 'bounds': [low, high], 'verbose': -9})
        for _ in range(8):
            points = es.ask()
            es.tell(points, loss(points))
    else:
        try:
            if method == 'cobyqa':
                minimize(loss, x, method='COBYQA', bounds=bounds, options={'maxfev': BUDGET, 'initial_tr_radius': .01})
            else:
                minimize(loss, x, method='L-BFGS-B', bounds=bounds, options={'eps': 1e-5})
        except BudgetReached:
            pass
    assert 0 < len(trials) <= BUDGET
    valid = [t for t in trials if t[2]]
    best, gain, _, point = min([(initial, floor+1, True, x), *valid], key=lambda t: t[0])
    assert (point >= low-1e-12).all() and (point <= high+1e-12).all()
    return {'parent': row['design'], 'method': method, 'evaluations': len(trials), 'eligible': len(valid),
            'improvement_db': initial-best, 'excess_db': best, 'gain_db': gain, 'coordinates': json.dumps(point.tolist())}


def audit(pool, parents, results, directory):
    train, other, _ = envelope()
    fresh = tuple(holdout((4., 8.), seed=1427))
    plants = train + other + fresh
    # Keep one more independent draw out of promotion and switching selection.
    extra = tuple(holdout((4., 8.), seed=1428))
    grid = plants + extra
    assert len(set(grid)) == len(grid)
    groups = []
    for name in PARENTS:
        parent = parents[name]
        rows = [parent, *(r for r in results if r['parent'] == name)]
        assert len(rows) == 1 + len(METHODS)
        groups.append([{'design': name+'/'+(r['method'] if i else 'parent'), 'order': int(parent['order']),
                        'family': parent['family'], 'coordinates': r['coordinates']} for i, r in enumerate(rows)])
    jobs = [(group, i, p, 'cpu') for group in groups for i, p in enumerate(grid)]
    checks = {d['design']: [] for group in groups for d in group}
    for batch in pool.map(functools.partial(scan, predict=True), jobs):
        for row in batch:
            checks[row['design']].append(row)
    _csv(directory/'scans.csv', [c for group in checks.values() for c in group])

    def simulate(selection):
        tasks = [(d, grid[i]) for d, i in selection]
        return [dict(r, design=d['design'], plant=i)
                for (d, i), r in zip(selection, pool.map(measure, tasks), strict=True)]

    selected = []
    for group in groups:
        for design in group:
            rows = checks[design['design']]
            assert [c['plant'] for c in rows] == list(range(len(grid)))
            primary = rows[:len(plants)]
            if not any(c['failed'] for c in primary):
                loaded = [c for c in primary if c['status'] == 'unmeasured']
                selected.extend((design, c['plant']) for c in shortlist(loaded, 2))
    measured = simulate(selected)
    _csv(directory/'samples.csv', measured)

    improved = {r['parent']+'/'+r['method'] for r in results if float(r['improvement_db']) > 0}
    confirm = []
    for group in groups:
        for d in group:
            name = d['design']
            samples = [r for r in measured if r['design'] == name]
            if name in improved and samples and all(s['status'] == 'ok' for s in samples) and max(score(samples)) <= 0:
                confirm.extend((d, i) for i, p in enumerate(plants) if p.load_ohm is not None)
    if confirm:
        _csv(directory/'full.csv', simulate(confirm))
        finalists = {d['design']: d for d, _ in confirm}
        _csv(directory/'capture.csv', list(pool.map(capture, finalists.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', dest='directory', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--promote', action='store_true', help='also train on three limiting pilot loads')
    args = parser.parse_args()
    run_directory(args.directory, 'local-refinement', {'promote': args.promote})
    parents = {r['design']: r for r in read(Path(__file__).parent/'data/global-pilot.csv')}
    tasks = [(parents[name], m, args.promote) for m in METHODS for name in PARENTS]
    with ProcessPoolExecutor(args.workers) as pool:
        results = []
        for r in pool.map(refine, tasks):
            results.append(r)
            print(r['parent'], r['method'], r['evaluations'], r['eligible'], round(r['improvement_db'], 3), flush=True)
            _csv(args.directory/'local.csv', results)
        audit(pool, parents, results, args.directory)


if __name__ == '__main__':
    main()
