"""Search against the slew estimate, then check diverse finalists by switching simulation."""
import argparse
import csv
import gzip
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import moocore
import numpy as np
from scipy.stats import spearmanr

from socd._files import output
from socd.opt import DEFAULT_OPTIONS, Architecture, Space
from socd.opt.search import Search
from socd.opt.verify import switching
from socd.sim import Characteristics

from .convergence import study

SPACES = {
    'voltage6': Space(6, reference='comparator'), 'voltage10': Space(10, reference='comparator'),
    'mixed6': Space(6, 'mixed', reference='comparator'),
    'inductor': Architecture('v-r-r+i-r-r', reference='comparator'),
    'bridge': Architecture('v-r-r+u-r-r', reference='comparator'),
    'integrator': Architecture('v-ir-rr'), 'coupled': Architecture('v-ir-rr@all'),
    'parallel': Architecture('v-r-r+v-c-c', reference='comparator'),
}


def problem(name):
    return replace(study(6), space=SPACES[name])


def static_score(p, x, options):
    # Historical control only: suppress all rate-dependent terms for this isolated experiment.
    def zero_rates(result):
        return np.zeros((*np.atleast_2d(result.sweep.duties).shape, 6))

    with patch.object(Characteristics, "_slew", property(zero_rates)):
        return p.evaluate(x, options=options)


def check(task):
    p, point = task
    return switching(p.space, point, p.plants[0], p.requirements, measurements=p.measurements)


def search(name, method, seed, estimator, options, pool):
    p = problem(name)
    algorithm = Search(p, method, seed=seed, population=64)
    for _ in range(12):
        x = algorithm.ask()
        evaluation = static_score(p, x, options) if estimator == "static" else p.evaluate(x, options=options)
        algorithm.tell(x, evaluation)
    return verify(p, algorithm.front.shortlist(12), options, pool)


def verify(p, x, options, pool):
    if not len(x):
        return []
    static = static_score(p, x, options)
    slew = p.evaluate(x, options=options)
    fine = p.evaluate(x, mode='adaptive', options=replace(
        options, harmonics=1500, cuda_workspace_mib=1024))
    checks = pool.map(check, [(p, point) for point in x])
    rows = []
    for i, obs in enumerate(checks):
        rows.append({
            'static': static.objectives['distortion_db'][i], 'slew': slew.objectives['distortion_db'][i],
            'adaptive': fine.objectives['distortion_db'][i], 'passed': int(fine.feasible[i]),
            'gain': fine.objectives['audio_gain_db'][i], 'status': obs['status'],
            'measured': p.measurements.distortion(obs['thd_db'], obs['imd_db']),
            'coordinates': ' '.join(map(str, x[i])),
        })
    return rows


def paired_progress(rows):
    """Compare the verified shortlists from equal budgets, not their predicted fronts."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r['family'], r['method'], r['seed']][r['estimator']].append(
            [float(r['measured']), float(r['gain'])])
    bounds = np.array(list(study(6).scales.values()))

    def volume(values):
        cost = (values - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        return moocore.hypervolume(cost, ref=np.ones(2))

    changes = [volume(g['slew']) - volume(g['static']) for g in groups.values() if len(g) == 2]
    if changes:
        delta = np.array(changes)
        print('paired shortlist HV: wins/ties/losses', sum(delta > 1e-8), sum(abs(delta) <= 1e-8),
              sum(delta < -1e-8), 'median change', round(np.median(delta), 4))


def report(rows):
    models = ('static', 'slew', 'adaptive')
    eligible = [r for r in rows if r['status'] == 'ok' and int(r['passed'])]
    # A coarse scan can be inconclusive even when adaptive analysis succeeds.
    valid = [r for r in eligible if all(np.isfinite(float(r[m])) for m in models)]
    print('checked', len(rows), 'eligible', len(eligible), 'paired', len(valid))
    for family in (*SPACES, 'all'):
        subset = [r for r in valid if family == 'all' or r['family'] == family]
        if not subset:
            continue
        groups = defaultdict(list)
        for i, r in enumerate(subset):
            groups[r['family'], r['method'], r['seed'], r['estimator'], r['load']].append(i)
        choices = [idx for idx in groups.values() if len(idx) > 1]
        print(family, len(subset), 'nontrivial shortlists', len(choices))
        y = np.array([float(r['measured']) for r in subset])
        for model in models:
            x = np.array([float(r[model]) for r in subset])
            losses = [y[idx][x[idx].argmin()] - y[idx].min() for idx in choices]
            rho = spearmanr(x, y).statistic if np.ptp(x) and np.ptp(y) else np.nan
            print(model, 'abs p50/p95/max', np.quantile(abs(x-y), [.5, .95, 1]).round(4),
                  'rho', round(rho, 4), 'pass changes', sum((x <= 0) != (y <= 0)),
                  'misses', np.count_nonzero(losses), 'max regret', round(max(losses, default=np.nan), 4))
    if all(float(r['load']) == 4 for r in rows):
        paired_progress(eligible)


def collect(saved, options, pool):
    loads = (4.,) if saved is None else (3., 6.)
    for seed, method, name, estimator in product((941, 942), ('nsga2', 'cmaes'), SPACES, ('slew', 'static')):
        key = {'family': name, 'method': method, 'seed': seed, 'estimator': estimator}
        for load in loads:
            if saved is None:
                rows = search(name, method, seed, estimator, options, pool)
            else:
                x = [np.fromstring(r["coordinates"], sep=" ") for r in saved
                     if all(r[k] == str(v) for k, v in key.items())]
                base = problem(name)
                tests = replace(base.measurements, thd=((3e3, .65), (7e3, .65)),
                                imd_tones=(17e3, 19e3), imd_levels=(.3,))
                plant = replace(base.plants[0], load_ohm=load)
                p = replace(base, plants=(plant,), measurements=tests)
                rows = verify(p, np.array(x), options, pool)
            print(seed, method, name, estimator, load, len(rows), flush=True)
            for row in rows:
                yield {**key, 'load': load, **row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--workers', type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--retest', type=Path, help='check saved finalists at 3 and 6 ohms with different tones')
    args = parser.parse_args()
    if args.run or args.retest:
        if args.out is None:
            parser.error('specify a new CSV path for the results')
        saved = None
        if args.retest:
            with args.retest.open() as original:
                saved = list(csv.DictReader(original))
        options = replace(DEFAULT_OPTIONS, backend=args.backend)
        with (output(args.out, force=args.force) as temp, temp.open('w', newline='') as file,
              ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool):
            writer = None
            for row in collect(saved, options, pool):
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
        print(f'Saved {args.out}')
    if args.out:
        with args.out.open() as file:
            report(list(csv.DictReader(file)))
    else:
        with gzip.open(Path(__file__).with_name('data') / 'slew.csv.gz', 'rt') as file:
            records = list(csv.DictReader(file))
        for nominal in (True, False):
            report([r for r in records if (float(r['load']) == 4) == nominal])


if __name__ == '__main__':
    main()
