"""Recheck diverse finalists and their nearest rejected alternatives, without rerunning search."""
import argparse
import csv
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import moocore
import numpy as np

from socd._files import output as artifact
from socd._files import run_directory
from socd.opt import DEFAULT_OPTIONS
from socd.opt.benchmark import _csv
from socd.opt.search import Front
from socd.opt.verify import switching

from .convergence import METHODS, study


def select(values, count):
    """Minimization, in the study's fixed units. Keep extremes and the volume winner."""
    front = moocore.is_nondominated(values)
    ids = np.flatnonzero(front)
    scores = np.maximum(1-values[ids], 0).prod(axis=1)
    chosen = list(dict.fromkeys([ids[scores.argmax()], *ids[values[ids].argmin(axis=0)]]))
    distance = np.full(len(values), np.inf)
    for i in chosen:
        distance = np.minimum(distance, np.linalg.norm(values-values[i], axis=1))
    while len(chosen) < min(count//2, front.sum()):
        i = int(np.where(front, distance, -1).argmax())
        chosen.append(i)
        distance = np.minimum(distance, np.linalg.norm(values-values[i], axis=1))
    # Match on both objectives; cycle through anchors again for very small fronts.
    anchors = chosen.copy()
    available = ~front
    while len(chosen) < min(count, len(values)):
        if not available.any():
            available = ~available
            available[chosen] = False
        anchor = anchors[(len(chosen)-len(anchors)) % len(anchors)]
        i = int(np.where(available, np.linalg.norm(values-values[anchor], axis=1), np.inf).argmin())
        chosen.append(i)
        available[i] = False
    return np.array(chosen), front[chosen]


def sample(directory, problem):
    batches = []
    for g in range(256):
        with np.load(directory / f"screen/{g+1:06d}.npz", allow_pickle=False) as data:
            x = data['points']
            f = np.column_stack([data[f'objectives/{k}'] for k in problem.scales])
            valid = np.isfinite(f).all(axis=1)
            for key in data.files:
                if key.startswith('constraints/'):
                    v = data[key]
                    valid &= np.isfinite(v) & (v <= 0)
            batches.append(np.column_stack((g*128+np.arange(128), f, x))[valid])
    rows = np.vstack(batches)
    _, unique = np.unique(rows[:, 1:3], axis=0, return_index=True)
    rows = rows[np.sort(unique)]
    lo, hi = np.array(list(problem.scales.values())).T
    scaled = (rows[:, 1:3]-lo)/(hi-lo)
    selected, _ = select(scaled, 32)
    # Compare equal budgets on the whole screen front, not just the 32 matched designs.
    ids = np.flatnonzero(moocore.is_nondominated(scaled))
    top = ids[scaled[ids, 0].argsort(kind='stable')[:8]]
    spread = Front(ids, scaled[ids]).shortlist(8)
    chosen = np.unique(np.r_[selected, top, spread])
    flags = {k: np.isin(chosen, group) for k, group in
             [('sample', selected), ('front', ids), ('top', top), ('spread', spread)]}
    return rows[chosen], flags


def measure(job):
    order, point = job
    p = study(order)
    return switching(p.space, point, p.plants[0], p.requirements, measurements=p.measurements)


def verify(directory, output, order, seed, method, options, pool):
    name = f'{order}-{seed}-{method}'
    problem = study(order)
    samples, flags = sample(directory / name, problem)
    points = samples[:, 3:]
    # Check even failed adaptive rows; keep their rejection reasons in the audit.
    pending = [pool.submit(measure, (order, x)) for x in points]
    result = problem.evaluate(points, mode='adaptive', options=options)
    rows = []
    for i, task in enumerate(pending):
        index, distortion, gain = samples[i, :3]
        check = task.result()
        rows.append(dict(order=order, seed=seed, method=method, index=int(index),
                         **{k: int(v[i]) for k, v in flags.items()},
                         screen_db=distortion, screen_gain_db=gain, adaptive_db=result.objectives['distortion_db'][i],
                         gain_db=result.objectives['audio_gain_db'][i], feasible=int(result.feasible[i]),
                         failed=';'.join(k for k, v in result.constraints.items() if not v[i] <= 0),
                         measured_db=problem.measurements.distortion(check['thd_db'], check['imd_db']),
                         **{k: v for k, v in check.items() if k != 'order'}))
    _csv(output / f'{name}.csv', rows)
    print(name, len(rows), 'adaptive passes', result.feasible.sum(), 'on target',
          sum(r['status'] == 'ok' for r in rows), flush=True)


def metrics(rows):
    """Paired comparisons within one search, never pooling seeds or orders."""
    from scipy.stats import kendalltau, spearmanr

    valid = [r for r in rows if int(r['feasible']) and r['status'] == 'ok']
    if len(valid) < 2:
        raise ValueError('too few valid switching checks to rank')
    screen, estimate, gain, actual = np.array([
        [r[k] for k in ('screen_db', 'adaptive_db', 'gain_db', 'measured_db')] for r in valid
    ], dtype=float).T
    if not np.isfinite([screen, estimate, gain, actual]).all():
        raise ValueError('nonfinite paired results')
    n = len(valid)
    order = int(rows[0]['order'])
    lo, hi = np.array(list(study(order).scales.values())).T
    predicted = (np.column_stack((estimate, gain))-lo)/(hi-lo)
    verified = (np.column_stack((actual, gain))-lo)/(hi-lo)
    ids = np.arange(n)
    before = moocore.is_nondominated(predicted)
    after = moocore.is_nondominated(verified)
    front = Front(ids[before], predicted[before])
    volume = Front(ids, verified).hypervolume
    top = estimate.argsort(kind='stable')
    best = actual.argsort(kind='stable')
    k = int(np.ceil(n/10))
    out = {
        'order': order, 'seed': int(rows[0]['seed']), 'method': rows[0]['method'],
        'tested': len(rows), 'paired': n,
        'screen_rho': spearmanr(screen, actual).statistic,
        'rho': spearmanr(estimate, actual).statistic, 'tau': kendalltau(estimate, actual).statistic,
        'bias_db': np.median(actual-estimate), 'winner_bias_db': actual[top[0]]-estimate[top[0]],
        'recall': np.isin(best[:k], top[:int(np.ceil(n/4))]).mean(),
        'predicted_front': before.sum(), 'verified_front': after.sum(), 'common': (before & after).sum(),
        'hv_predicted': front.hypervolume, 'hv_verified': volume,
        'winner_from_screen_front': int(valid[best[0]]['front']),
        'best_db': actual.min(),
    }
    for budget in (1, 2, 4, 8, 16):
        chosen = front.shortlist(budget)
        out[f'regret_{budget}'] = actual[top[:budget]].min() - actual.min()
        out[f'spread_regret_{budget}'] = actual[chosen].min() - actual.min()
        out[f'hv_retained_{budget}'] = Front(chosen, verified[chosen]).hypervolume/volume if volume else np.nan
    return out


def compare(rows):
    """Score full-front policies without replacing any failed picks."""
    out = metrics([r for r in rows if int(r['sample'])])
    lo, hi = np.array(list(study(out['order']).scales.values())).T
    for key in ('top', 'spread'):
        picks = [r for r in rows if int(r[key])]
        good = [r for r in picks if int(r['feasible']) and r['status'] == 'ok']
        values = np.array([[float(r['measured_db']), float(r['gain_db'])] for r in good]).reshape(-1, 2)
        out[f'{key}_checked'] = len(picks)
        out[f'{key}_passed'] = len(good)
        out[f'{key}_db'] = values[:, 0].min() if good else np.nan
        out[f'{key}_hv'] = Front(np.arange(len(good)), (values-lo)/(hi-lo)).hypervolume
    return out


def plot_reversal(groups, path):
    """Two searches with the same seed, plant and order but very different rankings."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout='constrained')
    for ax, method in zip(axes, ('nsga2', 'cmaes'), strict=True):
        rows = [r for r in groups['10', '229', method] if int(r['sample']) and int(r['feasible'])
                and r['status'] == 'ok']
        gain = np.array([float(r['gain_db']) for r in rows])
        for name, label, color in [('adaptive_db', 'Estimate', '#164b97'), ('measured_db', 'Switching', '#b64b13')]:
            score = np.array([float(r[name]) for r in rows])
            ids = np.flatnonzero(moocore.is_nondominated(np.column_stack((score, -gain))))
            ids = ids[gain[ids].argsort()]
            ax.scatter(gain, score, s=16, alpha=.5, color=color)
            ax.plot(gain[ids], score[ids], 'o-', ms=4, color=color, label=label)
        ax.set(title={'nsga2': 'NSGA-II', 'cmaes': 'CMA-ES'}[method], xlabel='Minimum audio loop gain (dB)')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Distortion above target (dB) · lower is better')
    axes[0].legend(frameon=False)
    with artifact(path, force=True) as temp:
        fig.savefig(temp, dpi=160)
    plt.close(fig)


def report(output, plot=False):
    groups = {}
    with (output / 'pairs.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            groups.setdefault((r['order'], r['seed'], r['method']), []).append(r)
    results = [compare(group) for group in groups.values()]
    _csv(output / 'metrics.csv', results)
    if plot:
        plot_reversal(groups, output / 'ranking.png')
    for order in sorted({r['order'] for r in results}):
        group = [r for r in results if r['order'] == order]
        print(f'Order {order}, {len(group)} searches, medians:',
              ' '.join(f'{key}={np.median([r[key] for r in group]):.3f}'
                       for key in ('rho', 'tau', 'recall', 'regret_1', 'regret_4', 'hv_retained_8')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, help='completed convergence study; omit to analyze saved pairs')
    p.add_argument('--out', dest='output', required=True, type=Path)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--plot', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.runs is None:
        if args.resume:
            p.error('--resume requires --runs')
        return report(args.output, args.plot)
    rows = []
    options = replace(DEFAULT_OPTIONS, harmonics=1500, cuda_workspace_mib=1024, backend=args.backend)
    source = args.runs / 'manifest.json'
    if not source.is_file() or json.loads(source.read_text()).get('kind') != 'convergence':
        p.error('--runs must point to a convergence run')
    run_directory(args.output, 'ranking', {'source': str(args.runs.resolve()), 'backend': args.backend,
                                          'manifest': json.loads(source.read_text())}, resume=args.resume)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        for seed in range(229, 234):
            for order in (10, 6, 3):
                for method in METHODS:
                    path = args.output / f'{order}-{seed}-{method}.csv'
                    if not path.exists():
                        verify(args.runs, args.output, order, seed, method, options, pool)
                    with path.open(newline='') as f:
                        rows.extend(csv.DictReader(f))
    _csv(args.output / 'pairs.csv', rows)
    report(args.output, args.plot)


if __name__ == '__main__':
    main()
