"""Equal-budget feedback representation pilot. Compare only switching-verified fronts."""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import moocore
import numpy as np

from socd._files import output as artifact
from socd._files import run_directory
from socd.opt import (
    DEFAULT_OPTIONS,
    Architecture,
    ComplexPolePair,
    ComplexZeroPair,
    Controller,
    Range,
    RealPole,
    RealZero,
    Space,
)
from socd.opt.benchmark import _csv, optimize, schedule, worker_count
from socd.opt.search import Front

from .convergence import study

ORDERS = (3, 6, 10)
SEEDS = (941, 942, 943, 944, 945)
FAMILIES = ('constrained', 'independent', 'linear', 'broad', 'transfer', 'ideal', 'leaky', 'current', 'coupled')
POPULATION, GENERATIONS, VERIFY = 32, 16, 8


def space(order, family):
    """Reproduce the archived search routes, including comparator-driven controls."""
    if order not in range(3, 13) or family not in FAMILIES:
        raise ValueError('unknown order or representation')
    if family == 'constrained':
        return Space(order, reference='comparator')
    broad = family in ('broad', 'transfer')
    poles = [RealPole(Range(1e3, 4e6) if broad else Range(220e3, 660e3))]
    zeros = [RealZero(Range(1e3, 4e6) if broad else Range(60e3, 210e3))]
    # Keep a real section for the integrator or the separate current path beside the lead.
    pairs = (order-3)//2
    if family in ('ideal', 'leaky', 'current') and order > 3 and order % 2:
        pairs -= 1
    for _ in range(pairs):
        poles.append(ComplexPolePair(Range(1e3, 4e6) if broad else Range(10e3, 2e6), Range(.51, 8)))
        zeros.append(ComplexZeroPair(Range(1e3, 4e6) if broad else Range(5e3, 4e6), Range(.51, 16)))
    for _ in range(order - 3 - 2*pairs):
        poles.append(RealPole(Range(1e3, 4e6) if broad else Range(10e3, 2e6)))
        zeros.append(RealZero(Range(1e3, 4e6) if broad else Range(5e3, 4e6)))
    if family == 'transfer':
        # Release the LC pole pair but retain relative degree two and the same delay.
        poles.append(ComplexPolePair(Range(1e3, 4e6), Range(.51, 16)))
        return Architecture.transfer(Controller(poles=poles, zeros=zeros))
    if family in ('ideal', 'leaky'):
        poles[-1] = RealPole(0 if family == 'ideal' else Range(1., 1e3))
        return Architecture.from_paths(Controller(poles=poles, zeros=zeros, reference='error'))
    if family == 'current':
        # At order three only a static current path fits beside the voltage lead.
        current = Controller(sensor='current', gain=Range(-.015, .015),
                             poles=[poles.pop()] if order > 3 else [], zeros=[zeros.pop()] if order > 3 else [])
        return Architecture.from_paths(Controller(poles=poles, zeros=zeros, reference='comparator'), current)
    if family == 'coupled':
        # First and last controller states; one self-link when there's just one state.
        links = [(0, order-3), (order-3, 0)] if order > 3 else [(0, 0)]
        voltage = Controller(poles=poles, zeros=zeros, taps=('current',), reference='comparator')
        return Architecture.from_paths(voltage, links=links)
    if family == 'linear':
        poles, zeros = ([replace(r, frequency=replace(r.frequency, linear=True)) for r in roots]
                        for roots in (poles, zeros))
    return Architecture.from_paths(Controller(poles=poles, zeros=zeros, reference='comparator'))


def finalists(root, row):
    """Join by adaptive candidate index, not CSV position (verification reorders the rows)."""
    if not int(row['rechecked']):
        return
    n, family, seed = int(row['order']), row['family'], int(row['seed'])
    directory = root / f'{n}-{family}-{seed}'
    problem = study(n)
    checks = {}
    if int(row['simulated']):
        with (directory / 'switching' / f'{GENERATIONS:06d}.csv').open() as file:
            checks = {int(r['candidate']): r for r in csv.DictReader(file)}
    if len(checks) != int(row['passed']):
        raise ValueError('not all adaptive survivors have switching checks')
    with np.load(directory / 'adaptive' / f'{GENERATIONS:06d}.npz') as data:
        for i, point in enumerate(data['points']):
            check = checks.get(i, {})
            status = check.get('status', 'rejected')
            measured = np.nan
            if status == 'ok':
                measured = problem.measurements.distortion(float(check['thd_db']), float(check['imd_db']))
            failed = ';'.join(k.split('/')[1] for k in data.files
                              if k.startswith('constraints/') and not data[k][i] <= 0)
            yield dict(order=n, family=family, seed=seed, candidate=i, status=status, failed=failed,
                       measured_db=measured, estimate_db=data['objectives/distortion_db'][i],
                       gain_db=data['objectives/audio_gain_db'][i], radius=data['diagnostics/normal_max_radius'][i],
                       stable_depth=data['diagnostics/stable_modulation'][i],
                       competitor=int(data['diagnostics/stable_competitor'][i]),
                       **{k: check.get(k, '') for k in ('thd_db', 'imd_db', 'idle_hz', 'startup',
                                                        'clip_positive', 'clip_negative')},
                       coordinates=json.dumps(point.tolist(), separators=(',', ':')))


def verified(order, rows):
    """Keep empty searches in the denominator. Recovery is not a constraint."""
    good = [r for r in rows if r['status'] == 'ok']
    values = np.array([(float(r['measured_db']), float(r['gain_db'])) for r in good]).reshape(-1, 2)
    if not np.isfinite(values).all():
        raise ValueError('nonfinite score for accepted switching simulation')
    lo, hi = np.array(list(study(order).scales.values())).T
    front = Front(np.arange(len(good)), (values-lo)/(hi-lo))
    return {
        'verified_hv': front.hypervolume,
        'meets_targets': int(np.any(values[:, 0] <= 0)),
        'best_excess_db': min(values[:, 0], default=np.nan),
        'gain_at_targets': max(values[values[:, 0] <= 0, 1], default=np.nan),
        'recovered': sum(r['clip_positive'] == r['clip_negative'] == 'recovered' for r in good),
    }


def report(root, orders=ORDERS, families=FAMILIES):
    with (root / 'searches.csv').open() as file:
        rows = list(csv.DictReader(file))
    expected = {(n, f, s) for n in orders for f in families for s in SEEDS}
    if len(rows) != len(expected) or {(int(r['order']), r['family'], int(r['seed'])) for r in rows} != expected:
        raise ValueError('incomplete representation study')
    points = []
    for row in rows:
        shortlist = list(finalists(root, row))
        if (len(shortlist) != int(row['rechecked']) or
                sum(r['status'] == 'ok' for r in shortlist) != int(row['on_target'])):
            raise ValueError('shortlist does not match search summary')
        row.update(verified(int(row['order']), shortlist))
        points.extend(shortlist)
    _csv(root / 'verified.csv', rows)
    if points:
        _csv(root / 'finalists.csv', points)
    return rows, points


def search(parser, args, orders=ORDERS, families=FAMILIES):
    workers = worker_count(parser, args)
    run_directory(args.directory, 'representations', {'backend': args.backend, 'orders': list(orders),
                                                       'families': families, 'seeds': list(SEEDS),
                                                       'population': POPULATION, 'generations': GENERATIONS,
                                                       'adaptive': VERIFY}, resume=args.resume)
    options = replace(DEFAULT_OPTIONS, backend=args.backend)

    def run(job):
        order, family, seed = job
        problem = replace(study(order), space=space(order, family))
        directory = args.directory / f'{order}-{family}-{seed}'
        result = optimize(directory, problem, 'nsga2', seed=seed, population=POPULATION, generations=GENERATIONS,
                          adaptive=VERIFY, switching=VERIFY, options=options, resume=args.resume)
        return dict(family=family, dimensions=problem.space.dimension, **result)

    jobs = [(n, f, s) for s in SEEDS for n in orders for f in families]
    rows = []
    for result in schedule(run, jobs, workers):
        rows.append(result)
        _csv(args.directory / 'searches.csv', rows)
        print(len(rows), result['order'], result['family'], result['feasible'], result['on_target'], flush=True)


def plot(rows, path):
    """Plot individual runs, not a pooled best-of-five front."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(ORDERS), sharex=True, sharey=True, figsize=(10, 4.6), layout='constrained')
    labels = ['Paired roots', 'Independent', 'Linear frequencies', 'Broad bounds', 'Free transfer*',
              'Ideal integrator', 'Leaky integrator', 'Separate current', 'Coupled states']
    for order, ax in zip(ORDERS, axes, strict=True):
        ax.set(title=f'Order {order}', yticks=np.arange(len(labels)), yticklabels=labels)
        ax.grid(axis='x', alpha=.2)
        for i, family in enumerate(FAMILIES):
            hv = [float(r['verified_hv']) for r in rows if int(r['order']) == order and r['family'] == family]
            color = '#ad540b' if family == 'transfer' else '#175885'
            ax.scatter(hv, i + np.linspace(-.18, .18, len(hv)), color=color, alpha=.5, s=18)
            ax.scatter(np.median(hv), i, marker='|', color=color, s=200, linewidths=2.5)
    axes[0].invert_yaxis()
    fig.supxlabel('Verified hypervolume (higher is better)   ·   dots: seeds, bars: medians   ·   * no fixed LC', fontsize=10)
    with artifact(path, force=True) as temp:
        fig.savefig(temp, dpi=160)
    plt.close(fig)


def plot_fronts(points, path):
    """Pooled LC designs show potential; the seed plot shows repeatability."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    ax.axhline(0, color='.4', lw=1, ls='--')
    for order, color in zip(ORDERS, ('#aa5200', '#008265', '#175885'), strict=True):
        rows = [r for r in points if int(r['order']) == order and r['family'] != 'transfer' and r['status'] == 'ok']
        if not rows:
            continue
        gain, excess = np.array([(r['gain_db'], r['measured_db']) for r in rows], dtype=float).T
        ax.scatter(gain, excess, s=15, color=color, alpha=.35)
        idx = np.flatnonzero(moocore.is_nondominated(np.column_stack((-gain, excess))))
        idx = idx[gain[idx].argsort()]
        ax.plot(gain[idx], excess[idx], 'o-', color=color, ms=5, label=f'Order {order}')
    ax.set(xlabel='Minimum audio loop gain (dB)   → better',
           ylabel='Worst switching distortion above target (dB)   ·   lower is better',
           title='Fixed LC filter   ·   verified designs and per-order Pareto fronts')
    ax.grid(alpha=.15)
    ax.legend()
    with artifact(path, force=True) as temp:
        fig.savefig(temp, dpi=160)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', dest='directory', required=True, type=Path)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--report-only', action='store_true', help='rebuild the CSVs from saved checkpoints')
    parser.add_argument('--plot', action='store_true', help='save a comparison figure (requires the plot extra)')
    args = parser.parse_args()
    if not args.report_only:
        search(parser, args)
    rows, points = report(args.directory)
    if args.plot:
        plot(rows, args.directory / 'representations.png')
        if points:
            plot_fronts(points, args.directory / 'fronts.png')


if __name__ == '__main__':
    main()
