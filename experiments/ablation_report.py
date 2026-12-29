"""Compare search objectives and switching shortcuts within matched searches."""
import argparse
import csv
import gzip
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from socd._files import output
from socd.opt.search import Front

from .convergence import study
from .formulations import ORDERS, SEEDS, problems
from .stimuli import CYCLES, FAST, TONES

ALL = (16,)*6


def score(rows, lengths=ALL):
    """Largest excess above target. Zero omits that stimulus, not a zero-dB result."""
    keys = [f'{t}_{n}' for t, n in zip(TONES, lengths, strict=True) if n]
    return np.array([max(float(r[k]) for k in keys) for r in rows])


def compare(rows, lengths):
    reference = score(rows)
    check = score(rows, lengths)
    chosen = check.argsort(kind='stable')
    regret = reference[chosen] - reference.min()
    return regret[0], regret[:2].min(), np.corrcoef(rankdata(reference), rankdata(check))[0, 1]


def train(groups, size):
    """Choose by mean loss in dB when picking one design, not by absolute bias."""
    def loss(keep):
        lengths = tuple(16 if i in keep else 0 for i in range(6))
        return np.mean([score(r)[score(r, lengths).argmin()] - score(r).min() for r in groups])

    return min(combinations(range(6), size), key=loss)


def winners(rows):
    """Verified two-objective volume; a shortlist with no survivors earns zero."""
    if not rows:
        return np.nan, np.nan, 0.
    excess = score(rows)
    gains = np.array([float(r['gain']) for r in rows])
    lo, hi = np.array(list(study(int(rows[0]['order'])).scales.values())).T
    values = (np.column_stack((excess, gains)) - lo)/(hi-lo)
    return excess.min(), gains.max(), Front(np.arange(len(rows)), values).hypervolume


def report(groups):
    for policy in ('own', 'shared'):
        for order in ORDERS:
            for name in problems(order):
                cells = [[r for r in groups['pilot', order, seed, name] if int(r[policy])]
                         for seed in SEEDS]
                chosen = [[r for r in cell if int(r['feasible']) and r['status'] == 'ok'] for cell in cells]
                outcomes = np.array([winners(rows) for rows in chosen])
                print(policy, order, name, 'passed', sum(map(len, chosen)), 'medians (dB, gain, HV)',
                      np.nanmedian(outcomes, axis=0).round(4), 'hits', sum(outcomes[:, 0] <= 0),
                      'excess by seed', outcomes[:, 0].round(2))

    # Develop shortcuts on the original study, then test different seeds from
    # the four fresh searches. Use each native shortlist, not its rescored union.
    training = [v for (source, _, seed, _), v in groups.items() if source == 'late' and seed <= 231]
    choices = [train(training, n) for n in (1, 2)]
    print('Selected on training searches:', [[TONES[i] for i in choice] for choice in choices])
    strategies = {str(n): (n,)*6 for n in CYCLES}
    for i, keep in enumerate(choices, 1):
        for n in (4, 16):
            strategies[f'{i}x{n}'] = tuple(n if j in keep else 0 for j in range(6))
    for lengths in ((2, 8, 2), (4, 8, 4), (4, 16, 4), (16, 16, 16)):
        strategies[str(lengths)] = tuple(i for n in lengths for i in (0, n))
    for source in ('late', 'pilot'):
        valid = {key: [r for r in rows if int(r.get('feasible', 1)) and r['status'] == 'ok'
                       and int(r.get('own', 1))] for key, rows in groups.items() if key[0] == source}
        held = [rows for key, rows in valid.items() if key[2] > 231 and len(rows) >= 2]
        rows = [r for cell in held for r in cell]
        ref = score(rows)
        print(source, 'held out', len(held), len(ref), 'actual hits', sum(ref <= 0))
        for label, lengths in strategies.items():
            delta = score(rows, lengths)-ref
            stats = np.array([compare(cell, lengths) for cell in held])
            elapsed = np.median([sum(float(r[f'ms_{t}_{n}']) for t, n in zip(TONES, lengths, strict=True)
                                     if n) for r in rows])
            print(label, 'ms', round(elapsed), 'abs error p95/max', np.quantile(abs(delta), [.95, 1]).round(3),
                  'false pass/fail', sum((ref > 0) & (ref+delta <= 0)), sum((ref <= 0) & (ref+delta > 0)),
                  'rho', round(np.median(stats[:, 2]), 3), 'regret >1 dB (1/2 picks)',
                  (stats[:, :2] > 1).sum(axis=0), 'worst', stats[:, :2].max(axis=0).round(2))

    remaining = [v for key, v in groups.items() if key[0] == 'holdout']
    rows = [r for cell in remaining for r in cell]
    expected = np.array([float(r['expected']) for r in rows])
    quick = score(rows, FAST)
    regrets = []
    for cell in remaining:
        full = np.array([float(r['expected']) for r in cell])
        regrets.append(full[score(cell, FAST).argmin()] - full.min())
    print('2/8/2 held-out rows', len(rows), 'p95/max', np.quantile(abs(quick-expected), [.95, 1]),
          'pass changes', sum((quick <= 0) != (expected <= 0)), 'worst regret', max(regrets))


def collect(directory):
    for source in ('pilot', 'late', 'holdout'):
        for path in sorted((directory / source / 'measurements').glob('*.csv')):
            with path.open() as file:
                for r in csv.DictReader(file):
                    yield {'source': source, **r}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', help='parent directory of pilot, late and holdout')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--out', type=Path, help='compress the collected results for offline analysis')
    args = parser.parse_args()
    if args.directory:
        rows = list(collect(args.directory))
    else:
        with gzip.open(Path(__file__).with_name('data') / 'ablation.csv.gz', 'rt') as f:
            rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for r in rows:
        if r['status'] != 'ok':
            raise ValueError('investigate off-target switching runs before comparing shortcuts')
        groups[r['source'], int(r['order']), int(r['seed']), r['method']].append({k: v for k, v in r.items() if v})
    if len(groups) != 180:
        raise ValueError('expected 60 fresh, 60 late and 60 holdout groups')
    report(groups)
    if args.out:
        columns = dict.fromkeys(k for r in rows for k in r)
        with output(args.out, force=args.force) as temp, gzip.open(temp, 'wt', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                # Discard timer noise; keep dB precision well beyond solver agreement.
                writer.writerow({k: round(float(v), 2 if k.startswith('ms_') else 8) if '.' in v else v
                                 for k, v in row.items()})
        print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
