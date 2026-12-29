"""Matched searches for 4 Ω, 4+8 Ω and 2+4+8 Ω nominal loudspeaker ratings."""
import argparse
import csv
import gzip
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import product
from math import pi
from multiprocessing import get_context
from pathlib import Path

from socd._files import output as artifact
from socd._files import run_directory
from socd.opt import Plant, speaker_loads
from socd.opt.benchmark import _csv

from .robustness import DATA, candidates, identity
from .speakers import LIMITS, holdout, search, summarize, verify

RATINGS = (4., 8., 2.)
ARMS = {'4': 1, '4+8': 2, '4+8+2': 3}
BAND = replace(LIMITS, idle_frequency_range_hz=(400e3, 650e3), target_frequency_hz=500e3)


def scaled(p, rating):
    """Scale impedance, not corner frequencies, filter components or delay."""
    k = rating/p.load_ohm
    speaker, rc = p.speaker, p.parallel_rc
    if speaker:
        loss = speaker.loss_ohm
        speaker = replace(speaker, coil_h=speaker.coil_h*k, loss_ohm=None if loss is None else loss*k)
    if rc:
        rc = (rc[0]*k, rc[1]/k)
    return replace(p, load_ohm=rating, speaker=speaker, parallel_rc=rc)


def conditions():
    # Build matched rating blocks once: adding 2 Ω cannot alter the 4 or 8 Ω cases.
    old = tuple(holdout((4.,)))
    train = (*speaker_loads(4., include_open=False),
             Plant(4., 27e-6, 646e-9, 142.5e-9), Plant(4., 33e-6, 714e-9, 157.5e-9),
             replace(old[0], inductance_h=27e-6, capacitance_f=714e-9, delay_s=157.5e-9),
             replace(old[0], inductance_h=33e-6, capacitance_f=646e-9, delay_s=142.5e-9),
             old[14], Plant(4., parallel_rc=(12., 1/(2*pi*12*1000))))
    probes = old[1:4] + (old[12], old[15])
    corners = (Plant(4., l, c, d) for l, c, d in product(
        (27e-6, 33e-6), (646e-9, 714e-9), (142.5e-9, 157.5e-9)))
    grid = (*train, *probes, *(p for p in corners if p not in train), *holdout((4.,), seed=1425))
    return tuple(tuple(scaled(p, r) for r in RATINGS for p in group) for group in (train, probes, grid))


def parents():
    with (DATA/'speaker-shortlist.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['phase'] == 'initial' and r['candidate'] == '0']
    # Include the original single-load leaders as separate starting neighborhoods.
    leaders = [('8', 'leaky', '945', '1'), ('10', 'broad', '943', '3')]
    base = {identity(r): r for r in candidates()}
    return rows + [base[k] for k in leaders]


def subset(grid, n):
    return grid[:n*(len(grid)//len(RATINGS))]


def run(root, workers):
    train, probes, grid = conditions()
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        jobs = [(arm, pool.submit(search, (row, (*subset(train, n), Plant(None)), subset(probes, n)),
                                  limits=BAND)) for row in parents() for arm, n in ARMS.items()]
        rows, searches = [], []
        for arm, job in jobs:
            info, picks = job.result()
            searches.append(dict(info, arm=arm))
            rows.extend(dict(r, arm=arm) for r in picks)
        _csv(root/'searches.csv', searches)
        _csv(root/'shortlist.csv', rows)
        grid = (Plant(None), *grid)
        print(len(rows), 'finalists x', len(grid), 'checks', flush=True)
        tasks = ((r, i, p) for r in rows for i, p in enumerate(grid))
        checks = list(pool.map(partial(verify, limits=BAND), tasks, chunksize=3))
        for row, check in zip((r for r in rows for _ in grid), checks, strict=True):
            check['arm'] = row['arm']
        _csv(root/'checks.csv', checks)
    return rows, checks


def results(rows, checks):
    """Re-score every frozen pick on each nested envelope, including out-of-spec loads."""
    grid = conditions()[2]
    groups = {(r['arm'], identity(r)): [] for r in rows}
    for check in checks:
        groups[check['arm'], identity(check)].append(check)
    for (arm, _), group in groups.items():
        group.sort(key=lambda r: int(r['plant']))
        if [int(r['plant']) for r in group] != list(range(len(grid)+1)):
            raise ValueError('incomplete or duplicate cross-checks')
        for tested, n in ARMS.items():
            plants = (Plant(None), *subset(grid, n))
            scope = group[:len(plants)]
            summary, = summarize([group[0]], scope, plants)
            summary.update(arm=arm, tested=tested, nominal_thd_db=float(group[1]['thd_db']),
                           startup_timeouts=sum(c['startup'] == 'timeout' for c in scope),
                           clip_recoveries=sum(c['clip_positive'] == c['clip_negative'] == 'recovered'
                                               for c in scope))
            yield summary


def report(root, rows, checks):
    table = list(results(rows, checks))
    _csv(root/'cross-checks.csv', table)
    for arm in ARMS:
        own = [r for r in table if r['arm'] == arm == r['tested']]
        passed = [r for r in own if not r['failed']]
        print(arm, 'Ω:', len(passed), '/', len(own), 'qualified')
        if passed:
            best = min(passed, key=lambda r: r['thd_db'])
            print('  best worst-case THD:', '-'.join(map(str, identity(best))),
                  f"{best['thd_db']:.2f} dB, nominal 4 Ω {best['nominal_thd_db']:.2f} dB")
    return table


def plot(path, table):
    """Compare matched neighborhoods, using the same finalist for both panels."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True, layout='constrained')
    for parent in parents():
        key = identity(parent)[:3]
        picks = []
        for arm in ARMS:
            valid = (r for r in table if r['arm'] == arm == r['tested']
                     and identity(r)[:3] == key and not r['failed'])
            picks.append(min(valid, key=lambda r: r['thd_db'], default=None))
        for ax, metric in zip(axes, ('thd_db', 'nominal_thd_db'), strict=True):
            ax.plot([p[metric] if p else None for p in picks], 'o-', label='-'.join(key))
    for ax, title in zip(axes, ('Worst across required loads', 'Same picks at nominal 4 Ω'), strict=True):
        ax.set(title=title, xlabel='Ratings in optimization (Ω)', xticks=range(3), xticklabels=list(ARMS))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Switching THD (dB) · lower is better')
    axes[1].legend(loc='center left', bbox_to_anchor=(1, .5), fontsize=8, title='Starting design')
    fig.suptitle('Best worst-case THD per matched search · gaps indicate no qualifying finalist')
    with artifact(path, force=True) as temp:
        fig.savefig(temp, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', dest='directory', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--archived', action='store_true', help='replay the saved experiment')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    run_directory(args.directory, 'impedance', {'archived': args.archived})
    if args.archived:
        with (DATA/'impedance-shortlist.csv').open() as file:
            rows = list(csv.DictReader(file))
        with gzip.open(DATA/'impedance-checks.csv.gz', 'rt') as file:
            checks = list(csv.DictReader(file))
    else:
        rows, checks = run(args.directory, args.workers)
    table = report(args.directory, rows, checks)
    if args.plot:
        plot(args.directory/'impedance.png', table)


if __name__ == '__main__':
    main()
