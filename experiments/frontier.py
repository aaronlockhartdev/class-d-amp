"""Switching-verified gain and distortion vs realized loop order, fixed LC plant."""
import argparse
import csv
import gzip
import json
from dataclasses import replace
from pathlib import Path

import moocore
import numpy as np

from socd._files import output as artifact
from socd._files import run_directory
from socd.opt import DEFAULT_OPTIONS
from socd.opt.benchmark import _csv
from socd.opt.verify import switching

from .convergence import study
from .reference_loops import AES_FIRST, AES_SECOND, NCORE, direct_input
from .representations import SEEDS, report, search, space, verified

ORDERS = range(3, 13)
FAMILIES = ('constrained', 'independent', 'broad', 'ideal', 'leaky', 'current')
DATA = Path(__file__).with_name('data')


def front(rows):
    """Only the measured distortion and the adaptive gain determine dominance."""
    ok = [r for r in rows if r['status'] == 'ok']
    if not ok:
        return []
    costs = np.array([(float(r['measured_db']), -float(r['gain_db'])) for r in ok])
    return [ok[i] for i in np.flatnonzero(moocore.is_nondominated(costs))]


def summarize(rows):
    """Pool the six representations *within* each seed before comparing orders."""
    summary = []
    for order in ORDERS:
        for seed in SEEDS:
            group = [r for r in rows if int(r['order']) == order and int(r['seed']) == seed]
            ok = [r for r in group if r['status'] == 'ok']
            summary.append(dict(order=order, seed=seed, accepted=len(ok), **verified(order, group),
                                thd_db=min((float(r['thd_db']) for r in ok), default=np.nan),
                                imd_db=min((float(r['imd_db']) for r in ok), default=np.nan),
                                gain_db=max((float(r['gain_db']) for r in ok), default=np.nan)))
    return summary


def references():
    """Keep each fitted plant and delay; don't impose the search's idle band on it."""
    class Reference:
        def __init__(self, params):
            self.amp = direct_input(params)
            self.order = self.amp.minimality().order

        def amplifier(self, point, plant):
            return self.amp

    problem = study(6)
    req = problem.requirements
    options = replace(DEFAULT_OPTIONS, harmonics=1500)
    for name, params in [('AES 1', AES_FIRST), ('AES 2', AES_SECOND), ('Ncore', NCORE)]:
        ref = Reference(params)
        check = switching(ref, None, None, req, options, measurements=problem.measurements)
        c = ref.amp.characterize(req.characterization_duty_range, include_duties=req.stability_duty_range,
                                 options=options, target_frequency_hz=np.mean(req.idle_frequency_range_hz))
        lo, hi = req.stability_duty_range
        normal = (c.sweep.duties >= lo) & (c.sweep.duties <= hi)
        if not (c.converged and c.sweep.stable[normal].all() and check['status'] == 'ok'):
            raise ValueError(f'unverified reference: {name}')
        gain = c.min_audio_loop_gain_db + 20*np.log10(c.sweep.dc_gain[normal].min()/c.sweep.dc_gain.min())
        score = problem.measurements.distortion(check['thd_db'], check['imd_db'])
        yield dict(name=name, gain_db=gain, measured_db=score, **check)


def plots(directory, rows, summary, refs):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout='constrained')
    for ax, (field, label) in zip(axes.flat, [('thd_db', 'Worst THD (dB)'), ('imd_db', 'Worst IMD (dB)'),
                                            ('gain_db', 'Minimum audio loop gain (dB)'),
                                            ('verified_hv', 'Verified hypervolume')], strict=True):
        values = np.array([r[field] for r in summary]).reshape(len(ORDERS), len(SEEDS))
        ax.scatter(np.arange(3, 13)[:, None] + np.linspace(-.14, .14, len(SEEDS)), values,
                   s=16, color='#317187', alpha=.55)
        ax.plot(ORDERS, np.median(values, axis=1), 'o-', color='#123e53', ms=4, label='Seed median')
        if field != 'verified_hv':
            for ref, color in zip(refs, ('#bd5900', '#8149a4', '#008464'), strict=True):
                ax.axhline(float(ref[field]), color=color, ls='--', lw=1, label=ref['name'])
        ax.set(xticks=ORDERS, title=label)
        ax.grid(axis='y', alpha=.18)
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle('Best per metric across six searches per seed · dashed lines: reconstructed models')
    fig.supxlabel('Total order including the LC filter')
    with artifact(directory / 'frontier.png', force=True) as temp:
        fig.savefig(temp, dpi=155)
    plt.close(fig)

    fig, (trade, stability, roots) = plt.subplots(1, 3, figsize=(13, 4.8), layout='constrained')
    for n, color in zip(ORDERS, plt.cm.viridis(np.linspace(.02, .88, len(ORDERS))), strict=True):
        best = sorted(front([r for r in rows if int(r['order']) == n]), key=lambda r: float(r['gain_db']))
        if not best:
            continue
        trade.plot([float(r['gain_db']) for r in best], [float(r['measured_db']) for r in best],
                   'o-', ms=4, color=color, label=str(n))
        stability.scatter([100*float(r['stable_depth']) for r in best], [float(r['radius']) for r in best],
                          color=color, alpha=.65, s=20)
        for row in best:
            amp = space(n, row['family']).amplifier(json.loads(row['coordinates']))
            for offset, values, marker in [(-.14, amp.loop.poles, 'x'), (.14, amp.loop.zeros, 'o')]:
                hz = np.abs(values[(values.imag >= 0) & np.isfinite(values)])/(2*np.pi)
                roots.scatter(np.full(len(hz), n+offset), np.maximum(hz, .5), marker=marker,
                              color=color, alpha=.45, s=16)
    trade.axhline(0, ls='--', lw=1, color='.5')
    trade.set(xlabel='Minimum audio loop gain (dB)', ylabel='Worst excess over target (dB)', title='Verified trade-offs')
    stability.set(xlabel='Stable modulation depth (%)', ylabel='Max radius at 10–90% duty', title='Sampled stability')
    roots.set(yscale='log', xticks=ORDERS, xlabel='Order', ylabel='Natural frequency (Hz)',
              title='Loop poles × and zeros ●')
    roots.set_yticks([.5, 10, 100, 1e3, 1e4, 1e5, 1e6], ['DC', '10', '100', '1k', '10k', '100k', '1M'])
    for ax in (trade, stability, roots):
        ax.grid(alpha=.15)
    trade.legend(title='Order', ncol=2, fontsize=8)
    fig.suptitle('Per-order Pareto fronts pooled across seeds · nominal 4 Ω load')
    with artifact(directory / 'frontier-details.png', force=True) as temp:
        fig.savefig(temp, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', dest='directory', required=True, type=Path)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--resume', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--report-only', action='store_true', help='read search checkpoints, rerun reference models')
    mode.add_argument('--archived', action='store_true', help='use published rows only; no simulations')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    root = args.directory
    if args.archived:
        run_directory(root, 'frontier', {'archived': True})
        with gzip.open(DATA / 'frontier.csv.gz', 'rt') as file:
            rows = list(csv.DictReader(file))
        with (DATA / 'frontier-references.csv').open() as file:
            refs = list(csv.DictReader(file))
    else:
        if not args.report_only:
            search(parser, args, ORDERS, FAMILIES)
        _, rows = report(root, ORDERS, FAMILIES)
        refs = list(references())
        _csv(root / 'references.csv', refs)
    summary = summarize(rows)
    _csv(root / 'seeds.csv', summary)
    if args.plot:
        plots(root, rows, summary, refs)


if __name__ == '__main__':
    main()
