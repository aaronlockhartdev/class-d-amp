"""Independent validation and paired recovery readout for the loaded output experiment."""
import argparse
import csv
import multiprocessing
from functools import partial

import numpy as np

from .evolution_check import freeze, qualify
from .generation import run
from .graph_check import Corner, audio
from .graph_report import corners, key, validated
from .loaded import ARCH, ARMS, ISLANDS, OUT, SEEDS, STRUCTURED, frontier
from .mesh_lots import sensitivity

CORNERS = tuple(Corner(r, scale=d) for r in (4., 8., np.inf) for d in (.95, 1., 1.05)) + (
    Corner(4., 145e-6, .95, 14101), Corner(8., 345e-6, 1.05, 14102),
    Corner(4., 465e-6, 1.05, 14103), Corner(np.inf, scale=.95, lot=14104))
PATTERNS = (
    ('step', 1.17, 95., -.74, .27), ('step', -1.91, 453., .72, .67),
    ('step', -1.58, 192., 0., .35), ('step', 1.47, 287., .37, .87),
    ('burst', -1.54, 351., -.72, .25), ('two', 1.59, 335., .76, .75),
    ('clean', .84, 227., .84, .51), ('two', -.84, 231., -.84, .93))
LOTS = (0, *range(14201, 14265))


def report(rows, picks, *, replay=False, path=OUT, arms=ARMS, seeds=SEEDS):
    # A missing or disqualified seed stays in the denominator. Never use the
    # training Pareto archive to replace a finalist after seeing a failure.
    picks = {key(r): r for r in picks}
    if not picks:
        print('No finalists')
        return
    panel = [(c.ohms, c.henry, c.scale, c.lot) for c in CORNERS]
    checks = validated(path.with_stem(path.stem+'-check'), {(k, c): r for k, r in picks.items() for c in panel},
                       lambda r: (key(r), corners(r)))
    lots = validated(path.with_stem(path.stem+'-lots'), {(k, l): r for k, r in picks.items() for l in LOTS},
                     lambda r: (key(r), int(r['lot'])))
    measurements = validated(path.with_stem(path.stem+'-replay' if replay else path.stem+'-audio'), picks, key)
    paired = {}
    for arm in arms:
        group = [r for r in rows if r['arm'] == arm]
        print(arm, 'draws valid tested passed', *(sum(int(r[j]) for r in group)
                                                 for j in ('draws', 'valid', 'tested', 'passed')))
        if 'island' in group[0]:
            print('eligible islands by seed', [len({r['island'] for r in group if int(r['seed']) == s and r['loss']})
                                               for s in seeds])
            print('refined disagreements switched unresolved', *(sum(int(r[j]) for r in group)
                  for j in ('refined', 'disagreements', 'switched', 'unresolved')))
            print('search CPU hours', round(sum(float(r['cpu_s']) for r in group)/3600, 3))
        passed = 0
        for k in picks:
            if k[0] != arm:
                continue
            cases = [checks[k, c] for c in panel]
            a = measurements[k]
            ok = (all(int(c['complete']) and int(c['headroom']) for c in cases)
                  and a['status'] == lots[k, 0]['status'] == 'ok')
            count = sum(t['status'] == 'ok' and 450e3 <= float(t['hz']) <= 550e3
                        for t in (lots[k, l] for l in LOTS[1:]))
            print(k, 'qualified', ok, 'lots', count)
            if ok:
                passed += 1
                values = np.array([max(float(c['settling_us']) for c in cases),
                                   *(float(a['bridge'+j]) for j in ('50', '84', '_imd')),
                                   *(float(lots[k, 0][j]) for j in ('mohm', 'reject_db'))])
                print('  worst settling µs, bridge 50/84/IMD, mΩ, rejection dB', values.round(3))
                paired[arm, int(k[1])] = values
        print(arm, 'qualified/starts', passed, len(seeds))
    deltas = [paired[arms[1], s]-paired[arms[0], s] for s in seeds if all((arm, s) in paired for arm in arms)]
    if deltas:
        print(f'matched qualifiers, median {arms[1]} minus {arms[0]}', len(deltas), np.median(deltas, axis=0).round(3))
    else:
        print('No matched qualifiers; cannot estimate a paired difference.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--islands', action='store_true')
    mode.add_argument('--structured', action='store_true')
    mode.add_argument('--staged', action='store_true')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--replay', action='store_true', help='use separate precision replay; keep original panel and lots')
    args = parser.parse_args()
    path = STRUCTURED if args.structured else ISLANDS if args.islands else OUT
    arms, seeds = ARMS, SEEDS
    if args.staged:
        from . import staged
        path, arms, seeds = staged.OUT, staged.ARMS, staged.SEEDS
        picks = freeze(path, arms=arms, seeds=seeds, steps=staged.STEPS, arch=ARCH)
    else:
        picks = freeze(path, arms=arms, seeds=seeds, arch=ARCH)
    with path.open() as file:
        rows = list(csv.DictReader(file))
    if not args.report and picks:
        multiprocessing.set_start_method('spawn')
        if not args.replay:
            front = frontier(rows)
            with path.with_stem(path.stem+'-front').open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=front[0])
                writer.writeheader()
                writer.writerows(front)
            run(partial(qualify, patterns=PATTERNS), ((r, c) for r in picks for c in CORNERS),
                path.with_stem(path.stem+'-check'), 14)
            run(partial(sensitivity, lots=LOTS), picks, path.with_stem(path.stem+'-lots'), 14)
        run(partial(audio, patterns=PATTERNS), ((r, 'own', np.fromstring(r['coordinates'], sep=' ')) for r in picks),
            path.with_stem(path.stem+'-replay' if args.replay else path.stem+'-audio'), 6)
    report(rows, picks, replay=args.replay, path=path, arms=arms, seeds=seeds)
