"""Summarize frozen netlists; component-lot and reversion probes are diagnostic only."""
import argparse
import csv
import multiprocessing
from functools import partial
from pathlib import Path

import numpy as np

from .generation import run
from .graph_ablate import ablate
from .graph_report import corners, key, validated
from .mesh_lots import sensitivity
from .parts import ARMS, SEEDS, tasks, topology
from .parts_check import CORNERS, winners
from .parts_plant import PINS, C, links

LOTS = (0, *range(10601, 10665))


def reachable(x, *, loaded=False):
    """Trace back from both comparator and detector, including switch parasitics."""
    live = {1, 2, 3, 4}
    if loaded:
        live.add(-1)  # Terminal-connected networks draw real current.
    components = topology(x)
    while True:
        before = len(live)
        for i, j, _ in components:
            if j in live:
                live.add(i)
            if (i > 0 or (loaded and i == -1)) and i in live:
                live.add(j)
        for j in range(int(x[-1])):
            if -5-j in live:
                live.update((PINS+2*j+1, PINS+2*j+2))
        if len(live) == before:
            return live


def unused(x):
    live = reachable(x)
    return [j+1 for j in range(int(x[-1])) if -5-j not in live]


def restore(x, n, *, start):
    if n != start[-1] or topology(start) == topology(x):
        return
    # Preserve tuned values in surviving slots, even when retapped. Restore
    # the original SI value for deleted parts and changes of physical units.
    y = x.copy()
    old, new = links(start), links(y)
    reset = (new[:, 2] == 0) | (old[:, 2] == 0) | ((old[:, 2] == C) != (new[:, 2] == C))
    new[reset, 3] = old[reset, 3]
    new[:, :3] = old[:, :3]
    yield 'restore', y


def diagnose(path, starts):
    picks = winners(path)
    run(partial(sensitivity, lots=LOTS), picks, path.with_stem('parts-lots'), 6)
    rows = []
    for r in picks:
        if r['arm'] == 'open':
            rows.extend(ablate(r, cuts=partial(restore, start=starts[r['seed']])))
    if rows:
        with path.with_stem('parts-restore').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def report(path, starts):
    picks = {key(r): r for r in winners(path)}
    panel = [(c.ohms, c.henry, c.scale, c.lot) for c in CORNERS]
    checks = validated(path.with_stem('parts-check'), {(k, c): r for k, r in picks.items() for c in panel},
                       lambda r: (key(r), corners(r)))
    audio = validated(path.with_stem('parts-audio'), picks, key)
    lots = validated(path.with_stem('parts-lots'), {(k, l): r for k, r in picks.items() for l in LOTS},
                     lambda r: (key(r), int(r['lot'])))
    with path.open() as file:
        batches = list(csv.DictReader(file))
    scores = {}
    for arm in ARMS:
        group = [r for r in batches if r['arm'] == arm]
        keys = sorted((k for k in picks if k[0] == arm), key=lambda k: float(picks[k]['loss']))
        print(arm, 'draws/viable/tested/pass/changed/pass changed',
              *(sum(int(r[j]) for r in group) for j in
                ('draws', 'viable', 'tested', 'passed', 'changed', 'changed_passes')))
        print(' seed n parts edits | loss passes valid | kHz bridge50/84/IMD fixed50/84/IMD mOhm dB | lots ok/in band')
        valid = 0
        for k in keys:
            r, a = picks[k], audio[k]
            scores[arm, k[1]] = float(r['loss'])
            x = np.fromstring(r['coordinates'], sep=' ')
            edits = '-' if arm == 'fresh' else (links(x)[:, :3] != links(starts[k[1]])[:, :3]).any(axis=1).sum()
            ok = all(int(checks[k, c]['complete']) for c in panel) and a['status'] == 'ok'
            valid += ok
            spread = [lots[k, l] for l in LOTS if l]
            if unused(x):
                print('  no path from amp output to either comparator or detector:', unused(x))
            print(' ', k[1], len(k[2]), len(topology(x)), edits, round(float(r['loss']), 2),
                  sum(int(checks[k, c]['passes']) for c in panel), int(ok), round(float(r['hz'])/1e3, 1),
                  *(round(float(a[p+j] or 'nan'), 2) for p in ('bridge', 'fixed') for j in ('50', '84', '_imd')),
                  *(round(float(r[j]), 2) for j in ('mohm', 'reject_db')),
                  sum(t['status'] == 'ok' for t in spread), sum(450e3 <= float(t['hz'] or 0) <= 550e3 for t in spread))
        print(' starts/frozen/complete', len(SEEDS), len(keys), valid)
    gains = [v-scores['open', s] for (arm, s), v in scores.items() if arm == 'fixed' and ('open', s) in scores]
    if gains:
        print('open wins/pairs/median dB:', sum(d > 0 for d in gains), len(gains), round(np.median(gains), 3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--mesh', type=Path, default=Path('experiments/data/mesh.csv'))
    parser.add_argument('--diagnose', action='store_true')
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    starts = {str(s): x for s, a, x, _ in tasks(args.mesh) if a == 'fixed'}
    (diagnose if args.diagnose else report)(args.source, starts)
