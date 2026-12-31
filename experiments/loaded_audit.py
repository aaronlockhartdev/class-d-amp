"""Read-only founder and distortion diagnostics for the archived loaded study."""
import csv
import json
from pathlib import Path

import numpy as np

from socd.sim import Loop

from .challenge import CENTER, SCAN, delays
from .evolution import DRAWS
from .graph_report import key, validated
from .loaded_check import ARCH, ARMS, SEEDS, freeze
from .study_plant import Corner, matrices

DATA = Path(__file__).with_name('data') / 'loaded.csv'


def founders(group):
    # The operator name can change to 'branch' even for a fresh draw. Follow
    # both parent IDs, not the operator, and include non-winning eligibles.
    roots, eligible, later = {}, set(), []
    first = next(i for i, r in enumerate(group) if r['parents'])
    for step, row in enumerate(group):
        for i, item in enumerate(row['lineage'].split()):
            uid = step*DRAWS+i
            left, right, _, status = item.split(':')
            parents = [roots[int(p)] for p in (left, right) if p != '-']
            roots[uid] = set.union(*parents) if parents else {uid}
            if not parents and step > first:
                later.append(status)
        for p in json.loads(row['eligible']):
            eligible.update(roots[step*DRAWS+p['index']])
    return eligible, group[:first+1], later


def audit():
    picks = freeze(DATA, arms=ARMS, seeds=SEEDS, arch=ARCH)
    audio = validated(DATA.with_stem('loaded-replay'), {key(r): r for r in picks}, key)
    with DATA.open() as file:
        rows = list(csv.DictReader(file))
    for arm in ARMS:
        initial, later, points = [], [], []
        for seed in SEEDS:
            group = [r for r in rows if r['arm'] == arm and int(r['seed']) == seed]
            roots, start, fresh = founders(group)
            print(arm, seed, 'founder IDs', sorted(roots))
            initial.extend(start)
            later.extend(fresh)
            points.extend(p for r in group for p in json.loads(r['eligible']))
        print('before first parents, inclusive: draws valid paired viable tested passed',
              *(sum(int(r[k]) for r in initial) for k in ('draws', 'valid', 'paired', 'viable', 'tested', 'passed')))
        print('later fresh: draws viable scored zero/one miss', len(later), sum(s != '-' for s in later),
              sum(s.isdigit() for s in later), sum(s in ('0', '1') for s in later))
        print('eligible, best estimated THD50, THD84 ≤ −100 count, min mΩ, max rejection', len(points),
              min(p['thd50'] for p in points), sum(p['thd84'] <= -100 for p in points),
              min(p['mohm'] for p in points), max(p['reject_db'] for p in points))
        measured = [[float(a[k]) for k in ('bridge50', 'bridge84', 'bridge_imd')]
                    for a in audio.values() if a['arm'] == arm and a['status'] == 'ok']
        print('measured finalists, median 50/84/IMD', len(measured), np.median(measured, axis=0).round(3))

    # Recheck every apparent high-level target hit, without changing selection.
    hits = {}
    for row in rows:
        for p in json.loads(row['eligible']):
            if p['thd84'] <= -100:
                uid = int(row['step'])*DRAWS+p['index']
                hits.setdefault(key(row), {})[uid] = np.fromstring(p['coordinates'], sep=' ')
    for k, points in hits.items():
        x = np.stack(list(points.values()))
        a, b, c = matrices(k[2], ARCH, x, Corner(4.), False)
        loop = Loop(a, b[:, :, 0], c[0, :-2], delay=delays(x))
        scan = loop.characterize((.08, .92), target_frequency_hz=CENTER, mode='screen', options=SCAN, duty_points=17)
        refined = scan.estimate_distortion(6000, .84, bandwidth_hz=22000).thd_db
        print(k, '9-point hits / resolved at 17 / still hits', len(points), np.isfinite(refined).sum(),
              (refined <= -100).sum())
        for r in picks:
            if key(r) == k and float(r['thd84']) <= -100:
                i = list(points).index(int(r['winner']))
                values = [float(r['thd84']), refined[i], float(audio[k]['bridge84'])]
                print('finalist THD84 at 9 / 17 duties / switched', np.round(values, 3))


if __name__ == '__main__':
    audit()
