"""Read completed graph search and replay archives, keeping every planned start in the denominator."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .graph import ARMS, FORMS, SEEDS
from .graph_check import CORNERS, freeze, paths


def key(r):
    return r['arm'], r['seed'], r['forms']


def corners(rows):
    return float(rows['load']), float(rows['henry']), float(rows['scale']), int(rows['lot'])


def validated(path, expected, index):
    data = {}
    with path.open() as file:
        for r in csv.DictReader(file):
            k = index(r)
            if k in data or k not in expected or r['step'] != expected[k]['step']:
                raise ValueError(f'{path}: duplicate or wrong finalist {k}')
            data[k] = r
    if len(data) != len(expected):
        raise ValueError(f'{path}: {len(data)} of {len(expected)}')
    return data


def report(path):
    winners = {key(r): r for r in freeze(path)}
    panel = [(c.ohms, c.henry, c.scale, c.lot) for c in CORNERS]
    checks = validated(path.with_stem('graph-check'), {(k, c): r for k, r in winners.items() for c in panel},
                       lambda r: (key(r), corners(r)))
    audio = validated(path.with_stem('graph-audio'),
                      {(k, name): r for k, r in winners.items() for _, name, _ in paths(r)},
                      lambda r: (key(r), r['route']))
    valid = set()
    for arm in ARMS:
        keys = [k for k in winners if k[0] == arm]
        recovered = [k for k in keys if all(int(checks[k, c]['qualified']) for c in panel)]
        tracked = [k for k in recovered if all(int(checks[k, c]['complete']) for c in panel)]
        ready = [k for k in tracked if audio[k, 'own']['status'] == 'ok']
        valid.update(ready)
        print(arm, 'starts/frozen/recovery/response/audio', len(SEEDS)*len(FORMS), len(keys),
              len(recovered), len(tracked), len(ready))
        if arm != 'cascade':
            deltas = [float(winners['cascade', s, f]['loss'])-float(winners[arm, s, f]['loss'])
                      for _, s, f in keys if ('cascade', s, f) in winners]
            print('  lower training loss vs cascade', sum(d > 0 for d in deltas), '/', len(deltas),
                  'median improvement', round(np.median(deltas), 3))
    for name in ('own', 'error', 'direct'):
        rows = [r for (_, route), r in audio.items() if route == name]
        print(name, 'audio', dict(Counter(r['status'] for r in rows)),
              'within 1% response', sum(bool(r['error']) and float(r['error']) <= .01 for r in rows))
    print('arm seed form | training loss | bridge 50/84/IMD | fixed 50/84/IMD | mOhm rejection')
    for k in sorted(valid, key=lambda k: float(winners[k]['loss'])):
        w, a = winners[k], audio[k, 'own']
        print(*k, round(float(w['loss']), 2), *(round(float(a[p+j]), 2) for p in ('bridge', 'fixed')
              for j in ('50', '84', '_imd')), *(round(float(w[j]), 2) for j in ('mohm', 'reject_db')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    report(parser.parse_args().source)
