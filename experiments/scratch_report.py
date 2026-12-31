"""Account for every scratch start, including those with no in-band survivor."""
import csv

import numpy as np

from .challenge import in_band
from .graph_report import corners, key, validated
from .parts import topology
from .parts_report import unused
from .scratch import OUT, SEEDS, STEPS
from .scratch_check import CORNERS, LOTS, freeze


def report(path):
    picks = {key(r): r for r in freeze(path)}
    with path.open() as f:
        rows = list(csv.DictReader(f))
    print('draws/viable/tested/passed', *(sum(int(r[k]) for r in rows) for k in ('draws', 'viable', 'tested', 'passed')))
    for end in (16, 32, 64, STEPS):
        best = {}
        for r in rows:
            if r['loss'] and int(r['step']) < end:
                s = r['seed']
                best[s] = min(float(r['loss']), best.get(s, np.inf))
        print(end, 'batches, in-band survivors/seeds, median loss:', len(best), len(SEEDS),
              round(np.median(list(best.values())), 3) if best else '-')
    panel = [(c.ohms, c.henry, c.scale, c.lot) for c in CORNERS]
    checks = validated(path.with_stem('scratch-check'), {(k, c): r for k, r in picks.items() for c in panel},
                       lambda r: (key(r), corners(r)))
    lots = validated(path.with_stem('scratch-lots'), {(k, l): r for k, r in picks.items() for l in LOTS},
                     lambda r: (key(r), int(r['lot'])))
    audio = validated(path.with_stem('scratch-audio'), picks, key)
    print('seed step amps unused parts loss passes qualified kHz bridge50/84/IMD fixed50/84/IMD mOhm dB lots ok/in band')
    qualified = 0
    for k, r in sorted(picks.items(), key=lambda pair: float(pair[1]['loss'])):
        x = np.fromstring(r['coordinates'], sep=' ')
        a = audio[k]
        ok = all(int(checks[k, c]['complete']) for c in panel) and a['status'] == 'ok'
        qualified += ok
        spread = [lots[k, l] for l in LOTS if l]
        print(k[1], r['step'], r['channels'], len(unused(x)), len(topology(x)), round(float(r['loss']), 2),
              sum(int(checks[k, c]['passes']) for c in panel), int(ok), round(float(r['hz'])/1e3, 2),
              *(round(float(a[p+j] or 'nan'), 2) for p in ('bridge', 'fixed') for j in ('50', '84', '_imd')),
              *(round(float(r[j]), 2) for j in ('mohm', 'reject_db')),
              sum(t['status'] == 'ok' for t in spread), in_band_count(spread))
    print('qualified/frozen/starts', qualified, len(picks), len(SEEDS))


def in_band_count(spread):
    return in_band(np.array([[float(t['hz'] or 0)] for t in spread])).sum()


if __name__ == '__main__':
    report(OUT)
