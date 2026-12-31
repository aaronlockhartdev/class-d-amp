"""Matched-pair analysis of complete archived challenge rows."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .challenge import ARMS, FORMS, SEEDS
from .challenge_check import freeze
from .study_panel import CORNERS


def key(r):
    return r['arm'], r['forms'], r['seed']


def report(path):
    winners = {key(r): r for r in freeze(path)}
    results = defaultdict(list)
    with path.with_stem('challenge-check').open() as file:
        for r in csv.DictReader(file):
            results[key(r)].append(r)
    expected = {(c.ohms, c.henry, c.scale, c.lot) for c in CORNERS}
    passed = set()
    for k in winners:
        rows = results[k]
        observed = {(float(r['load']), float(r['henry']), float(r['scale']), int(r['lot'])) for r in rows}
        if observed != expected or len(rows) != len(expected):
            raise ValueError(f'incomplete or duplicate validation rows: {k}')
        if all(int(r['qualified']) for r in rows):
            passed.add(k)
    for arm in ARMS:
        keys = [k for k in winners if k[0] == arm]
        high = [k for k in keys if float(winners[k]['ancestor_hz']) > 550e3]
        print(arm, 'starts', len(SEEDS)*len(FORMS), 'in band', len(keys), 'qualified', len(passed.intersection(keys)),
              'fast ancestry', len(high), 'qualified with fast ancestry', len(passed.intersection(high)))
    for label, valid in [('training', winners), ('qualified', passed)]:
        pairs = [(winners['hard', f, s], winners['target', f, s]) for arm, f, s in valid
                 if arm == 'hard' and ('target', f, s) in valid]
        print(label, 'lower search loss for hard:', sum(float(a['loss']) < float(b['loss']) for a, b in pairs),
              'of', len(pairs))
    with path.with_stem('challenge-power').open() as file:
        power = {key(r): r for r in csv.DictReader(file) if float(r['ns']) == 1.25 and float(r['dead_ns']) > 0}
    with path.with_stem('challenge-audio').open() as file:
        audio = {key(r): r for r in csv.DictReader(file)}
    if set(audio) != set(winners) or set(power) != set(winners) | {('fit', 'Ncore', '0')}:
        raise ValueError('incomplete audio or power results')
    for arm in ARMS:
        ready = [k for k in passed if k[0] == arm and audio[k]['status'] == 'ok']
        print(arm, 'qualified with complete audio', len(ready), 'fast ancestry',
              sum(float(winners[k]['ancestor_hz']) > 550e3 for k in ready))
    print('qualified: arm forms seed idle_kHz ancestor_max_kHz THD50 THD84 IMD20 mOhm rejection_dB idle_switch_W')
    for k in sorted(passed, key=lambda k: float(winners[k]['loss'])):
        p, a = power[k], audio[k]
        if a['status'] != 'ok':
            print(*k, a['status'])
            continue
        print(*k, round(float(p['idle'])/1000, 2), round(float(winners[k]['ancestor_hz'])/1000, 2),
              *(round(float(a[j]), 2) for j in ('thd_6000_50', 'thd_6000_84', 'imd_20')),
              *(round(float(p[j]), 3) for j in ('mohm', 'reject_db', 'idle_w')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    report(parser.parse_args().source)
