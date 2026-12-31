"""Report complete study stages only, keeping all planned cells in the denominator."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .study import ARMS, FORMS, SEEDS
from .study_check import KEY, freeze
from .study_panel import CORNERS


def key(row):
    return tuple(row[k] for k in KEY)


def grouped(path, winners, corners):
    groups = defaultdict(list)
    if not path.exists():
        return None
    expected = {(c.ohms, c.henry, c.scale, c.lot) for c in corners}
    with path.open() as file:
        for r in csv.DictReader(file):
            k = key(r)
            if k not in winners or r['step'] != winners[k]['step']:
                raise ValueError(f'wrong finalist in {path}: {k}')
            groups[k].append(r)
    for k in winners:
        rows = groups[k]
        found = {(float(r['load']), float(r['henry']), float(r['scale']), int(r['lot'])) for r in rows}
        if len(found) != len(rows) or found-expected:
            raise ValueError(f'unexpected or duplicate corner in {path}: {k}')
        if found != expected:
            return None
    return groups


def report(source):
    winners = {key(r): r for r in freeze(source)}
    with source.open() as file:
        batches = list(csv.DictReader(file))
    checks = grouped(source.with_stem('study-check'), winners, CORNERS)
    audio = grouped(source.with_stem('study-audio'), winners, [c for c in CORNERS if not c.lot and np.isfinite(c.ohms)])
    print('Held-out checks:', 'complete' if checks is not None else 'pending')
    print('Audio:', 'complete' if audio is not None else 'pending')
    for arm in ARMS:
        rows = [r for r in batches if r['arm'] == arm]
        cells = [k for k in winners if k[0] == arm]
        print(arm, {field: sum(int(r[field]) for r in rows) for field in
                    ('draws', 'nominal', 'paired', 'estimated', 'attempts', 'tested', 'passed')})
        print(f'  training finalists {len(cells)}/{len(SEEDS)*len(FORMS)}')
        if checks is None:
            continue
        passed = [k for k in cells if all(int(r['qualified']) for r in checks[k])]
        print('  qualified across all corners:', len(passed))
        if audio is None:
            continue
        for forms in FORMS:
            n = str(len(forms))
            measured = [k for k in passed if k[2] == n and all(r['status'] == 'ok' for r in audio[k])]
            print(f'  {n} channels: {len(measured)}/{len(SEEDS)} qualified with complete audio')
            for k in measured:
                fields = ('thd_6000_50', 'imd_20', 'thd_6000_84', 'terminal_6000')
                worst = [max(float(r[f]) for r in audio[k]) for f in fields]
                print('   ', k[1], winners[k]['arch'], 'worst dB (50%, IMD, 84%, terminal 84%):',
                      *(f'{v:.2f}' for v in worst))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    report(parser.parse_args().source)
