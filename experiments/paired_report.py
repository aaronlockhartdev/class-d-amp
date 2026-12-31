"""Summarize archived pair searches, not a second selection pass."""
from collections import Counter
from pathlib import Path

import numpy as np

from .active_report import read
from .paired_check import HOLDS, picks

DATA = Path(__file__).with_name('data')


def report():
    search = read(DATA/'paired.csv')
    print('search:', {k: sum(int(r[k]) for r in search) for k in ('draws', 'recovery', 'nominal', 'tried', 'paired')})
    growth = read(DATA/'paired-growth.csv')
    print('stage origin drawn stable tested median-THD best-THD')
    for key in dict.fromkeys((r['stage'], r['origin']) for r in growth):
        group = [r for r in growth if (r['stage'], r['origin']) == key]
        passed = [r for r in group if r['us']]
        thd = [float(r['thd']) for r in passed if r['thd']] or [np.nan]
        print(*key, len(group), sum(int(r['stable']) for r in group), len(passed),
              round(np.median(thd), 2), round(min(thd), 2))
    audio = read(DATA/'paired-audio.csv')
    locked = read(DATA/'paired-check.csv')
    print('label | nominal THD/IMD/high terminal | eligible | fallback | final by hold | rail | peak | short by hold')
    for label in picks(DATA/'paired.csv'):
        g = [r for r in locked if r['label'] == label]
        groups = [[r for r in g if int(r['linger_us']) == us] for us in HOLDS]
        assert all(len(panel) == 54 for panel in groups)
        first = groups[0]
        measurements = [r for r in audio if r['label'] == label]
        sound = 'control'
        if '-control-' not in label:
            assert len(measurements) == 9
            sound = 'failed'
            if all(r['status'] == 'ok' and r['smooth'] == '1' for r in measurements):
                sound = [round(max(float(r[key]) for r in measurements if r['load'] != 'inf'
                                   for key in keys.split()), 2) for keys in
                         ('thd_1000_25 thd_1000_50 thd_6000_25 thd_6000_50', 'imd_15 imd_20',
                          'terminal_1000 terminal_6000')]
        print(label, sound, sum(int(r['eligible']) for r in first)//6,
              sum(r['fallback'] == 'TARGET' for r in first),
              [sum(r['final'] == 'TARGET' for r in panel) for panel in groups],
              sum(int(r['rail']) for r in first), round(max(float(r['peak']) for r in first), 2),
              [sum(r['short'] == '1' for r in panel) for panel in groups])
    for us in HOLDS:
        suffix = '' if us == 40 else f'-{us}'
        jitter = read(DATA/f'paired-jitter{suffix}.csv')
        for label in sorted({r['label'] for r in jitter}):
            group = [r for r in jitter if r['label'] == label]
            assert len(group) == 360
            print(label, us, Counter(r['final'] for r in group), 'rail and short counts:',
                  [sum(int(r[k]) for r in group) for k in ('rail', 'entry_short', 'release_short', 'handoff_short')])


if __name__ == '__main__':
    report()
