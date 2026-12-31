"""Freeze one winner per search, then measure actual switching with the physical reference."""
import argparse
import csv
import multiprocessing
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from .active_rc import amplifier
from .directed_growth import release
from .generation import run
from .generation_check import GRID, OPTIONS


def winners(path):
    groups = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            if not r['score']:
                continue
            if path.stem == 'refine-rc':
                groups[r['arm'].split('-')[-1], str(len(r['forms']))].append(r)
                continue
            groups[r['seed'], r['arm']].append(r)
            if path.stem == 'parsimony' and float(r['us']) <= 300 and int(r['rail']):
                groups['channels', str(len(r['forms']))].append(r)
    for (seed, arm), group in groups.items():
        yield min(group, key=lambda r: float(r['score'])), f'{seed}-{arm}'


def audio(idle):
    gain = np.abs(idle.response([1e3, 6e3, 19e3, 20e3]))
    hz = idle.branches[0].refined_frequency_hz.item()
    results = []
    for f, g in zip((1000, 6000), gain[:2], strict=True):
        for level in (.25, .5, .84):
            z = idle.distortion(f, level/g, bandwidth_hz=22e3)
            results.append((f'thd_{f}_{round(100*level)}', z, level, z.thd_db))
    for level in (.15, .2, .42):
        z = idle.imd((19e3, 20e3), level/gain[2:], bandwidth_hz=22e3)
        results.append((f'imd_{round(100*level)}', z, level, z.imd_db))
    for key, z, level, value in results:
        count = 2 if key.startswith('imd') else 1
        if not (abs(z.amplitudes[:count]/level-1).max() <= .01 and z.switching_frequency_hz > hz/2
                and z.max_switching_gap_s < 5/hz and np.isfinite(value)):
            raise ArithmeticError(f'tracking {key}')
    return {key: value for key, _, _, value in results}


def verify(task, *, build=amplifier, grid=GRID, band=(400e3, 650e3), diagnostic=None, target=None):
    r, label = task
    forms, x, delay = r['forms'], np.fromstring(r['coordinates'], sep=' '), float(r['delay'])
    shunt = bool(int(r['shunt']))
    rows = []
    for load in (4., 8., np.inf):
        row = {'label': label, 'seed': r['seed'], 'arm': r['arm'], 'step': r['step'], 'forms': forms,
               'shunt': int(shunt), 'load': load, 'status': 'ok', 'hz': None,
               'thd_1000_25': None, 'thd_1000_50': None, 'thd_1000_84': None,
               'thd_6000_25': None, 'thd_6000_50': None, 'thd_6000_84': None,
               'imd_15': None, 'imd_20': None, 'imd_42': None, 'terminal_1000': None,
               'terminal_6000': None, 'gain_error_db': None, 'rails': 0, 'recovered': 0,
               'us': None, 'bare_us': None}
        rows.append(row)
        try:
            trim = float(r['trim']) if 'trim' in r else None
            amp = build(forms, x, delay, load, trim=trim)
            protected = build(forms, x, delay, load, True, trim=trim) if shunt else amp
            for model in ([amp, protected] if shunt else [amp]):
                branches = model.loop.solve(grid, options=OPTIONS).branches
                if target is not None:
                    branches = sorted((b for b in branches if b.duties[-1] == .5 and b.stable[-1]),
                                      key=lambda b: abs(b.refined_frequency_hz[-1]-target))[:1]
                if len(branches) != 1 or not (np.array_equal(branches[0].duties, grid)
                        and branches[0].stable.all() and band[0] <= branches[0].refined_frequency_hz[-1] <= band[1]):
                    raise ArithmeticError('branch')
                if diagnostic:
                    row.update(diagnostic(branches[0], delay))
            selected = branches[0].refined_frequency_hz[-1] if target is not None else None
            idle = amp.at_idle(target_frequency_hz=selected, options=replace(OPTIONS, harmonics=1500))
            if selected is not None and abs(idle.branches[0].refined_frequency_hz.item()/selected-1) > .001:
                raise ArithmeticError('idle mismatch')
            row['hz'] = idle.branches[0].refined_frequency_hz.item()
            times, bare = [], []
            for sign in (-1, 1):
                us, rail = release(amp, idle, protected, sign*1.5, 160e-6)
                times.append(us)
                row['rails'] += int(rail)
                row['recovered'] += int(np.isfinite(us))
                if shunt:
                    bare.append(release(amp, idle, amp, sign*1.5, 160e-6)[0])
            row.update(us=np.max(times), bare_us=np.max(bare or times))
            if not np.isfinite(load):
                continue
            bridge = replace(idle, amp=build(forms, x, delay, load, bridge=True, trim=trim))
            row.update(audio(bridge))
            row['gain_error_db'] = np.max(abs(20*np.log10(abs(idle.response([1e3, 6e3, 19e3, 20e3])))))
            for f in (1000, 6000):
                tone = idle.distortion(f, .84, harmonics=22000//f, ramp_s=.005, settle_s=.005, cycles=f//100)
                if not (abs(tone.amplitudes[0]/.84-1) <= .01 and tone.switching_frequency_hz >= 200e3
                        and tone.max_switching_gap_s <= 8e-6 and np.isfinite(tone.thd_db)):
                    raise ArithmeticError(f'terminal tracking {f}')
                row[f'terminal_{f}'] = tone.thd_db
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            row['status'] = str(exc)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--workers', type=int, default=14)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    run(verify, winners(args.source), args.source.with_stem(args.source.stem+'-check'), args.workers)
