"""Freeze the zero-miss winners before any held-out testing; never promote a runner-up."""
import argparse
import csv
import multiprocessing
from dataclasses import replace
from pathlib import Path

import numpy as np

from socd.sim import Amplifier

from .active_check import audio
from .carrier_check import GRID, trace
from .generation import run
from .generation_check import OPTIONS
from .paired import BAND, TARGET, delays
from .paired_check import inventory
from .priorities import FIELDS
from .study import ARMS, BATCHES, ERRORS, FORMS, SEEDS
from .study_panel import CORNERS, GRIDS_NS, PATTERNS, RANK, detector
from .study_plant import matrices, model, system, trials

KEY = ('arm', 'seed', 'channels')
OFF = np.array([1., 0., 10., 1., 0.])


def freeze(source):
    candidates = {}
    seen = set()
    expected = {(arm, str(seed), str(len(f)), str(step), str(size)) for arm in ARMS
                for seed in SEEDS for f in FORMS for step, size in enumerate(BATCHES)}
    with source.open() as file:
        for r in csv.DictReader(file):
            key = tuple(r[k] for k in KEY)
            task = (*key, r['step'], r['draws'])
            if task in seen or task not in expected:
                raise ValueError(f'duplicate or unknown batch: {task}')
            seen.add(task)
            if r['misses'] == '0':
                rank = tuple(float(r[k]) for k in RANK)
                if key not in candidates or rank < candidates[key][0]:
                    candidates[key] = rank, r
    if seen != expected:
        raise ValueError(f'incomplete search: {len(seen)} of {len(expected)} batches')
    return [r for _, r in candidates.values()]


def identity(r, corner):
    return {**{k: r[k] for k in (*KEY, 'forms', 'arch', 'step')}, 'load': corner.ohms,
            'henry': corner.henry, 'scale': corner.scale, 'lot': corner.lot}


def audit(task, *, dead_us=0., target=TARGET, patterns=PATTERNS):
    r, corner = task
    f, arch, x = r['forms'], r['arch'], np.fromstring(r['coordinates'], sep=' ')
    trim = float(r['trim'])
    policy = detector(np.fromstring(r['policy'], sep=' '), corner)
    delay = delays(x)*corner.scale
    row = {**identity(r, corner), 'nominal': 0, 'recovery': 0, 'normal_hz': None, 'recovery_hz': None,
           'min_pulse_ns': None, 'max_modes': None, 'unresolved': None, 'inventory_error': '',
           'passes': 0, 'bare_passes': 0, 'clean_visits': 0, 'peak_visits': 0, 'deferred': 0,
           'exit_us': None, 'sat_us': None, 'slew_us': None, 'grid_disagreements': None,
           'failed_cases': '', 'replay_error': '', 'qualified': 0}
    try:
        normal = model(f, arch, x, corner, False, trim)
        branches = normal.loop.solve(GRID, options=OPTIONS).branches
        branch = min((b for b in branches if b.duties[-1] == .5 and b.stable[-1]),
                     key=lambda b: abs(b.refined_frequency_hz[-1]-target))
        hz = branch.refined_frequency_hz[-1]
        row['normal_hz'] = hz
        if np.array_equal(branch.duties, GRID) and branch.stable.all() and BAND[0] <= hz <= BAND[1]:
            width = trace(branch, delay)['pulse_ns']
            row.update(min_pulse_ns=width, nominal=int(width >= 80 and width > delay*1e9))
        safe = model(f, arch, x, corner, True, trim)
        info, _ = inventory(safe, delay, multimode=arch == 'net:loaded')
        row.update(recovery=int(info['eligible'] and info['pulse_ns'] >= 80), recovery_hz=info['idle_hz'],
                   max_modes=info['max_modes'], unresolved=info['unresolved'])
    except ERRORS as exc:
        row['inventory_error'] = str(exc) or type(exc).__name__
    ok = []
    if arch == 'net:loaded':
        row['settling_us'] = None
    try:
        for ns in GRIDS_NS:
            plant = system(f, arch, x, corner, trim, ns)
            wired = arch in ('net:parts', 'net:loaded')
            _, values, passed = trials(plant, corner, patterns, policy, len(f), dead_us=dead_us, wired=wired)
            if arch == 'net:loaded':
                _, timing, _ = trials(plant, corner, patterns, policy, len(f), dead_us=dead_us, wired=True, strict=True)
                if not np.isfinite(timing).all():
                    raise ArithmeticError('nonfinite settling')
                row['settling_us'] = max(row['settling_us'] or 0., timing[:, 2].max())
            ok.append(passed)
        off = np.array([0., 0., np.inf, 1., 0.]) if wired else OFF
        _, _, bare = trials(plant, corner, patterns, off, len(f), dead_us=dead_us, wired=wired)
        data = dict(zip(FIELDS, values.T, strict=True))
        both = np.logical_and.reduce(ok)
        row.update(passes=int(both.sum()), bare_passes=int(bare.sum()), clean_visits=int(data['visits'][-2:].sum()),
                   peak_visits=int(data['visits'].max()), deferred=int(data['deferred'].sum()),
                   exit_us=data['exit_us'].max(), sat_us=data['sat_us'].max(), slew_us=data['slew_us'].max(),
                   grid_disagreements=int((ok[0] != ok[1]).sum()),
                   failed_cases=' '.join(map(str, np.flatnonzero(~both))),
                   qualified=int(row['nominal'] and row['recovery'] and both.all()))
    except ERRORS as exc:
        row['replay_error'] = str(exc) or type(exc).__name__
    return [row]


def measure(task, *, target=TARGET):
    # Continuous switching measurement with finite linear amplifiers, NOT the
    # time-quantized nonlinear trace. Don't infer audio quality from the screen.
    r, corner = task
    f, arch, x = r['forms'], r['arch'], np.fromstring(r['coordinates'], sep=' ')
    row = {**identity(r, corner), 'status': 'ok', 'hz': None, 'gain_error_db': None,
           **{f'thd_{freq}_{level}': None for freq in (1000, 6000) for level in (25, 50, 84)},
           'imd_15': None, 'imd_20': None, 'imd_42': None, 'terminal_1000': None, 'terminal_6000': None}
    try:
        a, b, c = matrices(f, arch, x[None], corner, False, float(r['trim']))
        delay = delays(x)*corner.scale
        terminal = Amplifier(a[0], b[0], c[:, :-2], c[:, -2:], delay)
        idle = terminal.at_idle(target_frequency_hz=target, options=replace(OPTIONS, harmonics=1500))
        row['hz'] = idle.branches[0].refined_frequency_hz.item()
        if not BAND[0] <= row['hz'] <= BAND[1]:
            raise ArithmeticError('idle range')
        obs = c.copy()
        obs[1] = 0
        obs[1, -2] = 1
        bridge = Amplifier(a[0], b[0], obs[:, :-2], obs[:, -2:], delay)
        row.update(audio(replace(idle, amp=bridge)))
        row['gain_error_db'] = np.max(abs(20*np.log10(abs(idle.response([1e3, 6e3, 19e3, 20e3])))))
        for freq in (1000, 6000):
            tone = idle.distortion(freq, .84, harmonics=22000//freq, ramp_s=.005, settle_s=.005, cycles=freq//100)
            if not (abs(tone.amplitudes[0]/.84-1) <= .01 and tone.switching_frequency_hz >= 200e3
                    and tone.max_switching_gap_s <= 8e-6 and np.isfinite(tone.thd_db)):
                raise ArithmeticError(f'terminal tracking {freq}')
            row[f'terminal_{freq}'] = tone.thd_db
    except ERRORS as exc:
        row['status'] = str(exc) or type(exc).__name__
    return [row]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--workers', type=int, default=14)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    winners = freeze(args.source)
    print(f'{len(winners)} frozen candidates', flush=True)
    run(audit, ((r, c) for r in winners for c in CORNERS), args.source.with_stem('study-check'), args.workers)
    run(measure, ((r, c) for r in winners for c in CORNERS if not c.lot and np.isfinite(c.ohms)),
        args.source.with_stem('study-audio'), args.workers)
