"""Independent replay of a frozen wiring search and same-circuit input ablations."""
import argparse
import csv
import multiprocessing
from dataclasses import replace
from pathlib import Path

import numpy as np

from .challenge import CENTER, DEAD_US, FREQ, in_band
from .generation import run
from .generation_check import OPTIONS
from .graph import ARMS, FORMS, SEEDS, STEPS, N, route, wires
from .study import ERRORS
from .study_check import audit, identity
from .study_plant import Corner, bridge_output, model

NOMINAL = Corner(4.)
CORNERS = tuple(Corner(r, scale=d) for r in (4., 8., np.inf) for d in (.95, 1., 1.05)) + (
    Corner(4., 130e-6, 1.05, 9821), Corner(8., 310e-6, .95, 9822),
    Corner(4., 420e-6, .95, 9823), Corner(np.inf, scale=1.05, lot=9824))
PATTERNS = (
    ('step', 1.09, 81., -.71, .37), ('step', -1.92, 460., .69, .83),
    ('step', -1.51, 197., 0., .48), ('step', 1.39, 288., .39, .16),
    ('burst', -1.53, 351., -.74, .57), ('two', 1.48, 331., .71, .41),
    ('clean', .84, 227., .84, .31), ('two', -.84, 219., -.84, .64))


def freeze(path, *, arms=ARMS, steps=STEPS, draws=N):
    expected = {(arm, s, f, i) for arm in arms for s in SEEDS for f in FORMS for i in range(steps)}
    best = {}
    with path.open() as file:
        for r in csv.DictReader(file):
            k = r['arm'], int(r['seed']), r['forms']
            if (*k, int(r['step'])) not in expected or int(r['draws']) != draws:
                raise ValueError('duplicate or unknown search batch')
            expected.remove((*k, int(r['step'])))
            if r['loss'] and (k not in best or float(r['loss']) < float(best[k]['loss'])):
                best[k] = r
    if expected:
        raise ValueError(f'{len(expected)} missing search batches')
    return list(best.values())


def check(task, *, patterns=PATTERNS):
    r, corner = task
    row, = audit(task, dead_us=DEAD_US, target=CENTER, patterns=patterns)
    if not corner.lot and corner.scale == 1:
        row['qualified'] &= int(row['normal_hz'] is not None and in_band(np.array([row['normal_hz']])))
    row.update(tracking=None, phase=None, safe_dc=None, response_error='', complete=0)
    f, arch = r['forms'], r['arch']
    x = np.fromstring(r['coordinates'], sep=' ')
    try:
        def response(safe, freq):
            amp = model(f, arch, x, corner, safe, float(r['trim']))
            return amp.response(freq, target_frequency_hz=CENTER, options=OPTIONS)

        ref = response(False, FREQ)
        error = max(abs(abs(ref)-1))
        phase = max(abs(np.angle(ref, deg=True)))
        dc = response(True, 0.).real.item()
        # Do not claim that a recovery loop tracks audio as accurately as the performance loop.
        row.update(tracking=error, phase=phase, safe_dc=dc,
                   complete=int(row['qualified'] and error <= .01 and phase <= 10 and dc > 0))
    except ERRORS as exc:
        row['response_error'] = str(exc) or type(exc).__name__
    return [row]


def paths(r):
    # Freeze the feedback and detector, not the unknown source sensitivity.
    # A route gets one calibration at nominal 4 ohms, including direct even
    # if it requires a source larger than the allowed implementation budget.
    x = np.fromstring(r['coordinates'], sep=' ')
    for name in ('own', 'error', 'direct'):
        y = route(x, len(r['forms']), name)
        # A restore switch on an already full reference leg has no effect.
        if name == 'error' and (wires(x, len(r['forms']))[:, 5] == 1).all():
            continue
        yield r, name, y


def audio(task, *, patterns=PATTERNS):
    r, name, x = task
    f, arch = r['forms'], r['arch']
    row = dict(**identity(r, NOMINAL), route=name, trim=None, error=None, phase=None, safe_dc=None,
               recovery=None, bridge50=None, bridge84=None, bridge_imd=None, fixed50=None, fixed84=None,
               fixed_imd=None, fixed_error=None, status='ok', replay_error='')
    try:
        trim = float(r['trim'])
        if name != 'own':
            raw = model(f, arch, x, NOMINAL, False)
            trim = 1/abs(raw.response(1e3, target_frequency_hz=CENTER, options=OPTIONS)).item()
        row['trim'] = trim
        amp = model(f, arch, x, NOMINAL, False, trim)
        idle = amp.at_idle(target_frequency_hz=CENTER, options=replace(OPTIONS, harmonics=1500))
        ref = idle.response(FREQ)
        row.update(error=abs(abs(ref)-1).max(), phase=abs(np.angle(ref, deg=True)).max())
        try:
            # Same nominal corner, policy and dead time as in the primary audit.
            variant = dict(r, coordinates=' '.join(map(str, x)), trim=trim)
            info, = check((variant, NOMINAL), patterns=patterns)
            row.update(safe_dc=info['safe_dc'], recovery=info['passes'],
                       replay_error=info['replay_error'] or info['inventory_error'] or info['response_error'])
        except ERRORS as exc:
            row['replay_error'] = str(exc) or type(exc).__name__
        bridge = bridge_output(idle, f, arch, x, NOMINAL, trim)
        for port, bench in (('bridge', bridge), ('fixed', idle)):
            gains = abs(bench.response([6e3, 19e3, 20e3])) if port == 'bridge' else np.ones(3)
            worst = 0.
            for label, level in (('50', .50), ('84', .84), ('_imd', .20)):
                if label == '_imd':
                    z = bench.imd((19e3, 20e3), level/gains[1:], bandwidth_hz=22e3, cycles=8 if port == 'fixed' else None)
                    count, value = 2, z.imd_db
                else:
                    z = bench.distortion(6e3, level/gains[0], bandwidth_hz=22e3, cycles=16 if port == 'fixed' else None)
                    count, value = 1, z.thd_db
                if not np.isfinite(value) or z.switching_frequency_hz < 200e3 or z.max_switching_gap_s > 8e-6:
                    raise ArithmeticError(f'{port} carrier {label}')
                worst = max(worst, abs(z.amplitudes[:count]/level-1).max())
                row[port+label] = value
            if port == 'fixed':
                row['fixed_error'] = worst
            if worst > .01:
                raise ArithmeticError(f'{port} tracking')
    except ERRORS as exc:
        row['status'] = str(exc) or type(exc).__name__
    return [row]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    picks = freeze(args.source)
    print(len(picks), 'frozen finalists', flush=True)
    run(check, ((r, c) for r in picks for c in CORNERS), args.source.with_stem('graph-check'), 14)
    run(audio, (task for r in picks for task in paths(r)), args.source.with_stem('graph-audio'), 14)
