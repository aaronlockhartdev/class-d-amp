"""Frozen 500 kHz pilot. Compare to an assumed LC realization, not NC1200 hardware."""
import argparse
import csv
import multiprocessing
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from socd.sim import Amplifier

from .active_check import audio
from .challenge import ARMS, CENTER, DEAD_US, FORMS, FREQ, SEEDS, STEPS, N, in_band
from .explore_recovery import amplifier, plant_matrices
from .generation import run
from .generation_check import OPTIONS
from .paired import delays
from .priorities import DEVICE, evaluate, simulate, stimulus
from .reference_loops import NCORE, direct_input
from .study_check import OFF, audit, measure
from .study_panel import CORNERS
from .study_plant import Corner, matrices, system

NOMINAL = Corner(4.)
COMMON = np.array([2., 1., .25, .06, 30.])
STEPS_ZERO = tuple(('step', sign*amp, hold, 0., phase) for amp, hold in ((1.1, 90.), (1.5, 160.), (2., 500.))
                   for sign in (-1, 1) for phase in (.12, .89))


def freeze(path):
    pending = {(arm, f, seed, step) for arm in ARMS for f in FORMS for seed in SEEDS for step in range(STEPS)}
    best = {}
    with path.open() as file:
        for r in csv.DictReader(file):
            k = (r['arm'], r['forms'], int(r['seed']))
            pending.remove((*k, int(r['step'])))
            if int(r['draws']) != N:
                raise ValueError('wrong batch size')
            if r['loss'] and (k not in best or float(r['loss']) < float(best[k]['loss'])):
                best[k] = dict(r, channels=len(r['forms']))
    if pending:
        raise ValueError(f'{len(pending)} missing batches')
    return list(best.values())


def electrical(a, b, c, delay):
    # Replace only the external input column. One amp injected into the output
    # capacitor, then one volt in series with the bridge, with the loop closed.
    obs = c.copy()
    obs[:, -1] = 0.
    inj = np.zeros(len(a))
    inj[1] = a[1, 0]
    probe = Amplifier(a, np.column_stack((b, inj)), obs[:, :-2], obs[:, -2:], delay)
    idle = probe.at_idle(target_frequency_hz=CENTER, options=OPTIONS)
    z = abs(idle.response(FREQ))
    noise = Amplifier(a, np.column_stack((b, b)), obs[:, :-2], obs[:, -2:], delay)
    db = -20*np.log10(abs(replace(idle, amp=noise).response(FREQ)))
    return {'idle': idle.branches[0].refined_frequency_hz.item(), 'mohm': 1e3*max(z),
            'mohm_1k': 1e3*z[FREQ == 1000].item(), 'reject_db': min(db)}


def fitted(ns):
    # Preserve the fit at nominal; remove the active complex pair and the
    # corresponding zeros on bypass. Keep the dormant nominal states running.
    a, b, nominal, safe, delay = plant_matrices(NCORE, NCORE, 'base')
    zero, pole = NCORE[6:8]
    a[2, 1], a[2, 2] = 2*np.pi*1e3*pole, -2*np.pi*1e3*pole
    safe[1:3] = pole/zero, 1-pole/zero
    amp = amplifier(a, b, nominal, delay)
    p = min(amp.solve(0.).points, key=lambda p: abs(p.frequency_hz-CENTER))
    if not p.stable or p.state.bridge != -1:
        raise ArithmeticError('fitted idle')
    ticks = round(delay*1e9/ns)
    dt = delay/ticks
    step = expm(np.pad(np.column_stack((a, b)), ((0, 1), (0, 0)))*dt)[:-1]
    maps = np.stack([np.pad(step, ((0, 0), (0, 1)))]*2)
    plant = maps, p.state.x, ticks, dt*1e6
    c = np.zeros((2, len(a)+2))
    c[0, :-2], c[1, 1] = nominal, 1.
    return plant, np.stack((nominal, safe)), electrical(a, b, c, delay)


def switching(plant, channels, readouts, policy, dead):
    # Common ideal-control comparison: no op-amp projection in either model.
    cases = [(p[0], p[1], 4., 1., stimulus(plant, *p)) for p in STEPS_ZERO]
    row = {}
    for key, detector in (('off', OFF), ('common', COMMON), ('own', policy)):
        if detector is None:
            row[key] = None
            continue
        _, _, ok = evaluate(cases, detector, (1e6, 1e6, DEVICE[2]), channels=channels,
                            comparator=-1, dead_us=dead, readouts=readouts)
        row[key] = int(ok.sum())
    # Illustrative half bridge: ±50 V, 30 nC at 10 V, 5 uJ hard Coss loss,
    # 10 ns hard overlap, 0.9 V body diode. Current states use a unit rail.
    loss = np.zeros(4)
    dt = plant[-1]
    signal = np.zeros(round(400/dt))
    v = simulate(*plant, signal, 0., 0., OFF, 1e6, 1e6, DEVICE[2], channels, -1, dead, readouts, loss)
    transitions, hard, current, diode = loss
    energy_uj = .3*transitions+5*hard+.5*100*50*.01*current+.9*50*diode
    row.update(gate_khz=transitions*500/(len(signal)*dt), idle_w=energy_uj/(len(signal)*dt),
               gap_us=v[-2], dead_ns=np.ceil(dead/dt-1e-12)*dt*1e3)
    return row


def compare(r):
    rows = []
    for ns in (2.5, 1.25):
        if r is None:
            plant, readouts, info = fitted(ns)
            n, policy = 0, None
            label = {'arm': 'fit', 'forms': 'Ncore', 'seed': 0}
        else:
            f, arch = r['forms'], r['arch']
            x = np.fromstring(r['coordinates'], sep=' ')
            trim = float(r['trim'])
            n, policy = len(f), np.fromstring(r['policy'], sep=' ')
            plant = system(f, arch, x, NOMINAL, trim, ns)
            a, b, c = matrices(f, arch, x[None], NOMINAL, False, trim)
            readouts, info = None, electrical(a[0], b[0, :, 0], c, delays(x))
            label = {k: r[k] for k in ('arm', 'forms', 'seed')}
        for dead in (0., DEAD_US):
            rows.append({**label, **info, 'ns': ns, **switching(plant, n, readouts, policy, dead)})
    return rows


def check(task):
    _, corner = task
    row, = audit(task, dead_us=DEAD_US, target=CENTER)
    if corner.scale == 1 and not corner.lot:
        row['qualified'] &= int(row['normal_hz'] is not None and in_band(np.array([row['normal_hz']])))
    return [row]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    picks = freeze(args.source)
    print(len(picks), 'in-band finalists', flush=True)
    fit = direct_input(NCORE).at_idle(target_frequency_hz=CENTER, options=replace(OPTIONS, harmonics=1500))
    print('Fitted bridge', audio(fit), flush=True)
    run(check, ((r, c) for r in picks for c in CORNERS), args.source.with_stem('challenge-check'), 14)
    run(compare, [None, *picks], args.source.with_stem('challenge-power'), 14)
    run(partial(measure, target=CENTER), ((r, NOMINAL) for r in picks), args.source.with_stem('challenge-audio'), 14)
