"""Matched delay-robust searches. Vary only the permitted idle window or RC connections."""
import argparse
import multiprocessing
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from cma import CMAEvolutionStrategy

from socd.sim import Amplifier, Loop

from .active_check import winners
from .active_rc import GBW, compile_rc, components
from .directed_growth import release
from .generation import evaluate, run
from .parsimony import SCAN, estimate_loop

SCALES = (1., .95, 1.05)
BANDS = {650: (400e3, 650e3), 800: (300e3, 800e3), 1000: (300e3, 1e6)}
SEEDS = (7201, 7202)


def circuit(forms, kind, u, load, trim=1.):
    # Fixed divider is included even in the untrimmed estimate.
    n = 2+3*len(forms)
    a, b, c = compile_rc(forms, u[:, :n], load)
    ind, cap, _ = components(forms, u[:, :n])
    a[:, 1, 1] -= 1/(1e4*cap)
    a[:, 2, 1] *= trim
    c = np.broadcast_to(c, (len(u), *c.shape)).copy()
    extra = u[:, n:]
    if kind == 'sense':
        # A real capacitor-return shunt. State 1 is the capacitor voltage,
        # not the terminal voltage; include shunt drop in KCL and observation.
        rs = 10**(-3+3*extra[:, 0])
        g = 1/load+1e-4
        di = rs/(1+rs*g)
        dv = -g*di
        for j, change in enumerate((di, dv)):
            a[:, 0, j] -= change/ind
            a[:, 1, j] -= g*change/cap
            a[:, 2, j] += 2*np.pi*GBW*trim*change
            c[:, 1, j] += change
    elif kind == 'bridge':
        # Buffered comparator input: one RC low-pass on the bridge.
        pole = 2*np.pi*10**(4+2*extra[:, 0])
        tap = 10**(-5+4*extra[:, 1])
        a, b, c = expand(a, b, c, 1)
        a[:, -1, -1] = -pole
        b[:, -1, 0] = pole
        c[:, 0, -3] = tap
        c[:, 0, -1] -= tap
    elif kind in ('quad', 'damped'):
        # Two inverting leaky integrators with feedback from the second
        # output to the first plus input. Sum both outputs at the comparator.
        a, b, c = expand(a, b, c, 4)
        eta = 10**(-3+3*extra[:, 2])
        for j in range(2):
            k = a.shape[1]-4+2*j
            pole = 2*np.pi*10**(3+2*extra[:, j])
            a[:, k, k] = -2*np.pi*GBW*(1+1e-5)
            a[:, k, k+1] = -2*np.pi*GBW
            b[:, k, 1] = 2*np.pi*GBW
            if not j:
                a[:, k, k+2] = 2*np.pi*GBW*eta
                b[:, k, 1] *= 1-eta
            # Rf = 20 kohm, Rin = 4 kohm; x = minus - output.
            a[:, k+1, k-2] = 5*pole
            a[:, k+1, k] = -5*pole
            a[:, k+1, k+1] = -6*pole
            tap = (-1 if not j else 1)*10**(-4+5*extra[:, 3+j])
            c[:, 0, k] = tap
            c[:, 0, -1] -= tap
    elif kind not in ('base', 'zobel', 'light', 'trap'):
        raise ValueError(kind)
    if kind in ('damped', 'zobel', 'light'):
        # Series R-C damping leg across the terminal, including its stored voltage.
        if kind == 'light':
            resistance, cz, _ = limited(extra, False)
        else:
            resistance = 10**(1.6*extra[:, -2])
            cz = 10**(-7+1.7*extra[:, -1])
        a, b, c = expand(a, b, c, 1)
        a[:, 1, 1] -= 1/(resistance*cap)
        a[:, 1, -1] = 1/(resistance*cap)
        a[:, -1, 1] = 1/(resistance*cz)
        a[:, -1, -1] = -1/(resistance*cz)
    elif kind == 'trap':
        resistance, cz, lz = limited(extra, True)
        a, b, c = expand(a, b, c, 2)
        # Series damper current and capacitor voltage.
        a[:, 1, -2] = -1/cap
        a[:, -2, 1] = 1/lz
        a[:, -2, -2] = -resistance/lz
        a[:, -2, -1] = -1/lz
        a[:, -1, -2] = 1/cz
    return a, b, c


def limited(extra, resonant):
    """Cap damper dissipation at 10% of a parallel 4 ohm load through 20 kHz."""
    r = 10**(1.1*extra[:, 0])
    freq = (27+28*extra[:, 2])*1e3 if resonant else np.inf
    # At 20 kHz require 4R/(R²+X²) <= 0.1. Below resonance |X| falls with f.
    cap = (.2+.8*extra[:, 1])*(1-(20e3/freq)**2)/(2*np.pi*20e3*np.sqrt(40*r-r*r))
    return r, cap, 1/((2*np.pi*freq)**2*cap)


def expand(a, b, c, count):
    return (np.pad(a, ((0, 0), (0, count), (0, count))),
            np.pad(b, ((0, 0), (0, count), (0, 0))),
            np.concatenate([c[:, :, :-2], np.zeros((len(c), 2, count)), c[:, :, -2:]], axis=2))


def model(forms, kind, x, delay, load, trim=1., bridge=False):
    a, b, c = circuit(forms, kind, x[None], load, trim)
    obs = c[0].copy()
    if bridge:
        obs[1] = 0
        obs[1, -2] = 1
    return Amplifier(a[0], b[0], obs[:, :-2], obs[:, -2:], delay)


def scores(forms, kind, u, delay, band, standard, *, multimode=False):
    def build(load, keep):
        a, b, c = circuit(forms, kind, u[keep], load)
        return a, b[:, :, 0], c[:, :, :-2]

    valid = np.ones(len(u), bool)
    for scale in SCALES:
        _, _, _, ok, _ = evaluate(build, 0, u[:, 0], np.where(valid, scale*delay, np.nan), band,
                                   multimode=multimode)
        valid &= ok
    ids = np.flatnonzero(valid)
    result = np.full((3, len(u)), 100.)
    if len(ids):
        estimates = []
        for load in (4., 8.):
            a, b, c = build(load, ids)
            for scale in SCALES:
                loop = Loop(a, b, c[:, 0], delay=delay[ids]*scale)
                opts = replace(SCAN, harmonics=512) if kind in ('bridge', 'sense') else SCAN
                target = sum(band)/2 if multimode else 550e3
                estimates.append(estimate_loop(loop, standard=standard, options=opts, target=target))
        thd, imd = np.maximum.reduce(estimates)
        cost = np.maximum(thd, imd+5) if standard else thd+.25*np.maximum(imd+5-thd, 0.)
        result[:, ids] = np.where(np.isfinite(cost), [cost, thd, imd], 90.)
    return result, len(ids)


def start(r, kind):
    x = np.fromstring(r['coordinates'], sep=' ')
    idx = [i for i in range(len(x)) if i < 2 or i % 3 != 1]
    init = {'base': [], 'sense': [.18], 'bridge': [.55, .35], 'quad': [.55, .52, .95, .11, .16],
            'damped': [.58, .75, .70, .69, .37, .35, .56], 'zobel': [.35, .56],
            'light': [.48, .80], 'trap': [.48, .80, .35]}
    idx.extend(range(len(x), len(x)+len(init[kind])))
    x = np.r_[x, init[kind]]
    return x, idx, np.r_[x[idx], (float(r['delay'])*1e9-53)/89]


def search(task):
    r, kind, ceiling, seed, steps, multimode = task
    target = sum(BANDS[ceiling])/2 if multimode else None
    f, profile = r['forms'], r['arm']
    x, idx, center = start(r, kind)
    es = CMAEvolutionStrategy(center, .026, {'popsize': 12, 'seed': seed, 'verbose': -9})
    rows, best = [], 90.
    for step in range(steps):
        raw = es.ask()
        if not step:
            raw[0] = center.copy()
        trial = 1-abs(np.asarray(raw) % 2-1)
        u = np.tile(x, (len(trial), 1))
        u[:, idx] = trial[:, :-1]
        delay = (53+89*trial[:, -1])*1e-9
        (loss, thd, imd), clean = scores(f, kind, u, delay, BANDS[ceiling], profile == 'standard',
                                        multimode=multimode)
        es.tell(raw, loss.tolist())
        row = {'seed': seed, 'arm': f'{profile}-{kind}-{ceiling}', 'forms': f, 'step': step, 'clean': clean,
               'score': None, 'thd': None, 'imd': None, 'us': None, 'hz': None, 'trim': None,
               'delay': None, 'coordinates': None}
        rows.append(row)
        i = loss.argmin()
        if loss[i] >= best:
            continue
        try:
            idle = model(f, kind, u[i], delay[i], 4.).at_idle(target_frequency_hz=target, options=SCAN)
            trim = abs(idle.response(1e3))
            if not .95 <= trim <= .9999:
                continue
            amp = model(f, kind, u[i], delay[i], 4., trim)
            idle = amp.at_idle(target_frequency_hz=target, options=SCAN)
            us = None
            if not multimode:
                us, rail = release(amp, idle, amp, 1.35, 80e-6)
                if not rail or not np.isfinite(us):
                    continue
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            continue
        best = loss[i]
        row.update(score=best, thd=thd[i], imd=imd[i], us=us, trim=trim, delay=delay[i],
                   hz=idle.branches[0].refined_frequency_hz.item(), coordinates=' '.join(map(str, u[i])))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('runs'))
    parser.add_argument('--kinds', nargs='+', default=['base'])
    parser.add_argument('--bands', nargs='+', type=int, default=list(BANDS))
    parser.add_argument('--steps', type=int, default=80)
    parser.add_argument('--multimode', action='store_true')
    parser.add_argument('--out')
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    starts = [r for r, _ in winners(args.folder/'guard-rc.csv')]
    tasks = product(starts, args.kinds, args.bands, SEEDS, [args.steps], [args.multimode])
    if not args.out:
        args.out = 'multimode' if args.multimode else 'carrier'
    run(search, tasks, args.folder/f'{args.out}.csv', 12)
