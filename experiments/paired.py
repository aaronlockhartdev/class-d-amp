"""Detector-free performance/recovery co-design on the two light-RC families."""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np

from socd.sim import Amplifier

from .active_rc import GBW, compile_rc, components
from .carrier import BANDS, SCALES, circuit, expand, scores
from .carrier_check import finalists
from .directed_growth import clip_state
from .generation import evaluate, run
from .parsimony import SCAN

BAND = BANDS[1000]
TARGET = sum(BAND)/2
ARCH = ('nested', 'switch', 'same', 'independent')


def seed(r):
    return np.r_[np.fromstring(r['coordinates'], sep=' '), (float(r['delay'])*1e9-53)/89, .6, .3]


def delays(x):
    return (53+89*x[..., -3])*1e-9


def build(forms, arch, x, load, recovery, trim=1., *, mask=None):
    # In both configurations the physical states and their order are identical.
    if arch not in ARCH or forms not in ('LFF', 'LFLL'):
        raise ValueError('unknown pair')
    a, b, c = circuit(forms, 'light', x[:, :-3], load, trim)
    if arch == 'independent':
        aux = np.column_stack((x[:, :2], x[:, -2:], x[:, 4]))
        aa, bb, _ = compile_rc('L', aux, load)
        a, b, c = expand(a, b, c, 2)
        a[:, -2:, 1] = aa[:, 2:, 1]*trim
        a[:, -2:, -2:] = aa[:, 2:, 2:]
        b[:, -2:] = bb[:, 2:]
    if not recovery:
        return a, b, c
    if arch in ('switch', 'same'):
        # Switch first Rf, then parallel every later Rf with an equal resistor.
        # Do not rescale capacitors or change any stored voltage at handoff.
        _, _, stages = components(forms, x[:, :-5])
        for j, (form, (rf, rg, cap, _)) in enumerate(zip(forms, stages, strict=True)):
            if mask is not None and not mask & (1 << j):
                continue
            k = 2+2*j
            if j == 0:
                rf = rf*10**(1.5*x[:, -2]-1.)
            else:
                rf = 1/(1/rf+10**(-1.7-2*x[:, -1]))
            if form == 'F':
                a[:, k+1, k+1] = -(1/rf+1/rg)/cap
            else:
                share = rf/(rf+rg)
                a[:, k, k] = -2*np.pi*GBW*(1-share+1e-5)
                a[:, k, k+1] = b[:, k, 1] = -2*np.pi*GBW*share
                a[:, k+1, k] = 1/(cap*(rf+rg))
                a[:, k+1, k+1] = b[:, k+1, 1] = -a[:, k+1, k]
    if arch != 'same':
        c[:, 0, :-2] = 0.
        c[:, 0, -4 if arch == 'independent' else 2] = 1.
    return a, b, c


def amp(forms, arch, x, load, recovery, trim=1., scale=1., *, mask=None):
    a, b, c = build(forms, arch, x[None], load, recovery, trim, mask=mask)
    return Amplifier(a[0], b[0], c[0, :, :-2], c[0, :, -2:], delays(x)*scale)


def screen(forms, arch, x):
    def system(load, keep):
        a, b, c = build(forms, arch, x[keep], load, True)
        return a, b[:, :, 0], c[:, :, :-2]

    rho = np.zeros(len(x))
    for scale in SCALES:
        _, _, worst, ok, _ = evaluate(system, 0, x[:, 0], np.where(rho < 1, delays(x)*scale, np.nan), BAND)
        rho = np.where(ok, np.maximum(worst, rho), np.inf)
    return rho


def handoff(f, arch, x):
    base = amp(f, arch, x, 4., False).at_idle(target_frequency_hz=TARGET, options=SCAN)
    trim = abs(base.response(1e3))
    if not .95 <= trim <= .9999:
        raise ArithmeticError('trim')
    times, peaks = [], []
    for load in (4., np.inf):
        normal = amp(f, arch, x, load, False, trim)
        safe = amp(f, arch, x, load, True, trim)
        idle = normal.at_idle(target_frequency_hz=TARGET, options=SCAN)
        state, rail = clip_state(normal, idle, safe, 1.5, 160e-6)
        if not rail:
            raise ArithmeticError('rail')
        peaks.append(max(abs(state.x[2:2+2*len(f):2])))
        for us in (40, 80, 120, 160):
            part = safe.transient(us*1e-6, initial=state, input_voltage=0.)
            if part.status:
                continue
            result = normal.recovery(idle.branches[0], [0.], duration=(300-us)*1e-6,
                                     initial=part.final_state, rtol=.001)
            if not result.status[0] and np.isfinite(result.confirmation_s[0]):
                times.append(us+result.confirmation_s[0]*1e6)
                break
        else:
            raise ArithmeticError('handoff')
    return trim, max(times), max(peaks)


def population(r, arch, path, rng):
    base = seed(r)
    x = rng.random((96, len(base)))
    # Draw the power filter, delay and a lead core first. Grow the remaining
    # correction stages from scratch or cross with the full-loop parent.
    x[:, 2:4] = [.42, .12]+x[:, 2:4]*[.25, .36]
    if path == 'down':
        x[:, :-2] = base[:-2]
        x[12:, :-2] += rng.normal(0., .055, x[12:, :-2].shape)
        x[0] = base
    else:
        x[:, 5:-5] = .12+.68*x[:, 5:-5]
        if path == 'cross':
            x[:, 5:-5] = base[5:-5]
    return 1-abs(x % 2-1)


def search(task):
    r, arch, path, key = task
    f = r['forms']
    rng = np.random.default_rng(key)
    x = population(r, arch, path, rng)
    rows, parents, losses = [], [], []
    for step in range(21):
        if step:
            # Preserve the inherited core in one child; allow joint changes in the rest.
            x = np.array([parents[i] for i in rng.integers(len(parents), size=12)])
            shift = rng.normal(size=x.shape)*rng.choice([.009, .025, .06], size=(len(x), 1))
            shift[:, -2:] *= 3
            shift[0, :5] = shift[0, -5:-2] = 0.
            x = 1-abs((x+shift) % 2-1)
        rho = screen(f, arch, x)
        valid = rho < 1
        row = {'forms': f, 'arch': arch, 'path': path, 'seed': key, 'step': step, 'draws': len(x),
               'recovery': valid.sum(), 'nominal': 0, 'tried': 0, 'paired': 0, 'score': None, 'thd': None,
               'imd': None, 'trim': None, 'us': None, 'peak': None, 'rho': None, 'coordinates': None}
        rows.append(row)
        if valid.any():
            u = x[valid]
            (cost, thd, imd), _ = scores(f, 'light', u[:, :-3], delays(u), BAND, f == 'LFLL', multimode=True)
            row['nominal'] = (cost < 0).sum()
            for i in np.argsort(cost)[:8 if not step else 2]:
                if cost[i] >= 0:
                    break
                row['tried'] += 1
                try:
                    trim, us, peak = handoff(f, arch, u[i])
                except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                    continue
                row['paired'] += 1
                # One dB per 100 us of confirmation, one per decade of excursion.
                loss = cost[i]+us/100+np.log10(max(1., peak))
                parents.append(u[i])
                losses.append(loss)
                if row['score'] is None or loss < row['score']:
                    row.update(score=loss, thd=thd[i], imd=imd[i], trim=trim, us=us, peak=peak,
                               rho=rho[valid][i], coordinates=' '.join(map(str, u[i])))
        if not parents:
            break
        keep = np.argsort(losses)[:5]
        parents = [parents[j] for j in keep]
        losses = [losses[j] for j in keep]
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, default=Path('runs/paired.csv'))
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    starts = [r for r, label, scale in finalists(args.source) if scale == 1 and label.endswith('light-1000')]
    tasks = ((r, arch, path, key) for key in (8111, 8112) for path in ('down', 'up', 'cross')
             for r in starts for arch in ARCH)
    run(search, tasks, args.out, 14)
