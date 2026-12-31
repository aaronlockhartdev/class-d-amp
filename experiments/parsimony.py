"""Matched-budget component growth, soft and hard pruning, and simplification."""
import argparse
import multiprocessing
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from socd.sim import Loop, SolverOptions

from .active_rc import amplifier, compile_rc, predict, screen
from .directed_growth import release
from .generation import run

BATCH = 32
STEPS = 84
SEEDS = range(2110, 2120)
SCAN = SolverOptions(frequency_range_hz=(5e3, 1.5e6), harmonics=128, frequency_points=120)
STARTS = ('L', 'LF', 'LFF', 'LBF', 'LLF', 'LLFF', 'LFBF', 'LBFBF')


@dataclass
class Pick:
    step: int
    forms: str
    shunt: bool
    x: np.ndarray
    score: float
    response: np.ndarray
    hz: float
    rho: float
    recovery: float

    @property
    def cost(self):
        n = len(self.forms)
        lag = self.forms.count('F')+self.forms.count('B')
        return n, 2*n+self.forms.count('B'), n-self.forms.count('R'), self.shunt*lag


def dominates(a, b):
    # Approximate, sampled electrical similarity. Compare actual component counts.
    if not (a.cost != b.cost and all(i <= j for i, j in zip(a.cost, b.cost, strict=True))
            and a.score <= b.score+1 and a.recovery <= b.recovery+30
            and abs(a.hz-b.hz) <= 30e3 and abs(a.rho-b.rho) <= .2):
        return False
    ratio = a.response/b.response
    return np.all(abs(20*np.log10(abs(ratio))) <= 3) and np.all(abs(np.angle(ratio, deg=True)) <= 15)


def select(pool, arm):
    ordered = sorted(pool, key=lambda p: p.score)
    dominated = {b.step for b in ordered if any(dominates(a, b) for a in ordered)}
    simple = [p for p in ordered if p.step not in dominated]
    if arm == 'A':
        return ordered[:16], dominated
    if arm == 'B':
        return simple[:16], dominated
    # C retains a structural reserve; D/E split the same sixteen parent slots
    # between implementations and a behavior/structure exploration archive.
    chosen = simple[:12 if arm == 'C' else 8]
    used = {p.step for p in chosen}
    cells = set()
    for p in ordered:
        key = (p.forms, p.shunt)
        if arm != 'C':
            key += (round(np.log10(abs(p.response[2]))*4), round(p.hz/30e3))
        if key not in cells and p.step not in used and len(chosen) < 16:
            chosen.append(p)
            used.add(p.step)
        cells.add(key)
    chosen.extend([p for p in ordered if p.step not in used][:16-len(chosen)])
    return chosen, dominated


def edit(rng, parent, simplify):
    forms, x, shunt = parent.forms, parent.x, parent.shunt
    stages = list(x[2:].reshape(-1, 3))
    op = rng.random()
    if simplify and op < .2 and len(forms) > 1:
        i = rng.integers(1, len(forms))
        forms = forms[:i]+forms[i+1:]
        stages.pop(i)
    elif .2 <= op < .48 and len(forms) < 5:
        form = rng.choice(list('FFLR'))
        forms += form
        stages.append(rng.random(3))
    elif .48 <= op < .65 and len(forms) > 1:
        i = rng.integers(1, len(forms))
        form = rng.choice(list('FLR')+(['B'] if forms[i+1:i+2] == 'F' else []))
        forms = forms[:i]+form+forms[i+1:]
    elif .65 <= op < .78:
        shunt = not shunt
    forms = ''.join('F' if f == 'B' and forms[i+1:i+2] != 'F' else f for i, f in enumerate(forms))
    center = np.concatenate([x[:2], *stages])
    size = (BATCH, len(center))
    jitter = rng.normal(size=size)*np.geomspace(.006, .18, BATCH)[:, None]
    u = 1-abs((center+jitter) % 2-1)
    if len(forms) > len(parent.forms):
        u[:, -3:] = rng.random((BATCH, 3))
        u[:BATCH//2, -3] *= .3
    return forms, u, shunt and 'F' in forms


def estimate(forms, u, delay, load=4., peak=.84, standard=False):
    a, b, c = compile_rc(forms, u, load)
    return estimate_loop(Loop(a, b[:, :, 0], c[0, :-2], delay=delay), peak, standard)


def estimate_loop(loop, peak=.84, standard=False, options=SCAN, target=550e3):
    scan = loop.characterize((.08, .92), target_frequency_hz=target, mode='screen',
                             max_evaluations=150, options=options)
    tests = product((1e3, 6e3), (.25, .5)) if standard else ((1e3, peak), (6e3, .5), (6e3, peak))
    thd = np.maximum.reduce([scan.estimate_distortion(f, level, bandwidth_hz=22e3).thd_db
                             for f, level in tests])
    levels = (.15, .2) if standard else (.2,)
    imd = np.maximum.reduce([scan.estimate_imd((19e3, 20e3), (a, a), bandwidth_hz=22e3).imd_db
                             for a in levels])
    return thd, imd


def experiment(task):
    seed, arm = task
    pool, rows = [], []
    for step in range(STEPS):
        t = perf_counter()
        rng = np.random.default_rng([seed, step])
        parent = None
        if step < len(STARTS) or step % 8 == 0 or not pool:
            forms = STARTS[step] if step < len(STARTS) else rng.choice(STARTS).item()
            u = rng.random((BATCH, 2+3*len(forms)))
            shunt = 'F' in forms and rng.random() < .25
        else:
            parent = pool[0 if rng.random() < .35 else rng.integers(len(pool))]
            forms, u, shunt = edit(rng, parent, arm == 'E')
        d, rho, ok, hz = screen(forms, u, shunt)
        row = {'seed': seed, 'arm': arm, 'step': step, 'forms': forms, 'shunt': int(shunt),
               'parent': parent.step if parent else None, 'clean': ok.sum(), 'estimates': 0,
               'thd': None, 'imd': None, 'score': None, 'us': None, 'rail': None, 'delay': None,
               'hz': None, 'rho': None, 'coordinates': None, 'dominated': None, 'retained': None,
               'seconds': None}
        rows.append(row)
        try:
            valid = np.flatnonzero(ok)
            if not len(valid):
                continue
            proxy, response = predict(forms, u[valid], d[valid], hz[valid])
            rank = np.argsort(proxy)[:4]
            candidates = valid[rank]
            row['estimates'] = len(rank)
            thd, imd = estimate(forms, u[candidates], d[candidates])
            scores = thd+.25*np.maximum(imd+5-thd, 0.)
            if not np.isfinite(scores).any():
                continue
            k = np.nanargmin(scores)
            i = candidates[k]
            amp = amplifier(forms, u[i], d[i], 4.)
            idle = amp.at_idle(target_frequency_hz=hz[i], options=SCAN)
            protected = amplifier(forms, u[i], d[i], 4., True) if shunt else amp
            us, rail = release(amp, idle, protected, 1.35, 80e-6)
            recovery = us if np.isfinite(us) and rail else 350.
            score = scores[k]+.012*recovery
            pick = Pick(step, forms, shunt, u[i], score, response[rank[k]], hz[i], rho[i], recovery)
            pool, dominated = select(pool+[pick], arm)
            row.update(thd=thd[k], imd=imd[k], score=score, us=us, rail=int(rail), delay=d[i],
                       hz=hz[i], rho=rho[i], coordinates=' '.join(map(str, u[i])),
                       dominated=' '.join(map(str, sorted(dominated))),
                       retained=' '.join(str(p.step) for p in pool))
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            row['retained'] = 'error: '+str(exc)
        finally:
            row['seconds'] = round(perf_counter()-t, 6)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=14)
    parser.add_argument('--out', type=Path, default=Path('runs/parsimony.csv'))
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    run(experiment, product(SEEDS, 'ABCDE'), args.out, args.workers)
