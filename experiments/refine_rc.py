"""Paired refinement of independently discovered active circuits, on both loads."""
import argparse
import multiprocessing
from itertools import product
from pathlib import Path

import numpy as np

from .active_check import winners
from .active_rc import amplifier, screen, signature
from .directed_growth import release
from .generation import run
from .parsimony import SCAN, estimate

SIZE = 16
GENERATIONS = 40


def sensitive_scale(forms, x, keep):
    # Normalize diffusion by the local change in the complex feedback signature.
    probes = x + 1e-5*np.eye(len(x))[keep]
    slope = np.linalg.norm((signature(forms, probes)/signature(forms, x[None])-1)/1e-5, axis=1)
    return np.clip(np.median(slope)/np.maximum(slope, .01), .2, 3.)


def propose(rng, method, pop, loss, scale, progress):
    if method == 'de':
        # DE/rand/1/bin with forced crossover and distinct donor indices.
        donors = np.array([rng.choice(np.delete(np.arange(SIZE), i), 3, replace=False) for i in range(SIZE)])
        a, b, c = pop[donors.T]
        cross = rng.random(pop.shape) < .7
        cross[np.arange(SIZE), rng.integers(pop.shape[1], size=SIZE)] = True
        new = np.where(cross, a+.6*(b-c), pop)
    else:
        # A training-free denoising step, not a learned graph model.
        width = .1*.025**progress
        noisy = pop + width*scale*rng.normal(size=pop.shape)
        delta = (noisy[:, None]-pop)/(width*scale)
        weights = -.5*np.mean(delta**2, axis=-1)-.7*np.argsort(np.argsort(loss))
        weights = np.exp(weights-weights.max(axis=1, keepdims=True))
        center = np.einsum('ij,jk->ik', weights, pop)/weights.sum(axis=1, keepdims=True)
        new = center+width*scale*rng.normal(size=pop.shape)
    return 1-abs(new % 2-1)


def refine(task):
    source, seed, method, peak, extra = task
    forms = source['forms']+extra
    shunt = bool(int(source['shunt']))
    base = np.fromstring(source['coordinates'], sep=' ')
    if extra:
        base = np.r_[base, .05, .9, .5]
    keep = [0, 1]
    for i, form in enumerate(forms):
        start = 2+3*i
        keep.extend(range(start, start+{'B': 3, 'R': 1}.get(form, 2)))
    rng = np.random.default_rng(seed)
    pop = 1-abs((base[keep]+.045*rng.normal(size=(SIZE, len(keep)))) % 2-1)
    pop[0] = base[keep]
    scale = sensitive_scale(forms, base, keep)
    if method == 'cma':
        from cma import CMAEvolutionStrategy
        es = CMAEvolutionStrategy(base[keep], .045, {'popsize': SIZE, 'seed': seed, 'verbose': -9})
    best, rows = 90., []
    loss = np.full(SIZE, np.inf)
    for step in range(GENERATIONS):
        if not step:
            trial = pop.copy()
        elif method == 'cma':
            raw = np.asarray(es.ask())
            trial = 1-abs(raw % 2-1)
        else:
            trial = propose(rng, method, pop, loss, scale, step/(GENERATIONS-1))
        u = np.tile(base, (SIZE, 1))
        u[:, keep] = trial
        d, rho, ok, hz = screen(forms, u, shunt)
        ids = np.flatnonzero(ok)
        scores = np.full(SIZE, 100.)
        row = {'seed': seed, 'arm': f'{forms}-{method}-{peak}', 'step': step, 'forms': forms,
               'shunt': int(shunt), 'clean': len(ids), 'estimated': 0, 'thd': None, 'imd': None,
               'score': None, 'us': None, 'rail': None, 'delay': None, 'hz': None, 'rho': None,
               'coordinates': None}
        rows.append(row)
        if len(ids):
            thd, imd = np.maximum.reduce([estimate(forms, u[ids], d[ids], load, peak)
                                           for load in (4., 8.)])
            valid = np.isfinite(thd+imd)
            row['estimated'] = valid.sum()
            scores[ids] = np.where(valid, thd+.25*np.maximum(imd+5-thd, 0.), 90.)
        if method == 'cma' and step:
            es.tell(raw.tolist(), scores.tolist())
        accept = scores < loss
        pop[accept], loss[accept] = trial[accept], scores[accept]
        if step and method == 'diffuse':
            order = np.argsort(loss)
            pop, loss = pop[order], loss[order]
        i = scores.argmin()
        if scores[i] >= best:
            continue
        amp = amplifier(forms, u[i], d[i], 4.)
        try:
            idle = amp.at_idle(target_frequency_hz=hz[i], options=SCAN)
            protected = amplifier(forms, u[i], d[i], 4., True) if shunt else amp
            us, rail = release(amp, idle, protected, 1.35, 80e-6)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            continue
        if not rail or not np.isfinite(us):
            continue
        best = scores[i]
        k = np.searchsorted(ids, i)
        row.update(thd=thd[k], imd=imd[k], score=best, us=us, rail=int(rail), delay=d[i],
                   hz=hz[i], rho=rho[i], coordinates=' '.join(map(str, u[i])))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=14)
    parser.add_argument('--folder', type=Path, default=Path('runs'))
    args = parser.parse_args()
    starts = [r for r, key in winners(args.folder/'parsimony.csv') if key.startswith('channels')]
    multiprocessing.set_start_method('spawn')
    tasks = product(starts, (2501, 2502), ('de', 'cma', 'diffuse'), (.5, .84), ('', 'H'))
    run(refine, tasks, args.folder/'refine-rc.csv', args.workers)
