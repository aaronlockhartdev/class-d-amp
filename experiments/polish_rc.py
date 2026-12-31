"""Independent delay adjustment and one fixed feedback trim, after paired refinement."""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np
from cma import CMAEvolutionStrategy

from .active_check import winners
from .active_rc import amplifier, screen
from .directed_growth import release
from .generation import run
from .parsimony import SCAN, estimate


def polish(task):
    source, profile, guard = task
    scales = (1., .95, 1.05) if guard else (1.,)
    f = source['forms']
    x = np.fromstring(source['coordinates'], sep=' ')
    shunt = bool(int(source['shunt']))
    keep = [0, 1]+[2+3*i+j for i in range(len(f)) for j in (0, 1)]
    center = np.r_[x[keep], (float(source['delay'])*1e9-53)/89]
    es = CMAEvolutionStrategy(center, .014, {'popsize': 12, 'seed': 3350+len(f), 'verbose': -9})
    loads = (4.,) if profile == 'nominal' else (4., 8.)
    best, rows = 90., []
    for step in range(64):
        raw = es.ask()
        trial = 1-abs(np.asarray(raw) % 2-1)
        if not step:
            trial[0] = center
            raw[0] = center.copy()
        u = np.tile(x, (len(trial), 1))
        u[:, keep] = trial[:, :-1]
        delay = (53+89*trial[:, -1])*1e-9
        _, rho, ok, hz = screen(f, u, shunt, delay)
        for scale in scales[1:]:
            ok &= screen(f, u, shunt, delay*scale)[2]
        ids = np.flatnonzero(ok)
        scores = np.full(len(u), 100.)
        if len(ids):
            thd, imd = np.maximum.reduce([estimate(f, u[ids], delay[ids]*scale, load, standard=profile != 'rated')
                                           for load in loads for scale in scales])
            cost = thd+.25*np.maximum(imd+5-thd, 0.) if profile == 'rated' else np.maximum(thd, imd+5)
            scores[ids] = np.where(np.isfinite(cost), cost, 90.)
        es.tell(raw, scores.tolist())
        row = {'seed': 3350+len(f), 'arm': profile, 'step': step, 'forms': f, 'shunt': int(shunt),
               'clean': len(ids), 'score': None, 'thd': None, 'imd': None, 'us': None, 'trim': None,
               'delay': None, 'hz': None, 'rho': None, 'coordinates': None}
        rows.append(row)
        i = scores.argmin()
        if scores[i] >= best:
            continue
        try:
            # One factory adjustment from nominal small-signal gain. Never
            # recalibrate the divider for a different tone, level or load.
            untrimmed = amplifier(f, u[i], delay[i], 4., trim=1.).at_idle(options=SCAN)
            trim = abs(untrimmed.response(1e3))
            if not .95 <= trim <= .9999:
                continue
            amp = amplifier(f, u[i], delay[i], 4., trim=trim)
            idle = amp.at_idle(options=SCAN)
            protected = amplifier(f, u[i], delay[i], 4., True, trim=trim) if shunt else amp
            us, rail = release(amp, idle, protected, 1.35, 80e-6)
            if not rail or not np.isfinite(us):
                continue
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            continue
        best = scores[i]
        k = np.searchsorted(ids, i)
        row.update(score=best, thd=thd[k], imd=imd[k], us=us, trim=trim, delay=delay[i],
                   hz=hz[i], rho=rho[i], coordinates=' '.join(map(str, u[i])))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=14)
    parser.add_argument('--folder', type=Path, default=Path('runs'))
    parser.add_argument('--guard', action='store_true')
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    starts = winners(args.folder/'refine-rc.csv')
    tasks = [(r, p, args.guard) for r, key in starts
             for p in (('nominal', 'standard') if key.startswith('0.5-') else ('rated',))
             if not args.guard or (p, len(r['forms'])) in (('standard', 4), ('rated', 3))]
    name = 'guard-rc.csv' if args.guard else 'polish-rc.csv'
    run(polish, tasks, args.folder/name, args.workers)
