"""Fixed-wiring perturbations, not search proposals or alternative finalists."""
import multiprocessing

import numpy as np

from .challenge import BAND, CENTER, frequencies, in_band
from .generation import modes, run, screen
from .graph import screen_metrics
from .islands import Trial
from .loaded import ARCH
from .loaded_diagnosis import OUT, circuit, history, recent
from .paired import delays
from .parts import bounds
from .parts_plant import links
from .study_plant import Corner


def carriers(r):
    rows = []
    for safe in (False, True):
        for load in (4., 8., np.inf):
            (a, b, c), _, delay = circuit(r, Corner(load), safe)
            p, w, basis = modes((a, b[:, :, 0], c[None, :, :-2]))
            v = screen(p, w, basis, np.array([delay]), BAND, CENTER, 211e-9)[0]
            rows.append({'seed': r['seed'], 'arm': r['arm'], 'safe': int(safe), 'load': load, 'idle_hz': v[4],
                         'radius': v[3], 'ok': int(v[3] < 1 and (not safe or not (v[2] or v[5])))})
    return rows


def perturb(x):
    yield 'base', 0, x
    a = links(x)
    lo, hi = bounds(a)
    for sign in (-1, 1):
        factor = 1+sign*.01
        for i in np.flatnonzero(a[:, 2]):
            y = x.copy()
            links(y)[i, 3] += np.log10(factor)
            if lo[i] <= links(y)[i, 3] <= hi[i]:
                yield f'slot{i}', sign, y
        for label, exponent in [('L', .5), ('C', -.5)]:
            y = x.copy()
            y[0] = ((29+14*x[0])/np.sqrt(factor)-29)/14
            y[1] = ((2.5+5*x[1])*factor**exponent-2.5)/5
            if np.all((y[:2] >= 0) & (y[:2] <= 1)):
                yield label, sign, y
        y = x.copy()
        y[-3] = (delays(x)*factor*1e9-53)/89
        if 0 <= y[-3] <= 147/89:
            yield 'delay', sign, y


def landscape(r):
    f = r['forms']
    steps = list(perturb(np.fromstring(r['coordinates'], sep=' ')))
    x = np.stack([z for _, _, z in steps])
    m = screen_metrics(f, ARCH, x, r['seed'], 'diagnosis')
    t = Trial()
    t.refine(f, ARCH, x, np.arange(len(x)), m)
    hz = frequencies(f, ARCH, x, False)
    paired = (hz.min(axis=1) > 0) & (frequencies(f, ARCH, x, True).min(axis=1) > 0)
    robust = paired.copy()
    for scale in (.95, 1.05):
        for safe in (False, True):
            robust &= frequencies(f, ARCH, x, safe, scale).min(axis=1) > 0
    rows = []
    for i, (label, sign, _) in enumerate(steps):
        rows.append({'seed': r['seed'], 'arm': r['arm'], 'part': label, 'pct': sign, 'score': m[i, 0],
                     'disagreement': int(i in t.disagree), 'mohm': m[i, 4], 'reject_db': m[i, 5],
                     'hz': hz[i, 0], 'paired': int(paired[i]), 'robust': int(robust[i]), 'band': int(in_band(hz[i]))})
    return rows


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    run(carriers, history(), OUT.with_stem('diagnosis-carriers'), 4)
    run(landscape, recent(), OUT.with_stem('diagnosis-local'), 8)
