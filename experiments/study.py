"""Fixed-budget physical controller + detector synthesis. Run study_check separately."""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np

from socd.sim import Loop

from .generation import evaluate, run
from .paired import BAND, TARGET, delays
from .paired_check import picks
from .parsimony import SCAN
from .priorities import breed, implementation_rank
from .study_plant import Corner, matrices, model, system, trials

ARMS = ('retrofit', 'retained', 'free')
SEEDS = range(8501, 8517)
FORMS = ('LF', 'LFF', 'LFLL', 'LFFLL', 'LFFLLL')
BATCHES = (82,)+(64,)*15
BASE = np.array([3., 1., .2, .04, 35.])
TRAIN = (
    (Corner(4.), (('step', 1.5, 160, 0., .18), ('clean', .84, 120, .84, .52))),
    (Corner(np.inf, scale=1.05), (('step', -1.2, 105, .5, .43), ('burst', 1.35, 210, .65, .02))),
    (Corner(4., 200e-6, .95, 9611), (('step', 1.8, 260, -.65, .76), ('two', .84, 125, .84, .61))),
)
ERRORS = (ArithmeticError, ValueError, np.linalg.LinAlgError)


def initial(forms, donors, rng, size):
    """Paired start: transfer matching sections, grow a new core, or cross them."""
    donor = donors['LFF' if len(forms) <= 3 or len(forms) >= 5 else 'LFLL']
    x = rng.random((size, 7+3*len(forms)))
    x[:, 2:4] = [.42, .12]+x[:, 2:4]*[.25, .36]
    x[:, 5:-5] = .12+.68*x[:, 5:-5]
    down, cross = np.arange(size) % 3 == 0, np.arange(size) % 3 == 2
    x[down, :5], x[down, -5:] = donor[:5], donor[-5:]
    for j in range(1, len(forms)):
        start = 2+3*j
        if start < len(donor)-5:
            x[down | cross, start:start+3] = donor[start:start+3]
        else:
            x[down | cross, start:start+3] = [.06, .65, .5]
    x[down | cross] += rng.normal(0., .035, x[down | cross].shape)
    return 1-abs(x % 2-1)


def batch_screen(forms, arch, x, recovery, scale=1.):
    def build(load, keep):
        a, b, c = matrices(forms, arch, x[keep], Corner(load), recovery)
        return a, b[:, :, 0], np.broadcast_to(c[:, :-2], (len(a), 2, a.shape[1]))

    return evaluate(build, 0, x[:, 0], delays(x)*scale, BAND, multimode=not recovery)[3]


def estimate(forms, arch, u):
    a, b, c = matrices(forms, arch, u, Corner(4.), False)
    scan = Loop(a, b[:, :, 0], c[0, :-2], delay=delays(u)).characterize(
        (.08, .92), target_frequency_hz=TARGET, mode='screen', max_evaluations=150, options=SCAN)
    thd = [scan.estimate_distortion(6e3, level, bandwidth_hz=22e3).thd_db for level in (.5, .84)]
    imd = scan.estimate_imd((19e3, 20e3), (.2, .2), bandwidth_hz=22e3).imd_db
    # Worst excess over the screen targets, not a weighted sum of different ports.
    return np.column_stack((np.maximum.reduce([thd[0]+110, thd[1]+100, imd+115]), *thd, imd))


def tune(forms, arch, x, policies, *, dead_us=0., trim=None):
    if trim is None:
        idle = model(forms, arch, x, Corner(4.), False).at_idle(target_frequency_hz=TARGET, options=SCAN)
        trim = float(abs(idle.response(1e3)))
    if not arch.startswith('net:') and not .95 <= trim <= 1.:
        raise ArithmeticError('trim')
    values = [[] for _ in policies]
    for corner, patterns in TRAIN:
        plant = system(forms, arch, x, corner, trim, 5.)
        for rows, policy in zip(values, policies, strict=True):
            result = trials(plant, corner, patterns, policy, len(forms), dead_us=dead_us,
                            wired=arch in ('net:parts', 'net:loaded'), strict=arch == 'net:loaded')
            rows.append(result[0])
    scores = [(sum(v[0] for v in rows), sum(v[1] for v in rows), max(v[2] for v in rows),
               sum(v[3] for v in rows), sum(v[4] for v in rows)) for rows in values]
    best = min(range(len(scores)), key=lambda j: implementation_rank(scores[j]))
    return trim, policies[best], scores[best]


def architecture(arm, step, seed):
    if arm == 'retained':
        return ('nested', 'switch')[(step+seed) % 2]
    if arm == 'retrofit':
        return 'same'
    if step == 0:
        return 'same'
    return ('same', 'switch', 'independent', 'nested')[(step+seed) % 4]


def encode(a):
    return ' '.join(map(str, a))


def search(task):
    arm, seed, original, donors = task
    n = len(original)
    rng = np.random.default_rng([seed, n])
    rows, parents, nominal = [], [], []
    for step, size in enumerate(BATCHES):
        arch = architecture(arm, step, seed)
        sequential = arm == 'retrofit'
        frozen = sequential and step >= 12
        forms = original
        if frozen and nominal:
            forms, best = nominal[0][1:]
            x = np.tile(best, (size, 1))
            x[:, -2:] = rng.random((size, 2))
        elif step and (parents or nominal):
            # Retain and mutate a graph, occasionally crossing in a new lead core.
            pool = parents or nominal
            forms = pool[rng.integers(len(pool))][1]
            group = [item[2] for item in pool if item[1] == forms]
            x = np.array([group[i] for i in rng.integers(len(group), size=size)])
            delta = rng.normal(size=x.shape)*rng.choice([.006, .02, .055], size=(size, 1))
            delta[:, -2:] *= 3
            x = 1-abs((x+delta) % 2-1)
            x[:8, :5] = initial(forms, donors, rng, 8)[:, :5]
            if step % 5 == 3:
                j = rng.integers(1, n)
                forms = forms[:j]+('F' if forms[j] == 'L' else 'L')+forms[j+1:]
        else:
            x = initial(forms, donors, rng, size)
        if arch == 'independent':
            forms = forms[:-1]+'L'
            x[:, -8:-6] = [.42, .12]+rng.random((size, 2))*[.25, .36]
        row = {'arm': arm, 'seed': seed, 'channels': n, 'step': step, 'forms': forms, 'arch': arch,
               'draws': size, 'nominal': 0, 'paired': 0, 'estimated': 0, 'attempts': 0, 'tested': 0,
               'passed': 0, 'loss': None, 'thd50': None, 'thd84': None, 'imd': None, 'trim': None,
               'misses': None, 'deferred': None, 'exit_us': None, 'limiting_us': None, 'visits': None,
               'coordinates': None, 'policy': None}
        rows.append(row)
        normal = batch_screen(forms, arch, x, False)
        safe = batch_screen(forms, arch, x, True)
        row.update(nominal=normal.sum(), paired=(normal & safe).sum())
        # All arms pay for both screens. Retrofit never sees recovery until freeze.
        if frozen and not nominal:
            continue
        ids = np.flatnonzero(normal if sequential and not frozen else normal & safe)
        if not len(ids):
            continue
        metrics = estimate(forms, arch, x[ids])
        row['estimated'] = len(ids)
        order = [j for j in np.argsort(metrics[:, 0]) if np.isfinite(metrics[j]).all()]
        if sequential and not frozen:
            # Don't freeze a nominal design that already fails its own delay limits.
            front = order[:5]
            if front:
                robust = np.ones(len(front), bool)
                for scale in (.95, 1.05):
                    robust &= batch_screen(forms, arch, x[ids[front]], False, scale)
                nominal.extend((metrics[j, 0], forms, x[ids[j]]) for j, ok in zip(front, robust, strict=True) if ok)
                nominal = sorted(nominal, key=lambda p: p[0])[:6]
            continue
        if not frozen:
            nominal.extend((metrics[j, 0], forms, x[ids[j]]) for j in order[:5])
            nominal = sorted(nominal, key=lambda p: p[0])[:6]
        # Equal ceilings: 64 autonomous circuit replays per cell, two detectors each.
        short = order[:16 if frozen else 4]
        if not short:
            continue
        corners = x[ids[short]]
        robust = np.ones(len(short), bool)
        for scale in (.95, 1.05):
            for recovery in (False, True):
                robust &= batch_screen(forms, arch, corners, recovery, scale)
        best_rank = None
        for j, ok in zip(short, robust, strict=True):
            if not ok:
                continue
            u = x[ids[j]]
            row['attempts'] += 1
            parent = parents[rng.integers(len(parents))][3] if parents else BASE
            try:
                trim, policy, score = tune(forms, arch, u, (BASE, breed(parent, rng, n+3)))
            except ERRORS:
                continue
            loss, thd, rated, imd = metrics[j]
            rank = (score[0], loss, *score[1:])
            parents.append((rank, forms, u, policy))
            row['tested'] += 1
            row['passed'] += int(not score[0])
            if best_rank is None or rank < best_rank:
                best_rank = rank
                row.update(loss=loss, thd50=thd, thd84=rated, imd=imd, trim=trim, misses=score[0],
                           deferred=score[1], exit_us=score[2], limiting_us=score[3], visits=score[4],
                           coordinates=encode(u), policy=encode(policy))
        parents = sorted(parents, key=lambda p: p[0])[:6]
    return rows


def tasks(source):
    donors = {r['forms']: np.fromstring(r['coordinates'], sep=' ') for label, r in picks(source).items()
              if label.endswith('-down-same')}
    for seed in SEEDS:
        for forms in FORMS:
            for arm in ARMS:
                yield arm, seed, forms, donors


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, default=Path('runs/study.csv'))
    parser.add_argument('--workers', type=int, default=14)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    run(search, tasks(args.source), args.out, args.workers)
