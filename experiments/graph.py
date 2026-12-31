"""Matched 500 kHz search: cascade, added cross connections, then evolvable inputs."""
import argparse
import csv
import multiprocessing
from pathlib import Path

import numpy as np

from .challenge import (
    DEAD_US,
    FORMS,
    FREQ,
    aim,
    estimates,
    frequencies,
    in_band,
    modal,
    physical,
    select,
)
from .generation import run
from .paired import delays
from .priorities import breed
from .study import BASE, ERRORS, encode, tune

ARMS = ('cascade', 'graph', 'joint')
SEEDS = range(8621, 8629)
N, STEPS = 32, 12


def starts(path):
    # No validation or audio data. A common in-band ancestor per seed/form.
    best = {}
    with path.open() as file:
        for r in csv.DictReader(file):
            key = int(r['seed']), r['forms']
            if r['arm'] == 'hard' and r['loss'] and (key not in best or float(r['loss']) < float(best[key]['loss'])):
                best[key] = r
    for seed in SEEDS:
        for f in FORMS:
            r = best[seed, f]
            x = np.fromstring(r['coordinates'], sep=' ')
            u = x.copy()
            r0 = 10**(1.1*x[-5])
            u[-4] = ((.2+.8*x[-4])*1.06/np.sqrt((40-r0)/(200-r0))-.2)/.8
            u[-3] *= 89/147
            np.testing.assert_allclose(physical(u[None])[0], x, atol=1e-12)
            for arm in ARMS:
                yield seed, f, arm, u, np.fromstring(r['policy'], sep=' '), 'net:'+r['arch']


def wires(x, n):
    return x[..., 2+3*n:-5].reshape(*x.shape[:-1], n, 7)


def route(x, n, name):
    y = x.copy()
    if name != 'own':
        w = wires(y, n)
        w[..., 5] = {'direct': 0., 'error': 1.}[name]
        w[..., 6] = 0
    return y


def draw(n, rng, arm):
    # Columns: minus source, R, series C (zero = wire), plus tap, mix,
    # reference leg fraction and whether to restore that fraction to 1 on clip.
    w = np.zeros((n, 7))
    w[:, 5] = 1
    if arm == 'cascade':
        return w
    for j in rng.choice(n, rng.integers(1, n+1), replace=False):
        src = rng.choice([s for s in range(1, n+5) if s != j+1])
        w[j, :3] = src, rng.random(), rng.random() if rng.random() < .55 else 0.
    if rng.random() < .55:
        j = rng.integers(1, n)
        w[j, 3:5] = rng.choice([n+1, n+2, *range(1, j)]), 10**rng.uniform(-2.5, -.2)
    if arm == 'joint':
        kind = rng.integers(6)
        if kind == 0:
            w[:, 5] = 0
        elif kind == 1:
            w[:, 5] = rng.random()
        elif kind == 2:
            w[:, 5] = rng.integers(2, size=n)
        elif kind == 3:
            w[:, 5] = rng.random(n)
        elif kind == 4:
            w[rng.integers(n), 5] = rng.random()
        w[:, 6] = rng.integers(2, size=n)
    return w


def probes(abc, gain, delay, *, losses=None):
    # Solve for the terminal row of the closed-loop inverse once, then apply
    # reference, 1 A into C, and 1 V after the bridge tap (inductor only).
    a, b, c = abc
    count, n, _ = a.shape
    lhs = np.empty((count, len(FREQ), n+1, n+1), complex)
    s = 2j*np.pi*FREQ
    lhs[:, :, :n, :n] = s[:, None, None]*np.eye(n)-a[:, None]
    lhs[:, :, :-1, -1] = -b[:, None, :, 0]
    lhs[:, :, -1, :-1] = c[0, :-2]
    # An unresolved sweep can return NaN gain. Leave its score nonfinite
    # so the shortlist discards the row.
    with np.errstate(invalid='ignore'):
        lhs[:, :, -1, -1] = np.exp(delay[:, None]*s)/gain
    if losses is not None:
        # Solve for the actual driven state incl. bridge and reference. The
        # load ratio is independent of the reference calibration.
        rhs = np.concatenate((b[:, :, 1], np.full((count, 1), -c[0, -1])), axis=1)
        states = np.linalg.solve(lhs, rhs[:, None, :, None])[..., 0]
        voltages = np.concatenate((states, np.ones((*states.shape[:2], 1))), axis=2)
        drops = np.einsum('bsi,bfi->bfs', losses['drop'], voltages)
        watts = (abs(drops)**2*losses['conductance'][:, None]).sum(axis=2)
        watts += losses['shunt'][:, None]*abs(states[:, :, 0])**2
        with np.errstate(divide='ignore', invalid='ignore'):
            losses['fraction'] = (4*watts/abs(states[:, :, 1])**2).max(axis=1)
    row = np.linalg.solve(lhs.swapaxes(-1, -2), np.eye(n+1)[:, 1:2])[..., 0]
    ref = (row[..., :-1]*b[:, None, :, 1]).sum(axis=-1)-c[0, -1]*row[..., -1]
    return ref, row[..., 1]*a[:, None, 1, 0], row[..., 0]*b[:, None, 0, 0]


def performance(gaps):
    """Signed dB deviations: minimize THD, IMD, Z; maximize rejection. No target plateau."""
    return gaps.max(axis=0)+.1*gaps.mean(axis=0)+.25*gaps[:2].mean(axis=0)


def metrics(f, arch, x):
    abc, _, gain, thd, high, imd = estimates(f, arch, x)
    losses = None
    if arch == 'net:loaded':
        from .parts_plant import compile_net
        from .study_plant import Corner
        losses = {}
        compile_net(len(f), x, Corner(4.), False, loaded=True, losses=losses)
    ref, z, disturbance = probes(abc, gain, delays(x), losses=losses)
    # A random graph may have no command path. It cannot be calibrated.
    amplitude = abs(ref[:, FREQ == 1000]).ravel()
    trim = np.divide(1., amplitude, out=np.full_like(amplitude, np.nan), where=amplitude > 0)
    response = trim[:, None]*ref
    tracking = abs(abs(response)-1).max(axis=1)
    phase = abs(np.angle(response, deg=True)).max(axis=1)
    mohms = 1e3*abs(z).max(axis=1)
    reject = -20*np.log10(abs(disturbance).max(axis=1))
    gaps = np.stack((thd+110, high+100, imd+115, 20*np.log10(mohms/3), 60-reject))
    loss = gaps.max(axis=0)+.1*gaps.mean(axis=0)
    if losses is not None:
        loss = performance(gaps)
        loss[~(losses['fraction'] <= .02)] = np.inf
    loss[(tracking > .01) | (phase > 10) | (trim < .5) | (trim > 2)] = np.inf
    return np.column_stack((loss, thd, high, imd, mohms, reject, tracking, phase, trim))


def screen_metrics(f, arch, x, seed, step):
    """Isolate unresolved proposals without dropping or reordering their siblings."""
    try:
        return metrics(f, arch, x)
    except np.linalg.LinAlgError as exc:
        if len(x) == 1:
            print(f'seed {seed} step {step}: rejected one unresolved circuit: {exc}', flush=True)
            return np.full((1, 9), np.nan)
        return np.vstack([screen_metrics(f, arch, block, seed, step) for block in np.array_split(x, 2)])


def population(ancestor, policy, n, pool, rng):
    size = len(ancestor)
    u = np.empty((N, size+7*n))
    policies = []
    for i in range(N):
        fresh = not pool or i < 4
        if fresh:
            center, parent = ancestor, policy
        else:
            _, _, center, parent = pool[rng.integers(len(pool))]
            center = np.r_[center[:-5-7*n], center[-5:]]
        # Separate wiring draws so all arms start from the same backbone draws.
        delta = rng.normal(size=size)*rng.choice([.006, .02, .055])
        base = center if i == 0 else 1-abs((center+delta) % 2-1)
        u[i, :size-5], u[i, -5:] = base[:-5], base[-5:]
        policies.append(parent)
    return u, policies


def connect(u, pool, n, arm, rng):
    w = wires(u, n)
    for i, child in enumerate(w):
        # Draw input genes in both expanded arms, then clamp the error control.
        child[:] = draw(n, rng, 'cascade' if arm == 'cascade' else 'joint')
        if arm == 'graph':
            child[:, 5:] = 1., 0.
        if pool and i >= 4 and arm != 'cascade':
            parent = wires(pool[rng.integers(len(pool))][2], n)
            inherited = rng.random(n) < .8
            child[inherited] = parent[inherited]
            if rng.random() < .3:
                j = rng.integers(n)
                child[j] = wires(pool[rng.integers(len(pool))][2], n)[j]
            for col in (1, 2, 4, 5):
                variable = (child[:, col] > 0) & (child[:, col] < 1)
                child[variable, col] = np.clip(child[variable, col]+rng.normal(0, .04, variable.sum()), .001, .999)
            if not child[:, 0].any():
                child[0, :3] = n, .75, 0.


def batch(seed, f, arm, arch, step, u, policies, pool, rng, signatures=None, *, trace=None, valid=None, trial=None,
          discovery=False, retarget=True, cost=None):
    count, n = len(u), len(f)
    ids = np.arange(count) if valid is None else np.flatnonzero(valid)
    odd = ids[ids % 2 == 1]
    if retarget and len(odd):
        block = u[odd]
        p, c, _ = modal(f, arch, physical(block), 4., False)
        aim(p, c, rng.uniform(475e3, 535e3, len(block)), block[:, -3])
        u[odd, -3] = block[:, -3]
    x = physical(u)
    # A positive open-loop pole can overflow the sampled edge residual.
    modes = (False,) if discovery else (False, True)
    for recovery in modes:
        if len(ids):
            poles = modal(f, arch, x[ids], 4., recovery)[0]
            ids = ids[poles.real.max(axis=1) < 0]
    hz = np.zeros((count, 3))
    if len(ids):
        hz[ids] = frequencies(f, arch, x[ids], False, observe=trial.observer(ids) if trial else None)
    legal = in_band(hz)
    if trial is not None:
        trial.carriers(hz)
    ids = np.flatnonzero(hz.min(axis=1) > 0)
    if len(ids) and not discovery:
        recovery_hz = frequencies(f, arch, x[ids], True, observe=trial.observer(ids) if trial else None)
        if trial is not None:
            trial.carriers(recovery_hz, ids)
        good = recovery_hz.min(axis=1) > 0
        ids = ids[good]
    fields = ('loss', 'thd50', 'thd84', 'imd', 'mohm', 'reject_db', 'tracking', 'phase', 'trim')
    row = dict(arm=arm, seed=seed, channels=n, forms=f, arch=arch, step=step, draws=count, in_band=legal.sum(),
               paired=len(ids), viable=0, tested=0, passed=0, **dict.fromkeys(fields), hz=None,
               coordinates=None, policy=None)
    if not len(ids):
        return row
    m = screen_metrics(f, arch, x[ids], seed, step)
    if trial is not None:
        trial.refine(f, arch, x, ids, m)
    order = [i for i in np.argsort(m[:, 0]) if np.isfinite(m[i]).all()]
    row['viable'] = len(order)
    short = [i for i in order if legal[ids[i]]][:2]
    if signatures is not None:
        seen = {signatures[ids[i]] for i in short}
        novel = [i for i in order if signatures[ids[i]] not in seen]
        short += novel[:1]
    short += [i for i in order if i not in short][:4-len(short)]
    if trace is not None:
        short = trace.screen(ids, m, hz[ids], None if discovery else recovery_hz[good], order, short)
    if not short:
        return row
    robust = np.ones(len(short), bool)
    for scale in (.95, 1.05):
        for recovery in modes:
            robust &= frequencies(f, arch, x[ids[short]], recovery, scale).min(axis=1) > 0
    for j, ok in zip(short, robust, strict=True):
        if not ok:
            continue
        i = ids[j]
        if trial is not None and not trial.verify(f, arch, x[i], i, m[j]):
            continue
        if discovery:
            # Performance parents never enter the replay or finalist ledger.
            trace.discover(i, m[j], hz[i])
            continue
        row['tested'] += 1
        try:
            choices = (BASE, breed(policies[i], rng, n+3))
            if arch in ('net:parts', 'net:loaded'):
                # The detector is wired in the circuit. Only thresholds and memory are external.
                choices = tuple(np.r_[0., 0., p[2:]] for p in choices)
            _, detector, score = tune(f, arch, x[i], choices,
                                      dead_us=DEAD_US, trim=m[j, -1])
        except ERRORS:
            continue
        loss = m[j, 0]
        if arch == 'net:loaded' and arm == 'recovery':
            loss += score[2]/100.  # Explicit treatment: 1 dB per 100 µs of settling.
        if cost is not None:
            loss += cost(u[i], score)
        candidate = (loss, hz[i], u[i], detector)
        if trace is not None:
            trace.result(i, candidate, score)
        if score[0]:
            continue
        row['passed'] += 1
        pool.append(candidate)
        if legal[i] and (row['loss'] is None or loss < row['loss']):
            row.update(zip(fields, m[j], strict=True))
            row['loss'] = loss
            row.update(hz=hz[i, 0], coordinates=encode(x[i]), policy=encode(detector))
    return row


def search(task):
    seed, f, arm, ancestor, policy, initial_arch = task
    n = len(f)
    pool, rows = [], []
    for step in range(STEPS):
        rng = np.random.default_rng([seed, n, step, 17])
        arch = (initial_arch, 'net:same', 'net:switch', 'net:nested')[step % 4]
        u, policies = population(ancestor, policy, n, pool, rng)
        connect(u, pool, n, arm, np.random.default_rng([seed, n, step, 23]))
        rows.append(batch(seed, f, arm, arch, step, u, policies, pool, rng))
        pool = select(pool, 'target')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, default=Path('runs/graph.csv'))
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    run(search, starts(args.source), args.out, 14)
