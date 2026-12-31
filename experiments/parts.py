"""Fixed-priority search over component graphs, not stage transfer functions."""
import argparse
import csv
import multiprocessing
from pathlib import Path

import numpy as np

from .active_rc import components
from .challenge import CENTER, in_band
from .generation import run
from .graph import batch
from .mesh import network
from .parts_plant import PINS, RUN, SAFE, C, R, links
from .study import BASE

SEEDS = range(8621, 8629)
ARMS = ('fixed', 'open', 'fresh')
STEPS, N, SLOTS = 16, 40, 44
ARCH = 'net:parts'


def pack(n, parts, base):
    u = np.zeros(7+4*SLOTS)
    u[:2], u[-5:-2], u[-1] = base[:2], base[-5:-2], n
    links(u)[:len(parts)] = parts
    return u


def ancestor(row):
    """Translate a mesh into ordinary components, not a protected subgraph."""
    f = row['forms']
    n = len(f)
    x = np.fromstring(row['coordinates'], sep=' ')
    feeds, edges = network(x, n)
    stages = components(f, x[None, :2+3*n])[2]
    taps = [0, *range(-5, -5-n, -1), -1, -3, -4, -2]
    parts = []
    junction = 5

    def add(i, j, kind, value):
        parts.append((i, j, kind, np.log10(value)))

    for j, (main, alpha, restore) in enumerate(feeds):
        plus, minus, y = PINS+2*j+1, PINS+2*j+2, -5-j
        rf, rg, c = (v.item() for v in stages[j][:3])
        add(plus, taps[int(main)], R, 1e4)
        change = row['arch'].endswith(('switch', 'same'))
        add(minus, y, RUN if change and j == 0 else R, rf)
        if change:
            add(minus, y, SAFE, rf*10**(1.5*x[-2]-1) if j == 0 else 10**(1.7+2*x[-1]))
        leg = minus
        if f[j] == 'L':
            add(minus, junction, C, c)
            leg, junction = junction, junction+1
        else:
            add(minus, y, C, c)
        if alpha:
            add(leg, -2, R, rg/alpha)
        if alpha < 1:
            add(leg, 0, RUN if restore else R, rg/(1-alpha))
            if restore:
                add(leg, -2, SAFE, rg/(1-alpha))
    for s, d, r, c in edges:
        if not d:
            continue
        pin = PINS+2*int(abs(d))-int(d > 0)
        if c:
            add(pin, junction, C, 10**(-12+4*c))
            pin, junction = junction, junction+1
        add(pin, taps[int(s)], R, 10**(3.3+2.4*r))
    if junction > PINS+1:
        raise ValueError('too many passive junctions')
    if row['arch'].endswith('same'):
        add(1, -4-n, R, 330.)
    else:
        add(1, -4-n, RUN, 330.)
        add(1, -5, SAFE, 330.)
    add(2, -2, R, 330.)
    policy = np.fromstring(row['policy'], sep=' ')
    for pin, tap in enumerate(policy[:2], 3):
        add(pin, [0, -2, -1, *taps[1:n+1]][int(tap)], R, 330.)
    rd = 10**(1.1*x[-5])
    x[-4] = ((.2+.8*x[-4])*1.06/np.sqrt((40-rd)/(200-rd))-.2)/.8
    x[-3] *= 89/147
    return pack(n, parts, x), policy


def independent(n, rng):
    """No archived parts or scores. Bias initial nets toward DC feedback."""
    parts = [(2, -2, R, 2.52), (3, -5, R, 2.52), (4, -2, R, 2.52)]
    if rng.random() < .7:
        parts.extend([(1, -4-n, RUN, 2.52), (1, -5, SAFE, 2.52)])
    else:
        parts.append((1, -4-n, R, 2.52))
    for j in range(n):
        plus, minus, y = PINS+2*j+1, PINS+2*j+2, -5-j
        src = -1 if not j or rng.random() < .15 else y+1
        parts.append((plus, src, R, rng.uniform(2.7, 4.2)))
        rf = rng.uniform(3.9, 4.55) if not j else rng.uniform(3.6, 4.9)
        parts.append((minus, y, R, rf))
        if rng.random() < .55:
            parts.append((minus, y, SAFE, rng.uniform(2., 4.4)))
        leg = minus
        if rng.random() < (.85 if not j else .2):
            leg = 5+j
            parts.append((minus, leg, C, rng.uniform(-11.2, -9.8)))
        elif rng.random() < .9:
            parts.append((minus, y, C, rng.uniform(-9.8, -8.2)))
        parts.append((leg, -2 if rng.random() < .93 else 0, R, 8-rf+rng.normal(0, .2)))
    return pack(n, parts, rng.random(7))


def topology(x):
    return tuple(sorted((min(i, j), max(i, j), k) for i, j, k, _ in links(x) if k))


def connected(x, *, discovery=False):
    """DC paths to driven nodes in both modes; no floating capacitor islands."""
    n = int(x[-1])
    parts = topology(x)
    needed = {1, 2} | set(range(PINS+1, PINS+2*n+1))
    if discovery:
        if any(k not in (R, C) or i in (3, 4) or j in (3, 4) for i, j, k in parts):
            return False
    else:
        needed.update((3, 4))
    for i, j, _ in parts:
        if i == j or j <= 0 or i < -4-n or j > PINS+2*n:
            return False
        needed.update((i, j))
    for state in (RUN, SAFE):
        nodes = set(range(-4-n, 1))
        while True:
            before = len(nodes)
            for i, j, k in parts:
                if k in (R, state) and (i in nodes or j in nodes):
                    nodes.update((i, j))
            if len(nodes) == before:
                break
        if not needed <= nodes:
            return False
    return True


def valid_signal_paths(x, *, discovery=False):
    """Necessary connectivity, not a preference for any particular feedback tap."""
    if not np.isfinite(x).all() or x[-1] not in (2, 3, 4, 5):
        return False
    a = links(x)
    if np.any(a[:, :3] != np.floor(a[:, :3])) or np.any((a[:, 2] < 0) | (a[:, 2] > SAFE)):
        return False
    active = a[a[:, 2] != 0]
    low, high = bounds(active)
    if (np.any(active[:, 3] < low) or np.any(active[:, 3] > high) or not connected(x, discovery=discovery)
            or np.any((x[[0, 1, -3]] < 0) | (x[[0, 1, -3]] > 1))):
        return False
    parts = topology(x)
    for state in (RUN, SAFE):
        # Directed amplifier dependencies; passive branches conduct both ways.
        # Allow AC paths, but do not rely on an open switch's parasitics.
        live = {1, 2}
        while True:
            before = len(live)
            for i, j, k in parts:
                if k not in (R, C, state):
                    continue
                if j in live:
                    live.add(i)
                if (i > 0 or i == -1) and i in live:
                    live.add(j)
            for j in range(int(x[-1])):
                if -5-j in live:
                    live.update((PINS+2*j+1, PINS+2*j+2))
            if len(live) == before:
                break
        if -2 not in live or not live.intersection((-1, -3, -4)):
            return False
    return True


def bounds(a):
    """Permit power-scale RC values on junctions, ground and the output contact."""
    power = np.isin(a[:, :2], (-1, 0, 5, 6, 7, 8, 9)).all(axis=1)
    cap = a[:, 2] == C
    return np.where(cap, -12, np.where(power, 0., 1.7)), np.where(cap, np.where(power, -5., -7.), 7.)

def resize(x, n, rng):
    old = int(x[-1])
    if old == n:
        return x
    a = links(x)
    if n < old:
        a[(a[:, :2] > PINS+2*n).any(axis=1)] = 0
        a[:, :2][a[:, :2] == -4-old] = rng.integers(-4-n, 1)
    else:
        # Duplicate an amp with incident parts, then split its fanout.
        j = rng.integers(old)
        pins = [PINS+2*j+1, PINS+2*j+2]
        clone = a[np.isin(a[:, :2], pins).any(axis=1)].copy()
        free = np.flatnonzero(a[:, 2] == 0)
        if len(clone) > len(free):
            return None
        for pin in pins:
            clone[:, :2][clone[:, :2] == pin] += 2*(old-j)
        clone[:, :2][clone[:, :2] == -5-j] = -4-n
        loads = np.flatnonzero((a[:, :2] == -5-j).any(axis=1) & ~np.isin(a[:, :2], pins).any(axis=1))
        if not len(loads):
            return None
        i = rng.choice(loads)
        a[i, :2][a[i, :2] == -5-j] = -4-n
        a[free[:len(clone)]] = clone
    x[-1] = n
    return x if connected(x) else None


def mutate(x, rng, *, discovery=False):
    n = int(x[-1])
    for _ in range(5):
        child = x.copy()
        a = links(child)
        used, free = np.flatnonzero(a[:, 2]), np.flatnonzero(a[:, 2] == 0)
        i = rng.choice(used)
        action = rng.integers(10)
        if action < 3 and len(free):
            i = free[0]
            a[i, :2] = rng.integers(1, PINS+2*n+1), rng.integers(-4-n, PINS+2*n+1)
        elif action < 5:
            a[i] = 0
        elif action < 8:
            a[i, rng.integers(2)] = rng.integers(-4-n, PINS+2*n+1)
        if action >= 8 or (action < 3 and len(free)):
            kind = rng.choice([R, C] if discovery else [R, R, C, C, RUN, SAFE])
            if (a[i, 2] == C) != (kind == C) or not a[i, 2]:
                a[i, 3] = rng.uniform(-12, -8) if kind == C else rng.uniform(2.3, 5.7)
            a[i, 2] = kind
        if connected(child, discovery=discovery) and topology(child) != topology(x):
            return child
    return x


def retain(pool):
    keep = sorted((p for p in pool if in_band(p[1])), key=lambda p: p[0])[:3]
    seen = {topology(p[2]) for p in keep}
    rest = sorted(pool, key=lambda p: p[0]+12*max(abs(np.log2(p[1]/CENTER))))
    for p in rest:
        sig = topology(p[2])
        if sig not in seen and len(keep) < 6:
            keep.append(p)
            seen.add(sig)
    return keep+[p for p in rest if all(p is not q for q in keep)][:6-len(keep)]


def proposals(n, step, draws, pool, start, policy, arm, draw, rng, wire, *, loaded=False):
    children, policies, origins = [], [], []
    for i in range(draws):
        if pool and i >= 4:
            origin = rng.integers(len(pool))
            _, _, center, parent = pool[origin]
        else:
            origin = None
            center, parent = start, policy
        child = None
        if center is not None and abs(center[-1]-n) <= 1:
            child = resize(center.copy(), n, wire)
        if child is None:
            origin = None
            child, parent = draw(n, wire), BASE
        if arm != 'fixed' and i and wire.random() < .7:
            child = mutate(child, wire)
        sigma = rng.choice([.008, .025, .075])
        delta = rng.normal(0, sigma, len(child))
        if i or step:
            idx = [0, 1, -3] if loaded else [0, 1, -5, -4, -3]
            child[idx] = 1-abs((child[idx]+delta[idx]) % 2-1)
            a = links(child)
            cap = a[:, 2] == C
            limits = bounds(a) if loaded else (np.where(cap, -12, 1.7), np.where(cap, -7, 7))
            a[:, 3] = np.where(a[:, 2], np.clip(a[:, 3]+links(delta)[:, 3], *limits), 0.)
        children.append(child)
        policies.append(parent)
        origins.append(origin)
    return children, policies, origins


def search(task, *, draw=independent, steps=STEPS, draws=N):
    seed, arm, start, policy = task
    pool, rows = [], []
    for step in range(steps):
        rng = np.random.default_rng([seed, step, 91])
        wire = np.random.default_rng([seed, step, 92])
        if arm == 'fresh' and not pool:
            n = 2+(step+seed) % 4
        else:
            n = int(pool[0][2][-1] if pool else start[-1])
        if pool and arm != 'fixed' and step % 5 == 4:
            n = int(rng.choice([k for k in (n-1, n+1) if 2 <= k <= 5]))
        children, policies, _ = proposals(n, step, draws, pool, start, policy, arm, draw, rng, wire)
        sigs = [topology(u) for u in children]
        row = batch(seed, 'A'*n, arm, ARCH, step, np.array(children), policies, pool, rng, sigs)
        passed = pool[-row['passed']:] if row['passed'] else []
        row['changed_passes'] = sum(start is None or topology(p[2]) != topology(start) for p in passed)
        pool = retain(pool)
        row.update(topologies=len(set(sigs)), niches=len({topology(p[2]) for p in pool}),
                   changed=sum(start is None or sig != topology(start) for sig in sigs))
        rows.append(row)
    return rows


def tasks(source):
    best = {}
    with source.open() as file:
        for r in csv.DictReader(file):
            s = int(r['seed'])
            if r['arm'] == 'diverse' and r['loss'] and (s not in best or float(r['loss']) < float(best[s]['loss'])):
                best[s] = r
    for seed in SEEDS:
        u, policy = ancestor(best[seed])
        for arm in ARMS:
            yield (seed, arm, None, BASE) if arm == 'fresh' else (seed, arm, u, policy)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, default=Path('runs/parts.csv'))
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    run(search, tasks(args.source), args.out, 12)
