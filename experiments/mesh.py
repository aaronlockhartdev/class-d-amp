"""Matched topology growth with arbitrary signed pin returns and optional niche retention."""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np

from .challenge import CENTER, in_band, select
from .generation import run
from .graph import batch, starts

ARMS = ('cascade', 'mesh', 'diverse')
N, STEPS, SLOTS = 64, 24, 6


def network(x, n):
    start = 2+3*n
    return x[start:start+3*n].reshape(n, 3), x[start+3*n:-5].reshape(SLOTS, 4)


def topology(x, n):
    # Ignore slot order and component values. Distinguish R from series RC.
    feeds, edges = network(x, n)
    return (tuple(feeds[:, 0].astype(int)),
            tuple(sorted((int(s), int(d), int(c > 0)) for s, d, _, c in edges if d)),
            tuple((int(j), int(v[2])) for j, v in enumerate(feeds) if v[1] != 1))


def connected(feeds, edges):
    # Don't award shortcuts which leave a paid amplifier outside the nominal path.
    n = len(feeds)
    used = {n}
    for _ in range(n):
        used.update(int(feeds[j-1, 0]) for j in tuple(used) if 1 <= j <= n)
        used.update(int(s) for s, d, _, _ in edges if abs(d) in used and d)
    return set(range(1, n+2)) <= used


def branch(n, rng):
    pin = rng.integers(1, n+1)
    src = rng.choice([i for i in range(n+5) if i != pin])
    return src, rng.choice([-pin, pin]), rng.uniform(.12, 1.), rng.uniform(.01, 1.) if rng.random() < .5 else 0.


def seed_network(feeds, edges, rng, kind):
    n = len(feeds)
    if kind == 0:
        # Coupled section: return controls the denominator; a separate
        # feed-forward leg and the two local time constants shape the zeros.
        j = rng.integers(1, n)
        edges[0] = j+1, -j, rng.uniform(.2, .85), 0
        edges[1] = feeds[j-1, 0], -j-1, rng.random(), rng.choice([0., rng.random()])
    elif kind == 1:
        # Two independently compensated paths into the same summing pin.
        j = rng.integers(1, n-1)
        feeds[j, 0] = feeds[j-1, 0]
        edges[0] = j, j+2, rng.uniform(.1, .8), 0
        if rng.random() < .5:
            edges[1] = j, j+2, rng.random(), rng.random()
    elif kind == 2:
        j = rng.integers(1, n)
        edges[0] = j+1, -j, rng.uniform(.15, .9), 0
    elif kind == 3:
        for i in range(rng.integers(1, SLOTS+1)):
            edges[i] = branch(n, rng)
        if rng.random() < .5:
            feeds[rng.integers(n), 0] = rng.integers(1, n+5)
    if rng.random() < .15:
        feeds[rng.integers(n), 1:] = rng.choice([0., rng.random(), 1-rng.random()*.05]), rng.integers(2)


def mutate(feeds, edges, rng):
    n = len(feeds)
    used, free = np.flatnonzero(edges[:, 1]), np.flatnonzero(edges[:, 1] == 0)
    action = rng.integers(10)
    if action < 3 and len(free):
        edges[free[0]] = branch(n, rng)
    elif action < 5 and len(used):
        edges[rng.choice(used)] = 0
    elif action == 5:
        feeds[rng.integers(n), 0] = rng.integers(n+5)
    elif action == 6:
        feeds[rng.integers(n), 1:] = rng.choice([1., 1-rng.random()*.08, rng.random()]), rng.integers(2)
    elif len(used):
        edge = edges[rng.choice(used)]
        if action == 7:
            edge[3] = 0. if edge[3] else rng.random()
        else:
            col = rng.integers(2)
            edge[col] = branch(n, rng)[col]


def population(ancestor, policy, n, pool, seed, step, arm):
    rng = np.random.default_rng([seed, n, step, 33])
    wire = np.random.default_rng([seed, n, step, 34])
    u = np.zeros((N, len(ancestor)+3*n+4*SLOTS))
    policies = []
    for i, child in enumerate(u):
        feeds, edges = network(child, n)
        feeds[:, 0] = [n+1, *range(1, n)]
        feeds[:, 1] = 1.
        fresh = not pool or i < 8
        if fresh:
            base, parent = ancestor, policy
        else:
            _, _, x, parent = pool[rng.integers(len(pool))]
            base = np.r_[x[:2+3*n], x[-5:]]
            child[2+3*n:-5] = x[2+3*n:-5]
        policies.append(parent)
        delta = rng.normal(size=len(base))*rng.choice([.006, .02, .055])
        base = base if not i else 1-abs((base+delta) % 2-1)
        child[:2+3*n], child[-5:] = base[:-5], base[-5:]
        if arm == 'cascade' or not i:
            continue
        if fresh:
            seed_network(feeds, edges, wire, (i-1) % 5)
        else:
            if wire.random() < .2:
                # Cross a feed and its incoming branches from another parent.
                donor = pool[wire.integers(len(pool))][2]
                source, links = network(donor, n)
                j = wire.integers(n)
                feeds[j] = source[j]
                edges[abs(edges[:, 1]) == j+1] = 0.
                free = np.flatnonzero(edges[:, 1] == 0)
                take = links[abs(links[:, 1]) == j+1][:len(free)]
                edges[free[:len(take)]] = take
            if wire.random() < .58:
                mutate(feeds, edges, wire)
            for col in (2, 3):
                active = (edges[:, 1] != 0) & ((col == 2) | (edges[:, col] > 0))
                edges[active, col] = np.clip(edges[active, col]+wire.normal(0, .055, active.sum()), .001, .999)
        if not connected(feeds, edges):
            if fresh:
                feeds[:, 0] = [n+1, *range(1, n)]
            else:
                child[2+3*n:-5] = x[2+3*n:-5]
    return u, policies


def retain(pool, n):
    # Same three protected seats and penalty as the ordinary arm. Prefer
    # unrepresented wiring in the three other seats, then fill by score.
    keep = sorted((p for p in pool if in_band(p[1])), key=lambda p: p[0])[:3]
    seen = {topology(p[2], n) for p in keep}
    rest = sorted((p for p in pool if all(p is not q for q in keep)),
                  key=lambda p: p[0]+12*max(abs(np.log2(p[1]/CENTER))))
    for p in rest:
        signature = topology(p[2], n)
        if signature not in seen and len(keep) < 6:
            keep.append(p)
            seen.add(signature)
    return keep+[p for p in rest if all(p is not q for q in keep)][:6-len(keep)]


def features(x, n):
    feeds, edges = network(x, n)
    links = [(int(s), int(d)) for s, d, _, _ in edges if d]
    plus = list(feeds[:, 0])
    return {
        'return': any(d < 0 and -d < s <= n for s, d in links),
        'paired_paths': any((j+1, -j) in links and (plus[j-1], -j-1) in links
                            and plus[j] == j for j in range(1, n)),
        'split': any(plus[j-1] == plus[j] and plus[j+1] == j+1 and (j, j+2) in links
                     for j in range(1, n-1)),
        'multiple': len({d for _, d in links}) < len(links),
        'modified': bool(links) or plus != [n+1, *range(1, n)] or bool((feeds[:, 1] != 1).any()),
    }


def search(task):
    seed, f, arm, ancestor, policy, initial = task
    n = len(f)
    rows, pool = [], []
    for step in range(STEPS):
        arch = 'net:mesh:'+(initial.removeprefix('net:'), 'same', 'switch', 'nested')[step % 4]
        u, policies = population(ancestor, policy, n, pool, seed, step, arm)
        sigs = [topology(x, n) for x in u]
        rng = np.random.default_rng([seed, n, step, 35])
        previous = len(pool)
        row = batch(seed, f, arm, arch, step, u, policies, pool, rng, sigs if arm == 'diverse' else None)
        proposals = [features(x, n) for x in u]
        passed = [features(p[2], n) for p in pool[previous:]]
        for key in proposals[0]:
            row['draw_'+key] = sum(v[key] for v in proposals)
            row['pass_'+key] = sum(v[key] for v in passed)
        pool = retain(pool, n) if arm == 'diverse' else select(pool, 'target')
        row.update(topologies=len(set(sigs)), niches=len({topology(p[2], n) for p in pool}))
        rows.append(row)
    return rows


def tasks(path):
    for seed, f, arm, *rest in starts(path):
        if arm == 'cascade':
            for name in ARMS:
                yield seed, f, name, *rest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, default=Path('runs/mesh.csv'))
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    run(search, tasks(args.source), args.out, 14)
