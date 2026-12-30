"""One-amplifier coverage and bounded structural growth from fresh RC draws."""
import argparse
from functools import partial
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np

from .circuits import plant, sample
from .generation import GRAPHS, evaluate, run, warm

SMALL = GRAPHS[:61]
FORMS = 'RFG'  # resistive, feedback capacitor, ground-leg capacitor
BATCH = 64
SEEDS = (301, 302, 303)


def active(system, stages, values, switch=-1):
    """Noninverting stages: 20 MHz GBW, A0=1e5, zero output impedance."""
    a, drive, observe = system
    k = a.shape[1]
    size = k+len(stages)+sum(s != 'R' for s, _ in stages)
    a = np.pad(a, ((0, 0), (0, size-k), (0, size-k)))
    drive = np.pad(drive, ((0, 0), (0, size-k)))
    observe = np.pad(observe, ((0, 0), (0, 0), (0, size-k)))
    basis = np.eye(size)
    outputs = []
    for i, (form, tap) in enumerate(stages):
        # tap=0 returns the lower leg to ground, otherwise to an earlier output.
        lo = outputs[tap-1] if tap else 0.
        y = basis[k]
        gf = 10**(-3-2*values[:, i, 0:1]) + (.001 if i == switch else 0.)
        gg = 10**(-3-2*values[:, i, 1:2])
        if form == 'R':
            minus = (y*gf + lo*gg)/(gf+gg)
        else:
            # Preserve capacitor voltage across a finite 1 kohm switched shunt.
            minus = basis[k+1] + (y if form == 'F' else lo)
            cap = 10**(-11+2*values[:, i, 2:3])
            a[:, k+1] = ((y-minus)*gf + (lo-minus)*gg)/cap
        a[:, k] = 2*np.pi*20e6*(observe[:, 0]-minus-y/1e5)
        observe[:, 0] = y
        outputs.append(y)
        k += 1 + (form != 'R')
    return a, drive, observe


def construct(rng):
    # Grow two resistive paths first. They can share an intermediate node.
    nr, nc = rng.integers([2, 1], [4, 3])
    while True:
        r = set()
        for end in (1, 2):
            if nr == 3 and rng.integers(2):
                r.update(((0, 3), (end, 3)))
            else:
                r.add((0, end))
        if len(r) > nr:
            continue
        edges = list(combinations(range(nr+1), 2))
        edges.remove((1, 2))
        while len(r) < nr:
            r.add(edges[rng.integers(len(edges))])
        c = tuple(sorted(edges[i] for i in rng.choice(len(edges), nc, replace=False)))
        graph = tuple(sorted(r)), c
        if graph in SMALL:
            return SMALL.index(graph), ((rng.choice(list(FORMS)).item(), 0),)


def mutate(rng, topology, grow):
    idx, stages = topology
    i = rng.integers(len(stages))
    options = [(idx, stages[:i]+((f, t),)+stages[i+1:])
               for f in FORMS for t in range(max(1, i)) if (f, t) != stages[i]]
    r, c = map(set, SMALL[idx])
    adjacent = [j for j, (a, b) in enumerate(SMALL)
                if 0 < len(r.symmetric_difference(a))+len(c.symmetric_difference(b)) <= 2]
    options.append((rng.choice(adjacent).item(), stages))
    if grow:
        if len(stages) > 1:
            options.append((idx, stages[:-1]))
        if len(stages) < 3:
            options.extend((idx, stages+((f, 0),)) for f in FORMS)
    return options[rng.integers(len(options))]


def build_system(topology, u, load, switch=-1):
    idx, stages = topology
    values = sample(SMALL[idx], u[:, :sum(map(len, SMALL[idx]))], True)
    return active(plant(SMALL[idx], values, load), stages,
                  u[:, 5:].reshape(len(u), -1, 3), switch)


def experiment(task):
    seed, method = task
    rng = np.random.default_rng(seed)
    growth = method == 'growth'
    archive = {}
    rows = []
    for step, (idx, form) in enumerate(product(range(len(SMALL)), FORMS)):
        start = perf_counter()
        parent = None
        if method == 'enumerate':
            topo = idx, ((form, 0),)
        elif method == 'construct' or not archive or rng.random() < .25:
            topo = construct(rng)
        else:
            parent = list(archive)[rng.integers(len(archive))]
            topo = mutate(rng, parent, growth)
        graph, stages = topo
        u = rng.random((BATCH, 14))
        if parent is not None:
            # Inherit unchanged blocks; leave a quarter of the batch completely fresh.
            _, center, parent_step = archive[parent]
            mask = np.zeros(14, bool)
            mask[:5] = parent[0] == graph
            for i, (old, new) in enumerate(zip(parent[1], stages)):
                mask[5+3*i:8+3*i] = old == new
            jitter = rng.normal(0, .08, (3*BATCH//4, mask.sum()))
            u[:len(jitter), mask] = np.clip(center[mask]+jitter, 0, 1)

        def build(load, keep, switch=-1, topo=topo, u=u):
            return build_system(topo, u[keep], load, switch)

        counts, delay, worst, passed, hz = evaluate(build, 4, u[:, 0])
        switch = -1
        if growth:
            switch = int(rng.integers(len(stages)))
            fixed = np.where(passed, delay, np.nan)
            protected = partial(build, switch=switch)
            _, _, second, ok, _ = evaluate(protected, 4, u[:, 0], fixed)
            passed &= ok
            worst = np.maximum(worst, second)
        pick = None
        if passed.any():
            pick = np.argmin(np.where(passed, worst, np.inf))
            if topo not in archive or worst[pick] < archive[topo][0]:
                archive[topo] = worst[pick], u[pick], step
        rows.append(dict(method=method, seed=seed, step=step, graph=graph,
                         stages=''.join(f+str(t) for f, t in stages), switch=switch,
                         parent=parent_step if parent is not None else None, **counts,
                         inherited=passed[:3*BATCH//4].sum() if parent is not None else None,
                         fresh=passed[3*BATCH//4:].sum() if parent is not None else None,
                         passed=passed.sum(), seconds=round(perf_counter()-start, 5),
                         radius=worst[pick] if pick is not None else None,
                         hz=hz[pick] if pick is not None else None,
                         delay_s=delay[pick] if pick is not None else None,
                         coordinates=' '.join(map(str, u[pick])) if pick is not None else None))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=Path('runs/growth.csv'))
    args = parser.parse_args()
    warm()
    run(experiment, product(SEEDS, ['enumerate', 'construct', 'evolve', 'growth']), args.out, args.workers)
