"""Overlapping performance, recovery and joint searches versus joint-only search."""
import multiprocessing
from dataclasses import dataclass
from pathlib import Path
from time import process_time

import numpy as np

from .challenge import in_band, modal, physical
from .evolution import DRAWS, remaining
from .generation import run
from .graph import batch
from .islands import Trial
from .loaded import ARCH, adjust, band_error, outcomes
from .parts import mutate, topology, valid_signal_paths
from .parts_plant import RUN, SAFE, R, links
from .scratch import draw
from .shape_funnel import scan_delay
from .structured import graft
from .study import BASE

OUT = Path('runs/staged.csv')
ARMS = ('joint', 'staged')
SEEDS = range(15001, 15009)
STEPS = 64
ISLANDS = 4


@dataclass
class Parent:
    rank: tuple
    x: np.ndarray
    policy: np.ndarray | None


def retain(parents):
    # One seat per wiring until the pool runs out of distinct topologies.
    pool, other, seen = [], [], set()
    for p in sorted(parents, key=lambda p: p.rank, reverse=True):
        sig = topology(p.x)
        (other if sig in seen else pool).append(p)
        seen.add(sig)
        if len(pool) == 6:
            break
    return (pool+other)[:6]


def recovery(core, rng, switches):
    """Fit a detector and up to two switch throws on a copy; never retune the core."""
    y = core.copy()
    a = links(y)
    free = list(np.flatnonzero(a[:, 2] == 0))
    if len(free) < 2:
        return y  # Fails full-circuit connectivity, not a discovery parent with hidden taps.
    outputs = list(range(-5, -5-int(y[-1]), -1))
    sources = [0, -1, -2, -3, -4, *outputs]
    for pin in (3, 4):
        src = rng.choice(sources if rng.random() < .5 else (outputs+[-1] if pin == 3 else [-2]))
        a[free.pop(0)] = pin, src, R, rng.uniform(2.35, 3.3)
    for _ in range(switches):
        fixed = np.flatnonzero((a[:, 2] == R) & ~np.isin(a[:, 0], [3, 4]))
        if len(fixed) and rng.random() < .4:
            a[rng.choice(fixed), 2] = RUN
        elif free:
            pins = np.unique(a[:, :2][a[:, :2] > 0])
            a[free.pop(0)] = rng.choice(pins), rng.choice([*pins, *sources]), SAFE, rng.uniform(1.7, 6.)
    return y


def simplify(x, rng):
    y = x.copy()
    a = links(y)
    i = rng.choice(np.flatnonzero(a[:, 2]))
    if a[i, 2] == RUN:
        a[i, 2] = R
    else:
        a[i] = 0
    return y


def cost(x, score):
    # One resistor per switched branch plus the switch itself. No TF targets.
    kinds = links(x)[:, 2]
    return score[2]/100 + .05*np.count_nonzero(kinds) + .25*np.count_nonzero(kinds >= RUN)


def proposals(n, stage, cores, full, rng, extra):
    discovery = stage == 'discovery'
    pool = cores if discovery else full
    u, policies = [], []
    for i in range(DRAWS):
        policy = None if discovery else BASE
        if stage == 'recovery':
            x = recovery(cores[i % len(cores)].x, extra, i % 3 if i < 3 else extra.integers(3))
        elif not pool or i < 4:
            x = draw(n, rng, discovery=True)
            if not discovery:
                x = recovery(x, extra, extra.integers(3))
        else:
            p = pool[(i//2) % len(pool)]
            policy = p.policy
            if i < 20:
                if i % 2 == 0:
                    pair = adjust(p.x, .04, rng)
                x = pair[i % 2]
            elif i < 28 and stage == 'simplify':
                x = simplify(p.x, rng)
            elif 28 <= i < 36:
                edit = graft(p.x, rng, discovery=discovery)
                x = edit[0] if edit else mutate(p.x, rng, discovery=discovery)
            else:
                x = mutate(p.x, rng, discovery=discovery)
        x[-5:-3] = 0.
        u.append(x)
        policies.append(policy)
    u = np.stack(u)
    valid = np.array([valid_signal_paths(x, discovery=discovery) for x in u])
    if discovery:
        a = links(u)
        assert not np.isin(a[:, :, :2], (3, 4)).any() and not (a[:, :, 2] >= RUN).any()
    return u, policies, valid


class Stage(Trial):
    def __init__(self, budget):
        super().__init__()
        self.budget = budget
        self.spent = 0
        self.metrics, self.results, self.verified = {}, {}, {}

    def guide(self, f, u, valid):
        # Leave paired local edits intact; give other proposals an edge-mismatch
        # gradient even before the first stable cycle. No response-shape selection.
        ids = np.flatnonzero(valid)
        ids = ids[(ids < 4) | (ids >= 20)]
        if not len(ids):
            return
        x = physical(u[ids])
        p, w, basis = modal(f, ARCH, x, 4., False)
        ok = p.real.max(axis=1) < 0
        ids = ids[ok]
        stage, delay, merit = scan_delay(p[ok], w[ok], basis[ok], np.array([500e3, 535e3, 465e3]))
        roots = np.isfinite(delay)
        u[ids[roots], -3] = (delay[roots]*1e9-53)/147
        for i, level, value in zip(ids, stage, merit, strict=True):
            self.ranks[i] = (0, level, value)

    def screen(self, ids, metrics, hz, safe, order, short):
        self.metrics = {ids[j]: metrics[j] for j in order}
        # Only explicitly checked designs get a performance rank.
        for i in self.metrics:
            self.ranks[i] = (6, -np.inf)
        chosen = (short+[j for j in order if j not in short])[:self.budget]
        self.spent = len(chosen)
        return chosen

    def discover(self, i, m, hz):
        self.verified[i] = m[0]
        self.ranks[i] = (7, -m[0]-12*band_error(hz))

    def result(self, i, candidate, score):
        self.results[i] = candidate, score
        loss, hz, _, _ = candidate
        self.ranks[i] = (8, -score[0], int(in_band(hz)), -loss-12*band_error(hz))


def evolve(task, *, steps=STEPS):
    seed, arm = task
    banks = [([], []) for _ in range(ISLANDS)]
    rows = []
    for step in range(steps):
        clock = process_time()
        visit, island = divmod(step, ISLANDS)
        cores, full = banks[island]
        n = 2+(seed+island) % 4
        f = 'A'*n
        stage = ('discovery', 'recovery', 'joint', 'simplify')[visit % 4]
        if arm == 'joint' and stage in ('discovery', 'recovery'):
            stage = 'joint'
        if stage == 'recovery' and not cores:
            stage = 'discovery'
        discovery = stage == 'discovery'
        rng, extra = (np.random.default_rng([seed, step, k]) for k in (91, 92))
        u, policies, valid = proposals(n, stage, cores, full, rng, extra)
        # The four nonlinear slots not used in discovery go to the following
        # recovery visit. Both arms have the same 256-replay ceiling per seed.
        trial = Stage(8 if stage == 'recovery' else 4)
        if stage != 'recovery':
            trial.guide(f, u, valid)
        row = batch(seed, f, arm, ARCH, step, u, policies, [], rng, list(map(topology, u)), trace=trial,
                    valid=valid, trial=trial, discovery=discovery, retarget=False, cost=cost)
        candidates = [Parent(rank, u[i], trial.results[i][0][-1] if i in trial.results else policies[i])
                      for i, rank in trial.ranks.items()]
        if discovery:
            cores = retain(cores+candidates)
        else:
            full = retain(full+candidates)
        banks[island] = cores, full
        row.update(island=island, stage=stage, valid=int(valid.sum()), shortlisted=trial.spent,
                   discovered=len(trial.verified), best_core=min(trial.verified.values(), default=None),
                   core_parents=len(cores), switches=int(np.count_nonzero(links(u)[:, :, 2] >= RUN)),
                   detector_links=int(np.isin(links(u)[:, :, :2], (3, 4)).any(axis=2).sum()),
                   refined=trial.checked, disagreements=len(trial.disagree), switched=trial.replays,
                   unresolved=trial.failed, eligible=outcomes(trial), cpu_s=process_time()-clock)
        rows.append(row)
        if (step+1) % 16 == 0:
            print(seed, arm, step+1, 'discovered', sum(r['discovered'] for r in rows),
                  'passes', sum(r['passed'] for r in rows), flush=True)
    return rows


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    pending = remaining(OUT, arms=ARMS, seeds=SEEDS, arch=ARCH, steps=STEPS)
    if pending:
        run(evolve, pending, OUT, 16, append=OUT.exists())
