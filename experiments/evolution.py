"""Paired, no-donor comparison of search policies on the same electrical problem."""
import csv
import multiprocessing
from pathlib import Path
from time import process_time

import numpy as np

from . import islands, loaded
from .challenge import CENTER, in_band
from .generation import run
from .graph import batch
from .parts import ARCH, bounds, connected, proposals, retain, topology
from .parts_plant import PINS, C, R, links
from .scratch import DRAWS, STEPS, draw
from .study import BASE

ARMS = ('control', 'diversity', 'local', 'combined')
SEEDS = range(12001, 12009)
OUT = Path('runs/evolution.csv')


def edit(x, donor, rng, *, wide=False):
    """Change a small neighborhood, without assuming a signal flow or stage order."""
    y = x.copy()
    a = links(y)
    used, free = np.flatnonzero(a[:, 2]), np.flatnonzero(a[:, 2] == 0)
    i = rng.choice(used)
    pins = a[:, :2]
    spare = sorted(set(range(5, PINS+1))-set(pins.ravel()))
    junctions = sorted(set(range(5, PINS+1)) & set(pins.ravel()))
    op = rng.choice(['weak', 'parallel', 'series', 'split', 'merge', 'exchange', 'scale'])
    if op == 'exchange' and donor is not None:
        # Exchange all incident branches at one passive node, not arbitrary slot numbers.
        pin = rng.choice(pins[pins > 0])
        b = links(donor)
        graft = b[(b[:, :2] == pin).any(axis=1)]
        a[(pins == pin).any(axis=1)] = 0
        slots = np.flatnonzero(a[:, 2] == 0)
        if not 0 < len(graft) <= len(slots):
            return x, 'unchanged'
        a[slots[:len(graft)]] = graft
    elif op == 'merge' and junctions:
        node = rng.choice(junctions)
        dest = rng.choice(pins[(pins > 0) & (pins != node)])
        pins[pins == node] = dest
        a[pins[:, 0] == pins[:, 1]] = 0
    elif op == 'scale':
        # Local impedance scaling, approximately preserving RC products.
        pin = rng.choice(pins[pins > 0])
        mask = (pins == pin).any(axis=1)
        cap = a[mask, 2] == C
        limits = bounds(a[mask]) if wide else (np.where(cap, -12, 1.7), np.where(cap, -7, 7))
        a[mask, 3] = np.clip(a[mask, 3]+rng.uniform(-.25, .25)*np.where(cap, -1, 1), *limits)
    elif op in ('weak', 'parallel') and len(free):
        if op == 'weak':
            a[free[0]] = rng.choice(pins[pins > 0]), rng.integers(-4-int(x[-1]), PINS+2*int(x[-1])+1), R, 6.8
        else:
            kind, value = (C, rng.uniform(-12, -9)) if rng.random() < .5 else (R, rng.uniform(3, 6))
            a[free[0]] = *pins[i], kind, value
    elif op in ('series', 'split') and len(free) and spare:
        node = spare[0]
        pin = rng.choice(pins[i][pins[i] > 0])
        move = np.flatnonzero((pins == pin).any(axis=1))
        subset = [i] if op == 'series' else rng.choice(move, rng.integers(1, len(move)+1), replace=False)
        pins[subset] = np.where(pins[subset] == pin, node, pins[subset])
        a[free[0]] = pin, node, R, rng.uniform(1.7, 4.)
    else:
        return x, 'unchanged'
    if not connected(y) or np.array_equal(y, x):
        return x, 'unchanged'
    return y, str(op)


def neighbors(x, radius, rng):
    """Opposite coordinate steps in value space. Never touch pin or kind genes."""
    a = links(x)
    index = rng.choice([0, 1, len(x)-5, len(x)-4, len(x)-3, *(5+4*np.flatnonzero(a[:, 2]))])
    lo, hi = 0., 1.
    if 2 <= index < len(x)-5:
        lo, hi = (-12., -7.) if x[index-1] == C else (1.7, 7.)
    pair = np.stack((x, x))
    pair[:, index] = np.clip(x[index]+np.array([-radius, radius]), lo, hi)
    return pair


def behavior(hz, safe, m):
    # Fixed scales in physical units, not population percentiles or preferred directions.
    return np.array([hz[0]/25000, (hz[2]-hz[0])/5000, safe[0]/50000,
                     (safe[2]-safe[0])/10000, m[6]/.002, m[7]/2, np.log2(m[8])/.2,
                     (m[2]-m[1])/4, np.log2(m[4])])


def distance(v, others):
    return min((np.linalg.norm(np.clip(v-w, -3, 3)) for w in others), default=0.)


class Trace:
    def __init__(self, diverse, parents, budget=None, mature=()):
        self.budget = budget
        self.mature = mature
        self.metrics = {}
        self.spent = 0
        self.diverse = diverse
        self.parents = parents
        self.features = {}
        self.results = {}
        self.status = ['-']*DRAWS

    def screen(self, ids, metrics, hz, safe, order, short):
        for j in order:
            i = ids[j]
            self.features[i] = behavior(hz[j], safe[j], metrics[j])
            self.metrics[i] = metrics[j]
            self.status[i] = 'v'
        if self.diverse and len(order) > 4 and self.parents:
            # Spend one existing replay slot on the most distinct viable response.
            options = [j for j in order if j not in short[:3]]
            short[3] = max(options, key=lambda j: distance(self.features[ids[j]], self.parents))
        if self.budget is not None:
            # Reserve two opportunities per remaining batch. Spend extra only
            # for signals distinct from both the existing parents and shortlist.
            short = short[:min(2, self.budget)]
            known = self.parents+[self.features[ids[j]] for j in short]
            for j in order:
                if len(short) >= min(8, self.budget):
                    break
                if j not in short and distance(self.features[ids[j]], known) >= 2.:
                    short.append(j)
                    known.append(self.features[ids[j]])
        if self.mature and len(short) >= 2 and not any(ids[j] in self.mature for j in short):
            # Give one newly matured structure a nonlinear test without displacing the leader.
            for j in order:
                if ids[j] in self.mature and in_band(hz[j]):
                    short[-1] = j
                    break
        self.spent = len(short)
        for j in short:
            self.status[ids[j]] = 's'
        return short

    def result(self, i, candidate, score):
        self.results[i] = candidate, score
        self.status[i] = str(score[0])


def select(pool, info, step, combined, *, ranged=False):
    """Two elites, a protected structural innovation, then farthest-first niches."""
    def penalty(hz):
        return loaded.band_error(hz) if ranged else max(abs(np.log2(hz/CENTER)))
    ranked = sorted(pool, key=lambda p: p[0]+12*penalty(p[1]))
    feasible = [p for p in ranked if not info[id(p)]['misses']]
    keep = sorted((p for p in feasible if in_band(p[1])), key=lambda p: p[0])[:2] or feasible[:1]
    if combined:
        near = [p for p in ranked if info[id(p)]['misses'] == 1 and step-info[id(p)]['born'] < 4]
        if near:
            keep.append(near[0])
    remaining = [p for p in feasible if all(p is not q for q in keep)]
    signatures = {topology(p[2]) for p in keep}
    young = [p for p in remaining if info[id(p)]['novel'] and step-info[id(p)]['born'] < 4
             and topology(p[2]) not in signatures]
    if young:
        # Oldest first so that a new mutation can develop for several generations.
        protected = min(young, key=lambda p: info[id(p)]['born'])
        keep.append(protected)
        remaining = [p for p in remaining if p is not protected]
    while remaining and len(keep) < 6:
        known = [info[id(p)]['feature'] for p in keep]
        j = max(range(len(remaining)), key=lambda i: distance(info[id(remaining[i])]['feature'], known))
        keep.append(remaining.pop(j))
    return keep


def evolve(task, *, steps=STEPS, families=False, structured=False):
    seed, arm = task
    unified = arm in loaded.ARMS
    arch = loaded.ARCH if unified else ARCH
    diverse = unified or arm in ('diversity', 'combined')
    local = unified or arm in ('local', 'combined')
    combined = unified or arm == 'combined'
    budget = 4*steps
    pool, rows, info, seen = [], [], {}, set()
    radius = .04
    if structured:
        from .structured import Workshop
        if not unified:
            raise ValueError('structured mode requires the loaded plant')
        families = True
    teams = [islands.Island(i) for i in range(4)] if families else []
    pending = [{} for _ in teams]
    for step in range(steps):
        clock = process_time()
        visit, trial = step, None
        if families:
            team = islands.allocate(teams, step)
            pool, info, seen = team.pool, team.info, team.seen
            visit, trial = team.visits, islands.Trial()
        rng = np.random.default_rng([seed, step, 91])
        wire = np.random.default_rng([seed, step, 92])
        extra = np.random.default_rng([seed, step, 93])
        rotation = visit+team.index if families else step
        n = int(pool[0][2][-1]) if pool else 2+(rotation+seed) % 4
        if pool and visit % 5 == 4:
            n = int(rng.choice([k for k in (n-1, n+1) if 2 <= k <= 5]))
        u, policies, origins = proposals(n, step, DRAWS, pool, None, BASE, 'fresh', draw, rng, wire, loaded=unified)
        ops = ['new' if j is None else ('wire' if topology(pool[j][2]) != topology(x) else 'value')
               for j, x in zip(origins, u, strict=True)]
        co = [None]*DRAWS
        eligible = [j for j, p in enumerate(pool) if p[2][-1] == n]
        if diverse and eligible:
            for i in range(5, 29, 2):
                j = extra.choice(eligible)
                others = [k for k in eligible if k != j]
                k = extra.choice(others) if others else None
                x, op = edit(pool[j][2], None if k is None else pool[k][2], extra, wide=structured)
                if op != 'unchanged':
                    u[i], policies[i], origins[i], ops[i] = x, pool[j][3], j, op
                    if op == 'exchange':
                        co[i] = k
        if local and eligible:
            # Even rows bypass graph.batch's carrier retargeting. Sixteen trials, not extra evaluations.
            for i in range(32, DRAWS, 4):
                j = eligible[((i-32)//4) % len(eligible)]
                pair = (loaded.adjust(pool[j][2], info[id(pool[j])]['radius'], extra) if unified
                        else neighbors(pool[j][2], radius, extra))
                for k, x in zip((i, i+2), pair, strict=True):
                    u[k], policies[k], origins[k], ops[k] = x, pool[j][3], j, 'local'
        valid = loaded.prepare(u, ops, extra) if unified else None
        if structured:
            trial = Workshop(pending[team.index], n)
            trial.prepare(u, policies, origins, ops, valid, extra)
        sigs = list(map(topology, u))
        trace = Trace(diverse, [v['feature'] for v in info.values() if v['feature'] is not None],
                      mature=trial.mature if structured else (),
                      budget=budget-2*(steps-step-1) if unified else None)
        candidates = [p for p in pool if 'rank' not in info[id(p)]]
        u = np.array(u)
        row = batch(seed, 'A'*n, arm, arch, step, u, policies, candidates, rng, sigs,
                    trace=trace, valid=valid, trial=trial)
        if unified:
            budget -= trace.spent
            row.update(valid=int(valid.sum()), shortlisted=trace.spent, eligible=loaded.outcomes(trace))
        improved = set()
        for i, (p, score) in trace.results.items():
            if score[0] == 1 and combined:
                candidates.append(p)
            elif score[0]:
                continue
            info[id(p)] = {'uid': step*DRAWS+i, 'born': visit, 'misses': score[0], 'feature': trace.features[i],
                           'novel': (origins[i] is not None or (structured and i in trial.mature))
                           and sigs[i] not in seen}
            seen.add(sigs[i])
            if ops[i] == 'local' and not score[0] and p[0] < pool[origins[i]][0]:
                improved.add(origins[i])
        if unified:
            # Unreplayed trials are not evidence about the local step size.
            for j in {origins[i] for i in trace.results if ops[i] == 'local'}:
                state = info[id(pool[j])]
                state['radius'] = np.clip(state['radius']*(1.2 if j in improved else .9), .002, .15)
            for i, (p, _) in trace.results.items():
                if id(p) in info:
                    j = origins[i]
                    inherited = j is not None and sigs[i] == topology(pool[j][2])
                    info[id(p)]['radius'] = info[id(pool[j])]['radius'] if inherited else .04
        elif 'local' in ops:
            radius = np.clip(radius*(1.2 if improved else .9), .002, .15)

        ids = {j: str(info[id(p)]['uid']) for j, p in enumerate(pool)}
        ids[None] = '-'
        parents = trial.parents if structured else {}
        lineage = ' '.join(f'{parents.get(i, ids[origins[i]])}:{ids[co[i]]}:{ops[i]}:{trace.status[i]}'
                           for i in range(DRAWS))
        row['winner'] = next((step*DRAWS+i for i, (p, score) in trace.results.items()
                              if not score[0] and in_band(p[1]) and p[0] == row['loss']), None)
        pool = select(candidates, info, visit, combined, ranged=unified) if diverse else retain(candidates)
        if structured:
            trial.finish(u, policies, step*DRAWS, row, trace)
        if families:
            trial.nurture(team, pool, info, trace, u, policies, sigs, step*DRAWS, row)
        info = {id(p): info[id(p)] for p in pool}
        if families:
            team.pool, team.info = pool, info
            team.record(row)
        features = [v['feature'] for v in info.values() if v['feature'] is not None]
        distances = [distance(v, [w]) for i, v in enumerate(features) for w in features[:i]]
        row.update(lineage=lineage, parents=' '.join(str(v['uid']) for v in info.values()),
                   diversity=np.mean(distances) if distances else 0., topologies=len(set(sigs)),
                   near=sum(v.get('misses', 0) for v in info.values()), cpu_s=process_time()-clock)
        rows.append(row)
        if families and (step+1) % 16 == 0:
            print(seed, arm, step+1, 'visits', [t.visits for t in teams],
                  'best', [round(float(t.best), 2) for t in teams], flush=True)
    return rows


def remaining(path, *, arms=ARMS, seeds=SEEDS, arch=ARCH, steps=None):
    if steps is None:
        steps = STEPS
    tasks = [(s, a) for s in seeds for a in arms]
    count = 0
    if path.exists():
        with path.open(newline='') as file:
            for r in csv.DictReader(file):
                i, step = divmod(count, steps)
                if (i >= len(tasks) or (int(r['seed']), r['arm']) != tasks[i] or int(r['step']) != step
                        or r['arch'] != arch or int(r['draws']) != DRAWS or not r.get('cpu_s')):
                    raise ValueError('invalid evolution checkpoint')
                count += 1
    if count % steps:
        raise ValueError('partial evolution population')
    return tasks[count//steps:]


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    pending = remaining(OUT)
    if pending:
        run(evolve, pending, OUT, 14, append=OUT.exists())
