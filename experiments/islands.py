"""Independent lineages and progressively screened parents for the loaded retest."""
from dataclasses import replace

import numpy as np

from .challenge import CENTER, SCAN, estimates
from .graph import performance
from .study import ERRORS
from .study_plant import Corner, bridge_output, model


class Island:
    def __init__(self, index):
        self.index = index
        self.pool, self.info, self.seen = [], {}, set()
        self.visits = self.stalled = 0
        self.first = None
        self.best = np.inf
        self.progress = ()

    def record(self, row):
        self.visits += 1
        if row['loss'] is not None:
            self.best = min(self.best, row['loss'])
            if self.first is None:
                self.first = self.visits
        row.update(island=self.index, visit=self.visits, nursery=sum('rank' in s for s in self.info.values()))


def allocate(islands, step):
    # A new family gets six more batches after its first eligible circuit.
    # Never remove a family: alternate protected turns with performance turns.
    ready = [s for s in islands if s.first is not None and s.visits-s.first >= 6]
    if len(ready) < 3 or min(s.visits for s in islands) < 12:
        return min(islands, key=lambda s: s.visits)
    if step % 2 == 0:
        return islands[(step//2) % len(islands)]
    return min(ready, key=lambda s: s.best)


def refined(f, arch, x):
    try:
        return np.column_stack(estimates(f, arch, x, duty_points=17)[3:])
    except ERRORS:
        if len(x) == 1:
            return np.full((1, 3), np.nan)
        return np.vstack([refined(f, arch, block) for block in np.array_split(x, 2)])


def switched(f, arch, x, trim, mask):
    corner = Corner(4.)
    amp = model(f, arch, x, corner, False, trim)
    idle = amp.at_idle(target_frequency_hz=CENTER, options=replace(SCAN, harmonics=1500))
    bench = bridge_output(idle, f, arch, x, corner, trim)
    gains = abs(bench.response([6000., 19000., 20000.]))
    values = []
    for j in np.flatnonzero(mask):
        if j == 2:
            z = bench.imd((19e3, 20e3), .2/gains[1:], bandwidth_hz=22e3)
            level, count, value = .2, 2, z.imd_db
        else:
            level = (.5, .84)[j]
            z = bench.distortion(6000., level/gains[0], bandwidth_hz=22e3)
            count, value = 1, z.thd_db
        if (not np.isfinite(value) or z.switching_frequency_hz < 200e3 or z.max_switching_gap_s > 8e-6
                or abs(z.amplitudes[:count]/level-1).max() > .01):
            raise ArithmeticError('unresolved training tone')
        values.append(value)
    return values


def rescore(m):
    m[0] = performance(np.array([m[1]+110, m[2]+100, m[3]+115, 20*np.log10(m[4]/3), 60-m[5]]))


class Trial:
    def observer(self, ids):
        return None
    def __init__(self):
        self.ranks, self.disagree = {}, {}
        self.checked = self.replays = self.failed = 0

    def carriers(self, hz, ids=None):
        # A locked subset of the six mode/load cases can seed further edits.
        for j in np.flatnonzero(hz[:, 0] > 0):
            i = j if ids is None else ids[j]
            self.ranks[i] = (np.count_nonzero(hz[j]) + (0 if ids is None else 3),)

    def refine(self, f, arch, x, ids, m):
        valid = np.flatnonzero(np.isfinite(m).all(axis=1))
        for i, row in zip(ids, m, strict=True):
            if not np.isfinite(row[1:]).all():
                self.ranks.pop(i, None)
            elif not np.isfinite(row[0]):
                tracking, phase, trim = row[6:]
                violation = max(tracking/.01, phase/10, trim/2, .5/trim)
                self.ranks[i] = (6, -violation)
        if not len(valid):
            return
        fine = refined(f, arch, x[ids[valid]])
        self.checked = len(valid)
        for j, values in zip(valid, fine, strict=True):
            i, row = ids[j], m[j]
            self.ranks.pop(i, None)
            if not np.isfinite(values).all():
                row[0] = np.inf
                continue
            mask = abs(row[1:4]-values) > 3.
            if mask.any():
                self.disagree[i] = mask
            row[1:4] = np.maximum(row[1:4], values)
            rescore(row)
            self.ranks[i] = (7, -row[0])

    def verify(self, f, arch, x, i, row):
        if i in self.disagree:
            self.replays += 1
            mask = self.disagree[i]
            try:
                row[1:4][mask] = switched(f, arch, x, row[-1], mask)
            except ERRORS:
                self.failed += 1
                self.ranks.pop(i, None)
                return False
            rescore(row)
        return True

    def nurture(self, island, keep, info, trace, u, policies, sigs, offset, row):
        # Auxiliary parents never enter the eligible pool or the finalist ledger.
        for i, (p, score) in trace.results.items():
            if score[0] <= 1:
                self.ranks.pop(i, None)
            else:
                self.ranks[i] = (8, -score[0], -p[0])
        ranked = sorted(self.ranks, key=self.ranks.get, reverse=True)
        seen = set()
        seats = 1 if keep else 2
        for i in ranked:
            if sigs[i] in seen:
                continue
            seen.add(sigs[i])
            p = trace.results[i][0] if i in trace.results else (np.inf, None, u[i], policies[i])
            info[id(p)] = {'uid': offset+i, 'rank': self.ranks[i], 'feature': trace.features.get(i), 'radius': .04}
            keep.append(p)
            if len(seen) == seats:
                break
        row.update(refined=self.checked, disagreements=len(self.disagree), switched=self.replays,
                   unresolved=self.failed)
        # Restart a stalled, unsuccessful nursery rather than committing the
        # island to the first circuit with a single locked load.
        if not any('rank' not in info[id(p)] and not info[id(p)]['misses'] for p in keep):
            progress = max((info[id(p)].get('rank', (9,)) for p in keep), default=())
            island.stalled = 0 if progress > island.progress else island.stalled+1
            island.progress = max(progress, island.progress)
            if island.stalled >= 5:
                keep.clear()
                island.progress, island.stalled = (), 0
