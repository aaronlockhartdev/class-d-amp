"""Protected, fixed-budget maturation of connected edits on independent islands."""
from dataclasses import dataclass

import numpy as np

from .islands import Trial
from .loaded import band_error
from .parts import bounds, valid_signal_paths
from .parts_plant import PINS, C, R, links


def graft(x, rng, *, discovery=False):
    """Connect two or three distinct pins through a junction. No intermediate DC test."""
    a = links(x)
    free = np.flatnonzero(a[:, 2] == 0)
    if len(free) < 2:
        return None
    used = set(a[a[:, 2] != 0, :2].ravel())
    spare = sorted(set(range(5, PINS+1))-used)
    for _ in range(6):
        hub = rng.choice(spare or list(range(5, PINS+1)))
        ends = sorted((used | {-1, 0})-{hub})
        # Stratify by the available value range, not by a particular transfer function.
        wide = sorted(set(ends) & {-1, 0, *range(5, PINS+1)})
        if rng.random() < .5:
            ends = wide
        count = rng.integers(2, min(3, len(ends), len(free))+1)
        slots = rng.choice(free, count, replace=False)
        y = x.copy()
        b = links(y)
        b[slots, 0] = hub
        b[slots, 1] = rng.choice(ends, count, replace=False)
        b[slots, 2] = rng.choice([R, C], count)
        lo, hi = bounds(b[slots])
        # Mix independent log-uniform draws with a common impedance scale.
        scale = rng.random() if rng.random() < .5 else rng.random(count)
        b[slots, 3] = lo+(hi-lo)*np.where(b[slots, 2] == C, 1-scale, scale)
        if valid_signal_paths(y, discovery=discovery):
            return y, 5+4*slots
    return None


@dataclass
class Start:
    uid: int
    x: np.ndarray
    policy: np.ndarray
    added: np.ndarray
    rank: tuple


def probes(start, rng):
    """Six paired differences, including every new part and delay."""
    x = start.x
    coords = np.r_[start.added, len(x)-3]
    rest = np.setdiff1d(np.r_[0, 1, 5+4*np.flatnonzero(links(x)[:, 2])], coords)
    coords = np.r_[coords, rng.choice(rest, 6-len(coords), replace=False)]
    lo, hi = np.zeros_like(x), np.ones_like(x)
    links(lo)[:, 3], links(hi)[:, 3] = bounds(links(x))
    for k in coords:
        step = .15 if k in start.added else .012 if k in (0, 1, len(x)-3) else .025
        for sign in (-1, 1):
            y = x.copy()
            y[k] = np.clip(x[k]+sign*step, lo[k], hi[k])
            yield y


def guided(center, samples, quality):
    """Combine improving finite differences in their own scaled coordinates."""
    best = max(range(len(samples)), key=quality.__getitem__)
    delta = np.zeros_like(center)
    for i in range(0, len(samples), 2):
        j = i if quality[i] > quality[i+1] else i+1
        if quality[j] > quality[-1] and quality[i] != quality[i+1]:
            delta += samples[j]-center
    # Include the unmodified edit and best actual probe as controls. All must
    # pass the ordinary screens again before entering selection.
    yield center
    if quality[best] > quality[-1]:
        yield samples[best]
    if np.count_nonzero(delta) >= 2:
        yield center+delta
        yield center+.5*delta


class Workshop(Trial):
    def __init__(self, pending, n):
        super().__init__()
        self.pending, self.n = pending, n
        self.start, self.moves = pending.pop(n, (None, []))
        self.new, self.parents, self.margins, self.cost = {}, {}, {}, {}
        self.probing, self.mature = [], []

    def prepare(self, u, policies, origins, ops, valid, rng):
        # Even indices only: delay must not be re-aimed between paired probes.
        for i in range(4, 28, 2):
            result = graft(u[i], rng)
            if result is not None:
                u[i], self.new[i] = result
                ops[i], valid[i] = 'graft', True
        if self.start:
            for i, y in zip(range(32, 56, 2), probes(self.start, rng), strict=True):
                self.probing.append(i)
                self.install(i, y, self.start, 'probe', u, policies, origins, ops, valid)
        for i, (y, start) in zip(range(56, 64, 2), self.moves, strict=False):
            self.mature.append(i)
            op = 'mature' if i == 56 else 'best-step' if i == 58 else 'guided'
            self.install(i, y, start, op, u, policies, origins, ops, valid)

    def install(self, i, y, start, op, u, policies, origins, ops, valid):
        u[i], policies[i], origins[i], ops[i] = y.copy(), start.policy, None, op
        self.parents[i] = str(start.uid)
        valid[i] = valid_signal_paths(y)

    def observer(self, ids):
        def observe(keep, rows):
            for i, r in zip(ids[keep], rows, strict=True):
                # Last attempted load, not a fabricated margin for skipped loads.
                self.margins[i] = 1-r[3] if np.isfinite(r[3]) else -np.inf
        return observe

    def carriers(self, hz, ids=None):
        super().carriers(hz, ids)
        for j, values in enumerate(hz):
            i = j if ids is None else ids[j]
            if i in self.ranks:
                self.ranks[i] = (self.ranks[i][0], self.margins[i])
            elif np.isfinite(self.margins.get(i, -np.inf)):
                self.ranks[i] = (0, self.margins[i])
            if ids is None and values.min() > 0:
                self.cost[i] = 12*band_error(values)

    def refine(self, f, arch, x, ids, m):
        super().refine(f, arch, x, ids, m)
        for j, i in enumerate(ids):
            if i in self.new or i in self.probing:
                # Rank inside the workshop only. No replay seat or parent yet.
                if np.isfinite(m[j, 0]):
                    self.ranks[i] = (7, -m[j, 0]-self.cost[i])
                m[j, 0] = np.inf

    def finish(self, u, policies, offset, row, trace):
        def rank(i):
            return self.ranks.get(i, ())

        moves = []
        if self.start:
            samples = [u[i] for i in self.probing]
            quality = [rank(i) for i in self.probing]+[self.start.rank]
            moves = [(y, self.start) for y in guided(self.start.x, samples, quality)]
        ready = [i for i in self.new if rank(i)]
        start = None
        if ready:
            i = max(ready, key=rank)
            start = Start(offset+i, u[i].copy(), policies[i], self.new[i], rank(i))
        self.pending[self.n] = start, moves
        row.update(grafts=len(self.new), developing=len(ready), screened=sum(rank(i)[0] == 7 for i in ready),
                   probes=len(self.probing), mature=len(self.mature),
                   promoted=sum(i in trace.results for i in self.mature))
        for i in (*self.new, *self.probing):
            self.ranks.pop(i, None)
