"""Keep behavior niches alongside a cross-architecture, order-aware Pareto set."""
import json

import moocore
import numpy as np

from .search import Front, scores
from .study import space_spec


class Archive:
    """One fidelity and plant set. Do not mix nominal and worst-corner scores."""

    def __init__(self, problem):
        self.scales = problem.scales
        self.names = tuple(self.scales)
        self.fronts = {}
        self.elites = {}

    def update(self, space, points, result):
        if set(result.objectives) != set(self.names):
            raise ValueError("incompatible archive objectives")
        f, cv = scores(result, self.scales)
        ok = cv == 0
        front = self.fronts.setdefault(space, Front(points[:0], f[:0]))
        front.update(points[ok], f[ok])
        self.niches(space, points, result, f, cv)
        return f, cv

    def niches(self, space, points, result, f, cv):
        # Consider even globally dominated candidates: a quieter neighborhood may
        # be useful for refinement or recovery despite weaker nominal performance.
        d = result.diagnostics
        for i in np.flatnonzero(cv == 0):
            key = (space, int(d["idle_hz"][i] // 25000), int(np.floor(d["stable_modulation"][i]*50 + 1e-10)),
                   bool(d["stable_competitor"][i]))
            quality = (np.prod(np.maximum(1.-f[i], 0.)), -np.sum(f[i]))
            if key not in self.elites or quality > self.elites[key][0]:
                self.elites[key] = quality, points[i].copy(), f[i].copy()

    def merge(self, other):
        if self.names != other.names or self.scales != other.scales:
            raise ValueError("incompatible archive objectives")
        for space, front in other.fronts.items():
            if space in self.fronts:
                self.fronts[space].update(front.points, front.values)
            else:
                self.fronts[space] = front
        for key, elite in other.elites.items():
            if key not in self.elites or elite[0] > self.elites[key][0]:
                self.elites[key] = elite

    def centers(self, space, count):
        """Start with the best niche, then spread across the front and niches."""
        niches = [item for key, item in self.elites.items() if key[0] == space]
        if not niches:
            return np.empty((0, space.dimension))
        niches.sort(key=lambda e: e[0], reverse=True)
        front = self.fronts[space]
        x = np.vstack(([e[1] for e in niches], front.points))
        f = np.vstack(([e[2] for e in niches], front.values))
        idx = np.sort(np.unique(x, axis=0, return_index=True)[1])
        return Front(x[idx], f[idx]).shortlist(count)

    def rows(self):
        """Minimize realized order as well as performance, without pruning niches."""
        designs = {}
        lo, hi = np.array([self.scales[k] for k in self.names]).T
        for space, front in self.fronts.items():
            for x, f in zip(front.points, front.values, strict=True):
                designs[space, tuple(x)] = (f, None)
        for (space, *cell), (_, x, f) in self.elites.items():
            designs[space, tuple(x)] = (f, cell)
        if not designs:
            return []
        costs = np.array([[space.order, *f] for (space, _), (f, _) in designs.items()])
        keep = moocore.is_nondominated(costs, keep_weakly=True)
        rows = []
        specs = {space: json.dumps(space_spec(space)) for space in self.fronts}
        for ((space, x), (f, cell)), pareto in zip(designs.items(), keep, strict=True):
            rows.append({"order": space.order, "feedback": space.feedback, "pareto": bool(pareto),
                         "architecture": specs[space],
                         "cell": json.dumps(cell) if cell else "", **dict(zip(self.names, f*(hi-lo)+lo, strict=True)),
                         "coordinates": json.dumps(x)})
        return rows
