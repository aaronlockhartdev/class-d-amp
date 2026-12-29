"""Batched ask/tell search. Nothing here imports a simulator backend."""
from dataclasses import dataclass

import cma
import moocore
import numpy as np
from pymoo.algorithms.moo.gde3 import GDE3
from pymoo.algorithms.moo.moead import ParallelMOEAD
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.problem import Problem as PymooProblem
from pymoo.core.termination import NoTermination
from pymoo.decomposition.tchebicheff import Tchebicheff
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.selection.tournament import TournamentSelection

from .screen import DEFAULT_OBJECTIVES, IDLE_SPREAD, Evaluation, Problem
from .study import METHODS


def scores(result, scales):
    """Finite search inputs. Missing data must never create a feasible individual."""
    lo, hi = np.array(list(scales.values())).T
    values = np.column_stack([result.objectives[k] for k in scales])
    violations = np.column_stack(list(result.constraints.values()))
    cv = np.where(np.isfinite(violations), np.maximum(violations, 0), 1.).sum(axis=1)
    cv += ~np.isfinite(values).all(axis=1)
    scaled = (values - lo) / (hi - lo)
    scaled[cv > 0] = 1.
    return scaled, cv


@dataclass
class Front:
    """Unique feasible, non-dominated objective vectors across *all* generations."""
    points: np.ndarray
    values: np.ndarray

    def update(self, x, f):
        if not len(x):
            return
        points = np.vstack((self.points, x))
        values = np.vstack((self.values, f))
        keep = moocore.is_nondominated(values)
        self.points, self.values = points[keep], values[keep]
        return keep

    @property
    def hypervolume(self):
        # Rows outside the common reference box are still archived.
        inside = self.values[(self.values < 1.).all(axis=1)]
        return moocore.hypervolume(inside, ref=np.ones(self.values.shape[1])) if len(inside) else 0.

    def shortlist(self, size):
        return self.points[self.select(size)]

    def select(self, size):
        """Indices preserve screen identity through adaptive selection."""
        if size <= 0 or size >= len(self.points):
            return np.arange(min(max(size, 0), len(self.points)))
        priority = np.prod(np.maximum(1. - self.values, 0.), axis=1)
        distance = np.full(len(self.points), np.inf)
        chosen = []
        for _ in range(size):
            i = priority.argmax()
            chosen.append(i)
            distance = np.minimum(distance, np.linalg.norm(self.values - self.values[i], axis=1))
            priority = distance
            priority[chosen] = -1.
        return np.asarray(chosen)


def _tournament(pop, pairs, random_state, **kwargs):
    # pymoo 0.6.2's NSGA-III tie-break for equally infeasible parents loses the seed.
    a, b = pairs.T
    cv = pop.get("CV")[:, 0]
    first = (cv[a] < cv[b]) | ((cv[a] == cv[b]) & (random_state.random(len(a)) < .5))
    return np.where(first, a, b)[:, None]


class Search:
    """One order/family/seed. Ask once, evaluate the full batch, then tell in row order."""

    def __init__(self, problem: Problem, method: str, *, population=64, seed=229):
        self.problem = problem
        space = problem.space
        if not space.dimension:
            raise ValueError("a search requires at least one variable parameter")
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}")
        if population < 16 or population & (population-1) or seed < 0:
            raise ValueError("use a power-of-two population >= 16 and a nonnegative seed")
        self.space, self.method, self.seed = space, method, seed
        self.population = population
        self.scales = problem.scales
        self.physical = np.empty((0, len(self.scales)))
        self.indices = np.empty(0, dtype=int)
        self.names = tuple(self.scales)
        n = len(self.names)
        self.front = Front(np.empty((0, space.dimension)), np.empty((0, n)))
        self.generation = self.passed = 0
        self._pending = None
        self._net = space.sobol(population.bit_length()-1, seed)
        if method in ("sobol", "cmaes"):
            return
        if method in ("nsga3", "moead"):
            rng = np.random.default_rng(seed)
            directions = np.vstack((np.eye(n), rng.dirichlet(np.ones(n), population-n)))
        if method == "moead":
            # One child per neighborhood: pymoo flattens SBX children in child-major order.
            algorithm = ParallelMOEAD(directions, n_neighbors=min(20, population//2),
                                      crossover=SBX(n_offsprings=1, prob=1., eta=20),
                                      decomposition=Tchebicheff(), sampling=self._net)
        elif method == "nsga3":
            algorithm = NSGA3(directions, sampling=self._net, selection=TournamentSelection(func_comp=_tournament))
        else:
            cls = NSGA2 if method == "nsga2" else GDE3
            algorithm = cls(pop_size=population, sampling=self._net)
        problem = PymooProblem(n_var=space.dimension, n_obj=n, n_ieq_constr=int(method != "moead"), xl=0., xu=1.)
        self._algorithm = algorithm.setup(problem, seed=seed, termination=NoTermination())

    def ask(self):
        if self._pending is not None:
            raise RuntimeError("tell the previous batch before asking again")
        start = self.generation * self.population
        if self.method == "sobol":
            if start == len(self._net):
                self._net = self.space.sobol(start.bit_length(), self.seed)
            x = self._net[start:start+self.population]
        elif self.method == "cmaes":
            x = self._net if not start else np.vstack([es.ask() for es in self._strategies])
        else:
            self._batch = self._algorithm.ask()
            x = self._batch.get("X")
        if x.shape != (self.population, self.space.dimension):
            raise RuntimeError("algorithm did not supply the full evaluation budget")
        self._pending = x.copy()
        return x.copy()

    def tell(self, points, result: Evaluation):
        if self._pending is None or not np.array_equal(points, self._pending):
            raise ValueError("tell requires the outstanding batch in its original order")
        if set(result.objectives) != set(self.names) or result.feasible.shape != (self.population,):
            raise ValueError("evaluation does not match the search population or corner count")
        f, cv = scores(result, self.scales)
        if self.method in ("cmaes", "moead"):
            # Both optimizers lack native constraints. Map feasible coordinates into
            # (0,1); any violation is worse in every direction, even before first success.
            bounded = .5 + np.arctan(f - .5)/np.pi
            bounded[cv > 0] = 1. + cv[cv > 0, None]
            if self.method == "cmaes":
                self._cma_update(points, bounded)
            else:
                self._batch.set("F", bounded)
        elif self.method != "sobol":
            self._batch.set("F", f, "G", cv[:, None])
        if self.method not in ("sobol", "cmaes"):
            self._algorithm.tell(infills=self._batch)
        rows = np.flatnonzero(cv == 0)
        if len(rows):
            keep = self.front.update(self._pending[rows], f[rows])
            physical = np.column_stack([result.objectives[k][rows] for k in self.names])
            self.physical = np.vstack((self.physical, physical))[keep]
            self.indices = np.concatenate((self.indices, self.generation*self.population + rows))[keep]
        self.passed += len(rows)
        self.generation += 1
        self._pending = None
        return f, cv

    def _cma_update(self, x, bounded):
        # Equal budgets for balanced, distortion, gain and margin preferences.
        weights = np.ones((4, len(self.names)))
        if self.problem.resolved_objectives in (DEFAULT_OBJECTIVES, (*DEFAULT_OBJECTIVES, IDLE_SPREAD)):
            weights[1, :2] = 4.
            weights[2, 2] = 8.
            weights[3, 3:5] = 4.
        else:
            for i in range(1, 4):
                weights[i, (i-1) % len(self.names)] = 1. + 3*i
        if not self.generation:
            self._strategies = []
            seeds = np.random.SeedSequence(self.seed).generate_state(len(weights))
            for w, seed in zip(weights, seeds, strict=True):
                center = x[(bounded @ w).argmin()]
                self._strategies.append(cma.CMAEvolutionStrategy(center, .15, {
                    "popsize": self.population//4, "bounds": [0, 1], "verbose": -9,
                    "randn": np.random.RandomState(seed).randn, "seed": np.nan,
                }))
        else:
            for i, es in enumerate(self._strategies):
                rows = slice(i*es.popsize, (i+1)*es.popsize)
                es.tell(x[rows], bounded[rows] @ weights[i])
