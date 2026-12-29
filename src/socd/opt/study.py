"""Serializable search plans and local, checkpoint-backed runs."""
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from threading import Lock

from socd.sim import SolverOptions

from ._shorthand import legacy_reference
from .architecture import Architecture
from .controller import (
    ComplexPolePair,
    ComplexZeroPair,
    Controller,
    Range,
    RealPole,
    RealZero,
    degree,
)
from .execution import Resources
from .loads import Plant
from .screen import DEFAULT_OPTIONS, Measurements, Objective, Problem, Requirements
from .space import Space

METHODS = ("sobol", "nsga2", "nsga3", "moead", "gde3", "cmaes")
SCORING = "slew-64-min-500us"


def _space(spec):
    if "order" in spec:
        return Space(**{"reference": "comparator", **spec})
    if spec.get("shorthand", True):
        feedback = spec["feedback"]
        reference = spec["paths"][0]["reference"] if "paths" in spec else spec.get("reference")
        return Architecture(feedback, reference=reference or legacy_reference(feedback))
    # JSON loses object identity. Reattach shared, unnamed ranges by their saved slots.
    slots = iter(spec["_slots"])
    params = {name: Range(**bounds) for name, bounds, _ in spec["parameters"]}

    def value():
        slot = next(slots)
        return params[slot] if isinstance(slot, str) else slot

    def root(r, real, pair):
        args = {"right_half_plane": r["right_half_plane"]}
        return pair(value(), value(), **args) if "q" in r else real(value(), **args)

    paths = []
    for path in spec["paths"]:
        p = Controller(poles=[root(r, RealPole, ComplexPolePair) for r in path["poles"]],
                       zeros=[root(r, RealZero, ComplexZeroPair) for r in path["zeros"]],
                       gain=value(), sensor=path["sensor"], reference=path["reference"], taps=path["taps"])
        paths.append(p)
        for _ in range(len(p.taps) * (degree(p.poles) + 1)):
            next(slots)
    if spec["bare"]:
        return Architecture.transfer(replace(paths[0], sensor="voltage"))
    return Architecture.from_paths(*paths, links=spec["links"])


def _problem(spec):
    return Problem(_space(spec["space"]), [Objective(**o) for o in spec["objectives"]],
                   Requirements(**spec["requirements"]), Measurements(**spec["measurements"]),
                   [Plant(**p) for p in spec["plants"]])


def _save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


@dataclass(frozen=True)
class Study:
    """One problem, independent searches, increasing cumulative budgets per search."""
    problem: Problem
    methods: tuple[str, ...] = ("nsga2",)
    seeds: tuple[int, ...] = (229,)
    budgets: tuple[int, ...] = (512,)
    population: int = 64
    verify: int = 0
    simulate: int = 0
    options: SolverOptions = DEFAULT_OPTIONS

    def __post_init__(self):
        if not isinstance(self.problem, Problem) or not isinstance(self.options, SolverOptions):
            raise TypeError("supply a Problem and SolverOptions")
        if not self.problem.space.dimension:
            raise ValueError("a search needs at least one free parameter")
        for key in ("methods", "seeds", "budgets"):
            seq = tuple(getattr(self, key))
            if not seq or len(seq) != len(set(seq)):
                raise ValueError(f"expected nonempty, distinct {key}")
            object.__setattr__(self, key, seq)
        if not set(self.methods) <= set(METHODS):
            raise ValueError(f"choose methods from {METHODS}")
        if any(type(n) is not int or n < 0 for n in (*self.seeds, *self.budgets, self.population,
                                                      self.verify, self.simulate)):
            raise ValueError("use nonnegative integer seeds and counts")
        if self.population < 16 or self.population & (self.population - 1):
            raise ValueError("population must be a power of two >= 16")
        if (self.budgets != tuple(sorted(self.budgets)) or not self.budgets[0]
                or any(n % self.population for n in self.budgets)):
            raise ValueError("budgets must be increasing positive multiples of population")
        if self.simulate > self.verify:
            raise ValueError("simulate cannot exceed verify")

    @property
    def jobs(self):
        return {f"{method}-{seed}": (method, seed) for seed in self.seeds for method in self.methods}

    @property
    def evaluations(self):
        return self.budgets[-1] * len(self.jobs)

    def _workers(self, workers, resources):
        cuda = self.options.backend == "cuda"
        if resources is not None:
            if workers is not None or not isinstance(resources, Resources):
                raise ValueError("supply either workers or a Resources instance")
            if bool(resources.gpu_streams) != cuda:
                raise ValueError("gpu_streams must match the study backend")
            return resources
        if workers is None:
            return 4 if cuda else 1
        if type(workers) is not int or workers < 1 or (not cuda and workers != 1):
            raise ValueError("use positive workers; concurrent searches require CUDA")
        return workers

    def run(self, directory, *, backend=None, workers=None, resources=None, progress=None):
        """Create a new directory. Use Run.open(directory).resume() after interruption."""
        from . import benchmark  # noqa: F401 - check optional dependencies before creating the directory
        from .run import Run

        if backend is None and isinstance(resources, Resources):
            backend = "cuda" if resources.gpu_streams else "cpu"
        study = replace(self, options=replace(self.options, backend=backend)) if backend else self
        study._workers(workers, resources)
        plan = asdict(study)
        # Check that the saved plan can reproduce this space before starting work.
        if _problem(plan["problem"]) != self.problem:
            raise ValueError("cannot round-trip this problem")
        path = Path(directory)
        path.mkdir(parents=True)
        _save(path / "study.json", {"version": 1, "scoring": SCORING, **plan})
        return Run.open(path).resume(workers=workers, resources=resources, progress=progress)

    @classmethod
    def _load(cls, path):
        plan = json.loads(path.read_text())
        if plan.pop("version") != 1:
            raise ValueError("unsupported study format")
        plan.pop("scoring", None)
        plan["problem"]["measurements"].pop("estimator", None)  # Legacy runs are inspectable.
        return cls(**{**plan, "problem": _problem(plan["problem"]), "options": SolverOptions(**plan["options"])})

    def _execute(self, run, workers, progress):
        from .benchmark import _csv, _inline, optimize, schedule

        reports = run.summary()
        done = {(r["job"], int(r["evaluations"])) for r in reports}
        lock = Lock()

        def execute(job, budget):
            method, seed = self.jobs[job]
            directory = run.path / job
            last = run._latest(job)

            def update(phase, row):
                # Existing generations replayed by ask/tell must not move progress backwards.
                if phase == "screen" and row["evaluations"] <= last.get("evaluations", 0):
                    return
                if phase == "screen":
                    last.clear()
                last.update(row, phase=phase, budget=budget)
                _save(directory / "progress.json", last)
                if progress:
                    with lock:
                        progress(run)

            def analyze(_):
                return optimize(directory, self.problem, method, population=self.population,
                                generations=budget // self.population, seed=seed, options=self.options,
                                verify=self.verify, simulate=self.simulate, resume=directory.exists(),
                                progress=update, _defer_switching=True)

            (row, checks), = yield "search", analyze, [job]
            if checks is not None:
                row["on_target"] = yield from checks
            update("done" if budget == self.budgets[-1] else "waiting", row)
            return {"job": job, **row}

        def publish(row):
            reports.append(row)
            reports.sort(key=lambda r: (int(r["evaluations"]), order[r["job"]]))
            _csv(run.path / "summary.csv", reports)

        def pipeline(job):
            for budget in self.budgets:
                if (job, budget) not in done:
                    publish((yield from execute(job, budget)))

        order = {job: i for i, job in enumerate(self.jobs)}
        if isinstance(workers, Resources):
            workers.execute(pipeline(job) for job in self.jobs)
        else:
            for budget in self.budgets:
                jobs = [job for job in self.jobs if (job, budget) not in done]
                for row in schedule(lambda job, n=budget: _inline(execute(job, n)), jobs, workers):
                    publish(row)
