"""Serializable search plans and local, checkpoint-backed runs."""
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from threading import Lock

from socd._files import save_json
from socd.sim import SolverOptions

from .architecture import Architecture
from .controller import (
    ComplexPolePair,
    ComplexZeroPair,
    Controller,
    Range,
    RealPole,
    RealZero,
)
from .execution import Resources
from .loads import Plant
from .screen import (
    DEFAULT_OPTIONS,
    Measurements,
    Objective,
    Problem,
    Requirements,
    _DelaySpace,
)
from .space import Space

METHOD_GUIDE = {
    "sobol": "Cover the parameter ranges evenly without learning from scores. Use as a baseline.",
    "nsga2": "Breed promising designs and favor less crowded trade-offs. Start here for gain vs. distortion.",
    "nsga3": "Keep designs near different trade-off directions. Useful when juggling many objectives.",
    "moead": "Split the trade-offs into weighted goals. Nearby goals share promising designs.",
    "gde3": "Use differences between designs to propose new parameter values. Try for interacting controls.",
    "cmaes": "Run four weighted searches that learn which parameters to move together. Useful for refinement.",
}
METHODS = tuple(METHOD_GUIDE)
SCORING = "slew-64-min-500us"


def space_spec(space):
    """Store declarations, not compiled slots. Preserve ties even for unnamed bounds."""
    if isinstance(space, _DelaySpace):
        return {"version": 3, "controller": space_spec(space.controller), "minimum_s": space.minimum_s,
                "maximum_s": space.maximum_s, "reference_s": space.reference_s}
    if isinstance(space, Space):
        return {"version": 2, **asdict(space)}
    ranges, ids = {}, {}

    def value(v):
        if not isinstance(v, Range):
            return v
        name = v.name or ids.setdefault(id(v), f"@{len(ids)}")
        ranges[name] = asdict(v)
        return name

    def root(r):
        return {k: value(v) for k, v in vars(r).items()}

    paths = [{**vars(p), "gain": value(p.gain), "poles": list(map(root, p.poles)),
              "zeros": list(map(root, p.zeros))} for p in space.paths]
    return {"version": 2, "paths": paths, "ranges": ranges, "links": space.links, "bare": space.bare}


def _space(spec):
    if spec["version"] == 3:
        return _DelaySpace(_space(spec["controller"]), spec["minimum_s"], spec["maximum_s"], spec["reference_s"])
    if spec["version"] != 2:
        raise ValueError("unsupported space format")
    if "order" in spec:
        return Space(spec["order"], spec["feedback"], spec["reference"])
    ranges = {k: Range(**v) for k, v in spec["ranges"].items()}

    def value(v):
        return ranges[v] if isinstance(v, str) else v

    def root(r, real, pair):
        cls = pair if "q" in r else real
        return cls(**{k: value(v) for k, v in r.items()})

    paths = [Controller(**{**p, "gain": value(p["gain"]),
                           "poles": [root(r, RealPole, ComplexPolePair) for r in p["poles"]],
                           "zeros": [root(r, RealZero, ComplexZeroPair) for r in p["zeros"]]})
             for p in spec["paths"]]
    if spec["bare"]:
        path, = paths
        return Architecture.transfer(replace(path, sensor="voltage"))
    return Architecture.from_paths(*paths, links=spec["links"])


def problem_spec(problem):
    return {"space": space_spec(problem.space), "objectives": [asdict(o) for o in problem.resolved_objectives],
            "default_objectives": problem.objectives is None,
            "requirements": asdict(problem.requirements), "measurements": asdict(problem.measurements),
            "plants": [asdict(p) for p in problem.plants]}


def _problem(spec):
    objectives = [Objective(**o) for o in spec["objectives"]]
    problem = Problem(_space(spec["space"]), None if spec["default_objectives"] else objectives,
                      Requirements(**spec["requirements"]), Measurements(**spec["measurements"]),
                      [Plant(**p) for p in spec["plants"]])
    if problem.resolved_objectives != tuple(objectives):
        raise ValueError("saved objective defaults have changed")
    return problem


@dataclass(frozen=True)
class Study:
    """One problem, independent searches, increasing cumulative budgets per search."""
    problem: Problem
    methods: tuple[str, ...] = ("nsga2",)
    seeds: tuple[int, ...] = (229,)
    budgets: tuple[int, ...] = (512,)
    population: int = 64
    adaptive: int = 0
    switching: int = 0
    options: SolverOptions = DEFAULT_OPTIONS

    def __post_init__(self):
        if not isinstance(self.problem, Problem) or not isinstance(self.options, SolverOptions):
            raise TypeError("supply a Problem and SolverOptions")
        if not self.options.stability:
            raise ValueError("screening requires stability")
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
                                                      self.adaptive, self.switching)):
            raise ValueError("use nonnegative integer seeds and counts")
        if self.population < 16 or self.population & (self.population - 1):
            raise ValueError("population must be a power of two >= 16")
        if (self.budgets != tuple(sorted(self.budgets)) or not self.budgets[0]
                or any(n % self.population for n in self.budgets)):
            raise ValueError("budgets must be increasing positive multiples of population")
        if self.switching > self.adaptive:
            raise ValueError("switching cannot exceed adaptive")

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
        if type(workers) is not int or workers < 1:
            raise ValueError("use positive workers")
        return Resources(workers) if not cuda and workers > 1 else workers

    def describe(self):
        problem = self.problem
        space = problem.space
        lines = [space.describe() if hasattr(space, "describe") else str(space)]
        for o in problem.resolved_objectives:
            direction = "maximize" if o.best > o.reference else "minimize"
            lines.append(f"{direction} {o.metric}: best {o.best:g}, reference {o.reference:g}")
        req, tests = problem.requirements, problem.measurements
        for i, p in enumerate(problem.plants):
            load = "open" if p.load_ohm is None else f"{p.load_ohm:g} Ω"
            detail = f", {p.speaker}" if p.speaker else ""
            if p.parallel_rc:
                detail += f", shunt RC (Ω, F) {p.parallel_rc}"
            lines.append(f"Plant {i}: {load}, {p.inductance_h*1e6:g} µH, {p.capacitance_f*1e9:g} nF, "
                         f"{p.delay_s*1e9:g} ns{detail}")
        lines.append("Limits: " + ", ".join(f"{k}={v}" for k, v in vars(req).items() if v is not None))
        lines.append(f"Targets: THD {tests.thd_target_db:g} dB, IMD {tests.imd_target_db:g} dB "
                     f"({tests.bandwidth_hz/1e3:g} kHz bandwidth)")
        lines.append(f"Methods: {', '.join(self.methods)}; seeds: {self.seeds}; population: {self.population}")
        lines.append(f"Searches: {len(self.jobs)}; {self.evaluations:,} screens; budgets: {self.budgets}")
        checkpoints = len(self.budgets)*len(self.jobs)
        loaded = sum(p.load_ohm is not None for p in problem.plants)
        lines.append(f"Up to {checkpoints*self.adaptive} adaptive rechecks and "
                     f"{checkpoints*self.switching*loaded} switching tests across loaded plants")
        return "\n".join(lines)

    def run(self, directory, *, backend=None, workers=None, resources=None, progress=None, overwrite=None):
        """Start fresh. To archive and replace an existing study, pass its exact directory name as overwrite."""
        from . import benchmark  # noqa: F401 - check optional dependencies before creating the directory
        from .run import Run

        if backend is None and isinstance(resources, Resources):
            backend = "cuda" if resources.gpu_streams else "cpu"
        study = replace(self, options=replace(self.options, backend=backend)) if backend else self
        study._workers(workers, resources)
        plan = {**vars(study), "problem": problem_spec(study.problem), "options": asdict(study.options)}
        # Check that the saved plan can reproduce this space before starting work.
        if _problem(plan["problem"]) != self.problem:
            raise ValueError("cannot round-trip this problem")
        path = Path(directory)
        if overwrite is not None:
            Run.open(path)._archive(overwrite)
        path.mkdir(parents=True)
        save_json(path / "study.json", {"version": 3, "scoring": SCORING, **plan})
        return Run.open(path).resume(workers=workers, resources=resources, progress=progress)

    @classmethod
    def _load(cls, path):
        plan = json.loads(path.read_text())
        if plan.pop("version", None) != 3:
            raise ValueError("unsupported study format")
        plan.pop("scoring", None)
        return cls(**{**plan, "problem": _problem(plan["problem"]), "options": SolverOptions(**plan["options"])})

    def _execute(self, run, workers, progress):
        from .benchmark import Trial, _csv, _inline, schedule

        reports = run.summary()
        done = {(r["job"], int(r["evaluations"])) for r in reports}
        lock = Lock()
        trials = {}
        starts = {} if len(self.methods) > 1 else None
        adaptive_rows, measurements = {}, {}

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
                save_json(directory / "progress.json", last)
                if progress:
                    with lock:
                        progress(run)

            def analyze(_):
                if job not in trials:
                    trials[job] = Trial(directory, self.problem, method, population=self.population, seed=seed,
                                        options=self.options, resume=directory.exists(), starts=starts)
                    trials[job].adaptive_rows = adaptive_rows
                    trials[job].measurements = measurements
                trial = trials[job]
                if budget == self.budgets[-1]:
                    del trials[job]
                return trial.analyze(budget // self.population, self.adaptive, self.switching, update)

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
            def switching_key(task):
                problem, point, plant, _ = task
                return point.tobytes(), problem.plants[plant]

            workers.execute((pipeline(job) for job in self.jobs), switching_key=switching_key)
        else:
            for budget in self.budgets:
                jobs = [job for job in self.jobs if (job, budget) not in done]
                for row in schedule(lambda job, n=budget: _inline(execute(job, n)), jobs, workers):
                    publish(row)
