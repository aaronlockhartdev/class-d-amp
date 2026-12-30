"""Equal-budget comparison: uv run --extra opt python -m socd.opt.benchmark --help."""
import argparse
import csv
import json
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np

from socd._files import output, run_directory

from .architecture import Architecture
from .archive import Archive
from .loads import NOMINAL, Plant
from .screen import DEFAULT_OPTIONS, Evaluation, Problem, Requirements
from .search import METHODS, Front, Search, scores
from .space import Space
from .study import SCORING, problem_spec
from .verify import switching


def _save(path, x, result, seconds, source=None):
    data = {f"{group}/{name}": column for group, values in vars(result).items()
            for name, column in values.items() if group != "diagnostics" or name not in result.objectives}
    if source is not None:
        data["source"] = source
    with output(path) as temp, temp.open("wb") as file:
        np.savez(file, points=x, seconds=seconds, **data)


def _load(path, expected, source=None):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(expected, data["points"]):
            raise ValueError(f"{path}: search replay diverged; use a new directory")
        if source is not None and not np.array_equal(source, data["source"]):
            raise ValueError(f"{path}: adaptive selection diverged")
        groups = {"objectives": {}, "constraints": {}, "diagnostics": {}}
        for key in data.files:
            if "/" in key:
                group, name = key.split("/")
                groups[group][name] = data[key]
        groups["diagnostics"].update(groups["objectives"])
        return Evaluation(**groups), float(data["seconds"])


def _csv(path, rows):
    with output(path, force=True) as temp, temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


# Switching verification calls the CPU solver, whose Numba workqueue is not reentrant.
_switching_lock = Lock()


def _inline(job):
    """Drive the same batches synchronously for the original workers API."""
    values = None
    while True:
        try:
            stage, fn, tasks = job.send(values)
        except StopIteration as done:
            return done.value
        if stage == "switching":
            with _switching_lock:
                values = list(map(fn, tasks))
        else:
            values = list(map(fn, tasks))


def _measure(task):
    problem, point, j, options = task
    return switching(problem.space, point, problem.plants[j], problem.requirements, options,
                     measurements=problem.measurements)


def _switching(path, problem, x, chosen, options, source, cache=None):
    if cache is None:
        cache = {}
    plants = problem.plants
    jobs = [(i, j) for i in chosen for j, plant in enumerate(plants) if plant.load_ohm is not None]
    if path.exists():
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        if [(int(r["candidate"]), int(r["plant"])) for r in rows] != jobs:
            raise ValueError(f"{path}: switching replay diverged")
    else:
        keys = [(x[i].tobytes(), plants[j]) for i, j in jobs]
        missing = {k: (problem, x[i], j, options) for k, (i, j) in zip(keys, jobs, strict=True) if k not in cache}
        if missing:
            results = yield "switching", _measure, list(missing.values())
            cache.update(zip(missing, results, strict=True))
        rows = [{"candidate": i, "plant": j, **cache[k]} for (i, j), k in zip(jobs, keys, strict=True)]
        if source is not None:
            for record in rows:
                record["generation"], record["row"] = source[record["candidate"]]
        _csv(path, rows)
    good = np.array([r["status"] == "ok" for r in rows]).reshape(len(chosen), -1)
    return int(good.all(axis=1).sum())


def _shared_evaluation(problem, points, options, mode, cache):
    """One cache per study and fidelity. Resolve our rows before waiting on another stream."""
    keys = [p.tobytes() for p in points]
    missing = {}
    for key, point in zip(keys, points, strict=True):
        if key not in cache:
            future = Future()
            if cache.setdefault(key, future) is future:
                missing[key] = point
    if missing:
        try:
            fresh = problem.evaluate(np.array(list(missing.values())), mode=mode, options=options)
            for i, key in enumerate(missing):
                cache[key].set_result((fresh, i))
        except BaseException as exc:
            for key in missing:
                if not cache[key].done():
                    cache[key].set_exception(exc)
            raise
        if len(missing) == len(keys):
            return fresh
    rows = [cache[key].result() for key in keys]
    return Evaluation(**{
        group: {k: np.array([getattr(batch, group)[k][i] for batch, i in rows]) for k in columns}
        for group, columns in vars(rows[0][0]).items()
    })


def _recheck(path, problem, points, options, mode, source=None, cache=None):
    if path.exists():
        return _load(path, points, source)
    start = perf_counter()
    if cache is None:
        result = problem.evaluate(points, mode=mode, options=options)
    else:
        result = _shared_evaluation(problem, points, options, mode, cache)
    seconds = perf_counter() - start
    _save(path, points, result, seconds, source)
    return result, seconds


class Trial:
    """One live optimizer per job. Only an interrupted job needs checkpoint replay."""

    def __init__(self, directory, problem, method, *, population, seed, options=DEFAULT_OPTIONS,
                 resume=False, archive=None, experiment=None, starts=None):
        self.directory = Path(directory)
        self.search = Search(problem, method, population=population, seed=seed)
        self.options = options
        self.archive = archive
        self.history = []
        self.resume = resume
        self.starts = starts
        self.adaptive_rows, self.measurements = {}, {}
        self.config = {"problem": problem_spec(problem), "method": method, "seed": seed,
                       "population": population, "options": asdict(options),
                       "scoring": SCORING, "experiment": experiment}

    def advance(self, generations, progress=None):
        search = self.search
        if generations <= search.generation:
            raise ValueError("need an increasing positive generation count")
        if not self.history:
            run_directory(self.directory, "search", self.config, resume=self.resume)
            if (self.directory / "screen" / f"{generations+1:06d}.npz").exists():
                raise ValueError(f"{self.directory}: smaller checkpoint budget")
        elapsed = self.history[-1]["seconds"] if self.history else 0.
        while search.generation < generations:
            path = self.directory / "screen" / f"{search.generation+1:06d}.npz"
            start = perf_counter()
            x = search.ask()
            replay = path.exists()
            if replay:
                result, seconds = _load(path, x)
            elif not search.generation and self.starts is not None:
                result = _shared_evaluation(search.problem, x, self.options, "screen", self.starts)
            else:
                result = search.problem.evaluate(x, options=self.options)
            f, cv = search.tell(x, result)
            if not replay:
                seconds = perf_counter() - start
                _save(path, x, result, seconds)
            if self.archive is not None:
                self.archive.niches(search.space, x, result, f, cv)
            elapsed += seconds
            self.history.append({"generation": search.generation, "evaluations": search.generation*search.population,
                                 "feasible": search.passed, "front": len(search.front.points),
                                 "hypervolume": search.front.hypervolume, "seconds": elapsed})
            if progress:
                progress("screen", self.history[-1])
        if self.archive is not None:
            self.archive.fronts[search.space] = search.front
        _csv(self.directory / "history.csv", self.history)
        _pareto(self.directory, search.space, search)
        return {"order": search.space.order, "feedback": search.space.feedback,
                "seed": search.seed, "method": search.method, **self.history[-1]}

    def analyze(self, generations, adaptive, switching, progress=None, archive=None):
        if not 0 <= switching <= adaptive:
            raise ValueError("need 0 <= switching <= adaptive")
        row = self.advance(generations, progress)
        if not adaptive:
            return row, None
        if progress:
            progress("adaptive", row)
        report, checks = _verify(self.directory, self.search.problem, self.search.front, generations,
                                 adaptive, switching, self.options, progress, archive, self.search,
                                 self.adaptive_rows, self.measurements)
        return {**row, **report}, checks


def _pareto(directory, space, search):
    generation, row = np.divmod(search.indices, search.population)
    points = search.front.points
    values = space.values(points) if len(points) else space.values(np.zeros((1, space.dimension)))
    header = ["generation", "row", *search.names, *(f"x{i}" for i in range(space.dimension)),
              *(f"value.{name}" for name in values)]
    with output(directory / "pareto.csv", force=True) as temp, temp.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for i, x in enumerate(points):
            writer.writerow([generation[i]+1, row[i], *search.physical[i], *x, *(v[i] for v in values.values())])


def _verify(directory, problem, front, generations, adaptive, switching, options, progress=None,
            archive=None, search=None, adaptive_rows=None, measurements=None):
    summary, checks = {}, None
    selected = front.select(adaptive)
    x = front.points[selected]
    source = None
    if search is not None:
        generation, row = np.divmod(search.indices[selected], search.population)
        source = np.column_stack((generation+1, row))
    verified = Front(x[:0], front.values[:0])
    passed, seconds = 0, 0.
    if len(x):
        path = directory / "adaptive" / f"{generations:06d}.npz"
        fine = replace(options, harmonics=max(1500, options.harmonics),
                       cuda_workspace_mib=max(1024, options.cuda_workspace_mib))
        result, seconds = _recheck(path, problem, x, fine, "adaptive", source, adaptive_rows)
        if archive is None:
            f, cv = scores(result, problem.scales)
            verified.update(x[cv == 0], f[cv == 0])
        else:
            f, cv = archive.update(problem.space, x, result)
            verified = archive.fronts[problem.space]
        passed = int((cv == 0).sum())
    summary.update(rechecked=len(x), passed=passed, adaptive_hv=verified.hypervolume, adaptive_seconds=seconds)
    if switching:
        summary.update(simulated=0, on_target=0)
        if passed:
            chosen = np.flatnonzero(cv == 0)
            volume = np.prod(np.maximum(1. - f[chosen], 0.), axis=1)
            chosen = chosen[np.argsort(-volume, kind="stable")[:switching]]
            if progress:
                progress("switching", summary)
            path = directory / "switching" / f"{generations:06d}.csv"
            checks = _switching(path, problem, x, chosen, options, source, measurements)
            summary["simulated"] = len(chosen)
    return summary, checks


def optimize(directory, problem: Problem, method, *, population, generations, seed, options=DEFAULT_OPTIONS,
             resume=False, adaptive=0, switching=0, archives=None, progress=None):
    """Run one job. Request archives only for niche or cross-architecture comparisons."""
    stages = {}
    if archives is not None:
        stages["global"] = Archive(problem)
        if adaptive:
            stages["adaptive"] = Archive(problem)
    trial = Trial(directory, problem, method, population=population, seed=seed, options=options,
                  resume=resume, archive=stages.get("global"))
    summary, checks = trial.analyze(generations, adaptive, switching, progress, stages.get("adaptive"))
    if checks is not None:
        summary["on_target"] = _inline(checks)
    if archives is not None:
        _merge(archives, stages)
    return summary


def _merge(archives, stages):
    for stage, archive in stages.items():
        if stage in archives:
            archives[stage].merge(archive)
        else:
            archives[stage] = archive


def worker_count(parser, args):
    if args.workers is None:
        return 4 if args.backend == "cuda" else 1
    if args.workers < 1 or (args.backend == "cpu" and args.workers != 1):
        parser.error("use positive --workers; concurrent searches require --backend cuda")
    return args.workers


def schedule(fn, jobs, workers):
    """Independent CUDA searches; publish results in input order on the calling thread."""
    if workers == 1:
        yield from map(fn, jobs)
        return

    import cupy as cp

    def search(job):
        with cp.cuda.Stream(non_blocking=True):
            return fn(job)

    with ThreadPoolExecutor(workers) as pool:
        yield from pool.map(search, jobs)


def main():
    parser = argparse.ArgumentParser(description="Benchmark batched feedback search methods with equal screen budgets.")
    parser.add_argument("--out", dest="directory", type=Path, help="new directory for checkpoints, history and Pareto CSVs")
    parser.add_argument("--describe", action="store_true", help="explain --architecture coordinates without running")
    parser.add_argument("--resume", action="store_true", help="replay or extend runs in this directory")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--orders", nargs="+", type=int, choices=range(3, 13))
    parser.add_argument("--feedback", nargs="+", choices=("voltage", "mixed"))
    parser.add_argument("--architecture", action="append", default=[],
                        help="e.g. 'voltage: poles=origin,real zeros=real,real' or v-ir-rr; repeat for more")
    parser.add_argument("--enumerate-voltage", nargs="+", type=int, choices=range(3, 13), default=[],
                        help="all proper minimum-phase root-count structures at each specified order")
    parser.add_argument("--ordinary-only", action="store_true",
                        help="exclude ideal and leaky poles from --enumerate-voltage")
    parser.add_argument("--seeds", nargs="+", type=int, default=[229, 230, 231])
    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--generations", type=int, default=10, help="includes the shared initial Sobol batch")
    parser.add_argument("--adaptive", type=int, default=0, help="adaptively recheck up to N diverse front members per run")
    parser.add_argument("--switching", type=int, default=0, help="switching checks on N adaptive passes per run")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, help="concurrent searches (CUDA: 4, CPU: 1)")
    parser.add_argument("--requirements", type=json.loads, default={})
    parser.add_argument("--corner", type=json.loads, action="append", default=[],
                        help="additional Plant overrides as JSON; repeat for multiple corners")
    args = parser.parse_args()
    workers = worker_count(parser, args)
    if args.generations < 1 or args.adaptive < 0 or min(args.seeds) < 0:
        parser.error("need a positive generation count, nonnegative verification budget and nonnegative seeds")
    if not 0 <= args.switching <= args.adaptive:
        parser.error("use 0 <= --switching <= --adaptive")
    if args.population < 16 or args.population & (args.population-1):
        parser.error("population must be a power of two >= 16")
    try:
        spaces = [Architecture(spec) for spec in args.architecture]
        for order in args.enumerate_voltage:
            spaces.extend(Architecture.voltage_structures(order, integrators=not args.ordinary_only))
        if args.describe:
            if not spaces or args.orders or args.feedback:
                parser.error("--describe needs --architecture or --enumerate-voltage, not baseline spaces")
            for space in spaces:
                print(space.feedback, space.describe(), sep="\n")
            return
        if args.directory is None:
            parser.error("supply --out or use --describe")
        if not spaces or args.orders or args.feedback:
            spaces.extend(Space(order, family) for order in args.orders or [5]
                          for family in args.feedback or ["voltage"])
        if any(len(set(group)) != len(group) for group in (spaces, args.seeds, args.methods)):
            raise ValueError("duplicate search spaces, seeds or methods")
        requirements = Requirements(**args.requirements)
        plants = (NOMINAL, *(Plant(**corner) for corner in args.corner))
        if len(set(plants)) != len(plants):
            raise ValueError("duplicate corner: the nominal plant is always included")
        settings = {"problems": [problem_spec(Problem(space, requirements=requirements, plants=plants))
                                 for space in spaces], "methods": args.methods, "seeds": args.seeds,
                    "population": args.population, "backend": args.backend, "scoring": SCORING}
        run_directory(args.directory, "benchmark", settings, resume=args.resume)
    except (TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    options = replace(DEFAULT_OPTIONS, backend=args.backend)
    summaries = []
    archives = {}
    print("order feedback seed method  feasible/budget  front  hypervolume  seconds"
          + ("  recheck  adaptive HV" if args.adaptive else ""))
    for space in spaces:
        order, family = space.order, space.feedback
        problem = Problem(space, requirements=requirements, plants=plants)
        if not args.resume:
            problem.evaluate(space.sobol(1, args.seeds[0]), options=options)

        def search(job, space=space, problem=problem):
            seed, method = job
            dest = args.directory / f"{space.order}-{space.feedback}-{seed}-{method}"
            stages = {}
            row = optimize(dest, problem, method, population=args.population, generations=args.generations,
                           seed=seed, options=options, resume=args.resume, adaptive=args.adaptive,
                           switching=args.switching, archives=stages)
            return row, stages

        jobs = ((seed, method) for seed in args.seeds for method in args.methods)
        for row, stages in schedule(search, jobs, workers):
            _merge(archives, stages)
            seed, method = row["seed"], row["method"]
            summaries.append(row)
            extra = ""
            if args.adaptive:
                extra += f"  {row['passed']:3}/{row['rechecked']:<3} {row['adaptive_hv']:12.6f}"
            if args.switching:
                extra += f"  on target {row['on_target']}/{row['simulated']}"
            print(f"{order:5} {family:8} {seed:4} {method:7} {row['feasible']:6}/{row['evaluations']:<6} "
                  f"{row['front']:6} {row['hypervolume']:12.6f} {row['seconds']:8.2f}{extra}", flush=True)
    _csv(args.directory / "summary.csv", summaries)
    for stage, archive in archives.items():
        rows = archive.rows()
        path = args.directory / f"{stage}-archive.csv"
        if rows:
            _csv(path, rows)
        else:
            path.unlink(missing_ok=True)
    print(f"Saved {args.directory}")


if __name__ == "__main__":
    main()
