"""Equal-budget comparison: uv run --extra opt python -m socd.opt.benchmark --help."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np

from ._shorthand import legacy_reference
from .architecture import Architecture
from .archive import Archive
from .loads import NOMINAL, Plant
from .screen import (
    DEFAULT_OPTIONS,
    DEFAULT_TESTS,
    Evaluation,
    Problem,
    Requirements,
    evaluate,
)
from .search import METHODS, SCALES, Front, Search, scores
from .space import Space
from .study import SCORING, _space
from .verify import switching


def _save(path, x, result, seconds):
    data = {f"{group}/{name}": column for group, values in vars(result).items() for name, column in values.items()}
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez(file, points=x, seconds=seconds, **data)
    temp.replace(path)


def _load(path, expected):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(expected, data["points"]):
            raise ValueError(f"{path}: search replay diverged; use a new directory")
        groups = {"objectives": {}, "constraints": {}, "diagnostics": {}}
        for key in data.files:
            if "/" in key:
                group, name = key.split("/")
                groups[group][name] = data[key]
        return Evaluation(**groups), float(data["seconds"])


def _csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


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
    space, point, plant, requirements, options, measurements = task
    return switching(space, point, plant, requirements, options, measurements=measurements)


def _switching(path, space, x, chosen, plants, requirements, options, measurements):
    jobs = [(i, j) for i in chosen for j, plant in enumerate(plants) if plant.load_ohm is not None]
    if path.exists():
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        if [(int(r["candidate"]), int(r["plant"])) for r in rows] != jobs:
            raise ValueError(f"{path}: switching replay diverged")
    else:
        tasks = [(space, x[i], plants[j], requirements, options, measurements) for i, j in jobs]
        results = yield "switching", _measure, tasks
        rows = [{"candidate": i, "plant": j, **r} for (i, j), r in zip(jobs, results, strict=True)]
        _csv(path, rows)
    good = np.array([r["status"] == "ok" for r in rows]).reshape(len(chosen), -1)
    return int(good.all(axis=1).sum())


def _recheck(path, space, points, requirements, plants, options, mode, scoring):
    if path.exists():
        return _load(path, points)
    start = perf_counter()
    result = evaluate(space, points, requirements=requirements, mode=mode, plants=plants, options=options, **scoring)
    seconds = perf_counter() - start
    _save(path, points, result, seconds)
    return result, seconds


def _neighbors(space, center, population, seed, radius):
    """Sample a bounded box without clipping a cloud of duplicates onto the faces."""
    lo = np.maximum(center-radius, 0.)
    hi = np.minimum(center+radius, 1.)
    x = lo + (hi-lo)*space.sobol(population.bit_length()-1, seed)
    x[0] = center  # Re-test the parent on all corners.
    return x


def _checkpoint(directory, config, generations, resume):
    directory.mkdir(parents=True, exist_ok=resume)
    manifest = directory / "config.json"
    if manifest.exists():
        if manifest.read_text() != config or (directory / f"{generations:06d}.npz").exists():
            raise ValueError(f"{directory}: incompatible checkpoint or smaller budget")
    else:
        with manifest.open("x") as file:
            file.write(config)


def _search(directory, search, space, generations, population, archive, evaluate_batch, progress):
    history, elapsed = [], 0.
    for generation in range(generations):
        path = directory / f"{generation:06d}.npz"
        start = perf_counter()
        x = search.ask()
        if path.exists():
            result, seconds = _load(path, x)
            search.tell(x, result)
        else:
            result = evaluate_batch(x)
            search.tell(x, result)
            seconds = perf_counter() - start
            _save(path, x, result, seconds)
        archive.update(space, x, result)
        elapsed += seconds
        history.append({"generation": generation+1, "evaluations": (generation+1)*population,
                        "feasible": search.passed, "front": len(search.front.points),
                        "hypervolume": search.front.hypervolume, "seconds": elapsed})
        if progress is not None:
            progress("screen", history[-1])
    _csv(directory / "history.csv", history)
    return history[-1]


def _pareto(directory, space, search):
    lo, hi = np.array([search.scales[k] for k in search.names]).T
    table = np.column_stack((search.front.values*(hi-lo)+lo, search.front.points))
    header = [*search.names, *(f"x{i}" for i in range(space.dimension))]
    if isinstance(space, Architecture):
        header.extend(f"value.{name}" for name, _, _ in space.parameters)
        if len(table):
            table = np.column_stack((table, *space.values(search.front.points).values()))
    temp = directory / "pareto.tmp"
    np.savetxt(temp, table, delimiter=",", header=",".join(header), comments="")
    temp.replace(directory / "pareto.csv")


def _verify(directory, front, archive, generations, verify, simulate, space, plants,
            requirements, options, scoring, progress):
    summary, checks = {}, None
    x = front.shortlist(verify)
    verified = Front(x[:0], front.values[:0])
    passed, seconds = 0, 0.
    if len(x):
        path = directory / f"adaptive-{generations}-{verify}.npz"
        fine = replace(options, harmonics=max(1500, options.harmonics),
                       cuda_workspace_mib=max(1024, options.cuda_workspace_mib))
        result, seconds = _recheck(path, space, x, requirements, plants, fine, "adaptive", scoring)
        archive.update(space, x, result)
        f, cv = scores(result, archive.names, archive.scales)
        passed = int((cv == 0).sum())
        verified = archive.fronts[space]
    summary.update(rechecked=len(x), passed=passed, adaptive_hv=verified.hypervolume, adaptive_seconds=seconds)
    if simulate:
        summary.update(simulated=0, on_target=0)
        if passed:
            chosen = np.flatnonzero(cv == 0)
            volume = np.prod(np.maximum(1. - f[chosen], 0.), axis=1)
            chosen = chosen[np.argsort(-volume, kind="stable")[:simulate]]
            if progress:
                progress("switching", summary)
            path = directory / f"switching-{generations}-{verify}-{simulate}.csv"
            checks = _switching(path, space, x, chosen, plants, requirements, options, scoring["measurements"])
            summary["simulated"] = len(chosen)
    return summary, checks


def optimize(directory, problem: Problem, method, **budget):
    """Run an experiment with one shared measurement and objective definition at every fidelity."""
    return run(directory, problem.space, method, requirements=problem.requirements, plants=problem.plants,
               measurements=problem.measurements, objectives=problem.objectives, **budget)


def run(directory, space, method, *, population, generations, seed, requirements, options=DEFAULT_OPTIONS,
        plants=(NOMINAL,), resume=False, verify=0, simulate=0, refine=0, radius=.04, archives=None,
        measurements=DEFAULT_TESTS, objectives=None, progress=None, _defer_switching=False):
    """Replay completed batches without simulation. Extend only the generation count."""
    if refine < 0 or not 0 < radius <= 1:
        raise ValueError("need nonnegative refinement count and radius in (0, 1]")
    global_plants = plants[:1] if refine else plants
    scales = None if objectives is None else {o.metric: (o.best, o.reference) for o in objectives}
    scoring = {"measurements": measurements, "objectives": objectives}
    search = Search(space, method, population=population, seed=seed, corners=len(global_plants) > 1, scales=scales)
    stages = {"global": Archive(scales=search.scales)}
    if refine:
        stages["local"] = Archive(corners=len(plants) > 1, scales=scales)
    if verify:
        stages["adaptive"] = Archive(corners=len(plants) > 1, scales=scales)
    if generations < 1 or verify < 0:
        raise ValueError("need a positive generation count and nonnegative verification budget")
    if not 0 <= simulate <= verify:
        raise ValueError("switching budget must be between zero and the adaptive verification budget")
    directory = Path(directory)
    # Preserve the compact-form manifest for replay of pre-typed experiments.
    if isinstance(space, Architecture) and space.shorthand:
        model = {"feedback": space.feedback}
        if space.paths[0].reference != legacy_reference(space.feedback):
            model["reference"] = space.paths[0].reference
    else:
        model = asdict(space)
        if isinstance(space, Space) and space.reference == "comparator":
            del model["reference"]
    config = json.dumps({"space": model, "method": method, "seed": seed, "population": population,
                         "requirements": asdict(requirements), "options": asdict(options), "scales": scales or SCALES,
                         "scoring": SCORING, "measurements": asdict(measurements),
                         "custom_objectives": scales is not None,
                         "plants": [p.config() for p in plants],
                         **({"reference": "sensor-error-v2"} if isinstance(space, Architecture)
                            and space.error_feedback else {}),
                         **({"refine": refine, "radius": radius} if refine else {})}, indent=2)
    _checkpoint(directory, config, generations, resume)

    def screen(x):
        return evaluate(space, x, requirements=requirements, options=options, plants=global_plants, **scoring)

    last = _search(directory, search, space, generations, population, stages["global"], screen, progress)
    _pareto(directory, space, search)
    summary = {"order": space.order, "feedback": space.feedback, "seed": seed, "method": method, **last}
    front = search.front
    if refine:
        local = stages["local"]
        centers = stages["global"].centers(space, refine)
        seconds = passes = 0
        for i, center in enumerate(centers):
            x = _neighbors(space, center, population, seed+i+1, radius)
            path = directory / f"local-{generations}-{i}.npz"
            result, elapsed = _recheck(path, space, x, requirements, plants, options, "screen", scoring)
            seconds += elapsed
            passes += int(result.feasible.sum())
            local.update(space, x, result)
        front = local.fronts.get(space, Front(np.empty((0, space.dimension)), np.empty((0, len(local.names)))))
        summary.update(local_evaluations=len(centers)*population, local_feasible=passes,
                       local_hv=front.hypervolume, local_seconds=seconds)
    checks = None
    if verify:
        if progress:
            progress("adaptive", last)
        verification, checks = _verify(directory, front, stages["adaptive"], generations, verify, simulate,
                                       space, plants, requirements, options, scoring, progress)
        summary.update(verification)
    if _defer_switching:
        return summary, checks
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
    parser.add_argument("directory", nargs="?", type=Path, help="new directory for checkpoints, history and Pareto CSVs")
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
    parser.add_argument("--refine", type=int, default=0, help="local populations per run; apply corners locally")
    parser.add_argument("--radius", type=float, default=.04, help="local half-width in unit coordinates")
    parser.add_argument("--seeds", nargs="+", type=int, default=[229, 230, 231])
    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--generations", type=int, default=10, help="includes the shared initial Sobol batch")
    parser.add_argument("--verify", type=int, default=0, help="adaptively recheck up to N diverse front members per run")
    parser.add_argument("--switching", type=int, default=0, help="switching checks on N adaptive passes per run")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, help="concurrent searches (CUDA: 4, CPU: 1)")
    parser.add_argument("--requirements", type=json.loads, default={})
    parser.add_argument("--corner", type=json.loads, action="append", default=[],
                        help="additional Plant overrides as JSON; repeat for multiple corners")
    args = parser.parse_args()
    workers = worker_count(parser, args)
    if args.generations < 1 or args.verify < 0 or min(args.seeds) < 0:
        parser.error("need a positive generation count, nonnegative verification budget and nonnegative seeds")
    if not 0 <= args.switching <= args.verify:
        parser.error("use 0 <= --switching <= --verify")
    if args.population < 16 or args.population & (args.population-1):
        parser.error("population must be a power of two >= 16")
    if args.refine < 0 or not 0 < args.radius <= 1:
        parser.error("use --refine >= 0 and 0 < --radius <= 1")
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
            parser.error("supply a run directory or use --describe")
        if not spaces or args.orders or args.feedback:
            spaces.extend(Space(order, family) for order in args.orders or [5]
                          for family in args.feedback or ["voltage"])
        if any(len(set(group)) != len(group) for group in (spaces, args.seeds, args.methods)):
            raise ValueError("duplicate search spaces, seeds or methods")
        requirements = Requirements(**args.requirements)
        plants = (NOMINAL, *(Plant(**corner) for corner in args.corner))
        if len(set(plants)) != len(plants):
            raise ValueError("duplicate corner: the nominal plant is always included")
        args.directory.mkdir(parents=True, exist_ok=args.resume)
    except (TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    options = replace(DEFAULT_OPTIONS, backend=args.backend)
    summaries = []
    archives = {}
    print("order feedback seed method  feasible/budget  front  hypervolume  seconds"
          + ("  local pass/budget" if args.refine else "") + ("  recheck  adaptive HV" if args.verify else ""))
    for space in spaces:
        order, family = space.order, space.feedback
        if not args.resume:
            evaluate(space, space.sobol(1, args.seeds[0]), requirements=requirements, options=options)

        def search(job, space=space):
            seed, method = job
            dest = args.directory / f"{space.order}-{space.feedback}-{seed}-{method}"
            manifest = dest / "config.json"
            if args.resume and manifest.exists():
                saved = _space(json.loads(manifest.read_text())["space"])
                if (saved.order, saved.feedback) != (space.order, space.feedback):
                    raise ValueError(f"{dest}: incompatible checkpoint")
                space = saved
            stages = {}
            row = run(dest, space, method, population=args.population, generations=args.generations,
                      seed=seed, requirements=requirements, options=options, resume=args.resume,
                      verify=args.verify, plants=plants, simulate=args.switching, refine=args.refine,
                      radius=args.radius, archives=stages)
            return row, stages

        jobs = ((seed, method) for seed in args.seeds for method in args.methods)
        for row, stages in schedule(search, jobs, workers):
            _merge(archives, stages)
            seed, method = row["seed"], row["method"]
            summaries.append(row)
            extra = ""
            if args.refine:
                extra += f"  {row['local_feasible']}/{row['local_evaluations']}"
            if args.verify:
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


if __name__ == "__main__":
    main()
