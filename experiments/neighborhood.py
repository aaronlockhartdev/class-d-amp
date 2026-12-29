"""Nominal search followed by local Sobol populations on the full corner set."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from socd.opt import DEFAULT_OPTIONS, Architecture, Plant, Problem, Space
from socd.opt.archive import Archive
from socd.opt.benchmark import Trial, _csv, _inline, _recheck, _verify
from socd.opt.screen import IDLE_SPREAD
from socd.opt.search import METHODS, Front
from socd.opt.study import problem_spec


def refine(directory, problem, method, *, population, generations, seed, count, radius=.04,
           options=DEFAULT_OPTIONS, adaptive=0, switching=0, resume=False):
    if count < 1 or not 0 < radius <= 1 or not 0 <= switching <= adaptive:
        raise ValueError("need positive count, radius in (0, 1] and 0 <= switching <= adaptive")
    nominal = replace(problem, plants=problem.plants[:1],
                      objectives=[o for o in problem.resolved_objectives if o.metric != IDLE_SPREAD.metric])
    space = problem.space
    broad, local = Archive(nominal), Archive(problem)
    trial = Trial(directory, nominal, method, population=population, seed=seed, options=options,
                  resume=resume, archive=broad, experiment={"count": count, "radius": radius,
                                                            "corners": problem_spec(problem)})
    summary = trial.advance(generations)
    centers = broad.centers(space, count)
    seconds = passes = 0
    for i, center in enumerate(centers):
        lo, hi = np.maximum(center-radius, 0.), np.minimum(center+radius, 1.)
        x = lo + (hi-lo)*space.sobol(population.bit_length()-1, seed+i+1)
        x[0] = center  # Re-test the parent on all corners.
        path = trial.directory / "local" / f"{generations:06d}-{i:06d}.npz"
        result, elapsed = _recheck(path, problem, x, options, "screen")
        seconds += elapsed
        passes += int(result.feasible.sum())
        local.update(space, x, result)
    front = local.fronts.get(space, Front(np.empty((0, space.dimension)), np.empty((0, len(local.names)))))
    summary.update(local_evaluations=len(centers)*population, local_feasible=passes,
                   local_hv=front.hypervolume, local_seconds=seconds)
    archives = {"global": broad, "local": local}
    if adaptive:
        archives["adaptive"] = Archive(problem)
        report, checks = _verify(trial.directory, problem, front, generations, adaptive, switching, options,
                                 archive=archives["adaptive"])
        summary.update(report)
        if checks is not None:
            summary["on_target"] = _inline(checks)
    return summary, archives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", dest="directory", required=True, type=Path)
    parser.add_argument("--architecture")
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--corner", type=json.loads, action="append", default=[])
    parser.add_argument("--method", choices=METHODS, default="nsga2")
    parser.add_argument("--seed", type=int, default=229)
    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--radius", type=float, default=.04)
    parser.add_argument("--adaptive", type=int, default=0)
    parser.add_argument("--switching", type=int, default=0)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    space = Architecture(args.architecture) if args.architecture else Space(args.order)
    problem = Problem(space, plants=(Plant(), *(Plant(**p) for p in args.corner)))
    summary, archives = refine(args.directory, problem, args.method, population=args.population,
                               generations=args.generations, seed=args.seed, count=args.count, radius=args.radius,
                               options=replace(DEFAULT_OPTIONS, backend=args.backend), adaptive=args.adaptive,
                               switching=args.switching, resume=args.resume)
    _csv(args.directory / "summary.csv", [summary])
    for stage, archive in archives.items():
        path = args.directory / f"{stage}-archive.csv"
        if rows := archive.rows():
            _csv(path, rows)
        else:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
