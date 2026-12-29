"""Fixed-plant convergence study. Each budget extends the same seeded trajectory."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from socd._files import run_directory
from socd.opt import (
    DEFAULT_OPTIONS,
    Measurements,
    Objective,
    Plant,
    Problem,
    Requirements,
    Space,
)
from socd.opt.benchmark import Trial, _csv, _inline, schedule, worker_count

METHODS = ("sobol", "nsga2", "moead", "cmaes")
BUDGETS = (512, 2048, 8192, 32768)


def study(order):
    return Problem(
        # Same restricted family as the previous order-10 pilot, not a topology search.
        space=Space(order, "voltage", reference="comparator"),
        plants=(Plant(4., 30e-6, 680e-9, 150e-9),),
        requirements=Requirements(max_spectral_radius=.98, idle_frequency_range_hz=(400e3, 600e3),
                                  stability_duty_range=(.1, .9), characterization_duty_range=(.05, .95),
                                  audio_band_hz=(20., 20e3)),
        measurements=Measurements(thd=((1e3, .25), (1e3, .5), (6e3, .25), (6e3, .5)),
                                  imd_tones=(19e3, 20e3), imd_levels=(.15, .2), bandwidth_hz=22e3,
                                  thd_target_db=-110., imd_target_db=-115.),
        objectives=(Objective("distortion_db", -40., 50.), Objective("audio_gain_db", 65., 15.)),
    )


def _switching(directory, generation):
    path = directory / "switching" / f"{int(generation):06d}.csv"
    with path.open() as file:
        (row,) = csv.DictReader(file)
    return row, directory / "adaptive" / f"{int(generation):06d}.npz"


def report(directory, summary, problem):
    with (directory / "pareto.csv").open() as file:
        front = list(csv.DictReader(file))
    pairs = [(float(r["distortion_db"]), float(r["audio_gain_db"])) for r in front]
    for gain in (30, 40, 50, 55):
        summary[f"excess_at_{gain}db"] = min((d for d, g in pairs if g >= gain), default=np.nan)
    summary["gain_at_targets"] = max((g for d, g in pairs if d <= 0), default=np.nan)
    summary["measured_excess_db"] = np.nan
    if summary["on_target"]:
        row, _ = _switching(directory, summary["generation"])
        summary["measured_excess_db"] = problem.measurements.distortion(float(row["thd_db"]), float(row["imd_db"]))
    return summary


def summarize(rows):
    """Keep seed spread visible and never treat a failed recheck as zero distortion."""
    groups = {}
    for r in rows:
        key = int(r["evaluations"]), int(r["order"]), r["method"]
        groups.setdefault(key, []).append(r)
    previous = {}
    for (budget, order, method), group in sorted(groups.items()):
        hv = np.array([float(r["hypervolume"]) for r in group])
        measured = np.array([float(r["measured_excess_db"]) for r in group])
        measured = measured[np.isfinite(measured)]
        rates = []
        for r in group:
            key = order, method, int(r["seed"])
            old_hv, old_s = previous.get(key, (0., 0.))
            new_hv, new_s = float(r["hypervolume"]), float(r["seconds"])
            if new_s > old_s:
                rates.append(3600 * (new_hv-old_hv)/(new_s-old_s))
            previous[key] = new_hv, new_s
        yield {
            "evaluations": budget, "order": order, "method": method, "seeds": len(group),
            "hv_min": hv.min(), "hv_median": np.median(hv), "hv_max": hv.max(),
            "feasible_fraction": sum(int(r["feasible"]) for r in group)/(len(group)*budget),
            "median_screen_s": np.median([float(r["seconds"]) for r in group]),
            "median_delta_hv_per_hour": np.median(rates) if rates else np.nan,
            "adaptive_passes": sum(int(r["passed"]) for r in group),
            "rechecked": sum(int(r["rechecked"]) for r in group),
            "on_target": len(measured), "meets_both": int(np.sum(measured <= 0)),
            "median_measured_excess_db": np.median(measured) if len(measured) else np.nan,
        }


def finalists(directory, rows):
    """Pair switching results with the very same adaptive candidate, not the best estimate."""
    for r in rows:
        if not int(r["simulated"]):
            continue
        cell = directory / f"{r['order']}-{r['seed']}-{r['method']}"
        row, path = _switching(cell, r["generation"])
        i = int(row["candidate"])
        with np.load(path, allow_pickle=False) as data:
            estimate = data["objectives/distortion_db"][i]
            gain = data["objectives/audio_gain_db"][i]
        yield {k: r[k] for k in ("evaluations", "order", "method", "seed")} | {
            "audio_gain_db": gain, "estimated_excess_db": estimate,
            "measured_excess_db": r["measured_excess_db"],
            "difference_db": float(r["measured_excess_db"]) - estimate,
        } | {k: row[k] for k in ("status", "thd_db", "imd_db", "startup", "clip_positive", "clip_negative")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", dest="directory", required=True, type=Path)
    p.add_argument("--backend", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--workers", type=int, help="concurrent searches (CUDA: 4, CPU: 1)")
    p.add_argument("--budget", type=int, choices=BUDGETS, default=BUDGETS[-1])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report-only", action="store_true", help="summarize existing runs without simulating")
    args = p.parse_args()
    workers = worker_count(p, args)
    options = replace(DEFAULT_OPTIONS, backend=args.backend)
    if not args.report_only:
        run_directory(args.directory, 'convergence', {'backend': args.backend, 'methods': METHODS,
                                                     'budgets': BUDGETS}, resume=args.resume)
    table = args.directory / "convergence.csv"
    rows = []
    if table.exists():
        with table.open() as file:
            rows = list(csv.DictReader(file))
    summary = args.directory / "summary.csv"
    if args.report_only and not rows:
        p.error("no completed runs in convergence.csv")
    done = {(int(r["evaluations"]), int(r["order"]), int(r["seed"]), r["method"]) for r in rows}
    trials = {}
    for budget in BUDGETS:
        if args.report_only or budget > args.budget:
            break
        jobs = [(order, seed, method) for order in (3, 6, 10) for seed in range(229, 234)
                for method in METHODS if (budget, order, seed, method) not in done]
        if not jobs:
            continue

        def search(job, budget=budget):
            order, seed, method = job
            problem = study(order)
            directory = args.directory / f"{order}-{seed}-{method}"
            if job not in trials:
                trials[job] = Trial(directory, problem, method, seed=seed, population=128, options=options,
                                    resume=directory.exists())
            result, checks = trials[job].analyze(budget//128, 6, 1)
            if checks is not None:
                result["on_target"] = _inline(checks)
            return report(directory, result, problem)

        for result in schedule(search, jobs, workers):
            rows.append(result)
            _csv(table, rows)
            print(budget, result["order"], result["seed"], result["method"],
                  result["hypervolume"], result["passed"], flush=True)
    _csv(summary, list(summarize(rows)))
    if checks := list(finalists(args.directory, rows)):
        _csv(args.directory / "finalists.csv", checks)


if __name__ == "__main__":
    main()
