"""Reproducible Sobol baseline: uv run --locked python -m socd.opt --help."""
import argparse
import csv
import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from socd._files import output

from . import DEFAULT_OPTIONS, Problem, Requirements, Space


def main():
    parser = argparse.ArgumentParser(description="Screen nominal feedback populations by total loop order.")
    parser.add_argument("--orders", type=int, nargs="+", choices=range(3, 13), default=range(3, 13))
    parser.add_argument("--feedback", choices=("voltage", "mixed"), nargs="+", default=("voltage", "mixed"))
    parser.add_argument("--power", type=int, default=5, help="2**power designs per family and order")
    parser.add_argument("--seed", type=int, default=229)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--requirements", type=json.loads, default={}, help="JSON object overriding Requirements")
    parser.add_argument("--modulation-depth", type=float, help="symmetric stability requirement, e.g. 0.84 for 8–92%% duty")
    parser.add_argument("--min-delay-ns", type=float, help="optimize nominal delay from this floor, with ±5%% checks")
    parser.add_argument("--force", action="store_true", help="replace an existing CSV")
    parser.add_argument("--out", type=Path, help="new CSV file for all rows, including failures")
    args = parser.parse_args()
    if not 0 <= args.power <= 20 or args.seed < 0:
        parser.error("use a power from 0 to 20 and a nonnegative seed")
    try:
        requirements = Requirements(**args.requirements)
        if args.modulation_depth is not None:
            if "stability_duty_range" in args.requirements:
                parser.error("choose --modulation-depth or stability_duty_range, not both")
            requirements = requirements.with_modulation(args.modulation_depth)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    options = replace(DEFAULT_OPTIONS, backend=args.backend)
    policy = json.dumps(asdict(requirements), separators=(",", ":"))
    if args.force and not args.out:
        parser.error("--force requires --out")
    try:
        with (output(args.out, force=args.force) if args.out else nullcontext()) as temp, \
                (temp.open("w", newline="") if temp else nullcontext()) as file:
            _screen(args, requirements, options, policy, file)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.out:
        print(f"Saved {args.out}")


def _screen(args, requirements, options, policy, file):
    writer = csv.writer(file) if file else None
    header = True
    print("order feedback   rows coverage converged stable retry pass  best THD   best IMD   seconds")
    for order in args.orders:
        for feedback in args.feedback:
            space = Space(order, feedback)
            problem = Problem(space, requirements=requirements)
            if args.min_delay_ns is not None:
                problem = problem.with_delay(args.min_delay_ns*1e-9)
                space = problem.space
            points = space.sobol(args.power, args.seed)
            covered = converged = stable = retry = passed = 0
            thd = imd = np.inf
            start = perf_counter()
            for offset in range(0, len(points), 128):
                batch = points[offset:offset+128]
                result = problem.evaluate(batch, options=options)
                if args.min_delay_ns is not None:
                    result.diagnostics["delay_s"] = space.values(batch)["delay_s"]
                ok = result.feasible
                c = result.constraints
                covered += (~c["missing_mode"]).sum()
                converged += (~c["unconverged"]).sum()
                stable += result.stable.sum()
                retry += result.retry.sum()
                passed += ok.sum()
                thd = result.objectives["thd_db"][ok].min(initial=thd)
                imd = result.objectives["imd_db"][ok].min(initial=imd)
                if writer:
                    columns = {"feasible": ok, "retry": result.retry, **result.objectives, **c, **result.diagnostics}
                    if header:
                        writer.writerow(["order", "feedback", "seed", "index", "coordinates", "requirements", *columns])
                        header = False
                    for i, x in enumerate(batch):
                        writer.writerow([order, feedback, args.seed, offset+i, json.dumps(x.tolist()), policy,
                                         *(v[i] for v in columns.values())])
            best = f"{thd:9.2f}  {imd:9.2f}" if passed else "        -          -"
            print(f"{order:5} {feedback:8} {len(points):6} {covered:8} {converged:9} {stable:6} {retry:5} {passed:4} "
                  f"{best} {perf_counter()-start:8.2f}", flush=True)


if __name__ == "__main__":
    main()
