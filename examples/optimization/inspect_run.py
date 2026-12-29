"""Inspect a saved candidate, then explicitly reanalyze the design."""
import argparse

from socd.opt import Run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--id")
    args = parser.parse_args()
    run = Run.open(args.directory)
    if args.id:
        selected = run.candidate(args.id)
    else:
        candidates = run.finalists() or run.pareto()
        if not candidates:
            parser.error("no feasible designs saved")
        selected = candidates[0]  # An example, not a ranking.
    print(selected.id, selected.parameters)
    print("Screen:", selected.metrics, "failures:", selected.screen.failures)
    if selected.adaptive:
        print("Adaptive:", selected.adaptive.objectives, "failures:", selected.adaptive.failures)
    for measurement in selected.switching:
        print(measurement)
    limits = run.study.problem.requirements
    target = limits.target_frequency_hz or sum(limits.idle_frequency_range_hz)/2
    print(selected.amplifier().characterize(limits.characterization_duty_range, target_frequency_hz=target))
