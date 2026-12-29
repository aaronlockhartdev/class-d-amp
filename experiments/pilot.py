"""Recheck the voltage pilot, its lead-pole trim and local finalists across LC/load/delay corners."""
from dataclasses import replace
from itertools import product

import numpy as np

from socd.opt.loads import NOMINAL, Plant
from socd.opt.screen import DEFAULT_OPTIONS, Problem, Requirements
from socd.opt.space import Space
from socd.opt.verify import switching

# First adaptive MOEA/D shortlist member, seed 231, 64 x 10 nominal search.
PILOT = (.4897382631867338, .5241473937933147, .12497908146489226, .8964934811219181,
         .8849338702857494, .43075507041066885, .09222993720322847, .955309003924909,
         .8146218797297278, .21897330059162493, .1479651880258026, .9371275654154096,
         .5170036185301353, .9524704237738495, .8736050367481145, .44523800327551455)


def main():
    import csv
    import sys

    space = Space(10, reference="comparator")
    options = replace(DEFAULT_OPTIONS, harmonics=1500)
    limits = Requirements()
    plants = [NOMINAL, *(Plant(*values) for values in product(
        (2., 4., 8.), (27e-6, 33e-6), (646e-9, 714e-9), (142.5e-9, 157.5e-9)))]
    # Zero-based indices of the three local Sobol finalists (see README).
    trim = np.array(PILOT)
    trim[0] -= .04
    local = trim + .04*(2*space.sobol(8, 231)-1)
    points = {"original": PILOT, "trim": trim, **{str(i): local[i] for i in (186, 231, 17)}}
    writer = None
    for plant in plants:
        problem = Problem(space, requirements=limits, plants=[plant])
        check = problem.evaluate(list(points.values()), mode="adaptive", options=options)
        for i, (name, x) in enumerate(points.items()):
            row = {"design": name, **plant.config(), "feasible": check.feasible[i],
                   "violations": " ".join(k for k, v in check.constraints.items() if not v[i] <= 0),
                   **{f"estimate_{k}": v[i] for k, v in check.objectives.items()},
                   "radius": check.diagnostics["normal_max_radius"][i],
                   **switching(space, x, plant, limits, options)}
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
