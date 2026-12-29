"""Search independent voltage and current feedback paths across three loads."""
from socd.opt import (
    Architecture,
    Controller,
    Objective,
    Plant,
    Problem,
    Range,
    RealPole,
    RealZero,
    Study,
)

voltage = Controller(
    poles=[RealPole(Range(220e3, 660e3, "pole_hz"))],
    zeros=[RealZero(Range(60e3, 210e3, "zero_hz"))],
)
current = Controller(
    sensor="current", gain=Range(-.01, .01, "current_weight"),
    poles=[RealPole(100e3)], zeros=[RealZero(50e3)],
)
problem = Problem(
    Architecture.from_paths(voltage, current),
    [Objective("distortion_db", -40, 50), Objective("idle_spread_hz", 0, 200e3)],
    plants=[Plant(load_ohm=r) for r in (4, 3, 6)],
)
study = Study(problem, population=16, budgets=[64], adaptive=2)

if __name__ == "__main__":
    print(study.run("runs/load_sensitivity").summary())
