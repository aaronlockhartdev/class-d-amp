"""Compare a Sobol baseline with evolution on a small post-filter controller."""
from socd.opt import (
    Architecture,
    Controller,
    Objective,
    Problem,
    Range,
    RealPole,
    RealZero,
    Study,
)

lead = Controller(
    poles=[RealPole(Range(220e3, 660e3, "pole_hz"))],
    zeros=[RealZero(Range(60e3, 210e3, "zero_hz"))],
)
problem = Problem(
    space=Architecture.from_paths(lead),
    objectives=[Objective("distortion_db", -40., 50.), Objective("audio_gain_db", 65., 15.)],
)
study = Study(problem, methods=["sobol", "nsga2"], seeds=[229], population=16,
              budgets=[32, 64], adaptive=2, switching=1)

if __name__ == "__main__":
    print(study.run("runs/lead").summary())
