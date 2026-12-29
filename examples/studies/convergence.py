"""Compare cumulative evaluation budgets with paired initial populations."""
from socd.opt import Objective, Problem, Space, Study

problem = Problem(
    Space(6, "voltage"),
    [Objective("distortion_db", -40, 50), Objective("audio_gain_db", 65, 15)],
)
study = Study(problem, methods=["sobol", "nsga2"], seeds=[229, 230],
              population=32, budgets=[32, 64, 128], adaptive=2)

if __name__ == "__main__":
    for row in study.run("runs/convergence").summary():
        print(row["job"], row["evaluations"], row["hypervolume"], row["passed"])
