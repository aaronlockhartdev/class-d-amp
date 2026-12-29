# Run simulations and studies

With Python 3.13, install from the checkout with `uv sync --locked --extra opt --extra plot`
and activate the environment. Or install `.` or `'.[opt,plot]'` with pip.
`socd --help` lists commands without loading a solver. The examples are ordinary
files in the repository, not a registry in the package. Copy them to start a new design.

## Simulate a model

```sh
socd sim examples/simulation/modes.py
socd sim examples/simulation/modes.py --range 0.1 0.9 --target-hz 500000 --plot modes.svg
socd sim examples/simulation/loop.py --duties 0.1 0.3 0.5
```

The file defines a top-level `model` (a [Loop or Amplifier](api.md)).
The default lists feedback modes at 50% duty. `--duties` lists modes on an
increasing grid. `--range LOW HIGH` characterizes a branch, and `--target-hz`
selects the nearest idle mode. A target without a range uses 5–95% duty.
For an amplifier, mode discovery uses its feedback loop; characterization
also uses the reference to balance driven integrators. Use Python for
fixed-input solves, transients and distortion tests.

The optional `--plot` saves the results of this analysis. For a batch also
specify `--row 0` (or another zero-based circuit index). Unstable modes aren't
the same as failed solves. Review coverage, convergence and stability separately.

## Define a study

A study file defines `study`. These commands execute **trusted Python**,
including top-level imports: `sim`, `opt describe` and `opt run`.
Put direct execution behind `if __name__ == "__main__":`.

```python
from socd.opt import Architecture, Controller, Objective, Problem, Range, RealPole, RealZero, Study

lead = Controller(
    poles=[RealPole(Range(220e3, 660e3, "pole_hz"))],
    zeros=[RealZero(Range(60e3, 210e3, "zero_hz"))],
)
problem = Problem(
    Architecture.from_paths(lead),
    [Objective("distortion_db", -40, 50), Objective("audio_gain_db", 65, 15)],
)
study = Study(problem, methods=["sobol", "nsga2"], seeds=[229],
              population=16, budgets=[32, 64], verify=2, simulate=1)
```

The budgets are cumulative **per method and seed**: this screens 128 designs,
not 192. Each checkpoint rechecks up to two candidates adaptively and runs one
switching simulation per plant if a candidate passes. Verification is additional
work. A positive distortion score means at least one test exceeded its target.
See [optimization](optimization.md) for bounds, plants, test levels and constraints.

```sh
socd opt describe examples/optimization/lead.py
socd opt run examples/optimization/lead.py --out runs/lead
# In another terminal
socd opt runs
socd opt status runs/lead
socd opt watch runs/lead
# After interruption
socd opt resume runs/lead
```

Or call `study.run("runs/lead")` from Python. Each run needs a new directory;
the default is `runs/<file stem>`. CPU execution uses one worker. For independent
searches on a CUDA host add `--backend cuda` (four workers by default). Reduce
`--workers` if necessary. An interrupted run retains its backend and numerical
options but can resume with fewer workers. Use a local filesystem on Linux or
macOS: the writer holds an advisory lock, so a second resume cannot write at once.
For remote jobs, run the same commands over SSH on the compute host, for example
`ssh compute-host 'cd /path/to/project && .venv/bin/socd opt status runs/lead'`.

Progress counts saved screen evaluations, not jobs. A run can still be checking
a candidate at 100%. The displayed ETA extrapolates recent screening throughput;
it cannot predict verification time. A stopped job may show its last active
phase. Completed generations replay from checkpoints without being simulated again.

Runs from before the slew-only estimator and frequency-dependent switching
windows remain readable. Start a new run rather than resuming one of those
studies: its saved scores use a different policy.

## Inspect or reuse a design

```sh
socd opt report runs/lead
socd opt pareto runs/lead
socd opt candidate runs/lead sobol-229:1:10
socd opt compare runs/lead runs/another
```

`report` separates the estimated screen front, adaptive pass counts and
switching-test results. Staying on the intended mode does not imply meeting
distortion targets or recovering from clipping. Compare hypervolumes only at
matching objectives, scales and conditions.

```python
from socd.opt import Run

run = Run.open("runs/lead")
print(run.status())
for member in run.pareto():
    print(member.id, member.parameters, member.metrics)
for checked in run.finalists():
    print(checked.id, checked.switching)
```

- `run.summary()` and `run.history()` return the checkpoint and generation CSV
  records as dictionaries of strings. History is published at budget boundaries.
- `run.pareto()` returns the latest screen front **per search**, not a global
  ranking. A screen ID is `method-seed:generation:row` (one-based generation,
  zero-based row). `run.candidate(id)` also works for non-front screen rows.
- `run.finalists()` returns every switching-tested candidate, including failed
  tests. Its ID names the adaptive checkpoint and row. `metrics` are estimates;
  `switching` contains the separate CSV records by plant. No hardware data is inferred.
- `candidate.amplifier(plant=0)` reconstructs the test realization; `candidate.loop()`
  returns its autonomous feedback. Neither runs an analysis. For a driven
  integrator use the amplifier for non-idle duty sweeps.
- `study.json` records the resolved problem, parameter sharing, options and
  budgets. Opening, reporting and resuming use data only, never the original
  Python file. Keep the entire directory and the same software environment.
  This format applies to Study runs, not the separate research or benchmark runners.
