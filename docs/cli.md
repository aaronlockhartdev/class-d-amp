# Run simulations and studies

With Python 3.13, install from the checkout with `uv sync --locked --extra opt --extra plot`
and activate the environment. Or install `.` or `'.[opt,plot]'` with pip.
`socd --help` lists commands without loading a solver. The examples are ordinary
files in the repository, not a registry in the package. Copy them to start a new design.

## Simulate a model

```sh
socd sim examples/simulation/modes.py
socd sim examples/simulation/modes.py --range 0.1 0.9 --target-hz 500000 --out modes.svg
socd sim examples/simulation/loop.py --duties 0.1 0.3 0.5
```

The file defines a top-level `model` (a [Loop or Amplifier](api.md)).
The default lists feedback modes at 50% duty. `--duties` lists modes on an
increasing grid. `--range LOW HIGH` characterizes a branch, and `--target-hz`
selects the nearest idle mode. A target without a range uses 5–95% duty.
For an amplifier, mode discovery uses its feedback loop; characterization
also uses the reference to balance driven integrators. Use Python for
fixed-input solves, transients and distortion tests.

The optional `--out` (also `--plot`) creates parent directories and saves the plot. Use `--force` to replace it. For a batch also
specify `--row 0` (or another zero-based circuit index). Unstable modes aren't
the same as failed solves. Review coverage, convergence and stability separately.

## Interactive experiments

Install the optional workbench with `uv sync --locked --extra workbench` or
`pip install '.[workbench]'`. It includes the optimization and plotting extras.

```sh
socd opt workbench             # configure a new study
socd opt workbench runs/lead   # open a saved study on Monitor
```

The CLI opens a local, token-protected marimo app. Keep its URL private: the
workbench can write files. Choose **New or custom path** for an unused
`runs/trial-NN` suggestion or enter any study directory. **Saved runs** searches
studies under `runs/` and includes a directory passed on the command line.
Switching back restores your typed path. Opening a study never starts or resumes it.

- **Configure** previews the controller, loads, objectives, methods and budget.
  Press **Enter** or leave a text field to update the preview. Expand **Compare methods**
  for all six algorithms or **How search settings work** for examples.
  Hover over **ⓘ** or focus it with **Tab** for short hints.
  **Run new study** starts the previewed plan on CPU.
- **Monitor** shows per-search progress, convergence and checkpoint summaries.
  Progress refreshes every two seconds for active studies. **Refresh results**
  reloads checkpoints. **Resume saved study** uses the saved plan, not the
  controls in Configure.
- **Analyze** lets you choose plot axes, inspect candidates, and compare
  adaptive estimates and switching tests. **Evaluate this load** runs a
  separate adaptive estimate without modifying the study.

### Customize a study

Enter comma-separated **Loads** in ohms, **Seeds** and **Checkpoints** in screens.
Each method runs once per seed. Every design is checked against every load, with
the first load treated as nominal. Checkpoints are cumulative: `32, 64` means
64 screens per search, with rechecks at 32 and 64. Two methods and two seeds
therefore cost 256 screens. Expand **Preview** to see the plan and test counts.

Turn on **Show advanced options** to edit the population size, input reference, output
filter inductance and capacitance, bridge delay, idle frequency limits, stable
duty range, maximum spectral radius and THD/IMD targets. Each checkpoint must
be a positive multiple of the population. For example, with 64 designs per
population, try `64, 128, 256`. The first 64 designs are shared across methods
with the same seed. Hiding the advanced fields keeps their values in effect.

### Replace a run

New runs refuse existing directories by default. To start fresh, open the
existing directory on **Configure**, type its exact final name (e.g. `lead`),
and click **Archive and overwrite**. The CLI asks for the same confirmation:

```sh
socd opt run examples/optimization/lead.py --out runs/lead --overwrite
```

The old directory moves intact to `runs/.replaced/lead-<unique suffix>`
before the new run starts. Open that backup like any other study. Backups
remain on disk until you remove them. Active studies, symlink targets and
directories without a readable study are refused. To continue a stopped
study instead, use `socd opt resume runs/lead`.

## Choosing a search method

Run `socd opt methods` for the short guide. A method decides **which parameter
values to try next**. It doesn't change the amplifier model, constraints or
verification tests. With the same seed, space and population, all methods start
from the same scrambled Sobol batch. Give each at least two populations to see a
difference. With the default population of 16, that's 32 screens per search;
at a 16-screen checkpoint, the methods still tie.

| Method | How it searches | When to try it |
| --- | --- | --- |
| `sobol` | Spreads samples across the parameter ranges without using previous scores. | Establish a baseline for the same budget. |
| `nsga2` | Breeds designs that beat others on the objectives, favoring less crowded parts of the trade-off curve. | Start here for gain versus distortion. |
| `nsga3` | Keeps designs near different directions in objective space so one trade-off doesn't dominate the population. | Compare many objectives at once. |
| `moead` | Splits the problem into weighted goals and shares promising designs between neighboring goals. | Explore a range of priorities, from high gain to low distortion. |
| `gde3` | Uses the differences between existing parameter vectors to propose changes. | Try an alternative to crossover when several controls interact. |
| `cmaes` | Divides the population among four weighted searches that adapt their step sizes and learn which parameters to move together. | Refine promising regions; it can miss trade-offs outside those preferences. |

Start with `sobol` and `nsga2`, then compare several seeds before picking a winner.
See the [benchmark guide](benchmark.md) for weighting and constraint details.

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
              population=16, budgets=[32, 64], adaptive=2, switching=1)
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

Or call `study.run("runs/lead")` from Python. By default each run needs a new directory;
the default is `runs/<file stem>`. With switching tests, the CLI automatically
shares the available CPU slots between analysis and process-isolated switching
tasks. Add `--backend cuda` for up to four concurrent GPU searches. To override
scheduling, `--workers N` selects a CPU budget (N > 1) or N concurrent CUDA
searches with serial switching. Use `--workers 1` for a single job at a time.
An interrupted run retains its backend and numerical
options but can resume with fewer workers. Use a local filesystem on Linux or
macOS: the writer holds an advisory lock, so a second resume cannot write at once.
For remote jobs, run the same commands over SSH on the compute host, for example
`ssh compute-host 'cd /path/to/project && .venv/bin/socd opt status runs/lead'`.

In a terminal, Rich updates the progress bar and per-search table in place.
Redirected output uses plain snapshots instead. Progress counts saved screen evaluations, not jobs. A run can still be checking
a candidate at 100%. The displayed ETA extrapolates recent screening throughput;
it cannot predict verification time. A stopped job may show its last active
phase. Completed generations replay from checkpoints without being simulated again.

Use a new directory for study format 3. Previous study files are not
readable by this version; keep the original checkout to inspect them.

### Saved files

For a search named `sobol-229`, generation 2 is saved like this:

```text
runs/lead/
  study.json
  summary.csv
  sobol-229/
    manifest.json
    progress.json
    history.csv
    pareto.csv
    screen/000002.npz
    adaptive/000002.npz
    switching/000002.csv
```

Stage folders appear only when needed. The last two files contain the
original generation and row for each design. The filename refers to the
checkpoint at which the check ran. Keep the entire directory together.
Use `runs/experiments/` for separate benchmark and research outputs.

## Inspect or reuse a design

```sh
socd opt report runs/lead
socd opt pareto runs/lead
socd opt adaptive runs/lead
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
  records with numeric fields decoded. History is published at budget boundaries.
- `run.pareto()` returns the latest screen front **per search**, not a global
  ranking. A screen ID is `method-seed:generation:row` (one-based generation,
  zero-based row). `run.candidate(id)` also works for non-front screen rows.
- `run.rechecks()` includes adaptive failures and designs not sent to switching.
- `run.finalists()` returns each switching-tested design once. Its ID is the
  original screen ID. `candidate.screen` and `candidate.adaptive` are estimates;
  `candidate.switching` contains measurements by plant and checkpoint.
  No hardware data is inferred.
- `candidate.amplifier(plant=0)` reconstructs the test realization; `candidate.loop()`
  returns its autonomous feedback. Neither runs an analysis. For a driven
  integrator use the amplifier for non-idle duty sweeps.
- `study.json` records the resolved problem, parameter sharing, options and
  budgets. Opening, reporting and resuming use data only, never the original
  Python file. Keep the entire directory and the same software environment.
  This format applies to Study runs, not the separate research or benchmark runners.
