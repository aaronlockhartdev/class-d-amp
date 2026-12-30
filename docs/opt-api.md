# Optimizer API: socd.opt

Import the names below from `socd.opt`. The `opt` extra supplies search
algorithms. Evaluating a design space and reading a saved run don't require
the algorithms. For a worked example, start with [First controller search](first-search.md).

## Range and roots

`Range(low, high, name=None, linear=False)` gives one variable finite, increasing bounds.
A number fixes a value. Reuse a range **object** or a name (a Python
identifier) to tie parameters. Two separate unnamed ranges with equal
bounds vary independently. Shared bounds and mappings must agree.

| Constructor | Meaning |
| --- | --- |
| `RealPole(frequency)`, `RealZero(frequency)` | One root. Use a fixed 0 for an origin root. |
| `ComplexPolePair(frequency, q)`, `ComplexZeroPair(frequency, q)` | Conjugate pair with positive natural frequency and Q strictly above 0.5. |

All accept `right_half_plane=True` as a keyword for nonzero roots.
Frequencies in the optimizer are **Hz**, unlike the rad/s roots supplied
to `Loop.from_zpk`. Variable frequencies and Q use positive log scales.
Gains and link rates use a symmetric sinh mapping if the bounds are
opposites, otherwise linear. Set `Range(..., linear=True)` to use linear spacing instead.

```python
from socd.opt import Architecture, ComplexPolePair, ComplexZeroPair, Controller, Range

corner = Range(10e3, 40e3, "corner_hz")
path = Controller(poles=[ComplexPolePair(corner, 2.)],
                  zeros=[ComplexZeroPair(corner, 1.)])
space = Architecture.from_paths(path)
assert space.dimension == 1
assert space.values([[.5]])["corner_hz"].item() == 20000
```

## Controller and Architecture

`Controller(*, poles, zeros=(), gain=1., sensor="voltage", taps=(), reference=None)`
describes one proper path. A pair counts twice; there must be at least as
many poles as zeros. `gain` multiplies normalized factors. Use `poles=[]`
for a static path.

- `sensor`: capacitor `"voltage"`, inductor `"current"` or `"bridge"`.
  Distinct extra sensors in `taps` get adjustable weights into the same
  states and a direct weight. Separate controllers have separate states.
- `reference`: `"error"` drives the controller with sensor error,
  `"comparator"` injects the reference at the comparator, `"none"`
  contributes no reference. By default the first voltage-led path takes
  `v_C − r`; ordinary auxiliary paths are feedback only. A path with an
  origin pole uses its own sensor error for DC balance. A non-voltage
  first path (including a bare transfer) otherwise uses comparator injection.
  Routing is fixed, not a search coordinate.

| Constructor | Scope |
| --- | --- |
| `Architecture.from_paths(*controllers, links=())` | Sum the paths around one LC plant. Each link is a pair of zero-based controller state indices, source then destination. [Link details](optimization.md#controller-state-links). |
| `Architecture.transfer(controller)` | Treat one complete transfer as feedback, using the plant delay but no LC or load. Supply the default sensor and no taps. |
| `Architecture(feedback, *, reference=None)` | Parse a [benchmark shorthand](optimization.md#free-pole-zero-and-sensor-structures) string. An explicit reference overrides the first path. |
| `Architecture.voltage_structures(order, integrators=True)` | Enumerate proper voltage path structures by root count. |
| `Space(order, feedback="voltage", reference="error")` | Restricted cascade with `"voltage"` or `"mixed"` sensing. Use `reference="comparator"` to reproduce the old drive. See [bounds](optimization.md#design-space). |

Both space types expose `order`, `dimension` and `feedback`. Order includes
the two plant states unless using `transfer`. `Space` and shorthand
architectures accept total orders 3–12.
`Architecture.describe()` lists the signal routing, fixed values and
coordinate mappings. The following methods use unit coordinates in [0, 1]:

| Method | Result |
| --- | --- |
| `sobol(power, seed)` | Scrambled samples of shape `(2**power, dimension)`. |
| `values(points)` | Physical parameters keyed by name, one array per coordinate. Pass a matrix even for a single design. |
| `decode(points, plant=Plant())` | Batched feedback `Loop`. This projection excludes the external input. |
| `amplifier(point, plant=Plant())` | Driven test `Amplifier` from **one** coordinate vector. Use it to check reference-driven integrators. |

## Problem

`Problem(space, objectives=None, requirements=Requirements(), measurements=Measurements(), plants=(Plant(),))`
binds the design variables to a nonempty list of distinct objective metrics
and at least one plant. The first plant is nominal.

- `Plant(load_ohm=4., inductance_h=30e-6, capacitance_f=680e-9, delay_s=150e-9, speaker=None, parallel_rc=None)`.
  Each instance represents one complete load, filter and delay combination.
- `Requirements(...)` sets [hard constraints and analysis ranges](optimization.md#requirements).
- `Measurements(...)` sets `thd` pairs of (Hz, peak modulation), `imd_tones`
  in Hz, `imd_levels` per tone, `bandwidth_hz`, `thd_target_db` and
  `imd_target_db`. Screen and adaptive evaluation both use the
  [slew correction](distortion.md#slew-correction). Switching verification
  simulates the same stimuli with frequency-dependent windows.
  [Default stimuli](optimization.md#what-passes).
  Both configuration classes take keyword arguments.
- `Objective(metric, best, reference)` scales `best` to 0 and `reference`
  to 1. Lower scaled scores win. To maximize `audio_gain_db`, for example,
  set `best=65, reference=15`. `problem.scales` maps each metric to its endpoints.

`problem.with_delay(minimum_s=50e-9)` returns a new problem with a final
logarithmic propagation-delay coordinate, ±5% first-load corners and, for
LC models, nominal and slow open circuits. Generate points from the new
`problem.space`; `space.values(points)["delay_s"]` gives nominal seconds.
[Corner scaling and limits](optimization.md#optimizing-propagation-delay).

`problem.evaluate(points, *, mode="screen", options=DEFAULT_OPTIONS)`
returns an `Evaluation`. Use `mode="adaptive"` to refine. Default search
options use CPU, a 10 kHz–1 MHz search band and a CUDA workspace setting
of 512 MiB. Pass [SolverOptions](api.md#numerical-options) with stability enabled.

Use `problem.resolved_objectives` to inspect the active set. Explicit choices
stay fixed when you replace plants; defaults follow the new plant set.
Omit `objectives` to use the [benchmark metrics](optimization.md#what-passes).
Gain and stable modulation are positive-direction metrics: higher is better.
Only the scaled scores used by the optimizer reverse their direction.

### Speaker loads

`speaker_loads(nominal_ohms=(2., 4., 8.), *, verification=False, plant=Plant(), include_open=True)`
returns a tuple of `Plant` objects. Pass one rating or a sequence of distinct positive
ratings. The first is the nominal resistor. `plant` supplies L, C and delay.
The larger deterministic verification set includes the training set; use set
difference for unseen loads. With the default ratings the sets have 12 and 88 members.

```python
from socd.opt import Objective, Problem, Requirements, Space, speaker_loads

ratings = (4., 8.)  # or e.g. 6. for a single nominal impedance
training = speaker_loads(ratings)
held_out = [p for p in speaker_loads(ratings, verification=True) if p not in training]
problem = Problem(Space(6), [Objective('distortion_db', -40, 50),
                             Objective('audio_gain_db', 65, 15)],
                  requirements=Requirements(characterization_duty_range=(.1, .9)),
                  plants=training)
assert training[0].load_ohm == 4. and held_out
```

- A plain `Plant(r)` is a resistor. `Plant(r, speaker=Speaker(coil_h, resonance_hz,
  q, dc_ratio=.8, peak_ratio=5., loss_ohm=None))` treats `r` as the driver rating.
  The impedance is `Re + (s Le || Rloss) + (Rm || s Lm || 1/(s Cm))` with
  `Re = r*dc_ratio`, `Rm = r*peak_ratio - Re`, `Lm = Rm/(ω₀ q)` and
  `Cm = q/(ω₀ Rm)`. Omitting `loss_ohm` gives an ideal coil. The peak ratio
  excludes the coil contribution. These synthetic curves exercise the switching
  band as well as audio; they are not measured speaker impedances.
- `parallel_rc=(ohms, farads)` adds a series RC branch across the load. `Plant(None)`
  is an open circuit and must follow a loaded plant. It checks operating limits and
  local stability above the undamped LC resonance, but contributes neither audio
  objectives nor switching measurements. This is not an electrical safety test.
- Driver and shunt states participate in the return map without increasing design
  order. Slow mechanical modes can have radii above 0.999. `max_spectral_radius`
  applies to **all** modes; the default 1 still rejects marginal and unstable modes.
  Adaptive driver checks allow up to 2,048 duty evaluations. For driver loads,
  optimizer verification uses 16 coherent periods and allows 30 ms for startup
  to distinguish slow settling from a failed start. Clip tests still end at 3 ms.

### Evaluation

Fields are dictionaries of arrays, one value per input row.

| Field | Contents |
| --- | --- |
| `objectives` | Chosen metrics in physical units, before scaling. `distortion_db` combines THD and IMD; `audio_gain_db` is minimum normal-range loop gain. |
| `constraints` | Every value must be finite and ≤ 0. A true failure flag violates a constraint. |
| `diagnostics` | Includes `idle_hz`, `normal_max_radius`, `stable_modulation`, `first_instability_duty` and competitor flags. With explicit objectives, also includes the underlying measurements. |

`stable` checks coverage and confirmed local stability in the required
range. `feasible` additionally requires all constraints, including the
radius ceiling, and finite objectives. `retry` identifies rows where only
the resolution check failed among the constraints. Multiple plants use
worst-case scores and constraints, with `idle_spread_hz` available for two
or more plants. [Interpret results](results.md).

## Study

`Study(problem, methods=("nsga2",), seeds=(229,), budgets=(512,), population=64,
adaptive=0, switching=0, options=DEFAULT_OPTIONS)`

- [`methods`](cli.md#choosing-a-search-method): distinct names from `sobol`, `nsga2`, `nsga3`, `moead`, `gde3`, `cmaes`.
  Seeds are distinct nonnegative integers. `jobs` maps job IDs to method/seed pairs.
- `population`: power of two ≥ 16. `budgets`: strictly increasing positive
  multiples of population. The same optimizer advances across budget boundaries;
  only resuming an interrupted job requires replay. `evaluations` is the last budget times the job count.
- `adaptive`: maximum adaptive rechecks per job per budget. `switching`: maximum
  switching checks of adaptive passes, between 0 and `adaptive`. Neither
  counts against the screen budget.
- Screen budgets count proposed designs, not simulator calls. Within one study
  execution, methods with identical initial coordinates share the first scan.
  Surviving points and other methods can reuse completed adaptive checks and switching results
  at later checkpoints. Every checkpoint still records its own candidate IDs.
  No approximate coordinate matching or sharing across studies is used.

`study.run(directory, *, backend=None, workers=None, resources=None, progress=None, overwrite=None)` creates a
**new** directory and returns a `Run` after completion. The backend override
takes precedence over `options.backend`. CPU defaults to one search at a time
with Numba parallelism. CPU `workers=N` for N > 1 selects `Resources(N)`.
CUDA defaults to four concurrent searches. A callable `progress(run)` gets updates as each job
advances. Use a local filesystem supporting POSIX advisory locks.
To replace an inactive study, pass its exact directory name as confirmation,
e.g. `study.run("runs/lead", overwrite="lead")`. The previous study moves to
`runs/.replaced/lead-<unique suffix>`. Use `Run.resume()` to continue instead.

Study format 3 stores controller declarations and tied ranges, not compiled
parameter slots. Earlier studies cannot be opened or resumed.

## Sharing workers across experiments

Use `resources` instead of `workers` to overlap searches and switching checks
under one CPU budget. Before launch, set `OPENBLAS_NUM_THREADS=1`,
`OMP_NUM_THREADS=1` and the corresponding limit for your BLAS. Use
`NUMBA_NUM_THREADS=1` for GPU hosts and process-per-search experiments.
For batched CPU analysis, leave Numba enough threads for the CPU budget.

```python
from socd.opt import Resources

if __name__ == "__main__":
    resources = Resources(cpu_workers=28, gpu_streams=4)
    run = study.run("runs/frontier", resources=resources)
    # After an interruption: Run.open("runs/frontier").resume(resources=resources)
```

A new run infers CUDA from positive `gpu_streams`, CPU otherwise. Resumes must
match the saved backend; worker and stream counts can change. Each search
advances through its budgets independently. This doesn't change the study's
selection policy or skip any requested switching measurements.

For custom policies, `resources.execute(jobs)` runs independent generator
jobs. Each yields `(stage, function, inputs)` and receives results in input
order. Only that job waits for its batch.
Generator code (including writes to shared reports) runs on the calling thread.

For deterministic switching jobs only, `switching_key=` can return a hashable
identity for an input. Calls with the same function and key share one result
within this execution, including in-flight calls. Treat those results as
read-only. The study runner keys by exact coordinates and physical plant.

- `search` and `scan` share `gpu_streams` nonblocking CUDA streams on one visible
  device. Set `CUDA_VISIBLE_DEVICES` before launch. Zero selects one CPU
  analysis call at a time, with Numba threads drawn from free CPU slots.
  Pass the matching backend to the numerical functions.
  For CPU-heavy state-space sweeps, `resources.execute(jobs, analysis_processes=True)`
  gives each analysis worker its own Python interpreter. This requires picklable
  search and scan calls, the same entry-point guard as switching, and enough
  GPU memory for a separate CUDA context and allocation pool per worker.
  The default thread pool shares a context and accepts local functions.
- `switching` uses spawned processes; use importable, picklable functions and
  protect the entry point with `if __name__ == '__main__'`.
- `cpu_workers` bounds the total slots, including analysis. Process workers
  and GPU hosts mask Numba to one thread. CPU `analysis_processes=True`
  uses up to `cpu_workers` independent single-threaded processes. BLAS
  settings are not changed.

`execute` returns elapsed seconds, task counts and time waiting for each mix
of stages. Wait times indicate overlap, not hardware utilization. See
`experiments/pilot_execution.py` for a complete checkpointed example.

## Run

`Run.open(directory)` reads a saved Study without executing its Python file.
Keep the entire directory. `run.path` and `run.study` identify the saved plan.

| Method | Returns |
| --- | --- |
| `status()` | Dictionary with `state` (running, stopped or complete), `evaluations`, `total` and per-job `jobs`. |
| `resume(*, workers=None, resources=None, progress=None)` | Same Run after finishing pending work. Requires the search dependencies and an exclusive writer lock. |
| `summary()`, `history()` | Lists of dictionaries with numeric fields decoded, per budget and per generation respectively. History is published at budget boundaries. |
| `pareto()` | Latest nondominated screen candidates for each job, not one combined front. |
| `rechecks()` | All adaptively checked designs, including failures. |
| `finalists()` | Each switching-tested design once, including failed tests. |
| `switching()` | Iterator of (screen ID, measurement dictionary) pairs by job and checkpoint. |
| `candidate(key)` | One stored candidate by the exact ID from a report or a screen ID `method-seed:generation:row` (one-based generation, zero-based row). |

## Candidate

`id` identifies the saved row. `coordinates` contains the unit vector,
`parameters` its physical values and `metrics` the screen objectives.
`screen` and `adaptive` are `Estimate` objects with `objectives`, `constraints`,
`diagnostics`, `feasible` and `failures`. The latest adaptive recheck is
`None` if none ran. The candidate's own `feasible`, `constraints` and
`diagnostics` refer to the screen. `switching` is a tuple of measurements
by checkpoint and plant, empty if untested. All stages use the screen ID.

`candidate.amplifier(plant=0)` and `candidate.loop(plant=0)` reconstruct a
model without simulating it. The index refers to `run.study.problem.plants`.
[Example: recheck a finalist](first-search.md#4-check-the-same-design-in-the-simulator).
