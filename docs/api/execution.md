# Execution

Import from `socd.execution`. Use the solvers directly for a known device. Use a scheduler to measure alternative allocations for a repeated workload, including its analysis cost. See [the batching guide](../guides/batches.md) for a mixed workload.

::: socd.execution.Batch

`engine` is an [Analytic](analytic.md) or [Switching](switching.md) instance. `loops` supplies the circuit axis. Pass solver keyword arguments such as `duty` or `duration` directly. Switching `initial` and `tones_by_row` must each have one entry per circuit if supplied. The scheduler slices them together with the circuits. The shared drive schedule is not a per-row array.

`analyze=None` returns the simulation batch. Otherwise a pure, hashable callable receives a `CycleBatch` or `TraceBatch` and returns a result batch, NumPy array or list with the same leading length. Do not assume execution order, rely on side effects or reduce across different circuits. The callable can run on several worker threads. Use the same callable object for calibration and execution.

::: socd.execution.Scheduler

- `devices` is a nonempty ordered sequence of distinct device names. `"cuda"` means `"cuda:0"` here. Use canonical indices such as `"cuda:1"`, not `"cuda:01"`. `cpu_threads` must be a positive integer.
- `calibrate` accepts the same engine, loops, analysis and options as `run`. `calibrate_mixed` accepts an ordered sequence of independent batches. Both warm each plan and time `repeats` executions (positive integer). Values are median wall-clock seconds, not rates.
- `run` returns the batch or callback result in caller order. `run_mixed` returns a list of these in job order. A single device needs no calibration. Multiple devices require matching profiles in this scheduler instance. Reuse the same settings, shape, batch order and analysis, or recalibrate.
- Independent jobs may overlap. If switching needs a selected periodic cycle, solve and select it **before** submitting the dependent job. Worker exceptions propagate to the caller.

```python
from functools import partial
from socd.analysis import measure_spectrum
from socd.execution import Scheduler
from socd.sim import Loop, Switching

loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
queue = Scheduler(["cpu"], cpu_threads=2)
lines = partial(measure_spectrum, frequencies_hz=[0, 1000])
engine = Switching()
scores = queue.calibrate(engine, [loop] * 8, duration=.001, analyze=lines, repeats=1)
best = min(scores, key=scores.get)
print(best.policy, best.counts, scores[best])
values = queue.run(engine, [loop] * 8, duration=.001, analyze=lines)
assert values.shape == (8, 2)
```

::: socd.execution.Plan

A plan is an immutable calibration key. Each tuple in `counts` corresponds to a group of similar circuits within one batch; columns follow device order. A zero count means no rows from that group on that device. `policy` is one of:

| Policy | Execution |
| --- | --- |
| `static` | Concurrent device queues with fixed assignments |
| `sequential` | Finish all device slices for a job before starting the next job |
| `steal` | Idle devices may claim an unstarted slice; running simulations never migrate |

Calibration profiles are local to the scheduler. Execution updates the chosen plan's score; a previously returned timing dictionary is a snapshot. The scheduler does not infer dependencies or persist profiles.
