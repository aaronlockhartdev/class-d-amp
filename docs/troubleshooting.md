# Troubleshoot a run

## No oscillation, or the wrong mode

Run `socd sim model.py` without a target to list idle modes. Check that
roots passed to `Loop.from_zpk` are in rad/s, the delay is in seconds and
the feedback path excludes comparator inversion.

- **NO_BRACKET:** widen `SolverOptions(frequency_range_hz=...)` and increase
  `frequency_points`. A missed crossing is not proof that none exists.
- **INVALID_WAVEFORM:** inspect `loop.solve(include_invalid=True)`. Equal
  edge voltages alone don't rule out an extra transition between edges.
- **Multiple idle modes:** choose the intended frequency with
  `--range .1 .9 --target-hz 500000`, for example. Don't select solely by
  largest frequency or smallest radius.
- **BRANCH_LOST:** try a smaller `max_logit_step` and check the search
  band at both duty extremes. The branch may actually end.
- **NO_DC_EQUILIBRIUM:** for a driven integrator, characterize the
  `Amplifier`, not its disconnected `amp.loop`. Check the signs and scaling
  of both input columns. See [DC balance](api.md#solvestatus).

## Coverage or convergence is false

Read `result.diagnostics.refinement_complete` first. A false value means
the scheduler ran out of duty evaluations. Increase `max_evaluations`.
Narrow the duty range only if the smaller interval answers your question.

If the scheduler finished, inspect failed resolution checks. These two
runs have the same duty budget:

```python
from socd.sim import Loop, SolverOptions

loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
result = loop.characterize((.3, .7))
print(result.sweep.duties[~result.diagnostics.converged])
check = loop.characterize((.3, .7), options=SolverOptions(harmonics=2000))
assert check.full_duty_coverage and check.converged
```

This model needs more harmonics to resolve the gain. A larger duty budget
alone won't improve harmonic resolution. A missing or skipped stability
calculation is a third issue; check [StabilityStatus](api.md#stabilitystatus).

## No feasible designs

Check a small batch outside the search. Count failures per constraint;
one candidate can fail several.

```python
import numpy as np
from socd.opt import Problem, Space

space = Space(6)
result = Problem(space).evaluate(space.sobol(5, seed=229))
for name, values in result.constraints.items():
    print(name, np.count_nonzero(~np.isfinite(values) | (values > 0)))
print("resolution-only retries:", result.retry.sum())
```

[Retry](optimization.md#rechecks-and-corners) inconclusive rows at higher
resolution. For `idle_low` or `idle_high`, check the plant delay and bounds.
For corner-only failures, evaluate each plant separately at the **same**
coordinates. Don't discard the failing load from the final check.

## The study stopped or appears stuck

- Run `socd opt status runs/lead`. A run at 100% of screens can still be
  doing adaptive or switching checks. The first batch may compile kernels.
- If stopped, run `socd opt resume runs/lead`. Reuse the same environment
  and backend. If another writer holds the lock, monitor it with
  `socd opt watch runs/lead`. Do not delete checkpoints or edit `study.json`.
- A changed configuration or divergent replay needs a **new directory**.
  Keep the old one for inspection. Research benchmark folders are not
  Study runs; use [the benchmark runner](benchmark.md) to resume those.
- Missing search or plotting packages? Run
  `uv sync --locked --extra opt --extra plot` and activate the environment
  again. Include every extra you still need when syncing.

## CUDA ran out of memory

First reduce concurrent searches, for example
`socd opt resume runs/lead --workers 1`. For a new study, reduce
the `cuda_batch_size` setting to fit fewer circuits at once.
If **one row** exceeds its workspace, a smaller batch won't help. Raise
`cuda_workspace_mib` only if the GPU has room. That changes the saved
options and needs a new run. See [CUDA memory](backends.md#tuning-gpu-memory-and-throughput).
