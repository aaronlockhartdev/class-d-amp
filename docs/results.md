# Interpret a simulation or search

## Can I use this sweep?

Check these separately, in order:

1. **Mode selection.** When `selection_required` is true, inspect
   `loop.solve().branches`. Choose a `target_frequency_hz` based on the
   intended idle frequency. Selecting a branch doesn't make it stable.
2. **Coverage.** `full_duty_coverage` requires a complete search and valid
   cycles at every sampled duty. Read `sweep.status` at gaps. Missing values
   are unknown, not zero.
3. **Convergence.** `converged` checks agreement at two numerical resolutions.
   It doesn't certify stability, the accuracy of a distortion estimate, or
   behavior between samples.
4. **Stability.** Check `sweep.stability_status` over your required interval.
   A spectral radius below one means small perturbations decay. Near one they
   can take many cycles to settle. Check for skipped, marginal or unresolved
   samples rather than relying on a single maximum.
5. **Other modes.** A stable competitor may be unreachable from normal
   startup but reachable after clipping. Compare modes at the same
   [applied input](api.md#fixed-input-solve-prototype), then test the
   [actual disturbance](transients.md#overload-and-recovery).

For example, the [first simulation](quickstart.md) is stable over 10–90%
duty and unstable near 5% and 95%. Both sweeps converge. Under the
optimizer's default requirements, instability outside 10–90% is reported
but isn't itself a rejection. A missing cycle anywhere in the requested
characterization interval still fails coverage.

## Which candidate is better?

Start with `run.summary()` or `socd opt report DIRECTORY`. Each row covers
one method, seed and cumulative screen budget.

| Field | What it answers |
| --- | --- |
| `feasible` / `evaluations` | How many screens met every constraint and returned finite objectives? Repeated proposals count. |
| `front` | How many distinct tradeoffs survived dominance filtering in this search? |
| `hypervolume` | How much objective space does this front cover, relative to the specified reference point? |
| `passed` / `rechecked` | How many shortlisted designs still passed adaptive analysis? |
| `on_target` / `simulated` | How many stayed on the intended mode by the carrier, switching-rate and gap checks on every plant? |

A candidate dominates another if it's no worse on every objective and
better on at least one. A Pareto front contains the candidates no other
candidate in that search dominates. It has no built-in winner. For
example, pick the lowest distortion among designs above a minimum gain.
If the filter leaves no designs, report that rather than relaxing it silently.

Here are the two fronts from the [lead-controller search](first-search.md).
At a gain floor of 31 dB, the far-left NSGA-II point misses the requirement.
The highlighted Sobol candidate clears it and has the lowest estimated
distortion among the remaining designs.

![Two Pareto fronts with a 31 dB gain floor and the selected Sobol candidate at 31.20 dB](images/pareto.png)

```python
from socd.opt import Run

front = Run.open("runs/lead").pareto()
choices = [c for c in front if c.metrics["audio_gain_db"] >= 31]
if choices:
    selected = min(choices, key=lambda c: c.metrics["distortion_db"])
    print(selected.id)  # sobol-229:3:4
else:
    print("No candidate met the 31 dB floor")
```

Hypervolume rewards better tradeoffs and broader coverage. Each objective
maps `best` to 0 and `reference` to 1. A point can beat `best`, so volume
can exceed one. Compare only matching objectives, scales, plants, tests
and budgets. Compare several seeds before attributing a change to the
algorithm. `adaptive_hv` covers a subset, so a lower value needn't indicate
a numerical problem.

## Was distortion actually low?

For default measurements, `distortion_db` is the larger of
`THD_dB + 110` and `IMD_dB + 115`. At zero, both targets are met and at least one is met exactly;
a positive value means at least one target was missed. For example,
−112 dB THD and −111 dB IMD give **+4 dB**, set by IMD.

Screen and adaptive scores both use the configured estimator: static by
default, or the [slew correction](distortion.md#slew-correction). In
`run.finalists()`, read each candidate's `switching` rows separately
from `metrics`. Check `status` before comparing the worst simulated THD and
IMD over all plants. An off-target spectrum cannot establish a low
distortion score. Check `startup`, `clip_positive` and `clip_negative`
separately: staying on mode during the tone tests does not imply recovery.

The [deep-null example](distortion.md) shows why the order of two designs
can reverse after switching verification. Neither score includes all
hardware losses, parasitics or noise.
