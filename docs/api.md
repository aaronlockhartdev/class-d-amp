# API reference

Import all names below from `socd`. Frequencies are in Hz, delays and decay
times in seconds, phases in radians. The two switching levels are −1 and +1.

## Loop

- `Loop(numerator, denominator, delay=0.)` stores one or more circuits. Use finite
  real coefficients in ascending powers of s and nonnegative delays.
  The ratio must be proper with a nonzero denominator. Supply the feedback path
  from switching node to comparator input. The simulator applies the minus
  sign and pure delay once. Inputs are copied and coefficient arrays are read-only.
- `Loop.from_zpk(zeros, poles, gain, delay=0.)` constructs
  `gain × product(s − zero) / product(s − pole)`. Roots are in rad/s, not Hz.
  Supply complex roots in conjugate pairs. Gain is the leading coefficient
  ratio, not necessarily the DC gain. An empty root list is allowed.

- `Loop.from_state_space(A, B, C, D=0., delay=0., *, input_B=None, input_D=None)`
  accepts real continuous-time systems, `dx/dt = A x + B u + input_B r`,
  `y = C x + D u + input_D r`. Here r is an external input voltage; u is the
  bridge level; supply the path **before** inversion and delay. Use square
  `A (n,n)`, vectors `B (n,)` and `C (n,)`, and scalar D. A B column, C row
  and 1×1 D are also accepted. Prepend a batch axis to any of these shapes;
  a two-dimensional column B or row C denotes one system. To make a batch
  of one unambiguous, use `A (1,n,n)` or a length-one delay vector.

The optional `input_B` and `input_D` follow the shapes of B and D. Without
either, `input_voltage=r` is equivalent to `threshold=r` (zero input vector,
`input_D=-1`). Supplying `input_B` defaults `input_D` to zero instead.
Duty-driven analysis and characterization still use the unforced feedback path.

All three constructors broadcast rows. A root or coefficient vector is shared;
a matrix gives one set per row. A scalar gain or delay is shared, a vector
gives one value per row. Length-one batches broadcast without losing the batch
axis. All rows share the duty grid and numerical options. For unequal orders
use coefficient matrices with trailing zero padding. Do not pad root vectors
with zeros: that adds actual roots at the origin.

```python
from socd import Loop

# Two pole sets, shared zero, individual gains and shared delay.
loops = Loop.from_zpk([-1e5], [[-2e5, -3e5], [-3e5, -4e5]], [1e5, 2e5], 160e-9)
assert loops.solve().status.shape == (2, 1)
```

The harmonic search uses the equivalent rational path
`G(s) = C (sI − A)⁻¹ B + D`, including on CUDA. The time-domain calculations
keep the original states, including modes invisible at the output. A
transfer function alone cannot recover a physical circuit's internal states.
Use explicit matrices if those matter. Scaling and polynomial conditioning
still limit high-order harmonic searches.

```python
from socd import Loop, SolveStatus

# An integrator and instantaneous positive feedback (Figure 4).
loop = Loop.from_state_space([[0.]], [1e6], [1.], D=-1.)
branch, = loop.solve([0.3, 0.5]).branches
assert branch.status[0] == SolveStatus.NO_DC_EQUILIBRIUM
assert round(branch.refined_frequency_hz[1]) == 250000
trace = loop.transient(20e-6, initial=(branch, 1))
assert trace.final_state.x.shape == (1,)
```

### Numerical options

All constructors accept these keyword-only defaults. Pass the same keywords
to `solve` or `characterize` to override them without changing the loop.
An omitted or `None` method option inherits the loop's value.

| Field | Meaning |
| --- | --- |
| `frequency_range_hz=(1e3, 1e6)` | Positive increasing search limits. Include the idle root for characterization. Modes outside this band are invisible. |
| `frequency_points=500` | At least two logarithmic samples. Extra samples are added near lightly damped poles, zeros and harmonic images. |
| `harmonics=500` | Number of square-wave terms. Increase for narrow pulses or low relative degree. |
| `frequency_rtol=1e-10` | Relative bracket tolerance in (0, 1). A tight root tolerance cannot compensate for missed brackets or harmonic truncation. |
| `waveform_points=96` | Samples per switching interval for harmonic polarity, slope and clearance checks, and per constant-drive segment for time-domain polarity. Multiples of 16 from 16 through 256. Fewer samples can miss extra transitions. |
| `max_logit_step=0.18` | Largest continuation step in log odds, from 0.001 through 1. Larger values reduce sampling but can break branch tracking. |
| `stability=True` | Compute local return maps. False skips stability, not harmonic waveform validity checks. |
| `backend="cpu"` | Use `"cpu"` or the experimental [`"cuda"` backend](backends.md). Unknown names raise `ValueError`; a missing CUDA installation does not trigger CPU fallback. |
| `precision="double"` | `"mixed"` enables [guarded FP32 crossing detection](backends.md#guarded-mixed-precision) on CUDA. CPU always runs in double precision. |
| `cuda_batch_size=None` | Positive maximum number of circuits in one GPU block of rows. Default: let the workspace decide. Ignored on CPU. |
| `cuda_workspace_mib=128` | Integer budget in MiB per major GPU workspace, from 1 through 4096. Not a total VRAM limit. See [GPU tuning](backends.md#tuning-gpu-memory-and-throughput). |

The CPU scan stores one real float64 table per active worker and resolution
(8 bytes × harmonic count × frequency samples). Only the imaginary part
of the dynamic response is needed to bracket roots.
Very narrow resonances can substantially increase the frequency grid size.
Reduce the batch or worker count if memory is constrained.

## Methods

`solve` and `characterize` evaluate each pair of complementary duties once per circuit.
For the linear feedback path driven by ±1, exchanging pulse widths inverts
the waveform and shifts its time origin. The DC input changes sign; the gain,
frequency, smaller incoming slope, clearance and return-map spectrum do not.
This symmetry does not imply that the two duties occur at the same applied
input. It relies on the same delay and switching model for both edges.

### solve

`loop.solve(duties=0.5, *, include_invalid=False, ...) -> Solutions`

Pass a scalar or a strictly increasing vector of duty fractions inside (0, 1).
The scanner checks both crossing directions, without requiring an idle root.
It inserts intermediate steps of at most `max_logit_step` in log odds, i.e. log(h/(1−h)), to link modes.
Only requested samples are returned. Linking uses mutual nearest frequencies
in log space with the same crossing direction and ratio in 0.8–1.25.
Missing matches split a run. Use denser duties near folds; these identities
are heuristic, not physical mode labels.

- `duties` is the requested one-dimensional axis, even for one duty.
- `status` has shape `(D,)` or `(N, D)` for a batch. Multiple valid roots
  are a successful solve. A failed bracket refinement makes the status
  `NOT_CONVERGED` even if other roots were found. Do not treat a partial
  result as an exhaustive list.
- `branches` is a list of [Sweep](#sweep) objects ordered by input row,
  first requested duty and starting frequency. Each contains only its own
  samples and a zero-based `loop_index`. No roots means an empty list.
  By default invalid sampled waveforms are discarded before linking.
  Use `include_invalid=True` to retain them with `valid=False`.

### Fixed-input solve (prototype)

`loop.solve(input_voltage=r) -> OperatingPoints | list[OperatingPoints]`

Use one finite scalar shared across rows instead of duties. Requires
`stability=True` and excludes rejected waveforms. A batch returns one result
per row. Each result contains:

- `points`: time-domain refined cycles ordered by `frequency_hz`. Each
  `OperatingPoint` has `duty`, `state` at the rising decision, `multipliers`,
  `spectral_radius`, `stability_status` and `stable`. Pass it directly as
  `initial=point` on the same loop.
- `rails`: constant-output equilibria strictly on the commanded side of
  the comparator. These are states, not claims about stability.
- `unresolved`: at least one known numerical or model limitation. False
  does **not** certify that the search found every mode.

For nonsingular systems the solver traces branches at 1–99% duty with
`max_logit_step` spacing. It refines threshold intersections, including
sampled turning points, and checks periodic closure and stability on CPU.
The frequency band, grid, branch linking and short-delay restriction still
apply. Narrow branches or tangencies between samples can be missed.

For one independent integrator constraint, mean balance fixes the duty:
`A mean(x) + B (2h − 1) + input_B r = 0`. The rising threshold fixes
the free offset. This search uses at least 3,000 harmonics to seed period
refinement. Multiple free offsets and non-isolated rail equilibria are
not resolved. Example with a normalized error integrator:

```python
from socd import Loop, Outcome

loop = Loop.from_state_space([[0]], [1e6], [1], D=-1, input_B=[-1e6])
solutions = loop.solve(input_voltage=0.5)
point, = solutions.points
assert point.duty == 0.75
trace = loop.transient(100e-6, input_voltage=0.5)
assert solutions.classify(trace, target_frequency_hz=190e3).outcome == Outcome.TARGET
```

See [mode classification](transients.md#mode-classification-prototype).

### characterize

`loop.characterize(duty_range=(0.05, 0.95), *, audio_band_hz=(20, 20000), target_frequency_hz=None, mode="adaptive", max_evaluations=500, ...) -> Characteristics`

`solve` and `characterize` use the same root search. Each call runs independently.
Characterization selects the valid idle root closest to `target_frequency_hz`
(a positive scalar shared by all rows). The target does not impose stability
or constrain the frequency away from idle. Without a target, multiple valid
idle roots set `selection_required` and suppress selected metrics for that row.
At each step away from idle, continuation seeks the nearest valid frequency
with the same crossing direction within a ratio of 0.8–1.25. An unavailable
branch leaves a gap; the other detected branches remain available.

Additional characterization options:

| Option | Effect |
| --- | --- |
| `duty_points=9` | Uniform seed samples including both bounds (at least 2). Idle and continuation points are added, not counted against this number. |
| `max_evaluations=500` | Per-circuit adaptive budget for distinct duties at or below 0.5, including idle and continuation steps. Must fit the folded seed grid. Does not cap root iterations. |
| `min_duty_step=1e-4` | Stop subdividing intervals this wide or narrower, in duty fraction (strictly between 0 and 1). Not a promise of uniform spacing. |
| `refinement_scale=1.0` | Positive multiplier for adaptive interpolation tolerances. Below 1 probes smaller deviations; above 1 accepts larger ones. Does not relax the coarse/fine convergence tests, stability classifications or unconditional near-boundary probes. |
| `audio_points=256` | Logarithmic samples (at least 2) for the audio-band gain minimum, plus resonance landmarks. Independent of the switching-frequency grid. |

`mode="screen"` ignores the adaptive budget, minimum step and refinement scale.
Changing sampling density can change measured extrema even if both scans report convergence.

Require `0 < low < high < 1`. Analyze both endpoints and the interior; only
samples inside the requested interval enter extrema and fits. Even for a
one-sided interval, idle is solved to select the branch. Idle and intermediate
steps outside the range consume budget but are not included in the sweep.
The audio band must be a positive increasing pair.

Both modes start with `duty_points` uniformly spaced points including both limits,
plus idle and intermediate log-odds steps. A sample can contribute its
complement too if that duty is in range. Both compare the requested
frequency scan to a finer one with twice the grid intervals and
`2 * harmonics + 1` terms. Both use identical gain derivatives and weighted fits.

- `mode="screen"` uses just this seed grid.
- `mode="adaptive"` probes midpoints, then subdivides where frequency, DC
  gain, slope or threshold clearance depart from linear interpolation, or
  the branch is lost. With `refinement_scale=1`, relative interpolation tolerances
  are 0.01% for frequency, 0.1% for gain and 0.5% for slope and clearance.
  Refinement stops at `min_duty_step` or the budget.

With stability enabled (the default), adaptive sampling also follows the
selected branch's spectral radius, the largest multiplier magnitude.
It subdivides when the stability status changes or the midpoint radius
departs from linear interpolation by more than 0.001 at the default scale. Near the stability
boundary, the tolerance tightens to 10% of the smallest sampled distance
from 1, down to 0.00001. Within 0.01 of 1, intervals wider than 0.001 duty
get additional probes even if the radius looks linear.

These probes count toward `max_evaluations`. Check
`diagnostics.refinement_complete` and the sweep's `stability_status`.
An unsupported or unresolved point is not evidence of stability. A narrow
peak between probes can still go undetected. Competing modes are evaluated
at the sampled duties but do not drive refinement; select one with
`target_frequency_hz` to refine it instead.

### recovery

`loop.recovery(target, scenarios, *, duration, initial="rest", initial_output=1, rtol=1e-4, time_tol_s=1e-15, max_events=100_000) -> Recovery`

Test a known attractor without searching for competitors. Runs on CPU, even
for a CUDA characterization. Use a stable `OperatingPoint` from the same
loop (one per row in a list for batches), or a `Sweep` with a valid stable
50% duty sample. For a sweep, the simulator reconstructs the selected
zero-input cycle once per row from its refined frequency. A batch sweep
must have the same circuit axis. Filter out invalid or unstable targets first.

Each scenario is a constant input voltage or a sequence of (seconds, voltage)
steps starting at zero. All must finish at the target input. They run
independently for up to `duration` seconds from rest, the rising decision
of the target (`initial="target"`), or a saved `TransientState` in the
same coordinates. The duration includes the disturbance.

Results have shape (scenarios,) or (circuits, scenarios):

- `recovered`: four consecutive cycles matched after the final input step.
- `confirmation_s`: time from that step to confirmation, including the
  four cycles. NaN if not confirmed.
- `status`: `TransientStatus.OK` for confirmation or a completed observation
  window. Treat `EVENT_LIMIT` or `UNRESOLVED` as inconclusive.

The check compares periods, pulse widths, duty and rising-decision states
using the same tolerances as [classification](transients.md#mode-classification-prototype).
It stops on the first match and does not retain a trace. To check for later
departure or diagnose a failure, run `transient` for the full window and
optionally classify against `solve(input_voltage=...)`.

### transient

`loop.transient(duration, *, threshold=None, input_voltage=None, initial="rest", initial_output=1, time_tol_s=1e-15, max_events=100_000, backend=None) -> Transient | list[Transient]`

Run for a positive duration in seconds. This CPU-only analysis searches for
events in time without assuming a frequency, duty, or steady state.
See [transient simulation](transients.md) for threshold polarity, initialization,
batching, numerical limits and the `Transient`, `TransientState`, `TransientStatus`
and `Waveform` fields.

## Sweep

Branch measurements have shape `(D,)` even for one sample. The selected
`Characteristics.sweep` has shape `(D,)` or `(N, D)` for a batch and
`loop_index=None`. The `duty_range` property gives the first and last
returned duty, not physical limits. Characterization batches use NaN padding
for different sample counts; mask by `np.isfinite(sweep.duties[i])`.

| Field | Interpretation |
| --- | --- |
| `status`, `valid` | SolveStatus and whether it is OK. Sampled polarity and DC balance are necessary, not a stability guarantee. |
| `frequency_hz` | Harmonic switching frequency. |
| `dc_input` | Mean minus the common comparator edge voltage (Putzeys Eq. 12 polarity). The solver averages the two edge voltages to avoid bias from finite root tolerance. |
| `dc_gain` | Incremental output/input ratio: 2 divided by the derivative of dc_input with duty. Implicit differentiation includes the change of frequency. NaN for undefined slopes or discontinuities. |
| `edge_slope_per_period` | Smaller incoming signed secant slope from the last 0.5% of each interval, normalized voltage per period. |
| `threshold_clearance` | Least sampled signed gap over the middle 90% of both intervals. An invalid diagnostic candidate can instead report the first violation on the canonical cycle and NaN slope. |
| `stability_status`, `stable` | StabilityStatus and whether it is STABLE. False can also mean inconclusive or skipped. |
| `refined_frequency_hz` | Locally corrected time-domain switching rate for stability, not used in the harmonic summaries. |
| `multipliers` | Complex return-map spectrum with an extra final axis of length order − 1. Unordered; shorter spectra padded with NaN in a batch. |
| `spectral_radius` | Largest multiplier modulus per cycle. Zero for a first-order loop with an empty section spectrum. |
| `decay_time_s` | Stable dominant mode e-folding time, −1/(refined frequency × ln radius), or zero for zero radius. Not a bound on transient amplification. |

Unavailable numerical outputs are NaN. For arrays use
`SolveStatus(sweep.status[j]).name` or compare directly against enum members.

### SolveStatus

Both scanners refine sign-changing brackets with up to eight safeguarded
secant steps, then bisection (64 iterations total). They check scaled edge
mismatch and test comparator polarity at `waveform_points` samples per interval.

| Code | Meaning |
| --- | --- |
| `OK` | At least one valid root in an enumeration, or a successful individual measurement. |
| `NO_BRACKET` | No qualifying bracket detected. Check band and grid. |
| `NOT_CONVERGED` | Nonfinite response or failed root refinement. |
| `INVALID_WAVEFORM` | Incorrect sampled polarity, slope or clearance. |
| `AMBIGUOUS` | Characterization needs an idle selection. `solve()` returns all modes instead. |
| `BRANCH_LOST` | Candidate outside continuation window or duty not reached after failure. Also used at padded slots. |
| `NO_DC_EQUILIBRIUM` | Harmonic candidate with no periodic mean state. Not a valid operating point. |

A repeatable state requires `A mean(x) = −B (2h − 1)`. An ideal integrator
driven directly by the bridge therefore requires 50% duty. An internal
integrator with local feedback need not impose this restriction. When DC
balance fails the harmonic curve stays visible, but `valid` is false,
periodic initialization is rejected and characterization cannot report full
coverage. This check applies even with `stability=False`. At idle, half-wave
antisymmetry selects the zero-mean orbit; an integrator may also allow other
DC offsets. The harmonic `dc_gain` is not a physical small-signal gain if
neighboring duties require a bias input that the model does not have.

### StabilityStatus

| Code | Meaning |
| --- | --- |
| `STABLE` | Spectral radius below 1 by more than 1e-6. |
| `UNSTABLE` | Above 1 by more than 1e-6. |
| `MARGINAL` | Within 1e-6 of 1. Linearization is inconclusive. |
| `INVALID_WAVEFORM` | Harmonic or time-domain waveform or edge polarity failed. |
| `NO_DC_EQUILIBRIUM` | The candidate would drift in at least one state. |
| `UNSUPPORTED_LOOP` | No continuous comparator section (e.g. a pure direct gain) or realization failed. |
| `UNSUPPORTED_DELAY` | Delay reaches or exceeds a switching interval. |
| `UNRESOLVED` | Failed local period refinement, nearly tangent crossing, or numerical failure. Check harmonic resolution and conditioning. |
| `SKIPPED` | Stability disabled, or no cycle available to analyze. |

See [switching stability](stability.md) for the return map and its assumptions.

## Characteristics and Diagnostics

Summaries are scalars or one value per batch row. Check `full_duty_coverage`
**and** `converged` before ranking. Neither implies local stability.

| Field | Interpretation |
| --- | --- |
| `duty_range`, `sweep` | Requested bounds and the selected fine-resolution measurements. Inspect the actual grid for missing samples. |
| `branches` | Valid runs on the fine grid, including alternative modes. No extra frequency search. |
| `selection_required` | Multiple valid fine-grid idle modes and no target. Inspect `solve().branches` to choose one. |
| `has_competitor` | At least one other valid sampled cycle at a duty where the selected mode was found. |
| `has_stable_competitor` | At least one such cycle classified stable. False is inconclusive if stability was skipped or unresolved, or no mode was selected. This does not test reachability or equal input voltage. |
| `full_duty_coverage` | Completed sampling and a valid fine-grid cycle at every evaluated duty in range. Not a proof between samples. |
| `converged` | Completed refinement and agreement at all in-range samples. Does not check stability convergence. |
| `idle_frequency_hz` | Fine estimate at 0.5, even when outside the requested interval. |
| `min_frequency_hz`, `max_frequency_hz` | Sampled switching frequency extrema. |
| `min_edge_slope`, `min_threshold_clearance` | Minimum incoming slope per period and minimum voltage gap. |
| `peak_dc_nonlinearity` | Maximum absolute dc_input residual from a line fitted against duty with trapezoidal spacing weights. Not THD. |
| `dc_gain_ripple_db` | 20 log10(max/min positive gain). |
| `min_audio_loop_gain_db`, `min_audio_loop_gain_frequency_hz` | Worst sampled G magnitude times minimum positive gain in dB, and its audio frequency. Requires audio band below half the minimum switching rate. |
| `max_spectral_radius`, `max_decay_time_s` | Worst sampled local stability metrics. Require every value to be available; decay time requires every cycle to be stable. |
| `worst_duty` | Dictionary keyed by extremum name. Ripple has two locations, `min_dc_gain` and `max_dc_gain`. Report the first sample tied within `1e-8` relative tolerance (also `1e-12` absolute for DC nonlinearity). The metric itself retains the actual extremum. |

Incomplete coverage suppresses interval summaries. Inspect `diagnostics` for
the cause. `Diagnostics.evaluations` counts distinct evaluated duties including
continuation to idle, not the length of the restored sweep. For a symmetric
range, N evaluations give 2N − 1 returned duties. For a range excluding idle,
the sweep omits out-of-range continuation. Count finite `sweep.duties` for
the number of returned points. `refinement_complete` indicates budget completion.
`frequency_change_hz`, `dc_input_change`, `dc_gain_change` are absolute
coarse/fine differences aligned to the sweep. The per-duty `converged` mask
requires agreement within 0.01% for frequency, 0.1% for gain, 0.5% for slope
and clearance, and offset change within 0.1% of the fine threshold clearance.
These are resolution checks, not rigorous error bounds.

`estimated_crossover_hz` and `estimated_phase_margin_rad` are duty-wise
continuous-time diagnostics for G times dc_gain and pure delay. They require
stable poles, positive DC loop gain above unity and a single detected
downward unity crossing below half the switching rate. They ignore sampling
and aliasing. Use the return map instead for local switching stability.
