# Simulator API: socd.sim

Import the simulation types below from `socd.sim`. Frequencies are in Hz, delays and decay
times in seconds, phases in radians. The two switching levels are −1 and +1.

## Loop

A `Loop` specifies autonomous switching and comparator-threshold experiments.
It does not define an audio input or measured output. For those, construct an
[Amplifier](#amplifier) and use its `amp.loop` for the same feedback analyses.

Supply the path from bridge voltage to comparator input, excluding inversion
and delay. Specify the nonnegative transport delay separately in seconds.

- `Loop.from_zpk(zeros, poles, gain, delay=0.)` constructs
  `gain × product(s − zero) / product(s − pole)`. Roots are in rad/s, not Hz.
  Supply complex roots in conjugate pairs. Gain is the leading coefficient
  ratio, not necessarily the DC gain. An empty root list is allowed.
  Each row must be proper (at least as many poles as zeros). Direct construction
  and numerical sweeps use roots, never polynomial coefficients. The input
  arrays are copied; `loop.zeros`, `loop.poles` and `loop.gain` are read-only.

- `Loop(A, B, C, D=0., delay=0.)` accepts a real continuous-time SISO model:
  `x' = A x + B u`, `feedback = C x + D u`. The bridge level u is ±1.
  Use square A (n,n), B and C vectors (n,) or a B column (n,1) and C row
  (1,n), and a scalar or (1,1) D. A two-dimensional B column or C row
  denotes a single system. Prepend a batch axis to A to preserve a batch of one.

Both constructors broadcast rows. A root vector is shared;
a matrix gives one set per row. A scalar gain or delay is shared, a vector
gives one value per row. Length-one batches broadcast without losing the batch
axis. All rows share the duty grid and numerical options. For unequal orders
pad shorter root rows with trailing `np.inf`. Do not pad root vectors
with zeros: that adds actual roots at the origin.

```python
from socd.sim import Loop

# Two pole sets, shared zero, individual gains and shared delay.
loops = Loop.from_zpk([-1e5], [[-2e5, -3e5], [-3e5, -4e5]], [1e5, 2e5], 160e-9)
assert loops.solve().status.shape == (2, 1)
```

The harmonic search uses the equivalent rational path
`G(s) = C (sI − A)⁻¹ B + D`, including on CUDA. The time-domain calculations
keep the original states, including modes invisible at the output. A
transfer function alone cannot recover a physical circuit's internal states.
Use explicit matrices if those matter. See [high-order validation and multiple
feedback sources](models.md) for numerical limits and an LC example.

`loop.response(frequency_hz)` evaluates the complex feedback path
`G(s) exp(-s delay)` before comparator inversion, with `s = 2πif`. Pass a nonnegative
frequency or a vector in Hz. A batch adds a leading circuit axis. This is not
the closed-loop audio response or the feedback path multiplied by modulator gain.

```python
from socd.sim import Loop, SolveStatus

# An integrator and instantaneous positive feedback (Figure 4).
loop = Loop([[0.]], [1e6], [1.], D=-1.)
branch, = loop.solve([0.3, 0.5]).branches
assert branch.status[0] == SolveStatus.NO_DC_EQUILIBRIUM
assert round(branch.refined_frequency_hz[1]) == 250000
trace = loop.transient(20e-6, initial=(branch, 1))
assert trace.final_state.x.shape == (1,)
```

## Amplifier

`Amplifier(A, B, C, D, delay=0.)` takes **one continuous-time realization**.
The two columns of B and D correspond to **bridge u, external input r**, in
that order. The rows of C and D correspond to **comparator error e, measured
output y**. A negative e commands +1; a positive e commands −1. The delay
applies once, between a comparator decision and the bridge transition.

```text
x' = A x    + B[:,0] u + B[:,1] r
e  = C[0] x + D[0,0] u + D[0,1] r
y  = C[1] x + D[1,0] u + D[1,1] r
```

Supply real finite arrays A (n,n), B (n,2), C (2,n), D (2,2). Each can have
one leading circuit axis. Rows broadcast with each other and scalar or vector
delays. The constructor copies the matrices. For a continuous-time SciPy or
python-control system with these port conventions, pass
`Amplifier(sys.A, sys.B, sys.C, sys.D, delay)` directly. Check the port order,
units and polarity before connecting an external model.

`amp.loop` is the SISO feedback projection at r = 0 with the same A, B[:,0],
C[0], D[0,0] and delay. It retains **all** internal states for stability and
transients, even ones absent from the minimal feedback transfer function.
The projection is one-way. Three independent transfer functions cannot specify
which capacitors the paths share or how a saved state excites those paths.
There is no `Amplifier.from_tf` or `Amplifier.from_zpk`.

```python
from socd.sim import Amplifier

# Direct reference injection, one RC state shared by feedback and measurement.
amp = Amplifier([[-1e5]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], delay=1e-6)
idle, = amp.loop.solve().branches
points = amp.solve(input_voltage=.2)
wave = amp.transient(100e-6, initial=points.points[0]).sample(2e6)
assert (wave.output == wave.feedback).all()
```

### Migrating existing models

- For old ascending coefficient arrays, use `scipy.signal.tf2zpk(num[::-1], den[::-1])`
  followed by `Loop.from_zpk(z, p, k, delay)`. Rescale the frequency variable before
  conversion for poorly scaled polynomials; see [models](models.md). Prefer the
  original roots or state equations if available.
- Change `Loop.from_state_space(A, B, C, D, delay)` to `Loop(A, B, C, D, delay)`.
  For a driven model, place the old `input_B` in B's second column and
  `input_D` in D[0,1], and specify the measurement row. To explicitly measure
  the unfiltered bridge use C[1] = 0 and D[1] = [1, 0].
- Move numerical settings to `SolverOptions`. Use `initial_bridge` instead of
  `initial_output`, and `wave.bridge` rather than `wave.output` for the ±1 signal.

### Numerical options

Pass an immutable `SolverOptions` to an analysis, not to the circuit constructor.
Omit `options` for the defaults below. Reuse the same options across circuits or
use `dataclasses.replace` to change one setting. Parameters specific to one
analysis, such as `duty_range` and `max_evaluations`, stay on that method.

```python
from dataclasses import replace
from socd.sim import Loop, SolverOptions

loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
quick = SolverOptions(harmonics=200, frequency_points=256)
screen = loop.characterize(mode="screen", options=quick)
check = loop.solve(options=replace(quick, harmonics=1000))
```

`transient` and `recovery` require the CPU backend. They only use
`waveform_points` when reconstructing a periodic state; harmonic search
settings do not change event timing.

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

`loop.solve(duties=0.5, *, include_invalid=False, options=SolverOptions()) -> Solutions`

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

### Minimality

`loop.minimality()` and `amp.minimality()` return a `Minimality` record, or
a list of records in batch order. These diagnostics do not reduce the model.

- `order` counts the realized states. `uncontrollable` and `unobservable`
  count states outside the reachable and observable subspaces, respectively.
  The counts can overlap. `minimal` means both counts are zero.
- A loop uses the bridge and comparator ports. An amplifier uses both inputs
  and both outputs. A state hidden from the comparator may still be measured.
  For ZPK input the test uses a section realization retaining cancelled poles.
- `dc_nullity` counts independent constant offsets satisfying `A dx = 0`.
  A chain of three ideal integrators can have nullity one, not three.
  `free_offsets` counts those also satisfying `C_error dx = 0`, regardless
  of what the measurement port sees.

The reachability test applies an orthogonal staircase to the balanced model
and its transpose. It normalizes input columns and the dynamics, then uses
a singular-value cutoff of 1e-10. Near that threshold these counts are
numerical diagnostics, not proofs. Minimality does not imply stability.

### Fixed-input solve (prototype)

`amp.solve(input_voltage=r, options=SolverOptions()) -> OperatingPoints | list[OperatingPoints]`

Use one finite scalar shared across rows instead of duties. Requires
`stability=True` and excludes rejected waveforms. A batch returns one result
per row. Each result contains:

- `points`: time-domain refined cycles ordered by `frequency_hz`. Each
  `OperatingPoint` has `duty`, `state` at the rising decision, `multipliers`,
  `spectral_radius`, `stability_status` and `stable`. Pass it directly as
  `initial=point` on the same amplifier. Its duty, frequency and spectral
  radius are scalars. A `Sweep` has sample arrays and a `Transient` has
  per-cycle arrays, even for a single sample or cycle.
- `rails`: constant-output equilibria strictly on the commanded side of
  the comparator. These are states, not claims about stability.
- `dc_compatible`: whether some bridge mean in [−1, 1] can satisfy all the
  input's DC equations. False rules out a periodic state. True alone does
  not establish a valid oscillation.
- `free_duty`: a free comparator bias leaves duty undetermined even at a
  fixed reference. The solver returns sampled cycles, not an enumeration
  of the continuum; `unresolved` remains true.
- `unresolved`: at least one known numerical or model limitation. False
  does **not** certify that the search found every mode.

For nonsingular systems the solver traces branches at 1–99% duty with
`max_logit_step` spacing. It refines threshold intersections, including
sampled turning points, and checks periodic closure and stability on CPU.
The frequency band, grid, branch linking and short-delay restriction still
apply. Narrow branches or tangencies between samples can be missed.

For ideal integrators the mean state must satisfy
`A mean(x) + B[:,0] (2h − 1) + B[:,1] r = 0`. Projecting onto the left
nullspace of A gives one equation per independent DC constraint. All must
agree on the bridge mean. When they fix duty, the solver uses at least
3,000 harmonics to seed period refinement. Exactly at a constrained rail,
the equilibrium is not isolated and is reported as unresolved.

Example with a normalized error integrator:

```python
from socd.sim import Amplifier, Outcome

amp = Amplifier([[0]], [[1e6, -1e6]], [[1], [0]], [[-1, 0], [1, 0]])
solutions = amp.solve(input_voltage=0.5)
point, = solutions.points
assert point.duty == 0.75
trace = amp.transient(100e-6, input_voltage=0.5)
assert solutions.classify(trace, target_frequency_hz=190e3).outcome == Outcome.TARGET
```

Two integrators driven by the same error agree on duty but retain a
constant relative offset. For each detected cycle the solver returns a
representative and an orthonormal basis in the caller's state coordinates.
`point.state.x + point.free_directions @ weights` is another rising state
with the same bridge timing. Those offsets give unit multipliers, so the
orbit is not asymptotically stable. Classification treats constant shifts
along these directions as the same switching mode.

```python
import numpy as np
from socd.sim import Amplifier, StabilityStatus

amp = Amplifier(np.zeros((2, 2)), [[1e6, -1e6], [1e6, -1e6]],
                [[.5, .5], [0, 0]], [[-1, 0], [1, 0]])
point, = amp.solve(.3).points
assert point.free_directions.shape == (2, 1)
assert point.stability_status == StabilityStatus.MARGINAL
assert amp.minimality().free_offsets == 1
```

See [mode classification](transients.md#mode-classification-prototype).

### characterize

`loop.characterize(duty_range=(0.05, 0.95), *, audio_band_hz=(20, 20000), target_frequency_hz=None, mode="adaptive", max_evaluations=500, options=SolverOptions(), ...) -> Characteristics`

`amp.characterize(...)` has the same options and result. Both characterize
the **modulator** by duty. With nonsingular dynamics a constant input only
shifts the state and comparator threshold; both give the same intrinsic
metrics. This is not a test of whether the input can reach every duty.

With an error integrator, the reference matters even for existence. For a
left null vector `z` of A the mean equation gives
`2h − 1 = −(zᵀ B[:,1]) r / (zᵀ B[:,0])`. The amplifier solves for the
required constant reference at each duty. Stability analysis holds it fixed
while refining the periodic state and computing the return map. For the
example above, `r = 2h − 1`. On `amp.loop`, the reference is disconnected:
only idle balances. A comparator offset alone cannot balance an integrator.
If a projected equation has a zero bridge coefficient, its reference term
must vanish too. The solver checks all equations, not just the first one.

`sweep.dc_input` and `sweep.dc_gain` are still comparator quantities, not the
external reference and closed-loop gain. Use `amp.solve(input_voltage=...)`
to check a specific drive, and `amp.response(f)` for averaged audio gain.

`loop.solve` and `characterize` use the same root search. Each call runs independently.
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
| `include_duties=None` | Additional strictly increasing samples inside the requested range, e.g. exact operating limits. Both modes include them in the initial grid. |
| `include_branches=True` | Set to `False` to omit the linked branch list. The selected sweep, competitor flags and all metrics are still computed. |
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

### Frequency response and distortion

`amp.response(frequency_hz, *, target_frequency_hz=None, options=SolverOptions())`
returns the **complex small-signal gain from reference to measured output**.
Pass a nonnegative scalar or vector in Hz. The result follows that shape,
with a leading circuit axis for batches. This is an averaged idle model:
at each s = j2πf solve the supplied state equations together with
`e + exp(s delay) u / dc_gain = 0`, then evaluate y. Solving for u and x
together avoids inverting an open-loop integrator at DC. This approximation
excludes switching sidebands. Frequencies must be below half the idle rate.

`amp.at_idle(*, target_frequency_hz=None, options=SolverOptions())` selects
one stable idle mode per row and returns an `Idle` object. Its `branches`
tuple follows input row order. Use its `response`, `distortion` and `imd`
methods to reuse that selection across tests. Each drive starts from idle,
never from the preceding test. The corresponding methods on `Amplifier`
select idle anew on every call. Supply a positive `target_frequency_hz` to
select the nearest of multiple modes. Both interfaces require
`stability=True` and a stable selected mode in every row.

| Analysis | Bridge prediction on `Characteristics` | Output simulation on `Amplifier` |
| --- | --- | --- |
| Single-tone THD | `estimate_distortion(frequency_hz, amplitude, *, harmonics=5, bandwidth_hz=None)` | `distortion(frequency_hz, input_amplitude, *, harmonics=5, bandwidth_hz=None, cycles=None, ...)` |
| Two-tone IMD | `estimate_imd(frequency_hz, amplitude, *, order=3, bandwidth_hz=None)` | `imd(frequency_hz, input_amplitude, *, order=3, bandwidth_hz=None, cycles=None, ...)` |

The remaining simulation keywords are `target_frequency_hz=None`, `ramp_s=.001`,
`settle_s=.001` and `options=SolverOptions()`. Use CPU for simulation. Pass a
positive frequency and peak amplitude for THD, or two increasing frequencies
and their two positive peak amplitudes for IMD. The stimulus is shared across
the batch. `bandwidth_hz` is an inclusive upper cutoff on distortion products,
not on the excitation lines. At least one product must remain.

Predictions include the [slew correction](distortion.md#slew-correction).
For simulation, `cycles=None` rounds 0.5 ms up to whole stimulus periods
(common periods for IMD), with a minimum of two. An explicit integer
of at least two overrides the default.

- `Distortion`: `frequency_hz` and `amplitudes` start with the fundamental,
  followed by harmonics through the specified order. `thd` is their root-sum-square
  relative to the fundamental. `thd_db` is 20 log10 of that ratio, not THD+N.
- `Intermodulation`: first the two tones, then the mixed products in ascending
  frequency order. `products` holds the signed integer pairs for the latter
  lines only. `imd` is their root-sum-square relative to the root-sum-square
  of the two tones; `imd_db` is 20 log10 of this ratio.
- Both report peak amplitudes. Simulations also report `switching_frequency_hz`
  (mean edge rate divided by two) and `max_switching_gap_s` (longest interval
  without a bridge transition inside the measurement window). Both are `None`
  for predictions. Batches prepend a circuit axis except on the shared frequency
  and product grids.

See [Distortion analysis](distortion.md) for examples, frequency limits,
coherent measurement windows, and a case where the older static model missed by 48 dB.

### recovery

`amp.recovery(target, scenarios, *, duration, initial="rest", initial_bridge=1, rtol=1e-4, time_tol_s=1e-15, max_events=100_000, options=SolverOptions()) -> Recovery`

Test a known attractor without searching for competitors. Runs on CPU, even
for a CUDA characterization. Use a stable `OperatingPoint` from the same
amplifier (one per row in a list for batches), or a `Sweep` with a valid stable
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
optionally classify against `amp.solve(input_voltage=...)`.

### transient

`loop.transient(duration, *, threshold=None, initial="rest", initial_bridge=1, time_tol_s=1e-15, max_events=100_000, options=SolverOptions()) -> Transient | list[Transient]`

`amp.transient(duration, *, input_voltage=None, initial="rest", initial_bridge=1, time_tol_s=1e-15, max_events=100_000, options=SolverOptions()) -> Transient | list[Transient]`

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

### TransientStatus

`Transient.status` is a single status. `Recovery.status` has one entry per
scenario with a leading circuit axis for batches. Test `recovery.recovered`
for confirmation of the target orbit.

| Status | Meaning |
| --- | --- |
| `OK` | Window completed or recovery confirmed early. The output need not have switched. |
| `UNRESOLVED` | A transition or integration step could not be resolved. |
| `EVENT_LIMIT` | The event budget ran out. |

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

Without a reference, a repeatable state requires `A mean(x) = −B (2h − 1)`. An ideal integrator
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
| `branches` | Valid runs on the fine grid, including alternative modes. `None` when `include_branches=False`; an empty list means linking ran but found no valid runs. |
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
