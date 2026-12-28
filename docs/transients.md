# Transient simulation

`Loop.transient()` lets the comparator and delayed power stage determine the
switching times. It doesn't require a periodic solution, a search band or a
fixed timestep. Use it to test startup, disturbances and overload recovery.

```python
from socd.sim import Loop, TransientStatus

loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
trace = loop.transient(100e-6)
assert trace.status == TransientStatus.OK
print(round(trace.frequency_hz[-1]))  # 261913
wave = trace.sample(sample_rate_hz=20e6)
```

The first call compiles CPU kernels. Transients default to CPU even if you used
CUDA for a previous harmonic solve. All times are in seconds.

## Threshold and initial conditions

The bridge drives the supplied feedback path G with −1 or +1. The comparator
commands +1 when the feedback voltage is **below** `threshold`, and −1 above
it. A decision reaches the bridge after `loop.delay`. This is a transport
delay: even a pulse shorter than the delay is transmitted.

`threshold` can be a constant or a sequence of `(time, level)` steps. Start
at time zero, use strictly increasing times, and end at or before `duration`.
The new threshold applies at the step, including when an old-threshold crossing
coincides with it. Already scheduled bridge transitions are not cancelled.

Use `amp.transient(input_voltage=..., duration=...)` for a driven
[Amplifier](api.md#amplifier). The same schedule format applies. The
state equation gains `B[:,1] * input_voltage` and the effective threshold
is `-D[0,1] * input_voltage`. A `Loop` only accepts comparator thresholds;
an `Amplifier` only accepts external voltages. For the special case
B[:,1] = 0 and D[0,1] = −1 these excitations have the same effect.

The threshold is **not** the harmonic solver's `dc_input`. In this
non-inverted feedback convention, the periodic threshold at zero external input is
`G(0) * (2*duty - 1) + dc_input` when G has finite DC gain, up to harmonic
and root errors. For an ideal integrator a threshold change cannot cancel a
nonzero mean drive. See [DC balance](api.md#solvestatus). Periodic starts use
the computed state and comparator voltage, not this formula.

- `initial="rest"` starts the filter at zero with an empty delay queue.
  `initial_bridge=1` or `-1` selects the initial bridge level. The threshold
  defaults to zero. If feedback starts exactly at the threshold, the first
  nonzero derivative determines which way it departs. A decision at zero is possible.
- `initial=point` on an amplifier starts on a cycle from [a fixed-input solve](api.md#fixed-input-solve-prototype).
  Use the same amplifier and row; pass a new excitation to apply a step at t=0.
- `initial=branch` on a loop accepts a single-point `Sweep`. Use `initial=(branch, index)`
  for a zero-based sample on a longer branch. The simulator checks the orbit
  and refines its period, then starts **just after** a rising comparator decision.
  The corresponding rising bridge transition is pending if the delay is positive.
  That initial decision is not counted again. Unstable cycles are allowed.
- `initial=trace.final_state` resumes a run on the same circuit. Times restart
  at zero. `TransientState` stores the vector `x`, `bridge` level, active
  `threshold`, `input_voltage` and ordered `pending_s` times relative to the current state.
  Each pending event flips the output. For perturbations, use `dataclasses.replace`
  on a saved state. With state-space construction, x is in the supplied physical
  coordinates. ZPK models use either complex modal coordinates (follow
  `trace.poles` order and preserve conjugate pairs) or real scaled section
  coordinates. Do not move a saved state between realizations.

Omit the excitation argument to preserve the inherited values. Supplying
a new schedule applies its first level at zero. A batch returns a list of
traces in circuit order, even for one row. Independent rows run in CPU threads.
Use one shared initial condition or a list with one per row; the excitation
schedule and duration are shared.

```python
from socd.sim import Loop, TransientStatus

loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
branch, = loop.solve([0.3, 0.5]).branches
start = loop.transient(20e-6, initial=(branch, 0))
assert start.status == TransientStatus.OK
continued = loop.transient(50e-6, initial=start.final_state, threshold=0.)
assert continued.status == TransientStatus.OK
```

## Reading a trace

Check `trace.status` before using the results. `TransientStatus.OK` means the
requested time elapsed, even if the output never switched. `EVENT_LIMIT` means
the next comparator decision would exceed `max_events` (default 100,000 per
row). `UNRESOLVED` means the event search could not safely proceed, for example
at a grazing contact or instantaneous zero-delay chatter. Incomplete traces
stop at the last accepted event. `duration_s` is the time actually covered.

- `comparator_times_s` records new decisions. `switching_times_s` records
  actual bridge transitions, and `switching_levels` the levels immediately
  afterward. The arrays can have different lengths. `initial_state` and
  `final_state` include pending events outside the trace.
- `periods_s`, `frequency_hz` and `duty` cover complete rising-to-rising bridge
  intervals only. They are empty without two rising edges. A period spanning
  a long rail hold is not a steady-state frequency estimate.
- `sample(sample_rate_hz)` returns a `Waveform` with `time_s`, `bridge` (±1),
  `feedback` (comparator row before reference feedthrough) and effective `threshold`.
  Their difference is comparator error. For an amplifier, `input_voltage` and
  `output` are the external drive and the measured signal including both direct
  terms. For a loop both are `None`. The uniform sample grid runs from zero up to but excluding
  `duration_s`. Values at steps are right-continuous. Sampling replays the
  events analytically; changing its rate cannot change the decisions.

## Mode classification (prototype)

Call `solutions.classify(trace, target_frequency_hz=..., rtol=1e-4)` on a
fixed-input result from the same amplifier and row. The trace must end at that
excitation. The target is the detected point nearest the supplied frequency,
not necessarily a stable one. Inspect `match.point` and `match.outcome`:

- `TARGET` or `COMPETING`: four consecutive complete cycles after the last
  step match a known mode. The classifier compares period, duty and state
  at rising decisions and checks event spacing against the delay.
- `RAIL`: the final state matches a known equilibrium with no pending toggle.
- `PERIODIC_OTHER`: a repeating two-edge pattern matches no listed point.
- `UNSETTLED`: insufficient cycles or no repeatable pattern yet.
- `UNRESOLVED`: simulation failed or the search was inconclusive for
  an unmatched repeating pattern.

This is a finite observation, not a proof of asymptotic convergence.
A trace near an unstable orbit can still leave it later.

## Screening for recovery

If you already selected an idle mode, [recovery](api.md#recovery) skips
mode enumeration. Here the first scenario tests startup, the second
applies an overload after 0.5 ms and releases it at 1 ms:

```python
from socd.sim import Amplifier, TransientStatus

amp = Amplifier([[-1e5]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], delay=1e-6)
screen = amp.loop.characterize(mode="screen", duty_range=(.1, .9))
cases = [0., [(0., 0.), (.5e-3, 2.), (1e-3, 0.)]]
check = amp.recovery(screen.sweep, cases, duration=2e-3)
assert (check.status == TransientStatus.OK).all()
assert check.recovered.all()
```

## Overload and recovery

Run this example from the repository checkout. The test fixture is a
[reconstruction](putzeys-validation.md#higher-order-reconstructions), not an
installed circuit or a hardware model with overload protection.

```sh
PYTHONPATH=tests uv run --locked python - <<'PY'
from reference_loops import NCORE, direct_input
from socd.sim import TransientStatus

amp = direct_input(NCORE)  # Explicit comparator injection and bridge measurement
trace = amp.transient(2e-3, input_voltage=[(0., 0.), (0.5e-3, 2.), (1e-3, 0.)])
assert trace.status == TransientStatus.OK
print(round(trace.frequency_hz[200]), round(trace.frequency_hz[-1]))  # 496146 25585
idle = amp.solve(input_voltage=0)
match = idle.classify(trace, target_frequency_hz=500e3)
print(match.outcome.name, round(match.point.frequency_hz))  # COMPETING 25585
PY
```

Here the output stays high during overload after the pending transition.
On returning to zero input the model settles into the slower stable mode.
This demonstrates one path to that mode, not the size of its basin of attraction
or the behavior of the NC1200 hardware.

### Testing a protected design

[US8049557B2](https://patents.google.com/patent/US8049557B2/en) describes
detecting overmodulation and disabling or reducing the integrating forward
filter's contribution. The [Ncore white paper, §5.3](https://www.hypex.nl/media/41/a4/c1/1697639958/Ncore%20Technology.pdf)
describes removing two poles while three keep the amplifier running.
The fitted transfer function does not identify a unique internal circuit
or a clip detector.

`tests/test_recovery.py` tests one possible split: a three-pole inner path
followed by a two-pole correction. Five microseconds into a 500 µs overload
we bypass the correction and disconnect its input, allowing its states to
decay. Both systems use the same physical coordinates and propagation delay.
We carry all states, the bridge level and pending transitions across each
change. We then restore the full loop and check the original idle target.

For each of 16 delays across ±1% and both overload signs (normalized ±2),
the unprotected loop and immediate restoration both reached the slow mode.
A 5 or 20 µs hold after release returned all 32 cases to the fast mode.
We checked each early decision against the full 1 ms post-release window.
These are **scheduled** switches, not a detector or a reproduction of the
hardware. An optimizer should test the actual detection and release rules,
including false triggers, before accepting a protected design.

### Can three controllers share one recovery loop?

`tests/explore_recovery.py` compares a separate, fixed [Philips-style lead-lag](putzeys-validation.md#philips-ucd-patent)
with three nominal filters derived from the [higher-order fits](putzeys-validation.md#higher-order-reconstructions).
Run `uv run --locked python tests/explore_recovery.py > recovery.csv` to get one row per trial and policy.

The shared plant uses the fitted Ncore LC pair and delay, assuming a 4 Ω
nominal load. All three nominal filters have locally stable fast and slow
idle modes on this plant. The AES filters on this plant are synthetic stress
cases, **not** the AES prototypes. On their original fitted plants both AES
filters already recovered unassisted in all 64 idle trials combined.

Each run starts on the fast idle orbit. The fallback takes over 5 µs into
a scheduled overload. Both paths see the same capacitor voltage; switching
paths preserves the inductor current, capacitor voltage, bridge polarity and
queued transitions. Only the inactive nominal filter states may be changed.
The classifier checks the last four cycles of a 1 ms window measured from
release, against the fast orbit at the returning input.

For a synchronized handoff, wait 20 µs after release, then another 200 ns
past the next bridge transition. For a controller with `z' = a z + b v`,
the preset is `z* = −a⁻¹ b r`, where `r` is the returning input level. This
uses the controller's DC response, not knowledge of its target periodic state.
The finite precharge variant relaxes the inactive states toward zero during
overload, then toward `z*` with a first-order time constant. Since those
states do not drive the fallback, the script integrates that relaxation
analytically and only writes its result at handoff.

| Handoff on shared plant | Return to zero | Return to nonzero level |
| --- | ---: | ---: |
| No intervention | 0/480 | 0/720 |
| Preset at release without fallback | 0/480 | 5/720 |
| Fallback for 20 µs, direct handoff | 0/480 | 0/720 |
| Eight-step blend over 20 µs | 0/480 | — |
| Output-error tracking during fallback | 270/480 | — |
| Synchronized reset to zero | 480/480 | 0/720 |
| Synchronized ideal DC preset | Same as reset | 720/720 |
| Synchronized 2 µs precharge | 416/480¹ | 720/720 |
| Synchronized 5 µs precharge | 416/480¹ | 564/720 |
| 2 µs precharge with preset 2% low | — | 402/720 |

¹ The other 64 idle runs were numerically unresolved on the AES2-derived
controller after long clipping. The nominal state had decayed nearly to zero;
this isn't evidence of capture by a competing mode. Only `TARGET` counts as
success. The CSV distinguishes unsettled, competing and inconclusive cases.

A fixed 20 µs hold plus ideal zero reset also passed 480/480 at idle, but
126 trials contained a bridge pulse shorter than the propagation delay at
or after handoff, versus none with synchronized reset. This is a timing
warning, not a modeled hardware minimum pulse width.

The grid uses five combinations of load (2–8 Ω), L, C and delay. Per
controller and combination: 32 idle returns (four phases, ±1.05 or ±2,
20 or 500 µs), 16 each to +0.4 and +0.7 (two phases), and 16 seeded trials
to −0.6 with varied phases, levels and durations. Counts are not probabilities.
The inputs are steps, detection and release are scheduled, and the internal
states are ideal mathematical coordinates. Check actual reset circuitry,
component tolerances, detector behavior and moving signals before treating
a protected design as robust.

### Automatic recovery with a moving input

`tests/explore_tracking.py` uses the same three filters, shared plant and
five corners. It adds a sine/cosine state pair to integrate a continuous
reference `r` within each segment, and a watchdog that observes **bridge
edges only**. To reproduce the results:

```sh
uv run --locked python tests/explore_tracking.py > tracking.csv
uv run --locked python tests/explore_tracking.py --margins > margins.csv
```

After an 8 µs gap without a bridge transition the fallback takes control.
After a train spanning 20 µs with no such gap, the selector switches back
200 ns after the qualifying edge. The script replays each segment up to
the first latch change and discards later speculative events. It preserves
both filters, the LC and pending switches. Input changes do not reset the
watchdog. A later dropout can trigger another attempt.

The previous experiment compared `H(v)` to `r`, where `v` is capacitor
voltage. Here we also test `H(v − r)` against zero in both paths. This
**changes the reference transfer**, not just recovery. With a constant
input near the output, the error filter's desired mean state is near zero.
For a moving input we can keep driving it from the measured error while
adding damping during fallback:

```text
normal:    z' = A z + B (v − r)
fallback:  z' = A z + B (v − r) − z/τ
```

A common decay rate shifts every controller pole left by `1/τ` while
inactive. One possible implementation in capacitor coordinates is a
switched shunt conductance `C/τ` per grounded integrator capacitor. No
component realization, switch injection or saturation is modeled here.

**Moving-input test.** From fast idle, apply ±1.5 for 40 µs, then a sine
of amplitude 0.6 at 1, 5, 10 or 20 kHz, with four release phases. Allow
250 µs for handoff. In the following 1 ms require nominal control, ≥200 kHz
mean switching rate, no gap over 8 µs (or the shorter watchdog limit),
and complex fundamental gain within 0.05 of unity. The output phasor is
integrated from the bridge events and the two LC boundary states. This is
not THD or a proof of periodicity. `last_return_us` measures the selector
change relative to overload release, not audio settling time.

| Nominal filter while fallback drives the bridge | Passed / 480 | One fallback visit and pass |
| --- | ---: | ---: |
| Previous threshold architecture, 2 µs DC preset follower | 120 | 85 |
| Error input, left running | 3 | 0 |
| Error input, disconnected and discharged in 2 µs | 480 | 480 |
| Error input, 2 µs added damping | 480 | 480 |
| Error input, 5 µs added damping | 476 | 258 |
| Error input, 10 µs added damping | 312 | 71 |

A visit is one entry and exit. The CSV records `changes` separately from
`result`; an exit does not guarantee a pass.

With 2 µs damping, median handoff was 21.1 µs after release, maximum
34.2 µs. The maximum fundamental error in the measurement window was
0.24%. Both fast discharge and added damping passed, but 51 discharge
trials versus one damped trial had a pulse below the transport delay.
Treat near-zero pulse widths as unresolved hardware behavior.

**Detector checks (2 µs damping).** On 120 below-rail sine starts at a
zero crossing (amplitude 0.6 or 0.85), 105 passed unassisted. The 8 µs
watchdog intervened 16 times, all at 20 kHz, covering the 15 failures and
one otherwise successful run. All 120 passed. A 5 µs timeout passed only
101. With 1 ms of overdriven cosine at amplitude 1.1 or 1.5 followed by
0.6, all 120 passed for both 20 and 80 µs qualification. Increasing the
interval cut the maximum number of selector changes from 42 to 6, but
increased the maximum final handoff time from 46.8 to 105.6 µs.

**Sensitivity.** All 600 seeded trials varying overload (±1.02–2 for
8–250 µs), carrier phase, sine phase, amplitude (0.1–0.85), frequency
(integer kHz from 1–20) and independent damping times (1.6–2.4 µs) passed;
590 needed just one visit. Of 52 trials with a pulse shorter than the
delay, 47 had their shortest pulse within 1 µs of the abrupt overload onset
and five within 1 µs of a selector change. Pulse widths are measured between
observed transitions, excluding partial pulses at recording boundaries.

`--margins` perturbs one controller coordinate at the first return to
nominal operation. For each sign, increase the kick on a discrete grid
until an 8 µs dropout occurs in the next 100 µs, without retries. Scale by
the coordinate's contribution to comparator voltage (`|Cᵢ Δzᵢ|`, percent
of a unit rail). The smallest observed trip per coordinate across 1 and
20 kHz, four phases and five corners was:

| Model | State 0 | State 1 | State 2 | State 3 |
| --- | ---: | ---: | ---: | ---: |
| AES1-derived | 0.75% | 0.075% | 0.15% | — |
| AES2-derived | 20% | 0.35% | 0.25% | 0.5% |
| Ncore-derived | 2% | 0.35% | 0.75% | — |

These are observed upper bounds on the smallest retriggering kick in this
particular companion realization, **not** component tolerances or basin
boundaries. A trip does not imply permanent failure. The results concern
synthetic models, not commercial amplifiers.

## Event search and limits

The filter must be proper. A direct term D changes feedback by
`D * (new_output - old_output)` at each switch. A queued transition
and an input step at the same instant are evaluated together. If a
zero-delay switch immediately demands the opposite output, the simulator
reports `UNRESOLVED` rather than iterating an algebraic loop.
Unsupported circuits or invalid seeds raise `ValueError`. Periodic initialization
also requires a delay shorter than both pulse widths. Free evolution has no
such restriction. There is no dead time, hysteresis, pulse suppression, internal
saturation, pole knockout or load change model.

On the modal fast path with drive `u`, each mode evolves as
`x(t) = u + (x(0) - u) exp(p t)`.
Until the next scheduled event, the search examines intervals from left to
right. For the signed threshold residual F, a bound M on the absolute second
derivative is the sum of `abs(c * p² * (x - u))` over modes at the left edge.
This bound cannot increase under constant drive because the poles are stable.
The search shortens an interval until a Taylor bound excludes a crossing or
`abs(F') > M * width` establishes monotonicity. Only then does it refine a
bracket with safeguarded Newton steps. Equal signs at the endpoints alone
cannot exclude an intervening pulse.

For [general state-space dynamics](stability.md#what-the-return-map-measures)
the same stability assumption on the poles would be unsafe. Instead the
simulator evaluates the augmented matrix exponential on bounded intervals
with `||A dt||∞ ≤ 4` in balanced coordinates. It uses 32 Taylor terms after
the constant term and bounds higher derivative contributions to isolate
the earliest reversal before bisection. A scalar state uses a closed-form
crossing time. Sampling replays the same events with SciPy matrix exponentials.

`time_tol_s` (default `1e-15`) controls refinement and the minimum subdivision
scale. It is not a timestep or a guaranteed global timing error. Near-tangent
events, extreme time-scale separation, numerical overflow and long holds on
stiff systems may give `UNRESOLVED`. The search permits 8,192 intervals
per segment and up to 80 refinement iterations.

`tests/test_transient.py` checks single-pole timing, short pulses, reference
frequencies, and all three reconstructed Ncore modes. It also perturbs the
filter mid-pulse and independently estimates the full one-period spectrum.
This gives the Floquet multipliers from `solve()` plus the neutral time-shift
multiplier of one.
