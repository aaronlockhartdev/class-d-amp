# Transient simulation

`Loop.transient()` lets the comparator and delayed power stage determine the
switching times. It doesn't require a periodic solution, a search band or a
fixed timestep. Use it to test startup, disturbances and overload recovery.

```python
from socd import Loop, TransientStatus

loop = Loop([1], [1, 10e-6], delay=1e-6)
trace = loop.transient(100e-6)
assert trace.status == TransientStatus.OK
print(round(trace.frequency_hz[-1]))  # 261913
wave = trace.sample(sample_rate_hz=20e6)
```

The first call compiles CPU kernels. If you constructed a CUDA loop, pass
`backend="cpu"` to this method explicitly. All times are in seconds.

## Threshold and initial conditions

The bridge drives the supplied feedback path G with −1 or +1. The comparator
commands +1 when the feedback voltage is **below** `threshold`, and −1 above
it. A decision reaches the bridge after `loop.delay`. This is a transport
delay: even a pulse shorter than the delay is transmitted.

`threshold` can be a constant or a sequence of `(time, level)` steps. Start
at time zero, use strictly increasing times, and end at or before `duration`.
The new threshold applies at the step, including when an old-threshold crossing
coincides with it. Already scheduled bridge transitions are not cancelled.

The threshold is **not** the harmonic solver's `dc_input` or an external source
voltage. In this non-inverted feedback convention, the periodic threshold is
`G(0) * (2*duty - 1) + dc_input` when G has finite DC gain, up to harmonic
and root errors. For an ideal integrator a threshold change cannot cancel a
nonzero mean drive. See [DC balance](api.md#solvestatus). Periodic starts use
the computed state and comparator voltage, not this formula.

- `initial="rest"` starts the filter at zero with an empty delay queue.
  `initial_output=1` or `-1` selects the initial bridge level. The threshold
  defaults to zero. If feedback starts exactly at the threshold, the first
  nonzero derivative determines which way it departs. A decision at zero is possible.
- `initial=branch` accepts a single-point `Sweep`. Use `initial=(branch, index)`
  for a zero-based sample on a longer branch. The simulator checks the orbit
  and refines its period, then starts **just after** a rising comparator decision.
  The corresponding rising bridge transition is pending if the delay is positive.
  That initial decision is not counted again. Unstable cycles are allowed.
- `initial=trace.final_state` resumes a run on the same circuit. Times restart
  at zero. `TransientState` stores the vector `x`, bridge `output`, active
  `threshold` and ordered `pending_s` times relative to the current state.
  Each pending event flips the output. For perturbations, use `dataclasses.replace`
  on a saved state. With `Loop.from_state_space`, x is in the supplied physical
  coordinates. Coefficient models use either complex modal coordinates (follow
  `trace.poles` order and preserve conjugate pairs) or real scaled companion
  coordinates. Do not move a saved state between realizations.

For either non-rest start, `threshold=None` preserves the inherited threshold.
Supplying a different value applies a step at zero. A batch returns a list of
traces in circuit order, even for one row. Independent rows run in CPU threads.
Use one shared initial condition or a list with one per row; the threshold
schedule and duration are shared.

```python
from socd import Loop, TransientStatus

loop = Loop([1], [1, 10e-6], delay=1e-6)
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
- `sample(sample_rate_hz)` returns a `Waveform` with `time_s`, `output`,
  `feedback` and `threshold` on a uniform grid from zero up to but excluding
  `duration_s`. Values at steps are right-continuous. Sampling replays the
  events analytically; changing its rate cannot change the decisions.

## Overload and recovery

Run this example from the repository checkout. The test fixture is a
[reconstruction](putzeys-validation.md#higher-order-reconstructions), not an
installed circuit or a hardware model with overload protection.

```sh
PYTHONPATH=tests uv run --locked python - <<'PY'
from reference_loops import NCORE, reconstructed
from socd import Loop, TransientStatus

loop = Loop(*reconstructed(NCORE))
trace = loop.transient(2e-3, threshold=[(0., 0.), (0.5e-3, 2.), (1e-3, 0.)])
assert trace.status == TransientStatus.OK
print(round(trace.frequency_hz[200]), round(trace.frequency_hz[-1]))  # 496146 25585
PY
```

Here the output stays high during overload after the pending transition.
On returning to zero threshold the model settles into the slower stable mode.
This demonstrates one path to that mode, not the size of its basin of attraction
or the behavior of the NC1200 hardware.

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
