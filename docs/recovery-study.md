# Recovery experiments

The [overload example](transients.md#overload-and-recovery) shows one
reconstruction settling into a slow competing mode. These experiments ask
whether changing the controller during overload can help the same plant
return to its intended mode.

## Testing a protected design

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

## Reconstructing the two-pole bypass

[The Ncore white paper, §5.3](https://www.hypex.nl/media/41/a4/c1/1697639958/Ncore%20Technology.pdf)
identifies the change in order and detection inside the loop. The
[patent](https://patents.google.com/patent/US8049557B2/en) describes ways to
suppress the forward filter. Neither the plots nor this exercise identify
the production circuit, its detector thresholds or its state handling.
The [AES paper](https://www.hypex.nl/media/3f/62/4a/1682342035/Globally%20modulated%20self-oscillating%20amplifier.pdf)
does not specify this protection scheme. Its two fits are controls.

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.reference_recovery --out runs/experiments/reference-recovery --workers 10
```

Start with each [fitted loop](putzeys-validation.md#higher-order-reconstructions)
on its own inferred LC pair, assuming 4 Ω. Keep the LC, real poles and real
zero. Disconnect the active complex pole pair and its corresponding zero
pair. This gives order 5 → 3 for Ncore and AES1, 6 → 4 for AES2. Check the
full responses at 128 frequencies against the original polynomial fits.
For Ncore the tests also check the reduced response against the independent
hand-built realization above.

Compare two ways to realize the same full voltage path `H` and reduced
path `F`. In cascade the correction sees the output of `F`. In the additive
realization the modes are driven in parallel; the comparator switches to a
different weighting of the retained states and feedthrough during bypass.
Both keep exactly the same retained state equations. Neither resets the LC
or pending bridge events. A match between transfer functions does not imply
that reconnecting the stored states produces the same transient.

With the same 16 delays and two signs as above, both Ncore realizations
matched the reference result: 0/32 on the fast orbit unassisted or with
immediate restoration, 32/32 after either 5 or 20 µs. Each AES fit reached
its target in all 32 cases even without intervention. These are comparisons
to a simulation, not independent measurements of overload behavior.

**Automatic switching experiment.** As a proxy for internal deviation,
compare the command with the sensed capacitor voltage at 2 MHz. Enter bypass
after four consecutive absolute errors above 0.9 and return after ten below
0.05, in units of one rail. Use no scheduled switching times. Replay to each
decision, preserving the transport queue and letting disconnected states
relax naturally. The thresholds are experimental: an initial return threshold
of 0.10 produced repeated switching at ±1.1.

For each Ncore realization, both ±1.1 and ±2 returned to the fast orbit in
64/64 trials combined. Bypass began 1.5 µs after onset and ended 11 µs after
release. At ±0.01 none of 32 steps triggered protection. At ±0.4 **all 32
hit the ten-switch limit**; the unprotected model also reached a competing
mode. The detector therefore passes the large-clip regression but is not
ready for general use. All pulses are 500 µs long, returning to zero.

## Can three controllers share one recovery loop?

`experiments/explore_recovery.py` compares a separate, fixed [Philips-style lead-lag](putzeys-validation.md#philips-ucd-patent)
with three nominal filters derived from the [higher-order fits](putzeys-validation.md#higher-order-reconstructions).
Run `uv run --locked python -m experiments.explore_recovery > recovery.csv` to get one row per trial and policy.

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

## Automatic recovery with a moving input

`experiments/explore_tracking.py` uses the same three filters, shared plant and
five corners. It adds a sine/cosine state pair to integrate a continuous
reference `r` within each segment, and a watchdog that observes **bridge
edges only**. To reproduce the results:

```sh
uv run --locked python -m experiments.explore_tracking > tracking.csv
uv run --locked python -m experiments.explore_tracking --margins > margins.csv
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
