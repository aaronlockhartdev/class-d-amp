# Nominal feedback search: Sobol baseline

Run from the checkout, not from an installed `socd` wheel. This is the baseline
for comparing future search algorithms. It doesn't evolve candidates or combine
objectives into one score.

```bash
uv run --locked python -m optimizer --power 7 --seed 229 --output baseline.csv
uv run --locked --extra cuda python -m optimizer --backend cuda --orders 3 5 8 --feedback mixed --power 7
```

`--power m` draws 2^m scrambled Sobol points **per order and feedback family**.
Defaults: power 5, seed 229, orders 3–12, both families, CPU. The runner slices
one net into batches of at most 128. With the same order and seed, the voltage
family uses the same controller coordinates as the mixed family, without the two
sensor weights. Times include model construction, analysis and any initial JIT.

`--output` creates a new CSV and refuses to overwrite a file. It records every
row, including failures. The `coordinates` and `requirements` columns are JSON;
replay the decoded values with
`evaluate(Space(order, feedback), [coordinates], requirements=Requirements(**requirements))`.
Indices are zero-based within each family and order.

## Design space

Order includes two physical LC states. The nominal plant is 30 µH, 680 nF,
4 Ω, 150 ns transport delay. The controller is a proper, stable, minimum-phase
cascade with unit DC gain. Scaling the ideal zero-threshold comparator's input
by a common positive factor doesn't change its decisions.

`Space.decode` accepts a matrix with one candidate per row, all coordinates in
[0, 1]. Frequency and Q ranges below are logarithmic, in coordinate order:

1. Real lead section: pole 220–660 kHz, zero 60–210 kHz.
2. Use the remaining controller states in pairs. Each biquad uses pole frequency
   10 kHz–2 MHz, zero/pole frequency ratio 0.5–2, pole Q 0.4–8, zero/pole Q
   ratio 0.5–2. Q below 0.5 gives two real roots. A final unpaired state uses
   just the frequency and ratio for a real pole and zero.
3. `voltage` applies this controller to capacitor voltage, building a factored
   `Loop.from_zpk` with the LC poles included. `mixed` applies it to
   `v_C + r i_L + k u` where `u` is bridge voltage. Two additional linear
   coordinates set `r` from −15 to +15 mΩ and `k` from −0.00025 to +0.00025.
   The batched state-space realization shares a single inductor and capacitor.

These are baseline sampling ranges, not electrical limits. This search doesn't
cover all pole/zero counts, independent controllers per sensor or component
realizations. Compare orders separately; more states do not imply more useful
dynamics, particularly near cancellations.

## Requirements

`Requirements` sets the design limits. Change the physical corners with
`plants=` and the numerical resolution or backend with `options=`.

```python
from optimizer import Requirements, Space, evaluate

space = Space(5)
limits = Requirements(max_spectral_radius=.98, switching_frequency_range_hz=(120e3, 700e3))
result = evaluate(space, space.sobol(5, seed=229), requirements=limits)
print(result.feasible.sum())
```

The CLI accepts the same overrides as JSON:

```bash
uv run --locked python -m optimizer --orders 5 --requirements '{"max_spectral_radius":0.98,"stability_duty_range":[0.1,0.9]}'
```

| Requirement | Default | Applies to |
| --- | --- | --- |
| `characterization_duty_range` | 5–95% | Coverage, numerical convergence, waveform checks and performance. Must cover 25–75% for the largest THD stimulus. |
| `stability_duty_range` | 10–90% | Hard stability checks, including both endpoints. Must straddle idle within the characterization range. |
| `max_spectral_radius` | 1 | Ceiling in the stability range. Marginal, unstable and unverified samples still fail there. |
| `idle_frequency_range_hz` | 400–600 kHz | Allowed idle frequency. |
| `target_frequency_hz` | Idle band midpoint | Select the nearest idle mode, not necessarily the most stable. |
| `switching_frequency_range_hz` | None | Optional frequency bounds over the entire characterization range. |
| `min_edge_slope`, `min_threshold_clearance` | 0, 0 | Strict lower bounds over the characterization range, in normalized voltage per period and normalized voltage. |
| `audio_band_hz` | 20 Hz–20 kHz | Loop gain objective only; THD and IMD stimuli remain fixed for comparability. |

## What passes

One `Loop.characterize` call per plant and batch selects the mode nearest
500 kHz at idle. The default search band is 10 kHz–1 MHz; competing modes
outside it won't be found. The summary counts overlap:

- **coverage**: mode tracked over the requested 5–95% duty interval.
- **converged**: the two numerical resolutions agree over that interval.
- **stable**: complete coverage with every sampled return map locally stable
  in the stability range. A tighter radius ceiling is a separate pass condition.
- **retry**: only the two-resolution convergence check failed.
- **pass**: all constraints satisfied and objectives finite. Competing modes
  and instability outside the stability range are diagnostics, not vetoes.
  A missing or unconverged branch there still prevents scoring the full range.

`Evaluation.constraints` uses finite values ≤ 0 for passing constraints
(`False` for flags). `Evaluation.objectives` is minimized column by column:

- Worst estimated bridge THD at 1 and 6 kHz, peak modulations 0.25 and 0.5;
  harmonics up to fifth within 22 kHz.
- Worst estimated bridge IMD at 19 + 20 kHz, 0.15 and 0.20 peak **per tone**;
  products through third order within 22 kHz.
- Negative minimum audio loop gain and DC gain ripple, both in dB.
- `negative_stable_modulation`: maximize the symmetric modulation depth around
  idle, stopping at the last stable sample before a gap or non-stable sample
  on either side. This uses physical stability, not the optional tighter ceiling.

`normal_max_radius` covers the required interval; `max_radius` covers the full
sweep. `first_instability_duty` is the nearest sampled unstable or marginal duty
to idle (lower on ties, NaN if none observed). An unresolved sample limits
`stable_modulation` but is not labeled unstable. `stable_power_fraction` is
the square of that depth relative to an ideal rail-limited sine, not measured
power or recovery performance. A fully stable 5–95% scan therefore reports
0.9 and 0.81. Refine promising rows adaptively: narrow instabilities can be
missed, and changing required endpoints can change the sampling grid.

Best THD and best IMD are independent minima among passing rows and may be
from different candidates. A dash means no passing candidate. These are
[estimates](../docs/distortion.md), not measured hardware performance.

## Rechecks and corners

```python
from dataclasses import replace
from optimizer import DEFAULT_OPTIONS, Plant, Space, evaluate

space = Space(5, "mixed")
points = space.sobol(power=7, seed=229)
first = evaluate(space, points)
if first.retry.any():
    retry = evaluate(space, points[first.retry], options=replace(DEFAULT_OPTIONS, harmonics=1000))
    print("new passes", retry.feasible.sum())
if first.feasible.any():
    corners = (Plant(), Plant(load_ohm=3.), Plant(capacitance_f=714e-9))
    check = evaluate(space, points[first.feasible], plants=corners, mode="adaptive")
    print("pass all corners", check.feasible.sum())
```

Multiple plants use the same coordinates. The first plant supplies `idle_hz`;
other diagnostics take the worst case or flag any observed competitor. All
corners must pass. Objectives take the worst value across corners and add
`idle_spread_hz` (maximum minus minimum idle frequency) as a sensitivity metric.
A failed corner's NaNs are never averaged away.

## Baselines

With the new defaults, power 7 and seed 229, 349 of 2,560 passed on the first
screen. Of these, 17 had instability outside 10–90% duty. With adaptive
sampling and 1,500 base harmonics, 14 of those 17 passed, two did not converge
and one lost coverage.

### Original strict baseline (used for the plots)

To reproduce the original screen, use
`--requirements '{"stability_duty_range":[0.05,0.95]}'`.

With power 7 and seed 229, the CPU and CUDA screens agreed on the pass mask
for all 2,560 rows. Repeating only the retry shortlist on CPU with 1,000
instead of 500 base harmonics gave:

| Family | Drawn | First pass | Retry | Additional passes |
| --- | ---: | ---: | ---: | ---: |
| Voltage | 1,280 | 233 | 82 | 33 |
| Mixed | 1,280 | 96 | 212 | 42 |

All 20 groups had at least one first-pass candidate, but order 12 had only
four between the families. These counts measure sampling yield, not the best
achievable performance at each order. Verify finalists adaptively and with
switching simulations before treating small differences as meaningful.

## Feedback and loop-gain plots

From the repository root, rerun this baseline and regenerate the three PNGs:

```bash
PYTHONPATH=tests uv run --locked --extra plot python -m optimizer.compare
```

- [Feedback magnitude and phase](plots/feedback.png) shows all passing designs.
  Magnitudes are relative to each design's 20 Hz value. Phase includes delay.
- [Loop gain](plots/loop-gain.png) highlights the best **minimum** loop gain
  per family, not the lowest distortion. The lower plot takes the minimum over
  20 Hz–20 kHz at each duty. Both winners and five references are rechecked
  adaptively with 1,500 base harmonics and 2,048 audio frequencies.
- [Screen results by order](plots/by-order.png) includes the higher-resolution retries.

The estimated loop magnitude is `abs(loop.response(f)) * dc_gain`, without
aliasing correction. The [references](../docs/putzeys-validation.md) retain their
own plants and delays. They are model comparisons, not hardware measurements
or entries subject to the same design constraints.
