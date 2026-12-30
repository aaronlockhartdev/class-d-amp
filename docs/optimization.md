# Nominal feedback search

Start with the [study CLI](cli.md) for persistent runs. Install `socd[opt]` for
search algorithms. The low-level screening evaluator requires no extras.
Use the [benchmark runner](benchmark.md) for low-level algorithm comparisons.

## Python experiments

Define the model in Python when changing bounds, sharing a parameter or choosing
what to optimize. A number is fixed, a `Range` varies. Reuse the same range
object (or its explicit name) to share a coordinate. Separate unnamed ranges
with identical bounds are independent. Frequencies are in Hz, not rad/s.

```python
from socd.opt import (
    Architecture, Controller, Measurements, Objective, Plant, Problem,
    Range, RealPole, RealZero, Requirements,
)

pole = Range(220e3, 660e3, "lead_pole")
controller = Controller(
    sensor="voltage",
    poles=[RealPole(pole)],
    zeros=[RealZero(Range(60e3, 210e3, "lead_zero"))],
)
space = Architecture.from_paths(controller)
print(space.describe())
print(space.values([[.5, .5]]))  # geometric midpoints, named arrays
problem = Problem(
    space=space,
    plants=[Plant(load_ohm=4), Plant(load_ohm=8)],
    requirements=Requirements(max_spectral_radius=.98),
    measurements=Measurements(thd_target_db=-110., imd_target_db=-115.),
    objectives=[Objective("distortion_db", -40., 50.), Objective("audio_gain_db", 65., 15.)],
)
result = problem.evaluate(space.sobol(5, seed=229))
print(result.feasible.sum())
```

For a persistent search, install the `opt` extra and supply the problem to a
[Study](opt-api.md#study):

```python
from socd.opt import Study

study = Study(problem, population=32, budgets=[128], adaptive=4, switching=1)
```

Run `study.run("runs/lead-corners")` in a new directory. The
[first search tutorial](first-search.md) shows how to inspect the result.

- `Objective(metric, best, reference)` maps those two values to 0 and 1.
  Reverse the endpoints to maximize. These are scales, not pass/fail limits.
  `distortion_db` is the worse of THD and IMD relative to their respective
  targets. `audio_gain_db` is the minimum in the normal duty range. Other
  metrics such as `gain_ripple_db`, `stable_modulation` and `normal_max_radius`
  can be selected instead. The raw metrics remain in `result.diagnostics`.
- `Measurements` sets THD (frequency, peak level) pairs, two IMD tones,
  peak levels per tone and bandwidth for both screening and switching.
  `Requirements` sets limits. The duty span must cover the largest stimulus.
- Use `RealPole(0)` for an integrator, `RealPole(10.)` for a 10 Hz pole,
  `ComplexPolePair(frequency, q)` or `ComplexZeroPair(frequency, q)` for a
  pair (Q > 0.5), and `right_half_plane=True` to reflect a root.
  Positive frequencies and Q use log coordinates. Symmetric signed gains
  concentrate samples near zero; other gains use linear coordinates.
  `pareto.csv` includes both unit coordinates and `value.*` columns.
- `Architecture.from_paths(v, i, ...)` sums proper controllers on the same LC.
  Choose `sensor="voltage"`, `"current"` or `"bridge"`, and set
  `reference="error"`, `"comparator"` or `"none"` explicitly when routing matters.
  A voltage path in the first position takes `v_C − r` by default. Ordinary
  current and bridge paths remain feedback only. An origin pole defaults to
  its own sensor error for DC balance; a non-voltage first path otherwise
  defaults to comparator injection. No reference gains are searched.
  For state links or taps both forms keep pairs first, then reals, in
  declaration order within each group, so crossing frequencies don't swap links.
- `Architecture.transfer(controller)` interprets the same factors as **all**
  of the feedback dynamics. Only the plant delay applies. There is no LC or
  load dependence, so this is a mathematical benchmark, not a component design.
  Gain multiplies DC-normalized factors (origin poles use 2π·1000/s).

For CLI runs the long and short forms below are equivalent. `--describe`
prints the reference routing, order, coefficients and coordinate ranges
without starting a search or creating a directory.

```bash
uv run --locked --extra opt python -m socd.opt.benchmark --describe \
  --architecture 'voltage: poles=origin,real zeros=real,real + current: poles=pair zeros=real'
uv run --locked --extra opt python -m socd.opt.benchmark --describe --architecture v-ir-rr+i-c-r
```

Use `low` for a leaky pole, `rhp-real` or `rhp-pair` for reflected zeros,
and omit an empty list or write `none`. The benchmark shorthand keeps the original bounds,
sorting and sensor defaults. See the convergence study (`experiments/README.md`)
for a complete Python experiment.

For algorithm comparisons, neighborhood refinement and corner checks,
see [low-level benchmarks](benchmark.md) and [search results](search-results.md).

## Design space

Order includes two physical LC states. The nominal plant is 30 µH, 680 nF,
4 Ω, 150 ns transport delay. In the restricted `Space` family the controller is a proper, stable, minimum-phase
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

These are the original baseline spaces. The ranges are not electrical limits.

### Free pole-zero and sensor structures

Use `Architecture` instead of `Space` to remove the prescribed lead section,
pole/zero pairing and equal-degree restriction. Each population still has
one fixed structure. Use `+` for independent paths summed at the comparator.
The two LC states and transport delay are always shared.

| Example | Total order | Meaning |
| --- | ---: | --- |
| `v-rc-rc` | 5 | One real pole and one complex pair; independent zeros |
| `v-rrc-Rc` | 6 | Strictly proper with one right-half-plane real zero |
| `v-r-r+i-r-r` | 4 | Separate capacitor-voltage and inductor-current filters |
| `v-r-r+u-r-r` | 4 | Separate post-filter and bridge (pre-filter) paths |
| `v-r-r+i-c-r+u-0-0` | 5 | Three sensors, including a static bridge tap |
| `viu-rc-rc` | 5 | Three inputs to the **same** three controller states |
| `v-r-r+v-c-c` | 5 | Voltage core plus additive correction, both always active |

Each block is `sensors-poles-zeros`. Start with `v` (voltage). The first sensor
in a block drives its specified transfer function. The first block has unit
DC gain unless it contains an integrator. Later blocks have signed relative
weights. Each block must be proper **without** using the LC poles.

Coordinates in [0, 1] are consumed left to right, block by block:

1. Poles, then zeros, in written order. `r` takes a log frequency (1 kHz–4 MHz).
   `c` takes a log natural frequency in the same range then a log Q (0.51–16)
   for a conjugate pair. Uppercase `R` and `C` reflect **zeros** into the right
   half-plane. `0` means no roots. Pole `l` is a leaky integrator (1 Hz–1 kHz);
   `i` is an ideal integrator (2π·1000/s, no coordinate). An uncancelled
   integrating state that drifts off idle fails the DC-equilibrium check.
2. One gain per block after the first. The signed map is
   `limit * sinh(6*(2*x-1))/sinh(6)`, with limits 2 for voltage, 0.1 Ω for
   current and 0.01 for bridge voltage.
3. For each additional sensor **within** a block, one independent injection
   weight per state, then a direct weight, using the same map. State injection
   is scaled by the section's angular frequency and the block output scale
   applies to the whole block. These weights are realization-specific.

Single voltage paths without error injection keep their factored roots during screening.
Error-driven, parallel and shared-state paths use the physical state equations, checked
against their factored response at 12 frequencies; unresolved rows fail
`unresolved_realization` rather than stopping the population. Switching
verification checks the generalized realization again at 128 frequencies.
These checks cannot rule out every ill-conditioned design.

```python
from socd.opt import Architecture, Problem

space = Architecture("v-r-r+i-r-r")
points = space.sobol(7, seed=229)
print(space.order, space.dimension, Problem(space).evaluate(points).feasible.sum())
```

### Error integrators

`i` in the **sensor** field means inductor current. In the **pole** field
it means an ideal integrator. Use `l` for a leaky pole. For example:

```bash
uv run --locked --extra opt python -m socd.opt.benchmark --out runs/experiments/driven \
  --architecture v-ir-rr --architecture v-lr-rr --architecture v-iir-rrr \
  --architecture v-r-r+v-i-0 --methods moead --population 64 --generations 5 \
  --seeds 229 --adaptive 4 --switching 1 \
  --corner '{"load_ohm":3}' --corner '{"load_ohm":6}'
```

Each block containing `i` or `l` takes the **error** at its first sensor:
`v_C − r`, `u − r`, or `i_L − r/(4 Ω)`. The current scale stays fixed across
load corners. Other sensors in the block remain feedback taps. The reference
passes through the same states and zeros, including direct feedthrough.
The primary voltage path also takes `v_C − r` without an integrator.
For example, `v-r-r+i-r-r` feeds the reference only to the voltage path,
while `v-r-r+v-i-0` drives both voltage paths with the same error.

```python
from socd.opt import Architecture, Problem

space = Architecture("v-ir-rr")
point = [.73926814, .40395066, .56412666]  # real pole, two zeros
assert Problem(space).evaluate([point]).feasible.item()
amp = space.amplifier(point)
orbit, = amp.solve(.3).points
assert abs(orbit.duty - .65) < 1e-9
```

`space.decode(...)` still returns feedback alone. Screening and adaptive
verification use [amplifier characterization](api.md#characterize)
for error paths, not a fictitious leak. At a constant reference a voltage
error integrator requires mean bridge level `2h − 1 = r`. A cascade of
integrators can impose just one independent constraint. Two separate ideal
integrators can agree on duty but leave an undetermined relative state
offset. The solver returns a representative of the family and keeps the
neutral multiplier. The stability requirement therefore rejects these rows.
If voltage and current integrators demand different means at a load corner,
the solver reports incompatible DC balance instead. For example, at 8 Ω,
`v-i-r+i-i-0` would require both `mean(u) = r` and `mean(u) = 2r`.

Switching CSVs report [minimality](api.md#minimality) for the
amplifier: order, uncontrollable and unobservable dimensions, DC nullity
and free offsets. No state is discarded. Use `amp.loop.minimality()` to
check just the bridge-to-comparator path.

In a historical single-seed CUDA run with nominal search and two local populations, 109/320 single-integrator,
129/320 leaky and 110/320 double-integrator candidates passed nominally.
Each had four adaptive passes. The selected finalist from each stayed on
target during switching-level tone checks at 3, 4 and 6 Ω. Only the first
two recovered from both clipping polarities within 3 ms at all three loads.
The separate correction path passed 82/320 nominally but none of four
adaptive rechecks. These are individual trials, not limits on the structures.

### Controller state links

Append `@source:destination` to the architecture, with multiple links
separated by commas. Each adds a signed rate times the source state to
the destination derivative. A self-link tunes local feedback. `@all`
adds every directed link including self-links, in source-major order.

```python
from socd.opt import Architecture

network = Architecture("v-i-0+v-i-0@all")
assert network.order == 4  # LC and two controller states
assert network.dimension == 5  # second path gain, then four rates
assert network.links == ((0, 0), (0, 1), (1, 0), (1, 1))
```

- Controller states are numbered from zero, excluding the two LC states.
  Blocks follow the string order. Within a block, conjugate pairs precede
  real poles; each group keeps declaration order so links cannot swap when frequencies cross. Each second-order
  section stores the state followed by its scaled derivative. Links apply
  to these realization coordinates, not to the original root labels.
- One coordinate per link follows the existing path parameters. The rate
  in s⁻¹ is `2π·4e6·sinh(12(2x−1))/sinh(12)`; 0.5 leaves that connection
  unchanged. Rates add to the existing A matrix, including any cascade
  couplings. They can move poles off zero or into the right half-plane.
  They do not add states or change the LC plant.
- Use `--architecture v-ir-rr+u-i-0@0:2,2:0,2:2` for cross-feedback
  between the voltage and bridge paths plus a self-link on state 2.
  Both screening and switching use the resulting state equations.

In a short MOEA/D check (seed 229, 64 × 5 nominal candidates per structure,
two local populations, 3/4/6 Ω), this cross-path example had 121 nominal
passes and four adaptive passes. The one switching finalist recovered from
both clipping polarities at all three loads. Its closed controller had no
remaining DC nullspace. This is not evidence that two independent ideal
integrators with no local feedback would recover.

### Enumerating voltage structures

`Architecture.voltage_structures(order)` and `--enumerate-voltage` include
all proper, minimum-phase, single-voltage-path **counts** of ideal, leaky,
ordinary real and conjugate-pair poles, with real and conjugate-pair zeros.
They omit the all-ideal chain with no zeros: it has no adjustable parameter.
Each structure gets its own population. Links and parallel paths are explicit,
not enumerated.

Orders 3–12 contain **14,829** such structures; start with
`--enumerate-voltage 3 4` (32 structures). To reproduce the original 720
ordinary-pole structures across all orders, add `--ordinary-only` or pass
`integrators=False` in Python.
`--architecture` accepts an explicit structure and can be repeated. Supply
`--orders` or `--feedback` as well to include baseline populations.

## Requirements

`Requirements` sets the design limits. Change the physical corners with
`plants=` and the numerical resolution or backend with `options=`.

```python
from socd.opt import Problem, Requirements, Space

space = Space(5)
limits = Requirements(max_spectral_radius=.98, switching_frequency_range_hz=(120e3, 700e3))
result = Problem(space, requirements=limits).evaluate(space.sobol(5, seed=229))
print(result.feasible.sum())
```

The low-level Sobol runner accepts requirements as JSON:

```bash
uv run --locked python -m socd.opt --orders 5 --requirements '{"max_spectral_radius":0.98,"stability_duty_range":[0.1,0.9]}'
uv run --locked python -m socd.opt --orders 5 --modulation-depth 0.84
```

The workbench takes **modulation depth** as a percentage. In Python use
`Requirements().with_modulation(.84)`, or pass `--modulation-depth 0.84`
instead of `stability_duty_range` on the command line. For a bridge switching
between −1 and +1, high duty fraction `D` gives mean bridge level `2D − 1`.
Peak depth `m` therefore requires stability from `(1 − m)/2` to `(1 + m)/2`:
80% gives 10–90% duty and 84% gives 8–92%. Depth is a voltage fraction,
not a power fraction. Use the explicit duty interval for asymmetric limits.

The characterization range widens if necessary and never shrinks automatically.
This sets steady-orbit stability, not the amplitude of the separate THD/IMD
tests. Steady stability alone does not establish sustained tracking.

| Requirement | Default | Applies to |
| --- | --- | --- |
| `characterization_duty_range` | 5–95% | Coverage, numerical convergence, waveform checks and performance. Default stimuli require at least 25–75%. |
| `stability_duty_range` | 10–90% | Hard stability checks, including both endpoints. Must straddle idle within the characterization range. |
| `max_spectral_radius` | 1 | Ceiling in the stability range. Marginal, unstable and unverified samples still fail there. |
| `idle_frequency_range_hz` | 400–600 kHz | Allowed idle frequency. |
| `target_frequency_hz` | Idle band midpoint | Select the nearest idle mode, not necessarily the most stable. |
| `switching_frequency_range_hz` | None | Optional frequency bounds over the entire characterization range. |
| `min_edge_slope`, `min_threshold_clearance` | 0, 0 | Strict lower bounds over the characterization range, in normalized voltage per period and normalized voltage. |
| `audio_band_hz` | 20 Hz–20 kHz | Loop gain objective only; set stimuli separately in Measurements. |

## What passes

One `characterize` call per plant and batch selects the mode nearest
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
(`False` for flags). The default objectives are:

- Worst estimated bridge THD at 1 and 6 kHz, peak modulations 0.25 and 0.5;
  harmonics up to fifth within 22 kHz.
- Worst estimated bridge IMD at 19 + 20 kHz, 0.15 and 0.20 peak **per tone**;
  products through third order within 22 kHz.
- Maximize minimum `audio_gain_db` and minimize `gain_ripple_db` over the required
  **stability** interval (normally 10–90%), both in dB. The full-range values
  remain in `min_full_audio_gain_db` and `full_gain_ripple_db`. The audio band
  must remain below half the switching rate throughout characterization.
- `stable_modulation`: maximize the symmetric modulation depth around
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
[estimates](distortion.md), not measured hardware performance.

## Optimizing propagation delay

Keep a fixed delay by default, or make nominal delay the last search coordinate:

```python
from socd.opt import Plant, Problem, Space

problem = Problem(Space(5, "mixed"), plants=(Plant(4), Plant(8))).with_delay()
points = problem.space.sobol(power=4, seed=229)
print(problem.space.values(points)["delay_s"] * 1e9)
```

`with_delay(minimum_s=50e-9)` searches logarithmically from a **nominal**
floor. The slowest corner must still fit inside half a cycle at the minimum
idle frequency; this sets the search ceiling. All existing plant delays are
ratios to the first plant's positive delay. A 157.5 ns corner against 150 ns
becomes 105 ns when the search chooses 100 ns. The helper adds ±5% on the
first load and, for LC models, nominal and +5% open circuits. Other loads
retain their specified ratios. A 50 ns choice can therefore be tested at
47.5 ns. Propagation delay is not dead time.

Use **Optimize propagation delay** in the workbench, or pass
`--min-delay-ns 50` to `python -m socd.opt` or `python -m experiments.global_depth`.
The latter retains the experiment's matched ten-condition envelope. Saved
studies store the mapping and replay the original design at each corner.

## Rechecks and corners

```python
from dataclasses import replace
from socd.opt import DEFAULT_OPTIONS, Plant, Problem, Space

space = Space(5, "mixed")
points = space.sobol(power=7, seed=229)
first = Problem(space).evaluate(points)
if first.retry.any():
    retry = Problem(space).evaluate(points[first.retry], options=replace(DEFAULT_OPTIONS, harmonics=1000))
    print("new passes", retry.feasible.sum())
if first.feasible.any():
    corners = (Plant(), Plant(load_ohm=3.), Plant(capacitance_f=714e-9),
               Plant(None), Plant(None, delay_s=157.5e-9))
    check = Problem(space, plants=corners).evaluate(points[first.feasible], mode="adaptive")
    print("pass all corners", check.feasible.sum())
```

Multiple plants use the same coordinates. The first plant supplies `idle_hz`;
other diagnostics take the worst case or flag any observed competitor. All
corners must pass. Audio metrics, stable modulation and stable power use loaded plants only.
Open circuits contribute to constraints, frequency and stability limits, and mode
diagnostics. The default multi-plant objectives add `idle_spread_hz` (maximum
minus minimum idle frequency across loaded plants) as a sensitivity metric.
A failed corner's NaNs are never averaged away.
