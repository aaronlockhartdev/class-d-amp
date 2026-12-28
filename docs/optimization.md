# Nominal feedback search

Start with the [study CLI](cli.md) for persistent runs. Install `socd[opt]` for
search algorithms. The low-level screening evaluator requires no extras.
The advanced benchmark commands below use their own checkpoint layout.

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

Use the same problem with the `opt` extra installed:

```python
from socd.opt.benchmark import optimize

summary = optimize("lead-search", problem, "nsga2", population=32,
                   generations=4, seed=229, verify=4, simulate=1)
```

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
  The default is error for an origin pole, otherwise comparator on the first
  path and none on later paths. Use error explicitly for typed leaky poles.
  For state links or taps the typed form keeps pairs first, then reals, in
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
and omit an empty list or write `none`. The CLI keeps the historic bounds,
sorting and sensor defaults. See the convergence study (`experiments/README.md`)
for a complete Python experiment.
## Sobol baseline

```bash
uv run --locked python -m socd.opt --power 7 --seed 229 --output baseline.csv
uv run --locked --extra cuda python -m socd.opt --backend cuda --orders 3 5 8 --feedback mixed --power 7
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

## Algorithm benchmark

```bash
uv run --locked --extra opt python -m socd.opt.benchmark runs --orders 5 --verify 6
# Extend these runs to 20 total generations without resimulating the first 10:
uv run --locked --extra opt python -m socd.opt.benchmark runs --orders 5 --verify 6 --resume --generations 20
```

Use `--extra cuda` before `python` and `--backend cuda` after `socd.opt.benchmark`
for the GPU evaluator. `--requirements` accepts the same JSON as the baseline.
The `opt` extra installs pymoo, cma and moocore in the development environment,
not as dependencies of the simulator.

CUDA defaults to four concurrent searches. Each uses its own nonblocking
stream, population and checkpoints. Only the coordinator merges archives
and writes shared reports, in submission order. CPU switching checks are
serialized because Numba's workqueue is not reentrant. Reduce `--workers`
if VRAM is tight; the workspace budget applies to each concurrent search.
Use `--workers 1` for isolated timing. CPU-only runs require one worker.

Each order, feedback family and seed is an independent comparison. Population
must be a power of two ≥16. Every method starts from the **same** scrambled
Sobol batch for that cell. That batch counts as generation one; repeats count
against the budget. The default is 64 × 10 screen evaluations per method per
seed (229, 230, 231). There are no free retries. Use `--methods` to select:

| Method | Search after initialization |
| --- | --- |
| `sobol` | Continue the same net without selection. |
| `nsga2` | Non-dominated sorting and crowding distance. |
| `nsga3` | Reference-direction survival with seeded tournament tie breaks. |
| `moead` | Parallel MOEA/D, one child per neighborhood, Tchebycheff decomposition. |
| `gde3` | Multi-objective differential evolution (`rand/1/bin`). |
| `cmaes` | Four equal subpopulations seeded at the best initial balanced, distortion, gain and ripple/depth scores. Initial σ = 0.15 in unit coordinates. |

NSGA-III and MOEA/D share directions (objective axes plus seeded uniform-simplex
draws). Constraint violation sums positive excesses, counting each failed flag,
nonfinite constraint and missing objective vector as one. MOEA/D and CMA-ES use
`0.5 + atan(scaled - 0.5)/π` for each feasible objective and `1 + violation`
for every infeasible coordinate. CMA-ES uses weighted sums with all weights one,
except a factor of 4 for both distortion metrics, 8 for gain, or 4 for both ripple
and modulation depth in the respective specialist searches. Archive membership
never uses these preferences. With custom objectives the four weight vectors
are all ones, then multipliers of 4, 7, 10 applied to one column each in
turn, cycling back to the first column as needed.

```python
from socd.opt import Space, evaluate
from socd.opt.search import Search

space = Space(5)
search = Search(space, "nsga2", population=32, seed=229)
for _ in range(5):
    x = search.ask()
    search.tell(x, evaluate(space, x))
print(len(search.front.points), search.front.hypervolume)
```

Use `corners=True` when constructing `Search` for evaluations with multiple
plants. `search.front.points` are replayable coordinates; `front.values` are
normalized, minimized objectives. Every feasible non-dominated objective vector
seen so far survives, even if the algorithm discarded it. Exact duplicate vectors
count once.

### Reading the results

- `summary.csv` describes the latest invocation. Per-run folders retain config,
  numbered NumPy batches (including failures), `history.csv` with cumulative
  counts, timing and hypervolume, and `pareto.csv` with unscaled objective
  columns followed by `x0`, `x1`, … . Search time includes ask, evaluate, tell
  and archive maintenance, not warm-up, reporting, checkpoint I/O or rechecks.
  Resumed jobs skip warm-up, so new batches can include cold-start overhead.
- `--resume` regenerates proposals from the seed and replays saved evaluations.
  Use the same locked environment, code, options and hardware. A changed
  configuration, reduced budget or differing proposal stops replay. Use a
  new directory after changing the model or evaluator.
- Hypervolume is higher for a better or broader front. Each minimized objective
  uses fixed linear scales (zero → reference): THD −130 → −60 dB, IMD −135 →
  −60 dB, negative gain −60 → −15 dB, ripple 0 → 20 dB, negative stable depth
  −1 → −0.7, and, with corners, idle spread 0 → 200 kHz. Designs outside the
  reference point contribute zero volume but remain eligible for the archive.
  This is not a percentage or a universal ranking; compare like problems only.
- `--verify N` spends a **separate** adaptive budget on up to N members of each
  final front at ≥1,500 base harmonics and a CUDA workspace budget of at least
  1,024 MiB (versus 512 MiB for screening). First take the largest individual volume,
  then repeatedly maximize distance to the nearest already selected point.
  `adaptive_hv` covers only the rechecked, feasible subset, **not** the full front.
  Recheck batches are saved as `adaptive-<generations>-<N>.npz`. They still use
  estimated distortion. Confirm promising tradeoffs by switching simulation.

### Global search, local refinement and order

```bash
uv run --locked --extra opt python -m socd.opt.benchmark study \
  --orders 3 5 --architecture v-r-r --architecture v-rc-rc \
  --architecture v-r-r+i-r-r --architecture v-r-r+u-r-r \
  --architecture v-r-r+i-r-r+u-r-r --architecture viu-r-r \
  --architecture v-r-r+v-c-c --architecture v-rcccr-rcccr \
  --methods moead cmaes --seeds 229 \
  --population 64 --generations 6 --refine 3 --radius 0.04 \
  --corner '{"load_ohm":3}' --corner '{"load_ohm":6}' --verify 4 --switching 1
```

With `--refine N`, the global search evaluates **nominal only**. Each run then
chooses up to N distinct parents from its feasible front and behavioral
elites using the same volume and distance rule as verification. Around each
parent it samples one new scrambled Sobol population in the intersection
of the unit cube and ±`--radius` per coordinate. The first row is the parent.
All local rows face **all** plants; the parent gets no free pass. An empty
global archive skips refinement. Adaptive and switching checks now draw
from the local front. Without `--refine`, the global search still sees all
plants and there is no local stage.

The example budgets 384 nominal screens plus up to 192 local screens per
run, each local screen costing three plant evaluations. The `local_*` summary
columns account for the second budget. `local-<generations>-<parent>.npz`
checkpoints replay under the same configuration. Use a new directory for
changes to the refinement settings or corners.

The CLI merges runs **within the invocation** by stage. See
`global-archive.csv`, `local-archive.csv` and `adaptive-archive.csv` for
nonempty stages. Each holds the per-structure fronts plus one feasible elite
per behavioral cell, even when dominated. Read `coordinates` as JSON and
reconstruct with `Space(order, feedback)` for the two baseline families or
`Architecture(feedback)` otherwise.

- `pareto=True` means nondominated across structures with **total realized
  order minimized as an extra objective**. A higher order must buy something
  to beat a simpler design. Order includes both LC states, counts shared
  states once and retains hidden or cancelled states. It is constant within
  a run, so it does not dilute selection or enter the per-run hypervolume.
  Order is not a component count or a measure of implementation cost.
- A nonempty `cell` identifies an elite. Cells are specific to the order and
  feedback structure; the JSON fields are the 25 kHz nominal idle bin, 0.02
  stable modulation bin (both zero-based), and stable-competitor flag. Highest
  individual volume wins, with smaller summed scaled objectives breaking ties.
  Occupying a cell is not a performance requirement.
- Stages use separate archives. Even adaptive scores are estimated distortion,
  not switching measurements. The switching CSV remains a separate check.

In a single-seed CUDA run of the example, 2,612 of 7,680 nominal screens
passed. The local stage passed 1,544 of 3,200 candidates on all three plants.
58 of 68 adaptive rechecks passed, and 17 of 17 selected switching checks
stayed on target by the criteria below. The adaptive archive retained 55
designs from nine structures, 45 on the order-aware front. The shared-state
`viu-r-r` structure had no nominal passes here. That is not an infeasibility
proof: even the free order-10 voltage structure had only two nominal passes
and one method found neither. Do not infer a performance limit or a winning
architecture from this small run.

### Corner search and switching checks

```bash
uv run --locked --extra opt python -m socd.opt.benchmark robust \
  --methods moead cmaes --orders 10 --seeds 231 --generations 20 \
  --corner '{"load_ohm":2,"inductance_h":27e-6,"capacitance_f":646e-9,"delay_s":142.5e-9}' \
  --corner '{"load_ohm":2,"inductance_h":33e-6,"capacitance_f":714e-9,"delay_s":157.5e-9}' \
  --corner '{"load_ohm":8,"inductance_h":27e-6,"capacitance_f":646e-9,"delay_s":142.5e-9}' \
  --corner '{"load_ohm":8,"inductance_h":33e-6,"capacitance_f":714e-9,"delay_s":157.5e-9}' \
  --verify 6 --switching 1
```

Each `--corner` adds **one** plant to the nominal plant, not a Cartesian product.
Unspecified fields take nominal values. The optimizer sees the worst value of
each objective and constraint over all plants, plus the idle-frequency spread.
Each candidate therefore costs five plant evaluations in this example. Do not
compare the six-objective hypervolume to a five-objective nominal run.

`--switching N` checks up to N adaptive passes per run, in descending individual
hypervolume. It does not affect selection. Use `--resume` to add these checks
to a completed search with the same corners and verification budget. Each
`switching-<generations>-<verify>-<N>.csv` row identifies a zero-based candidate
in the adaptive NPZ `points` array and a plant in `config.json` (nominal first).
A completed CSV is reused on replay.

- `Space.amplifier(point, plant)` realizes the same feedback with direct
  comparator injection and bridge measurement. `socd.opt.verify.switching`
  scales the drive for each tone using the averaged response, then repeats
  the screen's six tests by CPU switching simulation (1 ms ramp, 1 ms settle,
  16 common periods, 22 kHz bandwidth). The CSV records the worst THD and
  IMD per plant. These are intrinsic bridge metrics, not loudspeaker THD.
- `on_target` counts designs with usable spectra at **every** plant. Reject
  carrier errors above 1%, mean rates at or below half idle, or edge gaps
  of five idle periods or longer. These checks catch obvious mode excursions,
  not every loss of lock. Off-target or unresolved rows get no distortion score.
- Separately, test startup from rest for 3 ms, then test each ±2 input pulse
  (0.5–1 ms) from the intended idle orbit. A timeout means four matching cycles
  were not confirmed by 3 ms. Neither timeout nor a competing mode vetoes an
  otherwise good feedback design. No overload protection is modeled.

### Pilot results

```bash
uv run --locked --extra opt --extra cuda python -m socd.opt.benchmark pilot \
  --orders 5 10 --feedback voltage mixed --seeds 229 230 231 \
  --population 64 --generations 10 --backend cuda --verify 6
```

Run summaries (`experiments/pilot.csv`) for 46,080 screens and 420 adaptive rechecks on an
RTX 4070 Ti. Each cell below is the median screen hypervolume across three seeds;
higher is better. V = voltage feedback, M = mixed. Wins count the 12 individual
order/family/seed comparisons, **not** the four medians.

| Method | V5 | M5 | V10 | M10 | Wins | Adaptive passes | Adaptive wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sobol | .240 | .229 | .227 | .156 | 0 | 58/65 | 0 |
| NSGA-II | **.396** | .360 | .352 | .326 | 2 | 66/72 | 3 |
| NSGA-III | .352 | .326 | .452 | .343 | 1 | 64/71 | 1 |
| MOEA/D | .345 | .353 | **.738** | **.462** | 6 | 71/72 | 5 |
| GDE3 | .321 | .286 | .243 | .319 | 0 | 61/68 | 0 |
| CMA-ES | .387 | **.393** | .455 | .192 | 3 | 69/72 | 3 |

MOEA/D led at order 10, but its mixed order-10 scores varied from .095 to
.680. CMA-ES had the highest median across all 12 runs (.391 vs .380 for
MOEA/D). These are short searches; keep both in the next comparison. Neither
this sample nor the hypervolume reference establishes an optimal algorithm.

One voltage-feedback order-10 MOEA/D candidate (seed 231, first adaptive
shortlist member) is worth reproducing separately:

```python
from dataclasses import replace
from socd.opt import DEFAULT_OPTIONS, Space, evaluate

from experiments.pilot import PILOT

check = evaluate(Space(10), [PILOT], mode="adaptive", options=replace(DEFAULT_OPTIONS, harmonics=2000))
print(check.feasible, check.objectives)
```

At 4 Ω it idles at 517.47 kHz, with a 62.89 dB normal-operation gain floor,
1.97 dB ripple and a maximum sampled radius of 0.9595. It also has a stable
16.52 kHz competitor. Its estimates (−142.65 dB THD / −158.41 dB IMD) are
optimistic. A separate switching check used direct comparator injection, bridge
measurement, drive scaled by the averaged response, the same stimuli as the
screen, 1 ms ramp and settling, and 16 coherent cycles. Worst THD / IMD was
−135.56 / −137.14 dB at 4 Ω, but −111.33 / −131.18 dB at 8 Ω. These are
idealized simulations, not predictions of hardware noise or clipping recovery.

### Order-10 robustness study

The pilot feedback is the LC filter times these unity-DC sections and the
150 ns delay. Frequencies are natural frequencies in kHz, not the imaginary
parts of the roots. A biquad's numerator is `1 + s/(ωz Qz) + (s/ωz)²`,
with the corresponding pole terms in the denominator.

| Pole | Pole Q | Zero | Zero Q |
| ---: | ---: | ---: | ---: |
| 376.78 | — | 115.70 | — |
| 19.39 | 5.67 | 33.60 | 5.15 |
| 16.30 | 4.59 | 30.64 | 3.11 |
| 21.90 | 1.88 | 40.15 | 3.52 |
| 1023.74 | — | 948.90 | — |

The three biquads concentrate feedback near the top of the audio band.
At 4 Ω the feedback magnitude peaks 20.44 dB above DC near 16.71 kHz.
Direct comparator injection therefore produces a **non-flat** input-to-bridge
response (gain 0.095 there). The tone calibration above permits equal-output
comparisons; a practical amplifier still needs an input network.

At idle the solver found stable cycles at 517.47 and 16.52 kHz (radii 0.9595
and 0.4781). Starting from rest with either bridge polarity reached 517.47 kHz.
After either overload polarity, a full 3 ms trace ended at **16.52 kHz**.
This diagnosis uses the full trace, not just a recovery timeout.

```bash
uv run --locked python -m experiments.pilot > vertices.csv
```

This repeats the adaptive and switching checks at nominal and at every
combination of 2/4/8 Ω, L ±10%, C ±5%, delay ±5% (24 vertices). Two vertices
exceeded the 600 kHz idle ceiling, both at 2 Ω, 646 nF and 142.5 ns. Moving
only the lead pole from 376.78 to 360.58 kHz (coordinate 0 minus .04) fixed
both. These are deterministic stress cases, not a yield estimate.

The five-plant benchmark command above (CUDA, seed 231) passed 5 of 6 adaptive
rechecks for each method. The top rechecked MOEA/D and CMA-ES designs had
45.33 and 42.03 dB minimum gain, respectively; worst simulated THD was −97.72
and −96.04 dB. These are single-seed results, not a method ranking.

Next, a local search started from the trim. Use `trim + .04 * (2 *
Space(10).sobol(8, 231) - 1)` as in `pilot.py`. Screen with 1,000 harmonics
at nominal and vertices 0, 1, 7, 16, 19 and 23 (zero-based `itertools.product`
order as above, delay varying fastest). Of 256 points, 146 passed and 142
kept at least 55 dB minimum gain. Of the six best by worst estimated THD,
three survived adaptive verification at 1,500 harmonics on the full grid.
This grid was used for selection, so it is not an independent validation set.

Detailed results (`experiments/vertices.csv`). Worst values across the 24 vertices, excluding
nominal. THD and IMD are from switching simulation, not the search estimates.
Gain is the minimum over the normal operating range. Each column can have a
different limiting vertex.

| Design | Passes | Idle kHz | Gain dB | THD dB | IMD dB | Max radius |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 22/24 | 463–605 | 56.67 | −109.19 | −122.84 | .9820 |
| Trim | 24/24 | 450–593 | 56.44 | −108.61 | −123.06 | .9816 |
| Local 186 | 24/24 | 436–580 | 58.03 | −110.44 | −119.09 | .9697 |
| Local 231 | 24/24 | 455–598 | 57.81 | −110.30 | −117.18 | .9618 |
| Local 17 | 24/24 | 451–597 | 58.42 | −110.07 | −126.17 | .9602 |

Local 17 trades about 0.36 dB of THD for 7.1 dB of IMD versus 186. Its
worst THD is only 0.07 dB below the −110 dB goal, and worst radius exceeds
the .95 aspiration (the hard limit is 1). Doubling the measurement to 32
cycles reproduced its limiting THD and IMD within 0.001 dB. All five designs
started correctly at all vertices, but none returned to the target in the
2 ms after either overload. This test varies the plant, not the controller
components. It does not establish performance between vertices or on hardware.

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

Single nonintegrating voltage paths keep their factored roots during screening.
Integrating, parallel and shared-state paths use the physical state equations, checked
against their factored response at 12 frequencies; unresolved rows fail
`unresolved_realization` rather than stopping the population. Switching
verification checks the generalized realization again at 128 frequencies.
These checks cannot rule out every ill-conditioned design.

```python
from socd.opt import Architecture, evaluate

space = Architecture("v-r-r+i-r-r")
points = space.sobol(7, seed=229)
print(space.order, space.dimension, evaluate(space, points).feasible.sum())
```

### Error integrators

`i` in the **sensor** field means inductor current. In the **pole** field
it means an ideal integrator. Use `l` for a leaky pole. For example:

```bash
uv run --locked --extra opt python -m socd.opt.benchmark driven \
  --architecture v-ir-rr --architecture v-lr-rr --architecture v-iir-rrr \
  --architecture v-r-r+v-i-0 --methods moead --population 64 --generations 5 \
  --seeds 229 --refine 2 --verify 4 --switching 1 \
  --corner '{"load_ohm":3}' --corner '{"load_ohm":6}'
```

Each block containing `i` or `l` takes the **error** at its first sensor:
`v_C − r`, `u − r`, or `i_L − r/(4 Ω)`. The current scale stays fixed across
load corners. Other sensors in the block remain feedback taps. The reference
passes through the same states and zeros, including direct feedthrough.
If the first block is nonintegrating, the comparator also subtracts `r` as
in the baseline. Thus `v-r-r+v-i-0` adds a slow voltage-error correction to
a conventional comparator-driven loop. This is a test input network, not
an optimized audio response.

```python
from socd.opt import Architecture, evaluate

space = Architecture("v-ir-rr")
point = [.73926814, .40395066, .56412666]  # real pole, two zeros
assert evaluate(space, [point]).feasible.item()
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

In a single-seed CUDA run of the example, 109/320 single-integrator,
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
  real poles; each group is sorted by increasing magnitude. Each second-order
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
from socd.opt import Requirements, Space, evaluate

space = Space(5)
limits = Requirements(max_spectral_radius=.98, switching_frequency_range_hz=(120e3, 700e3))
result = evaluate(space, space.sobol(5, seed=229), requirements=limits)
print(result.feasible.sum())
```

The CLI accepts the same overrides as JSON:

```bash
uv run --locked python -m socd.opt --orders 5 --requirements '{"max_spectral_radius":0.98,"stability_duty_range":[0.1,0.9]}'
```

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
(`False` for flags). Without custom objectives, minimize these columns:

- Worst estimated bridge THD at 1 and 6 kHz, peak modulations 0.25 and 0.5;
  harmonics up to fifth within 22 kHz.
- Worst estimated bridge IMD at 19 + 20 kHz, 0.15 and 0.20 peak **per tone**;
  products through third order within 22 kHz.
- Negative minimum audio loop gain and DC gain ripple over the required
  **stability** interval (normally 10–90%), both in dB. The full-range values
  remain in `min_full_audio_gain_db` and `full_gain_ripple_db`. The audio band
  must remain below half the switching rate throughout characterization.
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
[estimates](distortion.md), not measured hardware performance.

## Rechecks and corners

```python
from dataclasses import replace
from socd.opt import DEFAULT_OPTIONS, Plant, Space, evaluate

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
PYTHONPATH=tests uv run --locked --extra plot python -m experiments.compare
```

- Feedback magnitude and phase (`experiments/plots/feedback.png`) shows all passing designs.
  Magnitudes are relative to each design's 20 Hz value. Phase includes delay.
- Loop gain (`experiments/plots/loop-gain.png`) highlights the best **minimum** loop gain
  per family, not the lowest distortion. The lower plot takes the minimum over
  20 Hz–20 kHz at each duty. Both winners and five references are rechecked
  adaptively with 1,500 base harmonics and 2,048 audio frequencies.
- Screen results by order (`experiments/plots/by-order.png`) includes the higher-resolution retries.

The estimated loop magnitude is `abs(loop.response(f)) * dc_gain`, without
aliasing correction. The [references](putzeys-validation.md) retain their
own plants and delays. They are model comparisons, not hardware measurements
or entries subject to the same design constraints.
