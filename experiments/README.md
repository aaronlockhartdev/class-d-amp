# Feedback search experiments

The simulator evaluates a model. The [optimizer](../docs/optimization.md#python-experiments)
searches the supplied space. An experiment chooses the space, plant, test
conditions, objectives, constraints, algorithms and budget. See `study()` in
[convergence.py](convergence.py) for a complete problem definition.

**Version note.** The archived convergence, ranking and ablation studies
used the historical static estimate. Use checkout `06e4e7d` for those
protocols and checkpoints. Current runs use the [third-order estimate](#third-order-correction-and-fresh-searches)
and a single frequency-dependent switching protocol. Don't mix score versions.

New conventional studies use voltage-error injection. The archived pilot,
convergence, slew and representation scripts explicitly retain their original
reference routes so their switching and clipping results can be reproduced.

## Circuit data and reproductions

Run these modules from the repository root. They use the shared models in
[reference_loops.py](reference_loops.py), which the regression tests import too.

- `uv run --locked python -m experiments.fit_loops` fits the [digitized curves](data/).
  See [reference validation](../docs/putzeys-validation.md) for provenance.
- `uv run --locked --extra plot python -m experiments.compare` regenerates
  copies of [the figures](plots/) under `runs/experiments/compare` for the [feedback comparison](../docs/search-results.md).
- `experiments.explore_recovery` and `experiments.explore_tracking` reproduce
  the [recovery experiments](../docs/recovery-study.md).

The research runners below have their own checkpoint formats. Use a dedicated
output directory rather than mixing them with `socd opt` studies.
Use `--out runs/experiments/<name>` for new outputs. Existing study folders
passed to analysis scripts are inputs. For checkpointed searches use
`--resume` with the original settings. Single-file exports such as
`pilot_modes` and `clip_release` require `--force` to replace results.
To vary a controller, budget or load interactively, start with the
[marimo workbench](../docs/cli.md#interactive-experiments).

## How much does the search representation matter?

[representations.py](representations.py) varies the search space, keeping the
[problem](convergence.py) fixed. Each cell gets **512 screen evaluations**
(NSGA-II, 32 × 16), seeds 941–945, with up to eight candidates spread over
its estimated Pareto front. Each candidate gets an adaptive recheck at 1,500
harmonics. Every survivor gets all six switching tests. These are equal
**evaluation** budgets, not equal wall time: state-space controllers can cost
more per evaluation, and some searches don't find eight distinct finalists.

```sh
uv run --locked --extra opt --extra plot --extra cuda python -m experiments.representations --out runs/experiments/reps --backend cuda --plot
# Add --resume after interruption. Rebuild tables and plots from complete runs:
uv run --locked --extra opt --extra plot python -m experiments.representations --out runs/experiments/reps --report-only --plot
```

The [135 search summaries](data/representations.csv) include empty runs.
The [535 shortlisted designs](data/representation-finalists.csv.gz) include
coordinates, adaptive results and switching outcomes. Of 69,120 evaluations,
30,094 passed screening. Seven shortlisted designs failed adaptive checks;
527 of 528 switching tests passed the carrier and rate checks. `status=ok`
does **not** mean the distortion targets were met or the design recovered
from clipping.

The table reports **median verified hypervolume / seeds meeting both distortion
targets out of five**. Each front uses switching THD and IMD, not their
estimates, and the adaptive minimum audio loop gain over 10–90% duty.
The score is `max(THD_dB + 110, IMD_dB + 115)`; zero or less meets both
targets. Scale distortion from −40 to +50 dB and gain from 65 to 15 dB.
An empty front contributes zero; a design beating the normalization bounds
can contribute more than one. The plant is 30 µH, 680 nF, 4 Ω, 150 ns.
Order includes both LC states except in the last row.

| Representation | Order 3 | Order 6 | Order 10 |
|---|---:|---:|---:|
| Paired poles and zeros (`Space`) | .130 / 0 | .356 / 2 | .469 / 5 |
| Independent roots, log frequency | .130 / 0 | .541 / 5 | .000 / 0 |
| Same bounds and initial draws, linear frequency | .130 / 0 | .124 / 0 | .089 / 0 |
| Independent, all frequencies 1 kHz–4 MHz | .130 / 0 | .298 / 2 | .000 / 1 |
| Last real pole at zero | .000 / 0 | .677 / 4 | .174 / 1 |
| Last real pole at 1 Hz–1 kHz | .000 / 0 | .708 / 4 | .000 / 0 |
| Separate inductor-current path | .130 / 0 | .640 / 5 | .259 / 1 |
| Current taps and coupled controller states | .131 / 0 | .101 / 1 | .000 / 0 |
| **Mathematical benchmark: no fixed LC** | .268 / 2 | .273 / 0 | .021 / 0 |

![Verified hypervolume by seed and order](plots/representations.png)

Only the log/linear pair isolates a coordinate mapping. Other rows vary
bounds, allowed dynamics or dimension too. The integrators use error feedback;
at order 3 they replace the only lead pole. The separate current path uses
one real pole and zero taken from the voltage controller, or a static weight
at order 3. The coupled model injects current into the controller states and
links the first and last states. The mathematical benchmark frees the LC pole
pair, retaining relative degree two and the delay. It tests a class of complete
feedback functions, not an amplifier with a buildable output filter.

![Switching distortion against loop gain on the fixed LC plant](plots/fronts.png)

**Repeatability and upside differed.** At order 6, leaky and ideal integrators
led by median volume, while independent log frequencies and a separate current
path met the distortion targets in all five searches. At order 10, paired roots
met them in all five. Broad bounds produced valid switching results in only
two searches, but seed 943 supplied the entire pooled order-10 front. That
makes broad exploration worth preserving alongside a constrained search, not
a reliable replacement for it.

For example, order 10 / `broad` / seed 943 / candidate 3 gave −146.58 dB THD,
−150.97 dB IMD and 86.21 dB minimum loop gain. The worst values held within
0.001 dB at 16 and 32 periods and with matrix propagation at 16 periods.
A 3,000-harmonic recheck (161 initial duty points, 192 waveform points,
4,096 audio samples) found 349 stable samples over 10–90% duty, maximum
radius 0.910. It also found a stable 16.4 kHz mode alongside the intended
473.5 kHz mode. Both overload polarities led to that slower mode. The test
reference response varied by about 15 dB across the audio band; these
measurements match output amplitudes separately, not a flat input response.

Of 479 valid fixed-LC finalists, 87 met both targets. All 87 started correctly,
but **none recovered from either clip polarity within the test window**.
Recovery was recorded, not optimized. These are ideal switching simulations
at one load, not hardware predictions, a robustness study or performance limits.

## Performance versus total order, 3–12

**Order 5 was the first to meet both distortion targets, and did so in all
five seeds.** At the same budget, higher order sometimes bought much more
performance, but the improvement wasn't monotonic. Order 10 produced the
best individual result and order 11 the best median score. All four designs
on the pooled distortion/gain front came from **one** order-10 run (broad
bounds, seed 943). That run is not representative of order 10.

[frontier.py](frontier.py) repeats the protocol above on the fixed LC plant.
For each order and seed, pool six searches: constrained, independent log,
broad, ideal, leaky and separate current. That's 3,072 evaluations per seed,
not a six-way split of 512. The study reuses the 90 matching searches from
orders 3, 6 and 10. For odd orders above three, the integrator and separate
current families replace one complex pair with two real sections to keep a
lead section at the same total order. These are different searches, not a
nested sequence of controller classes.

[300 searches](data/frontier-searches.csv) → 153,600 evaluations → 63,872
screen passes → [1,035 shortlisted designs](data/frontier.csv.gz) → 1,018
adaptive passes → 1,010 valid switching measurements. Fifty searches contributed
no verified point. Every order/seed combination had at least one valid design.

For each seed, take the lowest measured worst-case excess across its six
searches. Negative means both targets were exceeded. The last two columns
belong to the **same design** as the best excess, not separate maxima.

| Order | Seeds meeting both | Median excess (dB) | Best excess (dB) | Best family / seed / index | Gain floor (dB) | Stable depth |
|---:|---:|---:|---:|---|---:|---:|
| 3 | 0/5 | +16.59 | +16.53 | current / 945 / 0 | 31.75 | 90.0% |
| 4 | 0/5 | +10.51 | +10.46 | leaky / 944 / 0 | 36.19 | 90.0% |
| 5 | 5/5 | −16.33 | −19.26 | independent / 943 / 0 | 57.30 | 83.4% |
| 6 | 5/5 | −16.50 | −22.24 | leaky / 944 / 2 | 61.78 | 81.6% |
| 7 | 5/5 | −14.83 | −17.60 | constrained / 942 / 0 | 54.58 | 90.0% |
| 8 | 5/5 | −9.51 | −34.66 | leaky / 945 / 1 | 80.73 | 83.3% |
| 9 | 5/5 | −20.80 | −27.79 | constrained / 944 / 1 | 64.14 | 80.8% |
| 10 | 5/5 | −6.81 | −35.97 | broad / 943 / 3 | 86.21 | 81.8% |
| 11 | 4/5 | −24.85 | −31.40 | ideal / 941 / 4 | 67.20 | 86.7% |
| 12 | 5/5 | −11.70 | −15.66 | constrained / 943 / 0 | 55.17 | 85.0% |

![Seed medians and individual seed results](plots/frontier.png)

The figure takes each metric's best separately. Dashed lines are [reference
reconstructions](data/frontier-references.csv) with their own filters, delays
and idle frequencies, using the same six stimuli and gain convention. They
are not bench measurements. Rechecking the ten table leaders with 3,000
harmonics, 161 initial duty samples over 10–90%, 192 waveform points, 4,096
audio samples and 16 periods per stimulus changed THD and IMD by less than
0.001 dB and gain floors by less than 0.003 dB. The measurements normalize
output amplitudes per tone, so they do not establish a flat audio response.

![Per-order fronts, stability and pole-zero locations](plots/frontier-details.png)

Stable depth is sampled outward from idle, capped at 90% by the tested duty
range. Radius is the worst over 10–90% duty. Each complex pair appears once
in the right panel. A complex pole pair with natural frequency 15–25 kHz
appeared in 38 of the 39 order-5-to-12 front members, compared with 174 of
418 designs at those orders that missed the distortion targets. This is a
pattern in these shortlisted designs, not a requirement for good performance.

**Recovery was the common failure.** All 285 designs meeting both targets
started in the intended mode; none returned to it within 2 ms of release
from either polarity of overload. We detected a stable competitor in 278 of
those designs. A timeout alone doesn't identify the final mode. Only six
also reached ≥55 dB gain, ≤0.95 normal radius and ≥88% stable depth. The
lowest order was six: `ideal` / 945 / 0 gave −124.44 dB THD, −128.63 dB IMD,
59.84 dB gain, radius 0.864 and 88.7% depth. This is a useful starting point
for load and component sweeps, not a protected amplifier.

The absolute error of the estimated excess had median 0.0023 dB and 95th
percentile 0.039 dB. One order-7 broad design was off by **92 dB** (estimated
+138.94 vs simulated +46.87); it missed the targets by either measure. Its
simulated scores held at 16 and 32 periods. Don't infer a uniform error bound.

```sh
# Regenerate seeds.csv and plots from the archive without simulating.
uv run --locked --extra opt --extra plot python -m experiments.frontier --out runs/experiments/figures --archived --plot
# Repeat all searches, then use --resume only on this frontier directory.
uv run --locked --extra opt --extra plot --extra cuda python -m experiments.frontier --out runs/experiments/frontier --backend cuda --plot
```

## Do the nominal winners survive changes in load, filter and delay?

We froze the 255 frontier candidates whose nominal gain floor, THD and IMD
**each** beat all three nominal reconstructions. The reference thresholds
were 52.09 dB, −107.94 dB and −116.06 dB respectively, using unrounded
values from `data/frontier-references.csv`. These are fixed benchmarks,
not predictions of what the reference amplifiers would do at other loads.

Every stage includes the preceding conditions. We reused nominal results,
then tested 2 and 8 Ω, then all four combinations of 27/33 µH and 646/714 nF
at 2/4/8 Ω. Finally we tested all 15 load/filter combinations at both
142.5 and 157.5 ns instead of 150 ns. That's 45 discrete plants, not a proof
for the continuous tolerance box. No controller parameter was refitted.

| Cumulative conditions | Passed checks | Still beat all references | THD ≤ −110 and IMD ≤ −115 dB |
| --- | ---: | ---: | ---: |
| Nominal, 4 Ω | 255 | 255 | 239 |
| Three resistive loads | 37 | 6 | 6 |
| Add LC corners | 24 | 5 | 6 |
| Add delay corners | 9 | 1 | 1 |

We required adaptive convergence and waveform coverage at 5–95% duty,
local stability with radius ≤ 0.98 at 10–90%, idle at 400–600 kHz, and
valid switching measurements for all six stimuli. We took the worst value
of each metric independently. A failed or inconclusive check stops a design
from advancing. It doesn't necessarily mean the design was unstable.
At 2 Ω, 146 designs exceeded 600 kHz, 101 with no other constraint failure.
At 8 Ω, 70 showed local instability. The nominal distortion leader
(`10/broad/943/3`) reached radius 1.74 at 8 Ω despite idling at 434 kHz.

**`11/ideal/941/4`** kept a 61.21 dB gain floor, −116.83 dB worst THD,
−126.85 dB worst IMD and a maximum radius of 0.955. The worst distortion
occurred at 2 Ω, 27 µH, 646 nF and 157.5 ns. The lowest gain occurred at
8 Ω with the same filter and delay. Rechecking that distortion corner at
3,000 harmonics and 16 periods changed both scores by less than 0.001 dB.

**`8/ideal/945/1`** is worth retaining separately. The original scan missed
a mode at one corner (8 Ω, 33 µH, 714 nF, 157.5 ns). A 3,000-harmonic
recheck with 91 seed duties and 192 waveform samples resolved it as stable
in normal operation. Including that check gives a 56.87 dB floor and
worst THD/IMD of −111.49/−116.03 dB. It meets the distortion targets but
misses the best reference IMD by 0.03 dB. This follow-up is not counted
in the table; it is reproduced in `tests/test_representations.py`.

All nine first-pass survivors started correctly on all 45 plants, but
none recovered from either clip polarity within the test window. For the
order-11 design, the bridge settled near 18.4 kHz instead of 512.8 kHz
after positive overload at nominal load. The distortion tests normalize
each output tone separately: even this design's averaged input-to-bridge
response rises by about 6 dB across the audio band at 2 Ω. Neither low
distortion nor high loop gain establishes a flat, protected amplifier.

```sh
# Regenerate worst-case tables from data/robustness.csv.gz (no simulation).
uv run --locked --extra opt python -m experiments.robustness --out runs/experiments/report --archived
# Recompute off-nominal checks. Add --resume to reuse matching stages.
uv run --locked --extra opt --extra cuda python -m experiments.robustness --out runs/experiments/robust --backend cuda --workers 8
```

## Retuning orders 5–8 for joint corners

Can a smaller controller beat the frozen order-11 benchmark if we optimize
for load and tolerances from the start? We ran 12 local searches around
three selected nominal finalists per order (`PARENTS` in `robust_search.py`).
The search could move each normalized coordinate by ±0.06, except the lead
pole (±0.20 to adjust idle frequency), bounded by the original search box.
Each NSGA-II run used the parent's seed and 32 candidates × 12 generations.
This is a comparison of selected neighborhoods, not a global order limit or
an equal-budget comparison against a retuned order 11.

Every candidate faced five plants: nominal and 2/8 Ω with either
(27 µH, 646 nF, 142.5 ns) or (33 µH, 714 nF, 157.5 ns). We optimized
worst-case distortion excess and minimum audio loop gain. Of 4,608
candidates, 2,874 passed the screen. We spread up to three picks per run
across the estimated front. All 31 passed adaptive and switching checks
on the five training plants. We then froze the parameters and tested the
**40 other conditions** from the previous grid. Those conditions were not
in the objective, though the earlier study had already tested some parents
there. The two rejected designs exceeded the 0.98 radius limit at 2 Ω,
646 nF and 157.5 ns (maximum 0.9813); neither reached 1.

| Total order | Passed all 45 / picked | Met both distortion targets | Best worst excess (dB) | Gain floor of that pick (dB) |
| --- | ---: | ---: | ---: | ---: |
| 5 | 7/9 | 0 | +5.02 | 53.23 |
| 6 | 9/9 | 3 | −3.24 | 58.64 |
| 7 | 6/6 | 0 | +0.43 | 53.61 |
| 8 | 7/7 | 7 | −10.38 | 68.20 |
| Frozen 11 | 1/1 | 1 | −6.83 | 61.21 |

![Worst simulated distortion versus gain after retuning](plots/robust-front.png)

All seven order-8 picks improved both search objectives over the benchmark.
Only **`8/ideal/945/2`** improved all three individual metrics: 65.16 dB
gain, −120.13 dB THD and −128.12 dB IMD, with maximum radius 0.964.
**`8/ideal/945/0`** scored better on the combined objective and radius
(0.941), but its −125.38 dB IMD trails the benchmark. Both came from
`8/ideal/945/1` in the earlier study. Candidate indices here identify
**new** designs; the `parent` column points back to the original index.
Rechecking limiting corners for the best score per order, the pooled front
and the three-metric winner at 3,000 harmonics, 161 seed duties, 192 waveform
samples, 4,096 audio frequencies and 16 periods changed distortion by
<0.001 dB and gain by <0.002 dB.

All 1,391 valid switching checks recovered from rest. **Neither clip
polarity recovered in any of them.** At nominal LC and delay, the positive
clip test on `8/ideal/945/0` ended at 14.6/15.1/15.5 kHz for 2/4/8 Ω
instead of 561/493/453 kHz. Its averaged input-to-bridge response still
varies by 6.03 dB across the audio band at 2 Ω. These are simulations of
feedback designs, not flat-response, overload-protected hardware.

```sh
# Rebuild worst.csv and the plot from robust-shortlist.csv and robust-checks.csv.gz.
uv run --locked --extra opt --extra plot python -m experiments.robust_search --out runs/experiments/retuned-report --archived --plot
# Repeat the searches and checks locally, using a fresh directory.
NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --locked --extra opt python -m experiments.robust_search --out runs/experiments/retuned --workers 12
```

## Retuning for loudspeaker loads

The resistive winner was **not** stable on the speaker grid. The frozen order-11
benchmark failed 53 of 96 local stability checks, including open circuit. Its
largest sampled spectral radius was 1.61. This is different from missing a
switching-frequency limit with an otherwise stable mode.

```sh
# Rebuild the tables from the saved default run; no simulation.
uv run --locked --extra opt python -m experiments.speakers --out runs/experiments/speaker-report --archived
# Rerun, or change --ohms to e.g. 4 8 or a single 6. Use a new directory.
NUMBA_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run --locked --extra opt python -m experiments.speakers --out runs/experiments/speakers --ohms 2 4 8 --workers 6
```

`--ohms` sets **nominal ratings**, not the minimum or maximum of an impedance
curve. See [Speaker loads](../docs/opt-api.md#speaker-loads) for the passive
model. These synthetic loads are not calibrated to a driver. The extra load
states affect stability, not controller order. The mechanical modes decay
slowly: a stable driver can give a radius near 0.99985. We require every
sampled mode of the selected orbit to be stable rather than applying the
resistive study's 0.98 cutoff. We also restrict this study to 10–90% duty and
search for the wanted mode near 500 kHz in the 60 kHz–1 MHz band. This does
not rule out lower-frequency competitors.

We started from the first pick in each of six order-6/8 neighborhoods from
`data/robust-shortlist.csv`. Each search used two six-generation NSGA-II stages
of 16 candidates, initially within ±0.06 of the parent (±0.20 for the lead
pole). The first stage optimized the same two worst-case objectives as before,
using 16 conditions: three resistors, six drivers, two RC shunts, an open
circuit, and four resistive LC/delay corners. The open circuit checks stability
and operating limits only. Every fifth extra condition challenged up to two
front members (or the least-infeasible point); the second stage added the worst
violated condition, if any, and searched a half-width neighborhood from scratch.

We checked the new finalists on 96 conditions, using 81 requested duty points,
1,000 base harmonics and switching simulation on the loaded conditions that
passed. For drivers we used 16 coherent periods because short windows picked up
low-frequency ringing, and allowed 30 ms for startup. These checks do not test
current limits, thermal safety or protection hardware.

| Search | Checked | Passed original 96 | Also met both distortion targets there | Passed all 144 |
|---|---:|---:|---:|---:|
| Initial | 10 | 1 | 0 | Not tested |
| Refit | 8 | 8 | 2 | 0 |

For the refit we promoted four combined driver and component corners and a
2 Ω RC shunt to training and repeated the search around candidate 0 from each
initial neighborhood. **The original grid is no longer a holdout.** We reserved
48 new cases (seed 1423): 12 drivers and four crossover loads per rating, each
with its own filter and delay variation. All 28 rejections on these new cases
were 2 Ω RC loads above the 600 kHz idle ceiling. None showed local instability.

The two order-8 leaky designs met both targets on the 96-condition grid:

| Refit pick | Min audio loop gain | Worst THD | Worst IMD | Max idle on new cases |
|---|---:|---:|---:|---:|
| 8-leaky-944-0 | 63.12 dB | −111.93 dB | −116.75 dB | 606.94 kHz |
| 8-leaky-944-1 | 60.40 dB | −113.12 dB | −118.24 dB | 606.24 kHz |

Each passed 142/144 conditions. Denser adaptive rechecks at the two rejected
loads (indices 108 and 110) confirmed the excess idle frequency and radii below
0.99. We did not relax the limit or feed those two cases back into training.
All 2,095 successful loaded switching checks, including the benchmark, started
correctly. Neither clipping polarity recovered by the 3 ms test deadline.

`data/speaker-shortlist.csv` and `data/speaker-checks.csv.gz` index candidates
by phase, order, family, seed and pick. Each phase renumbers its picks. The
report lists failing plant indices instead of computing a worst case from a
partial set. `safety` denotes a passed open-circuit check, not a safety claim.

## How much idle-frequency headroom do the crossover loads need?

We promoted the four 2 Ω RC cases (108–111) from the previous holdout into
training. We repeated the search from the same six initial picks, using 25
training conditions, the same 16 probes, population size, seeds, local bounds
and two-stage search as the refit above. Only the **idle** limit changed. The
mode-selection target stayed at 500 kHz; the requested duty interval stayed
at 10–90%. This is not a lower bound on switching frequency near clipping.

| Allowed idle (kHz) | Stage 1 passes / 576 | Stage 2 passes / 576 | Shortlisted |
|---|---:|---:|---:|
| 400–600 | 0 | 0 | 0 |
| 400–625 | 160 | 311 | 10 |
| 350–650 | 409 | 463 | 12 |

These are local search results, not a proof that the original limits are
infeasible. Stage 2 adapts to stage 1, so the populations can differ. To
isolate the effect of relaxing a limit without changing any controller, we
also included all eight frozen refit picks from the previous experiment.

Each pick faced the original 144 conditions plus 48 fresh conditions (seed
1424), never used to train or select. We ran the switching checks under the
widest limit, then applied all three limits to the same idle frequencies. A
missing or failed check cannot give a passing score.

| Source of picks | Pass 400–600 | Pass 400–625 | Pass 350–650 | Meet THD and IMD under widest limit |
|---|---:|---:|---:|---:|
| Frozen refit | 0/8 | 8/8 | 8/8 | 2/8 |
| Search 400–625 | 0/10 | 10/10 | 10/10 | 1/10 |
| Search 350–650 | 0/12 | 0/12 | 12/12 | 4/12 |

All 30 designs stayed above 400 kHz at idle. In every case the minimum was
at driver condition 94, and the maximum at crossover condition 110. A 610 kHz
ceiling alone admits both frozen designs meeting the −110 dB THD / −115 dB
IMD targets. A 625 kHz ceiling leaves more headroom. The wider search found
better distortion at the cost of higher idle frequency; we did not model
switching losses. Examples below use worst-case gain and distortion over all
191 loaded plants; the idle range includes open circuit.

| Phase and pick | Idle kHz | Gain floor dB | THD dB | IMD dB | Startup timeouts |
|---|---:|---:|---:|---:|---:|
| Frozen 8-leaky-944-1 | 400.7–606.2 | 59.18 | −113.12 | −118.24 | 0 |
| Ceiling 8-leaky-944-0 | 403.8–613.6 | 58.72 | −111.03 | −117.06 | 0 |
| Wide 8-ideal-945-0 | 429.5–640.8 | 61.47 | −116.23 | −119.84 | 0 |
| Wide 8-leaky-944-0 | 444.3–644.6 | 65.27 | −116.06 | −119.37 | 8 |

Pass counts cover the sampled 10–90% stability and operating checks, not
recovery. Of 5,730 loaded tests, 89 missed the startup deadline. Replaying
those starts from rest with a 15 ms deadline confirmed the intended mode
in 3.04–9.51 ms. Neither clip polarity recovered within 3 ms on any loaded
test. The stored results retain the original timeouts.

```sh
uv run --locked --extra opt python -m experiments.switching_range --out runs/experiments/range-report --archived
NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run --locked --extra opt python -m experiments.switching_range --out runs/experiments/range --ohms 2 4 8 --workers 8
```

## What does supporting 2 Ω cost?

`experiments.impedance` compares three **independent** optimizations: 4 Ω,
4 + 8 Ω, and 4 + 8 + 2 Ω. Each starts from the same six initial order-6/8
speaker picks plus the original nominal order-8 leaky 945/1 and order-10
broad 943/3 designs. These are local searches, not independent samples of all
controllers. In particular, six starting points already saw 2 Ω loads.

Each neighborhood uses the same two-stage NSGA-II search as the speaker
study: same seed and initial draws across ratings, 16 candidates × 6 generations
× 2 stages. That's 1,536 candidates per rating set, not equal wall time. The
objectives are worst distortion relative to the THD/IMD targets and minimum
loop gain. We use 400–650 kHz idle, target 500 kHz, 10–90% duty and the same
30 µH ±10%, 680 nF ±5% and 150 ns ±5% corners in all three searches.

Each rating adds 11 training conditions, five challenge cases, the six
remaining resistive component vertices and 16 new held-out loads (seed 1425).
The load impedance scales with the rating: the electrical and mechanical
corner frequencies and component perturbations stay fixed. We never redraw
4 or 8 Ω cases when adding 2 Ω. All searches include the same open-circuit
check. We freeze up to two front members per neighborhood, then evaluate each
on **all 115 conditions**, including out-of-spec loads. The cross-check table
reports a worst case only if every condition in that column passed. As in the
previous study, startup and clipping recovery are separate diagnostics.

| Optimized for | Screens passed | Finalists passing 4 Ω | 4 + 8 Ω | All three | Best worst THD on own set | Same design, nominal 4 Ω |
|---|---:|---:|---:|---:|---:|---:|
| 4 Ω | 1,149 | 14/14 | 14/14 | 0/14 | −129.15 dB | −131.54 dB |
| 4 + 8 Ω | 1,122 | 12/13 | 12/13 | 1/13 | −126.31 dB | −129.19 dB |
| 4 + 8 + 2 Ω | 781 | 13/13 | 13/13 | 9/13 | −115.44 dB | −123.34 dB |

![Worst and nominal THD of the same picks by starting design](plots/impedance.png)

All three THD leaders came from order 10, broad 943. The 4 Ω leader still
achieved −129.15 dB across 4 + 8 Ω: the 2.84 dB difference between the first
two searches is not an inherent cost of 8 Ω. Adding 2 Ω worsened best worst-case
THD by 10.87 dB relative to the 4 + 8 Ω search. The median loss across the five
starting designs with passing finalists in both searches was 6.37 dB (range
2.48–16.00 dB). That excludes failures, hence the separate qualification counts.
The all-rating leader already had −116.46 dB worst THD on 4 + 8 Ω alone. Only
1.03 dB of the 10.87 dB difference came from adding test conditions to that
same design. Most came from selecting different controller parameters.

These are finite-search comparisons, not bounds. One 4 + 8 Ω pick passed the
full grid at −117.16 dB THD, better than the dedicated search, but its worst
IMD was −116.15 dB versus −121.82 dB for the all-rating leader. Its two most
demanding 2 Ω crossover checks did not meet the tighter adaptive convergence
criterion, so the unexpected result merits further validation. The all-rating
leader met both distortion targets and had 61.56 dB minimum gain. All four
rejected all-rating finalists failed only at held-out 2 Ω crossover loads:
two frequency-ceiling violations and three unstable checks, one design with
both. A denser adaptive check confirmed all five failed conditions. Rechecking
the three leaders at 16 periods reproduced nominal and worst THD within 0.01 dB.
None of the 4,241 successful loaded switching measurements recovered from either
clip polarity. These are synthetic impedances and idealized simulation results.

```sh
uv run --locked --extra opt --extra plot python -m experiments.impedance --out runs/experiments/impedance-report --archived --plot
NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run --locked --extra opt python -m experiments.impedance --out runs/experiments/impedance --workers 8
```

## Global 4–8 Ω pilot and the cost of switching verification

`global_pilot` runs 72 searches from scratch: orders 6/8/10, six fixed-LC
families, seeds 951/952, NSGA-II and MOEA/D. Each gets 64 × 8 evaluations on
nine plants at 400–650 kHz idle. The 38 two-ohm stress cases never enter
selection. On `dev` (RTX 3090, GPU 1), 14,119 of 36,864 screens passed. The
search took 32 minutes on four CUDA streams. `pilot_validation` then retested
all 170 Pareto rows on the nine plants and 100 unseen conditions, plus the
stress set. It checks 81 duties from 10–90%, 1000 harmonics, then simulates
all six tones on passing loaded conditions. The open circuit is a stability
check only. Startup and clipping are separate diagnostics.

| Order | Qualified on all 109 | Also met THD and IMD targets | Also passed 2 Ω (of qualified) |
|---|---:|---:|---:|
| 6 | 40/68 | 1 | 3 |
| 8 | 44/51 | 1 | 8 |
| 10 | 27/51 | 0 | 3 |

The two target-meeting designs were `6-broad-952-moead-0` (worst THD
−113.41 dB, IMD −118.46 dB, gain floor 59.14 dB) and `8-current-951-nsga2-1`
(−111.62 dB, −120.52 dB, 58.42 dB). Both started correctly and **neither
recovered from both clipping tests**. These are simulations, not hardware
claims. Two seeds and a small budget don't establish an order limit.
The 170 coordinate vectors and worst-case outcomes are in `data/global-pilot.csv`.

### Which conditions need switching measurements?

`pilot_fidelity` replays those loaded 4/8 Ω checks with the inexpensive slew
estimate, without using measured scores to choose loads. Among 10,064 valid
speaker pairs, absolute error in the worse of THD or IMD relative to its
target was 0.0022 dB median, 0.053 dB at p95, and 5.97 dB maximum. There
were no combined-target flips. Of 7,246 resistor/RC pairs there was one
flip. Nineteen otherwise successful checks had missing estimates. Never
substitute a passing value for an unknown estimate.

Keep the stability, convergence and frequency checks on **every** plant.
For the 115 designs passing those checks, replaying switching only at nominal,
all missing estimates and the worst predicted loads for THD and IMD separately
gave the following results against 115 × 108 = 12,420 loaded conditions:

| Loads per metric | Checks after deduplication | Missed off-target designs | Largest understatement of worst score |
|---:|---:|---:|---:|
| 1 | 310 | 0/4 | 0.089 dB |
| 2 | 465 | 0/4 | 0.089 dB |
| 4 | 761 | 0/4 | 0.057 dB |

This is retrospective, not a guarantee. Confirm the final shortlist on all
loads; don't infer startup, clipping recovery or tracking from distortion.
The replay does not change the full validation policy.

On 238 speaker cases (192 random plus 48 lowest THDs, deduplicated), eight
THD periods and four IMD periods cost 0.71 s together versus 1.57 s for
16 of each, excluding idle selection and recovery. Maximum differences from
16 periods were 0.1753 dB and 0.000029 dB respectively. Four THD periods
missed by up to 14.7 dB. Keep long windows for final verification. Timings
are per worker under contention, not throughput. A separate 280-check replay
on the 32-thread EPYC measured 10.46/13.24/16.00 checks/s at 14/20/28
processes. Validation now defaults to usable CPUs minus four, capped at 28.

```sh
# Select the intended physical GPU by UUID on shared hosts.
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked --extra opt --extra cuda python -m experiments.global_pilot --out runs/experiments/global --backend cuda
uv run --locked --extra opt --extra cuda python -m experiments.pilot_validation runs/experiments/global --backend cuda
uv run --locked --extra opt --extra cuda python -m experiments.pilot_fidelity runs/experiments/global --backend cuda
# Re-read the paired CSVs without simulating:
uv run --locked --extra opt python -m experiments.pilot_fidelity runs/experiments/global --report-only
```

### Run the pilot as a pipeline

```sh
# Set CUDA_VISIBLE_DEVICES to one free GPU UUID. Omit --gpu-streams for CPU only.
uv run --locked --extra opt --extra cuda python -m experiments.pilot_execution --out runs/experiments/pipeline \
  --gpu-streams 4 --cpu-workers 28 --analysis-processes
```

This runs the same 72 searches, grouped by order and family. As each group
finishes, the scheduler interleaves its scans with other searches. Each scan
reuses its 81-duty characterization to estimate distortion, rather than
running the separate coarse replay above. Up to 28 calls run at once **in
total**, including the four host workers feeding the GPU. The CLI limits
Numba and BLAS to one thread per worker. Free slots go to CPU switching jobs
without waiting for the preceding plant's slowest measurement.

`execution/summary.csv` distinguishes three outcomes:

- `rejected`: an in-spec analytical or switching check failed.
- `sampled`: the reported THD/IMD maxima cover only the sampled loads. The
  sample includes nominal, the worst `--loads` conditions per metric (default
  two), and every missing estimate. A measured miss rules out a target hit.
- `verified`: all 108 in-spec loaded measurements passed tracking and the
  open-circuit check passed. Check `excess_db <= 0` separately for distortion.
  Startup, both clip tests and 2 Ω stress results are diagnostics, not gates.

By default, only sample hits advance to all remaining loads, including stress.
Use `--exhaustive` from the start to confirm every sample pass. Neither option
simulates designs already rejected in-spec. The original `pilot_validation`
command remains available for per-condition data even on rejected designs.

Re-run with `--resume` and the same verification policy to reuse generations,
scans, sample and confirmation CSVs. Don't run two writers on one directory.
`execution/timing.json` records wall time, task counts and overlapping stages
for the invocation. Compare design IDs and coordinates with `data/global-pilot.csv`
before comparing outcomes. Only compare fully measured scores as worst cases.

On the EPYC 7F52 and RTX 3090, the four-thread pipeline with 28 total workers
finished in 2,473 s versus 1,911 s for search plus 2,208 s for the original
exhaustive validation. This compares two **different verification policies**.
The pipeline repeated all 170 coordinates, rejected the same 59 designs,
sampled 109 and fully verified both target hits. Sampled scores understated
the worst measured excess by at most 0.089 dB. The 81-duty scan selected
455 switching checks (not 465 as in the coarse replay); confirmation added
249. Only 1.8 s of scheduler waiting had switching as the sole active stage.

### Wider fixed-LC search

```sh
# Pin one free 24 GiB GPU by UUID. Limit each of four CuPy pools to 4.5 GiB.
CUPY_GPU_MEMORY_LIMIT=4831838208 uv run --locked --extra opt --extra cuda \
  python -m experiments.pilot_execution --out runs/experiments/wide --wide \
  --gpu-streams 4 --cpu-workers 28 --analysis-processes
```

`--wide` starts with orders 6 and 8, then covers every other order from 3 to
12. It includes all eight fixed-LC families in `representations.py`; the bare
`transfer` model bypasses the load. Seeds 961–964 × NSGA-II and MOEA/D give
640 searches of 128 × 32, or 2,621,440 candidate evaluations. The pilot's
nine training conditions, 100 held-out conditions, 400–650 kHz band and 38
separate 2 Ω stress cases stay unchanged. Use a separate directory from the
pilot. Add `--resume` to the same command after interruption.

For this run, a finalist that tracks and recovers from startup and both clip
polarities on **every sampled load** advances to full confirmation even if
it misses a distortion target. Distortion hits still advance regardless of
recovery. `execution/timing.json` counts verified distortion hits (`targets`),
verified recovery passes (`recovered`) and their intersection
(`recovered_targets`). Compare `execution/summary.csv` rows marked `verified`
when choosing families for deeper searches. Recovery is a selection criterion
among Pareto finalists, not an objective in the analytical search.

### State-space search throughput

The `ideal`, `leaky` and `current` families use real state-space stability
checks. Each duty needs a periodic solution and an event-time Jacobian. The
delay transitions and comparator plane are fixed within a sweep, with separate
setup for idle and driven integrator duties. Python threads still contend for
the interpreter during these solves. `--analysis-processes` on `pilot_execution`
uses one spawned process per analysis stream instead. Each needs its own CUDA
context and memory pool; keep the default threads on memory-limited devices.

```sh
# Use a completed global pilot directory on an otherwise idle GPU.
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked --extra opt --extra cuda python -m experiments.pilot_throughput runs/experiments/pipeline
```

This replays the same four populations (two seeds × two methods) on all nine
training conditions. It compares four processes with four, two and one active
threads, combining populations into batches of 64, 128 and 256 respectively.
It checks feasibility, objectives, constraints and diagnostics against the
checkpoints outside the timer. Timings exclude one warmup per configuration,
optimizer updates, checkpoint writes and verification.

On the EPYC 7F52 / RTX 3090, order 8, generation 8, `--repeats 1`, seconds
per 256 candidates after warmup (lower is better):

| Family | Threads 4 × 64 | Threads 2 × 128 | Thread 1 × 256 | Processes 4 × 64 |
| --- | ---: | ---: | ---: | ---: |
| Broad | 4.68 | 4.78 | 5.68 | 2.39 |
| Ideal | 25.45 | 23.69 | 20.78 | 6.85 |
| Leaky | 16.68 | 15.42 | 13.53 | 5.70 |
| Current | 22.70 | 21.83 | 18.13 | 7.25 |

Combining all four populations saved 18–20% on the three state-space families
versus four threads, but cost time on the broad control. Four processes won on
all four without coupling search generations. The pilot therefore keeps
independent searches; cross-search batching is only a benchmark.

For a pipeline comparison we resumed all 12 order-8 searches in the three
state-space families from generation 7. Both runs computed generation 8,
wrote checkpoints, scanned 147 conditions per family and ran 201 switching
checks with a 28-worker budget. The original four threads took 232.8 s.
With shared per-sweep setup and four analysis processes it took 72.3 s
(3.22×). Generation arrays except timing matched exactly; all verification
CSVs, including the 24-design summary, were byte-identical. At two-second
sampling intervals mean GPU utilization went from 7.5% to 34.1%, and peak
observed memory use from 4,030 to 4,460 MiB. This is one matched subset,
not a speedup measurement for all 72 searches.

## Local refinement, limiting loads and clipping

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --locked --extra opt python -m experiments.local_refinement --out runs/experiments/local
uv run --locked --extra opt python -m experiments.local_refinement --out runs/experiments/promoted --promote
uv run --locked --extra opt python -m experiments.pilot_modes --out runs/experiments/modes.csv
```

Six selected, qualified pilot parents (orders 6, 8 and 10) each got 128 trials
per method within ±0.04 of their normalized coordinates, clipped to [0, 1].
Minimize estimated worst distortion excess, retaining only feasible steps
that lose at most 1 dB of the parent's gain floor on that training set. Keep
the parent if no eligible point improves it. This is one seed, not a ranking
of optimizers. The two runs differ in training load count, not trial count.

The analytical objective was locally smooth at these starting points.
Central differences at normalized steps 1e-5 and 1e-4 agreed to within
4e-6 in relative gradient norm for all six parents. This does not cover
changes of limiting load, mode switches or the feasibility boundary.

| Method | Median training improvement (9 / 12 plants), dB | Passed 141 analytical checks (9 / 12) | Improved, confirmed target hits (9 / 12) |
| --- | ---: | ---: | ---: |
| Sobol neighborhood | 3.86 / 2.59 | 4 / 5 | 0 / 1 |
| Differential evolution | 5.43 / 4.67 | 3 / 6 | 1 / 3 |
| CMA-ES | 5.72 / 3.95 | 1 / 6 | 0 / 3 |
| COBYQA | 3.61 / 2.66 | 2 / 4 | 0 / 2 |
| L-BFGS-B | 1.87 / 2.02 | 4 / 6 | 1 / 3 |

The nine-plant picks failed on 15 of 30 runs on the original 109 conditions.
Greedily adding the plant that rejected the most remaining failures picked
indices 46 (8 Ω driver), 14 and 42 (4 Ω RC shunts), covering 12, 2 and 1
respectively. Rerunning from the **same parents**, now including those three
plants in constraints and objectives, cut failures from 16 to 3 across the
109 plus 32 driver/RC draws (seed 1427). On another 32 draws kept out of
both promotion and switching selection (seed 1428), 14 versus 1 picks failed.
These are finite checks, not a guarantee across a continuous tolerance box.

`data/local-refinement.csv` records all 60 picks. `improvement_db`, `excess_db`
and `gain_db` are training estimates. `sample_excess_db` uses selective
switching. Improved sample hits got all 140 loaded switching tests (one
open circuit is analytical only); blank results mean not tested. All 14
confirmed hits tracked and met both targets. The best, promoted order-8
current feedback with COBYQA, gave −119.54 dB THD and −124.78 dB IMD, but
missed startup on six loads. Differential evolution from the same parent
started on all 140 and gave −119.02 and −122.97 dB. SciPy's COBYQA produced
matrix-operation warnings on macOS; Linux reruns changed training improvements
by up to 0.33 dB. The reported switching checks use the archived coordinates.

**None of the 14 recovered from either clip polarity on any tested load.**
At nominal 4 Ω, classifying the final four cycles against the amplifier's
zero-input solutions after 3 ms identified stable competing oscillations at
13.75–19.87 kHz for all 28 traces. The normal 60 kHz scan floor misses them.

`data/pilot-modes.csv` compares the original 170 nominal pilot tests, not the
refined picks. Of 161 tracking designs, 139 timed out on both polarities and
22 recovered on both. A second stable idle cycle appeared for 1/139 timeouts
with a 60 kHz floor and 129/139 with a 1 kHz floor. Both scans also flagged
2/22 recoveries. The 128-frequency, 350-harmonic wide scan gave the same
binary flags as 512 frequencies and 1,500 harmonics. Use this as a risk
indicator, not a gate: coexistence does not prove capture, and failure to
find a second cycle does not demonstrate recovery.

## Adaptive load search and overload release

Use the thread limits above. For the archived run the searches and analytical
checks used `--backend cuda` (add `--extra cuda`); switching ran on CPU.

```sh
uv run --locked --extra opt python -m experiments.exchange --out runs/experiments/exchange
uv run --locked --extra opt python -m experiments.recovery_search --out runs/experiments/recovery
for arm in exchange recovery; do
  uv run --locked --extra opt python -m experiments.exchange_validation runs/experiments/$arm
done
uv run --locked --extra opt python -m experiments.clip_release --out runs/experiments/release.csv
```

### Exchange limiting conditions rather than fixing the grid

Start with the same six parents and ±0.04 boxes as above. Run three rounds
of differential evolution (16 × 4 per round), restarting with the previous
pick. Compare against the original nine and promoted twelve training plants.
Keep the gain floor within 1 dB of the parent on each round's active set.
After each of the first two rounds, attack each of the four rating/topology
pairs separately (4 or 8 Ω, driver or RC shunt). Use the continuous bounds
of `speakers.holdout`, starting at all eight L/C/delay vertices with Sobol
load parameters. Minimize the smaller of idle headroom / 5 kHz and
(1 − worst spectral radius) / 0.00005. Promote up to two distinct conditions:
the tightest idle and stability margins. This is a bounded search, not a
certificate. It costs up to 256 extra single-plant probes per parent, beyond
the matched design budgets; final training sets contained 12–13 plants.

`data/exchange.csv` records the frozen picks. Validation used 109 original
conditions, 64 new draws (1431–32) and 32 more loads at tolerance vertices
(1433). Only the open circuit skips switching. Rejected picks get diagnostic
checks on the first two loads where possible, never a full score. Identical
coordinates share verification. Columns `estimate_db` and `worst_db` are
training estimates and full switching excess respectively (≤ 0 passes).

| Training | Pass all 205 analytical checks | Both distortion targets on 204 loads | Startup on all loads |
| --- | ---: | ---: | ---: |
| Fixed 9 | 2/6 | 0/6 | 2/6 |
| Fixed 12 | 3/6 | 1/6 | 2/6 |
| Exchange | 6/6 | 3/6 | 5/6 |
| Exchange + either margin penalty | 6/6 | 3/6 | 5/6 |

The soft penalty adds 5 dB per full fractional shortfall in each margin.
5 kHz / 0.00005 left all exchange picks unchanged. A follow-up with 20 kHz /
0.00015 raised the smallest validation idle gap from 10.7 to 19.1 kHz, but
slightly **reduced** the smallest radius gap. Favor exchange without a penalty
on this evidence. The best order-8 current-feedback pick measured −118.81 dB
THD and −123.54 dB IMD, starting on 204/204 loads. No exchange pick recovered
a clip. Each method used one seed sequence, not independent repetitions.

### Optimizing recovery directly

`data/recovery-search.csv` compares 128-trial runs on the fixed twelve loads.
Start with three low-distortion neighborhoods and three with nominal clip
recovery. On the nominal 4 Ω resistor and driver, charge either 20 dB per
load with another stable idle mode (1 kHz floor), or 10 dB per missed clip
polarity plus 5 dB per missed startup from switching. These are search costs,
not distortion measurements. `nominal` and `driver` list startup, positive
clip and negative clip in order.

All three methods passed the same four neighborhoods on the 205-condition
panel. Across those four × 204 loads, both polarities recovered on 51 checks
for distortion alone, 138 with the mode penalty and 73 with direct recovery
cost. All successes were on resistors or RC shunts. The penalties left the
three low-distortion picks unchanged. Only one met both distortion targets
and passed the panel; it never recovered a clip. This tests local tuning,
not the impossibility of a different fixed controller.

### Changing the circuit at overload release

Compare the three promoted DE picks from `local-refinement.csv` that met the
distortion targets. Apply the usual ±2 input from 0.5 to 1 ms. At release,
either leave the loop alone, clear only controller states, hold the bridge
at zero for 100 µs, or switch for 100 µs to a comparator sensing capacitor
voltage plus 4 Ω times inductor current. Both temporary paths clear the main
controller before restarting. Preserve LC and speaker/shunt states throughout;
only the zero-voltage override cancels pending bridge transitions.

The deadline stays **2 ms after release**, including the intervention. Count
full orbit confirmation separately from a carrier check (four recent bridge
periods within 1% of the target frequency). Classify the terminal orbit at
100 ms, retrying unresolved settling or unmatched periodic traces at 300 and
600 ms. These are observation windows, not estimates of settling time.

| Response | Full confirmation by 2 ms | Target at late check | Target on fresh loads only |
| --- | ---: | ---: | ---: |
| No intervention | 0/240 | 0/240 | 0/192 |
| Controller reset | 0/240 | 0/240 | 0/192 |
| Zero bridge voltage | 70/240 | 119/240 | 77/192 |
| Temporary comparator | 70/240 | 170/240 | 130/192 |

Each arm covers two signs × three designs × (eight training loads + 32 new
loads, seed 1434). All remaining traces classified as competing. The archived
order-8 current-feedback design reached the target in 80/80 fallback traces,
but only 24/80 confirmed by the deadline. On another 32 loads (1435), change
the pulse width to 50 µs or 2 ms and level to ±1.1 or ±2. The same fallback
passed the carrier check 256/256 times versus 0/256 without it. That extra
pulse sweep measures carrier only, not full recovery.

Finally, apply the identical fallback to the **exchange** order-8 current
winner over the full panel (`data/clip-release.csv`, the `.exchange.csv`
output). Both polarities on all 204 loads passed the carrier check and
classified as the target at the late check. Only **126/408** confirmed the
full orbit within 2 ms: 126/140 resistor or RC cases, 0/268 driver cases.
Two traces required the 600 ms observation window. The ordinary switching
checks still report zero clip recoveries without intervention. This assumes
perfect knowledge of release time, a zero post-clip command and ideal sensing
and switching between loops. It tests neither autonomous detection nor the
output transient with program material. Do not substitute the carrier check
for the existing recovery requirement.

### Finding a recovery loop inside the nominal controller

```sh
uv run --locked --extra opt python -m experiments.decomposition --out runs/experiments/decomposition --workers 8
```

`data/decomposition.csv` archives `summary.csv`. The input is the three
exchange picks meeting the distortion targets, not the earlier local DE
picks. Do not retune them. Rebuild each voltage path two ways:

- **Cascade:** choose equal degrees of retained poles and zeros independently.
  Put the remaining factors downstream. Give the inner section unit DC gain
  (normalize an integrator at 1 kHz). Bypass the downstream correction.
- **Parallel:** keep the direct term and a subset of the partial fractions.
  Disconnect the other residues. This is one additive split, not a search
  over all possible feedthrough allocations.

`split` encodes method, retained pole and zero masks (`-1` for residues),
and current path (keep, disconnect or replace by its DC gain). Bits index
whole conjugate pairs first, then real roots, in increasing frequency within
those groups. All 91 configurations (61 cascade, 30 parallel) check the full
loop response against the original over 128 frequencies from 20 Hz to 4 MHz,
including a separate check for the integrated reference. This is nominal
transfer equivalence, not measured hardware THD or immunity to switch loading.

Screen the reduced loop on the first eight loads. Require one detected stable
idle orbit at 300–800 kHz, no rail equilibrium and no unresolved scan over
1 kHz–1.5 MHz. Twelve splits survived, all retaining just the fast real
voltage pole. A separate comparison allowed competing modes but required
removal of exactly two poles: eight splits still had a stable fast orbit.

For both groups, disconnect the correction input and output 5 µs into a
500 µs ±2 overload. Preserve the plant, retained states, bridge polarity
and queued transitions. Compare natural decay against zeroing **only the
disconnected states**. Restore at 5, 20 or 100 µs after release, either
directly or 200 ns after the next bridge edge. No edge within 20 µs counts
as failure. With synchronized reset at 20 µs, all twelve single-mode splits
passed the carrier check in 16/16 cases each. The two-pole cuts passed only
6/128 combined at that setting; none passed all 16 at any tested setting.

Validate one cascade per design, using that same 20 µs synchronized reset.
Frequencies below are reduced-loop idle frequencies, **not** nominal idle
or instantaneous handover frequencies. Counts cover both signs on 204 loads.

| Design | Retained voltage zero / pole (kHz) | Reduced idle (kHz) | Carrier at 2 ms | Full confirmation by 2 ms | Late target |
| --- | --- | --- | ---: | ---: | ---: |
| 6 broad | 37.61 / 508.26 | 601–714 | 408 | 118 | 408 |
| 8 current, current branch intact | 67.23 / 360.12 | 471–590 | 408 | 124 | 408 |
| 6 ideal | 37.54 / 481.04 | 585–698 | 408 | 126 | 408 |

The late windows and carrier check are as above. Full confirmation includes
internal states in the new realization and is coordinate-sensitive. No driver
case confirmed within 2 ms. Only the order-8 reduced loop stayed inside the
normal idle band on every load. Of 1,224 traces, 111 contained a bridge pulse
shorter than propagation delay at the input step **before** the bypass. None
did from bypass entry through the deadline, including pulses spanning entry.
The ideal event model does not enforce a hardware minimum pulse.

On 32 new loads (1436), vary width (20, 50, 2,000 µs) and level (±1.1, ±2).
With natural decay the broad/current/ideal splits recaptured the carrier in
128/384, 128/384 and 0/384 cases. Adding 5 µs exponential discharge to all
disconnected states matched ideal reset: 384/384 for each design.

**Nonzero return is the harder test.** On 32 further loads (1437), return
from ±2 to +0.4 or +0.7 instead of zero. The ideal design integrates error;
5 µs discharge alone reached the target in 128/128 late checks. The two
comparator-injection designs reached it in 0/128 each. For these, instead
relax the disconnected states toward zero during clipping and then toward
their nominal DC values for the returning voltage. A 5 µs time constant still
failed every case; 2 µs reached 127/128 broad and 125/128 current. The four
misses ended in competing modes. Each best policy fully confirmed 32/128
by the deadline.

With 32 more loads (1438) and 2 µs precharge, extending the hold from 20 to
50 µs changed carrier capture from 123 to 128/128 broad and 121 to 120/128
current. Scaling the desired preset by either 0.99 or 1.01 gave **zero**
captures at either hold. This perturbs the preset, not the feedback components.
Only the full-panel and 1437 runs classify late orbits. All interventions are
scheduled; these tests do not demonstrate detection, moving-signal tracking
or real reset circuitry. Prefer studying error-driven correction over relying
on precise open-loop precharge.

### Can feedback selection precede input synthesis?

```sh
uv run --locked --extra opt python -m experiments.input_synthesis --out runs/experiments/input --workers 8
```

`data/input-feedback.csv` and `data/input-synthesis.csv` archive `feedback.csv`
and `summary.csv`. For each of the three exchange winners, screen the parent
and 32 Sobol neighbors (seed 1001, ±0.005 in unit coordinates) on the 12
promoted training conditions. Minimize the worst estimated distortion excess
subject to feasibility and at most 1 dB loss of audio loop gain. This is a
local ordering experiment, not a new global search.

At prescribed duty, removing the reference gave the same feasibility and
scores (within 0.00001 dB on feasible points) as voltage-error injection for
broad and current. The ideal integrator was different: without DC balance
0/33 passed, versus 25/33 with a reference to cancel the mean. Use that
balancing condition for screening; it does not set the final input gain.

Freeze each pick. Inject α times the command at the voltage-error summing
node and β at the comparator, subtracting both. Compare error alone (1,0),
direct alone (0,1) where DC-compatible, and a real least-squares fit to unit
complex gain at the capacitor (DC and 65 log-spaced frequencies from 20 Hz
to 20 kHz on eight training loads). Keep the same gains during bypass. The
feedback transfer and the mixed reference transfer are checked separately.
The input search adds no poles or zeros of its own.

Audit stability on the earlier 205 plants and 32 new loads (seed 1439).
The new order-8 current pick failed four old and one new load. Keep its
measurements for comparison, **not** qualification. Include the original
order-8 exchange winner as a control. On the 32 new loads compare:

- `bridge`: the existing switching bench rescales the input at each tone
  and load to achieve prescribed **bridge** modulation.
- `fixed`: apply the same numeric peak levels at the **source** without
  compensation, measure the **capacitor** voltage over 16 cycles, and require
  tracking within 1% and the switching-rate/gap checks before scoring. The
  same −110 dB THD and −115 dB IMD thresholds are used as a comparison,
  not an assertion that the two measurement ports are interchangeable.

For the three new picks, switching THD and IMD at matched bridge levels
varied by less than 0.0003 dB across routes on any one load. Yet direct
injection missed tracking on all 32 loads for both broad and current. Error
and fitted injection passed both fixed-source targets on all 32 for each
pick. The fitted gains were nearly pure error injection. Fitting the average
response did not consistently improve worst-case distortion or recovery.

The original current-feedback control passed all 237 stability checks. With
error injection its worst fixed-source THD/IMD on the 32 loads was
−119.37/−117.88 dB. Direct injection still passed every calibrated bridge
test but missed fixed-source tracking on every load. With bypass and error
injection, 120/128 nonzero returns eventually reached the intended mode;
only 32/128 confirmed by 2 ms.

`unassisted` counts loads recovering both clip polarities. The assisted
columns repeat the 20 µs synchronized bypass and 5 µs discharge above on
64 returns to zero and 128 to +0.4 or +0.7 per route. `confirmed` means
within 2 ms; `target` is late classification. These are scheduled steps,
not a moving-signal test. Keep feedback finalists provisional until a
concrete input path passes the driven tests and load audit.

### Is it worth driving individual controller states?

```sh
uv run --locked --extra opt python -m experiments.distributed_input --out runs/experiments/taps --workers 8
```

`data/distributed-input.csv` and `data/input-crosses.csv` archive `summary.csv`
and `crosses.csv`. Return to the three original exchange winners and their
selected cascade splits, not the local neighbors above. Freeze the feedback,
current path and 20 µs synchronized bypass with 5 µs discharge. No new states.

The weight vector starts with the voltage-error and comparator coefficients
above, followed by the command subtracted between inner and correction
sections. The remaining coefficients add reference drives to controller
state derivatives in units of 2π × 1 kHz in this particular real modal basis.
Retained states come first. Only drives to disconnected states disappear
under bypass. Tap counts represent independent gains, not component counts.

Fit complex capacitor gain to unity on the same eight training loads and
frequency grid as before. `single` keeps unit error injection and searches
every possible extra tap; all three fits chose the comparator. `all` keeps
unit error injection and fits the comparator plus every state drive, which
span the midpoint response. `robust` uses the same columns but minimizes
expected squared error for independent 1% RMS errors in their gains. For
`single`, use this penalty to fit each gain and rank by nominal residual.

Test 32 new 4–8 Ω loads (seed 1440). Peak error is maximum absolute dB
relative to unity at DC and 257 log-spaced frequencies, 20 Hz–20 kHz.
Perturb only additional gains, holding the main calibration fixed. Enumerate
all ±1% sign combinations for the averaged response; distortion and recovery
use nominal gains. The fixed-source switching bench and tracking checks are
as above. The last two columns count nonzero returns to +0.4 and +0.7 after
±2 clips, **both at 2 ms**, not eventual orbit classifications.

| Injection | Extra gains | Peak dB | ±1% corners dB | Tracking + THD/IMD /96 | Carrier /384 | Full orbit /384 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Error | 0 | 0.00299 | 0.00299 | 96 | 374 | 96 |
| Midpoint alone | 0 | 1.07645 | 1.07645 | 0 | 374 | 96 |
| Error + comparator, refit both | 1 | 0.00271 | 0.00272 | 96 | 368 | 96 |
| Single extra tap | 1 | 0.00291 | 0.00292 | 96 | 370 | 96 |
| All | 5–7 | 0.00159 | 0.53916 | 96 | 5 | 1 |
| Robust | 5–7 | 0.00233 | 0.00235 | 96 | 366 | 96 |
| Correction states only, plus error | 3–4 | 0.00256 | 0.00258 | 96 | 374 | 96 |

The unrestricted fit depends on cancellation. Its reduced-loop DC gain
reverses sign on every load (−0.41 to −0.15 versus +0.94 to +0.97 for error).
It also produced 30 traces with sub-delay pulses from bypass entry onward;
the others produced none. All routes recaptured the idle carrier 192/192.

Two follow-ups reuse this panel for diagnosis. Crossing normal and bypass
injections gave 5/384 nonzero carrier captures with normal error injection
and unrestricted bypass, versus 321/384 for the reverse. A 2 µs precharge
toward the difference between the two driven target state vectors, restricted
to disconnected states, did not rescue unrestricted bypass (0/384). This
uses knowledge of the actual load and target, not a realizable controller.
Finally, fitting only the disconnected correction taps preserved the error
bypass exactly, but did not improve recovery. Prefer plain error injection;
if fitting additional taps, check bypass gain and polarity separately.

### Does waiting for duty to settle improve clip recovery?

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.handover --out runs/experiments/handover --workers 10
```

`data/handover.csv` and `data/handover-clamped.csv` archive `summary.csv` and
`clamped.csv`. The run also saves `traces.csv` with one row per test. Keep the
three exchange winners, plain voltage-error drive, cascade bypass and 5 µs
state discharge. Each panel (seeds 1441 and 1442) has 24 synthetic drivers
and eight RC shunts at 4 or 8 Ω. Test both signs of a 500 µs overload at ±2,
returning to 0, +0.4 or +0.7. Panel 1441 informed the addition of the 200 µs
hold; 1442 is the independent check.

Restore correction 200 ns after the first eligible bridge edge. Fixed holds
accept either polarity. `rising20` accepts only rising edges after 20 µs.
`gated` additionally requires four complete post-release cycles, each with
mean bridge level `2 × duty − 1` within 0.10 of the command and with a spread
of at most 0.02 across the four means. Stop looking at 100 µs. No policy
missed its edge window or produced a sub-delay pulse from bypass entry.

| Handover | Driver carrier at 2 ms, 1441 /432 | 1442 /432 | Driver full orbit /864 | RC full orbit /288 |
| --- | ---: | ---: | ---: | ---: |
| Fixed 20 µs | 419 | 423 | 0 | 284 |
| Fixed 50 µs | 426 | 423 | 0 | 286 |
| Rising 20 µs | 423 | 425 | 0 | 284 |
| Duty gated | 428 | 432 | 0 | 284 |
| Fixed 200 µs | 432 | 432 | 0 | 284 |

Every carrier miss followed a −2 to +0.7 transition. All shunts passed the
carrier check. Gating took at most 75.1 µs including the 200 ns offset. The
200 µs hold is the simplest carrier baseline here, but it spends longer in
the reduced loop and did **not** improve full recovery. The 2 ms deadline
includes the hold. These are scheduled releases, not autonomous detection.

For captured traces, compare the last five rising comparator states against
the target at the same phase. A `*_miss` means at least one coordinate in
that group missed `1e-10 + 1e-4 × abs(target)`; groups overlap. All captured
driver cases missed both the load and LC checks, even though capacitor
voltage error at those samples was below 0.000075 of the rail. This is not
a peak waveform bound. `confirmed` uses the original full recovery test.

Two controls separate slow load dynamics from failed carrier capture:

- Step directly from idle at a rising comparator decision, without overload
  or bypass. A +0.01 step kept the carrier in all 144 driver cases but none
  confirmed by 2 ms. Abrupt +0.4 and +0.7 steps missed the carrier in all
  384 driver and shunt cases combined. This tests one phase, not audio ramps.
- Drive the speaker terminals with an ideal voltage step, removing the
  amplifier and LC filter. Propagate the three load states from rest using
  the clamped-port matrix exponential. After 2 ms the motional inductor
  current still differed from its DC value by 24–93% across the 48 drivers.

Measure output tracking during release separately from eventual full-state
settling. The ideal step shows why the two can disagree; it does not rule out
active damping or prove that the amplifier has settled.

### How soon does the output settle after order reduction?

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.settling --out runs/experiments/settling --workers 10
```

This uses the same **cascade factorization**, not a new fit to a lower-order
transfer function. The voltage path is the product of a fast lead section
and a correction section. Bypass only the correction. Counting the LC pair
but not the speaker, the two order-6 loops become order 3. The order-8 loop
becomes order 4 because the current branch stays connected. All physical
load states continue evolving. Reconnecting restores the original transfer
function, not the original controller state.

Use 24 new driver loads (seed 1443), the three frozen designs, ±2 clips and
returns to 0, +0.4 and +0.7. `full` never disconnects the correction;
`natural200` disconnects it without the extra discharge. The other arms
include 5 µs discharge. All times start at release, not reconnection.

Replay the physical plant from idle using the complete bridge edge history
and check the final state against the switching solver. Integrating the
inductor equation over each complete post-release rising-to-rising cycle
gives mean capacitor voltage `2D − 1 − L Δi / T`. Report the start of the
last interval of at least four cycles within 0.001 of the command through
2 ms, requiring a recent final edge. This tolerance is 0.1% of one rail,
not of the command. It does not bound ripple or overshoot. A wrong, slow
oscillation can average out too, so require **both** capture and tracking.

| Release policy | Carrier /432 | Within 0.1% /432 | Median / p95 settling (µs, in-band cases) |
| --- | ---: | ---: | ---: |
| Full loop throughout | 0 | 8 | 1125 / 1715 |
| Natural decay, 200 µs | 127 | 137 | 307 / 822 |
| Fixed 20 µs | 422 | 422 | 75 / 124 |
| Duty gated | 430 | 430 | 83 / 134 |
| Fixed 100 µs | 431 | 431 | 153 / 203 |
| Fixed 200 µs | 432 | 432 | 253 / 295 |

Only the broad design recaptured with natural decay (127/144). At 695 µs
disconnected (495 µs of overload plus the nominal hold), the slowest modal
amplitude factors `exp(real(p) × t)` are 0.00036 for broad, 0.00752 for
current and **1** for the ideal integrator. Natural decay cannot clear that
integrator. These factors alone do not predict capture. With discharge
and a 200 µs hold, every case met both criteria by 2 ms; the last voltage
settling time was 330.24 µs. Keep simulating **only this arm** for up to
600 ms with the original full-state test. All 432 confirmed, taking 23.8–279.5 ms
(median 66.7 ms, p95 182.1 ms). These are first confirmations, not guarantees
against later disturbances.

**Reversal check.** Freeze a two-time rule before testing a second set of
24 drivers (seed 1444): hold 200 µs only when the returning command has the
opposite sign to the overload and magnitude at least 0.5; otherwise hold
20 µs. This selects a simulated trace using only the two command levels,
not the measured outcome. Test 0, ±0.3, ±0.6 and ±0.75 after both clip signs.
The 400 µs comparison was added after seeing the misses on this panel.

| Hold | Both checks by 2 ms /1008 | Median / p95 settling (µs, in-band cases) |
| --- | ---: | ---: |
| 20 µs | 966 | 84 / 132 |
| 200 µs | 1000 | 263 / 305 |
| Reversal rule (20 or 200 µs) | 1000 | 93 / 295 |
| 400 µs, exploratory | 1008 | 461 / 505 |

Both 200 µs policies missed the same eight cases, all −2 to +0.75 or the
opposite polarity. Six were broad and two current. At 600 ms all eight
matched a competing orbit. Only these misses were classified late on this
panel. The 400 µs hold avoided them but delayed electrical settling. Try a
longer hold specifically for large reversals on fresh loads before choosing
a policy. Timing here assumes known release and a constant return command.

`data/settling.csv` and `data/settling-challenge.csv` archive `summary.csv`
and `challenge-summary.csv`. The corresponding `traces.csv` files include
per-case results. Blank confirmation counts mean untested. The reversal
rows reuse the fixed-arm traces and are not independent samples.

### Can the reference split distinguish recovery schemes?

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.reference_recovery --out runs/experiments/reference-recovery --workers 10
```

`data/reference-recovery.csv` archives the [reference benchmark](../docs/recovery-study.md#reconstructing-the-two-pole-bypass).
`data/matched-splits.csv` tests the same two constructions on the three
exchange winners with voltage-error drive. The run also writes per-case
`references.csv` and `challenge.csv`.

Unlike the original parallel sweep, **match the reduced transfer function**
to the cascade. At handover the additive design switches the comparator
weights on the retained states as well as disconnecting the other modes.
Check that both realizations have the same retained dynamics and inputs.
The same 5 µs discharge in different realizations need not leave the same
physical correction at handover. We are comparing realizations, not just
root subsets.

Use 24 fresh drivers (seed 1445) and both ±2 clip signs. Reconnect 200 ns
past the first bridge edge after the indicated hold. Both splits passed all
144 returns to zero at each hold, just as both reproduced the Ncore-inspired
idle regression. Nonzero returns to ±0.75 tell a different story:

| Hold | Cascade carrier /288 | Additive carrier /288 |
| --- | ---: | ---: |
| 20 µs | 236 | 61 |
| 200 µs | 279 | 99 |
| 400 µs | 286 | 110 |

The two cascade misses at 400 µs were broad-design reversals. The earlier
perfect 400 µs result did not generalize. No arm missed an edge or produced
a sub-delay pulse from bypass entry. These are carrier checks at 2 ms only.
Prioritize alternative cascade realizations and driven handover tests over
more idle-only screening. This does not rule out other additive realizations.

### Can a different lead section or an intermediate stage improve recovery?

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.cascade_search --out runs/experiments/cascade-search --workers 10
```

Keep the normal voltage-error path and current sensing fixed. Factor the
voltage controller as `F C` or `F M C`, where `F` contains the fast real pole
and one of the real zeros. Every candidate checks the normal feedback and
reference responses against the frozen design. Compare two changes separately:

- **Direct:** restore `F C` in one step. During bypass either keep `F` or
  switch its pole to 250/400/600/850 kHz and zero to 15/30/60/90 kHz. With
  voltage error `e` and low-pass state `x`, use `dx/dt = 2πp(e − x)` and
  `F = x + (p/z)(e − x)` for frequencies in Hz. Keep `x` across both
  switches. This requires switchable coefficients, not extra cancelling
  roots in the normal loop.
- **Staged:** keep the native `F`. Restore `F M` first, then `F M C`.
  Enumerate every nonempty equal-degree middle section leaving at least one
  pole for `C`. Never cut a conjugate pair. Target the first restoration
  20 µs before the final deadline; at both deadlines switch 200 ns after
  the first eligible bridge edge. Continue discharging only the isolated
  section with the same 5 µs time constant. The middle stage is transient;
  it is not required to sustain a stable idle mode indefinitely.

Screen on eight drivers (seed 1446, four per rating) at a 50 µs budget.
Use 500 µs clips at ±2 returning to 0 or ±0.75. Enter bypass 5 µs into the
clip. Rank first by the number of loads failing the reduced idle check
(one stable 300–800 kHz orbit, no rails or unresolved scan), then by traces
with a sub-delay pulse from bypass entry, then by most passes and lowest
p95 electrical settling time among passes. A pass requires carrier recapture
and sustained 0.001-rail cycle-mean tracking at 2 ms without a short pulse.
Freeze one choice per family and arm before running 24 new drivers (1447),
adding ±0.4 returns and 200/400 µs budgets. Compare to the original native
split on those same cases. This does not test autonomous clip detection or
full speaker-state settling.

`data/cascade-candidates.csv` archives the 97 screening summaries;
`data/cascade-frozen.csv` gives the selections and baseline scores.
`data/cascade-search.csv` includes two additional paired comparisons. In
`native`, use the direct winner's real zero without switching coefficients.
In `combined`, apply its switched lead to the staged winner. These controls
reuse the validation panel. `zero` is the native zero mask, `middle` is a
pole:zero mask pair and `pole_khz`/`zero_khz` apply only in bypass.

| Validation passes /720 | 50 µs | 200 µs | 400 µs |
| --- | ---: | ---: | ---: |
| Original split | 661 | 716 | 720 |
| Native, matched zero | 658 | 710 | 716 |
| Direct, switched lead | 698 | 720 | 720 |
| Staged, native lead | 682 | 720 | 720 |
| Staged, switched lead | 690 | 720 | 720 |

All direct picks used zero mask 4 (the higher real zero where there were
two), with bypass pole/zero 850/90 kHz for broad and ideal, 400/60 kHz for
current. All passed 48/48 in screening, but 22 large reversals missed in
validation at 50 µs. Staging did not improve the overall capture count over
the switched lead alone. The native staged current design also produced two
sub-delay pulse traces at 50 µs. Staging did shorten the ideal design's
p95 settling at 200 µs (244 versus 257 µs for direct).

**Independent check.** Based on these misses, freeze the direct choices and
use a 200 µs budget only if the returning command has opposite sign and
magnitude at least 0.5; otherwise use 50 µs. On 24 further drivers (1448),
both signs returning to 0, ±0.3, ±0.6 and ±0.75 passed **1,008/1,008**.
There were no missed handover edges, reduced idle failures or sub-delay
pulses from entry. Electrical settling from release was 122 µs median,
300 µs p95, 350 µs maximum. These correlated trials use scheduled clip
entry and known step returns. They do not establish recovery on moving audio
or tolerance to errors in the switched components.

### Autonomous recovery into continuous audio

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.moving_recovery --out runs/experiments/moving-recovery --workers 12
```

`data/moving-recovery.csv` archives `summary.csv`. Use the direct choices in
`data/cascade-frozen.csv`. The detector sees **only bridge transitions**,
including the last edge before stimulus onset. It does not know when clipping
starts or ends, or the returning voltage. As in the [reference watchdog
experiment](../docs/recovery-study.md#automatic-recovery-with-a-moving-input),
enter bypass after an 8 µs gap. Restore 200 ns after an edge completing a
continuous train of the specified length, restarting the timer on a dropout.
Replay to each decision without clearing pending transitions. Keep the same
physical, lead and current-sense states; discharge only the isolated correction
with a 5 µs time constant. A sine/cosine state pair generates continuous
references, not sampled steps. Only the source pair changes at stimulus boundaries.

Allow 250 µs from the end of overload (or clean start) to restore normal
control. Then require an uninterrupted millisecond with ≥200 kHz mean switching,
no gap above 8 µs and complex fundamental gain within 0.05 of unity. Integrate
the bridge against the tone and include all physical state boundary terms,
including the speaker. `ok` counts tracking passes; `passed` also rejects
pulses shorter than propagation delay ending after first entry. `ok_no_short`
applies the pulse test from stimulus onset, including pulses spanning onset.
The 1 ms check flags a dropout as failure rather than allowing another retry.
This measures neither THD nor convergence of the speaker's motion.

Screen on eight drivers (1449), 1/10/20 kHz. Compare 50 and 200 µs trains
for ±2 clips (500 µs, four return phases), overdriven 1 ms cosine bursts
(1.1/1.5), both returning to amplitude 0.6, and clean zero-crossing starts
(0.6/0.85). Both passed 852/864 including the post-entry pulse check; 200 µs
needed fewer repeat visits (72 vs 76). Freeze 200 µs. On 24 new drivers
(1450), randomize carrier phase, integer-kHz tones from 1–20 kHz, overload
sign and magnitude (1.05–2), step width (20–500 µs), and return amplitude
(0.1–0.85) and phase. All 576 overloads failed unassisted; 575 tracked with
protection. But 43 had short pulses after entry, 42 within the first µs.

Exploratory replays on 1450 suggested switching all three bypass leads to
the current design's 400/60 kHz pole/zero. This changes only broad and ideal.
Compare on another 24 drivers (1451), pairing the exact same inputs and
carrier phases. Each row includes 288 step releases, 288 bursts and 288 clean
starts. The two protected arms share an unprotected control.

| 1451 | Tracking /864 | Traces with short pulses after entry | Tracking without any short pulse |
| --- | ---: | ---: | ---: |
| Unprotected | 275 | — | 266 |
| Original leads | 858 | 59 | 736 |
| Common 400/60 | 856 | 1 | 786 |

The common lead traded two tracking passes for far fewer short pulses.
It tracked 569/576 overload returns and 287/288 clean starts. Of 275 clean
starts that passed unassisted, none triggered protection. Twelve of the other
13 recovered. All eight tracking misses returned to or started above 0.8 rail.
The 73 traces with a short pulse anywhere still matter: a watchdog reacting
after a long gap cannot prevent a short pulse at onset. Test actual bridge
minimum-pulse behavior and sustained high-level audio before accepting the
scheme. The 400/60 change has not been requalified on the earlier DC panel.

### Can internal deviation replace the watchdog?

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.deviation --out runs/experiments/deviation --workers 12
```

`data/deviation.csv` archives `summary.csv`. This tests the detection idea
in [US8049557B2, Figures 4–5](https://patents.google.com/patent/US8049557B2/en),
not a reconstruction of production hardware. Keep the native fast voltage
pole and real zero mask 4, and leave current feedback connected. The voltage
path is `H = F C = F + F(C − 1)`. In bypass only `F` remains. The predictor
supervises that split; it does **not** replace the normal reference path or
feed the correction integrators. The usual frequency checks cover both normal
inputs. This is not a claim of equivalence to the entire patent schematic.

Fit `K(s) = g/(1 + sτ)` by least squares on the inverse averaged inner-loop
response at 64 log-spaced frequencies from 20 Hz to 20 kHz on a nominal 4 Ω
resistor. Freeze the fit across all drivers. Broad, current and ideal gave
`(g, τ in ns)` of (0.9782, 140.6), (0.9710, 172.5), (0.9719, 163.8).
The detector samples `|K r − v_cap|` at 4 MHz. Compare against unfiltered
`|r − v_cap|` under identical settings. Each tick takes the larger of the
new error and the previous peak decayed exponentially. Enter bypass above
the high threshold and restore below the low threshold. There is no scheduled
hold or edge synchronization. A larger error takes longer to decay. Simulate
to each decision, discarding speculative future edges. Neither the detector
clock nor the RC state restarts at a stimulus boundary.

Compare three treatments of **only** the disconnected correction states:
reset to zero, isolate with natural free evolution, or clamp each modal
coordinate to ±0.002 on entry and hold it there. The last is a bounded-memory
experiment in normalized state units, not a continuous diode model. Both
watchdog controls instead use the earlier 5 µs discharge and 200 µs train,
with either the same native lead or the common 400/60 kHz lead.

Use the randomized moving cases and acceptance window above. A detector
that would re-enter protection in the final millisecond fails. `passed`
excludes short pulses after entry; `no_short` excludes them anywhere.
`step_exit_us` measures median last restoration relative to release on
successful step trials, **not** voltage settling. Choose model settings by
most `no_short`, then `passed`, then fewer interventions on passing controls
and fewer traces with repeated visits. All settings here are experimental.

With 3 µs peak decay, six drivers (1452) selected reset and thresholds
0.25/0.06 rail. On 24 fresh drivers (1453), reset tracked 863/864, versus
467 for clamp-and-hold and 274 for isolation. The model and raw error with
reset both tracked 575/576 overload returns and 288/288 clean starts. Model
reset restored in a median 16.6 µs after step release versus 201.2 µs for
the native watchdog. But 345 traces needed multiple visits, including every
overdriven burst, and 19 had short pulses after entry versus one for the
native watchdog. Repeated overload on successive peaks can require repeated
visits; the count alone does not establish chatter.

**Decay follow-up.** Randomize the detector sampling phase as well as the
carrier phase. Eight drivers (1454) selected a 30 µs peak decay from 3, 10,
30 and 60 µs at the frozen thresholds and reset policy. The table uses 24
further drivers (1455), 576 overloads and 288 clean sine starts per row.

| Detector | Tracking /864 | Tracking without any short pulse | Repeat visits (traces) | Median step entry / restoration (µs) |
| --- | ---: | ---: | ---: | ---: |
| Native watchdog | 857 | 809 | 19 | 8.07 / 201.10 |
| Common-lead watchdog | 856 | 808 | 21 | 8.07 / 200.99 |
| Model, 3 µs | 858 | 788 | 359 | 0.17 / 15.82 |
| Model, 30 µs | 858 | 806 | 144 | 0.17 / 84.81 |
| Raw, 30 µs | 858 | 808 | 123 | 0.13 / 85.54 |

The 30 µs model tracked 571/576 overload returns and 287/288 clean starts.
It intervened on one of 278 clean starts that passed unassisted. All six
misses would re-trigger during the final millisecond, at amplitudes above
0.8 rail. Of 30 traces with sub-delay pulses after first entry, 25 had one
within 1 µs of entry. This timing alone cannot assign cause: the watchdog
enters later, so it counts onset pulses as pre-entry. Compare the entire
trace. The native watchdog saw short pulses in 49 trials, the 30 µs model
in 53. No pulse-width advantage for this RC predictor emerged over raw error.
Its fit covers the audio band, not the initial response to discontinuities.
A deviation trip means tracking was lost or threatened, not proof of clipping.

## Joint controller and output-filter search

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.joint_filter --out runs/experiments/joint-filter --modulation-depth .84
```

The earlier exchange screen required 10–90% duty, or ±0.80 mean bridge
voltage (`2D-1`). The six deviation misses were at 0.805–0.840 peak command.
Rechecking those plants at 101 duties, all six passed the old range. Five
failed when the sweep extended to their respective peaks; all six failed at
8–92%. A duty sweep tests small perturbations of steady switching orbits.
A finite-rate sine can leave those orbits even when each sampled orbit is
locally stable. Conversely it may spend too little time near an unstable
peak to lose tracking.

`--modulation-depth` sets both the nominal command amplitude and the symmetric duty
limits in this experiment. For a resistive rating, start at
`peak = sqrt(2 * watts * rated_ohms) / available_bridge_peak_volts`.
Use the available differential swing under load, not the supply span by
convention. Keep that voltage command fixed across synthetic speakers;
it does not specify their real power. Verify terminal amplitude separately.

Both arms retune each exchange winner with voltage-error injection within
±0.075 of its normalized coordinates on the nine global-pilot plants.
Differential evolution uses 16 points × 12 generations × two seeds (1457,
1458) per arm and family. The fixed filter is 30 µH / 680 nF. Joint search
adds log resonance (29–43 kHz) and characteristic impedance (2.5–7.5 Ω),
with `L=Z/(2πf)` and `C=1/(2πfZ)`. Carry over relative tolerances and limit
estimated idle ripple `1/(2 × 0.9L × 400 kHz)` to 0.10 A p-p per bridge
peak volt. This triangular estimate is not a hardware current limit.
Rank feasible designs by estimated distortion excess plus twice any dB
shortfall from 55 dB audio loop gain. Freeze one per arm before validation.

[Results](data/joint-filter.csv) on 24 fresh drivers and eight RC shunts
(seed 1459, 4 and 8 Ω). `Screen` counts loads passing the higher-resolution
screen. A separate 161-duty recheck agreed on every stability decision.
New summaries report `operating_pass` only when every validation load
passes its steady screen and all three driven tests. Distortion and ripple
are separate checks.
`Tones` counts unprotected 2, 3 and 7 kHz runs with 5 ms ramp, 5 ms settling
and 10 ms measurement: capacitor fundamental within 1%, rate ≥200 kHz,
maximum edge gap ≤8 µs. Excess is the worst switching THD/IMD relative to
the original **lower-level bridge** targets, not distortion at 0.84 rail.
Ripple is the largest idle edge-to-edge current change in mA per peak volt.

| Family | LC (µH / µF) | Screen /32 | Tones /96 | Excess dB | Ripple |
|---|---:|---:|---:|---:|---:|
| Broad fixed | 30 / 0.680 | 32 | 91 | −5.28 | 33.5 |
| Broad joint | 22.11 / 1.295 | 32 | 96 | −8.76 | 44.7 |
| Current fixed | 30 / 0.680 | 32 | 93 | −6.63 | 41.3 |
| Current joint | 19.52 / 1.461 | 28 | 96 | −13.85 | 63.1 |
| Ideal fixed | 30 / 0.680 | 30 | 92 | −5.57 | 34.9 |
| Ideal joint | 18.81 / 1.583 | 32 | 96 | −11.70 | 53.9 |

Four of the twelve fixed-filter tone misses were gap-only. Other failures
included collapse to ~22 kHz despite passing the steady sweep. The joint
current design failed steady stability on four drivers despite passing all
tones. Require both checks. The broad and ideal joint finalists passed both;
all three joint picks sit near the lower resonance bound. This is a local
pilot, not evidence of an optimum or qualification for hardware.

### Reusing the sustained-tone waveform for THD

`joint_filter.sustained` now reads tracking and terminal THD from one
switching simulation per tone. The old probe requested the fundamental
and second harmonic only. Include every harmonic through 22 kHz instead:
up to the 11th, 7th and 3rd at 2, 3 and 7 kHz. Report `peak_thd_{hz}_db`
only for tracked tones. The design-level worst `peak_thd_db` is NaN if any
tone failed. It is a diagnostic, not a new pass threshold.

[Paired replay](data/shared-waveform.csv) on the six frozen designs above:
compare both spectral requests on each identical bench, alternating order
by design, plant and tone. Summed process CPU time on shiro (10 workers,
one thread each, no idle preparation) was 86.75 s versus 87.68 s (+1.1%).
All 576 tracking decisions matched. Where both spectra resolved, the first
two amplitudes agreed within 1e-10 relative or 1e-15 absolute, and switching
rate and maximum gap were identical. Four additional slow-mode runs were
too slow to resolve the wider spectrum; all already failed tracking.
Doubling the 10 ms measurement window on every fourth load of the joint
picks (72 tones) changed THD by at most 0.000071 dB.

Worst terminal THD at 0.84 modulation was −84.98 dB (broad joint), −91.62 dB
(current joint) and −86.61 dB (ideal joint). The current design still fails
four steady screens. Keep the standard lower-level bridge tests: they use
other frequencies, drive levels, output and windows. `socd.opt.verify`
already checks tracking on each of those THD/IMD traces. Sharing adds a
high-level measurement cheaply; it does not remove any existing simulation.

### Does scoring more modulation depths improve terminal THD?

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.joint_filter --depth-profile --out runs/experiments/depth-profile
```

Both arms co-design the controller and LC with the same 384 evaluations per
family and arm (seeds 1461 and 1462). The `joint` control scores 1 and 6 kHz
at 25% and 50%. `profile` adds the midpoint from 50% to the requested peak
and the peak itself (67% and 84% by default). Both minimize the worst
estimated bridge distortion excess across the training plants and test
conditions. The targets, IMD levels, gain penalty and ripple limit are
unchanged. This is a worst-case objective, not an average over amplitudes.

Freeze one pick per family and arm before using the 32 new loads (seed
1463). Simulate terminal THD and tracking at all eight frequency/level
combinations plus 2, 3 and 7 kHz at peak. These last frequencies were not
in the THD objective. As before, the screen estimates up to the fifth
harmonic at the bridge; the terminal check measures all harmonics through
22 kHz. Keep the original bridge THD/IMD qualification separate. A missing
worst-case THD means at least one run did not track or resolve.

[Frozen picks and depth curves](data/depth-profile.csv). All six picks
met the original bridge THD/IMD targets on every test load and tracked
every 25%, 50% and 67% tone. At 84% the controls missed 9/480 and the
profile picks missed 20/480. Nineteen of those twenty profile misses
were too slow to resolve the spectrum. One exceeded the 8 µs gap limit.
A separate 161-duty sweep agreed with the screen for all 192 cases.

[Second panel and paired comparison](data/depth-confirm.csv). With no
reselection, repeat `verify` on `holdout((4., 8.), seed=1464)` with
`levels=(.84,)`. The controls missed 7/480 and the profile picks missed
12/480. Pooling both panels, compare terminal THD on the 2, 3 and 7 kHz
cases where both picks tracked. Negative changes favor the profile.
Count tracking misses separately across **all five** peak tones.

| Family | Control misses /320 | Profile misses /320 | Paired tones | Median THD change | Worst paired THD, control → profile |
|---|---:|---:|---:|---:|---:|
| Broad | 11 | 8 | 185 | −3.78 dB | −88.05 → −85.94 dB |
| Current | 0 | 8 | 188 | −2.81 dB | −96.22 → −86.47 dB |
| Ideal | 5 | 16 | 182 | −0.49 dB | −87.31 → −82.57 dB |

Only the current control passed all steady and driven checks on both
panels. Its worst terminal THD across all five peak tones was −91.05 dB.
The profile improved the median but worsened the worst paired result in
every family on both panels. Do not substitute the estimated bridge
profile for verification of the terminal signal. Each cell represents one
selected design, not a distribution over independent searches.

### Which single THD level should drive the search?

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.single_depth --out runs/experiments/single-depth
```

Vary only the THD amplitude used to search at 1 and 6 kHz. Compare the
original 25% and 50% pair with 50%, 60%, 70%, 75%, 80% or 84% alone.
Keep the same IMD tests and targets, gain penalty, joint LC bounds and
8–92% stability duty range. For each family, start all seven arms from
the same 16 candidates per seed and use 12 generations. Freeze one
feasible winner **per seed** (1465 and 1466), not the better of two.

On two fresh 32-load panels (4 and 8 Ω, seeds 1467 and 1469), repeat the
steady screen and original moderate bridge THD/IMD qualification. Measure
terminal tracking and distortion at **84%** for 1, 2, 3, 6 and 7 kHz.
An unresolved spectrum counts as a tracking miss. A design with any
miss gets no worst-case peak THD number for that panel.

[Results by family, search seed and panel](data/single-depth.csv).
All picks passed the moderate bridge specification. The last column
requires the steady screen and all driven checks on both panels, with
no additional THD threshold at peak. The 42 picks include 25 distinct
designs: the 50% arm reproduced the control in all six searches.

| THD search level | Screen misses /384 | Peak misses /1920 | Passing picks /6 |
|---|---:|---:|---:|
| 25% and 50% | 0 | 6 | 5 |
| 50% | 0 | 6 | 5 |
| 60% | 8 | 10 | 2 |
| 70% | 18 | 13 | 1 |
| 75% | 15 | 12 | 2 |
| 80% | 28 | 22 | 1 |
| 84% | 29 | 22 | 1 |

Of the 98 screen misses, 90 were unstable and eight exceeded the idle
frequency limit. The 84% arm improved median paired THD by 2.20 dB on
the 1,133 unseen-frequency cases where all arms tracked. Its worst
paired result beat the control for one search seed and lost for the
other. The best individual passing pick was current feedback at 70%
(seed 1466, worst peak THD −93.12 dB), but the other five 70% picks
failed at least one check. Prefer 50% for search with these targets;
keep the 84% operating checks. IMD set the worst distortion excess for
three of six 50% picks and none above 50%, so changing the THD level
also changes the balance between THD and IMD.

[Separate bridge accuracy check](data/single-depth-accuracy.csv): compare
the screen against switching THD for each distinct pick on the first
driver and RC shunt at each rating (seed 1468, indices 0, 12, 16, 28).
Use 1 and 6 kHz, the same five-harmonic limit and 22 kHz bandwidth,
input scaled by inverse idle gain, 5 ms ramp, 5 ms settling and 10 ms
measurement. All 1,200 tones tracked. Maximum absolute error was 0.031 dB
or less. This checks the estimate while tracking, not its ability to
predict loss of tracking or distortion at the speaker terminals.

### Is one two-tone level enough?

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.single_depth --imd --out runs/experiments/imd-depth
```

Hold THD search at 50%. Vary only the amplitudes of the 19 and 20 kHz
bridge tones. Levels here are **combined peak** (sum of the two equal
amplitudes), not per-tone levels or RMS. The control uses 30% and 40%.
Repeat the matched 192-evaluation joint searches above with seeds 1470
and 1471. Freeze the six picks per arm before checking the same 64 new
loads (seeds 1472 and 1473). Of the 42 picks, 33 are distinct.

The 40% arm reproduced every candidate and cost in the six control
searches (1,152 comparisons). Rescoring all 1,938 distinct feasible
candidates across all seven arms, the worst training-load IMD at 30%
was always at least 4.68 dB below that at 40%. The objective uses the
larger of THD and IMD excess. IMD set that score for two of six control
picks, four at 50% and 60%, five at 70% and all six at 80% and 84%.

The original moderate qualification still checks 25% and 50% THD and
30% and 40% combined IMD. Also measure IMD at 60% and 84% with the same
idle-gain correction, 22 kHz bandwidth, order-three products, tracking
criteria and driver settling as the standard bridge test. These are
additional diagnostics, not extensions of the −115 dB target. They do
not replace the five sustained 84% terminal sine tests.

[Results by family, seed and panel](data/imd-depth.csv). All picks passed
standard bridge qualification. Both extra IMD levels tracked on all loads.
Every screen miss was an unstable duty orbit. A passing pick must clear
all screens, standard qualification and all peak sine tests on both panels.
The IMD columns include **all** picks, even ones failing a separate check.

| Combined search peak | Screen misses /384 | Sine misses /1920 | Passing picks /6 | Worst 40% IMD (dB) | Worst 84% IMD (dB) |
|---|---:|---:|---:|---:|---:|
| 30% and 40% | 7 | 0 | 5 | −124.83 | −97.18 |
| 40% | 7 | 0 | 5 | −124.83 | −97.18 |
| 50% | 10 | 1 | 3 | −122.31 | −97.38 |
| 60% | 2 | 0 | 5 | −122.31 | −97.38 |
| 70% | 20 | 8 | 2 | −122.93 | −97.57 |
| 80% | 10 | 6 | 5 | −123.89 | −99.70 |
| 84% | 31 | 14 | 3 | −120.03 | −98.96 |

Replaying the two standard IMD levels separately on 33 distinct picks ×
64 loads, both tracked in all 2,112 comparisons. The lower level was
always cleaner (median 6.08 dB, minimum 4.37 dB). Dropping it saved
[21% of RC and 24% of driver CPU time](data/imd-depth-cost.csv) for the
standard switching distortion check alone, alternating test order over
six control picks and four loads (seed 1475, indices 0, 12, 16 and 28).

Prefer 40% combined for these search targets. At 60% only two steady
checks failed, but both arms lost one pick and the difference in screen
misses came from one search seed. Worst moderate THD worsened from
−117.39 to −112.15 dB for only 0.20 dB better worst full-level IMD.
80% improved the latter by 2.52 dB but introduced sine misses.

[Accuracy check](data/imd-depth-accuracy.csv): four more loads (same
indices, seed 1474), 33 distinct picks, seven combined levels, 5 ms ramp,
5 ms settling and 16 common periods. All 924 tracked. Maximum absolute
bridge IMD estimation error rose from 0.073 dB at 40% to 1.095 dB at
84%. Check high-level IMD separately if it matters; the lower-level
score does not bound it.

### Global depth study defaults and load coverage

New `experiments.global_depth` runs include both nominal and maximum-delay
open circuits. `--extended` compares moderate and rated objectives; the
older `--max-delay` spelling still runs that comparison. The first two
commands below explicitly request the old training set for reproduction.
The broad and ideal families have total order 6; current feedback has
order 8. These include the two LC states, not the additional load states.
Architecture and order are therefore confounded in cross-family comparisons.

Panels 1484–1486 contain 72 synthetic drivers and 24 crossover stress
loads, split equally between 4 and 8 Ω. No 2 Ω cases enter these panels.
Sweeping the load alone at 8,193 log-spaced points from 20 Hz to 20 kHz,
8 drivers and 16 shunts dip below 80% of nominal. This uses a common audio
band for comparison, not a formal test of a manufacturer's rated band.

The 4 Ω stress load puts a series 12 Ω–C branch across 4 Ω. Its magnitude
approaches 3 Ω at high frequency, with at most 8.21° capacitive phase lag
in impedance. An audio-band minimum does not specify the impedance at the
switching frequency. Keep the maximum-delay shunt as a diagnostic. For a
milder comparison, use 16 Ω and multiply C by 12/16 to preserve the RC
corner and give a 3.2 Ω floor. This still reproduced five of the six
panel-1486 instabilities. At nominal LC and 157.5 ns, even a plain 4 Ω
load rejected both affected picks.

### Do the preferred levels depend on starting from a previous winner?

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.global_depth --legacy-nominal-open --out runs/experiments/global-depth
```

Remove both the parent and the ±0.075 neighborhood from the preceding
experiments. Keep the same three controller families and orders, voltage
error input, nine training conditions, gain penalty, ripple limit and 84%
operating requirement. Draw 32 Sobol points across the full normalized
controller domain and the log LC design bounds (29–43 kHz, 2.5–7.5 Ω).
No nominal filter or previously selected controller is inserted. Within
each family and seed (1476–1478), all five objectives start with exactly
the same points. Run differential evolution for 48 populations including
the initial one: 1,536 evaluations per search, eight times the local budget.

The first four arms cross 50% and 70% THD with 40% and 60% combined IMD;
the fifth scores both at 84%. Keep the cheapest training-feasible point
per search, counting an empty search as a failure. Test on two new panels
(seeds 1479 and 1480) using the same acceptance conditions and separate
high-level IMD diagnostics as above. The independent search unit is a
family/seed pair, not each load or tone played on the same controller.

All 45 searches found feasible points (69,120 evaluations, 43 distinct
winners). Each pick was outside the old local box in at least one
controller coordinate. [Per-panel results](data/global-depth.csv) below
count **designs**, requiring every load and tone to pass a given check.
Each design faces 64 screens, 64 standard bridge distortion checks and
320 sustained terminal sines at 84%. All extra IMD probes tracked.

| Arm | THD / combined IMD | Screen /9 | Standard /9 | Tracking /9 | All /9 |
|---|---|---:|---:|---:|---:|
| A | 50% / 40% | 6 | 8 | 9 | 5 |
| B | 50% / 60% | 4 | 7 | 9 | 2 |
| C | 70% / 40% | 3 | 8 | 7 | 3 |
| D | 70% / 60% | 6 | 8 | 7 | 5 |
| E | 84% / 84% | 7 | 6 | 9 | 4 |

The earlier tracking penalty at maximum modulation did not repeat. E
lost all three broad picks to moderate distortion, but passed two current
and two ideal picks. A passed two broad, one current and two ideal picks.
C and D shared two broad picks, including the one responsible for eight
of the nine missed sines in each arm. All nine misses in each arm occurred
on the first panel. Of 105 failed screen rows, 99 were unstable and six
exceeded the upper idle frequency limit.

After seeing these results, we [checked all six A and E current-feedback
picks](data/global-confirm.csv) on another 32 loads (1481). The same one
A and two E picks passed. Across all three panels E passed 281/288 steady
checks versus 268/288 for A; both passed every standard check and sine.
E seed 1478 had the best worst-case peak terminal THD among the passing
picks: −105.18 dB across 480 tones, with worst 84% bridge IMD −117.87 dB.
Its filter is 15.18 µH / 1.777 µF (30.64 kHz).

Keep both moderate and rated objectives in contention. This comparison
changed the search domain and budget together, so it cannot isolate parent
bias. [Search histories](data/global-depth-convergence.csv) show 41 of 45
searches improved their penalized training score in the final quarter,
21 in the last two populations. Compare costs within an arm only; targets
are unchanged but the operating points being scored differ.

### Does rated-level optimization win as the budget grows?

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.global_depth --extended --legacy-nominal-open --out runs/experiments/extended-depth
```

Compare A (50% THD / 40% combined IMD) with E (84% / 84%) using the
same full-domain search as above. Add seeds 1482 and 1483 to the original
three. Each of the 15 family/seed pairs gets two matched searches of 192
populations × 32 points. At 1,536, 3,072 and 6,144 evaluations take the
lowest-cost feasible design **so far**, not the best on validation. These
are nested checkpoints, not three independent runs. Test all checkpoints
on the same two fresh panels (1484 and 1485), reusing the waveform results
when a design survives unchanged. The budget is per search, not per family.

Compare the number of designs passing every required check, then worst
rated terminal THD and worst rated bridge IMD within family/seed pairs
where both designs pass. A lower training cost alone is not a win.

[Validation results](data/extended-depth.csv), 90 distinct picks. The 18
repeated searches reproduced every row through evaluation 1,536. All
picks passed the nine training conditions even when rechecked at 1,000
harmonics and 500 frequency points instead of 350 and 128.

| Budget | Objective | Passed /15 | Failed steady checks /960 | Missed peak sines /4,800 | Failed standard checks /960 |
|---:|---|---:|---:|---:|---:|
| 1,536 | A | 10 | 8 | 3 | 14 |
| 1,536 | E | 6 | 20 | 24 | 80 |
| 3,072 | A | 7 | 60 | 3 | 0 |
| 3,072 | E | 0 | 118 | 26 | 0 |
| 6,144 | A | 0 | 189 | 16 | 2 |
| 6,144 | E | 0 | 220 | 71 | 0 |

At 1,536 only four matched pairs passed both ways. E won two of four on
worst rated THD and two of four on worst rated IMD. No pairs qualified
at either larger budget. At 6,144 all 15 E designs and two A designs
missed at least one sine, including unresolved spectra. The separate
84% IMD probe also missed 38/960 cases for E and 2/960 for A.
[Training scores](data/extended-depth-convergence.csv) improved in the
last quarter of all 30 searches at every checkpoint, by a median 4.94,
2.79 and 0.50 dB respectively. More search improved those scores while
reducing the number of designs that worked on new loads.

**Delay and load interaction.** At 6,144 all 409 failed steady checks
were unstable, 407 with a loudspeaker. Every design failed on each fresh
panel separately, and each also failed the steady screen on both earlier
panels (1479 and 1480). Replaying just those 409 fresh failures, 395
remained unstable with nominal LC values, two with nominal delay (150 ns),
and none with pure resistance in place of the reactive load. These are
separate changes, each holding the other plant parameters fixed.

The training set includes 157.5 ns only with a resistor. As a [post hoc
check](data/extended-depth-delay.csv), change only delay to 157.5 ns on
the 8 Ω training speaker or open circuit. Either test flags 5/6, 20/20
and 30/30 of the picks with steady misses at the three budgets, plus four
picks that passed every original check. Screening and higher resolution
agree on these decisions. This identifies a missing training condition;
it does not establish how well a search with that condition will do.

### Does including maximum delay at open circuit fix the convergence problem?

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.global_depth --max-delay --out runs/experiments/max-delay
```

Repeat the extended search with a tenth condition: the candidate's LC
at nominal component values, open load and 157.5 ns delay. Keep the
150 ns open circuit too. Both constrain stability and operating limits
without contributing to THD, IMD or gain. Match the original starting
populations, budgets and panels 1484–1485. Since those panels informed
the choice of condition, compare both sets of 6,144-evaluation picks
again on 32 new loads (1486), without reselecting any design.

All 30 starts matched the previous experiment. All 90 checkpoint picks
passed the higher-resolution training screen and the 8 Ω training speaker
at maximum delay. On [the original two panels](data/max-delay.csv), all
5,760 steady checks passed. A design still has to pass standard distortion
and all five sustained sines on every load.

| Budget | Objective | Designs passing before → after /15 | Failed steady checks before → after /960 | Missed peak sines before → after /4,800 |
|---:|---|---:|---:|---:|
| 1,536 | A | 10 → 10 | 8 → 0 | 3 → 3 |
| 1,536 | E | 6 → 9 | 20 → 0 | 24 → 6 |
| 3,072 | A | 7 → 14 | 60 → 0 | 3 → 0 |
| 3,072 | E | 0 → 13 | 118 → 0 | 26 → 7 |
| 6,144 | A | 0 → 14 | 189 → 0 | 16 → 2 |
| 6,144 | E | 0 → 14 | 220 → 0 | 71 → 0 |

On [panel 1486 alone](data/max-delay-confirm.csv), adding the constraint
raised the pass count from 0 to 27 of 30 and reduced steady failures from
214 to 6 of 960. Across all 96 loads, 13/15 A and 14/15 E picks passed.
[All six remaining instabilities](data/max-delay-failures.csv) were on the
same three 4 Ω RC-shunted loads, for current A seed 1477 and ideal A seed
1476. Current E seed 1482 failed standard distortion on every load.
[Retesting the 4 Ω training shunt at 157.5 ns](data/max-delay-shunt.csv)
caught both unstable designs and two more broad A picks. This was a
post hoc test; the shunt was not added to the optimization.

Among 12 matched pairs passing all three panels, E improved worst rated
terminal THD in eight (median change −0.81 dB), but improved worst rated
bridge IMD in three (median +1.05 dB). A won both moderate metrics in all
12 pairs (median advantages 7.36 dB THD and 10.70 dB IMD). In the three
passing current-feedback pairs, E won both rated metrics each time. Its
seed 1483 design had the best worst-case rated terminal THD of all passing
picks: −110.95 dB over 480 sines, with worst rated bridge IMD −127.00 dB.

### Compute budget for joint searches

`joint_filter`, `single_depth`, `global_depth` and `delay_floor` batch the whole
deferred DE generation. A population of 32 on ten corners makes ten batched
scan calls, still testing all 320 design/corner combinations. The default is
CPU. For example, on shiro with the CUDA extra installed:

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt --extra cuda python -m experiments.global_depth --min-delay-ns 50 --workers 16 --gpu-workers 8 --out runs/experiments/global-delay
```

Each GPU worker owns a CUDA context; reduce this count on smaller devices.
After the picks are frozen the search processes exit and all CPU slots
become available for switching. Identical designs share validation results
within a panel. Longer driver simulations go first. Different reference paths,
amplitudes, observation ports or time windows still need separate tests.

Warmed screening replay on shiro (9800X3D, RTX 4070 Ti): first and last 32
rows of each of the three families × A/E × 25/50 ns on seed 1476, 768 rows
total. The scalar 16-process CPU path took 16.47 s, batched CPU 15.14 s,
and 2/4/6/8 GPU workers took 9.05/5.19/4.61/4.17 s. All feasibility decisions
matched the archived rows; maximum absolute cost difference was below 9e−9.
These are single warmed timings, not whole-run speedups. Changing backends
can still break close ties in an evolving population.

### Is the propagation-delay floor limiting performance?

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt python -m experiments.delay_floor --out runs/experiments/delay-floor
```

For quick iteration use one search seed (1476), 48 populations of 32
points and one new 32-load panel (1487). Reuse the six fixed 150 ns
[training picks](data/max-delay.csv) at the same 1,536-evaluation budget.
Run 24 new searches: broad, current and ideal × moderate (A) and rated
(E) × minimum nominal delay of 100, 75, 50 or 25 ns. All four ranges
include 150 ns. Keep the original Sobol controller and LC coordinates;
append a stratified log-delay coordinate with the same ranks at each floor.
The ceiling comes from fitting a +5% delayed edge into half a cycle at
400 kHz, the lowest permitted idle frequency. This is a necessary bound,
not a guarantee that shorter pulses at other duties will pass.

Scale all ten training conditions and all held-out delays relative to each
candidate's nominal value, including the maximum-delay open circuit. The
floor applies to nominal propagation delay, not to every tolerance draw:
a 50 ns pick can be tested at 47.5 ns. This models symmetric pure delay,
not dead time. Freeze the lowest-cost feasible pick before replaying the
same five 84% sines, moderate distortion checks and two IMD probes on each
load. Count a missing feasible pick as a failed search. A blank
`min_delay_ns` denotes the fixed control. One seed cannot separate a
hardware limit from search variance; use this pilot to choose follow-ups.

[Pilot results](data/delay-floor.csv). All 30 picks passed the ten training
conditions at higher resolution. The pass column requires steady stability,
standard bridge distortion and all five rated sines on every new load. The
THD column shows the lowest worst-case rated terminal THD among passes.

| Delay specification | Chosen nominal range (ns) | Passing picks /6 | Best rated THD (dB) |
|---|---:|---:|---:|
| Fixed 150 ns | 150 | 4 | −93.63 |
| ≥100 ns | 102.3–135.5 | 4 | −99.91 |
| ≥75 ns | 80.5–135.3 | 4 | −100.84 |
| ≥50 ns | 77.0–93.6 | 6 | −107.28 |
| ≥25 ns | 63.6–91.6 | 3 | −98.27 |

The 50 ns searches found five distinct designs (both broad objectives
selected the same one). All four matched pairs that passed with fixed delay
improved both rated THD and rated IMD with the 50 ns floor. The best THD
came from current E at 93.57 ns, with worst rated bridge IMD −118.66 dB.
That same design was legal in the 25 ns and 75 ns searches. Their weaker
results reflect the finite search, not a penalty for allowing faster hardware.

## Stage 1: equal-order baseline and physical sensitivity

`stage1.py` crosses eight families with **every total order 4–12** and
seeds 1490–1492. The two LC states count toward order; load states do not.
Each job starts from scratch with 32 Sobol points and uses 48 populations
(1,536 evaluations), including failed proposals. The 216 jobs therefore cost
331,776 evaluations. No winners from earlier experiments seed this study.

The families are constrained cascade, independent sections, broad pole/zero
ranges, ideal and leaky integration, separate current feedback, coupled states
with current taps, and hybrid. All drive the primary voltage path with the
voltage error. Hybrid exchanges an existing real voltage pole in the current
family for an origin pole, keeping the separate current path. At even orders
this consumes the only real voltage pole; at odd orders a real lead remains.
Equal order does **not** imply equal search dimension or identical bounds.
Compare independent and broad as alternative parameter ranges, not different
sensor topologies. The 384/768/1,152/1,536 cost history helps flag searches
still improving; a failure to find a feasible point is not proof none exists.

Optimize LC and nominal propagation delay (50 ns floor) with the same ripple
and gain penalties as the global delay study. Minimize the worst estimated
bridge excess over −110 dB THD (1 and 6 kHz at 50% and 84%) and −115 dB IMD
(19/20 kHz at 40% and 84% combined). Require 8–92% duty and 400–650 kHz idle.
The 11 training plants include open circuit **and** a plain 4 Ω resistor at
+5% delay, both at nominal LC. The maximum-delay RC shunt stays diagnostic.

`stage1_validation.py` freezes one minimum-cost feasible point per search.
At 500 frequency points and 1,000 harmonics on CPU it rechecks training,
24 new drivers (panel 1493) and nine diagnostic shunts. Four of these loads
(nominal 4/8 Ω and the first new driver of each rating) get switching tests.
A baseline pass requires all 35 non-stress screens, measured standard bridge
THD/IMD meeting their targets and complete tracking and finite results on
all four switching loads. Rated bridge distortion and worst 84% terminal THD
(1, 2, 3, 6, 7 kHz) rank performance; rated distortion is **not** another hard
pass threshold. This is a shortlist, not confirmation on unseen hardware.

```sh
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
# Select an available CUDA device before launching. Add --resume to continue.
uv run --locked --extra opt --extra cuda python -m experiments.stage1 --out runs/stage1 --workers 32 --gpu-workers 18
# Reuses completed per-pick checks. Run again after the last search if overlapping.
uv run --locked --extra opt python -m experiments.stage1_validation --out runs/stage1 --workers 26
uv run --locked --extra opt python -m experiments.physical --out runs/stage1 --workers 26
```

`physical.py` keeps orders with at least two passing seeds. Within each family
it prefers more passes, then lower median worst rated bridge excess, then
lower order. Also include the lowest repeatable order. Keep **all** passing
seeds of each selection. Add the single best passing terminal THD design
as an exploratory comparison if it is not already among those seeds.
No controller or delay is adjusted after selection.

The pilot compares ideal, 30 mΩ winding resistance, 10 mΩ series capacitor
resistance, both losses, one additional 10 MHz pole after the error summer,
and all three together. These are sensitivity probes, not part specifications.
The output and voltage feedback both use the actual terminal voltage
`v_C + ESR · C · dv_C/dt`, including instantaneous load conductance.
The added pole filters both signal and feedback; its phase lag is **in
addition** to the optimized pure delay. The 33-duty screen tests 4 and 8 Ω
at nominal delay plus open circuit and 4 Ω at +5%. For the combined case at
nominal 4 Ω, repeat five sustained terminal tones if the steady screen passes.
The shortest sampled steady pulse is a design input, not a guaranteed minimum
under transients. Minimality is checked on the original model, before adding
the bandwidth pole. No clipping, noise, dead time or active device limits are
modeled by these perturbations.

### Baseline results on dev

[216 searches](data/stage1.csv) → [186 feasible picks](data/stage1-validation.csv)
→ 64 baseline passes, 47 of which also passed all nine diagnostic shunts.
Nine of the 64 also met the standard numerical bridge targets at rated drive.
Independent voltage feedback at order 7 was the only family/order to do so
on every seed. No current sensor was needed for that result.

| Total order | Feasible searches /24 | Baseline passes /24 | Median feasible proposals /1,536 |
|---:|---:|---:|---:|
| 4 | 21 | 0 | 464.5 |
| 5 | 24 | 8 | 335 |
| 6 | 21 | 13 | 180 |
| 7 | 24 | 17 | 184.5 |
| 8 | 22 | 11 | 70 |
| 9 | 23 | 6 | 33 |
| 10 | 20 | 6 | 16.5 |
| 11 | 17 | 2 | 3.5 |
| 12 | 14 | 1 | 1 |

Only one proposal in the median order-12 search was feasible. This compares
what we found at equal cost, not each architecture's ultimate capability.
For a simpler reference, independent order 5 passed all three seeds, with
worst rated terminal THD of −103.90, −102.29 and −104.68 dB respectively.

### Physical design priorities

The [pilot](data/stage1-physical.csv) covered 25 frozen designs. All were
numerically minimal on the resistive and open plants. To separate numerical
failures from component sensitivity, `python -m experiments.physical --out runs/stage1 --workers 24 --confirm`
rechecked all 37 in-band misses with radius below one at 1,000 frequency
points and 4,000 harmonics. All 37 passed at this resolution. Counting those
rechecks, the number passing all four screens was 25 ideal, 25 with winding
resistance, 6 with capacitor ESR, 6 with both losses, 7 with the pole only,
and 23 with all three. The apparent improvement with all effects present
is fragile: ESR introduces phase lead and the extra pole introduces lag.

We then crossed 5/10/15 mΩ ESR with 8/10/12 MHz bandwidth at 30 mΩ DCR
for the independent order-7 trio, at the higher resolution. These are
**post-hoc sensitivity tests**, not a measured component distribution.
[Results including retries](data/stage1-physical-confirm.csv).

| Seed | L (µH) | C (µF) | Delay (ns) | Worst baseline terminal THD (dB) | Rated bridge THD / IMD (dB) | Perturbed screens /36 |
|---:|---:|---:|---:|---:|---:|---:|
| 1490 | 17.07 | 1.416 | 75.61 | −105.92 | −111.18 / −115.54 | 32 |
| 1491 | 16.17 | 1.682 | 107.73 | −106.94 | −115.80 / −116.21 | 35 |
| 1492 | 15.58 | 1.709 | 59.54 | −121.80 | −122.36 / −131.14 | 27 |

The central 10 mΩ / 10 MHz case passed all 12 screens. Away from it, all
nine instability misses were maximum-delay open circuits. Another five
misses exceeded 650 kHz on seed 1492. Start from **1491**, not the lowest
THD alone. Its single miss (5 mΩ, 8 MHz, maximum-delay open, radius 1.033)
remains a design blocker. Keep 1492 as a distortion benchmark.

The next realization should implement the five controller poles as two
biquads and a first-order section. Check the 13.75 kHz pole pair (Q 5.65)
and 60.64 kHz zero pair (Q 13.37) of 1491 against component tolerances and
internal headroom. Fit measured capacitor impedance and active path phase
**independently**; do not count phase already in measured propagation delay
twice. Optimize with the low-ESR / slow-path open corner and high-ESR /
fast-path loaded corner, then reserve fresh drivers for switching, startup
and overload checks before treating any result as buildable.

[Stage 2 research proposal](stage2.md): search physical realizations and
clipping recovery together, with a matched retrofit control.

[Component generation experiments](generation.md): exhaustive passive RC graphs,
delay construction, one-amplifier coverage and switchable growth. Stage 1 is
a benchmark only, not a source of candidates.

[Generator follow-up](generation-followup.md): delay margin, behavioral diversity,
and performance-directed growth with actual clip transitions.

[Active-RC synthesis and pruning](active-search.md): five archive policies, one to
six active channels, joint-load refinement and frozen switching measurements.

[Loaded RC graphs and recovery](loaded.md): real output loading, stricter screening,
continuous distortion objectives and a paired test of recovery-time pressure.

[Matched evolutionary comparison](evolution.md): four search policies from identical
random starts, including electrical diversity, local sizing and near-miss parents.

[From-scratch component study](scratch.md): 32 isolated populations, randomized
pin wiring, no starting circuits, donors or score archives.

[Component graph pilot](parts.md): evolve actual R, C and switched connections
at amplifier, comparator and detector pins, including independent starts.

[Variable controller wiring](mesh.md): compare ordinary and topology-diverse
selection with coupled sections, parallel paths and a matched cascade control.

[Cross-connected controllers](graph.md): evolve RC returns, sensing and reference
wiring at 500 kHz; compare matched feedback loops with direct and error drive.

[500 kHz challenge](challenge.md): compare a hard carrier window with a target and
an in-band reserve, then require the same window and recovery checks from both.

[Large fixed-priority synthesis study](study.md): compare retrofit, retained-path
and free recovery topologies at 2–6 physical channels with a common hardware model.

[Fixed priorities and autonomous recovery](priorities.md): the schedule comparison
is archived. New searches use fixed parent and implementation rankings.

[Paired operating configurations](paired.md): recovery-first growth and crossover,
shared versus dedicated hardware, single-mode recovery scans and forced handoffs.

[Multimode search and clip recovery](multimode.md): optimize the intended orbit without
scoring alternatives, then test a switched comparator tap on the same finalists.

[Carrier freedom and output damping](carrier.md): matched frequency-window and
circuit searches, smoothness checks, damping losses and switching replay.

## Convergence on a fixed plant

```sh
# First checkpoint on CPU. Use a new output directory.
uv run --locked --extra opt python -m experiments.convergence --out runs/experiments/pilot --budget 512
# Full study on a CUDA machine. Add --resume after interruption.
uv run --locked --extra opt --extra cuda python -m experiments.convergence --out runs/experiments/convergence --backend cuda
# Rebuild the reports from a run directory without simulating.
uv run --locked --extra opt python -m experiments.convergence --out runs/experiments/convergence --report-only
```

Compare Sobol, NSGA-II, MOEA/D and CMA-ES at total orders 3, 6 and 10,
with seeds 229–233. All four methods start from the same 128 designs for a
given order and seed. Checkpoints at 512, 2,048, 8,192 and 32,768 evaluations
extend each trajectory instead of starting independent runs. The full study
costs 1,966,080 screening evaluations plus verification. Keep the backend
and run configuration fixed when resuming.

CUDA schedules four independent searches by default. Use `--workers 1`
for comparable single-run timings or a smaller VRAM budget. CPU runs
stay serial. Changing worker count on resume does not invalidate checkpoints.
Budgets still run in sequence. The time columns measure elapsed time per
search, including contention; don't sum them or compare rates across
different concurrency settings as if they measured dedicated GPU time.

- Use the restricted post-filter voltage family from the [order-10 pilot](../docs/search-results.md#order-10-robustness-study),
  30 µH, 680 nF, 4 Ω and 150 ns delay. This measures search efficiency
  within one family, not the limits of arbitrary transfer functions.
- Require 400–600 kHz idle, a valid converged branch over 5–95% duty and
  local stability with spectral radius ≤0.98 over 10–90% duty.
- Maximize the minimum 20 Hz–20 kHz loop gain over 10–90% duty. Minimize
  `max(THD_dB + 110, IMD_dB + 115)`. A nonpositive result meets both targets.
  THD uses 1 and 6 kHz at 0.25 and 0.50 peak; IMD uses 19 + 20 kHz at
  0.15 and 0.20 peak per tone. Both use a 22 kHz bandwidth.
- Recheck up to six diverse front members adaptively. Run a switching
  simulation on the passing member with the largest individual dominated
  volume. `on_target` checks carrier amplitude and switching behavior;
  it does **not** mean the distortion targets or overload tests passed.

`convergence.csv` records every budget/order/seed/method, including estimated
excess at fixed gain floors and best gain at the distortion targets. `nan`
means no qualifying point. `summary.csv` groups seeds, reports hypervolume
spread and verification survival, and gives incremental hypervolume per
hour of screening elapsed time (not GPU kernel time). Hypervolume uses
fixed scales from −40 to +50 dB excess and 65 to 15 dB gain. A design can
exceed the favorable scale endpoint, so volume can exceed one.
`finalists.csv` pairs each switching measurement with **that candidate's**
adaptive estimate and reports startup and clipping separately. A positive
`difference_db` means the estimate was optimistic.

## Does the distortion estimate rank finalists correctly?

**Don't verify just the estimated winner.** In 60 completed searches, that
choice came within 1 dB of the lowest simulated distortion score in the
sample only 5 times. The median loss was 8.07 dB, the worst 18.42 dB.
This compares models, not hardware. A score is the worse of the THD and IMD
margins defined above; lower is better.

[Paired data (CSV, gzip)](data/ranking.csv.gz) · [Runner](ranking.py)

```sh
# Rebuild metrics.csv and the figure from the published data. No simulation.
mkdir -p runs/experiments/ranking
gzip -dc experiments/data/ranking.csv.gz > runs/experiments/ranking/pairs.csv
uv run --locked --extra opt --extra plot python -m experiments.ranking --out runs/experiments/ranking --plot

# Or repeat the simulations from a complete convergence directory, in a new output directory.
# Separate processes keep the CPU switching solvers independent. CUDA is for adaptive checks.
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt --extra cuda \
  python -m experiments.ranking --out runs/experiments/recheck --runs runs/experiments/convergence --workers 10 --backend cuda
```

The runner reads the 256 batches of 128 in each search, not just the last
population. `index` is the zero-based position in that sequence. Use `--resume` to skip completed per-search CSVs from the same source and backend. Of 2,231 distinct search/index records across both tests,
all passed the switching signal checks. Adaptive checks at 1,500 harmonics
rejected 45 below the idle frequency floor, all order-3 CMA-ES. We retained
the failures in the file but excluded them from rankings.

### Matched sample (`sample=1`)

For each method, seed and order at 32,768 evaluations, deduplicate feasible
objective pairs. Pick up to 16 Pareto designs, including the two extremes
and largest individual hypervolume, then spread by farthest distance.
Fill to 32 with nearest dominated neighbors of those picks, taking turns
and using the same fixed objective scales. This deliberately tests close
competitors, not a random population or all 1.97 million designs.

Rank the 1,910 surviving pairs **within each search**. Compare adaptive
estimates with switching distortion at the same output levels, keeping
adaptive gain fixed. Recall is the fraction of the simulated best tenth
found in the estimated best quarter (round counts up). Regret is the dB
lost by selecting the estimated minimum instead of the simulated minimum.

| Order | Median Spearman ρ | Median Kendall τ | Median recall | Median regret | Estimated / simulated / common Pareto members¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | .443 | .450 | 38% | 9.77 dB | 414 / 253 / 253 |
| 6 | .287 | .212 | 13% | 6.58 dB | 344 / 198 / 176 |
| 10 | .568 | .514 | 50% | 5.65 dB | 323 / 179 / 166 |

¹ Counts sum 20 separate sampled fronts per order. In 17 of 60 searches,
the lowest simulated score belonged to a design dominated on the original
screen. Keep some of those neighbors when investigating a new family.
Replacing screen estimates with adaptive ones changed ρ by at most .0033.
More accurate harmonic solutions alone didn't repair the ranking.

![Order 10, seed 229: sampled estimates and switching results. Lines connect nondominated designs.](plots/ranking.png)

For order 10, median ρ across five seeds was .809 for NSGA-II and −.886 for
CMA-ES. In the right panel, CMA-ES index 32462 looked 35.65 dB better than
21646 but simulated 9.55 dB worse. Increasing the measurement window from
16 to 64 cycles, settling from 1 to 4 ms and harmonics from 1,500 to 3,000
changed both combined scores by less than .001 dB. This is a failure of the
estimate in that region, not evidence against CMA-ES as an algorithm.

### Full-front shortlist check (`top` and `spread`)

Use **all original screen-front members** to choose two shortlists before
reading any switching results: up to eight lowest estimated scores versus
up to eight spread by `Front.shortlist` (largest individual volume, then
farthest first). Short fronts cost both methods the same. No replacements
for failed checks. This second comparison overlaps the matched sample; it
is not an independent replication.

- At 446 picks per policy, spreading yielded at least one feasible design
  in 60/60 searches versus 55/60. The five empty lists failed the idle floor.
- Among the 55 with survivors on both lists, spreading improved the best
  simulated score in 40, tied within .01 dB in 11 and lost in four. Median
  paired improvement: 5.27 dB. Verified hypervolume improved in 50/60.
- Start with eight spread checks at the final budget. For close decisions,
  check more designs and include dominated neighbors. In the matched sample,
  up to eight spread adaptive-front checks got within 1 dB in 46/60 searches;
  up to 16 did so in 54/60. These are shortlist sizes, not evidence for a
  particular interval between checks during evolution. Recovery remains a
  separate test, not a filter on the distortion comparison.

## Search objectives and cheaper switching checks

Rebuild the report from [saved per-stimulus scores](data/ablation.csv.gz)
without running any simulations:

```sh
uv run --locked --extra opt python -m experiments.ablation_report
```

The comparison score is the worst switching-simulated distortion relative
to its target: `max(THD_dB + 110, IMD_dB + 115)`. Lower is better. Zero or
below meets both targets. This measures intrinsic distortion on the
nominal 4 Ω plant, not recovery or performance in hardware.

### Which objective should drive the search?

60 fresh NSGA-II searches: four objective sets × total orders 3, 6 and 10 ×
seeds 229–233. Each gets 16 populations of 128 (122,880 screens in total),
starting from the same Sobol population for a given order and seed. The
plant, voltage-feedback parameterization and constraints match `study()`.
All objectives are calculated for diagnostics, but the algorithm sees only
the assigned objectives. DC nonlinearity is the peak residual from the
5–95% duty linear fit; gain and modulator gain ripple use 10–90% duty.
The feedback DC normalization is fixed in this search family.

Each search supplies eight candidates twice. **Own** spreads them across
that search's front. **Common** rebuilds a gain/estimated-distortion front
from all feasible screens first. For either policy, fill a short front by
descending gain. Thus gain alone selects its eight highest-gain designs
under Own. The two policies share evaluations: all 752 selected rows passed
adaptive checks at 1,500 harmonics and switching checks. No failed candidate
was replaced. The table gives the median across seeds of the best full
six-test score on each shortlist, in dB (Own / Common).

| Objectives | Order 3 | Order 6 | Order 10 |
| --- | ---: | ---: | ---: |
| Gain only | +28.08 / +17.07 | +7.72 / −1.91 | −10.11 / −19.74 |
| Gain + estimated distortion | +16.67 / +16.67 | −2.08 / −2.08 | −20.96 / −20.96 |
| Gain + DC nonlinearity | +27.11 / +17.20 | +6.85 / −1.48 | −11.05 / −18.69 |
| Gain + gain ripple | +27.01 / +16.94 | +8.05 / −0.42 | −12.38 / −20.97 |

The estimate was useful for **shortlisting**. With Common the differences
between searches shrank substantially. Five seeds and one search algorithm
do not establish which objective set explores the space best. The report
also evaluates all fronts against the same switching score and gain scales;
the best gain and best distortion need not come from the same candidate.

### How short can the measurement be?

The reference uses 16 coherent cycles per stimulus after a 1 ms ramp and
1 ms settling time: 1 and 6 kHz at 0.25 and 0.5 peak output, and 19+20 kHz
at 0.15 and 0.20 per tone, 22 kHz bandwidth. For IMD a cycle is one 1 ms
beat period. We repeated all six tests at 2, 4, 8 and 16 cycles on the 752
fresh selections and eight previously verified rows per convergence search
(480 rows spanning estimated rank). The latter reproduce the original
scores to within 0.01 dB.

Choose one or two stimuli by minimizing mean selection loss on the older
searches with seeds 229–231. The choices are high-level IMD alone or with
high-level 1 kHz THD. In the larger sweep the lower amplitudes never set
the worst score, so we also tried keeping all three high-level stimuli.
The following exploratory comparison uses seeds 232–233: 48 shortlists of
eight (older samples and fresh Own lists). Loss is the penalty relative to
the best full score in that same shortlist, not the absolute score error.

| Tests and cycles | 95th percentile absolute error | Worst selection loss | False passes / 384 |
| --- | ---: | ---: | ---: |
| Six × 2 | 6.20 dB | 7.95 dB | 0 |
| Six × 4 | 0.033 dB | 0 | 0 |
| Six × 8 | 0.003 dB | 0 | 0 |
| IMD × 4 | 12.99 dB | 16.41 dB | 18 |
| 1 kHz + IMD × 4 | 2.66 dB | 1.50 dB | 8 |
| High levels, 2 / 8 / 2 | 0.026 dB | 0.17 dB | 0 |
| High levels, 4 / 8 / 4 | 0.008 dB | 0 | 0 |

Finally, run **only 2 / 8 / 2** on the remaining 1,430 feasible matched
rows in the ranking dataset. These are different candidates from the same
60 searches, not independent new topologies. Against their saved reference
scores: 0.070 dB 95th percentile error, 0.769 dB maximum, zero pass/fail
changes and 0.165 dB worst selection loss. Use this as a fast filter;
recheck finalists with all six stimuli. The script reports sums of timed
measurement calls, excluding shared response calibration and recovery.
On the fresh order-10 sample the median fell from 1,119 to 236 ms on shiro
(ten processes); the late sample ran on a different host.

### Reproduce from scratch

Use fresh subdirectories. `runs/experiments/convergence` is the 32,768-screen
convergence checkpoint tree. `--extract` only prepares inputs. The checks
skip completed per-search CSVs only with `--resume`. Limit CPU threads per process.

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --locked --extra opt --extra cuda python -m experiments.formulations --out runs/experiments/audit/pilot --backend cuda
uv run --locked --extra opt --extra cuda python -m experiments.stimuli runs/experiments/audit/pilot --backend cuda --workers 10
uv run --locked --extra opt python -m experiments.stimuli runs/experiments/audit/late --extract runs/experiments/convergence
uv run --locked --extra opt python -m experiments.stimuli runs/experiments/audit/late --workers 10
uv run --locked --extra opt python -m experiments.stimuli runs/experiments/audit/holdout --holdout --extract runs/experiments/convergence
uv run --locked --extra opt python -m experiments.stimuli runs/experiments/audit/holdout --workers 10
uv run --locked --extra opt python -m experiments.ablation_report runs/experiments/audit
```

## GPU efficiency on shiro

Use an otherwise idle NVIDIA GPU with an NVML board-energy counter. These
experiments do not write to the convergence study. A worker is a Python
thread with its own nonblocking CUDA stream, not a separate GPU context.

```sh
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=8
uv run --locked --extra opt --extra cuda python -m experiments.gpu_efficiency runs/experiments/convergence
uv run --locked --extra opt --extra cuda python -m experiments.gpu_efficiency --live --order 10
```

The first command replays NSGA-II generations 63 and 64 for seeds 229–232,
twice per configuration after warmup. It checks feasibility and all saved
measurements against the original checkpoints outside the timed region.
`pipeline=1` uses two workers but serializes scans, so only CPU work can
overlap the next scan. `--precision mixed` uses socd's existing guarded
edge-sign search. The second command runs eight independent four-generation
NSGA-II searches, including archive and checkpoint writes to a temporary
directory. It checks every population against the serial search. Neither
benchmark includes adaptive or switching verification.

On a multi-GPU host, set `CUDA_VISIBLE_DEVICES` to the chosen GPU's UUID.
The energy meter follows the active CUDA device by PCI bus ID. Use
`--workers 2 4` to omit the eight-stream trial (serial always runs), and
`--workspace-mib 1024` to vary the budget per worker. This is not a bound
on total memory: tables, temporary buffers and CuPy's allocator coexist.

RTX 4070 Ti, Ryzen 7 9800X3D, double precision, 128 candidates per batch.
Entries are candidates/s; energy is GPU board energy, excluding the host.

| Workload | Serial | Pipelined | 2 streams | 4 streams | 8 streams | mJ/candidate, serial → 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Order 3 replay | 1,322 | 1,536 | 1,483 | 1,542 | 1,509 | 74 → 71 |
| Order 6 replay | 675 | 745 | 764 | 776 | 767 | 137 → 129 |
| Order 10 replay | 406 | 451 | 463 | 470 | 464 | 209 → 196 |
| Order 10 live | 553 | — | 622 | 659 | 658 | 169 → 157 |

The early live generations and late replays have different populations and
branch counts. Compare columns within a row. Treat small differences as
noise. Two to four independent searches are a useful starting point.

A second live run gave 555, 621, 649 and 665 candidates/s respectively.
In both live runs, concurrent searches produced the same candidate coordinates
as serial searches. Test more seeds and larger budgets before treating the
small throughput difference between four and eight workers as significant.

On one fixed order-10 population (seed 231, generation 64), comparing
`25e8ef3` with `ffe39c4` on the idle machine, the average interval between
starts of successive warmed scans dropped from 528 to 317 ms. The fraction
with a kernel executing rose from 56% to 87% even **without** concurrency.

For profiling, run the first Python command under `nsys profile --sample=none
--cpuctxsw=none --trace=cuda,nvtx --export=sqlite` with `--repeats 1`.
Each timed region has an NVTX label. Kernel busy fraction is the union of
kernel intervals divided by elapsed time; overlapping streams count once.
On the order-10 replay it rose from 85% to 95% with four workers. One serial
batch took 317 ms: 161 ms refining brackets and checking waveforms, 86 ms
building responses, 15 ms summing edges, and 0.32 ms in CUDA copies. This
is not achieved SM occupancy or a measurement of DRAM saturation. Nsight
Compute counters were restricted on this machine.

A separate prototype used scaled FP32 complex products for the initial
response, a magnitude guard, and fresh FP64 evaluations at uncertain signs
and bracket endpoints. It passed the replay checks but is **not** a solver
option. At order 10 the response kernel saved 26 ms and the FP64 rechecks
cost 24 ms extra per batch. Four-worker throughput changed from 483 to 487
candidates/s versus existing mixed precision. The same experiment helped
orders 3 and 6 more (1,543 → 2,319 and 803 → 890). These tests cover only
the fixed post-filter family; they do not establish reliable bracketing on
arbitrary feedback paths.

### FP64 refinement trials

On five late NSGA-II populations per order, CUDA events measured the
following median time in `refine` per 128 designs (first batch excluded):

| Variant | Order 3 | Order 6 | Order 10 |
| --- | ---: | ---: | ---: |
| Existing kernel, 8 guarded secant steps | 21.6 ms | 82.8 ms | 156.5 ms |
| Allow 16 guarded steps before bisection | 21.5 ms | 78.3 ms | 145.9 ms |
| Unroll products for exactly 8 zeros and 10 poles | — | — | 144.6 ms |

The last variant assumed unpadded root arrays and specialized both the
response and refinement kernels. It reduced order-10 wall time from 312
to 289 ms. It cannot be applied blindly to padded populations. Both trials
passed replay tolerances, not a proof of identical optimization trajectories.
Cutting secant steps to four made refinement slower and failed replay checks.
More aggressive register limits, staging roots in shared memory, skipping
zero weights and unrolling waveform evaluation gave no material improvement.

For attribution only, stopping after bracket refinement took 87 ms at
order 10. Omitting just the waveform Horner loop took 113 ms. These disabled
checks change the result and compiler optimization, so the numbers are
indicative, not additive. Neither shortcut belongs in a real screen. No
kernel or precision changes were applied when resuming the convergence study.

## First two checkpoints (RTX 4070 Ti)

[Per-run data](convergence-2048.csv) · [Paired finalist checks](finalists-2048.csv).
Five seeds per cell. Each entry is median **screen hypervolume at 512 →
2,048 evaluations** followed by the number of selected switching simulations
meeting both distortion targets at 2,048.

| Order | Sobol | NSGA-II | MOEA/D | CMA-ES |
| --- | --- | --- | --- | --- |
| 3 | .186 → .190 · 0/5 | .191 → .193 · 0/5 | .191 → .192 · 0/5 | .192 → .197 · 0/5 |
| 6 | .293 → .351 · 0/5 | .334 → .484 · 3/5 | .380 → .489 · 3/5 | .379 → .491 · 2/5 |
| 10 | .290 → .436 · 2/5 | .284 → .879 · 5/5 | .356 → .818 · 5/5 | .396 → .741 · 5/5 |

At 2,048 evaluations order-10 NSGA-II had the largest median screen
hypervolume, but MOEA/D had the best median switching excess (−21.9 dB vs
−17.9 dB). The order-3 CMA-ES finalists were about 28 dB worse than their
estimates at the median. Adaptive convergence checks numerical resolution,
not the validity of the distortion approximation.

All 60 selected designs started successfully at that budget. Both overload
polarities recovered within 3 ms for 20/20 order-3, 1/20 order-6 and 0/20
order-10 selections. These are nominal model trials with a test reference
path, not hardware results or proof that an architecture cannot recover.
One switching check per front cannot establish ranking accuracy across the
whole front. These preliminary checkpoints do not establish convergence.

## Faster switching tests and a slew-aware estimate

Run `uv run --locked --extra opt python -m experiments.dynamic`. This
recomputes the estimates, **not** the switching measurements. Add
`--remeasure` to run all nine tone measurements per row again.

[tones.npz](data/tones.npz) contains the original unit-cube coordinates
(zero-padded on the right), group IDs and nine scores per row, in dB
above the THD or IMD target. First come the three high-level two-cycle
tests (1 kHz, 6 kHz, IMD), then all six 16-cycle tests in
`stimuli.TONES` order. The reference score is the maximum of the last six.
The 480 `late` and 1,430 `holdout` rows split the same 60 searches;
the 752 `pilot` rows come from the 60 separate objective-ablation searches.
This is a comparison within existing shortlists, not a new optimization.

### Switching cost and leakage

On an Apple M5 Pro, warmed single-worker median milliseconds per candidate
over eight late designs per order (seed 229, four methods, rows 0 and 5):

| Order | Three tests, 2/8/2 cycles, before → after | Full verification, before → after |
| --- | ---: | ---: |
| 3 | 99 → 19 | 409 → 74 |
| 6 | 128 → 27 | 570 → 115 |
| 10 | 193 → 49 | 865 → 266 |

The baseline is b88167f. Both columns include idle identification. Full
verification includes recovery checks. The new code reuses one idle
selection, advances well-conditioned direct-reference models in diagonal
coordinates and uses shorter Taylor expansions on short matrix intervals.

Against 32-cycle high-level scores on the 160 late order-10 rows,
the two-cycle 95th-percentile absolute error fell from 10.68 dB (Hann)
to 0.0021 dB (quartic endpoints with odd bin offsets). Even at 16 cycles,
replacing Hann shifted one score by 0.044 dB. The older ablation and
ranking tables above describe the old window. Across all 2,662 rows the
new **2/2/2** test changed no target decisions or within-group winners
versus all six 16-cycle tests. Maximum score error was 0.769 dB: one
design was limited by the omitted *lower* IMD level. The maximum error
comparing the same three stimuli was 0.0064 dB. Individual lines and
stimuli can be less accurate than the maximum score.

### First-order correction for moving modulation

The static estimate assumes the carrier waveform adjusts instantly as
modulation m changes. A slowly varying carrier has an additional threshold
offset K(m) dm/dt. We compute K from the feedback model, **without fitting**
the measured distortion. With carrier phase centered on the positive pulse,
write β = nπ(1+m)/2, a = 4 sin(β)/(nπ), and H = delayed feedback evaluated
at s = jnω, where ω is the switching angular frequency. Define D(Y) as the
sum of sin(β) Im(Y) and C(Y) as the sum of cos(β) Re(Y) over harmonics.
Primes on H differentiate with respect to s.

- Frozen edge equality D(aH) = 0 gives dω/dm = −2 D(a' H)/D(S),
  where a' = 2 cos(β) and S = jn a H'.
- To first order in rate, filtering a moving harmonic adds
  T = a' H' + jn a H'' (dω/dm)/2 per unit dm/dt. The two terms come
  from the changing pulse width and carrier phase curvature.
- Adjust the frequency to retain equal edge voltages:
  K = C(T − S D(T)/D(S)). Add K(m) dm/dt to the static residual
  **before** taking its audio spectrum. The code uses microseconds
  consistently for all derivatives and tapers the high carrier terms.

On the 1,430 held-out rows, each entry below is a median rank correlation
within 20 shortlists, or the worst loss versus choosing the switching-best
member of that same shortlist. Lower loss is better.

| Order | Spearman, static → slew | Worst selection loss, dB | Slew absolute error, 95th percentile |
| --- | ---: | ---: | ---: |
| 3 | .465 → .997 | 10.14 → .07 | .26 dB |
| 6 | .297 → .995 | 22.43 → .33 | .90 dB |
| 10 | .587 → .995 | 17.82 → .59 | .86 dB |

The slew estimate selected within 1 dB in 60/60 holdout groups (static:
4/60) and 60/60 separate pilot groups. It still changed 18 holdout target
decisions, all order 6. Substituting an amplitude-dependent gain or
feeding predicted products through one linearized correction barely
changed rankings. Computing K at 64 carrier terms took about 3–7 ms per
128 rows on the same CPU, excluding the shared scan and audio FFTs.

This prototype assumes the study's relative-degree-two voltage feedback,
nominal load, selected mode and small audio-to-carrier frequency ratio.
It is not the library default. Check different architectures and designs
optimized against K itself before relying on it; neither the estimate nor
the switching reference validates physical hardware.

### Third-order correction and fresh searches

The sole estimator in `socd.sim` extends the first-order experiment above
through [third order in modulation rate](../docs/distortion.md#slew-correction).
The `third` line of `experiments.dynamic` evaluates this implementation on
the same duty grids and 2,662 saved switching scores. It selected the
switching-best member in every subgroup. The worst absolute error was
0.224 dB. There was one target disagreement: −0.011 dB predicted versus
+0.006 dB simulated. These are development data; use the fresh searches
below to assess generalization.

```sh
# Recompute the report from data/slew.csv.gz, without simulating.
uv run --locked --extra opt python -m experiments.slew_search

# Regenerate the two datasets. The paths must be new. Omit --backend cuda
# and --extra cuda for CPU. Shortlisted switching tests always run on CPU.
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2
uv run --locked --extra opt --extra cuda python -m experiments.slew_search --out runs/experiments/fresh.csv --run --backend cuda --workers 8
uv run --locked --extra opt --extra cuda python -m experiments.slew_search --out runs/experiments/retest.csv --retest runs/experiments/fresh.csv --backend cuda --workers 8
```

Eight feedback families: restricted voltage at orders 6 and 10, mixed at
order 6, plus parallel current, bridge, integrating, coupled-integrator and
parallel-voltage paths (see `SPACES` in `slew_search.py`). Each ran NSGA-II
and CMA-ES for seeds 941 and 942 with **both** search objectives: loop gain
paired with either the static or the slew distortion score. That's 64 runs
of 12 × 64 candidates. Each front supplied up to 12 diverse finalists.
We scored every finalist with both models, rechecked feasibility adaptively
at 1,500 harmonics, and compared against 16-cycle switching simulations.
The score is the worse of THD + 110 dB and IMD + 115 dB, not the error of
every spectral line. A miss means choosing a worse simulated score from
the same shortlist. Singletons don't count as choices.

| Test | Screen estimator | Median / p95 absolute error (dB) | Target disagreements | Misses | Worst selection loss (dB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Static | 3.013 / 18.609 | 48 | 31/60 | 18.49 |
| Original | Slew | 0.003 / 0.016 | 0 | 0/60 | 0 |
| Retest | Static | 0.708 / 6.169 | 1 | 12/113 | 3.16 |
| Retest | Slew | 0.007 / 0.025 | 0 | 1/113 | 0.009 |

Original: 389 of 391 rows passed adaptive checks at 4 Ω with the six
standard tests. Retest: **same coordinates, no retraining** at 3 and 6 Ω
with THD at 3 and 7 kHz (0.65 peak) and IMD at 17/19 kHz (0.30 per tone),
22 kHz bandwidth. Of 782 rows, 635 passed adaptive checks. Eight of those
lacked finite screen estimates, leaving 627 paired rows. Missing estimates
aren't ranked. All switching tests remained on target by the carrier-level,
rate and gap checks. This is neither an overload test nor hardware validation.

Better ranking didn't guarantee better exploration. At equal evaluation
counts, switching-verified shortlist hypervolume (simulated distortion and
adaptive gain, same scales) improved in 20 of 32 paired runs, tied in two
and declined in ten. Median improvement was 0.0017. At 128 late-stage rows
per batch, the median CUDA screen including all six estimates took 97 → 149,
192 → 245 and 318 → 377 ms at orders 3, 6 and 10 respectively (RTX 4070 Ti,
warm, eight repeats, before optimization). This comparison used the original
16-period verification protocol; new runs use the adaptive windows below.

### One estimator and one switching protocol

The simulator always applies the third-order correction. For a population
on a shared duty grid, it precomputes the spline-to-spectrum projection,
so each stimulus needs a contraction over the duty knots rather than a
new interpolated waveform and FFT per candidate. Disjoint blocks of rows
share the carrier weights and run on CPU threads. No new CUDA kernel is needed.

Warmed medians on shiro (Ryzen 9800X3D, RTX 4070 Ti): 128 late-stage
candidates per batch, all six stimuli, before → after optimization of
the **same slew estimator**. Screen includes characterization on CUDA.
Switching is CPU time per candidate, including recovery checks.

| Order | Estimate alone (ms) | Screen (ms) | Switching, 16 → previous 4/8 periods (ms) |
| --- | ---: | ---: | ---: |
| 3 | 55.1 → 7.7 | 147 → 99 | 126 → 63 |
| 6 | 58.5 → 8.4 | 245 → 195 | 203 → 95 |
| 10 | 63.3 → 9.4 | 377 → 321 | 468 → 225 |

NSGA-II and CMA-ES (seed 941, 12 × 128 evaluations per order) retained
the same feasible counts and front sizes. Repeating the 64 searches
above recovered the same 60/60 shortlist winners and the held-out retest
still missed once by 0.009 dB.

### Minimum switching measurement time

We compared three minimum durations against the saved 16-period measurements
on all 2,662 designs. Each test used `max(2, ceil(seconds * base_hz))` whole
periods after ramp and settling. The common frequency of 19/20 kHz is 1 kHz.
All six stimuli were retained. The score is the worst excess over the THD
and IMD targets, not the worst error on any individual stimulus.

| Minimum | Periods at 1 kHz / 6 kHz / IMD | Absolute score error p95 / max (dB) | Largest individual error (dB) |
| --- | --- | ---: | ---: |
| 0.5 ms | 2 / 3 / 2 | 0.000028 / 0.0038 | 0.0473 |
| 1 ms | 2 / 6 / 2 | 0.000008 / 0.0038 | 0.0074 |
| 2 ms | 2 / 12 / 2 | 0.000007 / 0.0038 | 0.0074 |

None changed a pass/fail decision or the within-group ordering in any of
180 groups. We chose **0.5 ms**. On an Apple M5 Pro, median full verification
time including recovery checks (16 late designs per order) fell from 39.7 to
31.8 ms at order 3, 63.5 to 52.2 ms at order 6 and 147.8 to 118.5 ms at
order 10 versus the previous 4/8-period rule.

Recheck the default against the saved reference with
`uv run --locked --extra opt python -m experiments.dynamic --check-windows`.
These results concern this set of models and tones, not hardware accuracy.
