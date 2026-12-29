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
