# Active-RC synthesis: when is a more complex circuit worth keeping?

These CPU experiments on shiro used **226,560 component proposals** across four searches. They start from new physical circuits. The previous optimizer, Stage 1 data and controller designs are not inputs. The [generator follow-up](generation-followup.md) motivated using the same delay on all loads and always allowing intrinsic recovery.

**Result:** retain a small exploration reserve for seemingly redundant structures, but prefer simpler implementations. In ten unpruned runs, eight winners descended from at least one initially dominated proposal. Hard pruning still produced competitive independent solutions. Increasing channel count alone did not reach the project's −110 dB THD / −115 dB IMD targets.

## What was built

[active_rc.py](active_rc.py) assembles physical state equations for a ±1 bridge, a 30 mΩ series resistance, an LC output filter (29–43 kHz, 2.5–7.5 Ω characteristic impedance) and one to six non-inverting 40 MHz GBW, 100,000 DC gain channels. The first plus input senses the terminal; each subsequent plus input senses the previous output. The comparator subtracts the reference from the last output. Each stage also returns its lower leg to the **reference**, not ground, so the reference drives the internal states. For a stage output y the model is y′ = 2π GBW (v+ − v− − y/100000). No ideal transfer functions are fitted.

| Symbol | Feedback element | Lower leg | Other connection |
|---|---|---|---|
| L | Rf | Rg in series with C | lead |
| F | Rf in parallel with C | Rg | low-frequency shelf, pole 316 Hz–100 kHz |
| H | Rf in parallel with C | Rg | high-frequency sizing range, 100 kHz–2.51 MHz |
| R | Rf | Rg | resistive gain |
| B | as F | Rg | extra resistor from following F output to minus |

H and F are the same topology with different bounds. The first search does not use H. The resistance ratio is logarithmic; the geometric mean is fixed at 10 kΩ. A B return adds a resistor, not a state. The budget counts active channels separately from physical state order: two LC states plus one op-amp pole per channel plus one state per compensation capacitor. Thus LFLL has ten states, **not** ten independently placed compensator poles. Some candidate capacitors are only a few pF. This is an ideal linear device model beyond the finite pole and gain, without amplifier saturation, parasitic loading, noise, slew limits or switch charge injection.

Optional protection switches 1 kΩ across each F/B feedback resistor during an over-range reference step. It changes conductances without resetting states. Normal and switched configurations must pass at the same delay. The switched test assumes an instantaneous reference-window detector for these two-level inputs, not a qualified detector for arbitrary signals. The no-switch case competes directly.

## 1. Five pruning policies

[Search](parsimony.py) · [history and lineage](data/parsimony.csv) · [switching results](data/parsimony-check.csv)

Ten paired seeds (2110–2119) per arm, 84 batches × 32 proposals per run. An independent stream per seed and step gives identical initial batches and fresh restarts across policies. Inherited edits perturb shared physical coordinates; structural moves append or change channels, change local returns or toggle protection. E can remove a noninitial channel and refit the remaining coordinates. A fresh batch enters every eighth step after the eight independent starts. There are at most 16 eligible parents. The budgets match attempts, not wall time or number of expensive solves.

The guarded multi-load delay proposal and fast screen check 4 Ω, 8 Ω and open circuit over sampled duties. Rank survivors by projecting the DC comparator error onto the third harmonic at 0.5 and 0.84 peak. **This proxy only shortlists** up to four candidates per batch. Use the simulator's slew-corrected estimate on 4 Ω for 1 kHz at 0.84, 6 kHz at 0.5 and 0.84, and 19/20 kHz IMD at 0.2 per tone. Let T and I be worst THD and IMD in dB. Take the best T + 0.25 max(0, I + 5 − T). Measure its positive 1.35-rail, 80 µs clip release and add 0.012 times recovery in µs (350 if not on rail or unconfirmed within 300 µs). This is a soft training score, not a pass threshold.

For approximate dominance, require componentwise no greater counts of channels, resistors, capacitors and switched branches, with at least one strict improvement. Require score and release no worse by more than 1 point and 30 µs, idle within 30 kHz and sampled worst radius within 0.2. The 4 Ω bridge-to-comparator responses before transport delay must agree within 3 dB and 15° at 1, 6, 18, 40, 100 and 550 kHz. These are deliberately loose experimental tolerances. They do not establish circuit equivalence.

- A: top 16 by score, no complexity pruning.
- B: remove all dominated parents before taking the top 16.
- C: 12 undominated slots, then prefer previously unrepresented structures.
- D: eight implementation slots and eight exploration slots favoring new structure, gain-at-18-kHz and carrier bins.
- E: D with explicit channel deletion. Both reserves backfill spare capacity by score.

All policies log the best observed result separately from parent eligibility. In B, two best observations were themselves ineligible to breed. Thus this compares **search pruning**, not discarding already measured solutions from the record.

| Policy | Fast passes / 26,880 | Median distinct scored structures per seed | Median winner channels | Runs reaching −78 training points; median batches among hits | Median standard THD | Median rated bridge THD |
|---|---:|---:|---:|---:|---:|---:|
| A | 15,584 | 25 | 4 | 6/10; 18 | −82.98 | −65.71 |
| B | 15,750 | 20.5 | 2.5 | 7/10; 24 | −83.72 | −66.22 |
| C | 15,183 | 19.5 | 2.5 | 7/10; 24 | −83.24 | −65.96 |
| D | 14,952 | 23 | 3 | 8/10; 25.5 | −83.80 | −68.54 |
| E | 16,188 | 19 | 2.5 | 7/10; 24 | −83.47 | −67.85 |

The milestone is descriptive, not a preregistered target. There were 77,657 fast passes, 14,727 estimates attempted and 3,899 scored batches spanning 103 different stage strings or 148 including switch choice. All 50 search winners passed six release tests; only 9/50 passed the fixed-input rated terminal check on both loads. A calibrated bridge result cannot substitute for that check.

| Policy | Immediately dominated | Of those, retained | Retained ancestors of later score records | Final winners with such ancestry |
|---|---:|---:|---:|---:|
| A | 271 | 227 | 34 | 8/10 |
| B | 133 | 0 | 0 | 0/10 |
| C | 162 | 106 | 8 | 1/10 |
| D | 211 | 151 | 9 | 3/10 |
| E | 174 | 127 | 10 | 5/10 |

A record must beat all prior scores in the same run. Count an ancestor once, even if it produced multiple records. These are assignments, not independent topology trials. In E, 34 of 79 scored channel removals improved on their parent and 63 came within one point or better. The descendant observations do not prove that the same performance was unreachable by a simpler route.

**Sensitivity diagnostic.** For each of A's 227 retained dominated entrants, compare the complex response Jacobian with the best-scoring simpler match. Scale the input by 1% of coordinate range and output by 0.5 dB and 3° per frequency. Keep the simpler Jacobian's left singular directions of singular value ≥1. Project the entrant's Jacobian out of that subspace. Only 2/227 residual spectral norms exceeded one; neither was a record ancestor. At a cutoff of 0.5, 21/158 above and 13/69 below produced later records. These local derivatives omit delay, stability boundaries, nonlinear recovery and future graph edits. They do not justify hard culling.

## 2. Continuous refinement and performance vs complexity

[Refinement](refine_rc.py) · [history](data/refine-rc.csv) · [switching results](data/refine-rc-check.csv) · [polish](polish_rc.py) · [history](data/polish-rc.csv) · [switching results](data/polish-rc-check.csv)

Freeze the best recovering search observation per channel count, not a hand-selected Stage 1 model. Refine those five starts with and without one additional H stage. Use two seeds, two peak objectives, three methods and 40 × 16 proposals per run (76,800 total). DE/rand/1/bin, CMA-ES and a training-free local denoising heuristic share the first batch. The latter adds annealed noise scaled by inverse local feedback sensitivity and moves toward nearby rank-weighted candidates. It is not a trained diffusion model or a reproduction of a published optimizer. Each method receives 20 runs per peak; cases share parents. Score worst estimates across both loads, not just 4 Ω. A new incumbent must also confirm the training release. Only the generation's best audio challenger gets that test.

| Method | Median winning THD estimate, 0.5 peak | At 0.84 peak |
|---|---:|---:|
| Differential evolution | −96.68 | −78.00 |
| CMA-ES | −97.62 | −79.23 |
| Sensitivity-scaled denoising | −97.49 | −78.99 |

No method separated convincingly. The 0.5 objective here uses only 0.5 at 1 and 6 kHz and IMD at 0.2. The 0.84 objective also includes 6 kHz at 0.5. Freeze one winner per peak and channel count before measuring. Best standard bridge THD reached −99.59 dB, but none of the six lower-peak picks met the fixed-reference rated tracking test on both loads.

Next, take those twelve circuits and allow independent 53–142 ns delay optimization. CMA-ES gets 64 × 12 trials per case. Optimize the lower-peak starts for the full standard objective max(T, I+5), separately for 4 Ω only and both loads. Optimize the other six for the prior rated score on both loads (13,824 proposals total). Before release and validation, fit **one fixed 10 kΩ feedback divider** per potential incumbent using only the nominal 4 Ω small-signal terminal gain at 1 kHz. Include divider loading. No subsequent load, frequency or amplitude change adjusts the divider. The estimates before trim are only rankings. All finalists here chose intrinsic recovery.

| Channels | States | Circuit | Standard bridge THD | Standard bridge IMD | Separately optimized rated bridge THD | Rated fixed-input terminal THD |
|---|---:|---|---:|---:|---:|---:|
| 1 | 4 | L | −98.43 | −104.23 | −81.32 | −79.56 |
| 2 | 6 | LF | −100.38 | −105.39 | −82.18 | −78.07 |
| 3 | 8 | LFF | −100.79 | −106.67 | −82.95 | −79.44 |
| 4 | 10 | LFLL | −101.63 | −107.39 | −82.93† | −79.23† |
| 5 | 12 | LLFLF | −100.48 | −105.67 | −81.39 | −78.10 |
| 6 | 14 | LLFLFH | −99.95 | −104.83 | −82.77 | −79.27 |

† Rated four-channel candidate failed the open-load branch check. The six-channel 4 Ω-only pick also failed it. The remaining 16/18 passed all three nominal-load checks. The 104 attempted releases confirmed; the four skipped releases are not passes. Each pair of columns uses a different tuning. The best standard circuit gave only −67.57 dB fixed-input terminal THD at rated level. The best 4 Ω-only standard THD was −102.76 dB (LF), falling to −95.82 dB across both loads. More channels past four did not improve this sample's standard frontier. A single channel remained competitive on rated terminal THD. This is not an order bound: the grammar, structural starts, objectives and search budgets all constrain the result.

## Verification protocol

[Switching replay](active_check.py) uses a separate 400-frequency, 256-harmonic branch scan, requiring one stable branch across 22 duties from 0.08 to 0.5, 400–650 kHz idle, on 4 Ω, 8 Ω and open. Complementary duties follow by symmetry. Select idle at 1,500 harmonics. Clip at ±1.5 for 160 µs from a quarter-cycle idle offset and release to zero; require the final 5 µs at the commanded rail and confirmation within 300 µs at relative tolerance 0.001. Compare with protection disabled. This isn't a test of nonzero recovery, every phase, speaker loads or deep repetitive overload.

Audio figures are worst measured dB across 4 and 8 Ω. Bridge tests calibrate drive by small-signal gain for each tone, use 22 kHz bandwidth and require 1% amplitude tracking, switching rate > half idle and gap < five idle periods. Standard THD: 1/6 kHz at 0.25 and 0.5, harmonics 2–5 in band. Standard IMD: 19/20 kHz at 0.15 and 0.2 per tone, through third order. Rated bridge tests use 0.84 or 0.42 per tone. Separately measure terminal THD with **fixed** 0.84 input, every harmonic in band at 1 and 6 kHz, 5 ms ramp, 5 ms settling and 10 ms capture. Require 1% amplitude tracking, ≥200 kHz and ≤8 µs gaps. These tests are a subset of the project envelope, not Stage 1 qualification.

Only compare thresholds at matching levels and observation ports. For example, the nominal 4 Ω, 0.5-peak results of the guarded LFLL below are −105.15 dB at 1 kHz and −100.57 dB at 6 kHz. Its 8 Ω, fixed 0.84-input terminal result is much worse at 1 kHz (−67.23 dB) than at 6 kHz (−71.03 dB). Optimizing either tone or level alone would hide a different limiting case.

## 3. Does the advantage survive delay tolerance?

[Original delay challenge](data/active-corners.csv) · [guarded optimization](data/guard-rc.csv) · [corner replay](data/guard-corners.csv) · [driver](active_corners.py)

The unguarded standard LFLL and rated LFF leaders **both failed** the −5% delay test. A 4 Ω diagnostic scan found stable idle carriers at 669.1 and 661.4 kHz, respectively, above the 650 kHz ceiling. Limiting the nominal delay itself to 53–142 ns was insufficient. This matters because the initial generator reserved delay margin but the subsequent free-delay search could spend it.

Repeat those two searches from their original refinement starts and with the same seeds and 768 trials each. Include all three delays (95%, nominal, 105%) in feasibility and the worst audio objective. This costs more simulation work per proposal. Keep a single trim per frozen design. Run the switching checks at all three delays on the actual trimmed circuits.

| Tuning | Standard THD | Standard IMD | Rated bridge THD | Rated terminal THD | Idle range | Worst recovery |
|---|---:|---:|---:|---:|---:|---:|
| LFLL, standard | −100.28 | −105.86 | −66.63 | −66.22 | 592.5–649.0 kHz | 71.24 µs |
| LFF, rated | −85.36 | −92.26 | −80.81 | −77.54 | 604.8–649.6 kHz | 147.65 µs |

All 36 releases confirmed with no intervention. The guarded LFLL measured −100.57 dB standard THD at nominal delay versus −101.63 dB for the unguarded design. Over all sampled delays it missed the standard THD and IMD requirements by 9.72 and 9.14 dB respectively. These are checks at three delay points, not continuous bounds. The two profiles are distinct circuits and should not be combined into one claimed performance figure.

The guarded LFLL has 13.785 µH, 2.184 µF, 140.31 ns nominal delay and divider ratio 0.990644. Rounded feedback/leg resistances (kΩ) and capacitors (pF) in signal order:

| Stage | Rf | Rg | C |
|---|---:|---:|---:|
| L | 18.697 | 5.348 | 65.34 |
| F | 9.291 | 10.763 | 673.32 |
| L | 6.189 | 16.157 | 30.71 |
| L | 9.967 | 10.033 | 3.54 |

Use the CSV coordinates, not these rounded values, for replay. The smallest capacitor is comparable to board and input parasitics. No tolerance or buildability claim follows from passing the delay points.

## Reproduce

Run from the repository root with the project dependencies and the existing optional `cma` dependency (4.6.0 here). The CSVs in [data](data/) are the frozen shiro runs. [active_report.py](active_report.py) reads them directly. For a new search, use a fresh runs directory; commands overwrite like-named outputs. The two guarded cases refer to the original channel-count selections. Platform, linear algebra and optimizer differences may alter results near a branch boundary.

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.active_report
python -m unittest discover -s tests -p test_active_rc.py

python -m experiments.parsimony
python -m experiments.active_check runs/parsimony.csv
python -m experiments.refine_rc
python -m experiments.active_check runs/refine-rc.csv
python -m experiments.polish_rc
python -m experiments.active_check runs/polish-rc.csv
python -m experiments.active_corners
python -m experiments.polish_rc --guard --workers 2
python -m experiments.active_corners --guard
```
