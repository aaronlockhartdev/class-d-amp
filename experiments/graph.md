# Cross-connected controllers at 500 kHz

Can a few added connections buy more than a longer search over the same cascade? Does changing where the audio command enters help the **same** controller? The two questions need different comparisons. First search three spaces with the same budget. Then freeze the feedback and change only the input wiring or remove specific connections.

## Matched search

[Search code](graph.py) · [circuit equations](study_plant.py) · [576 batches](data/graph.csv) · [replay](graph_check.py) · [624 corner rows](data/graph-check.csv)

Each of eight seeds (8621–8628) contributes a three- and a four-amplifier start, the lowest **training** loss in the hard arm of the [previous challenge](challenge.md). No validation result is used for seeding. Every arm gets 12 batches of 32 per start: 6,144 draws per arm, **18,432 total**. This is a local expansion from good cascades, not a from-scratch search of arbitrary netlists. The first batch has matched backbone draws, and the expanded arms also share the initial added feedback connections. Different parents can win after that. Each batch keeps four draws near the original start. Other draws can cross an inherited backbone with wiring from other successful parents, replace individual stages' connections and perturb component values. The nominal compensation backbone is LFF or LFLL; recovery cycles between the starting arrangement, same-order resistor changes, switched bypass and nested bypass. These are candidate configurations, not changes of selection priority.

- **Cascade** has the original lead and feedback stages. All reference legs see the calibrated command.
- **Graph** adds at least one resistor or series RC branch into an inverting input. It can come from a later or earlier amplifier output, terminal voltage, inductor current, bridge or the reference leg. Another resistive mix at a noninverting input can bring in a parallel path from an earlier stage, terminal or current. Reference drive stays full. An added RC from the reference can still change the input transfer function.
- **Joint** also evolves how much of the command each stage sees, from ground to the full reference, and whether that leg reconnects to the full command during recovery. Starts include direct, full, common fractional, independently weighted, binary and single-leg changes. The detector can still sense differences of the reference, terminal, ground and amplifier outputs independently of the comparator tap.

The graph is bounded. Each amplifier has one optional extra inverting branch and one optional noninverting mix. Sources are ideal low-impedance copies, including a hypothetical 1 Ω current transimpedance. No new sensing amplifier, buffer noise, loading or extra reference-switch parasitics are charged. The original feedback switches, finite amplifier bandwidth and comparator mux retain the [study model](study.md). A disabled branch's spare state slot decays independently; it contributes no transfer. A `net:` row stores seven coordinates per stage between the backbone and last five coordinates: source (0 off, 1…n amplifier, then terminal/current/bridge/reference), log R (10^(3.3+2.4x) Ω), log series C (10^(−12+4x) F, zero coordinate means no capacitor), plus-input tap and fraction, command fraction and restore flag. The extra RC state is the physical capacitor voltage. `trim` is a **source gain** in this study, not the earlier output sense divider. The mux state is expressed in source units so both event and time-grid simulations compare it against the same external command.

All arms use the previous soft frequency target with reserved in-band parents, the 2% damper cap and fixed ranking on distortion, impedance and series-error rejection. Require an open-loop stable linear plant at nominal 4 Ω for both positions. Multiple operating modes are allowed in performance; recovery must pass the single-mode inventory. Since the feedback can now observe current or the bridge, solve separately for 1 A into the output capacitor and 1 V in series with the inductor **after** the bridge tap. Do not infer one response from the other. Impedance and rejection in the tables are averaged screening estimates at 4 Ω, not hardware measurements or PSRR. The gain at 1 kHz sets one source calibration (allowed 0.5–2); screen magnitude error ≤1% and phase error ≤10° on the 20 Hz–20 kHz grid. An unresolved estimate cannot enter the shortlist. Up to four candidates per batch get the delay checks and two detector choices on six training cases, with no credit for failing a case.

## Frozen tests

Take the lowest-loss in-band passing row per arm, seed and backbone **before** testing. Require 450–550 kHz with nominal delay and parts at 4 Ω, 8 Ω and open. The 13 validation corners include the usual nine load/delay combinations and four new lots (9821–9824) with 130, 310 and 420 µH loads and open circuit. Eight new command patterns per corner at 2.5 and 1.25 ns exercise both signs, moving commands and clean signals. The protection model enforces 20 ns dead time rounded up to the grid, 80 ns minimum pulses, headroom and slew limits. `qualified` requires inventories, frequency and both replay grids. The replay checks terminal error, rail hold, clean visits, protection exit, switching rate and gap; it does not identify the complete final state vector. `complete` also requires positive recovery DC gain and the fixed-calibration magnitude and phase limits in that corner.

| Arm | Paired screen | Also usable response/score | Zero-miss training replays / tested | Frozen | Qualified in all corners | Also complete |
|---|---:|---:|---:|---:|---:|---:|
| Cascade | 5,711 | 5,494 | 581 / 759 | 16 | 13 | 12 |
| Graph | 4,906 | 4,070 | 576 / 760 | 16 | 9 | 9 |
| Joint | 4,931 | 3,011 | 555 / 731 | 16 | 10 | 9 |

All 48 passed the nominal and recovery inventories. The expanded feedback arm beat the cascade's training loss in 9/16 pairs (median improvement 0.39 dB on the composite score); joint won 6/16 (median −1.06 dB). Neither consistently improved yield. The 4,992 corner/pattern pairs had eight grid disagreements. The very small number of starts, limited training and larger space per draw preclude a general ranking.

## Error versus direct input

[100 audio and route tests](data/graph-audio.csv). At nominal 4 Ω use continuous event-driven switching with linear finite-bandwidth op amps, without the replay's limits or dead time. Test 6 kHz THD at 50% and 84% and 19+20 kHz IMD at 20% each, 22 kHz bandwidth. The **bridge** port uses the ordinary calibrated modulation test. The **fixed** port drives the same source levels without tone-by-tone compensation, measuring the terminal over 16 single-tone or eight two-tone periods. An OK status requires both ports, carrier/gap checks and amplitudes within 1%; it does **not** mean a distortion target was met.

Freeze the circuit, feedback admittances and detector. Keep the comparator reference. In the direct control, ground the other reference legs in both positions; in the error control, drive them fully in both positions. Each alternative gets one new 1 kHz source calibration, even if outside the implementation range (direct required 1.45–48.01×). This tests sensitivity to rewiring without re-optimizing the detector or recovery circuit, not the best possible independently designed direct-input amplifier.

- All 48 as-selected circuits passed nominal audio tracking. **All 48 direct controls completed calibrated bridge tests**, with less than 0.00021 dB maximum change over the three distortion measures. Yet only one direct control was within 1% across the averaged response grid and passed fixed-source audio. Eleven failed the fixed amplitude test, 12 failed carrier checks and 24 fixed-source simulations were unresolved. Unresolved is not proof of a physical failure.
- None of the direct controls passed all eight nominal protection cases. Even the one audio success (joint LFLL 8628) had a recovery DC gain of 3.61 and passed only 2/8.
- Twelve of the 16 joint winners already used full drive on every reference leg. For the four others, restoring full drive changed fixed-source distortion by less than 0.03 dB. In the post-selection panel replay the same three passed all corners either way. LFF 8625 still missed protection cases (95/104 with full drive versus 91/104 as selected). Keep error drive as the control; these measurements don't rule out better wiring in other families.

Among designs passing every corner, the lowest combined training loss was graph LFF 8624, but removing both added RC paths changed the screen score by only 0.06 dB. The more informative case is 8626 below. No complete design reached the three bridge distortion targets or matched the [Ncore fit](challenge.md) across these tests.

## Did the added components help?

[Individual cuts](graph_ablate.py) · [96 screen results](data/graph-ablate.csv) · [post-selection follow-up](graph_followup.py) · [additional checks](data/graph-extra.csv) · [cut audio](data/graph-cuts.csv)

Remove each added connection and then all of them, without changing any other parts, delay or detector. Allow one 1 kHz recalibration. Of 32 full cuts, seven left the carrier window and two failed the response screen. This does not establish that the added parts are necessary after retuning. For a more direct test, isolate the 24.72 kΩ resistor from amplifier 3 output to amplifier 2 minus in graph LFF 8626. Its two other added branches are terminal RC taps. The resistor alone moves two real controller poles near 6.28 and 8.20 kHz into a pair at (−10.48 ± j14.00) × 2π krad/s (natural frequency 17.49 kHz, Q ≈0.83). This pair is in the controller, not the output LC. No extra amplifier is needed for the return.

| 8626 wiring | 6 kHz bridge THD 50% / 84% | Bridge IMD | Fixed terminal THD 50% / 84% | Fixed IMD | Max mΩ | Min rejection dB |
|---|---:|---:|---:|---:|---:|---:|
| No additions | −93.91 / −82.79 | −100.50 | −92.29 / −82.92 | −105.47 | 13.26 | 41.89 |
| Two RC taps only | −93.95 / −82.65 | −100.54 | −92.34 / −82.80 | −105.50 | 13.26 | 41.89 |
| Return only | −95.02 / −84.14 | −101.94 | −93.39 / −84.18 | −106.90 | 11.08 | 43.45 |
| Both RC taps and return | −95.05 / −83.99 | −101.97 | −93.43 / −84.06 | −106.93 | 11.08 | 43.45 |

All three variants and the original passed 104/104 protection cases on both grids and all response checks. The return improved distortion and impedance but increased worst magnitude error across corners from 0.28% to 0.47%. These cuts reuse the panel after selection: they are diagnostics, not independent confirmations.

## Run

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.graph experiments/data/challenge.csv
python -m experiments.graph_check runs/graph.csv
python -m experiments.graph_ablate runs/graph.csv
python -m experiments.graph_followup runs/graph.csv
# Or just summarize the archived primary study:
python -m experiments.graph_report experiments/data/graph.csv
```
