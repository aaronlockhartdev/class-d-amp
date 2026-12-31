# Paired operating configurations without a detector

What should be shared between the performance and recovery loops? This is a bounded search in the two power-limited output-damping families from [multimode](multimode.md). LFLL uses four amplifier stages and optimizes the standard modulation profile. LFF uses three and emphasizes high modulation. These are not randomized assignments of objective to stage count. Both use the same 40 MHz GBW model, LC filter, 10 kΩ fixed divider, series RC damper (≤10% of 4 Ω load power through 20 kHz), and shared propagation delay. The two parent circuits were already optimized; no new credit for their earlier search budget is implied.

The recovery switches are commanded externally. No detector, state reset, auxiliary power limit, op-amp clipping model, parasitic switch loading, or autonomous decision is hidden in this comparison. Charge, amplifier outputs, bridge polarity and pending transitions carry across each handoff. Alternative nominal oscillations do not enter selection. Recovery is deliberately held to a different standard.

## Physical configurations

[paired.py](paired.py) uses one state ordering per pair. Every inactive stage runs continuously.

| Key | Comparator in recovery | Changed feedback elements | Additional amplifier |
|---|---|---|---:|
| nested | First stage | None | 0 |
| switch | First stage | Select another first-stage Rf and shunt downstream Rf's | 0 |
| same | Last stage, as in normal operation | Same resistor options, **no** comparator reroute | 0 |
| independent | Dedicated lead stage on the same filtered output | None | 1 |

`same` leaves every gain stage and capacitor in circuit. Its effective loop gain and compensation change, not its physical order. For `switch` and `same`, select 0.1–3.16 times the first Rf and place a common value of 50–5,012 Ω across each later feedback resistor. The capacitor states and their units do not change. For `independent`, the auxiliary lead uses the same component grammar but independently chosen gain and pole. It sees the same divider and cannot load the nominal loop in this model. The extra amplifier is not free in an implementation. We compare architectures separately rather than collapsing cost into a penalty.

The `coordinates` column in [paired.csv](data/paired.csv) starts with the [carrier](carrier.md) light circuit, followed by delay `(53+89u) ns` and two architecture-specific parameters. These last two are ignored in `nested`. Use `paired_check.picks` for exact replay, not rounded component values.

## Growth direction

[paired_growth.py](paired_growth.py) first builds **only** the L stage, filter, divider and damper. Of 512 fresh cores, 410 passed the single-mode fast screen and confirmed unassisted return from +1.5 rail for 160 µs at 4 Ω and open load. Median worst confirmation was 52.7 µs. Before refining anything, grow four children from each surviving core: downstream LFF or LFLL correction drawn fresh or inherited from the corresponding nominal parent. Preserve the core, delay and plant, allowing one divider trim. The last two columns below are estimated bridge THD among the paired survivors, not switching verification.

| Family | Correction | Nominal screen /410 | Also trim + handoff /410 | Median THD | Best THD |
|---|---|---:|---:|---:|---:|
| LFLL | Fresh | 60 | 39 | −81.83 | −108.47 |
| LFLL | Inherited | 248 | 248 | −96.38 | −113.39 |
| LFF | Fresh | 282 | 56 | −71.12 | −80.20 |
| LFF | Inherited | 197 | 197 | −77.51 | −99.28 |

Thus crossover helped both families after trim and handoff screening, even though more fresh LFF children initially passed the nominal screen. See [paired-growth.csv](data/paired-growth.csv). The scripts use identical draws across matched arms, not independent statistical replicates.

## Joint search and qualification

For each family, architecture and two seeds, compare three initial populations: `down` uses the archived nominal parent and nearby perturbations, `up` assembles new cores and fresh correction, and `cross` combines the same new core draws with archived correction. These joint runs screen the recovery configuration first, then the nominal configuration. They are separate from the isolated-core experiment above. Crossover is at initialization; this is not continuous migration between populations. Each run has 96 initial proposals and 20 generations of 12 reflected mutations from the best five paired parents, including one child per generation preserving its core and delay. The total is 16,128 proposals (including repeated starting points), 13,739 recovery screen passes and 10,860 passing both screens. Of 2,294 shortlisted for trim and forced handoff, 2,214 passed. These counts are not counts of unique circuits.

- Screen 4 Ω, 8 Ω and open, at delay scales 0.95, 1 and 1.05. The fast recovery check requires one detected stable idle solution, no unresolved idle scan, and stable continuation to 8% duty. Both configurations use a 300 kHz–1 MHz **idle** window. The nominal screen follows the intended stable branch only. Use the same two-load estimated audio objectives as [carrier.py](carrier.py).
- Shortlist up to eight initial and two subsequent candidates per generation. Set the divider on 4 Ω once. Enter recovery at a +1.5 rail step for 160 µs, then return to zero at 4 Ω and open, nominal delay. Require rail hold and confirmation within 300 µs for at least one of 40, 80, 120 or 160 µs of recovery after release **per load**. Rank using audio cost plus one dB per 100 µs of worst first successful confirmation and one per decade of maximum nominal-stage output magnitude above 1 **at the end of the hold**. This is a windup proxy, not peak transient voltage. Retain one winner across the two seeds per cell; do not promote a runner-up after seeing verification.
- [paired_check.py](paired_check.py) audits the 24 frozen pairs and two original nested controls. Count stable two-edge solutions with the production solver from 1 kHz to `0.5/delay`, covering 85 duties from 0.08 to 0.50 and ten fixed commands 0, 0.1, …, 0.8, 0.84 (opposite polarity by symmetry). Require a continuous stable branch, no additional detected stable samples, no unresolved checks or rail equilibria, and pulse width above propagation delay. This does not prove global attraction or exclude higher-period behavior. Run the separate nominal switching and audio replay on the 24 new pairs. Audio uses the electrically equivalent nominal path without the isolated extra observer. `us` in [paired-audio.csv](data/paired-audio.csv) is an **unprotected** diagnostic, not paired recovery.
- [paired-check.csv](data/paired-check.csv) has six signed pulses per load/delay corner: +1.1 rail for 80 µs to +0.4, +2 for 500 µs to −0.4, +1.35 for 230 µs to zero, and their inverses, starting at phases .07, .78 and .41. First keep recovery engaged for 2 ms and classify its orbit. Then replay each handoff delay separately, classifying the final **nominal** orbit at 2 ms from release. Each hold has 54 trials per pair, not 216 independent pulses. Confirm zero returns separately by 300 µs. Preserve misses, check rail hold separately, and count intervals between bridge transitions shorter than the propagation delay including those straddling a transition. Do not infer pulse safety from orbit classification.

## What mattered

All 24 new recovery configurations passed the nine-corner inventory, with one stable solution at each sampled command and no detected rail equilibrium. In isolation each regained its own intended mode in all 54 post-release tests. This did **not** imply that restoring the nominal loop would work. The old high-modulation control also re-locked in isolation but its recovery idle range was 1.044–1.129 MHz, outside the chosen band on all nine corners. This is a frequency failure, not a mode-count failure.

Among the 24 pairs, recovery alone reached its target in 1,296/1,296 cases. Across the four restoration times there were 4,123 nominal target locks, 991 competing, 49 unsettled and 21 other periodic outcomes. Group by configuration (six finalists each) rather than treating the individual trajectories as independent search replications:

| Recovery configuration | Nominal lock /1,296 | Traces with a sub-delay pulse |
|---|---:|---:|
| Nested | 918 | 147 |
| Switched + bypass | 1,222 | 197 |
| Same order | 1,260 | 80 |
| Independent | 723 | 116 |

These are final-state counts, not overall passes. `LFLL-cross-nested` failed the commanded-rail check on three of its 54 distinct pulses. No such failure occurred on the other 23 pairs.

For the top-down winners below, the last four columns count nominal target locks out of 54 at each forced hold, **not** the number free of short pulses. All eight held the commanded rail. The voltage column is the largest magnitude of a nominal stage output at the end of a clip, in rail units. The large values illustrate an important limitation of linear op-amp simulation.

| Family | Recovery | Standard THD / IMD (dB) | Terminal THD at 0.84 | End of clip | 40 µs | 80 µs | 120 µs | 160 µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LFLL | Nested | −118.82 / −123.47 | −84.28 | 18.54 | 6 | 24 | 54 | 54 |
| LFLL | Switched + bypass | −118.82 / −123.47 | −84.28 | 1.08 | 54 | 54 | 54 | 54 |
| LFLL | Same order | −118.82 / −123.47 | −84.28 | 1.08 | 54 | 54 | 54 | 54 |
| LFLL | Independent | −118.96 / −124.56 | −85.17 | 16.50 | 10 | 12 | 24 | 20 |
| LFF | Nested | −109.24 / −114.49 | −103.03 | 31.11 | 0 | 18 | 54 | 54 |
| LFF | Switched + bypass | −112.71 / −117.65 | −106.83 | 1.16 | 36 | 54 | 54 | 54 |
| LFF | Same order | −112.71 / −117.65 | −106.83 | 1.01 | 54 | 54 | 54 | 54 |
| LFF | Independent | −112.39 / −117.36 | −106.19 | 43.57 | 0 | 0 | 32 | 42 |

The first three LFLL rows are especially informative because the nominal component values are identical. Switching the resistors limited the downstream excursions. Once those resistors were switched, leaving the comparator at the last stage worked as well for lock as bypassing the later stages. This does not prove that reduced order is unhelpful elsewhere. The two LFF switched designs also share nominal values; the nested LFF is a different nominal circuit.

Across search directions, the best standard audio result was `LFLL-cross-switch`, −121.87 / −126.53 dB. It took the 160 µs setting to lock on 54/54, with ten traces containing sub-delay pulses. The best fresh LFLL reached −110.15 / −117.06, just inside both targets. `LFF-down-same` is the more interesting high-output choice: −108.80 dB bridge and −106.83 dB terminal THD at 0.84. Its nominal 4 Ω idle was 953.45 kHz and recovery idles spanned 899.96–967.57 kHz. The fixed 40 µs panel had no sub-delay pulses and zero returns confirmed within 71.37 µs. That was **not** enough validation to select a 40 µs policy.

## Removing switches and perturbing the handoff

[paired-simplify.csv](data/paired-simplify.csv) tests every nonempty proper subset of switched resistors on both top-down same-order winners without retuning. Bit 0 is the first stage. Stop at the first failed inventory corner (`passed` is the number before that failure); otherwise test 40 µs. No one-switch subset passed all nine corners. On LFLL, shunting only stages 2 and 3 or 2 and 4 passed 54/54. On LFF, shunting stages 2 and 3 alone passed the orbit inventory but only 42/54 handoffs. This does not rule out a smaller retuned solution.

- `LFLL-down-same`, mask 6: two 183.66 Ω shunts, stages 2 and 3. The last-stage capacitor is only about 4.7 pF, a serious parasitic concern.
- `LFF-down-same`, mask 7: change first Rf from 18.89 to 37.15 kΩ and shunt the other two Rf's with 1.609 kΩ each. LC is 28.81 µH / 0.996 µF, with a 1.074 Ω + 1.205 µF series leg across the output. This is the preferred high-modulation pair for detector work, not a hardware recommendation.

[paired_jitter.py](paired_jitter.py) uses 40 new pulse/phase combinations repeated on nine corners per design. Use both signs, 1.1–2 rails, 80–500 µs widths, 0.05–1 µs entry latency, ±5 µs handoff jitter, and post-clip commands 0, ±0.4 and ±0.75. At [40 µs](data/paired-jitter.csv) LFLL returned to target in 352/360 and LFF in 334/360; the other 34 were confirmed competing captures. At [80 µs](data/paired-jitter-80.csv) both returned in 360/360. These longer timings reuse the same stimuli after seeing the 40 µs failures, not a fresh validation set. At 80 µs, 32 LFLL and 28 LFF traces had sub-delay intervals before release, and 0 and 8 respectively had one spanning or following restoration. The hard steps and switch timing both deserve investigation; these are not all attributable to the switches.

[120 µs](data/paired-jitter-120.csv) and [160 µs](data/paired-jitter-160.csv) also gave 360/360 per design, but LFF still had seven traces with sub-delay pulses at or after handoff at each setting. Increasing the hold alone does not solve that problem. An autonomous detector should be evaluated together with minimum-pulse handling and the actual stage/switch limits.

Only overdrive holds are subdivided for numerical stiffness. An initial replay also segmented the constant post-release input, which sometimes left fewer than five rising decisions after the final redundant command and produced spurious `UNSETTLED` labels. The archived handoff, simplification and jitter results use uninterrupted post-release commands. Tests check that a fractional final interval cannot cause this measurement artifact.

## Reproduce

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p runs
cp experiments/data/multimode.csv runs/
python -m experiments.paired_growth runs/multimode.csv
python -m experiments.paired runs/multimode.csv
python -m experiments.paired_check runs/paired.csv
python -m experiments.paired_check runs/paired.csv --audio
python -m experiments.paired_check runs/paired.csv --simplify
for us in 40 80 120 160; do python -m experiments.paired_jitter runs/paired.csv --hold "$us"; done
# Read the frozen archives rather than rerunning searches:
python -m experiments.paired_report
```
