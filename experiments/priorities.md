# Fixed priorities for autonomous recovery

Use fixed priorities only. For parents, minimize qualification misses, pulse deferrals, worst restoration time, combined limiting time, then detector entries. For final selection, move entries immediately after misses. Both orders stay fixed throughout the search. The comparison below is historical; the adopted result is the fixed row of the second table.

Keep the two [paired](paired.md) same-order circuits frozen: `LFF-down-same` mask 7 (three resistor changes) and `LFLL-down-same` mask 6 (two shunts). The detector actuates the group, not the stimulus schedule. This experiment rotates priorities for **parent selection**, not the goals of the running amplifier. Nominal distortion does not change the ranking because the nominal components are frozen. No mode-count penalty.

## What changes

[priorities.py](priorities.py) composes `abs(tap A − tap B)`, optional leaky peak memory, then a hysteretic window and one detector tick of latency. Observable taps are ground (0), reference (1), output capacitor (2) and successive op-amp outputs (3 onward). No access to future input or hidden solver state. `policy` stores the two indices, trip and release thresholds in rail units, then peak decay in µs (zero removes memory). Every 250 ns, update the envelope with the larger of the absolute difference and the old envelope times `exp(−0.25/τ)`. Detector state survives mode changes. This is a bounded subset of the grammar, not arbitrary detector networks.

8 paired seeds × 2 designs × 3 schedules × (10 initial + 16 generations of 10) = 8,160 proposals. Start each matched arm with identical detectors and mutation streams. Keep the full history, choosing five parents per generation. **Fewer failed tests always comes first.** Tie-break by (1) fewer minimum-width interventions, (2) earlier worst last restoration, (3) less combined saturation and slew-limited time, (4) fewer protection entries. Saturation and slew counts can overlap. `fixed` keeps this order, `cycle` rotates left one position each generation, `shuffle` randomly permutes the same 16 lead positions (four of each). All use the same fixed implementation ranking, independent of the last generation. Training uses 4 Ω and open at nominal delay with two clipped steps, a clipped 12 kHz burst and a clean 0.84 sine.

## Simulation boundary

Use exact matrix exponentials within each linear mode and time step, then project each op-amp output onto a slew and headroom limit. All capacitor and inductor states keep evolving. Assume ±1.25 rail output swing and 20 rail units/µs slew. The comparator command travels through a delay queue; hold the bridge for at least 80 ns between transitions, then follow the current delayed request. Count episodes where the requested level differs from the bridge after this rule. A deferral is **not** a physical sub-80 ns pulse. Short requests may disappear. These are hypothetical device limits, not vendor specifications. The sampled comparator, endpoint clipping and absence of amplifier overload storage, dead time, switch loading and charge injection make this a nonlinear screening model, not hardware validation or a THD simulator.

**Timing correction after the pilot:** the archived simulator initialized the delay queue high, so the first bridge rise occurred at time zero rather than one delay after the rising decision. The current simulator initializes the queue low. The historical tables have not been remeasured with this fix; use the corrected code for new runs.

Each trial starts at the production solver's fast rising decision with the bridge low and a pending rise. Choose a step close to the specified resolution so propagation delay is an integer number of ticks. Monitor through 260 µs after release. Require a held rail over the last 5 µs of overdriven steps, no early or clean-signal protection entries, full normal operation for the last 60 µs, 200–1,100 kHz average carrier in that window, no gap ≥6 µs and maximum instantaneous terminal tracking error <0.06 rail. Last restoration is not settling time. This tracking test rejects stalled or slow-mode behavior but is not the exact periodic-orbit classification used with the linear solver.

## Results

[Winners](data/priorities.csv) · [72-case panel](data/priorities-check.csv) · [18-case confirmation](data/priorities-confirm.csv). Deduplicate identical policies per family for replay, then join by family and exact policy to compare all eight seeds. The larger panel spans all 4/8/open × nominal/±5% delay combinations, four new signed step returns, clipped 12 kHz and 19/20 kHz bursts, and two clean probes per corner. The smaller panel was specified after the first comparison and reranking; it has six new signals at three load/delay corners. See `panel` and `confirm` for exact levels, phases and durations. Counts below use the finest replay (~1.25 ns); the last column requires all check cases at **all** three step sizes (~5, 2.5 and 1.25 ns). Repeated evaluations of the same cases are not independent samples.

| Parent schedule | LFLL /576 | LFF /576 | Fresh confirmation /288 | Perfect check runs /16 |
|---|---:|---:|---:|---:|
| Fixed | 576 | 565 | 286 | 13 |
| Cyclic | 572 | 575 | 286 | 12 |
| Shuffled | 575 | 571 | 288 | 13 |

All 48 original winners passed their eight training cases. The cyclic arm helped LFF and hurt LFLL on the first panel. Across the 101 distinct family/policy pairs including controls and alternatives, 17 of 7,272 check cases disagreed between coarse and fine grids, 12 between middle and fine. Small differences in aggregate success are not convincing evidence of a better schedule.

Some winners re-entered protection up to 100 times in a trace. Repeated overload can require repeated visits, but that much switching warrants scrutiny. **Post hoc**: replay the deterministic searches and select from the same archives with visits first after misses, followed by deferrals, restoration and limiting time (`alternative`). Original winners and metrics reproduced exactly. No extra proposals went into the comparison.

| Parent schedule, fewer visits preferred | LFLL /576 | LFF /576 | Fresh confirmation /288 | Perfect check runs /16 |
|---|---:|---:|---:|---:|
| Fixed | 576 | 576 | 288 | 16 |
| Cyclic | 576 | 542 | 278 | 14 |
| Shuffled | 576 | 558 | 282 | 14 |

For fixed priorities, median entries per 72 checks fell from 462 to 90 for LFLL and 215.5 to 55.5 for LFF. Median worst restoration went from 51.7 to 72.6 µs and 89.6 to 145.9 µs respectively. The new ranking trades time for fewer visits, not an unconditional improvement.

## Controls

| Control | Checks /144 | Confirmation /36 |
|---|---:|---:|
| Disabled | 39 | 7 |
| Reference only, thresholds 1/0.8, no peak memory | 36 | 7 |
| Same reference window with 180 µs peak decay (added after first comparison) | 144 | 31 |
| First-stage minus reference, thresholds 0.2/0.04, 35 µs peak decay | 144 | 36 |

The last detector was a seed, not a novel evolved design. It passed both panels at every resolution, with no false triggers in 42 clean trials, at most two visits per trace and worst final restoration 140.62 µs on the finest grid. The width limiter still intervened on 18/180 traces. Keep this simple detector as the baseline. Test device-specific limits, reactive loads, detector latency and level tolerances before making an implementation decision.

## Run the fixed search and inspect the archived comparison

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p runs
cp experiments/data/{paired,multimode}.csv runs/
python -m experiments.priorities runs/paired.csv
python -m experiments.priorities runs/paired.csv --confirm
# New outputs: runs/fixed-priorities{,-check,-confirm}.csv.
# Report the historical three-arm comparison from checked-in data only:
python -m experiments.priority_report
```
