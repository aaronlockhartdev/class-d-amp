# Variable controller wiring at 500 kHz

The best fully passing design was a three-amplifier coupled section at 489.54 kHz. The best **nominal** result came from a simpler parallel connection at 544.91 kHz. It missed the switching-gap limit on a clean tone. Keep these two conclusions separate.

[Search](mesh.py) · [circuit equations](study_plant.py) · [frozen tests](mesh_check.py) · [report](mesh_report.py) · [1,152 batches](data/mesh.csv) · [624 validation rows](data/mesh-check.csv) · [48 audio tests](data/mesh-audio.csv)

## What changed

Use the 16 original [500 kHz starts](challenge.md) (eight seeds × LFF and LFLL), not selected winners from the [previous graph experiment](graph.md). Each arm gets 24 batches × 64 draws per start, **73,728 proposals** total. The first batch has common backbone draws; the two flexible arms also get identical initial wiring. Arms share the fixed loss, recovery criteria, detector budget and soft frequency selection with three reserved in-band parent slots. No rotating objectives. The nominal carrier must be 450–550 kHz at 4 Ω, 8 Ω and open, with a 2% damper cap. Nominal mode count is unrestricted. Recovery must pass the single-mode inventory.

- **Cascade** has full reference drive and conventional stage connections.
- **Mesh** can replace each main noninverting feed, split and reconnect paths, change reference fractions, add or remove a component, move either branch endpoint, change R to series RC and back, and cross a stage's input connections between parents. Start with a mixture of cascades, single returns, coupled sections with a separate feed-forward leg, parallel paths and random connections. A reverse traversal from the last stage must reach every amplifier and the terminal. This is a structural check, not a guarantee of observable contribution.
- **Diverse** uses the same mutations. Reserve one of four shortlist positions when possible for a topology different from the first two in-band choices. After the protected parent seats, prefer unrepresented wiring among the remaining candidates in frequency-penalized score order. The signature ignores component values and slot order; it includes main feeds, signed links, R versus RC and which reference legs are partial and restorable. Redundant wiring can still count as distinct.

This is a bounded graph, not arbitrary transistor synthesis. The local compensation types and number of amplifiers stay fixed within a run. Up to six added branches can share **either** pin of any stage. A 10 kΩ resistor feeds each plus pin; the solver sums all pin currents, including each series capacitor's voltage state. Ideal low-impedance taps, including a hypothetical 1 Ω current transimpedance, still omit buffer cost, loading and noise. A net:mesh: genome stores three numbers per amplifier after the LC and local parts (main feed, reference fraction, restore bit), then six four-number slots (source, signed destination, log R, log C), then the original five damper, delay and recovery coordinates. Source 0 is ground, 1…n are outputs, then terminal, current, bridge and reference. Positive destinations are plus pins, negative are minus pins, zero is off. R = 10^(3.3+2.4x) Ω and C = 10^(−12+4x) F; a zero C coordinate means a pure resistor. Disabled capacitor states decay independently. Source trim stays fixed after one calibration.

## Results

Freeze the lowest-loss in-band training pass in each cell. New lots 9931–9934 and eight new patterns join the nine load/delay corners. Each finalist gets 104 cases on **both** 2.5 and 1.25 ns grids (9,984 active-policy replays). Require both inventories, replay, frequency, response magnitude within 1%, phase within 10°, positive recovery DC gain and nominal audio tracking. This is not a requirement to meet all distortion targets. All 48 passed nominal audio and the recovery inventory; 47 passed the nominal inventory on every corner. There were 22 grid disagreements out of 4,992 case pairs.

| Arm | Viable screen / 24,576 | Training passes / tested | Mean final parent topologies | Case pairs passed / 1,664 | Fully passing / 16 |
|---|---:|---:|---:|---:|---:|
| Cascade | 22,256 | 1,133 / 1,526 | 1.00 | 1,581 | 8 |
| Mesh | 17,971 | 1,072 / 1,518 | 2.44 | 1,588 | 5 |
| Diverse | 18,114 | 1,089 / 1,502 | 5.13 | 1,621 | 8 |

The ordinary mesh beat the cascade on training loss in 11/16 pairs (median 1.92 dB composite advantage), diverse in 13/16 (4.55 dB). Diverse beat ordinary mesh in only 8/16 (0.23 dB median). Among pairs passing all tests, diverse beat cascade in 4/5 but ordinary mesh beat diverse in 3/3. These small, selected subsets don't establish a general winner. Of the 32 flexible finalists, 12 had the seeded parallel motif and six the coupled return plus feed-forward motif. Four and three respectively passed all tests. These are wiring labels; the pole and zero measurements below come from the actual controller matrices.

### Nominal 4 Ω comparison

Each arm's best passing design by training score, plus the best unqualified candidate. Bridge THD at 6 kHz and 50% / 84% modulation; IMD at 19+20 kHz, 20% each. All distortion in dB. Impedance and rejection are worst averaged values over 20 Hz–20 kHz, not PSRR. The [Ncore fit](challenge.md) is a model, not a hardware measurement or a tested protection controller.

| Circuit | Idle kHz | Bridge THD | Bridge IMD | Fixed terminal THD | Fixed IMD | mΩ | Rejection dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cascade LFF 8624 | 537.03 | −96.33 / −85.22 | −102.20 | −96.20 / −85.89 | −102.57 | 16.02 | 46.68 |
| Mesh LFF 8626 | 521.94 | −99.16 / −87.08 | −105.62 | −97.61 / −87.71 | −110.20 | 5.95 | 48.21 |
| Diverse LFF 8625 | 489.54 | −103.21 / −90.39 | −109.98 | −101.60 / −90.79 | −114.92 | 6.18 | 50.22 |
| Diverse LFF 8624 **miss** | 544.91 | −108.56 / −94.56 | −114.28 | −108.71 / −95.11 | −113.85 | 4.54 | 58.19 |
| Ncore fit | 496.15 | −106.70 / −97.50 | −111.11 | — | — | 3.28 | 51.40 |

The continuous switching audio tests include finite linear amplifier bandwidth but not the nonlinear replay's dead time, clipping, slew or pulse limits. The replay checks switching rate, gaps, terminal error and restoration, not the identity of the final orbit. No passing design beats the fit across these metrics.

### Coupled controller: diverse 8625, step 23

A 39.24 kΩ return from stage 3 to stage 2 minus and a 2.138 kΩ feed-forward resistor from stage 1 to stage 3 minus work with reference mixing at stage 2 plus. The terminal-to-comparator controller has a complex pole pair at 22.70 kHz (Q 0.96) and a zero pair at 63.11 kHz (Q 1.99), excluding the output LC. Recovery selects stage 1 and restores the third reference leg. The detector monitors stage 1 minus the command at 0.20/0.04 rail with 35 µs peak decay. It passed 104/104 versus 26/104 with protection off; worst exit was 152.10 µs. Nominal filter 15.94 µH / 1.818 µF, damper burden 0.110%, delay 106.74 ns. Use archived coordinates, not these rounded figures.

[86 diagnostic cuts](data/mesh-ablate.csv) recalibrate only the source. Restoring a plain cascade in all 28 modified finalists left 12 screen passes, eight out of band, seven failing the performance screen and one failing response. For 8625, removing the return costs 1.30 dB of score; removing the feed-forward resistor loses the frequency window. A redundant resistor in parallel with the main stage 3 feed has no nominal effect and the terminal RC to stage 1 minus slightly worsens the score. These are screen diagnostics, not independently qualified simplifications.

### Parallel paths: diverse 8624, step 22

Stages 1 and 2 both sense the terminal. Stage 2 drives stage 3 plus through 10 kΩ; stage 1 joins it through 10.80 kΩ in series with 186 pF. This single extra branch produces a controller zero pair near 79.88 kHz (Q 1.16). Recovery selects the first stage and changes feedback resistors. It passed **103/104**. The one miss, also seen in ordinary mesh 8624, was a 12 kHz clean sine at 84% with 4 Ω + 110 µH, 0.95× delay and lot 9931. The detector never activated. A switch-node gap of 6.047 µs exceeded the 6 µs limit at the coarser step, versus 5.969 µs at the finer step.

[Replay diagnostics](data/mesh-replay.csv) vary onset offset over the original and eight other values. Across requested steps of 2.5, 1.25, 0.625, 0.3125 and 0.15625 ns the parallel design passed 6, 6, 7, 8 and 9 of nine. The original offset gave 5.449 µs on the finest grid. Both cascade 8624 and diverse 8625 passed all 45. Step changes also change delay quantization and rounded dead time. Do not promote the near miss using post-selection diagnostics.

[Independent lot sensitivity](data/mesh-lots.csv) held delay, trim and 4 Ω load fixed. All 48 designs passed small-signal response on 64 additional component draws each. Coupled 8625 idled at 470.8–507.4 kHz and reached at worst 7.03 mΩ. Parallel 8624 reached 567.9 kHz and exceeded 550 kHz on 20/64 lots. The hard window applies only to nominal parts. This separate test does not establish nonlinear performance across production spread.

## Reproduce

```sh
# Read the archived results:
python -m experiments.mesh_report experiments/data/mesh.csv

# New runs (writes under runs/):
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.mesh experiments/data/challenge.csv
python -m experiments.mesh_check runs/mesh.csv
python -m experiments.mesh_report runs/mesh.csv --ablate
python -m experiments.mesh_lots runs/mesh.csv
python -m experiments.mesh_replay runs/mesh.csv
```
