# Component graph pilot at 500 kHz

[Search](parts.py) · [nodal solver](parts_plant.py) · [frozen panel](parts_check.py) · [report](parts_report.py) · [diagnostics](parts_probe.py)

The best fully passing circuit was **open 8624**, a descendant of the earlier parallel mesh. The best nominal measurements came from tuning an existing coupled topology, **fixed 8625**, but it failed protection. No one search method dominated across seeds.

## Comparison

Nominal 4 Ω, 6 kHz bridge THD at 50% and 84% modulation, 19+20 kHz IMD at 20% each, distortion in dB. Impedance and rejection are worst values across the averaged audio-band probes, not PSRR. [Ncore](challenge.md) is the fitted reference loop with unknown input circuitry; no comparable recovery panel exists for it.

| Circuit | Idle kHz | THD 50 | THD 84 | IMD | mΩ | Rejection dB | Replay pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Open 8624 | 530.27 | −109.62 | −96.65 | −115.63 | 4.52 | 57.91 | 104/104 |
| Fixed 8624 | 544.51 | −108.88 | −98.35 | −115.14 | 4.10 | 59.96 | 103/104 |
| Fixed 8625 | 531.97 | −113.39 | −98.22 | −120.24 | 2.16 | 58.26 | 102/104 |
| Ncore fit | 496.15 | −106.70 | −97.50 | −111.11 | 3.28 | 51.40 | — |

Fixed-source terminal THD for open 8624 was −109.66 / −97.03 dB, IMD −115.52 dB. It operates 6.9% faster than the fit. The improved result cannot be attributed to topology alone: the new solver also frees individual values, adds pin parasitics and models both comparator inputs.

| Arm | Draws | Viable | Tested | Training passes | Median finalist loss | Replay pairs passed |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 5,120 | 3,972 | 504 | 418 | 10.61 | 827/832 |
| Open | 5,120 | 2,578 | 495 | 417 | 10.08 | 802/832 |
| Fresh | 5,120 | 2,430 | 464 | 416 | 26.97 | 827/832 |

Each arm yielded eight finalists. The score is a composite shortfall in dB, lower is better. Across the matched seeds the median fixed-minus-open score was −0.13 dB. Open 8627 alone accounted for 16 missed cases. The independent starts show that the search can reach working circuits without the archive, but with substantially poorer distortion and impedance scores at this budget.

All 24 passed the nominal audio tests. Full qualification (inventory, protection, tracking and audio) was **4/8 fixed, 3/8 open and 5/8 fresh**. The best passing fixed circuit was 8628 at −106.20 / −91.61 dB THD and −113.25 dB IMD. The best passing fresh circuit by training score was 8624 at −91.95 / −77.71 dB and −99.15 dB IMD. More passes didn't mean better audio.

## What is free

Each amplifier is a differential, finite-gain, 40 MHz gain-bandwidth device with two input nodes and a buffered output. No L/F label, primary feed, local feedback resistor, local capacitor, direct reference subtraction, or recovery route is required by the solver. A resistor, capacitor or switched resistor can connect two passive nodes or a passive node and a buffered source. Both comparator inputs and both detector inputs are nodes of this same network. A capacitor between two pins contributes equal and opposite currents. A switch is a 5 Ω series contact when closed, 10 nS leakage when open and 1 pF across the branch in either position.

Each passive pin or junction has 1 pF to ground (3 pF at comparator and detector inputs). For passive voltage v and buffered sources s, let q = Mv − Ds be stored charge. The solver integrates M⁻¹q and reconstructs v = M⁻¹q + M⁻¹Ds. This avoids numerically differentiating the bridge or reference and preserves charge at mode changes. Independent frequency-domain Kirchhoff tests exercise both input columns and both switch positions. Output clamps still act on the amplifier states at the end of a replay step.

**Still bounded:** 2–5 amplifiers, 44 two-terminal part slots, five auxiliary junctions, one differential comparator (0.35 ns sense pole), one differential detector (1 ns pole) with adjustable peak decay and hysteresis, one shared protection bit. Detector timing, output LC, damper and power stage are still prescribed. No DC rail offsets, current limits on signal sources, buffer loading/noise or transistor-level supply model. Buffered current sense is an ideal 1 Ω transimpedance. No hardware cost or switching-loss advantage is assumed.

To decode [the archive](data/parts.csv), read the two LC coordinates, then 44 tuples (node, node, type, log10 SI value), then damper R/C and delay coordinates, reserved field and amplifier count. Types 0–4 are unused, R, C, nominal-only R and recovery-only R. Nodes 1–4 are comparator +/− and detector +/−, 5–9 are junctions, 10/11 onward are successive amplifier +/− pairs. Nodes 0, −1, −2, −3, −4 are ground, terminal, command, current and bridge. Amplifier outputs start at −5 and count down. Policy fields 1–2 are unused: the circuit, not two integer indices, drives the detector. Use archived physical coordinates directly with `study_plant.matrices`.

## Design

Eight seeds × three arms × 16 batches × 40 proposals = **15,360 draws**. Choose each seed's best diverse [mesh](mesh.md) training result before validation, ignoring all previous held-out results. Translate its parts into the new solver. Translation is an initialization, not an exact equivalence: new pad capacitances, explicit detector loading at pins, actual split resistors and two finite-bandwidth comparator inputs change the plant.

- **Fixed:** keep translated connectivity. Tune each part independently, including formerly tied resistors, plus filter, delay and detector settings.
- **Open:** same initial graph and first-batch parameter mutations, with endpoint moves, additions, deletions and part-type changes. Periodically try a neighboring amplifier count by duplicating a channel and retapping a load, or removing the last channel and reassigning its loads. Invalid transfers can restart from new circuitry.
- **Fresh:** same edit operators, no inherited circuit or component values. Random starts favor locally feedback-stabilized amplifiers with command drive and a terminal-sensing input. This is a construction bias, not uniform sampling of all netlists. The eight seeds are replicates, not paired starting topologies with fixed/open.

Require resistive DC paths in both modes. Reserve up to three in-band parents, then prefer unrepresented topologies, with component values excluded from topology identity. Fixed priorities and score from the [graph pilot](graph.md); no target pole or zero locations. The window is 450–550 kHz at nominal 4 Ω, 8 Ω and open with a 2% damper ceiling. Freeze one in-band training winner per seed and arm, never substitute runners-up. The [13 corners](data/parts-check.csv) include lots 10511–10514. Each of eight new stimuli must pass on both grids (2.5 and 1.25 ns). Also require inventories, tracking within 1% and 10°, positive recovery DC gain and [nominal audio](data/parts-audio.csv). This pass criterion does not require beating a reference amplifier.

Measured switching distortion uses the continuous, linear-amplifier event model. The separate nonlinear replay includes 20 ns dead time, an 80 ns pulse floor, slew and saturation. It checks recovery behavior and tail switching, not exact orbit identity. Do not read distortion as hardware THD+N.

## How much actually changed?

Open proposed 4,722 topologies different from their ancestor out of 5,120 draws (counting repeated proposals). Of 417 shortlisted training passes, 393 differed, and all eight open finalists changed connectivity. Topology identity is the multiset of labeled, undirected endpoints and component kinds, not electrical equivalence. Unused devices can still be present. Fresh generated in-band training finalists in all eight runs, including a two-amplifier and two five-amplifier circuits.

Open beat fixed on training loss in four of eight pairs. [Reverting the wiring](data/parts-restore.csv) on the seven same-count open finalists preserved the tuned values of surviving same-unit parts. For deleted parts and R↔C changes, use the ancestor's value. Recalibrate the source, without retuning anything else. Two reversions moved above 550 kHz; the other five cost 0.04–15.33 dB of composite score. These are local sensitivity checks, not comparisons against reoptimized circuits. In particular the 15.33 dB case, open 8622, failed six replay cases.

[Independent component spread](data/parts-lots.csv): all 24 × 64 response tests passed at nominal delay and 4 Ω, without recalibration. This doesn't ensure in-band production yield. For example, open 8624 stayed in band on 60/64 draws (515.5–555.3 kHz); worst magnitude error 0.142%, maximum impedance 5.07 mΩ and minimum rejection 57.02 dB. The spread test is small-signal only.

## What the open 8624 circuit does

The seed already had a parallel path. Evolution duplicated an amplifier and moved the load to the copy, leaving amplifier 2 with no path to the comparator or detector, even through open-switch capacitance. The remaining loop combines two terminal-sensing paths at amplifier 3 plus: the output of amplifier 4 through 8.85 kΩ and that of amplifier 1 through 8.12 kΩ in series with 176 pF. The comparator normally senses amplifier 3 against the source; protection selects amplifier 1. The detector measures amplifier 1 against the source at 0.20/0.04 rail with 35 µs decay. A switched 794 Ω branch connects its positive input to the RC junction in recovery. The same network can therefore participate in both feedback and detection.

Output filter 28.29 µH / 1.019 µF, damper burden 1.07%, bridge delay 60.87 ns. These are rounded descriptions, not a build specification. Both the original and the [three-amplifier cut](data/parts-pruned.csv) passed 104/104 on both grids, versus 26/104 with protection disabled on the fine grid. Worst reported exit was 146.755 µs. The cut retained all other part values, delay, source trim and thresholds. It is a post-selection diagnostic on the same panel, not a new independent success.

After removing original amplifier 2, rename the remaining devices A (1), B (4) and S (3). Approximate signal connections:

```text
terminal ── 13.36 kΩ ── A+       Aout ── 8.12 kΩ ── J ── 176 pF ───┐
terminal ──  9.97 kΩ ── B+       Bout ── 8.85 kΩ ─────────────────┴── S+

Aout ── 292 Ω ── detector+ ── 794 Ω (recovery only) ── J
command ── 361 Ω ── detector−
Sout ── 364 Ω (normal) ──┐
Aout ── 439 Ω (recovery) ┴── comparator+    command ── 305 Ω ── comparator−
```

| Minus pin | To its own output | To command |
|---|---|---|
| A | 22.11 kΩ; add 13.07 kΩ in parallel during recovery | 116 pF in series with 5.01 kΩ |
| B | 30.22 kΩ ∥ 532 pF; add 701 Ω in parallel during recovery | 3.07 kΩ |
| S | 21.96 kΩ ∥ 731 pF | 4.90 kΩ |

The output damper is 4.47 Ω in series with 195.6 nF. Use `parts_probe.prune` on open 8624 step 13 for the unrounded circuit. [Audio after pruning](data/parts-pruned-audio.csv) agreed to 0.001 dB with all six original measurements. The nominal frequency responses at terminal, detector and comparator also agree in both modes (see `tests/test_parts.py`).

A [second panel](parts_confirm.py) evaluated the pruned circuit only, without retuning or selecting alternatives. It crossed four load types and two delay extremes with four lots per condition and eight new stimuli. [All 256 cases](data/parts-confirm.csv) passed on both grids with zero disagreements. Disabling protection on the fine grid left 64/256 passes. Worst reported exit was 150.465 µs and worst small-signal tracking error was 0.1473%. These are additional samples in the same model, not independent hardware evidence.

### Did the new connection help?

[Hold the 794 Ω branch open or remove it](data/parts-cut.csv) without retuning. The first diagnostic uses approximately 100 MΩ in recovery and keeps the switch capacitance. Both variants still passed all 360 replay pairs and all inventories, and worst exit changed by at most 0.25 µs per corner. Keeping the switch active reduced median per-corner worst saturation time by 0.83 µs versus holding it open, but did not rescue any failures. Removing the device entirely also removed 1 pF of coupling and lowered nominal-mode idle frequency by a median 6.39 kHz across these corners. The cuts have no separate audio qualification. The experiment does not establish that this novel connection is necessary.

### Why not take the lower distortion designs?

[Replays on five grids](data/parts-replay.csv) keep the frozen decisions unchanged:

- **Fixed 8624** exceeded the 6 µs switching gap on the 12 kHz clean tone at lot 10511 on every grid (6.79 µs on the finest), with no false detection.
- **Fixed 8625** beat the fitted Ncore model on all three bridge distortion measurements, output impedance and disturbance rejection. It failed two recovery cases. The open-load miss cleared with refinement. The 4 Ω + 450 µH lot 10513 step missed on all four finer grids. At approximately 0.156 ns, tail error was 6.73% of rail and the switch gap reached 7.12 µs. One good coarse replay would have given the wrong conclusion.

## Reproduce

```sh
# Summarize the archives without repeating the search:
python -m experiments.parts_report experiments/data/parts.csv

# New runs, writing under runs/:
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.parts experiments/data/mesh.csv
python -m experiments.parts_check runs/parts.csv
python -m experiments.parts_report runs/parts.csv --diagnose
python -m experiments.parts_probe
# The last two follow-ups intentionally read the archived 8624 winner:
python -m experiments.parts_confirm
python -m experiments.parts_cut
```
