# Loaded RC graphs and the cost of faster recovery

[Search](loaded.py) · [plant](parts_plant.py) · [qualification](loaded_check.py) · [prior experiment](evolution.md)

## Question

Does explicitly rewarding faster recovery change audio quality or the probability of qualifying? Compare `range` against `recovery` within eight matched starts (14001–14008). Each gets 128 batches of 64 proposals, 65,536 per arm. No historical circuits or test results enter either population. Both use the same changes below. Do not attribute differences from the earlier four-arm experiment to any single one of them.

## What is physically connected

`net:loaded` preserves the variable main LC and bridge, but removes the mandatory damper. Its two legacy genome fields are ignored. Any RC network on tap −1 now draws current from the terminal through a shared 100 mΩ connection and 100 pF pad. These are model assumptions, not optimized damper values. The connection keeps the observed terminal voltage continuous when a capacitive tap sees a discontinuous source. All branches share the charge-coordinate nodal solve; admittance feeds back into terminal KCL on every integration step. Branches between junctions, ground and this contact can use 1 Ω to 10 MΩ and 1 pF to 10 µF. Every proposed branch still uses at least one positive pin or junction. There is no mandatory RC pair.

Differential inputs can tap physical source, output contact, passive and input nodes through ordinary components. Voltage sensing is sparse: mutate a connection, do not enumerate all pairs. Sensing a drop across a resistor does not require a dedicated branch-current variable. Using tap −3 adds a 10 mΩ inductor shunt and a 10 MHz single-pole buffer with gain 100 (nominal 1 V/A). The output tap reuses the former damper state and the current sensor reserves one state for batching. No access to numerical state variables as if they were probes. The bridge, reference, amplifier outputs and sensor buffer are still stiff source models. The graph does not grow extra inductors or arbitrary ideal current sensors.

The power screen solves the driven closed-loop small-signal network at the nominal 4 Ω audio frequencies. Sum branch dissipation from voltage drops and real conductances, including the trace and any sense shunt. Reject if this exceeds 2% of load power at any sampled frequency. This does not model switching losses, physical device ratings, supply currents, common-mode limits, or thermal behavior. Keep the batched dense NumPy solve: the plant is 21–30 states at nominal load. As a local timing check, building a batch of 64 took 0.71–0.89 ms across sizes (single-threaded, best of five averages of 20 builds). This measures matrix construction only, not end-to-end throughput or a comparison with a sparse library.

## Selection

* Reject invalid component types, values, terminals and floating DC networks. Require a possible command path and switching feedback path to the comparator in both modes; do not count an open switch's parasitics as a path. This is necessary, not sufficient. Both clean training signals must avoid clipping and slew limiting. The shared temporary one-miss parent seat is not a finalist slot.
* Carrier frequency is a range, not a quantity to maximize or minimize. Outside 450–550 kHz penalize distance in octaves to the nearest edge during parent selection. Inside the range there is no frequency penalty. Root selection and delay proposals still use the 500 kHz region. The other existing stability, tracking, trim and qualification gates remain.
* For signed dB deviations `g = [THD50 + 110, THD84 + 100, IMD + 115, 20 log10(mΩ / 3), 60 − rejection]`, minimize `max(g) + 0.1 mean(g) + 0.25 mean(g[:2])`. All five objectives continue improving beyond their reference values. The earlier augmented minimax already had nonzero slope below target; this increases the weight of both THD levels. These are engineering weights, not calibrated preferences. Keep the analytical distortion estimator in training. Precision bridge and fixed-source terminal tests remain held out.
* Both arms measure the later of detector release and the end of the last post-release output tracking deviation ≥6% of full scale, relative to stimulus release. The metric includes circuits that never trigger the detector. Only `recovery` adds worst training settling time / 100 µs to the population loss. Both arms use identical detector tuning. The coefficient is a test of one trade-off, not a universal exchange rate.
* Use the combined search strategy, with lineage-specific radii and paired one-, two- or four-coordinate moves. Only replayed local trials adjust the radius; topology changes start at 0.04. Keep the first two shortlist seats when available, then spend additional seats on electrically distinct candidates (distance ≥2 from parents and current shortlist), at most eight per batch and 512 total, reserving two per remaining batch. These are ceilings, not equal wall time.
* Save each zero-miss, in-band replay in the `eligible` column. Compute a separate six-objective non-dominated set from these records for analysis, never for replacement or validation selection.

## Independent readout

Freeze one lowest-loss eligible training winner per seed and arm, without replacement. Preserve terminal loads during pruning. Use 13 corners, eight new stimuli per corner, both time grids, per-amplifier clean headroom, 64 additional lots and both precision audio modes. Count fully qualified starts including missing finalists in the denominator. Compare settling, THD, IMD, impedance and rejection directly on seeds where both arms qualify; the two selection losses are not comparable.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.loaded && python -m experiments.loaded_check
python -m experiments.loaded_check --report
```

The search resumes only at a validated whole-population boundary in `runs/loaded.csv`. Repeating the qualification command without `--report` regenerates the derived files.

## Results and diagnostic replay

[Training and lineage](data/loaded.csv) · [corners](data/loaded-check.csv) · [lots](data/loaded-lots.csv) · [training frontier](data/loaded-front.csv) · [original audio failures](data/loaded-audio.csv) · [repaired audio replay](data/loaded-replay.csv)

All 16 starts produced frozen finalists. The initial precision run resolved none. The matrix integrator allows 8,192 Taylor windows of at most `4 / ‖A‖∞` seconds each. With the fast contact state this covered at most 323–349 ns per segment; the nominal idle interval from bridge transition to next decision was 775–932 ns. The previous modal path excluded dynamic reference inputs. The repaired path subtracts the sinusoidal forced response, propagates the remaining modes with their individual bridge gains, and restores the forced state at the boundary. The ramp starts at a known comparator crossing. Recording that explicitly prevents roundoff from scheduling a duplicate switch.

All 16 audio replays resolved on both machines. The six measurements per finalist agreed to within 0.000001 dB across machines. No training, retuning, substitution, or change to the qualification panel. Values below are simulated 4 Ω bridge medians across **all eight** finalists per arm, not just qualifiers.

| Arm | Qualified | THD50 | THD84 | IMD |
|---|---:|---:|---:|---:|
| Range | 6/8 | −90.84 | −76.98 | −97.94 |
| Recovery | 5/8 | −89.69 | −76.11 | −94.21 |

Only 14002, 14005, 14007 and 14008 qualified in both arms. Median paired differences (recovery minus range): −38.96 µs worst settling, −0.10 / +0.32 dB THD, +1.71 dB IMD, +2.21 mΩ and −0.81 dB rejection. These four pairs do not establish a general trade-off. Recovery 14005, for example, saved 126.5 µs but lost 7.94 dB at 50% modulation.

### What went wrong in selection?

* **Unstable distortion estimates.** All 227 eligible training records with estimated THD84 ≤ −100 dB came from recovery 14002 and 14003. Not one survived changing the duty grid from 9 to 17 points. The two winners went from −109.68 and −129.45 dB to −66.07 and −77.49 dB. Actual switching replay gave −73.80 and −76.70 dB; extending the bridge measurement to 16 cycles gave −73.78 and −76.67 dB. The denser estimate is a useful disagreement check, not ground truth.
* **Few viable starting circuits.** Through the first batch with retained parents, the identical initial populations drew 7,232 circuits per arm. Of 5,370 structurally valid proposals, just 40 passed both mode screens and 22 had finite scores. After that point only 27 of 12,524 fresh draws across both arms had finite scores, and only five received nonlinear scores. None had at most one miss. Following both parents through crossover, every eligible record in each population descended from a single founder, the same one in both matched arms. Wiring diversity within a family did not preserve independent families.
* **No hidden all-target winner.** Among 3,775 eligible replay records the best estimated THD50 was −101.83 dB, minimum impedance 21.07 mΩ and maximum rejection 41.94 dB (separate extrema). Reranking those records alone cannot meet the targets. This does not rule out good circuits among proposals that were not replayed.

Run `python -m experiments.loaded_audit` for archive diagnostics. With the study files in `runs/`, `python -m experiments.loaded_check --replay` remeasures only audio into a separate file; add `--report` to read it without simulation.

## Independent-family retest

`python -m experiments.loaded --islands` runs the revised search. Follow it with `python -m experiments.loaded_check --islands` for the frozen panel, or add `--report` to read existing results. The prefix is `runs/islands`, separate from `runs/loaded`. Keep both arms, the same eight seeds, 8,192 proposals per start, the 512-slot shortlist ceiling and all final gates. The extra grid and switching checks cost CPU time; compare measured CPU hours as well as proposal counts.

* Each start has four [independent populations](islands.py). No parents or crossover partners move between them. Mutation, electrical diversity and local radius adaptation work within a population. Ages count its own visits, not other populations' batches. IDs in `lineage` remain global within each start.
* Give each population at least 12 batches. Continue equal turns until at least three have each had six additional batches after their first eligible replay. Then alternate round-robin turns with a batch for the best mature population. If three never mature, keep allocating equally. Count populations with an eligible circuit, not just populations created.
* Preserve up to two temporary parents when the usual selection is empty, otherwise one. Prefer fewer nonlinear misses, then finite analytical candidates, then smaller operating-limit violations and finally more locked mode/load combinations. Structural validity and a nominal RUN lock are prerequisites. These extra parents must produce offspring that pass the full screen to contribute to a finalist. Restart a stalled unsuccessful pool after five visits without progress.
* Recheck finite analytical candidates at 17 duty points before shortlisting. Rank on the worse estimate of each of THD50, THD84 and IMD. For robust shortlisted candidates, resolve differences over 3 dB by simulating the affected bridge tones before scoring. Reject unresolved replays. Log the number refined, disagreements, switched checks and failures. The final evaluation reruns all tones on the pruned winner. Nominal bridge tones used to settle disagreements are no longer independent measurements; the fixed-source tests, panel and lots remain outside training.

Compare against [the repaired baseline](data/loaded-replay.csv), not the original solver failures. This is a joint intervention; it does not identify the effect of any single change.

### Retest results

[Search](data/islands.csv) · [frontier](data/islands-front.csv) · [panel](data/islands-check.csv) · [lots](data/islands-lots.csv) · [audio](data/islands-audio.csv)

All 16 starts produced eligible circuits in at least two islands. Across the eight seeds, 26/32 range and 25/32 recovery islands contributed. Qualification was 4/8 and 6/8 respectively. Median switched THD50/THD84 was −90.10/−76.75 dB for range and −90.13/−76.38 dB for recovery. Only two seeds qualified in both arms. More independent families did not close the audio gap.

## Where high-gain circuits fail

Run `python -m experiments.loaded_diagnosis` and `python -m experiments.loaded_landscape` to regenerate the following read-only diagnostics in `runs/`. These counterfactuals are not additional search entrants. No historical wiring, measurements or values enter the optimizer.

[Nominal measurements](data/diagnosis.csv) · [carrier screens](data/diagnosis-carriers.csv) · [training replays](data/diagnosis-training.csv) · [corner replays](data/diagnosis-panel.csv) · [local changes](data/diagnosis-local.csv)

Hold the original scratch trim, delay, policy and surviving parts fixed. Start with the original pruning rule for all four steps. First remove the damper from terminal KCL while retaining buffered taps. Then introduce the real contact. Finally reconnect the old series branch through ordinary R and C slots, subtracting the nominal trace resistance from R. This last step is a diagnostic control, not a generator. Neither circuit uses current sensing. Power is worst sampled resistive dissipation relative to load power, not total switching loss.

| Seed / model | 4 Ω bridge THD50 / THD84 (dB) | mΩ | Rejection dB | Power % | Complete corners | Clean headroom |
|---|---:|---:|---:|---:|---:|---:|
| 11023 original | −113.54 / −99.66 | 3.09 | 59.68 | — | 13/13 | 0/13 |
| 11023 undamped, buffered | −112.24 / −97.22 | 3.40 | 58.84 | — | — | — |
| 11023 loaded | −112.24 / −97.22 | 3.40 | 58.84 | 0.008 | 8/13 | 0/13 |
| 11023 loaded, restored | −113.59 / −99.50 | 3.08 | 59.70 | 0.893 | 9/13 | 0/13 |
| 11028 original | −131.82 / −111.30 | 0.64 | 62.32 | — | 10/13 | 13/13 |
| 11028 undamped, buffered | −129.02 / −108.47 | 0.75 | 61.02 | — | — | — |
| 11028 loaded | −129.02 / −108.47 | 0.75 | 61.02 | 0.0002 | 4/13 | 13/13 |
| 11028 loaded, restored | −131.25 / −110.71 | 0.65 | 62.20 | 0.553 | 9/13 | 13/13 |

The panel is the more recent loaded panel, not the original scratch panel. Complete and clean are separate gates. The idealized tone simulation does not apply nonlinear internal limits. Treat 11023 as a failed design even when its ports look good. Applying loaded pruning directly to its raw genome (`loaded-all`) keeps a fourth amplifier attached to the terminal and makes clipping worse. Switching the only recent shunt user (recovery 14006) back to ideal current observation changed both THDs by less than 0.05 dB. Do not generalize from that single case.

* Both historical circuits lose their normal open-load duty sweep when the damper is removed, **before** real loading is introduced. 11023 reaches a sampled radius of 1.125. 11028 loses a valid sweep and its idle frequency falls to 445.4 kHz. The two ordinary parts recover the nominal six mode/load screens for both circuits. Neither exceeds the 2% resistive limit. The full panel remains harder: lots with different state layouts are not matched component by component.
* Restored 11028 passes all six strict training cases and all five nominal targets (IMD −127.19 dB). It fails the 4 Ω overload two-tone case at all three delay scales and the normal inventory at reactive lot 14103. At nominal delay the 2.5 ns grid passes but 1.25 ns fails; diagnostic repeats at 0.625 and 0.3125 ns also fail, with about 12 µs maximum switching gap versus a 6 µs limit. Restored 11023 clips during the clean reactive training case and fails clean headroom on every panel corner.
* At 4 Ω use the selected idle modulator gain and transport delay to form the signed return ratio L, S = 1/(1+L) and T = 1−S. Check that S times the open plant matches direct closed-loop disturbance injection. At 20 kHz the 16 new finalists have median |L| 37.37 dB, phase −48.76°, |S| −37.44 dB and |T| −0.077 dB (individual medians). Loaded 11028 has 71.91 dB of loop gain there. These are audio-frequency measurements, not phase margins or a switching stability proof.
* For each pruned recent finalist, vary each active part, L, C and delay individually by ±1% within bounds. Recompute nominal calibration as the search does and use the conservative two-grid electrical score, excluding settling. Of 771 changes, 15 improved the score by more than 0.1 dB. Eleven of those lost the carrier window. The best improvement surviving the linear and carrier checks was 0.143 dB. These are screening results, not nonlinear qualifications.
* Among 2,004 eligible island records, 42 had a resistor below 20 Ω and 23 a capacitor above 10 nF between power-capable nodes (junctions, terminal, ground). None had both, even without requiring the two to be connected together. The earlier 3,775 records also had zero. These retrospective thresholds describe coverage, not requirements or a preferred circuit. A next test could mutate several connected primitives together, then validate the whole edit and optimize its values before competing for a parent seat.

## Coordinated structural retest

Run `python -m experiments.loaded --structured`, then `python -m experiments.loaded_check --structured`. This is a joint intervention against the archived islands line. Same eight paired seeds, two objectives, four isolated populations, 8,192 proposals per start, at most 512 nonlinear shortlist slots and the same qualification criteria. No ancestors or diagnostic circuits enter the search. Report CPU time separately because proposal types have different costs.

* Up to 12 even rows per batch insert two or three parts connecting different pins at a common junction. Validate the whole edit, including DC connectivity in both modes. Half of endpoint draws use the subset with broader component bounds. Values mix independent log-uniform draws and a shared impedance scale. Component types are sampled independently; no particular network or set of component values is required.
* Keep one promising insertion per batch outside parent selection. On the next visit to that island and amplifier count, use 12 rows for paired changes to six coordinates including the new components and delay. On the following such visit, resubmit the center, the best improving probe if any, and full and half joint steps if at least two directions improved. Unfinished edits at the end receive no extra evaluations. Even rows keep their actual delay throughout.
* Compare partial circuits by the number of sequential mode/load screens passed, breaking ties with 1 minus the sampled radius at the last attempted load. A missing sweep is worse than a finite radius at that tier. Rank viable probes on the conservative two-grid performance score plus the existing out-of-window penalty. Do not count the insertion or probe rows as eligible results. A matured structure may take one existing shortlist slot without displacing the leader. It must clear the same stability, disagreement, nonlinear and carrier gates as any other finalist.
* The log distinguishes `graft`, `probe`, `mature` (unchanged center), `best-step` and `guided` (combined directions). `developing` counts insertions with a provisional rank, `screened` those with finite two-grid scores, and `promoted` mature proposals with nonlinear replay results. Counts describe records, not independent designs.

### Results

[Search](data/structured.csv) · [frontier](data/structured-front.csv) · [panel](data/structured-check.csv) · [lots](data/structured-lots.csv) · [audio](data/structured-audio.csv)

Both runs spent 131,072 draws and returned 16 frozen finalists with resolved precision audio. All summary medians below include failures; qualification includes all 13 corners, clean headroom, precision audio and nominal lot status. The two arms share seeds and some finalists, so these are not 16 independent comparisons.

| Metric | Islands | Coordinated |
|---|---:|---:|
| Eligible island populations / 64 | 51 | 34 |
| Nonlinear tests / training passes | 7,809 / 4,415 | 5,943 / 2,787 |
| Eligible records / with both power-scale values | 2,004 / 0 | 1,037 / 52 |
| Search CPU hours | 4.39 | 3.78 |
| Qualified range / recovery (out of 8 each) | 4 / 6 | 2 / 2 |
| Median bridge THD50 / THD84 (dB) | −90.10 / −76.61 | −89.53 / −76.58 |
| Best bridge THD84 (dB) | −79.23 | −77.61 |
| Median output impedance / rejection | 43.06 mΩ / 37.54 dB | 43.72 mΩ / 36.18 dB |
| Median 20 kHz return ratio (dB) | 37.37 | 36.97 |

Of 23,972 valid insertions, 12,198 had a provisional rank and 3,943 had a finite two-grid electrical score. The run spent 20,664 probes on 1,722 insertions; 1,528 reached resubmission. Of 5,218 resubmissions, 810 returned nonlinear results, 538 were retained as parents (including nursery seats) and 191 were eligible. Joint steps contributed 129 of those eligible records, best single steps 51 and unchanged centers 11. These are selected replays, not a randomized comparison between step types. The 52 records with both power-scale values span 19 wiring signatures in six starts; neither finalist with both values qualified.

Only seeds 14006 and 14008 qualified in each arm. All 12 other finalists missed at least one transient pattern. Four also failed recovery-mode inventory and one missed clean headroom. No normal-mode inventory failed. One non-finalist (range 14006, step 72, index 9) appeared to meet both impedance and rejection targets, but a precision 50% bridge tone failed its carrier/tracking check. Do not treat it as a high-gain solution.

The extra coverage came at a cost. The protected slots displaced most ordinary local proposals (26,256 → 2,902); eligible records from that operator fell from 1,048 to 19. That is a confound, not proof that the joint edits themselves hurt. The next controlled test should preserve the local allocation, taking a smaller structural budget from other proposals. Keep these results separate from the baseline and do not promote the combined policy on this evidence.

## Transfer-function diagnosis

**All 32 finalists resemble the simpler phase-shift references more closely than any of the three higher-order fits.** Remove a constant dB offset and compare the RMS magnitude difference over 1 kHz–1 MHz on a dense log grid. AES Fig. 2 is nearest for 29 finalists, Philips UcD for three. Among the 16 structured finalists the median distance is 1.11 dB to Fig. 2, 3.09 to UcD, 8.79 and 7.82 to the two higher-order AES fits, and 11.86 to the Ncore fit. This compares shapes, not circuit identity.

![Magnitude and phase compared with component references and fitted models](plots/transfer-references.png)

With command held fixed, let G be bridge-to-comparator feedback before inversion and delay. The plots show the magnitude of L = g₀ G exp(−sτ), with g₀ the idle modulator derivative, and the unwrapped fundamental phase including delay, **not** the paper's signed harmonic edge phase. These are estimates, not a stability or THD test. Each model retains its own delay and idle frequency; the Ncore fit uses the branch closest to 500 kHz. The shaded bands mark audio up to 20 kHz and the search window. See [model provenance](../docs/putzeys-validation.md): the higher-order curves are fits to published plots, not measured hardware or recovered schematics. Philips uses the patent's 6 Ω model; synthesized circuits and Fig. 2 use 4 Ω.

| Model | Idle kHz | L at 1 kHz | 14 kHz | 20 kHz | 100 kHz | 500 kHz | Phase at 20 kHz |
|---|---:|---:|---:|---:|---:|---:|---:|
| Islands median | 548 | 37.4 | 37.5 | 37.4 | 19.1 | −2.9 | −49° |
| Structured median | 542 | 36.1 | 37.0 | 37.0 | 18.6 | −3.0 | −42° |
| AES Fig. 2 | 449 | 34.6 | 33.9 | 33.1 | 16.2 | −5.8 | −55° |
| Philips UcD | 396 | 25.1 | 25.8 | 26.4 | 13.6 | −7.9 | −27° |
| AES first fit | 633 | 49.5 | 70.5 | 49.9 | 16.2 | −1.2 | −174° |
| AES second fit | 654 | 48.6 | 60.6 | 48.7 | 16.2 | −0.8 | −158° |
| Ncore fit | 496 | 53.6 | 65.3 | 53.9 | 11.3 | −4.3 | −164° |
| Restored 11023 | 545 | 83.1 | 64.3 | 60.6 | 11.3 | −2.9 | −168° |
| Restored 11028 | 540 | 62.2 | 73.0 | 73.4 | 15.7 | −3.0 | −202° |

Magnitudes in dB. The higher-order fits show a 12–23 dB rise over 1 kHz around 13–14 kHz, then a steep decline with substantial phase recovery. The structured finalists rise by at most 3.14 dB anywhere from 1 to 20 kHz. Their median is already **above** the Ncore fit at 100 kHz. Increasing broadband gain would miss the distinction.

![Separation of bridge-to-terminal and effective feedback shapes](plots/transfer-decomposition.png)

For the loaded circuits, separate G into bridge-to-terminal P and the ratio G/P. The ratio includes all taps, not just terminal feedback. Relative to 500 kHz, P contributes +48.0 dB at 20 kHz in the structured median, versus +50.4 and +51.3 in the two restored controls. **G/P contributes −8.7 dB versus +13.1 and +25.0 dB.** The gap is mainly in the feedback shape. Restored 11028 has a sharp 17.2 kHz resonance; 11023 instead falls from a much higher low-frequency gain. Neither qualifies. A resonance is not a requirement.

### Where the shapes disappear

Neither archived search retained a high-contrast eligible record (0/2,004 and 0/1,037). To look upstream, independently generate 32,768 fresh proposals, 16,384 one-step variants around the 16 unpruned structured winners, and 16,384 attempts to add a connected insertion to the same variants. These are diagnostic draws, not a replay of rejected genomes or new contenders. Insertion attempts can fail for lack of space. As in the search, half the ordinary rows are offered delay retargeting; protected insertions keep their delay. The groups are not independent experiments.

For a scale-independent proxy measure the smaller of the 1 and 20 kHz magnitudes relative to 500 kHz, before delay. Require at least 48 dB ('contrast') and separately test for at least 6 dB rise over 1 kHz at any of 12, 14, 16, 18 or 20 kHz ('peak'). Require a finite, positive-real-direction feedback path at 1 kHz. All three higher-order fits and restored 11028 meet both; 11023 meets only contrast. These descriptive thresholds cannot establish that a candidate has the correct phase, gain or distortion. Neither is a search objective.

| Stage | Total | Contrast | Both |
|---|---:|---:|---:|
| Structurally valid | 56,396 | 4,996 | 92 |
| Stable open-loop poles in both modes at 4 Ω | 46,788 | 3,704 | 65 |
| Sampled stable RUN idle at 4 Ω (300–1,000 kHz) | 27,732 | 100 | 0 |
| RUN duty sweep at 4 Ω | 26,618 | 74 | 0 |
| RUN sweep through open load | 24,516 | 16 | 0 |
| Both modes through open load | 21,846 | 4 | 0 |
| All three RUN frequencies in 450–550 kHz | 9,451 | 2 | 0 |
| Finite provisional two-grid score | 8,587 | 2 | 0 |

The last row precedes switched verification, delay corners and nonlinear trials. Counts are sequential, not isolated effects. Most of the loss happens **before fitness ranking**. In particular, among fresh draws, 2,515 high-contrast candidates pass the pole check but only 37 reach stable idle and none reach the window.

As a separate control on those 3,704 pole-stable, high-contrast proposals, scan 21 target frequencies from 450 to 550 kHz and eight delay intervals from 53 to 200 ns. Solve the periodic edge residual at bracketed roots, then test waveform and cycle stability. Only 289 had a bracketed root, 148 returned a finite waveform radius, 98 were stable at idle and 73 passed a 4 Ω RUN duty sweep. Among the 65 meeting both proxies, the counts were **4 → 2 → 0 → 0**. Both restored controls passed the retimed sweep. This finite scan can miss roots; it does not prove impossibility. It does show why retuning delay alone is a poor substitute for developing the audio shape and the switching path together.

Reproduce with `python -m experiments.transfer_shapes` and `python -m experiments.shape_funnel`. [Per-design data](data/transfer-shapes.csv) · [Per-batch counts](data/shape-funnel.csv). The `retimed-*` rows are a separate branch from `poles`, not input to `idle`.

## Can rejected circuits be tuned back into operation?

**Yes for idle oscillation. Not yet for recovery.** A fixed-topology experiment on the 65 pole-stable draws above (35 fresh, 18 mutated, 12 insertions) compared four policies. Each start got its own budget, with no competition or crossover: 16 batches of 16 joint component perturbations in opposite pairs, with the same random numbers across policies. Delay was fitted separately for every proposal, trying 500, 477.5, 522.5, 455 and 545 kHz in order until the first 4 Ω duty pass. We varied two decisions:

- **Stage only vs guided.** The control advances on discrete progress (root, waveform, stable idle, duty, RUN loads, SAFE loads, frequency window, preliminary electrical score). Guided selection also breaks ties using the edge mismatch relative to the signed delay slope before a root exists, then crossing polarity, cycle radius or electrical score as available. Both policies get the same delay search. This tests the combined guidance, not any one term.
- **Free vs protected.** Free parents can move anywhere. Protected parents must retain the starting pair of shape features. This is a diagnostic constraint, not a proposed fitness target. All children, including those outside the protected region, are counted separately by shape.

| Policy | Stable idle, any shape | All RUN loads, any shape | Finite two-grid score, any shape | Stable idle, both features | 4 Ω duty, both features |
|---|---:|---:|---:|---:|---:|
| Stage only, free | 28 | 22 | 3 | 0 | 0 |
| Guided, free | 56 | 47 | 11 | 3 | 1 |
| Stage only, protected | 25 | 13 | 1 | 4 | 2 |
| Guided, protected | 32 | 21 | 1 | 12 | 6 |

Counts are starts out of 65 that reached each stage at least once, not independent circuits or qualification passes. Free guidance gained 29 stable starts and lost one relative to stage only. None of the finite scores retained even the 48 dB contrast alone. A separate delay check on saved high-contrast duty survivors (fitted delay plus 53–200 ns at 1 ns spacing) found two of seven starts retaining both features could pass all RUN loads, but neither passed SAFE. Of 28 retaining contrast alone or better, two reached the frequency window with both modes; one needed trim over 22, the other dissipated 7.78% against a 2% ceiling. Delay selection matters but does not remove these failures.

### The transition band exposed a different group

An upper-audio rise need not be followed by a steep decline. From 20 to 35 and 65 kHz the 65 starting circuits fell by a median 3.6 and 15.1 dB, at most 7.1 and 22.0 dB. The three higher-order fits fell by at least 11 and 29 dB respectively (rounded). An exploratory second pass found **20 other** pole-stable draws (18 fresh, two insertions) with ≥48 dB contrast and drops of ≥10 and ≥28 dB. None overlapped the 65. Repeating the four policies with the decline in place of the peak produced one start retaining these features through all RUN loads, under guided protection. Neither it nor any other start in this group passed both modes. The two studies used 87,040 perturbations total, excluding the initial evaluations and follow-up delay scans.

![Rolloff 19 compared with earlier feedback shapes](plots/transfer-rescue.png)

**Rolloff 19** (insertion batch 175, valid row 84, guided/protected step 15) is diagnostic only. At nominal 4 Ω on the intended 500 kHz branch, switched bridge THD50/THD84/IMD measured **−111.98/−91.65/−116.63 dB**. Estimated worst output impedance was 3.016 mΩ and rejection 58.71 dB. The response falls by 15.7 dB by 35 kHz and 38.9 dB by 65 kHz relative to 20 kHz, without a 14 kHz peak. Do not use these nominal figures as performance after overload.

| Load | RUN stable idle modes, kHz | SAFE stable idle modes, kHz |
|---|---|---|
| 4 Ω | 11.57, 500.00 | 11.66, 492.51 |
| 8 Ω | 14.08, 465.59 | 14.25, 457.52 |
| Open | 33.58, 426.55 | 33.62, 417.56 |

The open-load carrier is out of band. SAFE retains a low-frequency competitor and fails the duty sweep at 8 Ω and open load. On the 4 Ω nonlinear panel with the untuned `BASE` detector, both clean cases passed and all six overloads failed at both 2.5 and 1.25 ns. No overload returned to RUN within 260 µs; reported switching rates were 8–17 kHz. This is consistent with low-frequency capture but does not identify the exact orbit under limiting. The SAFE change barely shifts either 4 Ω mode. Next test whether independent changes in SAFE can suppress the unwanted mode without spoiling RUN, and assess the load window when fitting delay. Keep the existing physical and recovery gates.

`python -m experiments.shape_rescue --report` or add `--rolloff` for the second group. Omit `--report` to regenerate. [Rise records](data/shape-rescue.csv) · [Rolloff records](data/shape-rolloff.csv). Each row stores the best proposal per start, policy and reporting subset (`any`, `contrast`, `both`); `stage` is 0–8 in the order above, starting with no bracket. `merit` only orders proposals within a stage. No evolutionary parents, ranking rules or local-refinement slots were changed.

## Overlapping staged pilot

`python -m experiments.staged` then `python -m experiments.loaded_check --staged`. New matched seeds 15001–15008, four isolated populations per start (2–5 amplifiers), 64 batches of 64 proposals per arm and seed. Both arms have 256 nonlinear shortlist slots per start, not equal CPU time. They share the same fresh core generator, edge-residual guidance, two-grid distortion check, nonlinear tests and final ranking. No archived ancestors or transfer-function targets. The on-disk checkpoint resumes only at a complete seed/arm boundary.

Every four visits to a population in the staged arm:

1. **Discover.** Draw and mutate only fixed R/C connections. Neither RUN-only nor SAFE-only branches, detector pins 3/4 nor a detector policy are available. Discovery evaluates only normal operation. Its six-parent bank never receives complete circuits and cannot submit finalists.
2. **Develop recovery.** Copy those cores; keep LC, delay and existing component values fixed. Add two detector taps and try zero to two switch throws, including converting existing resistors to RUN-only paths. Recheck the assembled plant, including parasitics. The four nonlinear slots saved on discovery are available here in addition to the usual four.
3. **Joint refinement.** Retain full designs separately, including unsuccessful recovery attempts. Mutate wiring, component values and detector settings. Keep fresh immigrants and 16 paired local proposals when parents exist.
4. **Simplification.** Continue joint search with eight deletion or switch-removal attempts per batch. Repeat the cycle without stopping either parent bank.

The control uses joint search instead of visits 1 and 2. In both arms, ranking adds settling time in units of 100 µs, 0.05 per populated link and 0.25 per switch throw to electrical loss. This is a size preference, not a package count. Only in-band zero-miss full circuits can win. **The loaded search and held-out inventory now permit competing stable solutions in both modes**; the recovery screen still requires a working branch, not merely a safe transient. The inventory still rejects unresolved solutions and rails. Historical archived panels used the stricter single-mode SAFE rule. Do not directly pool them with this pilot.

| Results | Joint | Staged |
|---|---:|---:|
| Draws | 32,768 | 32,768 |
| Nonlinear tests / training passes | 951 / 328 | 854 / 347 |
| Eligible in-band records / populations | 132 / 8 | 103 / 12 |
| Frozen finalists / 8 starts | 6 | 6 |
| Qualified / 8 starts | 1 | 2 |
| Median switched bridge THD50 / THD84 (dB), all finalists | −84.59 / −68.82 | −82.73 / −73.27 |
| Best THD84 (dB), all finalists | −74.61 | −74.60 |
| Median impedance (mΩ) / rejection (dB) | 38.09 / 32.96 | 76.88 / 30.83 |
| Search CPU hours | 0.529 | 0.426 |

All 8,192 discovery proposals had **zero switched components and zero detector connections**; 156 passed the performance shortlist checks. Of the staged arm's 103 eligible records, 20 came from recovery, 41 from joint refinement and 42 from simplification. No seed qualified in both arms. Both staged qualifiers (15003 and 15007) had detector taps but **no switched branches**, and passed all 104 held-out cases with the detector disabled too. No finalist had multiple stable SAFE modes at the sampled command points. This pilot found intrinsic recovery, not evidence that staging solved active recovery for high-performance multimode designs.

[Search](data/staged.csv) · [Training frontier](data/staged-front.csv) · [Held-out panel](data/staged-check.csv) · [Lots](data/staged-lots.csv) · [Switched measurements](data/staged-audio.csv)

## Performance discovery alone

`python -m experiments.discovery` runs only the four independent performance banks per seed (15001–15008). Each gets 128 visits of 64 proposals instead of four visits. The first 128 batches across the 32 banks exactly reproduce the pilot's discovery counts (valid, discovered, in-band and refined) and best core scores. No switched links, detector connections, recovery tuning, overload tests or transfer-shape targets. The longer run took 4.01 search CPU hours for 262,144 proposals. The nominal 450–550 kHz window applies at 4 Ω, 8 Ω and open load. The broader stability and delay checks still apply; `best_core` can be outside the nominal window, whereas `loss` and saved coordinates are for the best in-window core of each batch.

| Visits per bank | Banks with an eligible design | Best in-window loss | Median bank-best loss among those eligible |
|---:|---:|---:|---:|
| 4 | 7/32 | 38.04 | 48.08 |
| 16 | 19/32 | 32.97 | 38.57 |
| 32 | 30/32 | 28.83 | 35.88 |
| 64 | 32/32 | 8.36 | 32.19 |
| 128 | 32/32 | 1.73 | 31.04 |

Of 5,825 in-window shortlist passes, 1,017 had another stable idle solution at one or more loads. Nine of the 32 frozen bank winners had that flag, including all three below loss 10. No replacement after testing. Nominal response and switched bridge tones both resolved for 29 winners (two unresolved tones and one response cross-check mismatch). Fifteen also passed both held-out clean signals at all 13 corners on both time grids with the detector disabled. These are **not** overload or startup qualifications.

| Seed / bank | First visit below 10 | THD50 / THD84 / IMD (dB) | mΩ | Rejection (dB) | Clean passes |
|---|---:|---|---:|---:|---:|
| 15007 / 0 | 55 | −113.19 / −98.15 / −120.48 | 2.88 | 55.95 | 52/52 |
| 15002 / 1 | 85 | −111.53 / −98.02 / −116.76 | 2.27 | 58.76 | 0/52 |
| 15003 / 2 | 112 | −137.87 / −134.78 / −111.92 | 5.43 | 49.55 | 0/52 |

The last two clipped internally even on clean signals. Their switched-tone numbers describe the unclipped model only. **15007 / 0**, visit 128, is the strongest clean result: five amplifiers and 32 populated links, no saturation or slew limiting and a worst clean switching gap of 4.05 µs. A separate nominal 4 Ω check at the bridge-calibrated tone levels also showed no internal limiting on either grid. A 1,500-harmonic idle sweep found stable pairs at 29.48/548.84, 30.58/534.69 and 32.35/519.93 kHz at 4 Ω, 8 Ω and open respectively. The next best clean winner measured −78.77 dB THD84. More discovery time made a large difference in one bank, not across the entire population.

[Search and core coordinates](data/discovery.csv) · [Nominal measurements](data/discovery-audio.csv) · [Clean headroom panel](data/discovery-clean.csv)

## Recovery handoff feasibility

`python -m experiments.handoff` uses only the archived 15007 / 0 performance core. This is a prototype, not a comparison across seeds. The first pass held the core fixed, sensed terminal minus command through two 1 kΩ taps, and tried opening one existing resistor or adding one switched resistive connection. Two small joint batches varied component values and detector settings. After seeing the one-switch failures we tried a second switch on the selected joint circuit, then explored seven detector memory times. The follow-ups are exploratory, not blind replications.

| Circuit | Proposed / in-band training replays | Overloads passing both grids | Complete corners | Nominal bridge THD84 |
|---|---:|---:|---:|---:|
| Bare core | — | 6/78 | 0/13 | −98.15 dB |
| Fixed core, one switch | 286 / 46 | 28/78 | 3/13 | −98.24 dB |
| Joint, one switch | 192 / 141 | 27/78 | 3/13 | −98.13 dB |
| Joint core plus second switch | 286 / 112 | 73/78 | 6/13 | −98.13 dB |

All four passed all 26 clean cases without limiting or detector visits. None passed all six training cases. We froze the best attempts for diagnosis, not qualification. The shortlist ranking prioritized misses on training at 5 and 2.5 ns. The first arm inherited an extra settling term from `graph.batch` in addition to `staged.cost` (constant across its 46 replays); this can favor joint children when mixing parents. Do not compare scalar objectives between stages.

The two-switch design connects 18–10 through 95.6 Ω and 6–2 through 866 Ω only during recovery (plus modeled switch resistance). Normal operation retains both stable idle solutions: 29.3/549.2 kHz at 4 Ω, 30.4/535.1 at 8 Ω and 32.1/520.5 open. The recovery state had only the upper solution at the two resistive loads in the dense nominal sweep, but still had two at open load. Measured THD50/IMD were −113.50/−120.76 dB, impedance 2.85 mΩ and rejection 56.12 dB.

All five transient misses were the long negative step at open load or the 8 Ω inductive lot. On the finer grid the detector exited at 208–226 µs, too late for the required final 60 µs in normal mode within 260 µs. An extra 500 µs of observation showed normal operation in all five; the original failures stand. The timing sweep could not eliminate the training miss and retained 39.27 µs to minimize retriggering. The alternate panel passed 97/104 cases and 6/13 complete corners. The two-switch circuit passed all ordinary 4 Ω and 8 Ω corners on both panels. On the original panel seven SAFE inventories had unresolved points and one RUN inventory failed. Startup and hardware behavior were not tested.

[Training attempts](data/handoff.csv) · [Frozen circuits](data/handoff-picks.csv) · [Audio](data/handoff-audio.csv) · [Panel](data/handoff-check.csv) · [Timing](data/handoff-timing.csv) · [Alternate panel](data/handoff-alternate.csv)
