# 500 kHz challenge: constraint or target?

**Question:** can a circuit outside the requested switching-frequency window be useful as a parent? The experiment compares parent selection, not two sets of specifications. Both implementations have to idle at 450–550 kHz with nominal parts and delay at 4 Ω, 8 Ω and open. The window does not constrain the modulated frequency. The ±5% delay and component-lot checks and the recovery configuration use 300 kHz–1 MHz. Multiple nominal solutions carry no penalty; the recovery configuration needs one stable mode in the numerical inventory.

## Search

[challenge.py](challenge.py) runs eight seeds × two forms (`LFF`, `LFLL`) × two arms × 12 batches of 32 = 12,288 proposals. Both arms start with the same population per seed and form and have the same ceilings on proposals and nonlinear evaluations. Failed slots do not get reallocated. More out-of-band circuits get screened in the target arm, so elapsed costs differ. All runs use fixed priorities. The recovery topology varies on the same schedule in both arms: same-order reconfiguration, switched first-stage bypass, same-order reconfiguration, then unchanged first-stage bypass. Four fresh draws per generation; remaining proposals perturb inherited coordinates when parents exist. Half the proposals in each arm try solving for delay at 475–535 kHz before screening. Allowed delay is 53–200 ns. That means both strategies can adapt a fast starting template before the first gate.

- `hard`: admit only in-band candidates. Keep the six lowest-loss passing parents.
- `target`: keep up to three passing in-band parents first. Fill the six places by adding 12 dB per octave of worst absolute deviation from 500 kHz over the three loads to the search loss. The four-slot replay shortlist reserves up to two slots for in-band candidates. Only in-band winners are eligible for final implementation.

`ancestor_hz` is the highest nominal idle frequency across the three loads of **any selected ancestor** in the current run, not necessarily the immediate parent or its 4 Ω frequency. Zero means no selected ancestor. The archive stores the best passing in-band design of each batch. This can establish a route existed; it cannot prove the high-frequency step was necessary.

The [plant and detector](study.md) retain the same limits except for a tighter RC damping budget. Map the damper to ≤2% of 4 Ω load power at 20 kHz, with margin for component variation. The score combines shortfalls in dB from 6 kHz bridge THD (−110 at 0.50 and −100 at 0.84), 19/20 kHz IMD (−115 at 0.20 each), loaded output impedance (3 mΩ) and series bridge-error rejection (60 dB). Use the maximum shortfall plus 0.1 times the mean. No claim that these are NC1200 specifications. Screening uses an averaged idle response over 20 Hz–20 kHz at 4 Ω. For a series impedance Z and terminal admittance Y, the disturbance response is `1/((1+ZY)(1+loop gain))` and the response to injected terminal current is Z times that. [Independent validation](challenge_check.py) replaces the external input column with each test injection in turn and solves the closed-loop state equations. Series-error rejection is not supply PSRR.

## Frozen validation

Use the [previously specified panel](study_panel.py), not a new independent sample of unseen load types. Freeze one in-band winner per arm, seed and form before replaying 13 corners × eight patterns at two resolutions. Each arm had 16 starts. The hard arm returned 16 in-band finalists, the target arm 14. Six in each arm passed all 13 corners. The 18 rejected finalists passed the inventories but missed at least one autonomous replay. Across the 14 paired starts with an in-band result from each, the hard arm had lower training loss in 10. Only three pairs passed both sets of checks; the hard arm had lower loss in all three. Eight target finalists had an ancestor above 550 kHz; three passed every check, including these paths:

| Seed | Stages | Highest ancestral idle | Final 4 Ω idle |
|---|---|---:|---:|
| 8622 | LFLL | 774 kHz | 511 kHz |
| 8624 | LFLL | 844 kHz | 529 kHz |
| 8628 | LFF | 826 kHz | 524 kHz |

The time-domain screen holds both gates off for 20 ns (rounded up to whole simulation ticks) and clamps the switch node by inductor-current polarity during blanking. Keep gate timing separate from actual node edges. The power comparison repeats a 400 µs idle trace at 0 and 20 ns with a hypothetical ±50 V bridge: 30 nC gate charge at 10 V, 5 µJ per hard turn-on, 10 ns overlap and 0.9 V diode drop. This is a sensitivity model, not total dissipation. In particular, ideal diode clamping does not account for the time or charge needed to commutate the output capacitances. The precise distortion measurements are separate event-driven simulations without dead time or clipping; never treat the timestep replays as ppm audio measurements.

The [Ncore fit](../docs/putzeys-validation.md) uses the existing assumed 4 Ω LC split and direct comparator injection, not published parts. The common 12-step comparison uses the same capacitor-deviation detector and no individual op-amp clipping projection for either loop. The fitted proxy switches to just the real lead section and leaves its nominal states running. It did not recover with this particular policy. This is **not** the Ncore detector or a reproduction of its hardware recovery behavior. The main 13-corner checks of generated designs do include finite headroom and slew. Power table `own` uses the evolved detector, `common` the shared detector, `off` no protection; all three are distinct from the main validation panel.

## What the fast lineage bought

[Search](data/challenge.csv) · [checks](data/challenge-check.csv) · [power](data/challenge-power.csv) · [audio](data/challenge-audio.csv). One hard-arm recovery survivor failed 6 kHz terminal tracking, leaving five hard and six target designs with both recovery and complete audio. The following are nominal 4 Ω bridge measurements (22 kHz bandwidth) and averaged small-signal extrema over 20 Hz–20 kHz. The first design has the lowest combined search loss among survivors. The second has the lowest 50%-level 6 kHz THD but much worse distortion at high modulation.

| Design | Idle kHz | 6 kHz THD 50% / 84%, dB | 19+20 kHz IMD 0.20 each, dB | Max mΩ | Min rejection dB |
|---|---:|---:|---:|---:|---:|
| Hard LFF 8624 | 528.13 | −91.39 / −84.13 | −96.80 | 18.32 | 45.35 |
| Target LFLL 8624 | 528.93 | −104.00 / −66.16 | −107.61 | 15.88 | 42.98 |
| Ncore fit | 496.15 | −106.70 / −97.50 | −111.11 | 3.28 | 51.40 |

The faster ancestors opened viable routes, not a clear overall advantage. The fitted loop is still ahead at this resource budget. Don't infer a limit for all circuit structures from two forms and eight seeds. To inspect the archived rows without rerunning the search: `python -m experiments.challenge_report experiments/data/challenge.csv`.

## Reproduce

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.challenge experiments/data/paired.csv
python -m experiments.challenge_check runs/challenge.csv
python -m experiments.challenge_report runs/challenge.csv
```
