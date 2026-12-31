# Multimode search and clipping recovery

**Optimize the intended oscillation. Test where the amplifier actually goes.** Neither the number of phase crossings nor the number of additional idle solutions affects fitness, eligibility, tie breaking or the choice of recovery circuit. A crossing, a valid two-edge solution, a locally stable orbit and the destination of a transient are different observations.

## Search and switching measurements

The [historical control](carrier.md) screened out competing idle solutions and required unassisted clip recovery for an audio record. Here `--multimode` drops both restrictions. It targets the idle window midpoint, checks stability of the desired branch through modulation, trims once at 4 Ω, then selects the best audio record across two seeds before any recovery trial. The earlier starts, optimizer, proposal counts, delay scales and distortion objectives are unchanged. This comparison does not isolate which gate cost how many dB. The circuit families themselves still come from a restricted search.

On shiro: two profiles × three circuits × two windows × two seeds × 80 generations × 12 proposals = 23,040 proposals. 20,959 passed the fast screen (`clean` column). `us` is intentionally blank in the search history. Replay at 4 Ω, 8 Ω and open, each at nominal delay and ±5%, checked the intended branch at 85 duties from 0.08 to 0.5. All 108 sweeps passed the existing stability and smoothness checks. All 108 zero-state starts confirmed the target within 124 µs. Additional stable idle frequencies are recorded **after** selection in `other_hz`; e.g. the high-level base 650 design has one near 29.7 kHz at nominal open load and passed 54/54 unassisted returns to zero.

Worst switching distortion in dB over both loaded plants and all three delays. The first two columns of measurements are the standard bridge tests (1/6 kHz × 0.25/0.50; 19+20 kHz × 0.15/0.20 per tone, 22 kHz bandwidth). The next two are separate 0.84 tests, calibrated bridge modulation and fixed-reference terminal output. Each row represents **one** fixed circuit. `rated` is the high-level search label, not a change to the standard targets. `Base` is an active cascade, `quad` adds a biquad, `light` adds the power-limited series RC. 650 and 1000 mean 400–650 and 300–1000 kHz at idle, respectively.

| Search | Circuit | Ceiling kHz | THD | IMD | 0.84 bridge THD | 0.84 terminal THD | Bare returns /54 | Worst protected µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | Base | 650 | −105.28 | −109.80 | −72.17 | −72.10 | 18 | 184.42 |
| Standard | Base | 1000 | −114.07 | −118.62 | −75.86 | −75.35 | 18 | 184.90 |
| Standard | Quad | 650 | −103.97 | −108.76 | −68.54 | −68.07 | 22 | 203.80 |
| Standard | Quad | 1000 | −114.23 | −117.79 | −76.73 | −76.20 | 0 | 299.81 |
| Standard | Light | 650 | −108.85 | −113.60 | −76.14 | −76.19 | 0 | 189.44 |
| Standard | Light | 1000 | −117.81 | −124.49 | −83.71 | −83.96 | 0 | 191.35 |
| High | Base | 650 | −94.28 | −101.82 | −83.89 | −82.36 | 54 | 190.69 |
| High | Base | 1000 | −94.26 | −100.36 | −94.31 | −89.80 | 40 | 225.11 |
| High | Quad | 650 | −90.77 | −98.18 | −82.56 | −80.22 | 54 | 202.57 |
| High | Quad | 1000 | −93.62 | −99.44 | −93.96 | −89.90 | 24 | 250.15 |
| High | Light | 650 | −99.89 | −105.82 | −94.03 | −91.55 | 0 | 215.05 |
| High | Light | 1000 | −111.45 | −116.43 | −107.91 | −105.44 | 0 | 206.32 |

Three useful comparisons at the 1 MHz ceiling:

- The undamped standard cascade meets both standard targets; the old cascade gave −108.33/−113.68 dB. An output damper is not required for that specification in this model.
- `7202-standard-light-1000` improves on −111.27/−116.72 dB with 5.12% instead of 7.86% damping power relative to a continuous 4 Ω, 20 kHz sine. Its 4.34 pF stage is sensitive to parasitics.
- `7201-rated-light-1000` (step 69) also meets both standard targets while improving high-level terminal THD from −91.88 to −105.44 dB. This LFF uses about 29.33 µH / 0.984 µF, 1.164 Ω in series with 1.159 µF across the output (9.60% burden), 54.88 ns delay and 0.999864 trim. The shortest steady pulse was 190 ns. Use the archived coordinates, not rounded components.

[Search history](data/multimode.csv) · [Switching and **bare** clip replay](data/multimode-check.csv)

## Recovery experiment

The nominal circuit is unchanged between policies. For a single rectangular overdrive, an ideal reference window (`|input| > 1`) selects a different comparator input until a timer expires after the drive comes back in range. `lead` uses the existing first lead-stage output minus reference. The other stages continue to evolve, but temporarily cannot command the bridge. `current` uses terminal voltage + 0.5 Ω × inductor current − 1.25 × reference, assuming ideal sensing. Keep all physical states, bridge polarity and pending transitions, including at restoration. This tests temporary order reduction, not a reproduction of an Ncore detector or circuit.

Each trial starts on the intended idle orbit. Test both signs at each of nine corners. The initial pulse was 1.5 for 160 µs starting 0.25 cycles after the rising decision. The additional pulses were 1.1 for 80 µs at phase 0.07 and 2.0 for 500 µs at phase 0.78. These are three combinations, not a factorial sweep. Require the commanded rail for the final 5 µs and confirmation of the **full** fast orbit within 300 µs of return to zero, timer included (four cycles, relative tolerance 0.001).

| Comparator path | 20 µs | 60 µs | 120 µs | 160 µs |
|---|---:|---:|---:|---:|
| First lead stage | 348/648 | 492/648 | 636/648 | 648/648 |
| Current sense | 330/648 | 498/648 | 630/648 | not tested |

Bare: 230/648. The first lead stage at 120 µs passed the initial 216/216 trials but missed 12 severe clips on the high-level light 1000 design. We extended the timer to 160 µs **after** seeing those failures. This is tuning, not independent validation. The worst protected time in the table uses this single timer. The standard quad has only 0.19 µs to spare. Peak complete-cycle rates during lead fallback reached 1.143 MHz, exceeding some nominal idle ceilings. The current path reached 4.80 MHz in the timer sweep.

[Initial panel](data/multimode-recovery.csv) · [Extra pulses](data/multimode-extra.csv) · [160 µs timing](data/multimode-timing.csv)

## Which orbit did it reach?

[Classify the last four complete cycles](data/multimode-lock.csv) at 2 ms after each release to 0, +0.4 or −0.4. Solve the fixed-input operating points separately. The target is the point nearest the intended idle frequency, required to be stable, above 70% of idle and within 0.02 of commanded bridge modulation. Compare state and timing at 0.001 relative tolerance, not just mean frequency. The zero returns overlap the timing panel; these are not 1,944 additional independent disturbances.

| Path | Target | Known competing orbit | Unsettled | Other periodic |
|---|---:|---:|---:|---:|
| Bare | 813 | 783 | 331 | 17 |
| First lead stage, 160 µs | 1,944 | 0 | 0 | 0 |

The high-level light 1000 circuit is the clearest example: **162/162 competing** bare versus **162/162 target** protected. Its nominal idle alternatives near 20–21 kHz are still there after handoff. An unprotected timeout alone would not establish capture. This panel classifies the destination independently of whether the rail held; 93 bare traces and zero protected traces failed that separate check.

The reference detector is ideal, not an internal saturation detector. These are rectangular steps and constant returns, not a clipped music or sine test. The 160 µs bypass can span several audio cycles. The experiment does not bound distortion during handoff, false triggers, switch transients, op-amp saturation, parasitics or behavior on reactive speakers. The next test should use a moving input with repeated clipping and measure how early the nominal loop can safely resume.

## Optimizing the detector location

[Detector pilot](detector.py) · [3,132 trial rows](data/multimode-detector.csv) · [earlier deviation study](README.md#can-internal-deviation-replace-the-watchdog)

Freeze the two light 1000 finalists and the first-stage bypass. **Sensing and switching are independent.** The detector may observe `|v_cap − reference|` or `|stage_i − reference|` for any cascade op amp, even when that stage no longer commands the comparator. The reference-only control senses `|reference|`. Use a 4 MHz leaky peak detector with one tick of latency, hysteresis and continuous state across mode changes, not the scheduled 160 µs hold. The internal signals use high/low pairs 0.25/0.06, 0.9/0.08 or 1.5/0.1 (normalized units), with 15, 30 or 50 µs decay. The reference control uses 1/0.8 with the same three decays; it is **not** the earlier fixed timer. This is a raw deviation detector, not a reconstruction of Ncore hardware or its exact sensing point.

Select from 12 nominal-delay cases per configuration (three loads, both signs, 1.5 for 160 µs to zero and 1.1 for 80 µs to same-sign 0.4). Require a held rail, final target classification at 1 ms without retriggering in the last 500 µs, no early trip and no threshold crossing on clean 0.84 input probes (6 and 20 kHz, two periods each including a one-period ramp, zero-order held at 4 MHz). Break ties by fewer traces with sub-delay bridge pulses in the monitored window through 500 µs after release, fewer visits, then earlier restoration. The clean probes only test triggering. Hold out ±5% delays, a different starting phase, 2.0 for 500 µs to opposite-sign 0.4 and 1.15 for 100 µs to zero. No search over the bypass point in this pilot.

| Circuit | Selected detector | High / low | Decay | Held-out passes | Median restoration | Traces with short pulses |
|---|---|---|---:|---:|---:|---:|
| Standard LFLL | Stage 1 deviation | 0.25 / 0.06 | 30 µs | 24/24 | 125.6 µs | 9/24 |
| High LFF | Stage 3 deviation | 1.5 / 0.1 | 15 µs | 24/24 | 100.5 µs | 2/24 |

Both selected detectors made one visit in each held-out trial. Restoration is the time the comparator returns to the full loop, **not** settling time. The short pulses are a separate implementation issue, not counted as failures here. Several other taps also passed every case. The experiment supports keeping the sensing point variable, not declaring a unique winner. Check internal voltage headroom and realistic saturation before trusting a detector that depends on large internal deviations. Moving returns, repeated clipping, detector clock-phase sweeps and switch loading remain untested on these two designs.

## Reproduce

From the repository root with optimization dependencies and an empty `runs` directory:

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p runs
cp experiments/data/guard-rc.csv runs/
python -m experiments.carrier --multimode --kinds base quad light --bands 650 1000
python -m experiments.carrier_check runs/multimode.csv --multimode
python -m experiments.multimode runs/multimode.csv
python -m experiments.multimode runs/multimode.csv --extra
python -m experiments.multimode runs/multimode.csv --timing
python -m experiments.multimode_lock runs/multimode.csv
python -m experiments.detector runs/multimode.csv
python -m experiments.detector runs/multimode-detector.csv --report
```
