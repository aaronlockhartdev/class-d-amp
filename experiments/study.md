# Fixed-priority synthesis: 250,080 circuit proposals

This is the first large [Stage 2](stage2.md) comparison, not a hardware qualification. [Search](study.py) · [plant](study_plant.py) · [frozen panel](study_panel.py) · [checks](study_check.py) · [report](study_report.py).

## Matched design

16 seeds (8501–8516) × five physical amplifier counts (2–6) × three arms × (82 initial + 15 × 64) = 250,080 proposals. A cell is one arm, seed and physical channel count. Each arm has 80 cells and 83,360 proposals, including rejects and changes to recovery-only components. This counts evaluations, not distinct transfer functions. Each cell gets up to 64 autonomous tests of two detector proposals on six signals. Rejected slots aren't recycled. Compare the actual `estimated`, `attempts`, `tested` and `passed` counts, not just wall time. Caps are equal, not CPU seconds.

| Arm | Allowed search |
|---|---|
| `retrofit` | Evolve for nominal audio through batch 11, disregarding recovery results. Freeze the best nominal design passing the shortlist delay checks. In the last four batches change only recovery resistors and detector, not the comparator tap or any nominal matrix entries. Up to 16 autonomous tests per late batch. |
| `retained` | Joint search. In recovery tap the first stage, either untouched (`nested`) or with feedback reconfiguration (`switch`). Up to four autonomous tests per batch. |
| `free` | Joint search with the same cap as retained. Also allow reconfiguration without bypass (`same`) and an independent lead stage fed by the terminal (`independent`). The auxiliary amplifier uses one of the allocated channels. |

Free means no containment rule **within this grammar**. It does not explore every legal electrical network. The retrofit arm uses a same-order implementation rather than every possible retrofit. A difference between arms need not be caused by search order alone.

All three start with matched component coordinates. Mix three paths: perturb the `LFF-down-same` or `LFLL-down-same` [paired](paired.md) donor, draw a lead core with fresh correction stages, or cross a new core with inherited stages. No Stage 1 parents. Later batches mutate components, cross in more lead cores and occasionally interchange lead and feedback sections. The first section stays a lead. The detector sees a difference between two accessible nodes, not a fixed list of detector types. Every tested circuit gets the first-stage deviation control and a competing mutation of the tap pair, thresholds and peak memory. See [priorities](priorities.md) for the fixed ranking and corrected delay initialization. No rotating objectives.

Screen 4 Ω, 8 Ω and open at nominal delay, checking the shortlist at ±5%. Use 300 kHz–1 MHz idle and follow the fast branch to 8% duty, with symmetric operation on the other side. Alternative **nominal** modes have no selection cost. Recovery has a single-mode screen and a separate dense inventory at validation. A screen pass is not evidence of autonomous recovery.

The audio proxy is the worst excess in dB over −110 (6 kHz at 0.50), −100 (6 kHz at 0.84) and −115 (19/20 kHz at 0.20 each) at the 4 Ω bridge. Negative `loss` is better. This is not measured terminal distortion. Derive one fixed input trim per circuit from the 4 Ω nominal 1 kHz response. Test both policies under signed steps, clean operation and a burst at three training corners including an inductive load. Select a detector by misses, visits, pulse deferrals, last restoration and limiting time. Rank joint parents by misses, audio loss, deferrals, restoration, limiting time and visits. A training failure cannot beat a passing pair for better audio.

## What the simulator includes

- Shared inductor current, terminal and damper voltage, stage outputs and feedback capacitors; a switched branch never resets stored voltage. Lead sections require a separate state for the 2 pF feedback stray. Parallel-feedback sections add that stray to their capacitor.
- Effective switch on-resistance 5 Ω and open-branch leakage 10 nS. Comparator mux with 330 Ω isolation per throw and 4 pF input capacitance. Two fixed throws are modeled even when routed to the same signal. Component lots vary power L/C and damper C by ±5%, resistors by ±1%, stage capacitors by ±5%, switch resistance and parasitic capacitances by ±20%. Lots are shared between switch positions. Reactive loads are series R–L, not complete loudspeaker models.
- Finite 40 MHz GBW and 100 dB DC gain. Autonomous replays project op-amp outputs to ±1.25 rail and 20 rail units/µs and enforce 80 ns minimum bridge width. A deferred transition is a limiter intervention, not an emitted short pulse. The detector samples every 250 ns and takes another tick to actuate. Search replays use approximately 5 ns steps with propagation delay an exact integer number of steps.
- The output RC leg is sized for at most 10% of 4 Ω load power at 20 kHz at nominal values. This is not a thermal model. No transistor dead time, charge injection, switch skew, input noise, overload storage, current protection or board layout extraction. Numerical qualification cannot authorize a build.

## Frozen checks

The panel was specified before launching the search. `freeze()` refuses incomplete or duplicated batches. Keep the best zero-miss recorded batch winner per cell by loss, visits, deferrals, restoration and limiting time. No replacement after checking. Empty cells still count against the arm.

1. Nine 4/8/open × delay corners and four new lots (three inductive loads and open). Check fast nominal stability and pulse widths over 85 duty samples. For recovery, require one stable solution on the sampled grid and at ten fixed-input levels, without unresolved or rail outcomes. This is a numerical inventory, not proof that other attractors cannot exist.
2. Four signed overdrives, two moving bursts and two clean controls per corner at both ~2.5 and ~1.25 ns. Perturb detector thresholds ±2% and peak decay ±5% on new lots. Require the [tracking gates](priorities.md) at both resolutions. Count disagreements as failures. Replay disabled protection as a control at the fine resolution. `passes` counts the intersection; diagnostics such as visits and restoration are from the fine run. Last restoration is not settling; nonlinear tracking is not an exact orbit classification.
3. Run switching audio measurements separately on all six resistive load/delay combinations. Report bridge THD/IMD and rated terminal THD separately. These use the event-driven linear-amplifier model including passive parasitics, **not** the timestep-limited protection simulation. Do not infer distortion under saturation or with protection active.

## Reproduction

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs
cp experiments/data/{paired,multimode}.csv runs/
python -m experiments.study runs/paired.csv
python -m experiments.study_check runs/study.csv
python -m experiments.study_report runs/study.csv
```

`runs/study.csv` has 3,840 batch records when complete. `runs/study-check.csv` has 13 rows per frozen design; `runs/study-audio.csv` has six. Preserve exact coordinates, detector values and trim. Compare at equal channel counts and inspect late training improvements before deciding whether to extend the search. Do not use validation failures to tune a second round and then call the same panel independent.
