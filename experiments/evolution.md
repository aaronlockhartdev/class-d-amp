# Matched evolutionary comparison at 500 kHz

[Search](evolution.py) · [qualification](evolution_check.py) · [paired report](evolution_report.py)

Eight independent starts (12001–12008) × four arms × 128 batches × 64 proposals = **262,144 proposals**. Within a seed all four arms start with the same 64 random component graphs, down to the values. Thereafter each population can inherit only from itself. No historical circuits, scores, architectures or held-out results enter the optimizer. The [scratch generator and its physical envelope](scratch.md) are unchanged.

| Arm | What changes relative to scratch |
|---|---|
| Control | None. Keep up to three in-band elites and fill the six-parent pool by score, favoring distinct wiring. |
| Diversity | Reserve one replay slot for electrical novelty, preserve new wiring for up to four selections and use electrical distances to fill parent seats. Also try local graph edits and crossover. |
| Local | Spend 16 of 64 proposals on paired coordinate steps around surviving graphs with the current amplifier count. |
| Combined | Both treatments plus one parent seat for a circuit that missed exactly one nonlinear training case. It expires after four selections and is never eligible as a finalist. |

Each arm has the same proposal and replay **ceilings**, not a fixed elapsed time. All use the existing staged checks: two-mode stability and carrier screen, response and estimated distortion, at most four shortlisted designs for delay extremes and nonlinear training, then independent qualification of the frozen winner. Unresolved solves cannot produce parents. The two diversity arms keep up to two in-band elites, or the best frequency-penalized survivor if none is in band. Oldest eligible novel wiring gets priority for the protected seat. Distance is farthest-first within the finite pool. Its coordinates are normal and recovery frequencies and their shifts between 4 Ω and open load, tracking error, phase, log trim, THD change with level and log output impedance. Each difference is scaled and clipped before calculating Euclidean distance. No target topology, pole placement or Q enters the descriptor.

The diversity arms spend up to 12 existing slots on weak or parallel additions, series insertion, node splits and merges, impedance scaling or swapping all branches at one node with another parent of the same size. Invalid edits fall back to the ordinary proposal. The original amplifier duplication, deletion and rewiring operators remain available. Local tuning uses opposite steps on one component log value, LC, delay or damper coordinate at a time. Those rows bypass carrier retargeting. The step starts at 0.04, grows by 20% after a replay-passing local improvement over its parent, otherwise shrinks by 10%, bounded to 0.002–0.15. All children compete by the original score. The arms compare packages, not the separate effects of each operator.

## Qualification and readout

Freeze the minimum training loss among zero-miss in-band survivors per seed/arm, earliest batch on ties. Count missing finalists; never replace a failed winner. Remove components unreachable from the comparator and detector, retaining switch parasitics and any live input pad as a passive junction. If the pads cannot fit, leave the circuit intact. Do not retune. Run all validation on this implementation, including a fresh nominal measurement. Training scores are for the original circuits.

The primary comparison is the number fully qualified out of eight starts per arm. Require the existing carrier, tracking, recovery, bridge and fixed-source audio checks **and** no amplifier clipping or slew limiting on either clean stimulus at any of 13 corners on either grid. Keep the older pass count visible. The clean-signal counters sum time per amplifier across the two stimuli and both grids; they are a binary gate, not a single-event duration. This additional gate does not change the training rule. Separate 4 Ω component spread is the count of 64 lots with successful tracking and idle frequency in 450–550 kHz. It is diagnostic, not full hardware yield.

Report measured loss for qualified finalists using the same five shortfalls as training, with precision bridge THD/IMD and nominal impedance and rejection. Count meeting all five targets separately: a negative composite alone is insufficient. Compare losses only within seeds with two scores; also report arm-only and control-only survivors. Show effective amplifier and component counts, parent diversity (mean pairwise distance; zero for fewer than two parents), search CPU hours and improvement per CPU hour from batch 32 to 128 for seeds already in band by batch 32. CPU time includes worker-side compilation and excludes held-out testing. Operator pass counts include shortlist bias, so they are not causal estimates.

## Results

[Training and lineage](data/evolution.csv) · [held-out panel](data/evolution-check.csv) · [spread](data/evolution-lots.csv) · [precision audio](data/evolution-audio.csv)

All 32 populations returned a finalist. Thirteen passed all qualification gates. None of those thirteen reached all five nominal performance targets.

| Arm | Qualified / 8 | Best / median measured loss among qualifiers (dB) | Median parent distance | Search CPU h |
|---|---:|---:|---:|---:|
| Control | 4 | 21.56 / 23.20 | 2.23 | 2.75 |
| Diversity | 2 | 23.14 / 23.46 | 5.35 | 2.37 |
| Local | 2 | 21.00 / 21.69 | 1.86 | 2.61 |
| Combined | 5 | 22.60 / 23.20 | 5.02 | 1.97 |

Local 12003 had the best qualified loss; combined qualified one more start than control. Only one, two and three seeds respectively qualified in both control and each treatment. This is too little paired evidence to declare a winner. Diversity 12007 met the five nominal bridge and small-signal targets (−111.77 / −100.36 / −120.35 dB, 1.92 mΩ, 60.74 dB) and passed all 104 time-domain cases. It still failed the recovery inventory and clipped on amplifier 1 on clean signals at **all 13 corners**. The precision audio result omits this limiting and cannot be treated as realizable performance.

## Pipeline check, separate from the eight study seeds

Seed 13001 used just 16 batches per arm, 4,096 proposals in total. It was run before adding the explicit `winner` ID to the training log. Its [training](data/evolution-smoke.csv), [replay](data/evolution-smoke-check.csv), [spread](data/evolution-smoke-lots.csv) and [audio](data/evolution-smoke-audio.csv) results are not part of the main comparison.

| Arm | Training loss ↓ | Mean parent distance | Effective amps / parts | Lots passing / 64 | Measured loss ↓ |
|---|---:|---:|---:|---:|---:|
| Control | 24.11 | 1.47 | 3 / 18 | 64 | 24.11 |
| Diversity | 25.39 | 3.28 | 2 / 16 | 63 | 25.39 |
| Local | 24.46 | 1.71 | 3 / 21 | 64 | 24.45 |
| Combined | 29.54 | 3.22 | 2 / 19 | 60 | unresolved tone simulation |

Each passed all 104 replay cases and clean headroom checks. Three completed precision audio; none met all five targets. This checks operator execution and failure handling. One short run cannot rank the search policies.

## Reproduce

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.evolution && python -m experiments.evolution_check
python -m experiments.evolution_report
```

`runs/evolution.csv` resumes automatically at complete population boundaries. `python -m experiments.evolution_report --training` compares only complete four-arm blocks. The full report requires the matching `evolution-{check,lots,audio}.csv` files. Per-arm/seed proposal ID is `64*step + slot`, zero based. Each `lineage` token is `parent:second_parent:operation:outcome`. `-` means absent parent or not viable; `v` viable but not shortlisted; `s` shortlisted without a resolved training result; integers count training misses. `parents` and `winner` store proposal IDs. Parent pools may include out-of-band designs. Neither candidate promotion nor reporting imports any previous study's netlists.
