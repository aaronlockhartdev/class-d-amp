# Generating for load margin, diversity and recovery

Follow-up to [component generation](generation.md). These CPU studies ran on shiro. The only prior designs replayed were the independently generated passive batch winners, for diversity analysis. No Stage 1 archive, coefficients, circuit seeds or learned priors entered these searches.

## 1. Which carrier target survives load and delay changes?

[Generator](conditioning.py) · [counts and replay indices](data/conditioning.csv) · [denser check](conditioning_check.py) · [all perturbed measurements](data/conditioning-check.csv)

We used the same 528 graph class, physical-coordinate sampling, LC, 50–150 ns delay bounds and fast screen as before. Each arm gets the same 128 fresh component assignments per graph per seed, counting missing brackets as attempts. Fixed targets solve the 4 Ω idle edge equation for delay. Uniform draws a target between 400 and 650 kHz. The multi-load method instead:

1. For each load (4 Ω, 8 Ω, open), find delay roots of the square-wave edge equation at 400 and 650 kHz by bisection when bracketed.
2. Partition the allowed delay range by these roots. At each interval midpoint, require opposite signs of the edge mismatch at the two frequencies **on all three loads**.
3. Use the midpoint of the widest qualifying interval. Check the full switching conditions as usual. This is a proposal heuristic: it can miss multiple roots, includes no stability guarantee and does not test every intermediate load.

Seed 410 selects targets by nominal pass count. Seeds 411–412 test those choices. The adaptive rule picks the highest-count fixed target separately per graph, breaking ties toward higher frequency. The global rule picked 640 kHz, the highest tested. No per-graph benefit in total yield was evident.

| Rule | Test passes / 135,168 | Distinct graphs / 528 |
|---|---:|---:|
| 450 kHz | 0 | 0 |
| 500 | 1,869 | 313 |
| 525 | 4,670 | 337 |
| 550 | 7,521 | 342 |
| 575 | 10,119 | 343 |
| 600 | 11,225 | 344 |
| 625 | 11,626 | 343 |
| 640 | 11,771 | 341 |
| Uniform | 5,335 | 335 |
| Per-graph fixed target | 11,739 | 343 |
| Multi-load midpoint | 14,640 | 350 |

The multi-load method yielded 24.4% more passes than 640 kHz but also took 16.48 vs 13.39 summed worker seconds. Fast-screen throughput per worker was similar. As before, unresolved idle roots exclude a pass; these counts are sensitive to numerical precision.

**Why not target 640 kHz?** From the 327 graphs with passing picks in all three of 575, 640 and multi-load on seed 412, sample 64 graphs and replay each arm's lowest worst-radius pick with the independent 22-duty harmonic scan. At nominal delay all passed. At −5% delay all 64 of the 640 kHz picks exceeded 650 kHz, as did 12 multi-load picks. All 575 kHz picks passed. All arms passed at +5%.

### Follow-up after the stress test

On a fresh seed (413), add a guarded midpoint: shrink each delay interval [a,b] to [a/0.95,b/1.05] before selecting its midpoint. Discard empty intervals. This also reserves margin inside the design delay limits. Repeat the denser check on 64 random graphs among the 329 common to all six arms. In validation the physical delay is perturbed, not clipped back to the design bounds.

| Generator | Nominal fast passes / 67,584 | Graphs | Dense passes at all three delays / 64 |
|---|---:|---:|---:|
| 575 kHz | 5,123 | 336 | 64 |
| 600 kHz | 5,718 | 331 | 64 |
| 625 kHz | 5,885 | 334 | 61 |
| 640 kHz | 5,921 | 336 | 1 |
| Multi-load | 7,359 | 344 | 55 |
| Guarded multi-load | 5,893 | 340 | 64 |

All misses were over-frequency at −5%. Guarding kept 80% of nominal multi-load passes. Use it when delay tolerance matters, with 600 kHz as a simple control. These are selected winners on common graphs, not a robust-yield estimate for all proposals. The guard is not a guarantee between samples or against other tolerances.

## 2. How different are 350 viable passive graphs?

[Profiles and clustering](behavior.py) · [representatives, nearest neighbors and cluster IDs](data/behavior.csv)

Replay 1,369 archived batch winners. Take one representative per graph by lowest worst sampled spectral radius across the five previous arms. Compute sense/terminal gain and phase from nodal equations at 81 logarithmic frequencies from 20 Hz to 2 MHz. Compare the maximum absolute difference across all measured coordinates, divided by each coordinate's tolerance. Complete-link clustering cuts at distance 1, so every pair in each group satisfies the specified tolerances. This is a grouping of **sized examples**, not proof of electrical equivalence or a minimum cover.

| Features | Half tolerances | Default | Twice tolerances | Representatives with a neighbor within default |
|---|---:|---:|---:|---:|
| DC-normalized shape: 0.5 dB, 3° | 246 | 172 | 98 | 268 |
| Operation: idle on each load 10 kHz, worst radius 0.05 | 154 | 85 | 43 | 334 |
| Shape + operation | 297 | 233 | 137 | 198 |
| Both + absolute DC gain 1 dB and delay 5 ns | 334 | 298 | 211 | 101 |

Of 344 graphs with more than one winning assignment, 340 exceeded the shape tolerances between at least two settings, and all 344 exceeded an operating tolerance. Preserve more than one operating point per graph and use these distances for archive diversity, not hard graph deletion. The selected objective and numerical thresholds matter; this does not compare internal swing, noise, sensitivity or nonlinear recovery.

## 3. Does an inherited extra channel improve audio and recovery?

[Paired experiment](directed_growth.py) · [all 48 families, including coordinates and misses](data/directed-growth.csv)

Each seed (1301–1348) builds six fresh one-channel batches. Select a parent, then compare three alternatives at the same 384 proposal budget each. Cold and inherited children append the same second stage (R, F, G, each with either stage shunted) with identical new component draws. Cold redraws the original block; inheritance jitters its normalized coordinates by σ = 0.08. Retuning applies that identical jitter to the parent without adding a stage. The passive graph stays fixed after parent selection. All use the unguarded multi-load midpoint in normal operation and the same delay in the shunted configuration. Both must pass the fast screen.

Measure up to two lowest worst-radius survivors per 64-draw batch. Require recovery for both clip signs, then minimize 1 kHz terminal THD in dB at 0.5 peak into 4 Ω plus 0.1 times worst recovery in µs. Training uses an 80 µs over-range step at ±1.35 times the 4 Ω DC sense voltage at unit bridge drive. Each tested tone is gain-calibrated and must track within 2%. The budgets match component attempts, **not** switching evaluations or wall time.

For a fixed two-level stimulus, a reference-window switch shunts the selected feedback resistor with 1 kΩ while the reference is over range. At one quarter idle cycle, step out of range; on return to zero remove the shunt. Carry physical state, bridge polarity and pending delays through both transitions. No target state is injected at release. This models an instantaneous detector on the input, not a realistic clip sensor or a learned release policy. Confirmation requires four matching cycles including section states at relative tolerance 0.001 within 300 µs. It is not a bound on every output excursion.

Freeze all winners before using the following measurements for comparison. Recheck both configurations on the dense duty grid. Report worst 6 kHz terminal THD (harmonics 2–5) at 0.75 peak over 4 and 8 Ω. Hold ±1.5 times the original reference scale for 160 µs on 4 Ω, 8 Ω and open, then measure worst recovery across those six releases. Replay the same steps with the shunt disabled. All 1,152 switched holds reached the commanded rail for at least the final 5 µs.

| Arm | Fast passes / 18,432 | Training measurements | Median training THD | Median test THD | Recoveries / 288 | Median worst µs |
|---|---:|---:|---:|---:|---:|---:|
| Parent | 807 | 283 | −99.95 | −68.88 | 286 | 73.63 |
| Cold second channel | 730 | 371 | −98.97 | −69.31 | 288 | 89.73 |
| Inherited second channel | 6,495 | 565 | −101.44 | −67.81 | 288 | 69.60 |
| Retuned one channel | 13,400 | 576 | −93.66 | −66.84 | 288 | 73.14 |

The parent's recovery median excludes seed 1345, which missed two releases. For paired differences, negative means inheritance was better. A difference of medians need not equal the median paired difference.

| Inherited minus | Complete pairs | Median ΔTHD | Median Δrecovery | Better THD | Faster recovery | Better on both |
|---|---:|---:|---:|---:|---:|---:|
| Original parent | 47 | +1.42 dB | −3.22 µs | 12 | 27 | 10 |
| Cold child | 48 | +1.32 dB | −12.88 µs | 16 | 31 | 13 |
| Retuned parent | 48 | −0.92 dB | −0.09 µs | 36 | 27 | 20 |

Inheritance produced 8.9× as many feasible children as a cold start. Its training THD advantage over cold starts reversed on the different tone, amplitude and loads. Against retuning, it offered a small audio improvement and almost no median recovery improvement. Don't reward growth itself. Include higher-frequency and higher-level audio during selection, with separate holdouts.

**The shunt is not a safe default.** Disabled, all 1,152 control releases recovered. Among 191 winners with complete recovery in both configurations, enabling the shunt shortened worst-case recovery in 72 and added a median 22.46 µs. Keep no intervention as an eligible policy. This comparison is for the same selected circuits, not a separately optimized unprotected population. There is no op-amp saturation, slew limiting, detector latency, switch injection or nonzero-input release here.

## Reproduce

Use the locked project environment, the original passive CSV in experiments/data and a fresh output directory. These commands overwrite run files, not the archives.

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.conditioning --workers 14
python -m experiments.conditioning_check --workers 14
python -m experiments.behavior
python -m experiments.directed_growth --workers 14
python -m unittest discover -s tests -p test_generation.py
```

The conditioning output includes 2,433,024 attempts (528 graphs × 128 draws × 36 arm/seed combinations). Growth adds 73,728 attempts across 48 paired families. The behavior script also writes the full frequency profiles in runs. Floating-point differences can change unresolved-root exclusions and which winners are selected.
