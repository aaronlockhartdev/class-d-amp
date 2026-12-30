# Which component generator finds usable switching loops?

Stage 1 is a benchmark only. These experiments use no earlier controller, fitted transfer, learned distribution or optimization archive. A pass means a **sampled switching screen**, not adequate audio performance, clipping recovery or buildability.

[Follow-up investigations](generation-followup.md): multi-load delay margins, behavioral diversity, and paired switching measurements of inherited growth and clipping recovery.

## 1–2. Enumerate passive networks

[Graph rules and circuit equations](circuits.py) · [generator](generation.py) · [all counts and replay indices](data/generation-passive.csv)

We exhausted a bounded graph class, not all possible circuits. Node 0 senses the output for the comparator, 1 is the power terminal, 2 is ground. The other comparator input gets the reference. Allow up to two anonymous internal nodes, 2–4 resistors and 1–2 capacitors. Each edge must be on a simple sense-to-terminal or sense-to-ground path that stops at the first boundary. Require resistive paths to both boundaries and a DC connection for every node. Exclude parallel duplicates of the same type and untapped two-edge same-type series pairs. Canonicalize the two possible internal node labels. Do not merge graphs by ideal transfer.

| Resistors | One C | Two C |
|---:|---:|---:|
| 2 | 2 | 1 |
| 3 | 15 | 43 |
| 4 | 56 | 411 |

The first 61 graphs are the small study; they are included once in the 528, not drawn again. Each arm gets 256 attempts per graph (same uniform draws, seed [2718, graph index]). The 30 µH / 680 nF LC includes 30 mΩ winding resistance and actual divider loading. Input impedance is infinite. We eliminated algebraic node voltages using the capacitor incidence matrix. The 4 Ω plant sets delay, then the **same components and delay** must work into 8 Ω and open circuit.

- **A:** independent log-uniform 1–100 kΩ, 10 pF–1 nF and uniform 50–150 ns delay.
- **B:** log resistor ratios to the first resistor within one decade, then common impedance within bounds. Sample log time constants relative to the geometric mean resistance within one decade of 1/(2π × 500 kHz), intersected with the same capacitor bounds. Same delay draws as A. This changes the sampling distribution, not just the coordinates.
- **C:** B component values; solve the fundamental phase condition for delay at 500 kHz.
- **D:** B values; bisect the periodic square-wave edge mismatch at 500 kHz over the delay bounds. No bracket costs an attempt. This solves an edge equality, not stability.
- **E:** exploratory follow-up after seeing D's load losses. Same as D at 575 kHz. This is not evidence that 575 kHz is optimal.

| Arm | Small passes / 15,616 | Small graphs / 61 | Full passes / 135,168 | Full graphs / 528 | Worker seconds / passing graph, full |
|---|---:|---:|---:|---:|---:|
| A | 348 | 40 | 2,728 | 342 | 0.027 |
| B | 455 | 37 | 3,649 | 332 | 0.032 |
| C | 9 | 4 | 80 | 46 | 0.209 |
| D | 248 | 38 | 1,832 | 305 | 0.038 |
| E | 1,289 | 41 | 10,219 | 344 | 0.036 |

Full funnel (counts, not percentages). Each load column requires the previous stages. Idle and duty columns refer to 4 Ω. The last two columns are diagnostics **before** excluding unresolved or competing roots.

| Arm | Delay in range | Idle waveform | Stable idle | Duty | +8 Ω | +open | Of those, uncertain |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 135,168 | 17,417 | 17,323 | 17,302 | 9,095 | 4,685 | 1,746 |
| B | 135,168 | 20,847 | 20,722 | 20,700 | 11,253 | 5,541 | 1,721 |
| C | 36,392 | 35,775 | 35,653 | 35,629 | 10,280 | 269 | 189 |
| D | 31,410 | 31,388 | 31,132 | 31,003 | 23,185 | 3,324 | 1,418 |
| E | 25,605 | 25,535 | 25,283 | 25,109 | 24,195 | 14,926 | 4,248 |

The strongest nominal generator (C by stable idle count) was the worst across loads. Raising the exact target traded nominal hits for more passes at open circuit. Even before uncertain-root exclusions, E retained 14,926 vs D's 3,324. Keep a free-delay control: A found almost as many distinct passing graphs as E at lower time per graph.

Across arms, 41/61 small graphs and 350/528 overall passed at least once. Remove sense: if output and ground are still connected, call the network cross-connected. These account for 20/28 small and 237/341 overall passes by graph, versus 21/33 and 113/187 for independent arms. Four-resistor graphs added 309 passing structures but took 467 extra graph budgets. This does not establish 309 distinct behaviors or a distortion benefit.

## 3. Add one amplifier

[Construction, mutation and state equations](growth.py) · [per-batch archive](data/generation-growth.csv)

Drive a non-inverting amplifier from the sense node. Its negative input connects to its own output and ground through resistors, either alone (R), with feedback capacitance (F), or with ground-leg capacitance (G). Use 20 MHz gain bandwidth and 100,000 DC gain, infinite input impedance, zero output impedance, no rail or slew limits. The 61 small graphs × 3 forms give 183 distinct structures. Use E with independent log-uniform active components in the same part ranges. Each method gets 183 batches × 64 proposals × three seeds (301–303).

| Method | Passes / 35,136 | Distinct attempted | Distinct passing | Passing by seed | Summed worker seconds |
|---|---:|---:|---:|---|---:|
| Enumerate each once per seed | 1,505 | 183 | 119 | 105 / 100 / 110 | 3.65 |
| Construct fresh | 1,903 | 128 | 89 | 49 / 44 / 50 | 3.52 |
| Evolve with fresh starts | 5,759 | 141 | 100 | 61 / 61 / 59 | 7.32 |

Fresh construction grows two resistive paths, adds remaining edges and checks membership before sizing. It is not uniform over graphs. Evolution uses fresh construction until a pass, then with probability 25%. Otherwise choose uniformly among archived topologies, change an active form or move to a passive graph differing by at most two edge additions/deletions. Archive the clean draw with lowest worst sampled spectral radius per topology.

Within each mutated batch, 48 children jitter unchanged blocks in normalized coordinates (σ = 0.08, clipped), 16 start fresh on the same topology. Inherited children passed 4,738/20,544 (23.1%) versus 507/6,848 (7.4%) fresh. These are correlated descendants, not independent replications. Evolution improved yield but did not cover as many successful structures as enumeration.

## 4. Let the circuit grow

The growth pilot allows appending and deleting stages, changing active forms, and returning the third stage's lower leg to the first output instead of ground. It stops at three channels, not arbitrary netlists. Each batch also picks a stage and switches a 1 kΩ resistor across its feedback resistor. Both configurations must pass with the original delay. No state resets or alternate fitted controllers are used. This is **two steady configurations**, not a test of the transition or overload detector.

Of 35,136 proposals, 7,114 passed normally and 5,664 also passed shunted: 1,542 one-channel, 2,198 two-channel and 1,924 three-channel. There were 240 distinct passing nominal topologies, 284 counting switch location; 30 passing batches used a cross-stage return. The run used 15.83 summed worker seconds. The matched mutation split was 5,160/19,968 inherited vs 187/6,656 fresh. Growth has an additional screen and different topology space, so its raw counts are not a head-to-head score against experiment 3.

## Numerical limits and cross-check

The fast screen brackets sign changes of the time-domain edge mismatch on a 5 kHz–1.5 MHz grid. It checks the simulator's sampled switching polarity (32 points per segment) and return map, requires an attracting 400–650 kHz idle orbit, then follows nearby roots at 45, 40, …, 10, 8% duty. Symmetry supplies the other half. It does **not** prove continuous branch tracking. Exclude any other detected stable idle mode or unresolved idle refinement on any load. The CSV's competing column counts 4 Ω competitors among nominal stable hits; uncertain counts unresolved idle roots among three-load survivors. They are not disjoint categories. High-Q open circuits can hit numerical precision limits: an initial check of graph 517, D, draw 51 found an unresolved 35.37 kHz mode that the matrix solver classified as stable. The reported runs use the conservative exclusion, which can discard usable circuits. Timings sum elapsed worker intervals including rejected component draws and solves, not process startup or aggregate wall clock.

[Cross-check](generation_check.py) · [results](data/generation-check.csv). Sample up to ten passing batch winners per passive arm and size stratum (first 61 vs additional 467), and four per active method, seed and channel count. Use the simulator's harmonic branch search on 22 points from 8% to idle, 256 harmonics, 400 frequency points and 96 waveform points. Require one stable idle mode and a stable linked branch on all loads and configurations. Measure normal terminal switching THD at 1 kHz into 4 Ω, harmonics 2–5, with the reference scaled by small-signal gain to 0.5 peak. Require actual peak 0.49–0.51.

**165/166 checked rows passed.** Growth seed 303 step 127 jumped between branches: at 26% duty the denser search found two stable carriers (375 and 503 kHz) separated by an unstable one (456 kHz). The fast search should propose, not certify. Median THD was −85.37 dB for small passives (44), −85.60 dB for larger passives (50), −81.99 dB for enumeration (12), −87.04 dB for construction (12), −79.94 dB for evolution (12) and −82.79 dB for growth (35). These are not rated, multi-tone or worst-load Stage 1 measurements. No component spread, sensor noise, dead time, ESR, startup or clipping qualification was performed.

## Reproduce locally

From the checkout with the project environment installed:

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.generation --workers 10 --out runs/generation-passive.csv
python -m experiments.growth --workers 10 --out runs/generation-growth.csv
python -m experiments.generation_check --workers 10 --folder runs
python -m unittest discover -s tests -p test_generation.py
```

These commands replace the three output CSVs in the chosen directory. Floating-point eigensolvers and unresolved-root decisions can vary by machine; a changed archive can change later descendants. Passive draws replay by graph, arm and pick; active rows save the actual winning coordinates. No accelerator or optimizer package is required.
