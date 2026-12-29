# Feedback search experiments

The simulator evaluates a model. The [optimizer](../docs/optimization.md#python-experiments)
searches the supplied space. An experiment chooses the space, plant, test
conditions, objectives, constraints, algorithms and budget. See `study()` in
[convergence.py](convergence.py) for a complete problem definition.

## Circuit data and reproductions

Run these modules from the repository root. They use the shared models in
[reference_loops.py](reference_loops.py), which the regression tests import too.

- `uv run --locked python -m experiments.fit_loops` fits the [digitized curves](data/).
  See [reference validation](../docs/putzeys-validation.md) for provenance.
- `uv run --locked --extra plot python -m experiments.compare` regenerates
  [the figures](plots/) for the [feedback comparison](../docs/search-results.md).
- `experiments.explore_recovery` and `experiments.explore_tracking` reproduce
  the [recovery experiments](../docs/recovery-study.md).

The research runners below have their own checkpoint formats. Use a dedicated
output directory rather than mixing them with `socd opt` studies.

## Convergence on a fixed plant

```sh
# First checkpoint on CPU. Use a new output directory.
uv run --locked --extra opt python -m experiments.convergence pilot --budget 512
# Full study on a CUDA machine. Add --resume after interruption.
uv run --locked --extra opt --extra cuda python -m experiments.convergence runs --backend cuda
# Rebuild the reports from a run directory without simulating.
uv run --locked --extra opt python -m experiments.convergence runs --report-only
```

Compare Sobol, NSGA-II, MOEA/D and CMA-ES at total orders 3, 6 and 10,
with seeds 229–233. All four methods start from the same 128 designs for a
given order and seed. Checkpoints at 512, 2,048, 8,192 and 32,768 evaluations
extend each trajectory instead of starting independent runs. The full study
costs 1,966,080 screening evaluations plus verification. Keep the backend
and run configuration fixed when resuming.

CUDA schedules four independent searches by default. Use `--workers 1`
for comparable single-run timings or a smaller VRAM budget. CPU runs
stay serial. Changing worker count on resume does not invalidate checkpoints.
Budgets still run in sequence. The time columns measure elapsed time per
search, including contention; don't sum them or compare rates across
different concurrency settings as if they measured dedicated GPU time.

- Use the restricted post-filter voltage family from the [order-10 pilot](../docs/search-results.md#order-10-robustness-study),
  30 µH, 680 nF, 4 Ω and 150 ns delay. This measures search efficiency
  within one family, not the limits of arbitrary transfer functions.
- Require 400–600 kHz idle, a valid converged branch over 5–95% duty and
  local stability with spectral radius ≤0.98 over 10–90% duty.
- Maximize the minimum 20 Hz–20 kHz loop gain over 10–90% duty. Minimize
  `max(THD_dB + 110, IMD_dB + 115)`. A nonpositive result meets both targets.
  THD uses 1 and 6 kHz at 0.25 and 0.50 peak; IMD uses 19 + 20 kHz at
  0.15 and 0.20 peak per tone. Both use a 22 kHz bandwidth.
- Recheck up to six diverse front members adaptively. Run a switching
  simulation on the passing member with the largest individual dominated
  volume. `on_target` checks carrier amplitude and switching behavior;
  it does **not** mean the distortion targets or overload tests passed.

`convergence.csv` records every budget/order/seed/method, including estimated
excess at fixed gain floors and best gain at the distortion targets. `nan`
means no qualifying point. `summary.csv` groups seeds, reports hypervolume
spread and verification survival, and gives incremental hypervolume per
hour of screening elapsed time (not GPU kernel time). Hypervolume uses
fixed scales from −40 to +50 dB excess and 65 to 15 dB gain. A design can
exceed the favorable scale endpoint, so volume can exceed one.
`finalists.csv` pairs each switching measurement with **that candidate's**
adaptive estimate and reports startup and clipping separately. A positive
`difference_db` means the estimate was optimistic.

## Does the distortion estimate rank finalists correctly?

**Don't verify just the estimated winner.** In 60 completed searches, that
choice came within 1 dB of the lowest simulated distortion score in the
sample only 5 times. The median loss was 8.07 dB, the worst 18.42 dB.
This compares models, not hardware. A score is the worse of the THD and IMD
margins defined above; lower is better.

[Paired data (CSV, gzip)](data/ranking.csv.gz) · [Runner](ranking.py)

```sh
# Rebuild metrics.csv and the figure from the published data. No simulation.
mkdir -p runs/ranking
gzip -dc experiments/data/ranking.csv.gz > runs/ranking/pairs.csv
uv run --locked --extra opt --extra plot python -m experiments.ranking runs/ranking --plot

# Or repeat the simulations from a complete convergence directory, in a new output directory.
# Separate processes keep the CPU switching solvers independent. CUDA is for adaptive checks.
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 uv run --locked --extra opt --extra cuda \
  python -m experiments.ranking runs/recheck --runs runs --workers 10 --backend cuda
```

The runner reads the 256 batches of 128 in each search, not just the last
population. `index` is the zero-based position in that sequence. It skips
completed per-search CSVs, so use a fresh output directory for a different
study or solver. Of 2,231 distinct search/index records across both tests,
all passed the switching signal checks. Adaptive checks at 1,500 harmonics
rejected 45 below the idle frequency floor, all order-3 CMA-ES. We retained
the failures in the file but excluded them from rankings.

### Matched sample (`sample=1`)

For each method, seed and order at 32,768 evaluations, deduplicate feasible
objective pairs. Pick up to 16 Pareto designs, including the two extremes
and largest individual hypervolume, then spread by farthest distance.
Fill to 32 with nearest dominated neighbors of those picks, taking turns
and using the same fixed objective scales. This deliberately tests close
competitors, not a random population or all 1.97 million designs.

Rank the 1,910 surviving pairs **within each search**. Compare adaptive
estimates with switching distortion at the same output levels, keeping
adaptive gain fixed. Recall is the fraction of the simulated best tenth
found in the estimated best quarter (round counts up). Regret is the dB
lost by selecting the estimated minimum instead of the simulated minimum.

| Order | Median Spearman ρ | Median Kendall τ | Median recall | Median regret | Estimated / simulated / common Pareto members¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | .443 | .450 | 38% | 9.77 dB | 414 / 253 / 253 |
| 6 | .287 | .212 | 13% | 6.58 dB | 344 / 198 / 176 |
| 10 | .568 | .514 | 50% | 5.65 dB | 323 / 179 / 166 |

¹ Counts sum 20 separate sampled fronts per order. In 17 of 60 searches,
the lowest simulated score belonged to a design dominated on the original
screen. Keep some of those neighbors when investigating a new family.
Replacing screen estimates with adaptive ones changed ρ by at most .0033.
More accurate harmonic solutions alone didn't repair the ranking.

![Order 10, seed 229: sampled estimates and switching results. Lines connect nondominated designs.](plots/ranking.png)

For order 10, median ρ across five seeds was .809 for NSGA-II and −.886 for
CMA-ES. In the right panel, CMA-ES index 32462 looked 35.65 dB better than
21646 but simulated 9.55 dB worse. Increasing the measurement window from
16 to 64 cycles, settling from 1 to 4 ms and harmonics from 1,500 to 3,000
changed both combined scores by less than .001 dB. This is a failure of the
estimate in that region, not evidence against CMA-ES as an algorithm.

### Full-front shortlist check (`top` and `spread`)

Use **all original screen-front members** to choose two shortlists before
reading any switching results: up to eight lowest estimated scores versus
up to eight spread by `Front.shortlist` (largest individual volume, then
farthest first). Short fronts cost both methods the same. No replacements
for failed checks. This second comparison overlaps the matched sample; it
is not an independent replication.

- At 446 picks per policy, spreading yielded at least one feasible design
  in 60/60 searches versus 55/60. The five empty lists failed the idle floor.
- Among the 55 with survivors on both lists, spreading improved the best
  simulated score in 40, tied within .01 dB in 11 and lost in four. Median
  paired improvement: 5.27 dB. Verified hypervolume improved in 50/60.
- Start with eight spread checks at the final budget. For close decisions,
  check more designs and include dominated neighbors. In the matched sample,
  up to eight spread adaptive-front checks got within 1 dB in 46/60 searches;
  up to 16 did so in 54/60. These are shortlist sizes, not evidence for a
  particular interval between checks during evolution. Recovery remains a
  separate test, not a filter on the distortion comparison.

## GPU efficiency on shiro

Use an otherwise idle NVIDIA GPU 0 with an NVML board-energy counter. These
experiments do not write to the convergence study. A worker is a Python
thread with its own nonblocking CUDA stream, not a separate GPU context.

```sh
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=8
uv run --locked --extra opt --extra cuda python -m experiments.gpu_efficiency runs
uv run --locked --extra opt --extra cuda python -m experiments.gpu_efficiency --live --order 10
```

The first command replays NSGA-II generations 63 and 64 for seeds 229–232,
twice per configuration after warmup. It checks feasibility and all saved
measurements against the original checkpoints outside the timed region.
`pipeline=1` uses two workers but serializes scans, so only CPU work can
overlap the next scan. `--precision mixed` uses socd's existing guarded
edge-sign search. The second command runs eight independent four-generation
NSGA-II searches, including archive and checkpoint writes to a temporary
directory. It checks every population against the serial search. Neither
benchmark includes adaptive or switching verification.

RTX 4070 Ti, Ryzen 7 9800X3D, double precision, 128 candidates per batch.
Entries are candidates/s; energy is GPU board energy, excluding the host.

| Workload | Serial | Pipelined | 2 streams | 4 streams | 8 streams | mJ/candidate, serial → 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Order 3 replay | 1,322 | 1,536 | 1,483 | 1,542 | 1,509 | 74 → 71 |
| Order 6 replay | 675 | 745 | 764 | 776 | 767 | 137 → 129 |
| Order 10 replay | 406 | 451 | 463 | 470 | 464 | 209 → 196 |
| Order 10 live | 553 | — | 622 | 659 | 658 | 169 → 157 |

The early live generations and late replays have different populations and
branch counts. Compare columns within a row. Treat small differences as
noise. Two to four independent searches are a useful starting point.

A second live run gave 555, 621, 649 and 665 candidates/s respectively.
In both live runs, concurrent searches produced the same candidate coordinates
as serial searches. Test more seeds and larger budgets before treating the
small throughput difference between four and eight workers as significant.

On one fixed order-10 population (seed 231, generation 64), comparing
`25e8ef3` with `ffe39c4` on the idle machine, the average interval between
starts of successive warmed scans dropped from 528 to 317 ms. The fraction
with a kernel executing rose from 56% to 87% even **without** concurrency.

For profiling, run the first Python command under `nsys profile --sample=none
--cpuctxsw=none --trace=cuda,nvtx --export=sqlite` with `--repeats 1`.
Each timed region has an NVTX label. Kernel busy fraction is the union of
kernel intervals divided by elapsed time; overlapping streams count once.
On the order-10 replay it rose from 85% to 95% with four workers. One serial
batch took 317 ms: 161 ms refining brackets and checking waveforms, 86 ms
building responses, 15 ms summing edges, and 0.32 ms in CUDA copies. This
is not achieved SM occupancy or a measurement of DRAM saturation. Nsight
Compute counters were restricted on this machine.

A separate prototype used scaled FP32 complex products for the initial
response, a magnitude guard, and fresh FP64 evaluations at uncertain signs
and bracket endpoints. It passed the replay checks but is **not** a solver
option. At order 10 the response kernel saved 26 ms and the FP64 rechecks
cost 24 ms extra per batch. Four-worker throughput changed from 483 to 487
candidates/s versus existing mixed precision. The same experiment helped
orders 3 and 6 more (1,543 → 2,319 and 803 → 890). These tests cover only
the fixed post-filter family; they do not establish reliable bracketing on
arbitrary feedback paths.

### FP64 refinement trials

On five late NSGA-II populations per order, CUDA events measured the
following median time in `refine` per 128 designs (first batch excluded):

| Variant | Order 3 | Order 6 | Order 10 |
| --- | ---: | ---: | ---: |
| Existing kernel, 8 guarded secant steps | 21.6 ms | 82.8 ms | 156.5 ms |
| Allow 16 guarded steps before bisection | 21.5 ms | 78.3 ms | 145.9 ms |
| Unroll products for exactly 8 zeros and 10 poles | — | — | 144.6 ms |

The last variant assumed unpadded root arrays and specialized both the
response and refinement kernels. It reduced order-10 wall time from 312
to 289 ms. It cannot be applied blindly to padded populations. Both trials
passed replay tolerances, not a proof of identical optimization trajectories.
Cutting secant steps to four made refinement slower and failed replay checks.
More aggressive register limits, staging roots in shared memory, skipping
zero weights and unrolling waveform evaluation gave no material improvement.

For attribution only, stopping after bracket refinement took 87 ms at
order 10. Omitting just the waveform Horner loop took 113 ms. These disabled
checks change the result and compiler optimization, so the numbers are
indicative, not additive. Neither shortcut belongs in a real screen. No
kernel or precision changes were applied when resuming the convergence study.

## First two checkpoints (RTX 4070 Ti)

[Per-run data](convergence-2048.csv) · [Paired finalist checks](finalists-2048.csv).
Five seeds per cell. Each entry is median **screen hypervolume at 512 →
2,048 evaluations** followed by the number of selected switching simulations
meeting both distortion targets at 2,048.

| Order | Sobol | NSGA-II | MOEA/D | CMA-ES |
| --- | --- | --- | --- | --- |
| 3 | .186 → .190 · 0/5 | .191 → .193 · 0/5 | .191 → .192 · 0/5 | .192 → .197 · 0/5 |
| 6 | .293 → .351 · 0/5 | .334 → .484 · 3/5 | .380 → .489 · 3/5 | .379 → .491 · 2/5 |
| 10 | .290 → .436 · 2/5 | .284 → .879 · 5/5 | .356 → .818 · 5/5 | .396 → .741 · 5/5 |

At 2,048 evaluations order-10 NSGA-II had the largest median screen
hypervolume, but MOEA/D had the best median switching excess (−21.9 dB vs
−17.9 dB). The order-3 CMA-ES finalists were about 28 dB worse than their
estimates at the median. Adaptive convergence checks numerical resolution,
not the validity of the distortion approximation.

All 60 selected designs started successfully at that budget. Both overload
polarities recovered within 3 ms for 20/20 order-3, 1/20 order-6 and 0/20
order-10 selections. These are nominal model trials with a test reference
path, not hardware results or proof that an architecture cannot recover.
One switching check per front cannot establish ranking accuracy across the
whole front. These preliminary checkpoints do not establish convergence.
