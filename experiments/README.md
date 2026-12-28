# Feedback search experiments

The simulator evaluates a model. The [optimizer](../optimizer/README.md#python-experiments)
searches the supplied space. An experiment chooses the space, plant, test
conditions, objectives, constraints, algorithms and budget. See `study()` in
[convergence.py](convergence.py) for a complete problem definition.

## Convergence on a fixed plant

```sh
# First checkpoint on CPU. Use a new output directory.
uv run --locked --group search python -m experiments.convergence pilot --budget 512
# Full study on a CUDA machine. Add --resume after interruption.
uv run --locked --group search --extra cuda python -m experiments.convergence runs --backend cuda
# Rebuild the reports from a run directory without simulating.
uv run --locked --group search python -m experiments.convergence runs --report-only
```

Compare Sobol, NSGA-II, MOEA/D and CMA-ES at total orders 3, 6 and 10,
with seeds 229–233. All four methods start from the same 128 designs for a
given order and seed. Checkpoints at 512, 2,048, 8,192 and 32,768 evaluations
extend each trajectory instead of starting independent runs. The full study
costs 1,966,080 screening evaluations plus verification. Keep the backend
and run configuration fixed when resuming.

- Use the restricted post-filter voltage family from the [order-10 pilot](../optimizer/README.md#order-10-robustness-study),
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
