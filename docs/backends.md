# Compute backends

CPU is the default. Import `SolverOptions` from `socd.sim` and pass it to each
analysis that needs different settings. [Transients and recovery](transients.md) and
[switched THD and IMD measurements](distortion.md) require CPU. Analytical
distortion estimates run on the host from either backend's characterization.
Importing `socd` and constructing a `Loop` do not
load Numba or CuPy. The first analysis may compile numerical kernels.

## Experimental CUDA backend

On Linux x86-64, use an NVIDIA GPU and a driver compatible with CUDA 13.
The optional extra includes CuPy, NVRTC and the runtime, so no system CUDA
toolkit is needed. Include the extra on subsequent `uv run` commands too.

```bash
uv sync --locked --extra cuda
SOCD_TEST_CUDA=1 uv run --locked --extra cuda python -W error -m unittest discover -s tests
```

Set `gpu = SolverOptions(backend="cuda")`, then call `loop.solve(options=gpu)` or
`loop.characterize(options=gpu)`. Missing
packages, driver errors or kernel failures propagate to the caller.

**GPU work:** `solve()` and both characterization modes keep the
double-precision harmonic tables on the GPU. CUDA sums the weighted edge
responses, finds sign changes in either direction, and refines each bracket
with one thread block. The same block computes DC input, implicit gain,
slope and clearance, checking `waveform_points` phases on each side of the switching cycle.
Only compact root records and failure flags return to the host. CPU and CUDA
can differ in the last digits because their summation orders differ.

**Adaptive grids:** The CPU schedules midpoint checks in breadth-first
rounds, using the same refinement rules and independent per-row evaluation
budgets as the CPU-only backend. CUDA evaluates the new duties at both
resolutions without rebuilding or downloading the response tables. On a
regular grid both backends take the coarse table from the fine one. Extra
resonance samples can break this nesting, so those grids are evaluated separately. Rows
can stop at different depths.

**Complementary duties:** Before calling either backend, the interface
maps each requested duty h to `min(h, 1-h)` and removes duplicates. This
works for `solve` and `characterize`, including asymmetric ranges and direct feedthrough.
Only these canonical points and their continuation and refinement samples
need harmonic analysis, branch linking and [return maps](stability.md).
The interface restores the requested sides before fitting DC linearity
and locating extrema. The duty budget counts actual evaluations, not copies.

**Host work:** Mode selection, branch linking, stability and summary metrics
run on the CPU. For large modal batches, the simulator groups return
maps by state count and runs compiled propagation and LAPACK eigenvalue
calculations across up to eight workers. State-space realizations retain
the general matrix-exponential path.

The optimizer screens with `include_branches=False`. It still checks every
selected cycle and reports whether another valid mode exists. With stability
enabled, it tests a competing mode near idle first. If that mode attracts,
the answer to “is any competitor stable?” is already yes; otherwise it checks
the remaining competitors. Adaptive verification retains the full branch list.

## Guarded mixed precision

Double precision is the default. To speed up the initial sign search, compare
`batch.characterize(options=SolverOptions(backend="cuda", precision="mixed"))`
with the same call using `precision="double"`. No Tensor Cores are required. CPU calculations
remain double precision for either setting.

CUDA keeps the response table and weights in FP64. It computes tentative
edge signs in FP32 and estimates rounding error from the sum of the absolute
terms and the harmonic count. It recomputes uncertain or nonfinite sums,
their neighbors and both endpoints of every candidate bracket in FP64.
Root refinement, waveform checks, gain and stability never use FP32 values.
For scans with at least 2²⁰ harmonics per frequency, the backend uses the
double-precision scan directly.

Mixed precision uses one extra byte per edge-grid cell for provisional signs.
Benchmark your own workload: small scans or many nearly cancelling sums may
not benefit. The FP64 rechecks sum in a different order from the default
kernel, so results need not be bit-identical. Confirm borderline candidates
in double precision. Neither setting detects crossings between grid points
when the sampled signs do not change.

## Tuning GPU memory and throughput

Pass the whole population in one call. The backend splits it into batches
without changing the output order. Two settings control the split:

- `cuda_batch_size` caps circuits processed together, not threads per block.
  Omit it to use the largest batch allowed by the workspace.
- `cuda_workspace_mib` defaults to 128. Each of the combined response tables,
  edge workspace and harmonic weights has this budget. The widest resonance
  grid and adaptive duty budget affect how many rows fit. This is **not**
  a cap on total VRAM: buffers coexist, and CuPy may reserve freed memory.

CUDA groups circuits with similar numbers of resonance landmarks to reduce
padding. It sizes each block separately, evaluates the fine grid once, and
gathers the coarse grid from it, including shared landmarks. Returned rows
always follow the caller's original order.

For example, the default two-resolution tables without extra landmarks need
`8 × (500 × 500 + 999 × 1001)` bytes per circuit. At 128 MiB that allows
13 circuits; setting `cuda_batch_size=64` alone won't increase that.
Raise the workspace to 640 MiB to fit 64 of those circuits. If even one
row does not fit, increase the budget or reduce resolution. A GPU round
supports at most 524,280 evaluated duties per row.

Start with defaults, then time the same batch with e.g.
`batch.characterize(options=SolverOptions(backend="cuda", cuda_batch_size=64, cuda_workspace_mib=640))`.
Try smaller batches for populations with very different refinement depths:
the longest row determines the width of a GPU round. Use CuPy's current
device context or `CUDA_VISIBLE_DEVICES` to select a GPU. Warm up after
changing `waveform_points`, which specializes the refinement kernel.

Tune batching separately from [sampling resolution](api.md#numerical-options).
Changing batch limits should only affect resources, not accuracy. Fewer
harmonics or coarser grids can miss modes or unstable intervals even when
the sampled points pass the convergence checks. Keep full precision for
finalists and compare against a denser run.

## Screening an optimization population

Pass matrices of pole and zero rows for each generation,
rather than looping over candidates in Python. One call can also cover
multiple load or delay corners per candidate; group the results by input
row yourself. A sequential optimizer may have only one candidate ready.

For a first pass, call `batch.characterize(mode="screen", options=gpu)`.
Check `full_duty_coverage`, `converged` and `selection_required` before
comparing metrics. Unconverged candidates need more resolution, not
necessarily rejection. Rerun finalists using adaptive sampling. Only use
`stability=False` if you're not making stability decisions.

The normal CPU suite runs the shared contract tests. `SOCD_TEST_CUDA=1` repeats
them on the real GPU in both precision modes, including independent edge-voltage and analytic ramp
checks, mixed batches, competing modes, absent roots and budget exhaustion.
It also checks device tables against NumPy and forces a partial final block.
GPU tests are opt-in and fail rather than skip when requested without CUDA.

## Boundary for a new implementation

The private `Backend` protocol and module registry live in
`src/socd/sim/_backends/__init__.py`. Register a module there, not in `Loop`.
Load device dependencies only inside that backend. Do not silently switch
backends when the requested device is unavailable.

The interface validates inputs, broadcasts rows, folds complementary
duties, links branches, restores the requested domain, checks coarse/fine
agreement, computes weighted fits and extrema, and constructs the public
results. A backend implements four operations:

| Operation | Work |
| --- | --- |
| `scan` | Enumerate all crossings and check waveforms. Characterization also selects and refines a mode over two resolutions. |
| `prepare_probe` | Keep one circuit’s harmonic table for successive duty probes during a fixed-input search. Return frequencies and a failure flag, not a new sweep per probe. |
| `stability_arrays` | Refine cycles and classify return maps, or report skipped/unsupported points. |
| `frequency_metrics` | Compute audio-band minima and continuous-time crossover diagnostics. Zero counts exclude failed rows. |

The circuit batch contains two complex factor matrices, a delay vector,
and one optional balanced state-space realization per row. The harmonic kernels
only consume the first three. Each matrix row stores roots in rad/s,
optional trailing +∞ padding and a final multiplier (gain for the numerator,
one for the denominator). Kernels evaluate products and their derivatives
directly, including at numerator zeros. The shared CPU return-map code uses the fourth
to retain the supplied states. Broadcast rows can
be read-only with zero stride. Keep the row axis even for one circuit.
CPU and CUDA share scan planning, status classification and continuation.
Both use the same adaptive scheduler. The CUDA kernels implement the same
numerical criteria as the CPU.
The scan returns one packed array per circuit with each root's duty, frequency,
DC input, gain, slope, clearance and crossing direction, sorted by duty then
frequency. Plain solves retain a scan status per duty even without roots.
Characterization also returns coarse and fine selected metrics, with NaN
padding and a separate duty budget per row. With stability enabled, each
adaptive round computes return maps for new selected roots before scheduling
the next round. The scan returns those maps' diagnostics aligned with the
sorted duties. The interface reuses them and computes stability for the other
roots when linking branches. Separate calls do not cache numerical results. Missing numerical
values are NaN, never zero. Preserve the [status codes](api.md#solvestatus)
and keep numerical convergence separate from waveform validity and stability.

## Measuring end-to-end throughput

From a checkout with the CUDA extra installed, run this with
`uv run --locked --extra cuda python`. It varies poles, zeros
and delay for each row and includes both resolutions, transfers, branch
linking and summary metrics. Initial JIT compilation is excluded.

```python
from statistics import median
from timeit import repeat

import numpy as np
from experiments.reference_loops import AES_SECOND, fixture_loop, reconstructed
from socd.sim import Loop, SolverOptions

x = np.linspace(-1, 1, 128)
loop = fixture_loop(*reconstructed(AES_SECOND))
zeros = loop.zeros * (1 + .04*x[:, None])
poles = loop.poles * (1 - .02*x[:, None])
batch = Loop.from_zpk(zeros, poles, loop.gain, loop.delay*(1 + .05*x))

def analyze(backend, mode):
    return batch.characterize((.18, .82), mode=mode, target_frequency_hz=5e5,
                              options=SolverOptions(backend=backend))

def estimates(result):
    return ([result.estimate_distortion(f, .5).thd_db for f in (1000, 6000)] +
            [result.estimate_imd((19000, 20000), (a, a), bandwidth_hz=22000).imd_db
             for a in (.15, .20)])

for mode in ("screen", "adaptive"):
    cpu, gpu = analyze("cpu", mode), analyze("cuda", mode)
    np.testing.assert_array_equal(cpu.sweep.status, gpu.sweep.status)
    np.testing.assert_array_equal(cpu.sweep.stability_status, gpu.sweep.stability_status)
    np.testing.assert_array_equal(cpu.converged, gpu.converged)
    np.testing.assert_allclose(cpu.dc_gain_ripple_db, gpu.dc_gain_ripple_db, atol=1e-9)
    estimates(gpu)  # warm up
    print(mode, "four estimates (ms)", 1000 * median(repeat(lambda: estimates(gpu), number=1, repeat=3)))
    for backend in ("cpu", "cuda"):
        seconds = median(repeat(lambda: analyze(backend, mode), number=1, repeat=3))
        print(mode, backend, round(len(x) / seconds), "loops/s")
```

Keep the band, harmonic count, stability flag and duty interval identical
when comparing timings. Multipliers are unordered: a reordered conjugate
pair is not a different cycle.
## Optimizer hot paths

For a generation, batch candidate × load × tolerance rows. Screen once, then
compute several distortion estimates from that result. Spend adaptive checks
on a shortlist. Use driven switching tests on finalists, not as a substitute
for cheap population-level screening.

The example above gives these **warmed** timings on a Ryzen 7 9800X3D and
RTX 4070 Ti (128 perturbed AES second-prototype loops, 18–82% duty, stability
on, double precision, median of three). All rows converged. The last column
is separate work on the CPU, not part of the throughput figures.

| Mode | CPU loops/s | CUDA loops/s | Four estimates per batch |
| --- | ---: | ---: | ---: |
| Screen | 329 | 1,057 | 3.6 ms |
| Adaptive | 132 | 339 | 4.2 ms |

### Where the time goes

Times below are for the **whole 128-row batch**. CUDA events measure kernels;
CPU profiling measures host work. These are separate runs, not additive
percentages. In particular, host time in CuPy `nonzero` and `get` includes
waiting for device work. It is not all transfer overhead.

| Computation | Screen / adaptive | Parallelism and limits |
| --- | --- | --- |
| Factored response tables | 54 / 52 ms GPU | **High, already CUDA**: independent circuit × harmonic × frequency. Largest screen kernel. Coarse and fine grids share samples. |
| Edge sums | 10 / 58 ms GPU | **High, already CUDA**: duty × frequency, reducing over harmonics. Guarded mixed precision took about 6 / 24 ms including FP64 repairs. |
| Bracket refinement, DC derivatives, waveform checks | 18 / 115 ms GPU | **High, already CUDA**: one block per bracket with parallel harmonic and phase work. Successive root iterations remain sequential. |
| Return maps and eigenvalues | About 22 / 123 ms extra wall time with stability enabled | **High across cycles**: independent circuit × duty × mode. Currently CPU. At adaptive resolution, periodic solves and small eigensystems each took about 55 ms. Group by order and realization before considering batched GPU kernels. |
| Adaptive scheduling, branch linking | CPU, workload dependent | **Moderate** across circuits; each round needs the previous samples. Multiple modes increase matching work. Avoid one host/device synchronization per candidate. |
| Linearity, gain, frequency metrics and estimated THD/IMD | CPU | **High**. The slew expansion runs once per duty and is shared across stimuli. Repeated screen grids cache the combined spline and Fourier projection. Long common periods and ragged adaptive grids use direct interpolation and FFTs. |

On the RTX 4070 Ti, CuPy 14.3's general `eigvals` took seconds for
2,560 small return maps (orders 2, 5 and 9), versus milliseconds with
threaded NumPy. That rules out this particular GPU implementation, not
specialized small-matrix kernels.

### Replaying optimizer populations

From a checkout with `experiments/convergence.py`
checkpoints, replay generation 1 and 64 of the seed-231 NSGA-II runs:

```sh
uv run --locked --extra opt --extra cuda python -m experiments.performance runs --backend cuda
```

Omit both CUDA flags for CPU. The benchmark checks feasibility and all
saved objectives, constraints and diagnostics before timing. It also checks
the last timed result. Use `--order 10 --generation 64 --finalists 32` to
time switching checks on the lowest estimated distortion candidates.
The checkpoint time includes optimizer work; replay times just evaluation.
Use checkpoints created with the current scoring policy. Replaying a
historical static-estimator checkpoint with the slew estimator will fail
the objective parity check.

Reusing the same completed scan to isolate host work on the Ryzen, median
times for 128 generation-64 candidates fell from 38 to 20 ms at order 3,
131 to 26 ms at order 6, and 224 to 36 ms at order 10. These are **not**
end-to-end speedups. The GPU scan now dominates those CUDA screens.
The 32 order-10 finalists took 28.4 seconds to check serially on an Apple
M5 Pro. All passed the carrier and switching-rate checks; this says nothing
about recovery after clipping.

### Finalist-only work

On the same host, one reconstructed Ncore amplifier with direct comparator
injection and a 500 kHz target took about 67 ms for switched 1 kHz THD
(0.25 peak) and 37 ms for 19/20 kHz IMD (0.1 peak each, 22 kHz bandwidth).
Most time went into evolving the switching trajectory, not extracting the
spectrum. Startup, overload recovery and these measurements have **high
parallelism across independent trajectories**, but **low parallelism in time**:
each event determines the next. Different event counts also cause GPU lanes
to diverge. These operations currently run on CPU.

Fixed-input enumeration at 0.1 took about 72 ms on that circuit. Within one
search the backend reuses a frequency table for successive intersection
probes. Separate circuits are independent; root finding on one branch is
sequential. For a recovery constraint, reuse a known stable target with
`amp.recovery` and reserve enumeration for investigating competing modes.

These workloads are not a performance guarantee for arbitrary candidates.
Profile again with the optimizer's actual rejection rate, orders, resonance
landmarks and number of load corners.
