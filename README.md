# socd

Simulation of self-oscillating Class-D amplifiers based on
[Bruno Putzeys’ harmonic analysis](https://www.hypex.nl/media/3f/62/4a/1682342035/Globally%20modulated%20self-oscillating%20amplifier.pdf).
Use Python 3.13 and `uv sync --locked` for CPU (NumPy, Numba and SciPy).
For experimental [CUDA acceleration](docs/backends.md) on Linux x86-64,
install with `uv sync --locked --extra cuda` and pass `options=SolverOptions(backend="cuda")` to `solve` or `characterize`.

## Feedback only: `Loop`

Use `Loop` for mode discovery, stability and optimization without specifying audio wiring.

```python
from socd import Loop, SolverOptions

zeros = [-710005.32946, -347919.68829]
poles = [-2120289.52420, -261982.67514, -183823.52941+123403.88113j, -183823.52941-123403.88113j]
gain = 1.98412698413e10
loop = Loop.from_zpk(zeros, poles, gain, delay=160e-9)
idle, = loop.solve().branches  # This example has one valid mode.
print(round(idle.frequency_hz.item()), idle.stable.item())  # 449239 True

for branch in loop.solve([0.1, 0.2, 0.3, 0.4, 0.5]).branches:
    print((branch.frequency_hz / 1000).round(2))  # [233.19 341.9 404.76 438.52 449.24]

result = loop.characterize(duty_range=(0.05, 0.95))
if result.full_duty_coverage and result.converged:
    print(result.max_spectral_radius, result.worst_duty["max_spectral_radius"])
```

Poles and zeros are in rad/s. Supply the switching-node-to-comparator
path **without** inversion or delay. Delay is in seconds.

- `loop.solve(duties=0.5)` finds all detected modes, including unstable ones.
  Each branch has its own duty axis. Check `solutions.status` for missing or unresolved roots.
- `characterize()` samples **5–95% duty** by default. If `selection_required`
  is true, pass `target_frequency_hz` to select the nearest idle mode. Inspect
  `result.branches` for alternatives. Sampling is not proof over every duty.
- `Loop.from_zpk` and [`Loop(A, B, C, D)`](docs/api.md#loop)
  broadcast circuit rows and delays. State-space inputs retain their physical
  coordinates. Pass numerical options per call, e.g. `loop.solve(options=SolverOptions(harmonics=1000))`.
  Use `SolverOptions(stability=False)` to skip return maps.
- [`transient(duration=1e-3)`](docs/transients.md) runs from rest, a solved branch
  or a saved state. Inspect switching times directly or sample the feedback waveform.
  This method requires the CPU backend.

## Driven circuit: `Amplifier`

Supply **one** state-space model with inputs [bridge, audio] and outputs
[comparator error, measured voltage]. Use `amp.loop` for feedback-only analyses.
No audio wiring is inferred from a transfer function.

```python
from socd import Amplifier

# x' = 1e5 (bridge - x), error = x - input, measured output = x
amp = Amplifier([[-1e5]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], delay=1e-6)
result = amp.characterize((.1, .9))
trace = amp.transient(100e-6, input_voltage=.2)
wave = trace.sample(2e6)  # wave.bridge is ±1; wave.output is filtered
gain = amp.response([100, 1000, 10000])
tone = amp.distortion(1000, input_amplitude=.25)
pair = amp.imd((19000, 20000), (.1, .1), bandwidth_hz=22000)
```

- [Distortion analysis](docs/distortion.md): `result.estimate_distortion` and
  `result.estimate_imd` predict bridge THD and IMD at a prescribed modulation
  for converged rows. `amp.distortion` and `amp.imd` measure the chosen output
  under an applied input. Use the switching simulation to verify finalists.
- [`amp.solve(input_voltage=...)`](docs/api.md#fixed-input-solve-prototype) finds coexisting
  cycles and rail equilibria. Use `solutions.classify(trace, target_frequency_hz=...)`
  to identify an observed mode.
- [`amp.recovery(target, scenarios, duration=...)`](docs/api.md#recovery) tests
  startup or recovery against a known stable target on CPU. Pass
  `result.sweep` to reuse the selected idle mode without a fixed-input search.

## Feedback search experiments

For new designs use [typed controllers and named parameters](optimizer/README.md#python-experiments).
Preview a shorthand model without running a search:

```bash
uv run --locked --group search python -m optimizer.benchmark --describe \
  --architecture 'voltage: poles=origin,real zeros=real,real + current: poles=pair zeros=real'
```

The [convergence study](experiments/README.md) varies algorithm, seed and
evaluation budget without changing the circuit family or scoring rules.

From the repository root, `uv run --locked python -m optimizer --orders 3 5 --power 5`
screens paired Sobol populations with voltage-only and mixed feedback. The
[search package](optimizer/README.md) is separate from the `socd` wheel.
Compare six search methods with a shared initial population and evaluation budget:

```bash
uv run --locked --group search python -m optimizer.benchmark runs --orders 5 --verify 6
```

Each run saves resumable batches and a Pareto CSV. Repeat `--corner` with
JSON plant overrides to optimize across loads and tolerances. Add `--switching 1`
to simulate the top adaptive pass at every plant, including startup and clipping
checks. See the [order-10 study](optimizer/README.md#order-10-robustness-study).

Use `--architecture v-ir-rr` for a [driven error integrator](optimizer/README.md#error-integrators).
Use `amp.characterize()` for its duty sweep: `amp.loop` deliberately disconnects
the reference, so its integrator would drift off idle.
Use [state feedback links](optimizer/README.md#controller-state-links) to tune
local damping or couple integrators across paths. `amp.minimality()` reports
hidden modes and free DC offsets without removing any states.

Compare [independent sensor paths and freely placed roots](optimizer/README.md#free-pole-zero-and-sensor-structures)
with `--architecture v-r-r+i-r-r`. Add `--refine 3` to search nominally first,
then test neighborhoods of up to three parents across all corners. The
[combined archives](optimizer/README.md#global-search-local-refinement-and-order)
minimize loop order alongside performance and retain distinct behavioral niches.

## Plotting

Install `uv sync --locked --extra plot` for [Matplotlib views](docs/plotting.md).
`from socd import plot` gives, for example, `plot.spectrum(pair)` and
`plot.waveform(wave)`. Plotting never runs a solver or calls `show()`.

## Computing options
- Opt into [guarded mixed precision](docs/backends.md#guarded-mixed-precision)
  with `loop.characterize(options=SolverOptions(backend="cuda", precision="mixed"))`. Double precision is the default.
- [Tune GPU batching](docs/backends.md#tuning-gpu-memory-and-throughput) with
  `cuda_batch_size` and `cuda_workspace_mib` without reducing numerical resolution.

[Getting started](docs/index.md) · [API reference](docs/api.md) ·
[Switching stability](docs/stability.md) · [Putzeys validation](docs/putzeys-validation.md)

Run tests with `uv run --locked python -W error -m unittest discover -s tests`.
Preview the MkDocs site with `uvx mkdocs@1.6.1 serve` or build it with
`uvx mkdocs@1.6.1 build --strict`.
