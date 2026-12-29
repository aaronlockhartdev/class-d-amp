# socd

Simulation and optimization of self-oscillating Class-D amplifiers based on
[Bruno Putzeys’ harmonic analysis](https://www.hypex.nl/media/3f/62/4a/1682342035/Globally%20modulated%20self-oscillating%20amplifier.pdf).

One distribution, one `socd` command. Use Python 3.13. From a checkout:

```sh
uv sync --locked --extra opt --extra plot
source .venv/bin/activate
socd sim examples/simulation/modes.py
socd sim examples/simulation/loop.py --range .1 .9 --plot sweep.svg
socd opt describe examples/optimization/lead.py
socd opt run examples/optimization/lead.py
socd opt report runs/lead
```

- `socd.sim` — simulation (NumPy, Numba, SciPy). No extras required.
- `socd.opt` — design spaces and studies. Install the `opt` extra for searches.
- `socd.plot` — Matplotlib views of existing results with the `plot` extra.
- [CUDA](docs/backends.md) — optional `cuda` extra on Linux x86-64.
  Use `--backend cuda` or pass `SolverOptions(backend="cuda")` to an analysis.

[First simulation](docs/quickstart.md) · [First search](docs/first-search.md) · [Reading results](docs/results.md) · [Troubleshooting](docs/troubleshooting.md)

[CLI and saved runs](docs/cli.md) · [Examples](examples/README.md) · [Research](experiments/README.md)

**Migration:** import simulation types from `socd.sim` instead of `socd`, and
search types from `socd.opt` instead of `optimizer`. The former `search` dependency
group is now the `opt` extra. Only run Python model and study files you trust.

## Feedback only: `Loop`

Use `Loop` for mode discovery, stability and optimization without specifying audio wiring.

```python
from socd.sim import Loop, SolverOptions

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
from socd.sim import Amplifier, SolverOptions

# x' = 1e5 (bridge - x), error = x - input, measured output = x
amp = Amplifier([[-1e5]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], delay=1e-6)
# This one-pole model needs more harmonics for the gain to converge.
result = amp.characterize((.3, .7), options=SolverOptions(harmonics=2000))
assert result.full_duty_coverage and result.converged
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

## Feedback search

Define a [typed problem](docs/optimization.md#python-experiments) in Python.
The [lead example](examples/optimization/lead.py) compares Sobol and NSGA-II.
Follow it in another terminal with `socd opt watch runs/lead`. Use
`socd opt resume runs/lead` after interruption. Inspect saved results without
re-executing the original file:

```python
from socd.opt import Run

run = Run.open("runs/lead")
for candidate in run.finalists():
    print(candidate.id, candidate.parameters, candidate.metrics, candidate.switching)
```

Screen and adaptive estimates are distinct from switching simulations. Use the
[marimo workbench](docs/cli.md#interactive-experiments) to run a study, watch
progress and inspect saved results. Launch it with `uv run --locked --extra
workbench socd opt workbench`, optionally followed by a run directory.
[Research experiments](experiments/README.md) remain standalone, not built-in commands.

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

Run all CPU tests with `uv run --locked --extra opt --extra plot python -W error -m unittest discover -s tests`.
Preview the documentation with `uv run --locked --group docs zensical serve`
or build it with `uv run --locked --group docs zensical build --strict`.
The full CPU suite runs the Python examples from the README and docs.
See the [optimizer API](docs/opt-api.md) and [documentation index](docs/index.md).
