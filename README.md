# socd

Simulation of self-oscillating Class-D amplifiers based on
[Bruno Putzeys’ harmonic analysis](https://www.hypex.nl/media/3f/62/4a/1682342035/Globally%20modulated%20self-oscillating%20amplifier.pdf).
Use Python 3.13 and `uv sync --locked` for CPU (NumPy, Numba and SciPy).
For experimental [CUDA acceleration](docs/backends.md) on Linux x86-64,
install with `uv sync --locked --extra cuda` and pass `backend="cuda"` to `Loop`, `solve` or `characterize`.

```python
from socd import Loop

loop = Loop(
    numerator=[0.18, 7.7088e-7, 7.2867168e-13],
    denominator=[1, 1.178868e-5, 5.436534768e-11, 1.009909296e-16, 3.6725052672e-23],
    delay=160e-9,
)
idle, = loop.solve().branches  # This example has one valid mode.
print(round(idle.frequency_hz.item()), idle.stable.item())  # 449239 True

for branch in loop.solve([0.1, 0.2, 0.3, 0.4, 0.5]).branches:
    print((branch.frequency_hz / 1000).round(2))  # [233.19 341.9 404.76 438.52 449.24]

result = loop.characterize(duty_range=(0.05, 0.95))
if result.full_duty_coverage and result.converged:
    print(result.max_spectral_radius, result.worst_duty["max_spectral_radius"])
```

Coefficients use ascending powers of `s`. Supply the switching-node-to-comparator
path **without** inversion or delay. Delay is in seconds.

- `solve(duties=0.5)` finds all detected modes, including unstable ones.
  Each branch has its own duty axis. Check `solutions.status` for missing or unresolved roots.
- [`solve(input_voltage=...)`](docs/api.md#fixed-input-solve-prototype) searches
  for coexisting cycles and rail equilibria. Use `result.classify(trace, target_frequency_hz=...)`
  to identify the observed mode. Both features are prototypes.
- `characterize()` samples **5–95% duty** by default. If `selection_required`
  is true, pass `target_frequency_hz` to select the nearest idle mode. Inspect
  `result.branches` for alternatives. Sampling is not proof over every duty.
- `Loop`, `Loop.from_zpk` and [`Loop.from_state_space`](docs/api.md#loop)
  broadcast circuit rows and delays. State-space inputs retain their physical
  coordinates. Override numerical defaults per call, e.g. `loop.solve(harmonics=1000)`.
  Use `stability=False` to skip return maps.
- [`transient(duration=1e-3)`](docs/transients.md) runs from rest, a solved branch
  or a saved state. Inspect switching times directly or sample the feedback waveform.
  This method requires the CPU backend.
- [`recovery(target, scenarios, duration=...)`](docs/api.md#recovery) tests
  startup or recovery against a known stable target on CPU. Pass
  `result.sweep` to reuse the selected idle mode without a fixed-input search.
- Opt into [guarded mixed precision](docs/backends.md#guarded-mixed-precision)
  with `loop.characterize(backend="cuda", precision="mixed")`. Double precision is the default.
- [Tune GPU batching](docs/backends.md#tuning-gpu-memory-and-throughput) with
  `cuda_batch_size` and `cuda_workspace_mib` without reducing numerical resolution.

[Getting started](docs/index.md) · [API reference](docs/api.md) ·
[Switching stability](docs/stability.md) · [Putzeys validation](docs/putzeys-validation.md)

Run tests with `uv run --locked python -W error -m unittest discover -s tests`.
Preview the MkDocs site with `uvx mkdocs@1.6.1 serve` or build it with
`uvx mkdocs@1.6.1 build --strict`.
