# Simulating a self-oscillating amplifier

From a checkout, run `uv sync --locked` (Python 3.13), then `uv run python`.
Numba compiles the numerical kernels on first use. No GPU or circuit parser is needed.

Import models from `socd.sim`, design tools from `socd.opt` and plots from
`socd.plot`. See [running a study](cli.md) for the command line, progress
monitoring and retrieving saved designs.

## Which model do I need?

- Have poles and zeros or a single-input feedback
  realization? Use [Loop](api.md#loop). You can test comparator thresholds
  without choosing a reference circuit.
- Know how the audio signal enters and where the output is measured? Use
  [Amplifier](api.md#amplifier). It preserves the shared state vector.
  Its `amp.loop` supports the same duty sweeps and characterization below.
  Compare [predicted bridge distortion and simulated output distortion](distortion.md)
  only after accounting for the measurement path.

## From circuit to operating point

Enter the continuous-time feedback path from switching node to comparator input.
Do **not** include the comparator inversion or the propagation delay in the
rational path. Use rad/s for roots; the delay is a separate argument in seconds.

```python
from socd.sim import Loop, SolveStatus

zeros = [-710005.32946, -347919.68829]
poles = [-2120289.52420, -261982.67514, -183823.52941+123403.88113j, -183823.52941-123403.88113j]
gain = 1.98412698413e10
loop = Loop.from_zpk(zeros, poles, gain, delay=160e-9)

solutions = loop.solve()  # 50% duty
assert solutions.status.item() == SolveStatus.OK
idle, = solutions.branches  # one valid branch for this circuit
print(round(idle.frequency_hz.item()), idle.stable.item())  # 449239 True

sweep, = loop.solve([0.1, 0.3, 0.5]).branches
print((sweep.frequency_hz / 1000).round(2))  # [233.19 404.76 449.24]
print(sweep.spectral_radius.round(3))          # [0.226 0.426 0.464]
```

Use `sweep.duties` directly as the horizontal axis. The DC gain at each root
includes the effect of changing switching frequency. It does not depend on
having adjacent duty samples. If several idle modes exist, inspect
`solutions.branches` before choosing a target for characterization.
See [plotting](plotting.md) and [competing modes](stability.md). Use [transient simulation](transients.md) to see which mode the circuit enters from rest or after a disturbance.

## Which duties are checked?

The duty is the fraction of the period during which the switching output is
high. At 0 or 1 there are no longer two distinct switching edges. A steady
periodic switching model cannot describe those saturated states.

`solve` reports the points you request. `characterize` instead accepts a
**closed interval strictly inside (0, 1)**. It uses 5–95% by default,
samples both endpoints, and reports the full interval. For the normalized
±1 output this corresponds to average output from −0.9 to +0.9.
Choose the limits to match the intended output swing.

The ±1 model is symmetric: a 70% duty pulse is a shifted, inverted 30% pulse.
`solve` and `characterize` solve the pair once and reverse the sign of the DC input for
the upper duty. The returned sweep still includes both points.

```python
check = loop.characterize()
print(check.duty_range, check.diagnostics.evaluations)  # (0.05, 0.95) 145
print(check.sweep.duties.size)                         # 289, including complements
print(check.full_duty_coverage, check.converged)         # True True
print(check.sweep.duties[~check.sweep.valid])           # failed waveform/root solves
print(check.sweep.duties[~check.diagnostics.converged]) # failed resolution checks
print(check.worst_duty["max_spectral_radius"])           # 0.5
```

Coverage and convergence answer different questions. Coverage requires a
completed search with a valid fine-grid cycle at every sampled duty. Convergence
also requires agreement between two resolutions. Neither guarantees no narrow
feature was missed **between** samples. Stability is a separate check.

For more extreme intervals, raise the budget if `refinement_complete` is false.
Increasing the budget does not fix harmonic truncation. For example, on this
loop the 1–99% sweep completes within the default budget, but gain
estimates near the ends remain sensitive to harmonic count.

## Compare corners

```python
from socd.sim import SolverOptions

batch = Loop.from_zpk(zeros, poles, gain, delay=[150e-9, 160e-9])
results = batch.characterize((0.1, 0.9), mode="screen", options=SolverOptions(frequency_points=256))
feasible = (
    results.converged
    & results.full_duty_coverage
    & (results.max_spectral_radius < 0.95)
    & (results.min_frequency_hz > 200e3)
)
print(results.idle_frequency_hz[feasible])
```

The limits above illustrate a design choice, not a general stability rule.
Recheck finalists in default adaptive mode. You can use `SolverOptions(stability=False)`
to screen only frequency and DC performance; skipped stability metrics are
NaN, so do not apply a stability filter to those results.

Read the [API reference](api.md) for output shapes, units, limits and
failure codes, or [Putzeys validation](putzeys-validation.md) for the
distinction between published values and fitted reconstructions.
