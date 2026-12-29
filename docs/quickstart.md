# First simulation: choose a switching mode

In about ten minutes, you’ll find three possible oscillations in one model,
select the high-frequency mode and check whether it stays stable near clipping. Start in the repository root with Python 3.13 and
[uv](https://docs.astral.sh/uv/). You don't need a GPU.

## Install and find the modes

```sh
uv sync --locked --extra plot
source .venv/bin/activate
socd sim examples/simulation/modes.py
```

The first call compiles the CPU kernels. The CLI executes the model file
as Python, so use files you trust. The example is a [fit to published
curves](putzeys-validation.md#higher-order-reconstructions), not the actual
NC1200 circuit. At idle (50% duty) you should see:

```text
Detected branches: 3   Non-OK samples: 0/1
duty 0.5   25.585 kHz   STABLE   radius 0.17695
duty 0.5   68.210 kHz   UNSTABLE   radius 35.819
duty 0.5   496.146 kHz   STABLE   radius 0.92064
```

The solver found three cycles. A small disturbance grows on the middle
one. The other two attract nearby trajectories, so local stability alone
cannot tell us which one the amplifier will enter.

## Follow the fast mode

```sh
socd sim examples/simulation/modes.py --range .1 .9 --target-hz 500000 --plot modes.png
```

The target selects the nearest idle mode. It doesn't force the frequency
to stay at 500 kHz. Open `modes.png`:

![Six-panel sweep showing a 496 kHz idle peak and spectral radius below one throughout 10–90% duty](images/modes.png)

Read the left column first. The switching frequency drops to about 243 kHz
at either end. The spectral radius stays below the dashed stability limit
of one (maximum 0.921). Threshold clearance shrinks towards the endpoints:
the comparator waveform comes closer to an extra crossing.

Now repeat the command with `--range .05 .95`. The maximum radius increases
to about **1.62**. A converged calculation can describe an unstable cycle.
Here, the difference is the duty range, not a change of model.

## Continue in Python

Start `python` in the activated environment. The rest of this page uses a
different circuit with just one idle mode, so you can build the loop by hand.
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

Next, [run a controller search](first-search.md) or [interpret a sweep](results.md).
For array shapes and failure codes, see the [simulator API](api.md).
