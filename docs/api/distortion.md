# Distortion

These figures describe the **modulator alone**. Dead time, usually the [dominant nonlinearity of a real power stage](https://www.researchgate.net/publication/3380961_Effect_of_dead_time_on_harmonic_distortion_in_class-D_audio_power_amplifiers), device losses and supply variation are not modeled. Use a level such as −130 dB to rank loop designs, not as expected hardware THD.

Import from `socd.analysis`. Use `measure_*` to analyze an existing trajectory and `DistortionModel.predict_*` to estimate bridge distortion from periodic characterization. Both return the same result types. See the [worked comparison](../guides/distortion.md).

## Measurement conventions

`branch` is the expected operating mode, a [Branch](measurements.md) or a collection with one per circuit; `mode_rtol` is its tolerance. Supply a scalar trace or nonempty one-dimensional trace collection. `start_s` is in seconds, shared or one per trace. The window runs to each trace's end. The default `signal="output"` requires a measurement port. Use `"bridge"` for comparison with predictions or `"drive"` for checking the stimulus.

Supply at least two whole periods of the excitation, using the common period for two tones. The number of periods must be integral to within 1e−8 cycles at the highest included integer bin. The measurement combines adjacent Fourier lines with a normalized taper. Increase settling and repeat with longer coherent windows before trusting small products.

::: socd.analysis.measure_thd

Exactly one nonzero input tone is required. `harmonics=5` includes orders 2, 3, 4 and 5. `bandwidth_hz` caps their absolute frequency, inclusively. Excluding every harmonic is an input error. The ratio is the root sum of squared included peak amplitudes divided by the fundamental peak.

::: socd.analysis.measure_imd

Exactly two distinct nonzero input tones are required. Measurement sorts frequencies into `f1 < f2`. A product `(m,n)` denotes `m f1 + n f2 > 0`, both coefficients nonzero, with `abs(m) + abs(n) <= order`. Products above `bandwidth_hz` are excluded. The numerator combines retained peaks in root-sum-square (RSS); the denominator is the RSS of both carrier peaks. This is not a standards-weighted meter.

The pair must share a period within 1e−12 relative frequency and at most 10,000 cycles of the higher tone. Invalid order, unresolved ratios, an empty product band, DC products or retained overlaps with harmonics or other products raise `ValueError`. Change the pair, bandwidth or order instead of interpreting overlapping energy twice.

::: socd.analysis.thd_sweep

Runs independent single-tone simulations, not simultaneous excitation. Supply a branch, one positive input peak and a positive frequency vector. Every run starts from the branch's idle cycle. `settle_s` is the minimum settling time; `cycles` is an integer of at least two. Each row is measured over precisely its last requested periods. Faster tones within an octave may settle longer. Pass `switching=Switching(...)` for custom device and solver settings. A collection takes one branch per circuit; the frequency axis is shared. Failures keep their original positions.

```python
import numpy as np
from socd.analysis import Branch, thd_sweep
from socd.sim import Analytic, Loop

loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
branch = Branch(c for (c,) in Analytic().solve(loop, np.linspace(.2, .8, 17)))
sweep = thd_sweep(branch, [1000, 5000], .08,
                  settle_s=.002, signal="bridge", bandwidth_hz=22000)
assert sweep.valid.all()
assert len(sweep[1].amplitudes) == 4
```

::: socd.analysis.DistortionModel

Construct once from a [Branch](measurements.md) whose cycles all have a positive finite gain. It is available as `branch`.

- **Input convention:** provide exactly one of `drive=` (external sine peaks at zero phase and no DC offset) or `modulation=` (target bridge sine peaks). Amplitudes and frequencies must be finite and positive. Explicit modulation outside the characterized range raises `ValueError`. A drive that leads outside it produces an invalid prediction.
- **Shapes:** THD broadcasts frequencies and peaks. IMD requires increasing frequency pairs and peak pairs, each with a final axis of length two. Leading axes broadcast; the pair axis is consumed. Scalar evaluations return `Distortion`.
- **Line selection:** `harmonics`, `order` and `bandwidth_hz` follow the measurement rules. The result is always a bridge prediction; it does not model startup or verify that the branch persists.

::: socd.analysis.Distortion
    options:
      merge_init_into_class: false

| Field | Meaning |
| --- | --- |
| `method`, `signal` | `"predicted"` or `"measured"`, and the signal whose peaks are reported |
| `frequencies_hz`, `amplitudes` | Aligned vectors: first one THD carrier or two IMD carriers, then products in ascending frequency |
| `products` | IMD integer pairs for products **only**, or `None` for THD |
| `ratio`, `db` | Linear amplitude ratio and `20 log10(ratio)`. Zero gives negative infinity; invalid gives NaN. |
| `valid`, `reason` | Acceptance flag and first rejection reason, or `None` when valid |
| `mode`, `status`, `sensitive`, `matrix_retry` | Observed mode, simulator completion and diagnostics. All absent on predictions. |

### Rejection reasons

Malformed requests raise errors. Validly specified measurements can still fail per row. Inspect the reason before comparing or ranking a result.

| Reason | What to check |
| --- | --- |
| `incomplete` | Simulation stopped early. Inspect `status`. |
| `numerically_uncertain` | Timing or final state failed a numerical check. |
| `duty_range` | The signal reached duties outside the branch samples. Extend the sweep. |
| `mode` | Too few complete cycles, or cycles that deviate from the branch. Inspect `mode`. |
| `drive_step` | A drive step occurred after the start. Move the window past it. |
| `carrier_band` | A requested line reaches half the observed median carrier frequency or half the minimum characterized frequency. |
| `incoherent_window` | Too few excitation periods or a nonintegral window. |
| `missing_carrier` | A fundamental vanished or is too small relative to the largest measured peak; a predicted drive may have no comparator response. |
| `modulation_range` | The drive calculation left the sampled modulation range. |
| `drive_unresolved` | A fundamental balance was singular or failed to converge. |

Sensitivity alone is a warning and does not invalidate a measurement.

::: socd.analysis.DistortionBatch
    options:
      merge_init_into_class: false

Use `.shape`, `.valid`, `.ratio`, `.db` and `.reason` without iterating. Valid rows have an empty reason string. `method` and `signal` are shared. Measurement diagnostics retain the evaluation shape; predictions have no observed diagnostics. `frequencies_hz` and `amplitudes` append a line axis padded with NaN only on rectangular export. Use `result[i]` or `grid[i,j]` for the exact line vectors and IMD pairs.
