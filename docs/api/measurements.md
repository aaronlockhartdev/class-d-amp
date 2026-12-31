# Operating mode and spectra

Import from `socd.analysis`. Pass a scalar trace or a nonempty, one-dimensional collection of traces. `start_s` is a nonnegative time in seconds or one value per trace. It must precede the end of every complete trace.

::: socd.analysis.check_mode

Use `frequency_range_hz=(low, high)` for the expected **bridge switching** band, with `0 < low < high`. A cycle counts only when both rising edges lie in the assessed window. `min_cycles` is a positive integer. Incomplete runs are reported separately.

::: socd.analysis.ModeStatus
    options:
      merge_init_into_class: false
      members: [IN_BAND, OUT_OF_BAND, MIXED, INSUFFICIENT, INCOMPLETE]

| Value | Classification |
| --- | --- |
| `in_band` | Enough complete periods, all in the inclusive band and no excessive boundary gap |
| `out_of_band` | Enough complete periods, all below the band or all above it |
| `mixed` | Other sufficiently long records, including crossing both sides or missing boundary coverage longer than `1/low` |
| `insufficient` | Fewer than the requested number of periods, including a complete but railed trace |
| `incomplete` | Simulation stopped before completing the request |

::: socd.analysis.ModeCheck
    options:
      merge_init_into_class: false

`status` gives the classification. `cycles` counts complete periods and `out_of_band_cycles` counts violations. `median_frequency_hz` is the median of individual reciprocal periods, not the reciprocal of their mean. Incomplete records report zero counts and no median.

::: socd.analysis.ModeCheckBatch
    options:
      merge_init_into_class: false

The same fields are arrays. Batch `status` uses the string values of `ModeStatus`. Missing medians are NaN. Indexing one row restores its enum and optional median.

::: socd.analysis.measure_spectrum

For window duration `T` and time `t` relative to its start, the coefficient is the integral of `y(t) exp(−2πift)` divided by `T`. This is a rectangular window, not the taper used by distortion measurements.

- `bridge` integrates the ±1 levels between actual delayed edges.
- `drive` combines the exact steps and continuous sines with phase.
- `output` reconstructs the physical measurement, including direct terms and the two window boundary states. Requires `Loop.from_ports`.

For a coherent real sinusoid away from DC, twice the magnitude gives its peak. Never double DC. Noncoherent frequencies can receive leakage from other lines. The function raises `ValueError` for an incomplete trace, invalid signal, missing port or invalid frequency/start vector. It does not decide whether a completed trace is trustworthy; check mode and numerical flags separately.

```python
import numpy as np
from socd.analysis import measure_spectrum
from socd.sim import Loop, Switching, Tone

loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
trace = Switching().run(loop, .003, tones=[Tone(1000, .1)])
lines = measure_spectrum(trace, [0, 1000, -1000], signal="drive", start_s=.001)
np.testing.assert_allclose(lines, [0, -.05j, .05j], atol=1e-14)
```
