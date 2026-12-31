# Operating mode and spectra

Import from `socd.analysis`. Pass a scalar trace or a nonempty, one-dimensional collection of traces. `start_s` is a nonnegative time in seconds or one value per trace. It must precede the end of every complete trace.

::: socd.analysis.Branch
    options:
      merge_init_into_class: false

A branch is the reference for everything that depends on the operating mode: the checks below, the [distortion measurements](distortion.md) and the predictor. `cycles`, `duty` and `frequency_hz` are the samples in order, `loop` the circuit, `idle` the cycle at duty 0.5 and `min_frequency_hz` the lowest sampled frequency.

```python
import numpy as np
from socd.analysis import Branch
from socd.sim import Analytic, Loop

loop = Loop.from_zpk([], [-2e6, -1e6], 2e12, delay=300e-9)
sweep = Analytic().solve(loop, np.linspace(.2, .8, 17))
assert (sweep.count == 1).all()  # otherwise choose one cycle per duty yourself
branch = Branch(c for (c,) in sweep)
```

Do not mix modes: nothing can tell a jump between two modes from a steep frequency curve. Cover the duties the signal reaches, about `0.5 ± modulation/2` plus some ripple at high signal frequencies.

::: socd.analysis.check_mode

A cycle counts only when both rising edges lie in the assessed window. Its frequency is compared with the branch at its own duty, by linear interpolation between samples. Pass one branch, or a collection holding one per circuit. A trace of any other circuit raises `ValueError`.

`mode_rtol=0.2` is the largest accepted deviation of a single cycle. On the reference loops, settled cycles on the intended mode stayed within 10% up to 20 kHz and 70% modulation, while captured modes were 95% away. Startup transients can deviate much more, so set `start_s`. Use a smaller value when modes lie closer together. `min_cycles` is a positive integer. Incomplete runs are reported separately.

To enforce an absolute limit on the switching frequency, for example for interference, test `trace.frequency_hz` directly.

::: socd.analysis.ModeStatus
    options:
      merge_init_into_class: false
      members: [ON_BRANCH, OFF_BRANCH, MIXED, DUTY_RANGE, INSUFFICIENT, INCOMPLETE]

| Value | Classification |
| --- | --- |
| `on_branch` | Enough complete periods, all consistent with the branch and no excessive boundary gap |
| `off_branch` | Every cycle that could be compared deviates: most likely another mode |
| `mixed` | Some cycles deviate, or the window edge has a gap longer than the slowest accepted period |
| `duty_range` | No cycle deviates, but some lie outside the sampled duties. Extend the sweep. |
| `insufficient` | Fewer than the requested number of periods, including a complete but railed trace |
| `incomplete` | Simulation stopped before completing the request |

::: socd.analysis.ModeCheck
    options:
      merge_init_into_class: false

`status` gives the classification. `cycles` counts complete periods, `off_branch_cycles` those that deviate and `out_of_range_cycles` those outside the sampled duties, which are not compared. `max_deviation` is the largest relative frequency error among compared cycles. `median_frequency_hz` is the median of individual reciprocal periods, not the reciprocal of their mean. Incomplete records report zero counts, no median and no deviation.

::: socd.analysis.ModeCheckBatch
    options:
      merge_init_into_class: false

The same fields are arrays. Batch `status` uses the string values of `ModeStatus`. Missing medians and deviations are NaN. Indexing one row restores its enum and optional values.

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
