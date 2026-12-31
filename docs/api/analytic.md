# Periodic analysis

Import these names from `socd.sim`. The solver searches for regular two-decision orbits. It does not simulate startup.

::: socd.sim.Analytic

| Setting | Interpretation |
| --- | --- |
| `backend` | `"cpu"`, `"cuda"` for the current device or `"cuda:N"` for a device index |
| `frequency_range_hz` | Positive increasing search limits. The solver excludes periods in which delay reaches either pulse width. |
| `frequency_points` | At least two samples in the logarithmic search grid. A finer grid can reveal close roots. |
| `frequency_rtol` | Relative refinement tolerance from four float64 epsilons through 1e−5 |
| `waveform_points` | At least two samples for polarity checking within constant-drive segments |
| `stability` | Boolean; disabling it omits the return-map calculation |

The CPU backend spreads circuits and duties over all Numba threads. `solve` accepts one loop or a sequence and a scalar or one-dimensional duty vector. Duty is the fraction at +1, strictly between zero and one. The default 0.5 is idle. A tuple is frequency sorted. Empty means no candidate passed this search, not proof that none exists. A finite grid can miss tangencies and narrow extra pulses.

::: socd.sim.Cycle
    options:
      merge_init_into_class: false

| Attribute | Interpretation |
| --- | --- |
| `duty`, `frequency_hz` | Requested duty and detected switching frequency |
| `dc_input` | Edge feedback minus mean feedback, not the external bias voltage |
| `dc_gain` | Local derivative of `2*duty−1` with respect to `dc_input`; NaN for a singular derivative |
| `state` | State immediately after the rising decision, or `None` when DC balance is infeasible |
| `multipliers` | Return-map eigenvalues, or `None` without a tested feasible orbit |
| `spectral_radius` | Maximum absolute multiplier, or zero for an empty transverse section |
| `stable` | True below unit radius, False above it, None when untested, infeasible or within 1e−6 of unity |

Attraction is local to this solution. It is not a guarantee that the loop will start there.

::: socd.sim.CycleBatch
    options:
      merge_init_into_class: false

`count` is an integer array with the same shape as the batch. `rejected` has the same shape and counts grid samples and candidate roots discarded because the periodic equations were numerically unusable there. Lightly damped resonances cause some; a rejection never affects other cells. If it is nonzero and an expected mode is missing, narrow the band or add realistic damping. Pass `[loop]` to see it for one circuit. Cells hold tuples, not a padded mode axis. A tuple index is **not** a branch identifier. Collect the chosen cycles in a [Branch](measurements.md) to describe one mode over duty.

```python
from socd.sim import Analytic, Loop

loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
grid = Analytic().solve([loop], [.3, .5, .7])
assert grid.shape == (1, 3)
assert grid[0].shape == (3,)
assert grid.count[0, 1] == 1
idle, = grid[0, 1]
```

::: socd.sim.harmonic_error

Use this independent check to evaluate a falling-minus-rising edge residual, not to enumerate or validate modes. Frequencies must be positive and the delay shorter than each pulse. `harmonics` is a positive integer. The result follows the frequency shape. A finite sum approximates the dynamic part; direct feedthrough is treated at its left limits. At idle a one-harmonic phase test generally differs from the square-wave solution.
