# Distortion analysis

Use the **bridge estimate** to compare feedback loops cheaply. Use the
**switching simulation** to assess an amplifier at its actual measurement
port. Neither quantity includes noise, dead time, or nonlinearities absent
from the supplied model.

## Single-tone THD

Here the output row explicitly measures the unfiltered bridge. That makes
it possible to compare both methods on the same signal. For a filtered
output, the filter acts differently on the fundamental and each product.

```python
from socd.sim import Amplifier

amp = Amplifier([[-2e6, 0], [1e6, -1e6]], [[2e6, 0], [0, 0]],
                [[0, 1], [0, 0]], [[0, -1], [1, 0]], delay=300e-9)
summary = amp.loop.characterize((.2, .8))
assert summary.converged and summary.max_spectral_radius < 1
prediction = summary.estimate_distortion(1000, amplitude=.25)
bench = amp.at_idle()  # Select the stable idle orbit once for this suite.
drive = .25 / abs(bench.response(1000))
tone = bench.distortion(1000, input_amplitude=drive)
print(prediction.thd_db, tone.thd_db, tone.switching_frequency_hz)
# About -57.77 dB, -57.63 dB, 465 kHz
```

`amplitude` is the requested peak bridge modulation, in units where the
rails are ±1. `input_amplitude` is a peak voltage at the reference port.
The averaged `response()` gives a starting input level, not an exact
large-signal calibration. Check `tone.amplitudes[0]` against the desired
output. The default THD includes harmonics 2–5. To include up to the tenth
harmonic but nothing above 20 kHz, pass `harmonics=10, bandwidth_hz=20000`.
An empty product band raises `ValueError`, not a perfect distortion score.

## Two-tone IMD

Continuing with the same amplifier, choose two peak amplitudes. For a
19/20 kHz test, a 22 kHz limit retains the 1 kHz difference and both
nearby third-order products. A 20 kHz limit would drop the 21 kHz line.

```python
import numpy as np

f = (19000, 20000)
levels = np.array([.2, .2])
estimate = summary.estimate_imd(f, levels, bandwidth_hz=22000)
measured = bench.imd(f, levels / abs(bench.response(f)), bandwidth_hz=22000)
print(estimate.imd_db, measured.imd_db)  # about -51.55 and -51.20 dB
print(measured.frequency_hz)           # [19000, 20000, 1000, 18000, 21000]
print(measured.products)               # [[-1, 1], [2, -1], [-1, 2]]
print(measured.amplitudes[2:])         # peaks at the three mixed frequencies
```

A product `(m, n)` represents `m*f1 + n*f2 > 0` with both coefficients
nonzero and `abs(m) + abs(n) <= order`. `order` can be 2–9. A frequency
coinciding with DC, a tone, an ordinary harmonic, or another product within
the requested orders cannot be assigned uniquely; choose different frequencies
or a lower order. Higher-order contributions at a retained line are inseparable
from it. Only the products are bandwidth-limited; both carriers are always
measured. The cutoff selects spectral lines, not a physical low-pass filter.

For a 60 Hz / 7 kHz test with 4:1 **input** peaks, measure four sideband
pairs around 7 kHz. This example also computes a different normalization
from the raw peaks:

```python
sidebands = amp.imd((60, 7000), (.4, .1), order=5, bandwidth_hz=10000)
print(sidebands.frequency_hz[2:])  # 6760, 6820, 6880, 6940, 7060, 7120, 7180, 7240 Hz
relative_to_high_tone = np.linalg.norm(sidebands.amplitudes[2:]) / sidebands.amplitudes[1]
print(sidebands.imd, relative_to_high_tone)
```

The built-in `imd` uses the root-sum-square of **both** measured carriers
as the denominator. These are CCIF- and SMPTE-style stimuli, not claims of
standards-compliant detector weighting or demodulation. Compare ratios only
when the product list, levels, bandwidth and normalization agree.

## What the estimate computes

`estimate_distortion` and `estimate_imd` reuse the selected sweep. No new
harmonic scan or transient runs. For modulation `m = 2*duty - 1`, interpolate
the DC input curve `F(m)` with cubic Hermite slopes `1/dc_gain`.
Set `k = F'(0)`. The estimator adds a slew correction to the DC curve
and removes the part linear in the stimulus. For each product, divide
the residual Fourier peak by the magnitude of
`G(s) exp(-s delay) + k + K1(0)s + K2(0)s² + K4(0)s³`, where G is the
feedback path before delay. Distortion products do not feed back into
the modulation waveform. The estimate assumes the selected mode persists.

The duty range must cover ± the sum of the amplitudes. Failed convergence,
nonpositive gain, or a retained line at or above half the minimum switching
frequency gives a NaN row. Check stability separately. For sweeps, reuse the
same result and keep the population axis first:

```python
levels = np.linspace(.05, .5, 10)
thd_db = np.stack([summary.estimate_distortion(1000, a).thd_db for a in levels], axis=-1)
```

### Slew correction

The switching frequency and ripple envelope change over the audio period.
For each sampled duty the estimate expands the comparator offset about the
steady switching solution through **third order in modulation rate**, not
third order in signal level. With time derivatives denoted by primes, the
extra terms are

```text
K1(m) m' + K2(m) m'' + K3(m) m'²
         + K4(m) m''' + K5(m) m' m'' + K6(m) m'³.
```

The coefficients come from the loop, not a fit to measured spectra. To
derive them, center the pulse on carrier phase zero and write the nth
harmonic as `A(m) exp(inθ)` with `A = 4 sin(nπ(1+m)/2)/(nπ)`.
Expand the envelope at a time displacement τ:

```text
A(m(t+τ)) exp(in[θ(t+τ) - θ(t) - ω(m(t)) τ]).
```

Here ω is the frozen switching rate in rad/s. Replace each power τ^j by
the jth derivative of delayed feedback at s = inω. At each order, shift
the instantaneous carrier rate so the **difference** of the two edge
voltages stays zero. Their **mean** gives the correction above. Phase
curvature contributes τ² at first order, hence derivatives through six
at third order. The calculation uses SI units, a tapered carrier sum
(cutoff 64), and cubic interpolation in modulation. It caches coefficients
on the characterization, not the waveform. The terms linearized at idle
move to the denominator with `k`, so they don't generate spurious products.

This is still a slow-modulation approximation. It requires at least four
duty samples and a nonsingular edge condition; unusable rows return NaN.
Use switching simulation near branch changes, delayed-edge coincidences,
sharp resonances, or clipping. The estimator cannot predict capture of a
different oscillation mode. Check the actual output port and carrier
levels before comparing a prediction with a simulation.

## What the simulation measures

`amp.distortion` and `amp.imd` start at a stable idle orbit. For several
idle branches, pass `target_frequency_hz` to select the nearest one. The
CPU solver evolves sine generators continuously alongside the amplifier
states. Both sines start at zero with positive slope. A raised-cosine
onset (`ramp_s=.001`) and a settling interval (`settle_s=.001`) precede
the measurement. Both must be positive. Abrupt onset, slew overload and
clipping recovery are separate robustness tests.

By default (`cycles=None`), the simulator and optimizer use the shortest
window spanning **at least 0.5 ms and two whole stimulus periods**:
`max(2, ceil(0.0005 * base_hz))` periods. The ramp and settling time are
separate. For IMD, the base frequency is the reciprocal of the shortest
**common period**, not the higher tone or necessarily the tone spacing.

| Stimulus | Base | Periods | Measurement time |
| --- | ---: | ---: | ---: |
| 1 kHz | 1 kHz | 2 | 2 ms |
| 6 kHz | 6 kHz | 3 | 0.5 ms |
| 10 kHz | 10 kHz | 5 | 0.5 ms |
| 19/20 kHz | 1 kHz | 2 | 2 ms |
| 60 Hz / 7 kHz | 20 Hz | 2 | 100 ms |

Pass an integer `cycles >= 2` to override the window, for example to check
convergence. The optimizer keeps every configured stimulus.
Frequencies must share a period within 10,000 high-tone cycles
(relative tolerance 1e-12). The measurement integrates bridge edges and the
state equation, including the initial/final state difference and both
output feedthroughs. A taper that vanishes to fourth order at both ends
reduces leakage from asynchronous switching. For three or more periods
this is a normalized Hann-squared window. For two periods it uses only
odd offsets (±1 and ±3 bins), so adjacent coherent lines cannot leak into
one another. No waveform resampling is needed.

For stable, well-conditioned systems driven directly at the comparator,
the tone solver evolves independent modes. Other cases use the general
matrix equations, as does a retry after an inconclusive modal event search.
This optimization applies to tone measurements, not to arbitrary initial states.

Check `switching_frequency_hz` and `max_switching_gap_s` for loss of lock.
The maximum gap includes partial intervals at the window boundaries. These
are diagnostics, not mode identification. Every retained line must be below
half the idle and observed mean switching rates. A missing complete cycle,
insufficient observed rate or failed event search (including the one-million
decision limit per segment) raises `ArithmeticError`. A bad simulation row
stops the batch. Repeat promising measurements with longer settling and
more cycles, especially for tiny products near the leakage floor.

## Why verify the best estimates?

For the [reconstructed loops](putzeys-validation.md), `experiments/reference_loops.py`
provides `direct_input`: comparator injection with bridge measurement. For
19/20 kHz with 0.2 peak **per bridge tone**, third order, 22 kHz bandwidth,
`target_frequency_hz=500000`, duty range 0.2–0.8 and four common periods:

| Reconstruction | Historical static IMD | Current estimate | Switching IMD |
| --- | ---: | ---: | ---: |
| AES first | −126.35 dB | −116.06 dB | −116.06 dB |
| AES second | −106.40 dB | −106.24 dB | −106.23 dB |
| Ncore | −111.46 dB | −111.13 dB | −111.11 dB |

At 0.15 per tone the first model's static estimate falls to −170.41 dB,
but both the slew estimate and switching simulation give −122.23 dB.
Doubling the window from four to eight periods
changes that measurement by less than 0.02 dB. Convergence of the DC curve
does not establish accuracy of the distortion approximation. Verify sharp
minima under switching before ranking a design. These are model comparisons,
not measurements of the published hardware.
