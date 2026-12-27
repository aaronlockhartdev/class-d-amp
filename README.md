# socd

CPU-only steady-state simulation of self-oscillating Class-D amplifier loops,
based on [Bruno Putzeys’ harmonic analysis](https://www.hypex.nl/media/3f/62/4a/1682342035/Globally%20modulated%20self-oscillating%20amplifier.pdf).
Requires Python 3.13. Run `uv sync --locked` to install from this checkout.

```python
from socd import simulate

# Historical notebook circuit: loaded LC filter and feedback network.
result = simulate(
    numerator=[0.18, 7.7088e-7, 7.2867168e-13],
    denominator=[1.0, 1.178868e-5, 5.436534768e-11, 1.009909296e-16, 3.6725052672e-23],
    delay=160e-9,
    duty_cycles=[0.1, 0.2, 0.3, 0.4, 0.5],
    frequency_range_hz=(1e3, 1e6),
    harmonics=300,
)
print((result.frequency_hz[0] / 1e3).round(2))
# [233.19 341.9  404.76 438.52 449.24]
```

Pass the transfer function from the switching node to the comparator input,
**excluding** comparator inversion and the propagation delay. Coefficients
are in ascending powers of `s`; delay is in seconds. For a batch, pass one
coefficient row per loop and either one delay per loop or a shared scalar. A
single coefficient row is shared across the batch. All output arrays have
shape `(loops, duty_cycles)`, including for a single loop or duty cycle.

- `frequency_hz`: highest downward crossing of zero on the unwrapped phase branch in the search band.
- `dc_input`: normalized DC input offset, using the polarity of Putzeys’ Eq. (12) and Figure 11.
- `dc_gain`: slope of normalized average output versus `dc_input` (`2 / (d dc_input / d duty)`), estimated from neighboring duties. Undefined gain is `NaN`.
- `phase_margin_rad`: peak sampled phase in the nonnegative region immediately before that crossing. This is a property of the harmonic criterion, not a general stability margin.

No crossing found is reported as `NaN`, not proof the loop cannot oscillate.
Check convergence by increasing `harmonics` and `frequency_points`, and choose
a search band that covers the expected switching frequencies. This is not a
transient simulator or an optimizer. The example is a historical regression
case, not a reproduction of the paper’s reference circuit.
See [Putzeys validation](docs/putzeys-validation.md) for the paper’s circuits,
the 150 ns versus 160 ns discrepancy, and the time-domain cross-check.

Run the tests with `uv run --locked python -m unittest discover -s tests`.
