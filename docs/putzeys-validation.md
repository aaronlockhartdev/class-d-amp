# Validation against Putzeys (2009)

Reference: Bruno Putzeys, [*Globally Modulated Self-Oscillating Amplifier with Improved Linearity*](https://www.hypex.nl/media/3f/62/4a/1682342035/Globally%20modulated%20self-oscillating%20amplifier.pdf), AES 37th International Conference, §§3–5. The figures in these sections are model results, not amplifier bench measurements.

## Figure 2: phase-shift controlled loop

The [test fixture](../tests/test_putzeys.py) derives the transfer function from the printed components, including both feedback branches loading the LC filter and the low-impedance input termination. At 50% duty, one harmonic is the classical phase criterion (§4.3).

| 4 Ω, 50% duty | Classical | Harmonic |
|---|---:|---:|
| Paper’s stated results (§§3, 4.4) | 494 kHz | 466 kHz |
| Circuit as drawn, **160 ns** | 475.922 kHz | 449.370 kHz |
| Same circuit with **150 ns** | 494.085 kHz | 466.264 kHz |

Changing only the delay to 150 ns matches both printed frequencies to their stated precision. It also reproduces the approximate 4 Ω and 3 Ω idle gains from Fig. 12. This suggests a schematic/analysis mismatch; it does not establish which delay the author used. The suite keeps both delay cases rather than silently replacing the schematic value.

Example points with 150 ns delay (computed, not digitized):

| Load | Frequency at h=0.1 | h=0.3 | h=0.5 | DC gain at h=0.5 |
|---|---:|---:|---:|---:|
| 4 Ω | 243.75 kHz | 420.56 kHz | 466.26 kHz | 318.34 |
| 3 Ω | 260.15 kHz | 443.05 kHz | 490.11 kHz | 347.45 |

For both delays and loads, the tests independently propagate each pole of the circuit through the high and low portions of the delayed square wave. At the harmonic solver’s frequencies, the time-domain comparator voltages agree at both edges to `1e-8` on a ±1 switching waveform. The sampled waveform is also on the expected side of the threshold between those edges, and the time-domain mean-to-edge offset matches `dc_input`.

## Figure 4: hysteresis-controlled loop

For `H(s) = 1 - 10⁶/s`, Fourier samples of the direct term land at the midpoint of each jump. The comparator sees the left limits instead: −1 at the rising edge and +1 at the falling edge for a unit direct term. The solver applies that correction before finding the crossing (Eq. 8). The independent time-domain result is `f = 10⁶ h(1-h) Hz`: at idle that is 250 kHz, and the solver gives 249.966 kHz at 3,000 harmonics. The residual error is from truncating the integrator’s harmonic sum.

## Conventions and scope

- If `G(s)` is the coefficient ratio passed to `simulate`, the signed paper loop is `H(s) = -G(s) exp(-s * delay)`. The Eq. (7) weight is `(1 - cos(2πnh))/n` for harmonic `n`. Its sum with `H` is real and positive at the zero-phase crossing on the selected branch.
- Eq. (12) and Fig. 11 use the opposite polarity to the `V₀ - mean` written in Eq. (9). `socd` follows Eq. (12) and the plot: `dc_input = mean - Vmod(0⁻)`. This reverses the early `socd` convention; `dc_gain` is unchanged because it now differentiates `2h - 1` with respect to the new polarity.
- The loop-gain magnitude estimate of §5.3 is `abs(H(j*2π*f)) * dc_gain`. It excludes aliasing as in the paper and is not a general closed-loop stability or distortion prediction.
- The frequency sweep searches one unwrapped phase branch; it is not an exhaustive search for oscillations. The zero-delay direct term uses explicit left limits. Delayed direct terms still use a truncated Fourier series, and coincident delayed and switching edges are not covered. The paper’s prototype hardware results (§6) have not been reproduced.
