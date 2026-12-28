# Validation against Putzeys (2009)

Reference: Bruno Putzeys, [*Globally Modulated Self-Oscillating Amplifier with Improved Linearity*](https://www.hypex.nl/media/3f/62/4a/1682342035/Globally%20modulated%20self-oscillating%20amplifier.pdf), AES 37th International Conference, §§3–5. The figures in these sections are model results, not amplifier bench measurements.

## Figure 2: phase-shift controlled loop

The test fixture (`tests/test_putzeys.py`) derives the transfer function from the printed components, including both feedback branches loading the LC filter and the low-impedance input termination. At 50% duty, one harmonic is the classical phase criterion (§4.3).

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

The off-idle curve assumes the integrator sees a zero-mean error: a bias
cancels the mean bridge drive. The free-running model here changes only the
comparator threshold, not the integrator input. For this circuit it flags
off-idle harmonic points as `NO_DC_EQUILIBRIUM`. Both the transient and
the refined return map reproduce 250 kHz at idle.

## Higher-order reconstructions

The reference loops (`tests/reference_loops.py`) fit **published model plots**, not bench data. They are useful for testing the solver against sharp phase changes and multiple modes. They are not unique identifications of the amplifiers. The AES paper describes the prototypes in §6 and explicitly omits design details in §9.

| Model | Order | Effective delay | Predicted idle | Loop magnitude RMS¹ | Idle phase RMS |
|---|---:|---:|---:|---:|---:|
| AES first, Figs. 14–15 | 5 | 160.4 ns | 633.08 kHz | 0.15 dB | 0.66° |
| AES second, Figs. 18–19 | 6 | 121.7 ns | 654.01 kHz | 0.12 dB | 0.68° |
| Ncore-inspired, §§5.2–5.3 | 5 | 172.8 ns | 25.59 and 496.15 kHz | 0.20 dB | 0.54° |

¹ RMS differences from the digitized traces, using the simulated idle modulator gain on the high-frequency branch. The 650 kHz in AES §6.1 is a **design target**, not a measured idle frequency or a fit constraint.

### Reproduce the fit

From the repository root:

```sh
uv run --no-project --with scipy python tests/fit_loops.py
uv run --locked python -W error -m unittest discover -s tests
```

The fit script (`tests/fit_loops.py`) prints parameters without overwriting fixtures. To try a circuit directly:

```sh
PYTHONPATH=tests uv run --locked python - <<'PY'
from reference_loops import AES_SECOND, fixture_loop, reconstructed
from socd.sim import SolverOptions

loop = fixture_loop(*reconstructed(AES_SECOND))
r, = loop.solve([0.1, 0.2, 0.3, 0.5], options=SolverOptions(harmonics=400)).branches
print((r.frequency_hz / 1000).round(1))  # 315.1, 484.2, 583.6, 654.0 kHz
PY
```

- CSV samples (`tests/data/`) are approximate readings from the embedded plot images. Map the horizontal plot edges logarithmically from 1 kHz to 1 MHz. The magnitude axes run from −20 to 80 dB (AES) or −20 to 70 dB (Ncore); phase runs from −100° to 200°. Sample near the middle of the trace, avoiding grid lines. Decimal places preserve the digitization, not measurement accuracy.
- Fit the magnitude **shape** (remove the mean dB offset) and the phase of the 200-term switching-edge sum, not the phase of the fundamental. Use the solid curve for idle. For AES also use the high-frequency part of the 10% duty trace to help distinguish delay from high-frequency poles. The residual scales are 0.2 dB, 1° and 0.5° respectively, chosen for weighting, not confidence intervals.
- Use two pole pairs, one zero pair, a real zero, a real pole and a pure delay. AES prototype 2 adds a second real pole. The local least-squares fit uses log parameters and assumes minimum-phase zeros. The feedback path has unit DC gain because the comparator voltage scale is unknown. The fitted 5.78 MHz pole is above the plotted band and trades off with delay; neither should be taken as a recovered component value.

### Checks outside the fit

The regression tests (`tests/test_reference_loops.py`) predict the absolute loop gain using the simulated idle derivative. They also compare **14 held-out samples each** from AES Figs. 16 and 20 against a separate duty sweep. For idle gain `g0`, use `x = dc_input * g0` and `y = dc_gain / g0`, then interpolate at the plotted input values, 0.10–0.92. No horizontal or vertical scale was fitted to these curves.

| Normalized gain | RMS error | Max absolute error |
|---|---:|---:|
| Fig. 16, first prototype | 0.0091 | 0.0190 |
| Fig. 20, second prototype | 0.0045 | 0.0068 |

For [Putzeys' Ncore white paper](https://www.hypex.nl/media/41/a4/c1/1697639958/Ncore%20Technology.pdf), the fit assumes the §5.2 magnitude and §5.3 NC1200 prototype phase plots describe comparable loops, and interprets the black trace as idle. These assumptions are not confirmed by the paper. The wide search returns three idle modes; characterization without a target reports `selection_required`; separate bands isolate the reported ~26 and ~500 kHz crossings. Both pass an independent periodic step-response edge check. The crossings are visible in the fit data, not independent hardware validation. The [overload test](transients.md#overload-and-recovery) checks one release trajectory in this fitted model. The model omits active stabilization, so the result does not predict hardware recovery.

## Philips UcD patent

[US 7,113,038 B2](https://patents.google.com/patent/US7113038B2/en), Fig. 2 and columns 3–6, supplies a separate third-order check with actual component values. Use the patent's cascaded feedback and LC blocks, 6 Ω load and 200 ns pure delay. One harmonic reproduces the patent's 415 kHz phase-only estimate (415.07 kHz). The 400-harmonic result is 395.58 kHz, a solver regression value, not a published measurement.

## Conventions and scope

- If `G(s)` is the rational path before inversion and delay, the signed paper loop is `H(s) = -G(s) exp(-s * delay)`. The Eq. (7) weight is `(1 - cos(2πnh))/n` for harmonic `n`. The scanner checks zero crossings of the imaginary part in either direction, then tests the waveform.
- Eq. (12) and Fig. 11 use the opposite polarity to the `V₀ - mean` written in Eq. (9). `socd` follows Eq. (12) and the plot: `dc_input = mean - Vmod(0⁻)`. This reverses the early `socd` convention; `dc_gain` is unchanged because it now differentiates `2h - 1` with respect to the new polarity.
- The loop-gain magnitude estimate of §5.3 is `abs(H(j*2π*f)) * dc_gain`. It excludes aliasing as in the paper and is not a general closed-loop stability or distortion prediction.
- The frequency sweep brackets crossings on a finite grid; it is not an exhaustive search for oscillations. The direct term uses explicit left limits. Abrupt transitions coincident with switching edges are not modeled as separate switching events. The paper’s prototype hardware results (§6) have not been reproduced.
