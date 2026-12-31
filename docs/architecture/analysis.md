# Spectra and prediction

## Integrate the event record

**Decision.** For a constant level `q` over the relative interval `[a,b)`, accumulate

```text
q (b − a) sinc(f (b − a)) exp(−i π f (a + b)) / T
```

where `sinc(x) = sin(πx)/(πx)` and `T` is window duration. The zero-frequency limit is simply signed area divided by duration. At an edge exactly on the left boundary use the new level. Compute drive steps the same way and use both complex exponential components of each sine.

**Reason.** Sampling an ideal discontinuous bridge aliases high-frequency energy. Raising the sample rate trades memory and time for a different error. The interval formula needs no sampled waveform, no FFT bin quantization and no event-by-frequency tensor. Preserve caller ordering after deduplicating requested lines.

## Keep the endpoint term in the physical output

Let `s = 2πif` and uppercase letters denote finite-window complex means. Integrating the state equation by parts gives

```text
(sI − A) X = B_bridge U + B_drive V + (x(0) − exp(−sT) x(T)) / T
Y = C_out X + D_bridge U + D_drive V
```

The stimulus can be coherent while the carrier phase is not. Multiplying the bridge spectrum by a steady-state transfer function would silently drop the boundary term and the independent input path.

Replay only to the starting boundary, using the existing final state at the end. Solve the **transposed**, not conjugate-transposed, system against the output row once per distinct system and frequency. Group systems by order, gather right-hand sides by row, and tile large solves. If the nearest pole distance times duration is below 1e−6, avoid the unstable resolvent: integrate the measurement as an extra state over each segment. This includes integrator DC. `tests/test_distortion.py` cross-checks quadrature and independent waveform replay.

## Select lines before computing ratios

Use integer bins of a shared excitation period to detect mixed products coinciding with harmonics or other products. Do not assign such energy to an arbitrary product. Check execution status, local numerical reliability, agreement of each cycle with the caller's branch at its own duty, the observed carrier band, constant drive bias, line separation and coherence before reduction. A row that fails an earlier check retains that reason.

Combine sidebands with the normalized five-term taper `[1/6, −2/3, 1, −2/3, 1/6]` at offsets −2 through +2. At exactly two periods use offsets `[−3,−1,0,1,3]` and weights `[1/16,−9/16,1,−9/16,1/16]`. Odd sidebands avoid sampling adjacent coherent products. Group equal stencil shapes even if frequencies differ. Measure the carrier rather than substituting its nominal input amplitude. In IMD both carriers contribute to the RSS reference.

## Predict on a selected branch

**Decision.** Interpolate comparator offset versus `m = 2 duty − 1` using a Hermite spline with slopes `1/dc_gain`. Remove the idle linear slope `k` before projecting small residuals. `_slew.py` adds the six [slew terms](#slew-terms) in first, second and third modulation derivatives, including the delay contribution of direct feedthrough. Move linear terms into

```text
D(s) = loop.response(f) + k + L1 s + L2 s² + L3 s³
```

For target modulation the fundamental sine phasors are specified. For external drive, first compute the undelayed drive-to-comparator transfer with the appropriate negative sign. Iterate `M = (target − residual) / D` in complex arithmetic over the carriers **and** the products, with a zero target for the products. Every odd product through fifth order takes part even when it is not reported, because products modulate the bridge themselves and shift one another. Ignoring that costs 0.5 dB at −40 dB distortion; with it, the reference loops agree with switching within 0.06 dB from −40 to −159 dB. Even products vanish by symmetry. Stop within 1e−10 relative change of the carriers and 1e−7 of the products, or reject after 40 iterations. Do not extrapolate outside the characterized range.

Group evaluations by FFT length and line count. Lines are integer multiples of one base, so sines come from a single table without rounding of the phase. A compiled pass evaluates all seven cubic contributions, and a batched real FFT projects the residual. Only unconverged rows continue. Reuse the complex loop response at repeated frequencies and divide each selected product by its own denominator. This FFT samples a smooth slow envelope, not switching edges.

### Slew terms

The switching frequency and ripple envelope change over the audio period. The static curve ignores this. For each sampled duty, expand the comparator offset about the frozen periodic solution through **third order in modulation rate**, not in signal level. With primes for time derivatives the extra offset is

```text
K1(m) m' + K2(m) m'' + K3(m) m'² + K4(m) m''' + K5(m) m' m'' + K6(m) m'³
```

in the column order of `_slew.coefficients`. The coefficients follow from the loop, without fitting a measured spectrum:

1. Center the pulse on carrier phase zero. Harmonic `n` is `A(m) exp(inθ)` with `A = 4 sin(nπ(1+m)/2)/(nπ)`. The code calls `A` `amp` and `dA/dm` `deriv`.
2. Expand the envelope at a displacement `τ`: `A(m(t+τ)) exp(in[θ(t+τ) − θ(t) − ω(m(t)) τ])`, where `ω` is the frozen switching rate.
3. Filter it. Each power `τ^j` becomes the `j`th derivative of the delayed feedback at `s = inω`. `_series` returns these as Taylor coefficients.
4. At each order, shift the instantaneous carrier rate so the **difference** of the two edge voltages stays zero. Their **mean** is the correction. This is `project`; its first result is the rate shift, its second the coefficient.

At first order, write `D(Y) = Σ sin(β) Im Y` and `C(Y) = Σ cos(β) Re Y` over harmonics with `β = nπ(1+m)/2`, `H` for the delayed feedback and `S = in A H'`. Frozen edge equality gives `dω/dm = −2 D(A' H)/D(S)`. A moving harmonic adds `T = A' H' + in A H'' (dω/dm)/2` per unit `m'`, and `K1 = C(T − S D(T)/D(S))`. Phase curvature contributes `τ²` already at first order, hence derivatives through six at third order.

The carrier sum is tapered with a cutoff at harmonic 64. The parts linear at idle (`K1(0)`, `K2(0)`, `K4(0)`) move to the denominator as `L1`, `L2`, `L3`, so they generate no spurious products.

The need to follow the local switching period is not specific to this derivation: [Cox et al.](https://academic.oup.com/imamat/article-abstract/82/2/355/2739337) use a warped time variable for the same reason in their perturbation analysis of a hysteretic self-oscillating amplifier. Expect the expansion to fail near branch changes, sharp resonances and clipping. `tests/test_distortion.py` compares it with switching simulation on the reference loops.

### Scope

The predictor assumes the selected stable branch continues to exist. It cannot detect mode capture or reconstruct filtered output. Compare against a switching **bridge** measurement at the same input and verify the operating mode. See `tests/test_result_batches.py` and `tests/test_pipeline.py`.
