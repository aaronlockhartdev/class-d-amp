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

Use integer bins of a shared excitation period to detect mixed products coinciding with harmonics or other products. Do not assign such energy to an arbitrary product. Check execution status, local numerical reliability, the observed carrier band, constant drive bias, line separation and coherence before reduction. A row that fails an earlier check retains that reason.

Combine sidebands with the normalized five-term taper `[1/6, −2/3, 1, −2/3, 1/6]` at offsets −2 through +2. At exactly two periods use offsets `[−3,−1,0,1,3]` and weights `[1/16,−9/16,1,−9/16,1/16]`. Odd sidebands avoid sampling adjacent coherent products. Group equal stencil shapes even if frequencies differ. Measure the carrier rather than substituting its nominal input amplitude. In IMD both carriers contribute to the RSS reference.

## Predict on a selected branch

**Decision.** Interpolate comparator offset versus `m = 2 duty − 1` using a Hermite spline with slopes `1/dc_gain`. Remove the idle linear slope `k` before projecting small residuals. `_slew.py` adds the six terms in first, second and third modulation derivatives, including the delay contribution of direct feedthrough. Move linear terms into

```text
D(s) = loop.response(f) + k + L1 s + L2 s² + L3 s³
```

For target modulation the fundamental sine phasors are specified. For external drive, first compute the undelayed drive-to-comparator transfer with the appropriate negative sign. Iterate `M = (target − residual_fundamentals) / D` in complex arithmetic; using magnitudes alone would lose relative phase for two tones. Stop within 1e−10 relative change or reject after 20 iterations. Do not extrapolate outside the characterized range.

Group evaluations by FFT length and line count. A compiled pass evaluates all seven cubic contributions, and a batched real FFT projects the residual. Only unconverged rows continue. Reuse the complex loop response at repeated frequencies and divide each selected product by its own denominator. This FFT samples a smooth slow envelope, not switching edges.

The predictor assumes the selected stable branch continues to exist. It cannot detect mode capture or reconstruct filtered output. Compare against a switching **bridge** measurement at the same input and verify the operating mode. See `tests/test_result_batches.py` and `tests/test_pipeline.py`.
