# Carrier freedom and output damping

The previous [active study](active-search.md) used 400–650 kHz at **idle**, not throughout the modulation cycle. That is an experiment setting, not a hardware limit. The project optimizer's defaults are separate. Keep the original band as a control. For discovery, retain smooth solutions outside it and show the additional frequency and power costs alongside distortion. Do not redefine the production pass criteria from this study.

## Same circuit, different search windows

Worst switching results over both audio loads and all three delays, dB. The two columns at right refer to *separately tuned* LFF circuits, not to a higher level run on the LFLL standard winner.

| Idle window (kHz) | Standard LFLL clean proposals / 1,920 | Standard bridge THD | Standard bridge IMD | LFF bridge THD at 0.84 | LFF terminal THD at fixed 0.84 |
|---|---:|---:|---:|---:|---:|
| 400–650 | 1,533 | −100.46 | −105.87 | −83.03 | −80.94 |
| 300–800 | 1,726 | −104.96 | −109.86 | −85.92 | −83.15 |
| 300–1,000 | 1,766 | −108.33 | −113.68 | −87.58 | −86.16 |

Both seeds improved under the wider ceiling on the standard estimate. This is an adaptive search, so the *initial* proposals match but later proposals differ. All six finalists passed the switching, smoothness and recovery checks. The highest-frequency standard design still missed both targets. Its fixed-input terminal result at 0.84 was only −67.68 dB. Relaxing the window alone didn't solve high-level distortion.

[History](data/carrier.csv) · [switching and duty sweeps](data/carrier-check.csv)

## Which changes actually helped?

Base circuit: same LFLL or LFF active-RC chain, finite gain and 40 MHz GBW as before. Each extra connection was introduced into the same guarded start and jointly optimized. Use the [circuit compiler](carrier.py) for exact equations.

- **sense**: insert 1 mΩ–1 Ω in series with the filter capacitor. This introduces capacitor current into the sensed terminal voltage; model the impact on both filter and load. It isn't a lossless inductor-current probe.
- **bridge**: add a parallel low-pass bridge path into the comparator sum. The summing taps here and below are ideal high-impedance weighted differences. Buffer loading and additional buffer poles aren't modeled.
- **quad**: drive two inverting active leaky integrators from the last channel; return a fraction of the second output to the first positive input. Sum the direct, first and second outputs differentially relative to the reference. Each integrator uses 20 kΩ feedback, 4 kΩ input and a tunable feedback capacitor. This adds a complex pole pair with adjustable damping and two independent taps.
- **zobel**: put a series RC across the terminal (1–39.8 Ω, 0.1–5.01 µF). **damped** combines this with the active biquad.
- **light** and **trap**: limit the output damper's real power relative to the parallel 4 Ω load to 10% through 20 kHz. Use series RC and series RLC respectively. At fixed terminal voltage the ratio is 4R/(R² + X²), where X = ωL − 1/(ωC). The trap's resonance is above 20 kHz, so checking at 20 kHz bounds the audio band. This ratio is neither total loss nor amplifier efficiency. It does not bound dissipation at the carrier.

| Standard tuning | 650 kHz ceiling THD / IMD | 1 MHz ceiling THD / IMD |
|---|---:|---:|
| Base | −100.46 / −105.87 | −108.33 / −113.68 |
| Capacitor-current shunt | −100.33 / −106.03 | −107.93 / −112.99 |
| Filtered bridge tap | −99.79 / −105.59 | −107.83 / −113.52 |
| Active biquad and taps | −100.30 / −105.87 | −107.70 / −112.62 |
| Biquad + output RC | −106.88 / −112.80† | −112.30 / −117.93 |
| Output RC alone | −105.83 / −110.71 | −116.12 / −119.99 |

† The 650 kHz combined circuit missed all six open-load recoveries. The combined 1 MHz winner confirmed as late as 299.49 µs against a 300 µs timeout. The simpler RC-only winner took 243.85 µs worst case.

The extra active channels did not beat a simpler circuit with output damping. The RC-only standard winner peaks at 906.33 kHz, *below* the base circuit's 984.85 kHz. It is expensive in another way: damping consumes 8.47% of 4 Ω load power at 6 kHz and 60.07% at 20 kHz. The separately optimized high-level RC-only circuit reached −99.42 dB bridge / −94.59 dB terminal at 0.84, but that damper would draw 97.29% at 20 kHz. These are diagnostic designs, not build recommendations.

[Tap history](data/connections.csv) · [tap replay](data/connections-check.csv) · [damping history](data/damping.csv) · [damping replay](data/damping-check.csv)

## Lower-loss alternatives

[Power-limited searches](data/limited.csv) · [switching replay](data/limited-check.csv)

| RC tuning | Standard THD / IMD | Fixed 0.84 terminal THD | Worst recovery | Damper / 4 Ω power at 20 kHz |
|---|---:|---:|---:|---:|
| Standard, 800 kHz | −108.86 / −114.03 | −72.53 | 279.30 µs | 5.76% |
| Standard, 1 MHz | **−111.27 / −116.72** | −72.12 | 182.05 µs | 7.86% |
| High level, 800 kHz | −94.33 / −100.86 | −85.83 | 177.11 µs | 8.33% |
| High level, 1 MHz | −99.90 / −106.25 | **−91.88** | 244.18 µs | 9.02% |

All four passed the sampled branch, tracking and release checks. The best practical **simulation lead** is `7201-standard-light-1000`, generation 74. Its worst THD occurs at 1 kHz, 0.5 peak; 6 kHz at the same level gave −111.87 dB. The smallest margin to either specification is just 1.27 dB. Its carrier ranges from 900.08 to 974.91 kHz at idle and falls as low as 294.60 kHz over duty. The shortest steady pulse is 243.12 ns, at least 120.87 ns longer than the corresponding transport delay. No switchable protection was used. This is not a switching-loss, EMI or pulse-width qualification.

Approximate circuit: 14.645 µH and 1.9935 µF filter, 3.678 Ω in series with 604 nF across the terminal, 128.68 ns delay, 0.995315 fixed divider. In LFLL order the (feedback kΩ, lower-leg kΩ, pF) triples are (20.403, 4.901, 36.78), (10.760, 9.294, 640.77), (7.345, 13.614, 27.88), (10.111, 9.890, 4.72). Use the CSV, not rounded parts, for simulation. The last capacitor alone makes parasitics a serious concern. The damper consumes 0.76% of the 4 Ω load power at 6 kHz. Additive carrier loss, real op-amp overload, component tolerances, reactive speakers and nonzero post-clip signals remain untested.

The standard series RLC searches produced no accepted records at either ceiling despite many stable prescreen results. No standard RLC score is imputed. The initial RLC circuit in both profiles reached rail but didn't confirm the training release in time. The search tests only the best audio challenger per batch; lack of a record does not rule out the topology.

The high-level RLC pick at 800 kHz failed the open-load branch test at all three delays. At 1 MHz it passed but had worse terminal THD (−89.11 dB) and slower worst recovery (271.1 µs) than the limited RC pick.

## From estimates to switching results

Of 34 profile × connection × band combinations, 32 yielded an accepted record; **28/32** frozen finalists completed the sampled switching panel. Three failed recovery (the high-level 1 MHz sense and bridge designs and standard 650 kHz damped biquad) and one failed the open-load branch test. Of the 14 standard finalists that completed verification, the largest absolute differences between estimated and measured worst bridge results were 0.006 dB THD and 0.018 dB IMD, rounded up. This checks these finalists, not estimator fidelity for all proposals. The estimates predicted the matching bridge tests well. They did not predict clipping recovery or guarantee performance at a different input level or observation port.

## Why a smooth curve isn't enough

An additional endpoint check on the three standard 1 MHz designs that met both audio targets used 91 duties from 0.05 to 0.5 in steps of 0.005, the same solver settings and the original nine corners. Each retained a single stable branch. At 5% duty, open load and +5% delay, the light RC design fell to 192.28 kHz. A hardware floor of 200 kHz across 5–95% duty would **not** be met. Do not confuse this static extreme with the separate 200 kHz switching-rate test on a 0.84 tone.

[Surface check](carrier_surface.py) · [results](data/carrier-surface.csv)

All nine standard finalists from the window, damping and power-limited panels with a recorded winner had a single stable branch in the sampled search range on a denser grid. Per circuit: 169 duties from 0.08 to 0.5 (symmetry covers the other half), 11 delay scales from 0.95 to 1.05, nine load conductances from open circuit to 0.25 S. Over all nine, the largest relative errors interpolating alternate points were under 0.020% for duty, 0.007% for delay and 0.012% for load. This is sampled static evidence, not a proof of continuity or a dynamic jitter measurement.

**Ablation:** remove only the output RC from the standard 1 MHz light design, leaving its controller, trim, LC and delay untouched. At open load and nominal delay, its main branch is still stable and smooth at all 85 duties, with 907.37 kHz idle. There is now also a branch near 30.24 kHz with 52 stable points and another near 57.66 kHz. The same test with the RC attached finds only the desired mode. See `test_smooth_carrier_can_hide_competition` in [test_carrier.py](../tests/test_carrier.py). A slope objective cannot replace competing-mode detection or clipping tests.

## Multiple solutions versus capture

The [multimode follow-up](multimode.md) removes both the mode-count restriction and the unprotected release gate. Use those results for switched recovery; the comparisons here remain the historical control.

**Selection bias:** these searches excluded detected stable competitors at idle and required one branch in replay. They compare designs under that restriction, not all viable controllers. [The earlier pilot](README.md#L753-L760) ([data](data/pilot-modes.csv)) found a second stable idle cycle in 2 of 22 designs that recovered from both polarities and in 129 of 139 that timed out. [Putzeys, Ncore §5.3](https://www.hypex.nl/media/41/a4/c1/1697639958/Ncore%20Technology.pdf) distinguishes avoiding extra solutions, making them unreachable on the clipping path, and temporarily reducing loop order. The [project stability policy](../docs/stability.md) calls for testing reachability, not rejecting a design on mode count alone.

**Direct follow-up on the ablation above:** select the fast idle solution nearest 920 kHz explicitly (1,500 harmonics). Starting a quarter cycle after its rising state, command ±1.5 for 160 µs and return to zero, with no intervention. Across nominal and ±5% delay, all 12 loaded trials confirmed fast recovery within 86 µs. In all six open-load trials the circuit failed to hold the commanded rail for the last 5 µs and missed fast confirmation within 300 µs. Replaying from those same release states against the slow target nearest 30 kHz with a 15 ms window and 0.001 relative tolerance confirmed the slow orbit in all six after 7.06–7.10 ms. This is evidence of capture for these overdrive trajectories, not a clean held-rail release or a general verdict on multimode designs.

## Protocol and reproduction

68 searches × 80 generations × 12 proposals = **65,280 proposals**, not independent samples. Seeds 7201 and 7202, initial normalized CMA scale 0.026, seeded from the two previous [guarded starts](data/guard-rc.csv). The window and tap runs used shiro; damping and limited searches used the local host. The damping and power-limited panels were exploratory follow-ups, not preregistered comparisons. In particular the combined circuit's initial extra coordinates came from a feasibility pilot. Different dimensions and numerical resolutions mean equal proposal counts, not equal runtime.

Use the same guarded training loads, estimates and single positive clip test as the [previous study](active-search.md), now including the divider's load in the estimate. The first prescreen checks all three delay values at 4 Ω, 8 Ω and open. Do not count a prescreen pass as a final result. The shunt and bridge arms use 512 harmonics instead of 128 for estimates because low resolution produced unresolved scores. The standard training objective is max(THD, IMD+5); the high-level arm uses the prior 0.84 training objective. Only a batch's best audio challenger can become a record after trim and release. Freeze the lowest scoring record across the two seeds per profile, connection and band before verification. Do not replace failed finalists.

[Replay](carrier_check.py) uses the prior switching tests with a fixed divider across every corner. Require one stable branch over 85 duties at 0.005 spacing in a 5 kHz–1.5 MHz scan, using the specified idle window. Flag a log-frequency step above 0.10 or a midpoint interpolation miss above 1% as rough; these are experimental diagnostics, not specifications. Archive the full sweeps and shortest ideal periodic pulse and its margin above propagation delay. A positive margin isn't a hardware minimum-on-time guarantee. Check ±1.5 rail holds at all nine corners; a complete result requires both rail and recovery confirmation, smoothness and all applicable audio tests. A row's `status=ok` alone does not certify recovery. The calibrated bridge standard is worst THD at 1/6 kHz × 0.25/0.5 (−110 dB), IMD at 19/20 kHz × 0.15/0.20 per tone (−115 dB), 22 kHz bandwidth. The fixed-reference 0.84 terminal measurement is a separate stress test.

```sh
# Summary from frozen data; no simulation
python -m experiments.carrier_report
python -m unittest discover -s tests -p test_carrier.py

# New runs, from repository root with opt dependencies
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p runs
cp experiments/data/guard-rc.csv runs/
python -m experiments.carrier
python -m experiments.carrier --kinds quad sense bridge --bands 650 1000 --out connections
python -m experiments.carrier --kinds damped zobel --bands 650 1000 --out damping
python -m experiments.carrier --kinds light trap --bands 800 1000 --out limited
for name in carrier connections damping limited; do
    python -m experiments.carrier_check runs/$name.csv
done
python -m experiments.carrier_surface
```
