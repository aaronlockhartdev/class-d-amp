# Feedback search results

These runs used the [benchmark runner](benchmark.md), not the two-objective
[tutorial study](first-search.md). The archived data and scripts live under
`experiments/` in the repository. The comparisons describe simulated models.

## Pilot results

```bash
uv run --locked --extra opt --extra cuda python -m socd.opt.benchmark --out runs/experiments/pilot \
  --orders 5 10 --feedback voltage mixed --seeds 229 230 231 \
  --population 64 --generations 10 --backend cuda --adaptive 6
```

Run summaries (`experiments/pilot.csv`) for 46,080 screens and 420 adaptive rechecks on an
RTX 4070 Ti. Each cell below is the median screen hypervolume across three seeds;
higher is better. V = voltage feedback, M = mixed. Wins count the 12 individual
order/family/seed comparisons, **not** the four medians.

| Method | V5 | M5 | V10 | M10 | Wins | Adaptive passes | Adaptive wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sobol | .240 | .229 | .227 | .156 | 0 | 58/65 | 0 |
| NSGA-II | **.396** | .360 | .352 | .326 | 2 | 66/72 | 3 |
| NSGA-III | .352 | .326 | .452 | .343 | 1 | 64/71 | 1 |
| MOEA/D | .345 | .353 | **.738** | **.462** | 6 | 71/72 | 5 |
| GDE3 | .321 | .286 | .243 | .319 | 0 | 61/68 | 0 |
| CMA-ES | .387 | **.393** | .455 | .192 | 3 | 69/72 | 3 |

MOEA/D led at order 10, but its mixed order-10 scores varied from .095 to
.680. CMA-ES had the highest median across all 12 runs (.391 vs .380 for
MOEA/D). These are short searches; keep both in the next comparison. Neither
this sample nor the hypervolume reference establishes an optimal algorithm.

One voltage-feedback order-10 MOEA/D candidate (seed 231, first adaptive
shortlist member) is worth reproducing separately:

```python
from dataclasses import replace
from socd.opt import DEFAULT_OPTIONS, Problem, Space

from experiments.pilot import PILOT

check = Problem(Space(10)).evaluate([PILOT], mode="adaptive", options=replace(DEFAULT_OPTIONS, harmonics=2000))
print(check.feasible, check.objectives)
```

At 4 Ω it idles at 517.47 kHz, with a 62.89 dB normal-operation gain floor,
1.97 dB ripple and a maximum sampled radius of 0.9595. It also has a stable
16.52 kHz competitor. Its estimates (−142.65 dB THD / −158.41 dB IMD) are
optimistic. A separate switching check used direct comparator injection, bridge
measurement, drive scaled by the averaged response, the same stimuli as the
screen, 1 ms ramp and settling, and 16 coherent cycles. Worst THD / IMD was
−135.56 / −137.14 dB at 4 Ω, but −111.33 / −131.18 dB at 8 Ω. These are
idealized simulations, not predictions of hardware noise or clipping recovery.

## Order-10 robustness study

The pilot feedback is the LC filter times these unity-DC sections and the
150 ns delay. Frequencies are natural frequencies in kHz, not the imaginary
parts of the roots. A biquad's numerator is `1 + s/(ωz Qz) + (s/ωz)²`,
with the corresponding pole terms in the denominator.

| Pole | Pole Q | Zero | Zero Q |
| ---: | ---: | ---: | ---: |
| 376.78 | — | 115.70 | — |
| 19.39 | 5.67 | 33.60 | 5.15 |
| 16.30 | 4.59 | 30.64 | 3.11 |
| 21.90 | 1.88 | 40.15 | 3.52 |
| 1023.74 | — | 948.90 | — |

The three biquads concentrate feedback near the top of the audio band.
At 4 Ω the feedback magnitude peaks 20.44 dB above DC near 16.71 kHz.
Direct comparator injection therefore produces a **non-flat** input-to-bridge
response (gain 0.095 there). The [tone calibration](benchmark.md#corner-search-and-switching-checks) permits equal-output
comparisons; a practical amplifier still needs an input network.

At idle the solver found stable cycles at 517.47 and 16.52 kHz (radii 0.9595
and 0.4781). Starting from rest with either bridge polarity reached 517.47 kHz.
After either overload polarity, a full 3 ms trace ended at **16.52 kHz**.
This diagnosis uses the full trace, not just a recovery timeout.

```bash
uv run --locked python -m experiments.pilot > vertices.csv
```

This repeats the adaptive and switching checks at nominal and at every
combination of 2/4/8 Ω, L ±10%, C ±5%, delay ±5% (24 vertices). Two vertices
exceeded the 600 kHz idle ceiling, both at 2 Ω, 646 nF and 142.5 ns. Moving
only the lead pole from 376.78 to 360.58 kHz (coordinate 0 minus .04) fixed
both. These are deterministic stress cases, not a yield estimate.

The [five-plant benchmark](benchmark.md#corner-search-and-switching-checks) (CUDA, seed 231) passed 5 of 6 adaptive
rechecks for each method. The top rechecked MOEA/D and CMA-ES designs had
45.33 and 42.03 dB minimum gain, respectively; worst simulated THD was −97.72
and −96.04 dB. These are single-seed results, not a method ranking.

Next, a local search started from the trim. Use `trim + .04 * (2 *
Space(10).sobol(8, 231) - 1)` as in `pilot.py`. Screen with 1,000 harmonics
at nominal and vertices 0, 1, 7, 16, 19 and 23 (zero-based `itertools.product`
order as above, delay varying fastest). Of 256 points, 146 passed and 142
kept at least 55 dB minimum gain. Of the six best by worst estimated THD,
three survived adaptive verification at 1,500 harmonics on the full grid.
This grid was used for selection, so it is not an independent validation set.

Detailed results (`experiments/vertices.csv`). Worst values across the 24 vertices, excluding
nominal. THD and IMD are from switching simulation, not the search estimates.
Gain is the minimum over the normal operating range. Each column can have a
different limiting vertex.

| Design | Passes | Idle kHz | Gain dB | THD dB | IMD dB | Max radius |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 22/24 | 463–605 | 56.67 | −109.19 | −122.84 | .9820 |
| Trim | 24/24 | 450–593 | 56.44 | −108.61 | −123.06 | .9816 |
| Local 186 | 24/24 | 436–580 | 58.03 | −110.44 | −119.09 | .9697 |
| Local 231 | 24/24 | 455–598 | 57.81 | −110.30 | −117.18 | .9618 |
| Local 17 | 24/24 | 451–597 | 58.42 | −110.07 | −126.17 | .9602 |

Local 17 trades about 0.36 dB of THD for 7.1 dB of IMD versus 186. Its
worst THD is only 0.07 dB below the −110 dB goal, and worst radius exceeds
the .95 aspiration (the hard limit is 1). Doubling the measurement to 32
cycles reproduced its limiting THD and IMD within 0.001 dB. All five designs
started correctly at all vertices, but none returned to the target in the
2 ms after either overload. This test varies the plant, not the controller
components. It does not establish performance between vertices or on hardware.

## Baselines

With the default 10–90% stability range, power 7 and seed 229, 349 of 2,560 passed on the first
screen. Of these, 17 had instability outside 10–90% duty. With adaptive
sampling and 1,500 base harmonics, 14 of those 17 passed, two did not converge
and one lost coverage.

### Original strict baseline (used for the plots)

To reproduce the original screen, use
`--requirements '{"stability_duty_range":[0.05,0.95]}'`.

With power 7 and seed 229, the CPU and CUDA screens agreed on the pass mask
for all 2,560 rows. Repeating only the retry shortlist on CPU with 1,000
instead of 500 base harmonics gave:

| Family | Drawn | First pass | Retry | Additional passes |
| --- | ---: | ---: | ---: | ---: |
| Voltage | 1,280 | 233 | 82 | 33 |
| Mixed | 1,280 | 96 | 212 | 42 |

All 20 groups had at least one first-pass candidate, but order 12 had only
four between the families. These counts measure sampling yield, not the best
achievable performance at each order. Verify finalists adaptively and with
switching simulations before treating small differences as meaningful.

## Feedback and loop-gain plots

From the repository root, rerun this baseline and regenerate the three PNGs:

```bash
uv run --locked --extra plot python -m experiments.compare
```

- Feedback magnitude and phase (`experiments/plots/feedback.png`) shows all passing designs.
  Magnitudes are relative to each design's 20 Hz value. Phase includes delay.
- Loop gain (`experiments/plots/loop-gain.png`) highlights the best **minimum** loop gain
  per family, not the lowest distortion. The lower plot takes the minimum over
  20 Hz–20 kHz at each duty. Both winners and five references are rechecked
  adaptively with 1,500 base harmonics and 2,048 audio frequencies.
- Screen results by order (`experiments/plots/by-order.png`) includes the higher-resolution retries.

The estimated loop magnitude is `abs(loop.response(f)) * dc_gain`, without
aliasing correction. The [references](putzeys-validation.md) retain their
own plants and delays. They are model comparisons, not hardware measurements
or entries subject to the same design constraints.
