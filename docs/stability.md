# Switching stability

A cycle can satisfy the edge equations and still repel nearby trajectories.
Conversely, several cycles can all attract small disturbances. Local stability
answers **what happens near one cycle**, not which cycle an amplifier enters.

## A competing mode at idle

From a checkout, use the [Ncore-inspired reconstruction](putzeys-validation.md#higher-order-reconstructions).
The test circuits are not part of the installed package.

```sh
PYTHONPATH=tests uv run --locked python - <<'PY'
from reference_loops import NCORE, reconstructed
from socd import Loop, StabilityStatus

loop = Loop(*reconstructed(NCORE))
for result in loop.solve(harmonics=400).branches:
    print(f"{result.refined_frequency_hz.item() / 1e3:.2f} kHz",
          StabilityStatus(result.stability_status.item()).name,
          round(result.spectral_radius.item(), 3))
PY
```

| Refined rate | Local result | Spectral radius |
| --- | --- | ---: |
| 25.59 kHz | STABLE | 0.177 |
| 68.21 kHz | UNSTABLE | 35.819 |
| 496.15 kHz | STABLE | 0.921 |

The first and last modes are the **downward** crossings discussed in the
white paper. The middle mode is an **upward** crossing in the fitted model.
It passes the sampled waveform check at idle but repels perturbations.
It is not a third published hardware result. `loop.solve()` returns all three.
`loop.characterize()` reports `selection_required=True` until you select a mode,
e.g. `loop.characterize(target_frequency_hz=500e3)`. The target is an
idle selection hint, not a fixed frequency or a stability requirement.

To inspect competing modes, use `loop.solve([0.1, 0.3, 0.5, 0.7, 0.9]).branches`.
For each branch use
`result.duties` instead of assuming the same indices on each
branch. The middle candidate fails the waveform check at 0.1 and 0.9.
Use `include_invalid=True` to inspect it there. Across different branches,
the same duty can require different comparator offsets; matching duty alone
does not establish coexistence at the same applied input.

## Why the duty range matters

On this fitted model, compare `loop.characterize((0.1, 0.9), target_frequency_hz=500e3)`
with `loop.characterize((0.05, 0.95), target_frequency_hz=500e3)`. Both pass
the numerical checks. The maximum sampled spectral radius rises from 0.921
to 1.615. At 5% and 95% duty the selected cycle still exists but is locally
unstable. The independent perturbation test confirms both endpoint results.
Neither interval identifies the exact stability boundary. This model omits
the hardware's overload stabilization.
## What the return map measures

1. Start at a rising comparator decision, before the delayed output transition.
   Use the harmonic root to initialize the period. At fixed duty, solve the
   periodic response of the linear feedback path to a delayed ±1 square wave.
   Refine the period until the two comparator edge voltages agree.
2. Hold the resulting comparator threshold fixed. Perturb the internal state
   on the threshold surface. **Do not hold duty fixed during the perturbation.**
   The next falling and rising decisions now occur at slightly different times.
3. Linearize these two event-to-event steps, multiply their Jacobians and
   express the result on the original threshold surface. This removes the
   arbitrary time shift of an autonomous orbit, leaving order − 1 multipliers.

For a simple pole p use a modal state with derivative `p (x − u)`. At constant
drive u its value after t seconds is `u + (x − u) exp(p t)`. The comparator
observes a weighted sum of these states, with row vector C determined by
the partial fractions of G. A sign change of C does not change the section.

During each interval the old drive persists for the propagation delay, then
the new drive acts until the next event. For interval length w, the
fixed-time state derivative is the diagonal matrix E of `exp(p w)`. If v is
the state velocity immediately before the next decision, its time shift is
`dt = −(C E dx)/(C v)`. The corrected perturbation is:

```text
dx_next = E dx + v dt = (I − v C / (C v)) E dx
```

Exchanging the two pulse widths swaps the order of the two event maps.
Their products AB and BA have the same eigenvalues. The simulator therefore
computes the multipliers once per mode and complementary duty pair. If the
mode disappears before idle, the two runs remain separate.

Ignoring the second term would only test the filter poles. The dominant
multiplier magnitude describes asymptotic decay **per cycle**. Compare
`decay_time_s` when different modes have very different periods.

## Scope and checks

- The modal calculation assumes a minimal, strictly proper rational path
  with distinct left-half-plane poles. Direct terms, integrators, unstable
  poles, repeated or very close poles (relative spacing below 1e-5) and
  detected cancellations are unsupported. Use the harmonic solver alone
  for those cases. The modal calculation uses NumPy, not SciPy.
- Delay must be shorter than **both** intervals. Otherwise multiple output
  events could be pending and the filter state alone is insufficient.
- The local period correction is limited to 0.1% of the starting period.
  Increase harmonics for unresolved roots. The waveform is checked again
  with the exact segment response sampled before and after the delayed
  transition. A sample grid cannot exclude arbitrarily short extra pulses.
- `tests/test_stability.py` independently perturbs a real companion-form
  realization, locates both perturbed events by bisection and compares
  the finite-difference spectral radius at 30% and 50% duty for all three modes.
- These are local, constant-input results. They do not model clipping,
  pole knockout, saturation, startup or large disturbances. An unwanted
  stable mode merits a reachability test, not an automatic hardware verdict.
