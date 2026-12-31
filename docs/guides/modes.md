# Choose and verify a mode

A periodic solution answers a different question from a startup simulation. First inspect the candidates. Then simulate from rest and from a selected cycle to check whether they agree.

## Inspect the candidates

```python
from socd.sim import Analytic, Loop, Status, Switching

loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
solver = Analytic(frequency_range_hz=(100_000, 600_000))
cells = solver.solve(loop, [.3, .5, .7])
for modes in cells:
    for c in modes:
        print(c.duty, c.frequency_hz, c.stable, c.dc_gain)

stable = [c for c in cells[1] if c.stable is True and c.state is not None]
idle, = stable
```

Unpacking one value is an assertion about this example, not a branch selector. For an unfamiliar design, inspect frequency, duty, DC input, gain and stability across the sweep. A missing mode may need a denser grid. A root's position in the sorted tuple can change as other roots enter or leave the search band.

`dc_input` describes a modulator offset, **not** the external constant drive needed to reproduce the orbit. Pass `initial=idle` to preserve the actual bias, state, bridge and queued edge.

## Compare startup and a seeded run

```python
import numpy as np
from socd.analysis import Branch, check_mode

# One mode per duty here. With several, pick the cycle of one mode at each duty yourself.
branch = Branch(c for (c,) in solver.solve(loop, np.linspace(.2, .8, 13)))
sim = Switching()
runs = sim.run([loop, loop], .001, initial=[None, idle])
assert (runs.status == Status.OK).all()
checks = check_mode(runs, branch, start_s=.0002)
assert checks.on_branch.all()
print(checks.median_frequency_hz, checks.max_deviation)
```

Each cycle is compared with the branch frequency at that cycle's own duty. Modes closer together than `mode_rtol` still need a tighter tolerance or an inspection of the periods and duties. Agreement of the settled cycles does not prove that the orbit is stable. Try several seeds and repeat with tighter tolerances when `sensitive` or `numerically_uncertain` is set.

## Apply a step and resume

```python
first = sim.run(loop, .001, initial=idle, drive=[(0, 0), (.0005, .1)])
assert first.status is Status.OK
second = sim.run(loop, .001, initial=first.final_state)
assert second.status is Status.OK
assert second.initial_state.drive == .1
wave = second.sample(5e6)
error = wave.feedback - wave.threshold
```

Times in the continuation start at zero. Pending toggle times are relative to the boundary. Omitted tones inherit phase; explicitly pass `tones=()` to stop them. Future drive steps are not a property of the final state. Supply a new schedule for subsequent steps.

## Decide what to refine

- **Missing or inconsistent roots:** widen the band, increase `frequency_points` and `waveform_points`, and compare the sets of accepted cycles. Tangencies can evade a sign-change search.
- **Partial trace:** inspect [Status](../api/switching.md). Increasing `max_events` helps an exhausted event cap but not an instantaneous relay loop.
- **Uncertain crossing:** inspect timing uncertainty and repeat with a better-conditioned realization or tighter refinement. A successful matrix retry is not proof of phase accuracy.
- **Unstable or sensitive trajectory:** perturb the seed and compare the observed operating modes. Local attraction does not determine the size of the basin.
