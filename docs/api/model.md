# Circuits and inputs

Import these types from `socd.sim`. Construct one `Loop` per circuit. Reuse the same instance when only the excitation changes. The constructors snapshot the supplied arrays; treat the loop and arrays in its states as read-only.

::: socd.sim.Loop
    options:
      merge_init_into_class: false
      members: [from_zpk, from_state_space, from_ports, response, delay, poles]

### Choosing a representation

| Constructor | Input convention | State and output |
| --- | --- | --- |
| `from_zpk` | Proper real transfer function before delay and inversion. Complex roots must come in conjugate pairs. Use `[]` for no zeros. | States belong to the realization chosen for that loop. No measurement port. |
| `from_state_space` | One input (bridge), one feedback output. Drive is a comparator threshold. | Physical coordinates, no measurement port. |
| `from_ports` | Two inputs (bridge, drive) and two outputs (comparator error, measurement). | Physical coordinates, explicit measurement port. |

For `n` states, `A` is real `(n,n)`. With one port, `B` is `(n,)` or `(n,1)`, `C` is `(n,)` or `(1,n)` and `D` is scalar or `(1,1)`. With two ports, use `B: (n,2)`, `C: (2,n)` and `D: (2,2)`. Supply finite values and nonnegative delay. Matrices use continuous time in seconds.

The state equation is `x′ = Ax + Bu`. With two ports, `u = [bridge, drive]` and `[error, output] = Cx + Du`. Error below zero requests +1. Delay applies to the bridge command, not the direct drive input. The output row need not be the comparator row. Include any dynamic load or filter states in the matrices.

`poles` contains continuous-time poles in rad/s. `response(f)` accepts nonnegative finite Hz, including an array of any shape, and returns the corresponding complex bridge-to-feedback response multiplied by the delay phase. It does not include inversion, the drive path or the output row. Avoid singular frequencies.

```python
from socd.sim import Loop

loop = Loop.from_state_space([[-1e5]], [1e5], [1], delay=1e-6)
assert loop.response([0, 1000]).shape == (2,)
```

::: socd.sim.Tone

Supply a positive finite frequency, a signed peak amplitude and an optional phase in radians. A tone adds to the piecewise-constant drive. Its phase is relative to the beginning of the run. For distortion measurements use nonzero peaks. The analytic predictor expects positive peaks and zero-phase input sines.

::: socd.sim.State

| Field | Meaning |
| --- | --- |
| `loop` | The exact circuit instance to use on restart |
| `x` | Finite vector of length `loop.poles.size`. Physical matrices require real states; modal states preserve conjugate symmetry. |
| `bridge` | Current level, +1 or −1, before queued toggles |
| `drive` | Constant drive component, excluding tones |
| `pending_s` | Strictly increasing remaining toggle times in `(0, delay]` |
| `tones` | Tuple of continuous generators with phases at this boundary |
| `on_edge` | Whether the comparator decided at this exact instant. Leave False for hand-made states. |

Prefer `cycle.state` or `trace.final_state` over hand construction. A cycle and its `state` are equivalent seeds for [Switching.run](switching.md).
