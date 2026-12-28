# Feedback models

## Start from the information you have

Use `Loop.from_zpk` when the design variables are zeros, poles and gain. Use
`Loop(A, B, C, D)` when you know the state equations. Use `Amplifier` if you
also know how audio drives those states and which voltage you want to measure.
The three choices share the same harmonic solver. Only the last two specify
physical state coordinates.

### Multiple feedback sources

One switching bridge can feed several sensing paths. Keep one copy of each
physical state and combine the sensed signals in the comparator equation.
For an ideal output inductor L and shunt capacitor C driving resistance R:

- `L di/dt = u - v`, where u is the bridge level;
- `C dv/dt = i - v/R`;
- `feedback = 0.1 i + 0.8 v + 0.00005 u`.

Here the current coefficient is in ohms. This example varies the load without
changing the sensing network. It illustrates the model, not a hardware design.

```python
import numpy as np
from socd.sim import Amplifier, Loop

L, C = 30e-6, 680e-9
loads = [2., 4., 8.]
A = [[[0, -1/L], [1/C, -1/(R*C)]] for R in loads]
loop = Loop(A, [1/L, 0], [.1, .8], 5e-5, delay=150e-9)
for mode in loop.solve().branches:
    print(loads[mode.loop_index], round(mode.frequency_hz.item()), mode.stable.item())
# 2.0 470662 True
# 4.0 339012 True
# 8.0 243207 True

# Subtract the audio input at the comparator; measure capacitor voltage.
amp = Amplifier(A, [[1/L, 0], [0, 0]], [[.1, .8], [0, 1]],
                [[5e-5, -1], [0, 0]], delay=150e-9)
f = np.geomspace(20, 1e6)
np.testing.assert_allclose(amp.loop.response(f), loop.response(f))
```

If the sensors or controller have dynamics, add their states to A. Two feedback
networks can have the same transfer function at one load and behave differently
at another. A single aggregate ZPK model cannot infer that load dependence.

## Numerical checks

Both CPU and CUDA evaluate the products of the supplied factors and differentiate
them by the product rule. Neither expands them into a high-order polynomial.
For explicit state equations, poles come from A and zeros from the finite
generalized eigenvalues of the system matrix `[[A,B],[C,D]]` against
`diag(I,0)`. The first nonzero term of `D, CB, CAB, ...` determines the gain
and relative degree. The time-domain solver keeps the original states, even if
a pole and zero cancel in the feedback response.

`tests/test_state_space.py` compares orders 3–12 with direct solves of
`(sI - A)x = B` at DC and at 300 frequencies from 20 Hz to 1 GHz. The fixture
cascades sections spanning 1 kHz to 4 MHz. It checks both representations,
then starts each transient on the refined periodic orbit and checks its period.
Additional tests cover closely clustered ZPK resonances and six identical
resonant state pairs. `tests/test_backend_contract.py` compares order-12
frequencies, local gains and return-map radii across the backends.

These are regression cases, not a guarantee for all twelfth-order systems.
Ill-conditioned eigenvalues, near cancellations, unbounded products and narrow
resonances remain numerical risks. Compare `loop.response(f)` with an independent
state solve around sensitive frequencies. Check sampled waveform validity,
resolution convergence and switching stability separately.

## Importing old coefficient data

If only ascending polynomial coefficients are available, change the frequency
unit before converting. SciPy expects descending powers. For example, using
`s = w * q` keeps both terms of this denominator near one:

```python
import numpy as np
from scipy.signal import tf2zpk
from socd.sim import Loop

num, den = np.array([1.]), np.array([1., 10e-6])
w = 1e5
z, p, k = tf2zpk((num*w**np.arange(num.size))[::-1], (den*w**np.arange(den.size))[::-1])
loop = Loop.from_zpk(z*w, p*w, k*w**(len(p)-len(z)), delay=1e-6)
assert np.isclose(loop.response(0), 1)
```

Rescaling cannot recover information lost when expanding repeated or closely
spaced roots. Prefer the original factors or state equations whenever possible.
