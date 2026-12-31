"""Reference circuits for Loop, with the origin of every number.

Fig. 2 of Putzeys, "Globally Modulated Self-Oscillating Amplifier with Improved
Linearity" (AES 37th Conference, 2009), is a published schematic. With the drawn
160 ns delay, the loaded circuit gives 475.92 kHz by phase and 449.37 kHz by
periodic solution. Changing only the delay to 150 ns gives 494.09 and 466.26 kHz,
matching the printed 494 and 466 kHz. The cause of the discrepancy is unknown.

AES_FIRST, AES_SECOND and NCORE are fits to published plots, NOT schematics:
the prototypes behind Figs. 16 and 20 of the same paper, and the oscillation
criterion plot in §5.3 of Putzeys, "Ncore Technology" (Hypex white paper, 2011).
The AES gain readings were digitized from those model plots, held out from the
fit and compared against normalized modulator input, not duty. RMS errors were
0.0092 and 0.0045. The Ncore paper reports solutions near 26 and 500 kHz; the
repelling cycle at 68.21 kHz belongs to the fit. Active stabilization is omitted.
None of this validates hardware.
"""

import numpy as np
from numpy.polynomial import Polynomial


def figure2(load_ohms):
    s = Polynomial([0, 1])
    # Y_feedback = 1/8k2 + 1/(680 + 1k + 1/(s*330p)) = y/a.
    a = 1 + s * 330e-12 * (680 + 1e3)
    y = a / 8.2e3 + s * 330e-12
    y_input = 1 / 1.8e3 + s * 2.2e-9
    z = y + a * y_input
    # Both feedback branches load the LC output node as well as setting Vcomp/Vout.
    numerator = z - (1 + s * 330e-12 * 1e3) * y_input
    denominator = z * (1 + s * 30e-6 * (1 / load_ohms + s * 680e-9)) + s * 30e-6 * y * y_input
    return numerator, denominator


def philips_ucd():
    """US 7,113,038 B2, Fig. 2, cols. 3–6: the patent's separate H and G blocks."""
    s = Polynomial([0, 1])
    a = 1 + s * 910 * 560e-12
    b = 1 + s * (4700 + 910) * 560e-12
    lc = 1 + s * 30e-6 * (1 / 6 + s * 680e-9)
    return b.coef, ((b + (4700 / 220) * a) * lc).coef, 200e-9


# Fitted, NOT published values. Frequencies in kHz, delay in ns. Order:
# active (f,Q), output (f,Q), zeros (f,Q), real zero, real pole, delay, [extra pole].
AES_FIRST = (14.41487, 14.7586, 73.1166, 0.967433, 70.3115, 1.58765, 127.291, 697.101, 160.369)
AES_SECOND = (14.48972, 4.02725, 71.5324, 1.01056, 68.4647, 1.77681, 106.433, 627.315, 121.656, 5775.24)
NCORE = (13.58302, 3.59651, 35.8212, 1.83487, 65.2122, 3.96020, 54.5147, 403.358, 172.835)


def reconstructed(parameters):
    """Unity-DC feedback path: absolute comparator voltage scale is unknown."""
    fp, qp, fl, ql, fz, qz, zero, pole, delay, *extra = parameters
    s = Polynomial([0, 1 / (2 * np.pi * 1000)])

    def pair(f, q):
        return 1 + s / (f * q) + (s / f) ** 2

    num = pair(fz, qz) * (1 + s / zero)
    den = pair(fp, qp) * pair(fl, ql) * (1 + s / pole)
    for f in extra:
        den *= 1 + s / f
    return num.coef, den.coef, delay * 1e-9


def fixture_loop(numerator, denominator, delay=0.0):
    """Convert the paper fixtures' ascending polynomial coefficients."""
    from socd.sim import Loop

    n, d = Polynomial(numerator), Polynomial(denominator)
    return Loop.from_zpk(n.roots(), d.roots(), n.coef[-1] / d.coef[-1], delay=delay)


def branch(loop, duties=None, *, above_hz=0.0):
    """The highest-frequency stable mode at each duty, checked to exist above a frequency."""
    from socd.analysis import Branch
    from socd.sim import Analytic

    rows = Analytic().solve(loop, np.linspace(0.2, 0.8, 17) if duties is None else duties)
    return Branch(
        max((c for c in row if c.stable and c.frequency_hz > above_hz), key=lambda c: c.frequency_hz)
        for row in rows
    )


def cascade(order):
    """Independent first-order state cascade and its product, spanning 1 kHz–4 MHz."""
    from socd.sim import Loop

    rates = 2 * np.pi * np.geomspace(1e3, 4e6, order - 2)
    zeros = 1.05 * rates
    poles = np.r_[rates, 1e6, 2e6]
    a, b = -np.diag(poles), np.zeros(order)
    c, d = np.zeros(order), 1.0
    for j, w in enumerate(poles):
        # Each section filters the preceding output; the last two are all-pole.
        b[j] = w * d
        a[j, :j] = w * c[:j]
        through = w / zeros[j] if j < len(zeros) else 0.0
        c[:j] *= through
        c[j] = 1 - through
        d *= through
    physical = Loop.from_state_space(a, b, c, delay=300e-9)
    factored = Loop.from_zpk(-zeros, -poles, poles.prod() / zeros.prod(), delay=300e-9)
    return physical, factored
