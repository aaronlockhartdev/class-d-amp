"""Reference circuits for Loop. See README.md for provenance."""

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
