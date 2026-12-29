"""Reference circuits for Loop. See docs/putzeys-validation.md for provenance."""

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


def direct_input(parameters, delay_factor=1.):
    """Explicit comparator injection; measure the bridge, not a presumed LC output."""
    from scipy.signal import tf2ss

    from socd.sim import Amplifier

    num, den, delay = reconstructed(parameters)
    w = 2*np.pi*50e3
    a, b, c, d = tf2ss((num*w**np.arange(len(num)))[::-1], (den*w**np.arange(len(den)))[::-1])
    return Amplifier(a*w, np.c_[b*w, np.zeros_like(b)], np.vstack((c, np.zeros_like(c))),
                     [[d.item(), -1], [1, 0]], delay*delay_factor)

def fixture_loop(numerator, denominator, delay=0.):
    """Import historical ascending-coefficient fixtures; pad unequal orders."""
    from socd.sim import Loop

    def convert(values):
        values = np.array(values)
        rows = np.full((*values.shape[:-1], values.shape[-1]-1), np.inf, complex)
        gain = np.empty(len(np.atleast_2d(values)))
        for i, row in enumerate(np.atleast_2d(values)):
            coeff = np.trim_zeros(row, 'b')
            gain[i] = coeff[-1] if coeff.size else 0.
            if coeff.size > 1:
                np.atleast_2d(rows)[i, :coeff.size-1] = np.polynomial.polynomial.polyroots(coeff)
        return rows, gain if values.ndim == 2 else gain[0]

    z, k = convert(numerator)
    p, d = convert(denominator)
    return Loop.from_zpk(z, p, k / d, delay)

def cascade(order):
    """Independent first-order state cascade and its product, spanning 1 kHz–4 MHz."""
    from socd.sim import Loop

    rates = 2*np.pi*np.geomspace(1e3, 4e6, order - 2)
    zeros = 1.05*rates
    poles = np.r_[rates, 1e6, 2e6]
    a, b = -np.diag(poles), np.zeros(order)
    c, d = np.zeros(order), 1.
    for j, w in enumerate(poles):
        # Each section filters the preceding output; the last two are all-pole.
        b[j] = w*d
        a[j, :j] = w*c[:j]
        through = w/zeros[j] if j < len(zeros) else 0.
        c[:j] *= through
        c[j] = 1 - through
        d *= through
    physical = Loop(a, b, c, delay=300e-9)
    factored = Loop.from_zpk(-zeros, -poles, poles.prod()/zeros.prod(), 300e-9)
    return physical, factored
