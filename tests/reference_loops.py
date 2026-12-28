"""Reference circuits for Loop. See docs/putzeys-validation.md for provenance."""

import numpy as np
from numpy.polynomial import Polynomial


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
