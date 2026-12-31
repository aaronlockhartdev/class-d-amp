"""Centered PWM pulse envelope through third order in modulation rate."""

import numpy as np
from scipy.interpolate import CubicSpline

from socd.sim.model import Modes


def _series(loop, s):
    """Taylor coefficients of delayed dynamic feedback at carrier harmonics."""
    model = loop._system
    g = np.empty((7, *s.shape), complex)
    if isinstance(model, Modes):
        inv = 1 / (s[..., None] - model.poles)
        response = -model.weights * model.poles * inv
        for j in range(7):
            g[j] = response.sum(axis=-1)
            response *= -inv
    else:
        # Repeated resolvent solves retain repeated poles and hidden physical states.
        n = model.b.size
        width = max(1, (1 << 20) // (n * n))
        flat = g.reshape(7, -1)
        for i in range(0, s.size, width):
            z = s.ravel()[i : i + width]
            a = z[:, None, None] * np.eye(n) - model.a
            rhs = np.broadcast_to(model.b, (len(z), n))
            for j in range(7):
                response = np.linalg.solve(a, rhs[..., None])[..., 0]
                flat[j, i : i + width] = np.einsum("ij,j->i", response, model.c)
                rhs = -response
    lag = np.exp(-s * loop.delay)
    for j in range(6, 0, -1):
        factor = 1.0
        for k in range(1, j + 1):
            factor *= -loop.delay / k
            g[j] += factor * g[j - k]
    return g * lag


def coefficients(loop, duties, frequencies, count=64):
    """Columns multiply m', m'', m'², m''', m'm'', m'³ (SI)."""
    n = np.arange(1, count)
    angle = np.pi * duties[:, None] * n
    sn, cs = np.sin(angle), np.cos(angle)
    t = np.minimum(1.0, 2 - 2 * n / count)
    taper = t**3 * (10 - 15 * t + 6 * t * t)
    amp, deriv = 4 * sn * taper / (np.pi * n), 2 * cs * taper
    g = _series(loop, 2j * np.pi * frequencies[:, None] * n)

    # Project onto the edge mean (real) and half difference (imaginary).
    def moments(weight):
        table = np.empty((7, 4, len(duties)), complex)
        for k in range(4):
            z = g * (1j * n) ** k
            table[:, k] = np.sum(weight * (cs * z.real + 1j * sn * z.imag), axis=-1)
        return table

    u, v = moments(amp), moments(deriv)
    sensitivity = u[1, 1]

    def project(term):
        # Shift the instantaneous carrier until both comparator edges agree.
        shift = -term.imag / sensitivity.imag
        return shift, term.real + sensitivity.real * shift

    def derivative(x, order=1):
        return CubicSpline(m, x)(m, order)

    m = 2 * duties - 1
    # a = dω/dm; l, b, c are frequency corrections for m', m'', m'².
    a = -2 * v[0, 0].imag / sensitivity.imag
    l, k1 = project(v[1, 0] + a * u[2, 1])
    da, dl = derivative(a), derivative(l)
    q = (np.pi / 2) ** 2
    b, k2 = project(v[2, 0] + l * u[2, 1] + a * u[3, 1])
    c, k3 = project(
        (q + l * l) * u[2, 2]
        + dl * u[2, 1]
        + 2 * l * v[2, 1]
        + 3 * a * v[3, 1]
        + da * u[3, 1]
        + 3 * l * a * u[3, 2]
        + 3 * a * a * u[4, 2]
    )
    # Collect third-order terms of the delayed pulse envelope.
    _, k4 = project(b * u[2, 1] + v[3, 0] + l * u[3, 1] + a * u[4, 1])
    _, k5 = project(
        (derivative(b) + 2 * c) * u[2, 1]
        + 2 * b * (l * u[2, 2] + v[2, 1])
        + 3 * ((q + l * l + b * a) * u[3, 2] + 2 * l * v[3, 1] + dl * u[3, 1])
        + 10 * a * (v[4, 1] + l * u[4, 2])
        + 3 * da * u[4, 1]
        + 10 * a * a * u[5, 2]
    )
    _, k6 = project(
        derivative(c) * u[2, 1]
        + 2 * c * (l * u[2, 2] + v[2, 1])
        + (q + 3 * l * l) * v[3, 2]
        + 3 * dl * v[3, 1]
        + derivative(l, 2) * u[3, 1]
        + l * (3 * q + l * l) * u[3, 3]
        + 3 * (l * dl + c * a) * u[3, 2]
        + 6 * a * (q + l * l) * u[4, 3]
        + 4 * da * v[4, 1]
        + derivative(a, 2) * u[4, 1]
        + (6 * a * dl + 4 * l * da) * u[4, 2]
        + 12 * l * a * v[4, 2]
        + 15 * a * a * (v[5, 2] + l * u[5, 3])
        + 10 * a * da * u[5, 2]
        + 15 * a**3 * u[6, 3]
    )
    # Restore the linear -D*m(t-delay) term removed from the carrier sums.
    delay = loop.delay
    direct = 0.0 if isinstance(loop._system, Modes) else loop._system.d
    k1 += direct * delay
    k2 -= direct * delay**2 / 2
    k4 += direct * delay**3 / 6
    return np.stack((k1, k2, k3, k4, k5, k6), axis=-1)
