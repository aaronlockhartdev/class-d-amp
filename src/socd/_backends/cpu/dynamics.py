"""Real state-space dynamics and the diagonal fast path."""

import numpy as np
from numba import njit
from numpy.polynomial import Polynomial

from ..._state_space import Matrix


def _modes(num, den):
    # Unit-DC modal states obey x' = p (x - u), with output c @ x.
    if num.degree() >= den.degree():
        return None
    p = den.roots().astype(complex)
    if np.any(p.real >= 0):
        return None
    separation = abs(p[:, None] - p) + np.diag(abs(p))
    if np.any(separation < 1e-5 * abs(p)):
        return None
    # Repeated roots can split much farther than the separation cutoff.
    derivative = p * den.deriv()(p)
    if np.any(abs(derivative) < 1e-5 * Polynomial(abs(den.coef))(abs(p))):
        return None
    c = -num(p) / derivative
    if p.size == 1:
        c[0] = num(0) / den(0)  # Keep the exact DC rail for monotone step responses.
    if np.any(abs(num(p)) <= 1e-12 * Polynomial(abs(num.coef))(abs(p))):
        return None  # Cancelled modes do not belong in a minimal return map.
    # Orthonormal basis of the comparator section c @ dx = 0.
    basis = np.linalg.qr(c.conj()[:, None], mode="complete")[0][:, 1:]
    return p, c, basis, np.linalg.norm(c)


def _companion(num, den):
    # Rescale time before forming the companion matrix: raw s**n coefficients
    # are often tens of orders of magnitude apart at switching frequencies.
    n = den.degree()
    if not n:
        return np.zeros((0, 0)), np.zeros(0), np.zeros(0), num(0) / den(0)
    k = np.arange(n, 0, -1)
    coeff = den.coef / den.coef[-1]
    w = np.max(abs(coeff[:-1]) ** (1 / k)) or 1.
    scale = w ** np.arange(n + 1)
    top = np.pad(num.coef, (0, n - num.degree())) * scale / (den.coef[-1] * scale[-1])
    bottom = coeff * scale / scale[-1]
    a = np.eye(n, k=1)
    a[-1] = -bottom[:-1]
    return w * a, w * np.eye(n)[-1], top[:-1] - top[-1] * bottom[:-1], top[-1]


def _realization(num, den, system=None):
    if system is not None:
        return system
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            num, den = Polynomial(num).trim(), Polynomial(den).trim()
            modes = _modes(num, den)
            return modes if modes is not None else Matrix.balanced(*_companion(num, den))
        except (FloatingPointError, np.linalg.LinAlgError):
            return None


@njit(cache=True)
def _advance(p, state, drive, dt):
    return drive + (state - drive) * np.exp(p * dt)


@njit(cache=True, error_model="numpy")
def _edges(p, duty, period, delay):
    high, low = duty * period, (1 - duty) * period
    denominator = np.expm1(p * period)
    rise = 2 * np.exp(p * (low - delay)) * np.expm1(p * high) / denominator - 1
    fall = 1 - 2 * np.exp(p * (high - delay)) * np.expm1(p * low) / denominator
    return rise, fall
