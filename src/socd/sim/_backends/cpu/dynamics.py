"""Real state-space dynamics and the diagonal fast path."""

import numpy as np
from numba import njit
from numpy.polynomial import Polynomial

from ..._rational import roots
from ..._state_space import Matrix


def _modes(z, p, gain):
    # Unit-DC modal states obey x' = p (x - u), with output c @ x.
    if z.size >= p.size or np.any(p.real >= 0) or not gain:
        return None
    separation = p[:, None] - p
    np.fill_diagonal(separation, 1.)
    scale = abs(p[:, None]) + abs(p)
    np.fill_diagonal(scale, 1.)
    if np.any(np.prod(abs(separation) / scale, axis=1) < 1e-5):
        return None  # Ill-conditioned partial fractions.
    if np.any(abs(p[:, None] - z) <= 1e-12 * abs(p[:, None])):
        return None
    c = -gain * np.prod(p[:, None] - z, axis=1) / (p * np.prod(separation, axis=1))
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


def _sections(values):
    # Pair numerator and denominator independently: a lone real zero need not
    # have another real zero to share its section (SciPy's analog pairing can fail).
    real = sorted(values[values.imag == 0].real, key=abs, reverse=True)
    pairs = [(v, v.conjugate()) for v in values if v.imag > 0]
    pairs.extend(real[i:i+2] for i in range(0, len(real), 2))
    # Keep a possible first-order section last so every section is proper.
    pairs.sort(key=lambda pair: (len(pair), abs(pair[0])), reverse=True)
    return [Polynomial(np.poly(pair).real[::-1]) for pair in pairs]


def _cascade(z, p, gain):
    # Keep repeated or tightly clustered poles in real sections. Never
    # expand the whole loop or split a repeated pole for partial fractions.
    from itertools import zip_longest

    a, b, c, d = np.zeros((0, 0)), np.zeros(0), np.zeros(0), 1.
    for top, bottom in zip_longest(_sections(z), _sections(p), fillvalue=Polynomial([1.])):
        # Scale each section to unit peak coefficient in normalized time.
        w = abs(bottom.coef[0])**(1 / max(1, bottom.degree())) or 1.
        factor = Polynomial(abs(bottom.coef))(w) / Polynomial(abs(top.coef))(w)
        aa, bb, cc, dd = _companion(top * factor, bottom)
        gain /= factor
        a = np.block([[a, np.zeros((b.size, bb.size))], [np.outer(bb, c), aa]])
        b, c, d = np.r_[b, bb*d], np.r_[dd*c, cc], dd*d
    return Matrix.balanced(a, b, gain*c, gain*d)


def _realization(num, den, system=None):
    if system is not None:
        return system
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            z, p, gain = roots(num), roots(den), num[-1].real
            modes = _modes(z, p, gain)
            if modes is not None:
                return modes
            return _cascade(z, p, gain)
        except (FloatingPointError, np.linalg.LinAlgError, ValueError):
            return None


@njit(cache=True)
def _advance(p, state, drive, dt):
    result = np.empty_like(state)
    for i in range(p.size):
        u = drive if p[i].real else 0.
        result[i] = u + (state[i] - u) * np.exp(p[i] * dt)
    return result


@njit(cache=True, error_model="numpy")
def _edges(p, duty, period, delay):
    high, low = duty * period, (1 - duty) * period
    denominator = np.expm1(p * period)
    rise = 2 * np.exp(p * (low - delay)) * np.expm1(p * high) / denominator - 1
    fall = 1 - 2 * np.exp(p * (high - delay)) * np.expm1(p * low) / denominator
    return rise, fall
