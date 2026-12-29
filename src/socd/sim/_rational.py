"""Factored continuous-time feedback shared by both backends.

Each row holds roots, optional infinite padding, then a real multiplier.
"""
import numpy as np
from numba import njit


def factors(roots, gain):
    roots = np.asarray(roots, dtype=complex)
    if roots.ndim not in (1, 2) or not len(np.atleast_2d(roots)) or not np.all(np.isfinite(roots) | (roots == np.inf)):
        raise ValueError("roots must be vectors or matrices with optional trailing +inf padding")
    if np.any(np.diff(np.isfinite(roots).astype(int), axis=-1) > 0):
        raise ValueError("infinite padding must follow finite roots")
    batch = np.broadcast_shapes(roots.shape[:-1], np.shape(gain))
    result = np.empty((*batch, roots.shape[-1] + 1), complex)
    result[..., :-1], result[..., -1] = roots, gain
    # Sort only for validation: repeated roots must also match in multiplicity.
    if not np.array_equal(np.sort(roots), np.sort(roots.conj())):
        raise ValueError("complex roots must occur in conjugate pairs")
    return result


def system_rows(systems):
    factors = [s.factors() for s in systems]
    width = max(len(z) for z, _, _ in factors)
    num = np.full((len(systems), width + 1), np.inf, complex)
    den = np.ones((len(systems), systems[0].b.size + 1), complex)
    for i, (z, p, k) in enumerate(factors):
        num[i, :len(z)], num[i, -1], den[i, :-1] = z, k, p
    return num, den


@njit(cache=True)
def feedthrough(num, den):
    """Only equal finite root counts leave a nonzero high-frequency limit."""
    return num[-1].real if np.isfinite(num[:-1]).sum() == np.isfinite(den[:-1]).sum() else 0.


@njit(cache=True)
def feedthroughs(num, den):
    return np.array([feedthrough(num[i], den[i]) for i in range(len(num))])


def roots(row):
    return row[:-1][np.isfinite(row[:-1])]


def evaluate(s, row):
    """Evaluate one row or broadcast a batch over a shared frequency grid."""
    if row.ndim == 1:
        value = row[-1]
        for root in roots(row):
            value = value * (s - root)
        return value
    value = row[:, -1, None]
    for root in row[:, :-1].T:
        value = value * np.where(np.isfinite(root[:, None]), s - root[:, None], 1.)
    return value


def response(s, num, den, delay):
    with np.errstate(divide="ignore", invalid="ignore"):
        return evaluate(s, num) / evaluate(s, den) * np.exp(-s * np.asarray(delay)[:, None])
