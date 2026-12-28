"""Local stability on the section defined by a rising comparator decision."""

import numpy as np
from numba import njit
from numpy.polynomial import Polynomial

from ...results import SolveStatus, StabilityStatus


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
    c = -num(p) / (p * den.deriv()(p))
    if np.any(abs(num(p)) <= 1e-12 * Polynomial(abs(num.coef))(abs(p))):
        return None  # Cancelled modes do not belong in a minimal return map.
    # Orthonormal basis of the comparator section c @ dx = 0.
    basis = np.linalg.qr(c.conj()[:, None], mode="complete")[0][:, 1:]
    return p, c, basis, np.linalg.norm(c)


@njit(cache=True, error_model="numpy")
def _edges(p, duty, period, delay):
    high, low = duty * period, (1 - duty) * period
    denominator = np.expm1(p * period)
    rise = 2 * np.exp(p * (low - delay)) * np.expm1(p * high) / denominator - 1
    fall = 1 - 2 * np.exp(p * (high - delay)) * np.expm1(p * low) / denominator
    return rise, fall


@njit(cache=True, error_model="numpy")
def _cycle(modes, duty, frequency, delay, matrix, points):
    p, c, basis, c_norm = modes
    period = 1 / frequency
    # The Fourier root seeds a local solve. Don't jump to a neighbouring mode.
    for _ in range(6):
        if delay >= min(duty, 1 - duty) * period:
            return StabilityStatus.UNSUPPORTED_DELAY, None
        rise, fall = _edges(p, duty, period, delay)
        error = np.sum(c * (fall - rise)).real
        if abs(error) <= 1e-12 * c_norm:
            break
        step = min(1e-6 * period, (period - delay / min(duty, 1 - duty)) / 2)
        left = _edges(p, duty, period - step, delay)
        right = _edges(p, duty, period + step, delay)
        delta = np.sum(c * (right[1] - right[0] - left[1] + left[0])).real
        if not np.isfinite(delta) or delta == 0:
            return StabilityStatus.UNRESOLVED, None
        period -= 2 * step * error / delta
        if abs(period * frequency - 1) > 1e-3:
            return StabilityStatus.UNRESOLVED, None
    else:
        return StabilityStatus.UNRESOLVED, None

    jac = basis.copy()
    for start, end, u, width in ((rise, fall, 1, duty * period), (fall, rise, -1, (1 - duty) * period)):
        switch = -u + (start + u) * np.exp(p * delay)
        for x, drive, duration in ((start, -u, delay), (switch, u, width - delay)):
            if duration == 0:
                continue
            # Propagate all equally spaced checks with one exponential per pole.
            first = 0 if drive == u and delay > 0 else 1
            voltage = np.zeros(points)
            for k in range(p.size):
                step = np.exp(p[k] * (duration / points))
                state = x[k] - drive
                for j in range(points):
                    voltage[j] += ((drive + state - start[k]) * c[k]).real
                    state *= step
            for v in voltage[first:]:
                if not np.isfinite(v):
                    return StabilityStatus.UNRESOLVED, None
                if u * v >= 0:
                    return StabilityStatus.INVALID_WAVEFORM, None

        velocity = p * (end - u)
        slope = np.sum(c * velocity).real
        if not np.isfinite(slope) or abs(slope) <= 1e-10 * c_norm * np.sqrt(np.sum(np.abs(velocity)**2)):
            return StabilityStatus.UNRESOLVED, None
        if u * slope < 0:
            return StabilityStatus.INVALID_WAVEFORM, None
        # Free evolution, then correct the next event time at fixed threshold.
        jac *= np.exp(p * width)[:, None]
        for j in range(jac.shape[1]):
            jac[:, j] -= velocity * np.sum(c * jac[:, j]) / slope

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            matrix[i, j] = np.sum(basis[:, i].conj() * jac[:, j])
    if not np.isfinite(matrix).all():
        return StabilityStatus.UNRESOLVED, None
    return None, 1 / period


def _empty_timing(size, order):
    frequency, radius, decay = np.full((3, *size), np.nan)
    multipliers = np.full((*size, max(0, order - 1)), np.nan + 0j)
    status = np.full(size, StabilityStatus.SKIPPED, dtype=np.int8)
    return status, frequency, multipliers, radius, decay


def stability_arrays(circuits, duties, frequencies, codes, enabled, waveform_points):
    """Batch-major arrays; the final axis holds the section eigenvalues."""
    status, frequency, multipliers, radius, decay = _empty_timing(duties.shape, circuits[1].shape[1] - 1)
    status[codes == SolveStatus.INVALID_WAVEFORM] = StabilityStatus.INVALID_WAVEFORM
    if enabled:
        for i, (num, den, delay) in enumerate(zip(*circuits)):
            _analyze(_realization(num, den), delay, duties[i], frequencies[i], codes[i], status[i],
                     frequency[i], multipliers[i], radius[i], decay[i], waveform_points)
    return status, frequency, multipliers, radius, decay


def _realization(num, den):
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            return _modes(Polynomial(num).trim(), Polynomial(den).trim())
        except (FloatingPointError, np.linalg.LinAlgError):
            return None


def _analyze(modes, delay, duties, frequencies, codes, status, frequency, multipliers, radius, decay, points):
    valid = np.flatnonzero(codes == SolveStatus.OK)
    if not valid.size:
        return
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if modes is None:
            status[valid] = StabilityStatus.UNSUPPORTED_LOOP
            return
        dimension = modes[2].shape[1]
        maps = np.empty((valid.size, dimension, dimension), dtype=complex)
        indices = np.empty_like(valid)
        count = 0
        for j in valid:
            code, refined = _cycle(modes, duties[j], frequencies[j], delay, maps[count], points)
            if refined is None:
                status[j] = code
                continue
            frequency[j] = refined
            indices[count] = j
            count += 1

        if not count:
            return
        indices = indices[:count]
        try:
            values = np.linalg.eigvals(maps[:count])
        except (FloatingPointError, np.linalg.LinAlgError):
            # A failed decomposition must not discard other duties in the batch.
            values = np.full((count, dimension), np.nan + 0j)
            for i in range(count):
                try:
                    values[i] = np.linalg.eigvals(maps[i])
                except (FloatingPointError, np.linalg.LinAlgError):
                    pass
        with np.errstate(over="ignore", invalid="ignore"):
            radii = np.max(abs(values), axis=1, initial=0.)
        ok = np.isfinite(radii)
        failed = indices[~ok]
        status[failed] = StabilityStatus.UNRESOLVED
        frequency[failed] = np.nan
        indices, radii = indices[ok], radii[ok]
        multipliers[indices, :dimension] = values[ok]
        radius[indices] = radii
        status[indices] = np.where(abs(radii - 1) <= 1e-6, StabilityStatus.MARGINAL,
                                   np.where(radii < 1, StabilityStatus.STABLE, StabilityStatus.UNSTABLE))
        stable = indices[status[indices] == StabilityStatus.STABLE]
        with np.errstate(divide="ignore"):
            decay[stable] = -1 / (frequency[stable] * np.log(radius[stable]))
