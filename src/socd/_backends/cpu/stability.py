"""Local stability on the section defined by a rising comparator decision."""

import numpy as np
from numba import njit

from ..._state_space import Matrix
from ...results import SolveStatus, StabilityStatus
from .dynamics import _advance, _edges, _realization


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
        switch = _advance(p, start, -u, delay)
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


def _matrix_cycle(model, duty, frequency, delay, matrix, points):
    """Periodic affine state, then event-time Jacobian on the comparator plane."""
    from scipy.linalg import expm

    a, b, c, d = model.a, model.b, model.c, model.d
    if not b.size or not np.any(c):
        return StabilityStatus.UNSUPPORTED_LOOP, None, None
    if duty != .5 and not model.dc_ok:
        return StabilityStatus.NO_DC_EQUILIBRIUM, None, None
    eye = np.eye(b.size)
    aug = model.augmented
    lag = expm(aug * delay)

    def pulse(width):
        # First hold the previous level for the delay, then drive +1.
        end = expm(aug * (width - delay))
        return end[:-1, :-1] @ lag[:-1, :-1], end[:-1, -1] - end[:-1, :-1] @ lag[:-1, -1]

    period = 1 / frequency
    for _ in range(8):
        if delay >= min(duty, 1 - duty) * period:
            return StabilityStatus.UNSUPPORTED_DELAY, None, None
        high, low = duty * period, (1 - duty) * period
        h, q = pulse(high)
        if duty == .5:
            # Half-wave antisymmetry fixes the free DC offset of an integrator.
            l, rise = h, np.linalg.solve(eye + h, -q)
            fall = -rise
        else:
            l, r = pulse(low)
            closure = eye - l @ h
            rise = np.linalg.solve(closure, l @ q - r)
            fall = h @ rise + q
        # Both comparator events see the old level, including at zero delay.
        error = c @ (fall - rise) + 2 * d
        scale = abs(d) + np.linalg.norm(c) * (np.linalg.norm(rise) + period * np.linalg.norm(b))
        if abs(error) <= 1e-12 * scale:
            break
        dh = duty * (a @ fall + b)
        if duty == .5:
            delta = -2 * np.linalg.solve(eye + h, -dh)
        else:
            dl = (1 - duty) * (a @ rise - b)
            dr = np.linalg.solve(closure, l @ dh + dl)
            delta = (h - eye) @ dr + dh
        period -= error / (c @ delta)
        if not np.isfinite(period) or abs(period * frequency - 1) > 1e-3:
            return StabilityStatus.UNRESOLVED, None, None
    else:
        return StabilityStatus.UNRESOLVED, None, None

    threshold = c @ rise - d
    basis = np.linalg.qr(c[:, None], mode="complete")[0][:, 1:]
    jac = basis
    for start, end, u, width, transition in ((rise, fall, 1, high, h), (fall, rise, -1, low, l)):
        switch = lag[:-1, :-1] @ start - lag[:-1, -1] * u
        for x, drive, duration in ((start, -u, delay), (switch, u, width - delay)):
            if not duration:
                continue
            step = expm(aug * (duration / points))
            # Include the right limit of the bridge jump, not a continuous crossing.
            first = 0 if drive == u and (delay or d) else 1
            if not _polarity(step, x, c, drive, d, threshold, u, first, points):
                return StabilityStatus.INVALID_WAVEFORM, None, None
        velocity = a @ end + b * u
        slope = c @ velocity
        if abs(slope) <= 1e-10 * np.linalg.norm(c) * np.linalg.norm(velocity):
            return StabilityStatus.UNRESOLVED, None, None
        if u * slope < 0:
            return StabilityStatus.INVALID_WAVEFORM, None, None
        jac = transition @ jac
        jac -= np.outer(velocity, c @ jac) / slope
    matrix[:] = basis.T @ jac
    if not np.isfinite(matrix).all():
        return StabilityStatus.UNRESOLVED, None, None
    return None, 1 / period, (rise, threshold)


@njit(cache=True)
def _polarity(step, x, c, drive, d, threshold, u, first, points):
    state = np.empty(x.size + 1)
    state[:-1] = x
    state[-1] = drive
    for j in range(points):
        if j >= first and not u * (np.sum(c * state[:-1]) + d * drive - threshold) < 0:
            return False
        state = step @ state
    return True


def periodic(modes, duty, frequency, delay, matrix, points):
    if isinstance(modes, Matrix):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return _matrix_cycle(modes, duty, frequency, delay, matrix, points)
        except (FloatingPointError, np.linalg.LinAlgError, ValueError, OverflowError):
            return StabilityStatus.UNRESOLVED, None, None
    issue, hz = _cycle(modes, duty, frequency, delay, matrix, points)
    return issue, hz, None


def _empty_timing(size, order):
    frequency, radius, decay = np.full((3, *size), np.nan)
    multipliers = np.full((*size, max(0, order - 1)), np.nan + 0j)
    status = np.full(size, StabilityStatus.SKIPPED, dtype=np.int8)
    return status, frequency, multipliers, radius, decay


def stability_arrays(circuits, duties, frequencies, codes, enabled, waveform_points):
    """Batch-major arrays; the final axis holds the section eigenvalues."""
    status, frequency, multipliers, radius, decay = _empty_timing(duties.shape, circuits[1].shape[1] - 1)
    status[codes == SolveStatus.INVALID_WAVEFORM] = StabilityStatus.INVALID_WAVEFORM
    status[codes == SolveStatus.NO_DC_EQUILIBRIUM] = StabilityStatus.NO_DC_EQUILIBRIUM
    if enabled:
        for i, (num, den, delay, system) in enumerate(zip(*circuits)):
            _analyze(_realization(num, den, system), delay, duties[i], frequencies[i], codes[i], status[i],
                     frequency[i], multipliers[i], radius[i], decay[i], waveform_points)
    return status, frequency, multipliers, radius, decay


def _analyze(modes, delay, duties, frequencies, codes, status, frequency, multipliers, radius, decay, points):
    valid = np.flatnonzero(codes == SolveStatus.OK)
    if not valid.size:
        return
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if modes is None:
            status[valid] = StabilityStatus.UNSUPPORTED_LOOP
            return
        dimension = max(0, modes.b.size - 1) if isinstance(modes, Matrix) else modes[2].shape[1]
        maps = np.empty((valid.size, dimension, dimension), dtype=complex)
        indices = np.empty_like(valid)
        count = 0
        for j in valid:
            code, refined, _ = periodic(modes, duties[j], frequencies[j], delay, maps[count], points)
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
