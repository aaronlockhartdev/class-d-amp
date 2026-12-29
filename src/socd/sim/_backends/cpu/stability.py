"""Local stability on the section defined by a rising comparator decision."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import get_num_threads, njit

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
            change = 0j
            for k in range(p.size):
                change += c[k] * jac[k, j]
            for k in range(p.size):
                jac[k, j] -= velocity[k] * change / slope

    # Scalar accumulation avoids a temporary vector for every matrix element.
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = 0j
            for k in range(p.size):
                value += basis[k, i].conjugate() * jac[k, j]
            matrix[i, j] = value
    if not np.isfinite(matrix).all():
        return StabilityStatus.UNRESOLVED, None
    return None, 1 / period


def _matrix_cycle(model, duty, frequency, delay, matrix, points, voltage=None, setup=None):
    """Periodic affine state, then event-time Jacobian on the comparator plane."""
    from scipy.linalg import expm

    a, b, c, d = model.a, model.b, model.c, model.d
    if not b.size or not np.any(c):
        return StabilityStatus.UNSUPPORTED_LOOP, None, None
    constrained = voltage is not None
    if not constrained and duty != .5 and not model.dc_ok:
        return StabilityStatus.NO_DC_EQUILIBRIUM, None, None
    # The delay propagators and comparator plane are shared across the duty sweep.
    n = b.size
    if setup is None:
        setup = {}
    if constrained not in setup:
        aug = model.driven if constrained else model.augmented
        lag = expm(aug * delay)
        lag_step = expm(aug * (delay / points)) if delay else None
        basis = np.linalg.qr(c[:, None], mode="complete")[0][:, 1:]
        setup[constrained] = aug, lag, lag_step, basis, np.eye(n), np.linalg.norm(c), np.linalg.norm(b)
    aug, lag, lag_step, basis, eye, norm, b_norm = setup[constrained]
    forcing = model.input_b * voltage if constrained else np.zeros_like(b)
    target = -model.input_d * voltage if constrained else 0.
    antisymmetric = duty == .5 and not constrained

    def pulse(width, u):
        end = expm(aug * (width - delay))
        transition = np.einsum("ij,jk->ik", end[:n, :n], lag[:n, :n])
        shift = u * (end[:n, n] - end[:n, :n] @ lag[:n, n])
        if constrained:
            shift += voltage * (end[:n, -1] + end[:n, :n] @ lag[:n, -1])
        return transition, shift

    period = 1 / frequency
    for _ in range(8):
        if delay >= min(duty, 1 - duty) * period:
            return StabilityStatus.UNSUPPORTED_DELAY, None, None
        high, low = duty * period, (1 - duty) * period
        h, q = pulse(high, 1)
        if antisymmetric:
            # Half-wave antisymmetry fixes the free DC offset of an integrator.
            l, rise = h, np.linalg.solve(eye + h, -q)
            fall = -rise
        else:
            l, r = pulse(low, -1)
            closure = eye - np.einsum("ij,jk->ik", l, h)
            rhs = l @ q + r
            if constrained or model.dc_nullity:
                # Choose a representative, preserving neutral directions in the full Jacobian.
                section, values = closure, rhs
                if constrained:
                    section = np.vstack((section, c / norm))
                    values = np.r_[values, (target + d) / norm]
                rise, _, rank, _ = np.linalg.lstsq(section, values, rcond=None)
                expected = n - (model.free_count if constrained else model.dc_nullity)
                if rank != expected or not np.allclose(closure @ rise, rhs, rtol=1e-9, atol=1e-12):
                    return StabilityStatus.UNRESOLVED, None, None
            else:
                rise = np.linalg.solve(closure, rhs)
            fall = h @ rise + q
        # Both comparator events see the old level, including at zero delay.
        error = c @ (fall - rise) + 2 * d
        scale = abs(d) + norm * (np.linalg.norm(rise) + period * b_norm)
        if abs(error) <= 1e-12 * scale:
            break
        dh = duty * (a @ fall + b + forcing)
        if antisymmetric:
            delta = -2 * np.linalg.solve(eye + h, -dh)
        else:
            dl = (1 - duty) * (a @ rise - b + forcing)
            rhs = l @ dh + dl
            if constrained or model.dc_nullity:
                dr = np.linalg.lstsq(section, np.r_[rhs, 0.] if constrained else rhs, rcond=None)[0]
            else:
                dr = np.linalg.solve(closure, rhs)
            delta = (h - eye) @ dr + dh
        period -= error / (c @ delta)
        if not np.isfinite(period) or abs(period * frequency - 1) > 1e-3:
            return StabilityStatus.UNRESOLVED, None, None
    else:
        return StabilityStatus.UNRESOLVED, None, None

    threshold = c @ rise - d
    if constrained and abs(threshold - target) > 1e-10 * scale:
        return StabilityStatus.UNRESOLVED, None, None
    jac = basis
    for start, end, u, width, transition in ((rise, fall, 1, high, h), (fall, rise, -1, low, l)):
        switch = lag[:n, :n] @ start - lag[:n, n] * u
        if constrained:
            switch += lag[:n, -1] * voltage
        for x, drive, duration in ((start, -u, delay), (switch, u, width - delay)):
            if not duration:
                continue
            step = lag_step if drive == -u else expm(aug * (duration / points))
            # Include the right limit of the bridge jump, not a continuous crossing.
            first = 0 if drive == u and (delay or d) else 1
            if not _polarity(step, x, c, drive, d, threshold, u, first, points, voltage or 0.):
                return StabilityStatus.INVALID_WAVEFORM, None, None
        velocity = a @ end + b * u + forcing
        slope = c @ velocity
        if abs(slope) <= 1e-10 * norm * np.linalg.norm(velocity):
            return StabilityStatus.UNRESOLVED, None, None
        if u * slope < 0:
            return StabilityStatus.INVALID_WAVEFORM, None, None
        jac = np.einsum("ij,jk->ik", transition, jac)
        jac -= np.outer(velocity, c @ jac) / slope
    matrix[:] = np.einsum("ji,jk->ik", basis, jac)
    if not np.isfinite(matrix).all():
        return StabilityStatus.UNRESOLVED, None, None
    return None, 1 / period, (rise, threshold)


@njit(cache=True)
def _polarity(step, x, c, drive, d, threshold, u, first, points, voltage):
    state = np.empty(step.shape[0])
    state[:x.size] = x
    state[-1] = voltage
    state[x.size] = drive
    following = np.empty_like(state)
    for j in range(points):
        if j >= first:
            value = 0.
            for k in range(x.size):
                value += c[k] * state[k]
            if not u * (value + d * drive - threshold) < 0:
                return False
        for k in range(state.size):
            value = 0.
            for i in range(state.size):
                value += step[k, i] * state[i]
            following[k] = value
        state, following = following, state
    return True


def periodic(modes, duty, frequency, delay, matrix, points, voltage=None, *, setup=None):
    if isinstance(modes, Matrix):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return _matrix_cycle(modes, duty, frequency, delay, matrix, points, voltage, setup)
        except (FloatingPointError, np.linalg.LinAlgError, ValueError, OverflowError):
            return StabilityStatus.UNRESOLVED, None, None
    issue, hz = _cycle(modes, duty, frequency, delay, matrix, points)
    return issue, hz, None


def _classify_radius(radii):
    return np.where(abs(radii - 1) <= 1e-6, StabilityStatus.MARGINAL,
                    np.where(radii < 1, StabilityStatus.STABLE, StabilityStatus.UNSTABLE))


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
        modal = {}
        for i in np.flatnonzero((codes == SolveStatus.OK).any(axis=1)):
            modes = _realization(circuits[0][i], circuits[1][i], circuits[3][i])
            if modes is None or isinstance(modes, Matrix):
                _analyze(modes, circuits[2][i], duties[i], frequencies[i], codes[i], status[i],
                         frequency[i], multipliers[i], radius[i], decay[i], waveform_points)
            else:
                modal.setdefault(len(modes[0]), []).append((i, modes))

        # Group equal-order maps for LAPACK. Both the modal loop and eigvals release the GIL.
        def analyze(rows):
            dim = len(rows[0][1][0]) - 1
            capacity = len(rows) * duties.shape[1]
            maps = np.empty((capacity, dim, dim), complex)
            indices = np.empty(capacity, dtype=int)
            count = 0
            for i, modes in rows:
                valid = np.flatnonzero(codes[i] == SolveStatus.OK)
                n = _modal_maps(modes, circuits[2][i], duties[i], frequencies[i], valid, maps[count:],
                                status[i], frequency[i], waveform_points)
                indices[count:count+n] = i * duties.shape[1] + valid[:n]
                count += n
            if count:
                _spectrum(maps[:count], indices[:count], status.ravel(), frequency.ravel(),
                          multipliers.reshape(status.size, multipliers.shape[-1]), radius.ravel(), decay.ravel())

        for group in modal.values():
            workers = min(8, get_num_threads(), len(group))
            if workers > 1 and len(group) * duties.shape[1] >= 512:
                with ThreadPoolExecutor(workers) as pool:
                    list(pool.map(analyze, (group[k::workers] for k in range(workers))))
            else:
                analyze(group)
    return status, frequency, multipliers, radius, decay


@njit(cache=True, nogil=True)
def _modal_maps(modes, delay, duties, frequencies, valid, maps, status, frequency, points):
    count = 0
    for j in valid:
        code, refined = _cycle(modes, duties[j], frequencies[j], delay, maps[count], points)
        if code is not None:
            status[j] = code
        else:
            frequency[j] = refined
            valid[count] = j
            count += 1
    return count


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
        if isinstance(modes, Matrix):
            setup = {}
            count = 0
            for j in valid:
                duty = duties[j]
                voltage = None
                if duty != .5 and modes.can_drive_mean:
                    voltage = (2*duty - 1) / modes.mean_per_volt
                code, refined, _ = periodic(modes, duty, frequencies[j], delay, maps[count], points, voltage,
                                             setup=setup)
                if refined is None:
                    status[j] = code
                    continue
                frequency[j] = refined
                valid[count] = j
                count += 1
        else:
            count = _modal_maps(modes, delay, duties, frequencies, valid, maps, status, frequency, points)
        if count:
            _spectrum(maps[:count], valid[:count], status, frequency, multipliers, radius, decay)


def _spectrum(maps, indices, status, frequency, multipliers, radius, decay):
    dimension = maps.shape[-1]
    try:
        values = np.linalg.eigvals(maps)
    except (FloatingPointError, np.linalg.LinAlgError):
        # A failed decomposition must not discard other duties in the batch.
        values = np.full((len(maps), dimension), np.nan + 0j)
        for i in range(len(maps)):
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
    status[indices] = _classify_radius(radii)
    stable = indices[status[indices] == StabilityStatus.STABLE]
    with np.errstate(divide="ignore"):
        decay[stable] = -1 / (frequency[stable] * np.log(radius[stable]))
