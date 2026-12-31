"""Periodic response in arbitrary state coordinates, including integrators.

Integrate x' = Ax + B(u - mean(u)) over one cycle. Zero mean x implies
periodicity, even for singular A. With E(t) = exp(A t), J = integral E and
K = integral J, the state just before a rising decision satisfies
J(T) rise = 2 [h K(T) - K(T-d) + K(L-d)] B. Swap widths and negate for fall.
"""

import math

import numpy as np
from numba import njit

ACCEPTED, REJECTED, MISMATCH = range(3)


@njit(cache=True, nogil=True)
def _product(a, b):
    out = np.zeros((a.shape[0], b.shape[1]))
    for i in range(a.shape[0]):
        for k in range(a.shape[1]):
            v = a[i, k]
            for j in range(b.shape[1]):
                out[i, j] += v * b[k, j]
    return out


@njit(cache=True, nogil=True)
def _apply(a, x):
    out = np.zeros(a.shape[0])
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            out[i] += a[i, j] * x[j]
    return out


@njit(cache=True, nogil=True)
def _flow(a, b, t):
    """E(t), J(t) and K(t) B by scaling and doubling. No inverse of A."""
    n = b.size
    norm = 0.0
    for i in range(n):
        norm = max(norm, np.sum(np.abs(a[i])))
    if not math.isfinite(norm * t):
        bad = np.full((n, n), np.nan)
        return bad, bad, np.full(n, np.nan)
    halves = 0
    while norm * t > 0.5:
        t *= 0.5
        halves += 1
    # Horner series: at ||At|| <= 1/2 the omitted tail is below 5e-17.
    j, k = np.zeros((n, n)), b.copy()
    for i in range(n):
        j[i, i] = t
    for order in range(14, 0, -1):
        k = b + _apply(a, k) * (t / (order + 2))
        if order > 1:
            j = _product(a, j) * (t / order)
            for i in range(n):
                j[i, i] += t
    k *= t * t / 2
    e = _product(a, j)
    for i in range(n):
        e[i, i] += 1
    for _ in range(halves):
        k = 2 * k + _apply(j, _apply(j, b))
        j += _product(e, j)
        e = _product(e, e)
    return e, j, k


@njit(cache=True, nogil=True)
def _join(first, second, b):
    """Flow over two consecutive intervals. K(x+y) = K(x) + K(y) + J(x) J(y)."""
    (e, j, k), (ee, jj, kk) = first, second
    return _product(e, ee), j + _product(e, jj), k + kk + _apply(j, _apply(jj, b))


@njit(cache=True, nogil=True)
def _solve(a, b):
    """Gaussian elimination in place with partial pivoting. False for a singular matrix."""
    n = a.shape[0]
    for k in range(n):
        p = k
        for i in range(k + 1, n):
            if abs(a[i, k]) > abs(a[p, k]):
                p = i
        if a[p, k] == 0 or not math.isfinite(a[p, k]):
            return False
        if p != k:
            for m in (a, b):
                for j in range(m.shape[1]):
                    m[k, j], m[p, j] = m[p, j], m[k, j]
        for i in range(k + 1, n):
            ratio = a[i, k] / a[k, k]
            for j in range(k + 1, n):
                a[i, j] -= ratio * a[k, j]
            for j in range(b.shape[1]):
                b[i, j] -= ratio * b[k, j]
    for i in range(n - 1, -1, -1):
        for j in range(b.shape[1]):
            for k in range(i + 1, n):
                b[i, j] -= a[i, k] * b[k, j]
            b[i, j] /= a[i, i]
    return True


@njit(cache=True, nogil=True)
def edge_error(ab, c, direct, delay, duty, frequency):
    """Falling minus rising feedback. NaN where the periodic response is singular."""
    a, b = ab[:, :-1], ab[:, -1].copy()
    period = 1 / frequency
    high = _flow(a, b, duty * period - delay)
    low = high if duty == 0.5 else _flow(a, b, (1 - duty) * period - delay)
    # Subtract the two right-hand sides before solving, instead of two nearly equal states:
    # J(T) (fall - rise) / 2 = [J(h) J(l) - E(h) E(l) J(d)^2] B with T = h + l + 2d.
    rhs = _apply(high[1], _apply(low[1], b))
    tail = low[1]
    if delay:
        e, j, _ = _flow(a, b, delay)
        rhs -= _apply(high[0], _apply(low[0], _apply(j, _apply(j, b))))
        tail = tail + _product(low[0], j + _product(e, j))
    total = high[1] + _product(high[0], tail)
    rhs = rhs.reshape((-1, 1))
    if not _solve(total, rhs):
        return np.nan
    return 2 * (direct + np.dot(c, rhs[:, 0].copy()))


@njit(cache=True, nogil=True)
def _polarity(e, forced, x, c, drive, bias, u, first, points):
    # Repeat one constant-drive step over the segment.
    for j in range(points):
        if j >= first and not u * (np.dot(c, x) + bias) < 0:
            return False
        x = _apply(e, x) + forced * drive
    return True


@njit(cache=True, nogil=True)
def orbit(ab, c, d, delay, duty, period, points, basis, rtol):
    """Verify one candidate. Return a code, rising state, offset, gain derivative and return map."""
    a, b = ab[:, :-1], ab[:, -1].copy()
    n = b.size
    mean = 2 * duty - 1
    failed = np.empty(0), np.nan, np.nan, basis
    lag = _flow(a, b, delay)
    parts = _flow(a, b, duty * period - delay), _flow(a, b, (1 - duty) * period - delay)
    widths = _join(lag, parts[0], b), _join(lag, parts[1], b)
    behind = _join(widths[0], parts[1], b)  # One period without one delay.
    e, total, k = _join(behind, lag, b)

    rhs = np.empty((n, 4))
    rhs[:, 0] = 2 * (duty * k - behind[2] + parts[1][2])
    rhs[:, 1] = 2 * (behind[2] - (1 - duty) * k - parts[0][2])
    jt, jd, jh, jl = _apply(total, b), _apply(behind[1], b), _apply(parts[0][1], b), _apply(parts[1][1], b)
    rhs[:, 2], rhs[:, 3] = 2 * (k - period * jl), 2 * (k - period * jh)
    matrix = total.copy()
    if not _solve(matrix, rhs):
        return MISMATCH, *failed
    rise, fall = rhs[:, 0].copy(), rhs[:, 1].copy()
    # Partial derivatives at fixed T and fixed duty respectively.
    dr, df = np.dot(c, rhs[:, 2].copy()), np.dot(c, rhs[:, 3].copy())
    slopes = np.empty((n, 2))
    slopes[:, 0] = 2 * (duty * jt - jd + (1 - duty) * jl) - _apply(e, rise)
    slopes[:, 1] = 2 * (jd - (1 - duty) * jt - duty * jh) - _apply(e, fall)
    _solve(total, slopes)
    tr, tf = np.dot(c, slopes[:, 0].copy()), np.dot(c, slopes[:, 1].copy())
    derivative = dr - 2 * d - tr * (df - dr) / (tf - tr) if tf != tr else np.nan

    # A sign change at a pole, or an ill-conditioned modal decomposition,
    # must not become a cycle unless the physical edge values agree.
    scale = 2 * abs(d) + np.dot(np.abs(c), np.abs(rise) + np.abs(fall))
    scale += period * (abs(np.dot(c, _apply(a, rise) - b)) + abs(np.dot(c, _apply(a, fall) + b)))
    # At a shallow root a small voltage residual can still imply a large frequency error.
    tolerance = max(1e-10, 10 * rtol) * min(scale, period * abs(tf - tr))
    tolerance += 64 * np.finfo(np.float64).eps * scale
    if not abs(np.dot(c, fall - rise) + 2 * d) <= tolerance:
        return MISMATCH, *failed
    dc = np.dot(c, rise) - d * (1 + mean)
    norm = math.sqrt(np.dot(c, c))
    jac = basis.copy()
    if delay:
        lag_step = _flow(a, b, delay / points)
    for i in range(2):
        start, end, u = (rise, fall, 1) if i == 0 else (fall, rise, -1)
        width = duty * period if i == 0 else (1 - duty) * period
        switch = start
        if delay:
            forced = _apply(lag_step[1], b)
            if not _polarity(lag_step[0], forced, start, c, -u - mean, d * (-u - mean) - dc, u, 1, points):
                return REJECTED, *failed
            switch = _apply(lag[0], start) - _apply(lag[1], b) * (u + mean)
        step = _flow(a, b, (width - delay) / points)
        first = 0 if delay or d else 1
        if not _polarity(
            step[0], _apply(step[1], b), switch, c, u - mean, d * (u - mean) - dc, u, first, points
        ):
            return REJECTED, *failed
        velocity = _apply(a, end) + b * (u - mean)
        slope = np.dot(c, velocity)
        if not u * slope > 1e-10 * norm * math.sqrt(np.dot(velocity, velocity)):
            return REJECTED, *failed
        # Free evolution, then correct the next event time at fixed threshold.
        jac = _product(widths[i][0], jac)
        jac -= np.outer(velocity, _apply(jac.T, c)) / slope
    return ACCEPTED, rise, dc, derivative, _product(basis.T, jac)


def bias(m, mean, dc):
    """Solve DC balance for vectors of points. A comparator threshold cannot stop state drift.

    Return state offsets, external drives and a feasibility mask.
    """
    rhs = np.outer(m.b, -mean)
    if m.measurement is None:
        lhs = m.a
    else:
        lhs = np.vstack((np.column_stack((m.a, m.input_b)), np.append(m.c, m.input_d)))
        rhs = np.vstack((rhs, -dc - m.d * mean))
    scale = np.max(abs(lhs), axis=1)
    scale[scale == 0] = 1.0
    a, b = lhs / scale[:, None], rhs / scale[:, None]
    try:
        x = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        x = np.linalg.lstsq(a, b, rcond=None)[0]
    feasible = np.linalg.norm(a @ x - b, axis=0) <= 1e-10 * np.linalg.norm(b, axis=0)
    if m.measurement is None:
        return x.T, m.c @ x + m.d * mean + dc, feasible
    return x[:-1].T, x[-1], feasible
