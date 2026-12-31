"""Periodic response in arbitrary state coordinates, including integrators."""

import numpy as np
from numba import njit
from scipy.linalg import expm


class EdgeMismatch(ArithmeticError):
    """The candidate frequency does not satisfy the physical periodic equations."""


def edges(m, duty, period, delay, *, derivatives=False):
    """Zero-mean states just before each decision, then optional partials.

    Integrate x' = Ax+B(u-mean(u)) over one cycle. Zero mean x implies
    periodicity, even for singular A. J(t) = integral exp(A t), K = integral J.
    J(T) rise = 2 [h K(T) - K(T-d) + K(L-d)] B. Swap widths and negate for fall.
    """
    n = m.b.size
    aug = np.zeros((2 * n + 1, 2 * n + 1))
    aug[:n, :n] = m.a
    aug[:n, n : 2 * n] = np.eye(n)
    aug[n : 2 * n, -1] = m.b
    times = (period, period - delay, (1 - duty) * period - delay, duty * period - delay)
    # At idle or zero delay some intervals coincide. Exponentiate them only once.
    unique = dict.fromkeys(times)
    blocks = expm(np.asarray(list(unique))[:, None, None] * aug)[:, :n]
    if len(unique) < 4:
        lookup = {t: i for i, t in enumerate(unique)}
        blocks = blocks[[lookup[t] for t in times]]
    j = blocks[:, :, n : 2 * n]
    k, lag, low, high = blocks[:, :, -1]
    rhs = 2 * np.column_stack((duty * k - lag + low, -(1 - duty) * k + lag - high))
    states = np.linalg.solve(j[0], rhs)
    if not derivatives:
        return states.T
    # Partial derivatives at fixed T and fixed h respectively.
    jt, jd, jl, jh = j @ m.b
    dh = 2 * np.column_stack((k - period * jl, k - period * jh))
    dt = 2 * np.column_stack((duty * jt - jd + (1 - duty) * jl, -(1 - duty) * jt + jd - duty * jh))
    dt -= np.einsum("ij,jk->ik", blocks[0, :, :n], states)
    dr, df = m.c @ np.linalg.solve(j[0], dh)
    tr, tf = m.c @ np.linalg.solve(j[0], dt)
    derivative = dr - 2 * m.d - tr * (df - dr) / (tf - tr) if tf != tr else np.nan
    return states[:, 0], states[:, 1], derivative, tf - tr


@njit(cache=True)
def _polarity(step, x, c, drive, d, threshold, u, first, points):
    state = np.empty(step.shape[0])
    state[: x.size] = x
    state[x.size] = drive
    following = np.empty_like(state)
    for j in range(points):
        if j >= first:
            value = 0.0
            for k in range(x.size):
                value += c[k] * state[k]
            if not u * (value + d * drive - threshold) < 0:
                return False
        for k in range(state.size):
            value = 0.0
            for i in range(state.size):
                value += step[k, i] * state[i]
            following[k] = value
        state, following = following, state
    return True


def orbit(m, duty, period, delay, points, stability, rtol):
    rise, fall, derivative, slope = edges(m, duty, period, delay, derivatives=True)
    # A sign change at a pole, or an ill-conditioned modal decomposition,
    # must not become a cycle unless the physical edge values agree.
    scale = abs(m.c) @ (abs(rise) + abs(fall)) + 2 * abs(m.d)
    scale += period * (abs(m.c @ (m.a @ rise - m.b)) + abs(m.c @ (m.a @ fall + m.b)))
    # At a shallow root a small voltage residual can still imply a large frequency error.
    tolerance = max(1e-10, 10 * rtol) * min(scale, period * abs(slope)) + 64 * np.finfo(float).eps * scale
    if not abs(m.c @ (fall - rise) + 2 * m.d) <= tolerance:
        raise EdgeMismatch("periodic edge mismatch; check conditioning or narrow the band")
    mean = 2 * duty - 1
    dc = m.c @ rise - m.d * (1 + mean)
    n = m.b.size
    basis = np.linalg.qr(m.c[:, None], mode="complete")[0][:, 1:] if stability else np.empty((n, 0))
    jac = basis
    aug = m.driven[:-1, :-1]
    lag = expm(aug * delay) if delay else None
    lag_step = expm(aug * (delay / points)) if delay else None
    for start, end, u, width in ((rise, fall, 1, duty * period), (fall, rise, -1, (1 - duty) * period)):
        switch = lag[:n, :n] @ start - lag[:n, n] * (u + mean) if delay else start
        for x, drive, duration in ((start, -u, delay), (switch, u, width - delay)):
            if not duration:
                continue
            step = lag_step if drive != u else expm(aug * (duration / points))
            first = 0 if drive == u and (delay or m.d) else 1
            if not _polarity(step, x, m.c, drive - mean, m.d, dc, u, first, points):
                return None
        velocity = m.a @ end + m.b * (u - mean)
        slope = m.c @ velocity
        if not u * slope > 1e-10 * np.linalg.norm(m.c) * np.linalg.norm(velocity):
            return None
        if stability:
            jac = np.einsum("ij,jk->ik", expm(m.a * width), jac)
            jac -= np.outer(velocity, m.c @ jac) / slope
    return rise, dc, derivative, np.einsum("ji,jk->ik", basis, jac)


def bias(m, mean, dc):
    """Solve DC balance separately. A comparator threshold cannot stop state drift."""
    rhs = -mean * m.b
    if m.measurement is None:
        lhs = m.a
    else:
        lhs = np.vstack((np.column_stack((m.a, m.input_b)), np.r_[m.c, m.input_d]))
        rhs = np.r_[rhs, -dc - m.d * mean]
    scale = np.max(abs(lhs), axis=1)
    scale[scale == 0] = 1.0
    a, b = lhs / scale[:, None], rhs / scale
    try:
        x = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        x = np.linalg.lstsq(a, b, rcond=None)[0]
    if np.linalg.norm(a @ x - b) > 1e-10 * np.linalg.norm(b):
        return None
    if m.measurement is None:
        return x, m.c @ x + m.d * mean + dc
    return x[:-1], x[-1]
