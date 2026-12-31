"""Closed-form delayed square-wave response for well separated, stable poles."""

import numpy as np
from numba import njit


@njit(cache=True)
def _advance(p, state, drive, dt):
    result = np.empty_like(state)
    for i in range(p.size):
        result[i] = drive + (state[i] - drive) * np.exp(p[i] * dt)
    return result


@njit(cache=True, error_model="numpy")
def _edges(p, duty, period, delay):
    high, low = duty * period, (1 - duty) * period
    denominator = np.expm1(p * period)
    rise = 2 * np.exp(p * (low - delay)) * np.expm1(p * high) / denominator - 1
    fall = 1 - 2 * np.exp(p * (high - delay)) * np.expm1(p * low) / denominator
    return rise, fall


@njit(cache=True)
def edge_error(p, c, direct, delay, duty, frequency):
    # Algebraically identical to c @ (fall - rise); avoid allocating two state vectors.
    period = 1 / frequency
    high, low = duty * period, (1 - duty) * period
    error = 2 * direct
    for i in range(p.size):
        if p[i] == 0:
            # Integrator residue (unit-DC normalization is undefined at zero).
            error += 2 * c[i].real * (duty * low - delay)
            continue
        # Factor small differences at high frequency. For growing modes divide
        # numerator and denominator by exp(p*T) to avoid overflow on the grid.
        growing = p[i].real > 0
        q = -p[i] if growing else p[i]
        a = np.expm1(q * (high - delay))
        b = np.expm1(q * (low - delay))
        d = np.expm1(q * delay)
        if growing:
            numerator = d * d - a * b * (1 + d) ** 2
        else:
            numerator = a * b - (1 + a) * (1 + b) * d * d
        denominator = -np.expm1(q * period)
        error += 2 * (c[i] * numerator / denominator).real
    return error


@njit(cache=True)
def scan(p, c, direct, delay, duty, grid):
    return np.array([edge_error(p, c, direct, delay, duty, f) for f in grid])


@njit(cache=True)
def orbit(modes, duty, period, delay, points, stability):
    p, c, basis = modes
    rise, fall = _edges(p, duty, period, delay)
    # Differentiate the periodic fixed point with respect to high and low widths.
    h, l = np.exp(p * (duty * period)), np.exp(p * ((1 - duty) * period))
    vf = c * p * (fall - 1) / (-np.expm1(p * period))
    vr = c * p * (rise + 1) / (-np.expm1(p * period))
    rh, rl = np.sum(l * vf).real, np.sum(vr).real
    eh, el = np.sum(vf).real - rh, np.sum(h * vr).real - rl
    slope = duty * eh + (1 - duty) * el
    # Along equal-edge solutions: dH/dh = T*el/slope, dL/dh = -T*eh/slope.
    derivative = period * (rh * el - rl * eh) / slope - 2 * np.sum(c).real if slope else np.nan
    size = basis.shape[1] if stability else 0
    matrix = np.empty((size, size), np.complex128)
    c_norm = np.sqrt(np.sum(np.abs(c) ** 2))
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
                    return None
                if u * v >= 0:
                    return None

        velocity = p * (end - u)
        slope = np.sum(c * velocity).real
        if not np.isfinite(slope) or abs(slope) <= 1e-10 * c_norm * np.sqrt(np.sum(np.abs(velocity) ** 2)):
            return None
        if u * slope < 0:
            return None
        if not stability:
            continue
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

    dc = np.sum(c * (rise - (2 * duty - 1))).real
    return dc, derivative, matrix
