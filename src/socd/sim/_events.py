"""Free-running relay with pure transport delay. Times are in seconds."""

import cmath
import math
from enum import IntEnum

import numpy as np
from numba import njit

from ._modal import _advance

EPS = np.finfo(np.float64).eps


class Status(IntEnum):
    """Completion of a transient, independent of oscillation and numerical diagnostics."""

    OK = 0
    UNRESOLVED = 1
    EVENT_LIMIT = 2


@njit(cache=True)
def _probe(p, c, x, drive, threshold, decision, t):
    # Positive residual means the current comparator decision must change.
    value, tail, dc, slope, curvature = 0.0, 0.0, 0.0, 0.0, 0.0
    factor = 0j
    for i in range(p.size):
        u = drive if p[i].real else 0.0
        z = x[i] - u
        if t:
            if i and p[i].imag and p[i] == p[i - 1].conjugate():
                factor = factor.conjugate()
            else:
                scale = math.exp(p[i].real * t) if p[i].real else 1.0
                angle = p[i].imag * t
                factor = complex(scale * math.cos(angle), scale * math.sin(angle)) if angle else scale + 0j
            z *= factor
        value += (c[i] * (x[i] if t == 0 else u + z)).real
        dc += (c[i] * u).real
        tail += (c[i] * z).real
        velocity = c[i] * z * p[i]
        slope += velocity.real
        curvature += abs(velocity * p[i])
    # Near a rail, forming drive + z first can round an asymptote into a crossing.
    residual = (dc - threshold) + tail if abs(tail) < 0.5 * abs(dc) else value - threshold
    return decision * residual, decision * slope, curvature


@njit(cache=True)
def _departure(p, c, x, drive, decision, limit, terms):
    # At rest the first nonzero derivative may be higher than first order.
    for i in range(p.size):
        u = drive if p[i].real else 0.0
        terms[i] = c[i] * (x[i] - u) * decision
    for _ in range(2 * p.size):
        derivative = scale = bound = 0.0
        for i in range(p.size):
            terms[i] *= p[i]
            derivative += terms[i].real
            scale += abs(terms[i])
            bound += abs(terms[i] * p[i])
        if scale == 0:
            return limit
        if abs(derivative) > 64 * EPS * scale:
            if derivative > 0:
                return 0.0
            return min(limit, -0.9 * derivative / bound)
    return np.nan


@njit(cache=True)
def _magnitude(c, x):
    total = 0.0
    for i in range(x.size):
        total += abs(c[i] * x[i])
    return total


@njit(cache=True)
def _refine(p, c, x, drive, threshold, decision, lo, hi, tol, f_lo, slope_lo, f, slope):
    t = hi
    if f > 0 and slope > 0:
        # The residual is monotone here. Interpolate its inverse with a cubic through both ends.
        h = f - f_lo
        u = -f_lo / h
        guess = lo + (hi - lo) * u * u * (3 - 2 * u)
        guess += h * u * (1 - u) * ((1 - u) / slope_lo - u / slope)
        if lo < guess < hi:
            t = guess
            f, slope, _ = _probe(p, c, x, drive, threshold, decision, t)
    for _ in range(80):
        if not math.isfinite(f) or not slope > 0:
            return np.nan
        if f == 0:
            return t
        if f > 0:
            hi = t
        else:
            lo = t
        candidate = t - f / slope
        if lo <= candidate <= hi and abs(candidate - t) <= tol:
            return candidate
        if hi - lo <= tol:
            return (lo + hi) / 2
        t = candidate if lo < candidate < hi else (lo + hi) / 2
        f, slope, _ = _probe(p, c, x, drive, threshold, decision, t)
    return np.nan


@njit(cache=True)
def _first(p, c, x, drive, threshold, decision, limit, tol, on_edge, max_windows, scratch):
    """First reversal, +inf for none, NaN for an inconclusive search."""
    t = 0.0
    if p.size == 1:
        # One real mode is monotone; distinguish a finite hit from an asymptote.
        f = decision * ((c[0] * x[0]).real - threshold)
        if not math.isfinite(f):
            return np.nan
        if on_edge or abs(f) <= 16 * EPS * abs(threshold):
            f = 0.0
        if f > 0:
            return 0.0
        target = decision * ((drive * c[0]).real - threshold)
        if target <= 0:
            return np.inf
        dt = -math.log1p(-f / target) / p[0].real
        return dt if dt <= limit else np.inf
    f, slope, bound = _probe(p, c, x, drive, threshold, decision, t)
    if not math.isfinite(f + slope + bound):
        return np.nan
    magnitude = _magnitude(c, x)
    if on_edge or abs(f) <= 16 * EPS * magnitude:
        t = _departure(p, c, x, drive, decision, limit, scratch)
        if not t > 0:
            return t
        if t >= limit:
            return np.inf
        f, slope, bound = _probe(p, c, x, drive, threshold, decision, t)
    elif f > 0:
        return 0.0

    scale = abs(threshold) + magnitude
    for i in range(p.size):
        if p[i].real:
            scale += abs(c[i])
    noise = 32 * EPS * scale
    for _ in range(max_windows):
        if not math.isfinite(f + slope + bound) or f > 0:
            return np.nan
        # Stable poles make bound an upper bound on |F''| everywhere to the right.
        # Step as far as Taylor excludes a crossing or proves F strictly monotone.
        width = limit - t
        if f + width * (slope + 0.5 * bound * width) >= -noise and abs(slope) <= bound * width:
            reach = abs(slope) / bound
            gap = -(f + noise)
            if gap > 0:
                root = math.sqrt(slope * slope + 2 * bound * gap)
                reach = max(reach, 2 * gap / (slope + root) if slope > 0 else (root - slope) / bound)
            width = min(width, 0.999 * reach)
            if width <= tol:
                return np.nan
        while f + width * (slope + 0.5 * bound * width) >= -noise and abs(slope) <= bound * width:
            width *= 0.5
            if width <= tol:
                return np.nan
        end = min(limit, t + width)
        if end <= t:
            return np.nan
        right, derivative, curvature = _probe(p, c, x, drive, threshold, decision, end)
        # Don't turn roundoff at a tangency into a pair of switching events.
        if not math.isfinite(right) or (abs(right) <= noise and derivative**2 <= 2 * curvature * noise):
            return np.nan
        if right >= 0:
            if slope <= bound * width:
                return np.nan
            return _refine(p, c, x, drive, threshold, decision, t, end, tol, f, slope, right, derivative)
        if end == limit:
            return np.inf
        t, f, slope, bound = end, right, derivative, curvature
    return np.nan


@njit(cache=True)
def _value(coeff, t):
    value = coeff[-1]
    for k in range(coeff.size - 2, -1, -1):
        value = value * t + coeff[k]
    return value


@njit(cache=True)
def _window(terms, aug, x, drive, voltage, remaining, norm, offsets, columns):
    # Bound the omitted exponential tail by 2*z**n/(n+1)! times the
    # first increment's norm. Short delay intervals rarely need degree 32.
    dt = min(remaining, 4 / norm) if norm else remaining
    z = dt * norm
    degree = (
        12
        if z <= 0.25
        else 16
        if z <= 0.7
        else 20
        if z <= 1.35
        else 24
        if z <= 2.19
        else 28
        if z <= 3.14
        else 32
    )
    terms = terms[: max(degree, x.size) + 1]
    for i in range(x.size):
        terms[0, i] = x[i]
    for k in range(1, terms.shape[0]):
        for i in range(x.size):
            v = (aug[i, -2] * drive + aug[i, -1] * voltage) if k == 1 else 0.0
            for entry in range(offsets[i], offsets[i + 1]):
                j = columns[entry]
                v += aug[i, j] * terms[k - 1, j]
            terms[k, i] = v * (dt / k)
    return dt, terms


@njit(cache=True)
def _state(terms, fraction, x):
    for i in range(x.size):
        x[i] = _value(terms[:, i], fraction)


@njit(cache=True)
def _matrix_advance(terms, fraction, x, tangent, aug, dt, workspace):
    _state(terms, fraction, x)
    # Same accepted Taylor window, homogeneous dynamics for the timing perturbation.
    norm, offsets, columns, scratch, _ = workspace
    _, variation = _window(scratch, aug, tangent, 0.0, 0.0, dt, norm, offsets, columns)
    _state(variation, fraction, tangent)


@njit(cache=True)
def matrix_segment(
    aug, c, x, drive, voltage, threshold, decision, limit, tol, on_edge, workspace, max_windows, tangent
):
    """First crossing in the real matrix exponential, including growing modes."""
    if not x.size:
        return 0.0 if decision * threshold < 0 else np.inf
    if x.size == 1:
        # Scalar trajectories are monotone. Solve in closed form, including
        # the integrator limit and asymptotic approach to a rail.
        a = aug[0, 0]
        velocity = a * x[0] + aug[0, 1] * drive + aug[0, 2] * voltage
        slope = decision * c[0] * velocity
        f = decision * (c[0] * x[0] - threshold)
        if on_edge or abs(f) <= 32 * EPS * abs(threshold):
            f = 0.0
        dt = 0.0 if f > 0 else np.inf
        if slope > 0 and f <= 0:
            dt = -f / slope
            if a:
                dt = math.log1p(a * dt) / a if a * dt > -1 else np.inf
            if dt > limit:
                dt = np.inf
        span = min(dt, limit)
        tangent[0] *= math.exp(a * span)
        if velocity:
            x[0] += velocity * (math.expm1(a * span) / a if a else span)
        if not math.isfinite(x[0]):
            return np.nan
        return dt
    norm, offsets, columns, workspace_terms, workspace_f = workspace
    eps = 64 * EPS
    t = 0.0
    for _ in range(max_windows):
        dt, terms = _window(workspace_terms, aug, x, drive, voltage, limit - t, norm, offsets, columns)
        f = workspace_f[: len(terms)]
        if not dt > 0:
            return np.nan
        for k in range(f.size):
            value = 0.0
            for j in range(x.size):
                value += c[j] * terms[k, j]
            if not math.isfinite(value):
                return np.nan
            f[k] = decision * value
        f[0] -= decision * threshold
        noise = eps * (abs(threshold) + _magnitude(c, x))
        if on_edge or (t == 0 and abs(f[0]) <= noise):
            f[0] = 0.0
            on_edge = False
        if not math.isfinite(f[0]):
            return np.nan
        if f[0] > 0:
            return 0.0 if t == 0 else np.nan
        # At a threshold use the first nonzero derivative. Factoring out
        # t**k preserves the sign everywhere to the right of the initial edge.
        k = 0
        if f[0] == 0:
            k = 1
            while k < f.size and abs(f[k]) <= eps * _magnitude(c, terms[k]):
                k += 1
            if k == f.size:
                if x.size >= k:
                    return np.nan
                k = 0
            elif f[k] > 0:
                return 0.0 if t == 0 else np.nan
            else:
                noise = eps * _magnitude(c, terms[k])
        coeff = f[k:]
        # Bound the derivative variation over [0,w] by the absolute
        # higher terms. Exclude, or prove monotonicity before bisecting.
        w = 1.0
        while coeff.size > 1:
            tail = 0.0
            for j in range(coeff.size - 1, 1, -1):
                tail = (tail + j * abs(coeff[j])) * w
            if coeff[0] + w * (coeff[1] + tail) < -noise or abs(coeff[1]) > tail or not tail:
                break
            w *= 0.5
            if w * dt <= tol:
                return np.nan
        right = _value(coeff, w)
        if abs(right) <= noise and coeff.size > 2:
            slope = 0.0
            curvature = 0.0
            for j in range(coeff.size - 1, 0, -1):
                slope = slope * w + j * coeff[j]
                if j > 1:
                    curvature = curvature * w + j * (j - 1) * abs(coeff[j])
            if curvature and slope * slope <= 2 * curvature * noise:
                return np.nan
        if right >= 0 and coeff[0] < 0:
            # |coeff[1]| - tail bounds the slope from below on this bracket.
            # Newton is optional: fall back to bisection if a step leaves it.
            lo, hi, mid = 0.0, w, w
            for iteration in range(80):
                value = coeff[-1]
                slope = 0.0
                for j in range(coeff.size - 2, -1, -1):
                    slope = slope * mid + value
                    value = value * mid + coeff[j]
                if value == 0 or abs(value) * dt <= tol * (coeff[1] - tail):
                    if slope > 0:
                        mid = min(hi, max(lo, mid - value / slope))
                    _matrix_advance(terms, mid, x, tangent, aug, dt, workspace)
                    return t + dt * mid
                if value > 0:
                    hi = mid
                else:
                    lo = mid
                step = mid - value / slope if iteration < 10 and slope > 0 else lo
                mid = step if lo < step < hi else (lo + hi) / 2
                if (hi - lo) * dt <= tol or mid == lo or mid == hi:
                    left = _value(coeff, lo)
                    end = _value(coeff, hi)
                    if end > left:
                        mid = lo - left * (hi - lo) / (end - left)
                    _matrix_advance(terms, mid, x, tangent, aug, dt, workspace)
                    return t + dt * mid
            return np.nan
        _matrix_advance(terms, w, x, tangent, aug, dt, workspace)
        for j in range(x.size):
            if not math.isfinite(x[j]):
                return np.nan
        if t + dt * w <= t:
            return np.nan
        t += dt * w
        if t >= limit:
            return np.inf
    return np.nan


@njit(cache=True)
def _workspace(aug):
    a = aug[:-2, :-2]
    n = len(a)
    norm = np.max(np.sum(np.abs(a), axis=1)) if n else 0.0
    offsets = np.zeros(n + 1, np.int64)
    offsets[1:] = np.cumsum(np.sum(a != 0, axis=1))
    size = max(33, n + 1)
    return norm, offsets, np.nonzero(a)[1], np.empty((size, n)), np.empty(size)


@njit(cache=True)
def _feedback(c, x):
    value = 0.0
    for i in range(x.size):
        value += (c[i] * x[i]).real
    return value


@njit(cache=True)
def _crossing(p, c, x, drive, voltage, threshold, decision):
    residual, slope, scale = -threshold, 0.0, abs(threshold)
    for j in range(x.size):
        residual += (c[j] * x[j]).real
        if p.ndim == 1:
            level = drive if p[j].real else 0.0
            z = x[j] - level
            slope += (c[j] * p[j] * z).real
            scale += (abs(c[j].real) + abs(c[j].imag)) * (abs(z.real) + abs(z.imag) + abs(level))
        else:
            v = p[j, -2] * drive + p[j, -1] * voltage
            for k in range(x.size):
                v += p[j, k] * x[k]
            slope += c[j] * v
            scale += abs(c[j] * x[j])
    if not decision * slope > 0 or not math.isfinite(slope) or not math.isfinite(abs(residual) + scale):
        return np.inf, 0.0
    return (abs(residual) + 32 * EPS * scale) / abs(slope), slope


@njit(cache=True)
def evolve(
    p,
    c,
    direct,
    delay,
    x,
    drive,
    pending,
    steps,
    duration,
    tol,
    max_windows,
    on_edge,
    decisions,
    shifts,
    following,
    workspace,
):
    """Mutates x and decisions. Sensitivity is diagnostic, never fed back into event timing."""
    tangent = np.zeros_like(x)
    noise = 123456789
    worst = peak = 0.0
    # The pending prefix followed by decisions + delay is already a FIFO.
    head, count, step, t = 0, 0, 0, 0.0
    decision = -drive if pending.size % 2 else drive
    status = Status.OK
    while t < duration:
        bridge = np.inf
        if head < pending.size:
            bridge = pending[head]
        elif head - pending.size < count:
            bridge = decisions[head - pending.size] + delay
        change = steps[step + 1, 0] if step + 1 < len(steps) else np.inf
        deadline = min(bridge, change, duration)
        threshold = steps[step, 1] - direct * drive
        span = deadline - t
        if p.ndim == 1:
            dt = _first(p, c, x, drive, threshold, decision, span, tol, on_edge, max_windows, following)
            for j in range(x.size):
                u = drive if p[j].real else 0.0
                if dt > 0:
                    if p[j].imag:
                        factor = cmath.exp(p[j] * min(dt, span))
                    else:
                        factor = complex(math.exp(p[j].real * min(dt, span)))
                    following[j] = u + (x[j] - u) * factor
                    tangent[j] *= factor
                else:
                    following[j] = x[j]
        else:
            for j in range(x.size):
                following[j] = x[j]
            dt = matrix_segment(
                p,
                c,
                following,
                drive,
                steps[step, 2],
                threshold,
                decision,
                span,
                tol,
                on_edge,
                workspace,
                max_windows,
                tangent,
            )
        if math.isnan(dt):
            status = Status.UNRESOLVED
            break
        at = deadline if dt >= span else min(deadline, t + dt)
        crossing = math.isfinite(dt)
        jump = at == bridge and direct != 0
        if at == change or jump:
            # Evaluate coincident input and bridge jumps at their joint right limit.
            level = -drive if jump else drive
            value = _feedback(c, following) + direct * level
            crossing = decision * (value - steps[step + int(at == change), 1]) > 0
        if crossing:
            if count >= decisions.size:
                status = Status.EVENT_LIMIT
                break
            last = decisions[count - 1] + delay if count else (pending[-1] if pending.size else -np.inf)
            if (
                (count and at <= decisions[count - 1])
                or (delay > 0 and at + delay <= at)
                or at + delay <= last
            ):
                status = Status.UNRESOLVED
                break
            # Fixed input jumps have no timing error. A feedthrough edge inherits its parent's.
            shift = 0.0
            if at != change:
                if jump:
                    if head >= pending.size:
                        shift = shifts[head - pending.size]
                elif at == 0:
                    shift = 1.0
                else:
                    error, slope = _crossing(p, c, following, drive, steps[step, 2], threshold, decision)
                    worst = max(worst, error)
                    # A reproducible signed unit perturbation at each smooth decision.
                    noise ^= (noise << 13) & 0xFFFFFFFF
                    noise ^= noise >> 17
                    noise ^= (noise << 5) & 0xFFFFFFFF
                    shift = (1.0 if noise & 1 else -1.0) - _feedback(c, tangent) / slope if slope else np.inf
            shifts[count] = shift
            peak = max(peak, abs(shift)) if math.isfinite(shift) else np.inf
        t = at
        for j in range(x.size):
            x[j] = following[j]
        if t == change:
            step += 1
        on_edge = crossing and t != change and dt > 0 and not jump
        if crossing:
            decisions[count] = t
            count += 1
            decision = -decision
        if bridge == t or (crossing and delay == 0):
            # At a delayed edge add (f_before - f_after) times its decision's shift.
            if head >= pending.size:
                change_time = 2 * drive * shifts[head - pending.size]
                for j in range(x.size):
                    if p.ndim == 1:
                        if p[j].real:
                            tangent[j] -= p[j] * change_time
                    else:
                        tangent[j] += p[j, -2] * change_time
            drive = -drive
            head += 1
            if direct:
                on_edge = False
                if delay == 0 and decision * (_feedback(c, x) + direct * drive - steps[step, 1]) > 0:
                    status = Status.UNRESOLVED
                    break
    return status, t, drive, step, count, head, worst, peak, on_edge


@njit(cache=True)
def sample_feedback(p, c, x, drive, switches, times):
    values = np.empty(times.size)
    j, start = 0, 0.0
    for i, t in enumerate(times):
        while j < switches.size and switches[j] <= t:
            x = _advance(p, x, drive, switches[j] - start)
            start = switches[j]
            drive = -drive
            j += 1
        values[i] = np.sum(c * _advance(p, x, drive, t - start)).real
    return values


@njit(cache=True, nogil=True)
def sample_matrix(aug, c, d, measurement, x, drive, switches, steps, times):
    """Replay the same bounded exponential expansion, splitting at each input or bridge edge."""
    norm, offsets, columns, workspace, _ = _workspace(aug)
    feedback, output = np.empty(times.size), np.empty(times.size)
    j, k, t = 0, 0, 0.0
    for i, end in enumerate(times):
        while True:
            switch = switches[j] if j < switches.size else np.inf
            change = steps[k + 1, 0] if k + 1 < len(steps) else np.inf
            at = min(switch, change, end)
            while t < at:
                dt, terms = _window(workspace, aug, x, drive, steps[k, 2], at - t, norm, offsets, columns)
                if t + dt <= t:
                    raise ArithmeticError("cannot advance sample time")
                _state(terms, 1.0, x)
                t = at if dt == at - t else t + dt
            if at == switch:
                drive = -drive
                j += 1
            if at == change:
                k += 1
            if at == end:
                break
        feedback[i] = np.sum(c * x) + d * drive
        if measurement is not None:
            output[i] = np.sum(measurement[:-2] * x) + measurement[-2] * drive + measurement[-1] * steps[k, 2]
    return feedback, output
