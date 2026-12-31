"""Free-running relay with pure transport delay. Times are in seconds."""

import numpy as np
from numba import njit

from ...results import TransientStatus
from .dynamics import _advance


@njit(cache=True)
def _probe(p, c, x, drive, threshold, decision, t):
    # Positive residual means the current comparator decision must change.
    value, tail, dc, slope, curvature = 0., 0., 0., 0., 0.
    for i in range(p.size):
        u = drive[i]
        z = (x[i] - u) * np.exp(p[i] * t)
        value += (c[i] * (x[i] if t == 0 else u + z)).real
        dc += (c[i] * u).real
        tail += (c[i] * z).real
        velocity = c[i] * z * p[i]
        slope += velocity.real
        curvature += abs(velocity * p[i])
    # Near a rail, forming drive + z first can round an asymptote into a crossing.
    residual = (dc - threshold) + tail if abs(tail) < .5 * abs(dc) else value - threshold
    return decision * residual, decision * slope, curvature


@njit(cache=True)
def _departure(p, c, x, drive, decision, limit):
    # At rest, the first nonzero derivative can be higher than first order.
    terms = c * (x - drive) * decision
    for _ in range(2*p.size):
        terms *= p
        derivative = np.sum(terms).real
        scale = np.sum(np.abs(terms))
        if scale == 0:
            return limit
        if abs(derivative) > 64 * np.finfo(np.float64).eps * scale:
            if derivative > 0:
                return 0.
            # The next derivative bounds how long this one keeps its sign.
            return min(limit, -0.5 * derivative / np.sum(np.abs(terms * p)))
    return np.nan


@njit(cache=True)
def _refine(p, c, x, drive, threshold, decision, lo, hi, tol):
    t = hi
    for _ in range(80):
        f, slope, _ = _probe(p, c, x, drive, threshold, decision, t)
        if not np.isfinite(f) or not slope > 0:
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
    return np.nan


@njit(cache=True)
def _first(p, c, x, drive, threshold, decision, limit, tol, on_edge):
    """First reversal, +inf for none, NaN for an inconclusive search."""
    t = 0.
    f, slope, bound = _probe(p, c, x, drive, threshold, decision, t)
    if not np.isfinite(f + slope + bound):
        return np.nan
    if p.size == 1 and (drive[0] * c[0]).real == threshold and f <= 0:
        return np.inf  # Monotone approach to the threshold, never a crossing.
    if on_edge or abs(f) <= 16 * np.finfo(np.float64).eps * np.sum(np.abs(c * x)):
        t = _departure(p, c, x, drive, decision, limit)
        if not t > 0:
            return t
        if t >= limit:
            return np.inf
        f, slope, bound = _probe(p, c, x, drive, threshold, decision, t)
    elif f > 0:
        return 0.

    noise = 32 * np.finfo(np.float64).eps * (abs(threshold) + np.sum(np.abs(c) * (np.abs(drive) + np.abs(x))))
    for _ in range(8192):
        if not np.isfinite(f + slope + bound) or f > 0:
            return np.nan
        # Stable poles make bound an upper bound on |F''| everywhere to the right.
        # Shrink until Taylor excludes a crossing or F is strictly monotone.
        width = limit - t
        while f + width * (slope + .5 * bound * width) >= -noise and abs(slope) <= bound * width:
            width *= .5
            if width <= tol:
                return np.nan
        end = min(limit, t + width)
        if end <= t:
            return np.nan
        right, derivative, curvature = _probe(p, c, x, drive, threshold, decision, end)
        # Don't turn roundoff at a tangency into a pair of switching events.
        if not np.isfinite(right) or (abs(right) <= noise and derivative**2 <= 2 * curvature * noise):
            return np.nan
        if right >= 0:
            if slope <= bound * width:
                return np.nan
            return _refine(p, c, x, drive, threshold, decision, t, end, tol)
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
    degree = 12 if z <= .25 else 16 if z <= .7 else 20 if z <= 1.35 else 24 if z <= 2.19 else 28 if z <= 3.14 else 32
    terms = terms[:max(degree, x.size) + 1]
    terms[0] = x
    for k in range(1, terms.shape[0]):
        for i in range(x.size):
            v = (aug[i, -2] * drive + aug[i, -1] * voltage) if k == 1 else 0.
            for entry in range(offsets[i], offsets[i+1]):
                j = columns[entry]
                v += aug[i, j] * terms[k - 1, j]
            terms[k, i] = v * (dt / k)
    return dt, terms


@njit(cache=True)
def _state(terms, fraction):
    x = np.empty(terms.shape[1])
    for i in range(x.size):
        x[i] = _value(terms[:, i], fraction)
    return x


@njit(cache=True)
def matrix_segment(aug, c, x, drive, voltage, threshold, decision, limit, tol, on_edge, workspace):
    """First crossing in the real matrix exponential, including growing modes."""
    if not x.size:
        return (0. if decision * threshold < 0 else np.inf), x
    if x.size == 1:
        # Scalar trajectories are monotone. Solve in closed form, including
        # the integrator limit and asymptotic approach to a rail.
        a = aug[0, 0]
        velocity = a * x[0] + aug[0, 1] * drive + aug[0, 2] * voltage
        slope = decision * c[0] * velocity
        f = decision * (c[0] * x[0] - threshold)
        if on_edge or abs(f) <= 32 * np.finfo(np.float64).eps * abs(threshold):
            f = 0.
        dt = 0. if f > 0 else np.inf
        if slope > 0 and f <= 0:
            dt = -f / slope
            if a:
                dt = np.log1p(a * dt) / a if a * dt > -1 else np.inf
            if dt > limit:
                dt = np.inf
        span = min(dt, limit)
        y = x.copy()
        if velocity:
            y[0] += velocity * (np.expm1(a * span) / a if a else span)
        if not np.isfinite(y[0]):
            return np.nan, x
        return dt, y
    norm, offsets, columns, workspace_terms, workspace_f = workspace
    eps = 64 * np.finfo(np.float64).eps
    t = 0.
    for _ in range(8192):
        dt, terms = _window(workspace_terms, aug, x, drive, voltage, limit - t, norm, offsets, columns)
        f = workspace_f[:len(terms)]
        if not dt > 0:
            return np.nan, x
        for k in range(f.size):
            value = 0.
            for j in range(x.size):
                value += c[j] * terms[k, j]
            if not np.isfinite(value):
                return np.nan, x
            f[k] = decision * value
        f[0] -= decision * threshold
        noise = eps * (abs(threshold) + np.sum(np.abs(c * x)))
        if on_edge or (t == 0 and abs(f[0]) <= noise):
            f[0] = 0.
            on_edge = False
        if not np.isfinite(f[0]):
            return np.nan, x
        if f[0] > 0:
            return (0. if t == 0 else np.nan), x
        # At a threshold use the first nonzero derivative. Factoring out
        # t**k preserves the sign everywhere to the right of the initial edge.
        k = 0
        if f[0] == 0:
            k = 1
            while k < f.size and abs(f[k]) <= eps * np.sum(np.abs(c * terms[k])):
                k += 1
            if k == f.size:
                if x.size >= k:
                    return np.nan, x
                k = 0
            elif f[k] > 0:
                return (0. if t == 0 else np.nan), x
            else:
                noise = eps * np.sum(np.abs(c * terms[k]))
        coeff = f[k:]
        # Bound the derivative variation over [0,w] by the absolute
        # higher terms. Exclude, or prove monotonicity before bisecting.
        w = 1.
        while coeff.size > 1:
            tail = 0.
            for j in range(coeff.size - 1, 1, -1):
                tail = (tail + j * abs(coeff[j])) * w
            if coeff[0] + w * (coeff[1] + tail) < -noise or abs(coeff[1]) > tail or not tail:
                break
            w *= .5
            if w * dt <= tol:
                return np.nan, x
        right = _value(coeff, w)
        if abs(right) <= noise and coeff.size > 2:
            slope = 0.
            curvature = 0.
            for j in range(coeff.size - 1, 0, -1):
                slope = slope * w + j * coeff[j]
                if j > 1:
                    curvature = curvature * w + j * (j - 1) * abs(coeff[j])
            if curvature and slope * slope <= 2 * curvature * noise:
                return np.nan, x
        if right >= 0 and coeff[0] < 0:
            # |coeff[1]| - tail bounds the slope from below on this bracket.
            # Newton is optional: fall back to bisection if a step leaves it.
            lo, hi, mid = 0., w, w
            for iteration in range(80):
                value = coeff[-1]
                slope = 0.
                for j in range(coeff.size - 2, -1, -1):
                    slope = slope * mid + value
                    value = value * mid + coeff[j]
                if value == 0 or abs(value)*dt <= tol*(coeff[1]-tail):
                    if slope > 0:
                        mid = min(hi, max(lo, mid - value/slope))
                    return t + dt * mid, _state(terms, mid)
                if value > 0:
                    hi = mid
                else:
                    lo = mid
                step = mid - value/slope if iteration < 10 and slope > 0 else lo
                mid = step if lo < step < hi else (lo + hi) / 2
                if (hi - lo) * dt <= tol or mid == lo or mid == hi:
                    left = _value(coeff, lo)
                    end = _value(coeff, hi)
                    if end > left:
                        mid = lo - left * (hi - lo) / (end - left)
                    return t + dt * mid, _state(terms, mid)
            return np.nan, x
        x = _state(terms, w)
        if not np.isfinite(x).all() or t + dt*w <= t:
            return np.nan, x
        t += dt*w
        if t >= limit:
            return np.inf, x
    return np.nan, x


@njit(cache=True)
def matches_target(events, rises, last, delay, target):
    """Four complete cycles ending at a rising comparator decision."""
    hz, duty, reference, scale, rtol = target
    period = events[-1] - events[-3]
    width = events[-2] - events[-3]
    for j in range(-9, -1, 2):
        dt = events[j+2] - events[j]
        high = events[j+1] - events[j]
        if (min(high, dt-high) <= delay or abs(dt*hz - 1) > rtol or abs(high/dt - duty) > rtol
                or abs(dt-period) > rtol*period or abs(high-width) > rtol*width):
            return False
    for i in range(len(rises)):
        for k in range(reference.size):
            x = rises[i, k] * scale[k]
            recent = rises[last, k] * scale[k]
            if not (abs(x - reference[k]) <= 1e-10 + rtol*abs(reference[k])
                    and abs(x - recent) <= 1e-10 + rtol*abs(recent)):
                return False
    return True


@njit(cache=True, nogil=True)
def run(p, c, direct, delay, x, drive, pending, steps, duration, tol, max_events, target=None,
        equilibrium=None, on_edge=False):
    # Specialize on array rank; a dispatcher argument leaves process-local keys in Numba's disk cache.
    if p.ndim == 2:
        # Only the nonzero state couplings recur in every Taylor coefficient.
        a = p[:-2, :-2]
        norm = np.max(np.sum(np.abs(a), axis=1)) if x.size else 0.
        offsets = np.zeros(x.size + 1, np.int64)
        offsets[1:] = np.cumsum(np.sum(a != 0, axis=1))
        workspace = norm, offsets, np.nonzero(a)[1], np.empty((33, x.size)), np.empty(33)
    # Constant transport delay preserves FIFO order, even for sub-delay pulses.
    switches = [t for t in pending]
    head = 0
    decision = -drive if len(switches) % 2 else drive
    decisions = []
    # Keep five recent section states, not a full state history.
    rises = np.empty((5, x.size), dtype=x.dtype)
    count, events = 0, 0
    confirmed = np.nan
    t, step = 0., 0
    status = TransientStatus.OK
    while t < duration:
        bridge = switches[head] if head < len(switches) else np.inf
        change = steps[step + 1, 0] if step + 1 < len(steps) else np.inf
        deadline = min(bridge, change, duration)
        threshold = steps[step, 1] - direct * drive
        span = deadline - t
        if p.ndim == 1:
            # Tone measurements may include states driven only by the reference.
            u = drive * (np.ones_like(p) if equilibrium is None else equilibrium)
            dt = _first(p, c, x, u, threshold, decision, span, tol, on_edge)
            following = u + (x - u) * np.exp(p * min(dt, span)) if dt > 0 else x
        else:
            dt, following = matrix_segment(p, c, x, drive, steps[step, 2], threshold,
                                           decision, span, tol, on_edge, workspace)
        if np.isnan(dt):
            status = TransientStatus.UNRESOLVED
            break
        at = deadline if dt >= span else min(deadline, t + dt)
        crossing = np.isfinite(dt)
        jump = at == bridge and direct != 0
        if at == change or jump:
            # Process coincident input and bridge jumps together, at their right limit.
            level = -drive if jump else drive
            value = np.sum(c * following).real + direct * level
            crossing = decision * (value - steps[step + int(at == change), 1]) > 0
        if crossing:
            if events >= max_events:
                status = TransientStatus.EVENT_LIMIT
                break
            if ((len(decisions) and at <= decisions[-1]) or (delay > 0 and at + delay <= at)
                    or (head < len(switches) and at + delay <= switches[-1])):
                status = TransientStatus.UNRESOLVED
                break
        t, x = at, following
        if t == change:
            step += 1
        on_edge = crossing and t != change and dt > 0 and not jump
        if crossing:
            decisions.append(t)
            events += 1
            decision = -decision
            if decision == 1:
                rises[count % len(rises)] = x
                count += 1
            switches.append(t + delay)
        if head < len(switches) and switches[head] == t:
            drive = -drive
            head += 1
            if direct:
                on_edge = False
                if delay == 0 and decision * (np.sum(c * x).real + direct * drive - steps[step, 1]) > 0:
                    status = TransientStatus.UNRESOLVED
                    break
        if target is not None and crossing:
            # Keep only the matching window and outstanding transport delay.
            if (decision == 1 and len(decisions) >= 9 and decisions[-9] >= steps[-1, 0]
                    and matches_target(decisions, rises, (count - 1) % 5, delay, target)):
                confirmed = t - steps[-1, 0]
                break
            if len(decisions) >= 32:
                del decisions[:-9]
            if head >= 32:
                del switches[:head]
                head = 0
    recent = np.arange(max(0, count - len(rises)), count) % len(rises)
    return status, t, x, drive, step, np.asarray(decisions), np.asarray(switches), head, rises[recent], confirmed


@njit(cache=True)
def sample_feedback(p, c, x, drive, switches, times):
    values = np.empty(times.size)
    j, start = 0, 0.
    for i, t in enumerate(times):
        while j < switches.size and switches[j] <= t:
            x = _advance(p, x, drive, switches[j] - start)
            start = switches[j]
            drive = -drive
            j += 1
        values[i] = np.sum(c * _advance(p, x, drive, t - start)).real
    return values
