"""Fixed-input operating points and observed mode matching."""
from dataclasses import replace
from functools import cache

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import brentq, minimize_scalar

from ._backends.cpu.dynamics import _edges, _realization
from ._backends.cpu.stability import _classify_radius, periodic
from ._state_space import Matrix
from ._transient import _positive
from .results import (
    Classification,
    OperatingPoint,
    OperatingPoints,
    Outcome,
    SolveStatus,
    StabilityStatus,
    TransientState,
    TransientStatus,
)
from .settings import _real_array, _track


def solve_input(loop, voltage, settings):
    voltage = _real_array(voltage, 'input_voltage')
    if voltage.ndim:
        raise ValueError('input_voltage must be one constant level')
    voltage = float(voltage)
    # The AC equations don't depend on constant excitation. In particular, keep
    # the harmonic seeds marked NO_DC_EQUILIBRIUM for the undriven system.
    seeds = replace(settings, stability=False)
    scan = None
    rows = []
    for i, (num, den, delay, system) in enumerate(zip(*loop._circuits, strict=True)):
        modes = _realization(num, den, system)
        if scan is None and modes is not None and (not isinstance(modes, Matrix) or modes.dc_ok):
            grid = _track(np.array([.01, .5, .99]), settings.max_logit_step)
            scan = loop._solve_duties(grid, seeds)
        rows.append(_search(loop, i, modes, delay, voltage, seeds, scan))
    return rows[0] if loop._single else rows


def _search(loop, row, modes, delay, voltage, settings, scan):
    source = loop, row
    if modes is None:
        return OperatingPoints(voltage, [], [], True, source)
    points, rails = [], []
    physical = isinstance(modes, Matrix)
    threshold = -modes.input_d * voltage if physical else voltage
    constrained = None
    n = modes.b.size if physical else modes[0].size
    if physical:
        forcing = modes.input_b * voltage
        left = null_space(modes.a.T) if n else np.empty((0, 0))
        if left.size:
            # Project A mean(x) + B mean(u) + Br r = 0 onto the left nullspace.
            # One independent constraint fixes h. More free states need extra data.
            drive = left.T @ modes.b
            if left.shape[1] != 1 or modes.dc_ok:
                return OperatingPoints(voltage, [], [], True, source)
            mean = -(left.T @ forcing).item() / drive.item()
            if abs(mean) >= 1:
                return OperatingPoints(voltage, [], [], abs(mean) == 1, source)
            constrained = .5 * (1 + mean)
            shift = np.zeros(n)
        else:
            shift = np.linalg.solve(modes.a, -forcing) if n else np.empty(0)
    scale = abs(threshold)
    if constrained is None:
        for u in (-1, 1):
            if physical:
                x = shift - np.linalg.solve(modes.a, modes.b * u) if n else shift
                y = modes.c @ x + modes.d * u
                x = x * modes.scale
            else:
                x = np.full(n, u, dtype=complex)
                y = modes[1].sum().real * u
            scale = max(scale, abs(y))
            if u * (y - threshold) < 0:
                rails.append(TransientState(x, u, threshold, np.empty(0), voltage))
    if not n:
        return OperatingPoints(voltage, [], rails, True, source)

    matrix = np.empty((n - 1, n - 1), dtype=complex)
    unresolved = False
    pending = np.array([delay]) if delay else np.empty(0)
    c = modes.c if physical else modes[1]
    # Refine just this row, not its entire population. Only the AC path
    # supplies the frequency seeds; the original states verify every orbit.
    num, den = loop._circuits[:2]
    ac = type(loop)(num[row], den[row], delay)

    def orbit(h, seed):
        nonlocal unresolved
        issue, hz, result = periodic(modes, h, seed, delay, matrix, settings.waveform_points,
                                     voltage if constrained is not None else None)
        if issue is not None:
            if issue != StabilityStatus.INVALID_WAVEFORM:
                unresolved = True
            return np.nan, None
        if physical:
            x, level = result
            x = x + shift
            level += c @ shift
        else:
            x, _ = _edges(modes[0], h, 1 / hz, delay)
            level = (c @ x).real
        error = level - threshold
        amplitude = max(scale, np.sum(abs(c * x)))
        if physical:
            amplitude = max(amplitude, abs(modes.d), np.sum(abs(c * modes.b)) / hz)
        if not np.isfinite(error) or not np.isfinite(amplitude):
            unresolved = True
            return np.nan, None
        if abs(error) > 1e-10 * amplitude:
            return error, None
        # Remove the last few ulps of threshold error on the section. Otherwise
        # restarting can schedule a spurious second decision at exactly t=0.
        x = x - c.conj() * (error / np.vdot(c, c).real)
        if physical:
            x *= modes.scale
        state = TransientState(x, -1 if delay else 1, threshold, pending.copy(), voltage)
        try:
            eigen = np.linalg.eigvals(matrix)
        except np.linalg.LinAlgError:
            unresolved = True
            return error, None
        radius = float(np.max(abs(eigen), initial=0.))
        status = StabilityStatus(_classify_radius(radius).item())
        return error, OperatingPoint(float(h), float(hz), state, status, eigen, radius, source)

    def add(point):
        if point is None:
            return
        if not any(abs(p.duty - point.duty) < 1e-8 and abs(p.frequency_hz / point.frequency_hz - 1) < 1e-8
                   for p in points):
            points.append(point)

    def check_scan(result, i=0):
        nonlocal unresolved
        if np.any(np.atleast_2d(result.status)[i] == SolveStatus.NOT_CONVERGED):
            unresolved = True
        return [b for b in result.branches if b.loop_index == i]

    if constrained is not None:
        # The direct term converges slowly. Give the local periodic solve a
        # sufficiently close seed without relaxing its mode-jump guard.
        fine = replace(settings, harmonics=max(settings.harmonics, 3000))
        for branch in check_scan(ac._solve_duties(constrained, fine)):
            error, point = orbit(constrained, branch.frequency_hz.item())
            if np.isfinite(error) and point is None:
                unresolved = True
            add(point)
    else:
        for branch in check_scan(scan, row):
            h, f = branch.duties, branch.frequency_hz
            samples = [orbit(x, y) for x, y in zip(h, f, strict=True)]
            for _, point in samples:
                add(point)
            residual = np.array([s[0] for s in samples])

            @cache
            def refine(duty, h=h, f=f, samples=samples):
                nonlocal unresolved
                j = np.searchsorted(h, duty)
                if j < h.size and duty == h[j]:
                    return samples[j]
                estimate = np.interp(duty, h, f)
                roots = check_scan(ac._solve_duties(duty, settings))
                if roots:
                    seed = min((b.frequency_hz.item() for b in roots), key=lambda freq: abs(freq - estimate))
                    if .8 < seed / estimate < 1.25:
                        return orbit(duty, seed)
                unresolved = True
                return np.nan, None

            def intersect(a, b):
                nonlocal unresolved
                try:
                    root = brentq(lambda duty: refine(duty)[0], a, b, xtol=1e-13)
                except (ValueError, RuntimeError):
                    unresolved = True
                else:
                    _, point = refine(root)
                    if point is None:
                        unresolved = True
                    add(point)

            for j in np.flatnonzero(residual[:-1] * residual[1:] < 0):
                if samples[j][1] is None and samples[j+1][1] is None:
                    intersect(h[j], h[j + 1])
            # A turning point can touch the input or hide two crossings in a cell.
            slopes = np.diff(residual)
            for j in np.flatnonzero(slopes[:-1] * slopes[1:] < 0) + 1:
                sign = np.sign(slopes[j])
                turn = minimize_scalar(lambda duty, sign=sign: sign * refine(duty)[0],
                                       bounds=(h[j-1], h[j+1]),
                                       method='bounded', options={'xatol': 1e-12})
                if not turn.success:
                    unresolved = True
                    continue
                error, point = refine(turn.x)
                add(point)
                if residual[j-1] * residual[j+1] > 0 and error * residual[j] < 0:
                    intersect(h[j-1], turn.x)
                    intersect(turn.x, h[j+1])
    points.sort(key=lambda p: p.frequency_hz)
    return OperatingPoints(voltage, points, rails, unresolved, source)


def classify(result, trace, target_frequency_hz, rtol):
    target = _positive(target_frequency_hz, 'target_frequency_hz')
    tol = _positive(rtol, 'rtol')
    if tol >= 1 or result._source != trace._source:
        raise ValueError('require rtol < 1 and a trace from this circuit')
    if trace.status != TransientStatus.OK:
        return Classification(Outcome.UNRESOLVED)
    state = trace.final_state
    system = trace._system
    dr = system.input_d if system is not None else -1.
    if state.threshold != -dr * result.input_voltage or (
            system is not None and system.input_b.any() and state.input_voltage != result.input_voltage):
        raise ValueError('trace must end at the requested input')
    if not state.pending_s.size:
        for rail in result.rails:
            if rail.output == state.output and np.allclose(state.x, rail.x, rtol=tol, atol=1e-10):
                return Classification(Outcome.RAIL)

    # Rising comparator decisions form a common section regardless of phase.
    decisions = trace.comparator_times_s
    last_falling = state.output * (-1)**state.pending_s.size == -1
    rises = decisions[::-1][int(last_falling)::2][:5][::-1]
    if rises.size < 5 or rises[0] < trace._steps[-1, 0]:
        return Classification(Outcome.UNSETTLED)
    events = decisions[np.searchsorted(decisions, rises[0]):]
    periods = np.diff(rises)
    widths = events[1:8:2] - rises[:-1]
    xs = trace._rise_states
    loop, row = result._source
    delay = loop._circuits[2][row]
    age = trace.duration_s - rises[-1]
    if (np.any(np.diff(events) <= delay) or age > periods[-1] * (1 + tol)
            or (not last_falling and age > widths[-1] + tol * periods[-1])
            or (last_falling and abs(events[-1] - rises[-1] - widths[-1]) > tol * periods[-1])):
        return Classification(Outcome.UNSETTLED)
    if (not np.allclose(periods, periods[-1], rtol=tol, atol=0)
            or not np.allclose(widths, widths[-1], rtol=tol, atol=0)
            or not np.allclose(xs, xs[-1], rtol=tol, atol=1e-10)):
        return Classification(Outcome.UNSETTLED)
    if result.points:
        wanted = min(result.points, key=lambda p: abs(p.frequency_hz - target))
        for p in result.points:
            if (np.all(abs(periods * p.frequency_hz - 1) <= tol)
                    and np.all(abs(widths / periods - p.duty) <= tol)
                    and np.allclose(xs, p.state.x, rtol=tol, atol=1e-10)):
                return Classification(Outcome.TARGET if p is wanted else Outcome.COMPETING, p)
    return Classification(Outcome.UNRESOLVED if result.unresolved else Outcome.PERIODIC_OTHER)
