"""Fixed-input operating points and observed mode matching."""
from dataclasses import replace
from functools import cache

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from ._backends.cpu.stability import _classify_radius, periodic
from ._backends.cpu.transient import matches_target
from ._transient import _on_section, _positive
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


def solve_input(amp, voltage, settings):
    voltage = _real_array(voltage, 'input_voltage')
    if voltage.ndim:
        raise ValueError('input_voltage must be one constant level')
    voltage = float(voltage)
    # The AC equations don't depend on constant excitation. In particular, keep
    # the harmonic seeds marked NO_DC_EQUILIBRIUM for the undriven system.
    seeds = replace(settings, stability=False)
    scan = None
    rows = []
    for i, (_, _, delay, system) in enumerate(zip(*amp._circuits, strict=True)):
        if scan is None and system.dc_ok:
            grid = _track(np.array([.01, .5, .99]), settings.max_logit_step)
            scan = amp.loop.solve(grid, options=seeds)
        rows.append(_search(amp, i, system, delay, voltage, seeds, scan))
    return rows[0] if amp._single else rows


def _search(amp, row, modes, delay, voltage, settings, scan):
    source = amp, row
    points, rails = [], []
    threshold = -modes.input_d * voltage
    constrained = None
    # If a constant state sets the comparator bias and DC balance leaves duty
    # free, each detected duty is a sample of a family, not an isolated root.
    free_duty = modes.dc_ok and modes.dc_nullity > modes.free_count
    n = modes.b.size
    forcing = modes.input_b * voltage
    scale = max(abs(threshold), abs(modes.d))
    if modes.mean_per_volt is not None and not np.isfinite(modes.mean_per_volt) and voltage != 0:
        return OperatingPoints(voltage, [], [], False, source, dc_compatible=False)
    if not modes.dc_ok:
        mean = modes.mean_per_volt * voltage if voltage else 0.
        # Nullspace projection can round the exact rail to either side of ±1.
        at_rail = abs(abs(mean) - 1) <= 1e-12
        if at_rail or abs(mean) > 1:
            return OperatingPoints(voltage, [], [], at_rail, source, dc_compatible=at_rail)
        constrained = .5 * (1 + mean)
        shift = np.zeros(n)
    elif free_duty:
        shift = np.zeros(n)
    else:
        inputs = -np.column_stack((forcing, modes.b))
        if modes.dc_nullity:
            shift, rail = np.linalg.lstsq(modes.a, inputs, rcond=None)[0].T
        else:
            shift, rail = np.linalg.solve(modes.a, inputs).T
        for u in (-1, 1):
            x = shift + rail * u
            y = modes.c @ x + modes.d * u
            x = x * modes.scale
            scale = max(scale, abs(y))
            if u * (y - threshold) < 0:
                rails.append(TransientState(x, u, threshold, np.empty(0), voltage))

    matrix = np.empty((n - 1, n - 1), dtype=complex)
    unresolved = False
    pending = np.array([delay]) if delay else np.empty(0)
    c = modes.c
    offset = c @ shift - threshold
    drive_scale = np.sum(abs(c * modes.b))

    # Every intersection on this circuit uses the same frequency response table.
    # Build it lazily: the seed sweep may have found all points already.
    probe = None

    def frequencies(duty):
        nonlocal probe, unresolved
        if probe is None:
            options = settings
            if constrained is not None:
                # The direct term needs more harmonics to seed the local periodic solve.
                options = replace(settings, harmonics=max(settings.harmonics, 3000))
            circuit = tuple(x[row:row+1] for x in amp.loop._circuits)
            probe = options._backend.prepare_probe(circuit, options)
        roots, failed = probe(min(duty, 1 - duty))
        if failed:
            unresolved = True
        return roots

    def orbit(h, seed):
        nonlocal unresolved
        issue, hz, result = periodic(modes, h, seed, delay, matrix, settings.waveform_points,
                                     voltage if constrained is not None or free_duty else None)
        if issue is not None:
            if issue != StabilityStatus.INVALID_WAVEFORM:
                unresolved = True
            return np.nan, None
        x, level = result
        x = x + shift
        error = level + offset
        amplitude = max(scale, np.sum(abs(c * x)), drive_scale / hz)
        if not np.isfinite(error) or not np.isfinite(amplitude):
            unresolved = True
            return np.nan, None
        if abs(error) > 1e-10 * amplitude:
            return error, None
        x = _on_section(c, x, error)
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

    if constrained is not None:
        for seed in frequencies(constrained):
            error, point = orbit(constrained, seed)
            if np.isfinite(error) and point is None:
                unresolved = True
            add(point)
    else:
        unresolved = np.any(np.atleast_2d(scan.status)[row] == SolveStatus.NOT_CONVERGED).item()
        for branch in scan.branches:
            if branch.loop_index != row:
                continue
            h, f = branch.duties, branch.frequency_hz
            samples = [orbit(x, y) for x, y in zip(h, f, strict=True)]
            for _, point in samples:
                add(point)
            if free_duty:
                continue
            residual = np.array([s[0] for s in samples])

            @cache
            def refine(duty, h=h, f=f, samples=samples):
                nonlocal unresolved
                j = np.searchsorted(h, duty)
                if j < h.size and duty == h[j]:
                    return samples[j]
                estimate = np.interp(duty, h, f)
                roots = frequencies(duty)
                if roots.size:
                    seed = roots[np.argmin(abs(roots - estimate))]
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
    return OperatingPoints(voltage, points, rails, unresolved or free_duty, source, free_duty=free_duty)


def classify(result, trace, target_frequency_hz, rtol):
    target = _positive(target_frequency_hz, 'target_frequency_hz')
    tol = _positive(rtol, 'rtol')
    if tol >= 1 or result._source != trace._source:
        raise ValueError('require rtol < 1 and a trace from this circuit')
    if trace.status != TransientStatus.OK:
        return Classification(Outcome.UNRESOLVED)
    state = trace.final_state
    system = trace._system
    if state.threshold != -system.input_d * result.input_voltage or state.input_voltage != result.input_voltage:
        raise ValueError('trace must end at the requested input')
    if not state.pending_s.size:
        directions = system.free_directions
        for rail in result.rails:
            x = rail.x + directions @ (directions.T @ (state.x - rail.x))
            if rail.bridge == state.bridge and np.allclose(state.x, x, rtol=tol, atol=1e-10):
                return Classification(Outcome.RAIL)

    # Rising comparator decisions form a common section regardless of phase.
    decisions = trace.comparator_times_s
    last_falling = state.bridge * (-1)**state.pending_s.size == -1
    rises = decisions[::-1][int(last_falling)::2][:5][::-1]
    if rises.size < 5 or rises[0] < trace._steps[-1, 0]:
        return Classification(Outcome.UNSETTLED)
    events = decisions[np.searchsorted(decisions, rises[0]):]
    periods = np.diff(rises)
    widths = events[1:8:2] - rises[:-1]
    xs = trace._rise_states
    amp, row = result._source
    delay = amp._circuits[2][row]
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
            directions = p.free_directions
            x = p.state.x + directions @ (directions.T @ (xs[-1] - p.state.x))
            ref = (p.frequency_hz, p.duty, x, np.ones(x.size), tol)
            if matches_target(events[:9], xs, -1, delay, ref):
                return Classification(Outcome.TARGET if p is wanted else Outcome.COMPETING, p)
    return Classification(Outcome.UNRESOLVED if result.unresolved else Outcome.PERIODIC_OTHER)
