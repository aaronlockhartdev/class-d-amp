"""Input validation, periodic initialization and event trace assembly."""
from concurrent.futures import ThreadPoolExecutor
from operator import index

import numpy as np
from numba import get_num_threads

from ._backends.cpu.dynamics import _edges, _realization
from ._backends.cpu.stability import _classify_radius, periodic
from ._backends.cpu.transient import run, sample_feedback
from ._state_space import Matrix
from .results import (
    OperatingPoint,
    Recovery,
    StabilityStatus,
    Sweep,
    Transient,
    TransientState,
    TransientStatus,
    Waveform,
)
from .settings import _real_array


def _positive(value, name):
    x = _real_array(value, name)
    if x.ndim or x <= 0:
        raise ValueError(f"{name} must be a positive scalar")
    return float(x)


def _schedule(excitation, duration):
    steps = _real_array(excitation, "excitation")
    if steps.ndim == 0:
        return np.array([[0., steps.item()]])
    if (steps.ndim != 2 or steps.shape[1] != 2 or steps[0, 0] != 0 or steps[-1, 0] > duration
            or np.any(np.diff(steps[:, 0]) <= 0)):
        raise ValueError("excitation must be a level or increasing (time, level) pairs from t=0 through duration")
    return steps.copy()


def _initial(initial, output, modes, delay, points):
    physical = isinstance(modes, Matrix)
    p = modes.b if physical else modes[0]
    if isinstance(initial, str) and initial == "rest":
        return TransientState(np.zeros_like(p), output, 0., np.empty(0))
    if isinstance(initial, TransientState):
        x = np.asarray(initial.x, dtype=float if physical else complex)
        pending = np.asarray(initial.pending_s, dtype=float)
        if (x.shape != p.shape or not np.isfinite(x).all() or initial.bridge not in (-1, 1)
                or pending.ndim != 1 or not np.isfinite(pending).all() or np.any(np.diff(pending) <= 0)
                or np.any((pending <= 0) | (pending > delay))):
            raise ValueError("invalid state, output or pending transition times")
        if not physical:
            conjugates = np.argmin(abs(p[:, None] - p.conj()), axis=1)
            if not np.allclose(x, x[conjugates].conj(), atol=1e-13, rtol=1e-12):
                raise ValueError("initial modal state must preserve conjugate pairs")
        return TransientState(x.copy(), int(initial.bridge), float(initial.threshold), pending.copy(),
                              float(initial.input_voltage))
    if isinstance(initial, Sweep):
        if initial.duties.size != 1:
            raise ValueError("select one operating point with initial=(branch, index)")
        initial = initial, 0
    if not (isinstance(initial, tuple) and len(initial) == 2 and isinstance(initial[0], Sweep)):
        raise ValueError("initial must be 'rest', a branch, (branch, index) or a TransientState")
    branch, j = initial
    j = index(j)
    if branch.duties.ndim != 1 or not 0 <= j < branch.duties.size or not branch.valid[j]:
        raise ValueError("select a valid point on a single branch")
    return _periodic_state(modes, branch.duties[j], branch.frequency_hz[j], delay, points)


def _on_section(c, x, error):
    # A few ulps of section error can schedule a second decision at t=0.
    return x - c.conj() * (error / np.vdot(c, c).real)


def _periodic_state(modes, duty, frequency, delay, points, *, idle_target=False):
    physical = isinstance(modes, Matrix)
    p = modes.b if physical else modes[0]
    matrix = np.empty((p.size - 1, p.size - 1), dtype=complex)
    issue, hz, orbit = periodic(modes, duty, frequency, delay, matrix, points)
    if issue is not None:
        raise ValueError("cannot initialize a periodic orbit for this circuit and delay")
    # Immediately after a rising comparator decision. The old drive persists until delay.
    if physical:
        rise, threshold = orbit
        c = modes.c
    else:
        rise, _ = _edges(p, duty, 1 / hz, delay)
        c = modes[1]
        threshold = np.sum(c * rise).real
    if idle_target:
        radius = np.max(abs(np.linalg.eigvals(matrix)), initial=0.)
        if abs(hz / frequency - 1) > 1e-8 or _classify_radius(radius) != StabilityStatus.STABLE:
            raise ValueError("target does not match a stable idle cycle on this circuit")
        rise = _on_section(c, rise, threshold)
        threshold = 0.
    if physical:
        rise = rise * modes.scale
    pending = np.array([delay]) if delay else np.empty(0)
    return TransientState(rise, -1 if delay else 1, threshold, pending)


def _limits(duration, output, tol, max_events, options):
    if options.backend != "cpu":
        raise ValueError("transient and recovery simulations require backend='cpu'")
    duration = _positive(duration, "duration")
    tol = _positive(tol, "time_tol_s")
    if index(max_events) < 1 or isinstance(max_events, bool):
        raise ValueError("max_events must be a positive integer")
    if isinstance(output, bool) or output not in (-1, 1):
        raise ValueError("initial_bridge must be -1 or +1")
    return duration, tol


def _input_steps(modes, voltage):
    return np.column_stack((voltage[:, 0], -modes.input_d * voltage[:, 1], voltage[:, 1]))


def _run(modes, delay, state, steps, duration, tol, max_events, target=None):
    if isinstance(modes, Matrix):
        operator, c, d = modes.driven, modes.c, modes.d
        x = state.x / modes.scale
    else:
        operator, c = modes[:2]
        d, x = 0., state.x
    return run(operator, c, d, delay, x, state.bridge, state.pending_s, steps, duration, tol,
               max_events, target)


def simulate(loop, duration, excitation, initial, output, tol, max_events, options):
    duration, tol = _limits(duration, output, tol, max_events, options)
    num, den, delays, systems = loop._circuits
    seeds = initial if isinstance(initial, list) else [initial] * len(delays)
    if len(seeds) != len(delays):
        raise ValueError("provide one initial condition per circuit")
    schedule = None if excitation is None else _schedule(excitation, duration)

    def trace(i):
        modes = _realization(num[i], den[i], systems[i])
        if modes is None:
            raise ValueError(f"cannot realize circuit {i} at this precision")
        seed = seeds[i]
        driven = isinstance(modes, Matrix) and modes.measurement is not None
        if driven and isinstance(seed, (Sweep, tuple)):
            raise ValueError("initialize an amplifier from an operating point, not a duty sweep")
        if isinstance(seed, OperatingPoint):
            if seed._source != (loop, i):
                raise ValueError("operating point belongs to another circuit")
            seed = seed.state
        state = _initial(seed, int(output), modes, delays[i], options.waveform_points)
        if driven:
            applied = schedule if schedule is not None else _schedule(state.input_voltage, duration)
            steps = _input_steps(modes, applied)
        elif schedule is not None:
            steps = np.column_stack((schedule, np.zeros(len(schedule))))
        else:
            steps = _real_array([[0., state.threshold, 0.]], "saved excitation")
        if isinstance(modes, Matrix):
            poles, c = np.linalg.eigvals(modes.a), modes.c
        else:
            poles, c = modes[:2]
        code, t, x, drive, step, decisions, switches, head, rises, _ = _run(
            modes, delays[i], state, steps, duration, tol, max_events,
        )
        if isinstance(modes, Matrix):
            x = x * modes.scale
            rises *= modes.scale
        final = TransientState(x, drive, steps[step, 1], np.minimum(switches[head:] - t, delays[i]), steps[step, 2])
        levels = np.where(np.arange(head) % 2, state.bridge, -state.bridge)
        return Transient(TransientStatus(code), t, state, final, decisions, switches[:head], levels, poles, c, steps,
                         modes if isinstance(modes, Matrix) else None, (loop, i), rises)

    if loop._single:
        return trace(0)
    with ThreadPoolExecutor(max_workers=min(get_num_threads(), len(delays))) as pool:
        return list(pool.map(trace, range(len(delays))))


def _target(loop, i, modes, delay, target, points):
    if isinstance(target, Sweep):
        # A characterization sweep already contains the chosen idle root.
        row = () if target.duties.ndim == 1 else (i,)
        if target.duties.shape[:-1] != (() if loop._single else (len(loop._systems),)):
            raise ValueError("target sweep must match the circuit batch")
        idle = np.flatnonzero(target.duties[row] == .5)
        if not idle.size:
            raise ValueError("target sweep must include idle")
        key = (*row, idle[0])
        if not target.valid[key] or not target.stable[key]:
            raise ValueError("target must be a valid stable idle cycle")
        hz = target.refined_frequency_hz[key]
        state = _periodic_state(modes, .5, hz, delay, points, idle_target=True)
        return .5, hz, state
    if isinstance(target, list):
        if len(target) != len(loop._systems):
            raise ValueError("provide one target per circuit")
        target = target[i]
    if not isinstance(target, OperatingPoint) or target._source != (loop, i) or not target.stable:
        raise ValueError("target must be a stable operating point from this circuit")
    return target.duty, target.frequency_hz, target.state


def recovery(loop, target, scenarios, duration, initial, output, rtol, tol, max_events, options):
    duration, tol = _limits(duration, output, tol, max_events, options)
    rtol = _positive(rtol, "rtol")
    if rtol >= 1 or not (isinstance(initial, TransientState)
                         or isinstance(initial, str) and initial in ("rest", "target")):
        raise ValueError("require rtol < 1 and initial='rest', 'target' or a TransientState")
    schedules = [_schedule(s, duration) for s in scenarios]
    if not schedules:
        raise ValueError("provide at least one scenario")
    jobs = []
    for i, (_, _, delay, modes) in enumerate(zip(*loop._circuits, strict=True)):
        duty, hz, state = _target(loop, i, modes, delay, target, options.waveform_points)
        ref = hz, duty, state.x, modes.scale, rtol
        seed = state if initial == "target" else _initial(initial, int(output), modes, delay, options.waveform_points)
        for schedule in schedules:
            if schedule[-1, 1] != state.input_voltage:
                raise ValueError("each scenario must end at the target input voltage")
            jobs.append((modes, delay, seed, _input_steps(modes, schedule), duration, tol, max_events, ref))

    def check(args):
        result = _run(*args)
        return result[0], result[-1]

    if len(jobs) == 1:
        results = [check(jobs[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(get_num_threads(), len(jobs))) as pool:
            results = list(pool.map(check, jobs))
    shape = (len(schedules),) if loop._single else (len(loop._systems), len(schedules))
    codes, times = zip(*results, strict=True)
    return Recovery(np.asarray(codes, dtype=np.int8).reshape(shape), np.asarray(times).reshape(shape))


def sample(result, rate):
    rate = _positive(rate, "sample_rate_hz")
    times = np.arange(0., result.duration_s, 1 / rate)
    times = times[times < result.duration_s]
    state, switches = result.initial_state, result.switching_times_s
    levels = np.r_[state.bridge, result.switching_levels][np.searchsorted(switches, times, side="right")]
    excitation = result._steps[np.searchsorted(result._steps[:, 0], times, side="right") - 1]
    measured = None
    if result._system is None:
        values = sample_feedback(result.poles, result._weights, state.x, state.bridge, switches, times)
    else:
        values, measured = _matrix_feedback(result._system, state, switches, result._steps, times, rate)
    return Waveform(times, levels, values, excitation[:, 1], None if measured is None else excitation[:, 2], measured)


def _matrix_feedback(system, state, switches, steps, times, rate):
    from scipy.linalg import expm

    aug = system.driven
    step = expm(aug / rate)
    values = np.empty(times.size)
    measured = None if system.measurement is None else np.empty(times.size)
    x = np.r_[state.x / system.scale, float(state.bridge), steps[0, 2]]
    start = 0.
    j, k = 0, 1
    for i, t in enumerate(times):
        jumped = False
        while True:
            switch = switches[j] if j < switches.size else np.inf
            change = steps[k, 0] if k < len(steps) else np.inf
            event = min(switch, change)
            if event > t:
                break
            x = expm(aug * (event - start)) @ x
            if event == switch:
                x[-2] *= -1
                j += 1
            if event == change:
                x[-1] = steps[k, 2]
                k += 1
            start = event
            jumped = True
        if jumped:
            x = expm(aug * (t - start)) @ x
        elif i:
            x = step @ x
        start = t
        values[i] = system.c @ x[:-2] + system.d * x[-2]
        if measured is not None:
            measured[i] = system.measurement @ x
    return values, measured
