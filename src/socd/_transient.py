"""Input validation, periodic initialization and event trace assembly."""
from concurrent.futures import ThreadPoolExecutor
from operator import index

import numpy as np
from numba import get_num_threads

from ._backends.cpu.dynamics import _edges, _realization
from ._backends.cpu.stability import periodic
from ._backends.cpu.transient import matrix_segment, modal_segment, run, sample_feedback
from ._state_space import Matrix
from .results import Sweep, Transient, TransientState, TransientStatus, Waveform
from .settings import _real_array


def _positive(value, name):
    x = _real_array(value, name)
    if x.ndim or x <= 0:
        raise ValueError(f"{name} must be a positive scalar")
    return float(x)


def _schedule(threshold, duration):
    steps = _real_array(threshold, "threshold")
    if steps.ndim == 0:
        return np.array([[0., steps.item()]])
    if (steps.ndim != 2 or steps.shape[1] != 2 or steps[0, 0] != 0 or steps[-1, 0] > duration
            or np.any(np.diff(steps[:, 0]) <= 0)):
        raise ValueError("threshold must be a level or increasing (time, level) pairs from t=0 through duration")
    return steps.copy()


def _initial(initial, output, modes, delay, points):
    physical = isinstance(modes, Matrix)
    p = modes.b if physical else modes[0]
    if isinstance(initial, str) and initial == "rest":
        return TransientState(np.zeros_like(p), output, 0., np.empty(0))
    if isinstance(initial, TransientState):
        x = np.asarray(initial.x, dtype=float if physical else complex)
        pending = np.asarray(initial.pending_s, dtype=float)
        if (x.shape != p.shape or not np.isfinite(x).all() or initial.output not in (-1, 1)
                or pending.ndim != 1 or not np.isfinite(pending).all() or np.any(np.diff(pending) <= 0)
                or np.any((pending <= 0) | (pending > delay))):
            raise ValueError("invalid state, output or pending transition times")
        if not physical:
            conjugates = np.argmin(abs(p[:, None] - p.conj()), axis=1)
            if not np.allclose(x, x[conjugates].conj(), atol=1e-13, rtol=1e-12):
                raise ValueError("initial modal state must preserve conjugate pairs")
        return TransientState(x.copy(), int(initial.output), float(initial.threshold), pending.copy())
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
    duty = branch.duties[j]
    matrix = np.empty((p.size - 1, p.size - 1), dtype=complex)
    issue, hz, orbit = periodic(modes, duty, branch.frequency_hz[j], delay, matrix, points)
    if issue is not None:
        raise ValueError("cannot initialize a periodic orbit for this circuit and delay")
    # Immediately after a rising comparator decision. The old drive persists until delay.
    if physical:
        rise, threshold = orbit
        rise = rise * modes.scale
    else:
        rise, _ = _edges(p, duty, 1 / hz, delay)
        threshold = np.sum(modes[1] * rise).real
    pending = np.array([delay]) if delay else np.empty(0)
    return TransientState(rise, -1 if delay else 1, threshold, pending)


def simulate(loop, duration, threshold, initial, output, tol, max_events, backend):
    if backend != "cpu":
        raise ValueError("transient simulation requires backend='cpu'")
    duration = _positive(duration, "duration")
    tol = _positive(tol, "time_tol_s")
    if index(max_events) < 1 or isinstance(max_events, bool):
        raise ValueError("max_events must be a positive integer")
    if isinstance(output, bool) or output not in (-1, 1):
        raise ValueError("initial_output must be -1 or +1")
    num, den, delays, systems = loop._circuits
    seeds = initial if isinstance(initial, list) else [initial] * len(delays)
    if len(seeds) != len(delays):
        raise ValueError("provide one initial condition per circuit")
    schedule = None if threshold is None else _schedule(threshold, duration)

    def trace(i):
        modes = _realization(num[i], den[i], systems[i])
        if modes is None:
            raise ValueError(f"cannot realize circuit {i} at this precision")
        state = _initial(seeds[i], int(output), modes, delays[i], loop.waveform_points)
        steps = _schedule(state.threshold, duration) if schedule is None else schedule
        if isinstance(modes, Matrix):
            segment, operator, c, d = matrix_segment, modes.augmented, modes.c, modes.d
            poles = np.linalg.eigvals(modes.a)
            x = state.x / modes.scale
        else:
            poles, c = modes[:2]
            segment, operator, d, x = modal_segment, poles, 0., state.x
        code, t, x, drive, step, decisions, switches, head = run(
            segment, operator, c, d, delays[i], x, state.output, state.pending_s, steps, duration, tol, max_events,
        )
        if isinstance(modes, Matrix):
            x = x * modes.scale
        final = TransientState(x, drive, steps[step, 1], np.minimum(switches[head:] - t, delays[i]))
        levels = np.where(np.arange(head) % 2, state.output, -state.output)
        return Transient(TransientStatus(code), t, state, final, decisions, switches[:head], levels, poles, c, steps,
                         modes if isinstance(modes, Matrix) else None)

    if loop._single:
        return trace(0)
    with ThreadPoolExecutor(max_workers=min(get_num_threads(), len(delays))) as pool:
        return list(pool.map(trace, range(len(delays))))


def sample(result, rate):
    rate = _positive(rate, "sample_rate_hz")
    times = np.arange(0., result.duration_s, 1 / rate)
    times = times[times < result.duration_s]
    state, switches = result.initial_state, result.switching_times_s
    levels = np.r_[state.output, result.switching_levels][np.searchsorted(switches, times, side="right")]
    threshold = result._steps[np.searchsorted(result._steps[:, 0], times, side="right") - 1, 1]
    if result._system is None:
        values = sample_feedback(result.poles, result._weights, state.x, state.output, switches, times)
    else:
        values = _matrix_feedback(result._system, state, switches, times, rate)
    return Waveform(times, levels, values, threshold)


def _matrix_feedback(system, state, switches, times, rate):
    from scipy.linalg import expm

    aug = system.augmented
    step = expm(aug / rate)
    values = np.empty(times.size)
    x = np.r_[state.x / system.scale, float(state.output)]
    start = 0.
    j = 0
    for i, t in enumerate(times):
        jumped = False
        while j < switches.size and switches[j] <= t:
            x = expm(aug * (switches[j] - start)) @ x
            x[-1] *= -1
            start = switches[j]
            j += 1
            jumped = True
        if jumped:
            x = expm(aug * (t - start)) @ x
        elif i:
            x = step @ x
        start = t
        values[i] = system.c @ x[:-1] + system.d * x[-1]
    return values
