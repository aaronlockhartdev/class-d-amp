"""Free-running relay simulation and event replay."""

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from operator import index

import numpy as np
from numpy.typing import ArrayLike

from . import _basis, _events
from ._backend import Backend, Trajectory, backend
from ._events import Status
from .analytic import Cycle
from .model import Loop, Matrix, Modes, State, Tone, real, scalar


@dataclass(frozen=True, eq=False)
class Waveform:
    time_s: np.ndarray
    bridge: np.ndarray
    drive: np.ndarray
    feedback: np.ndarray
    threshold: np.ndarray
    output: np.ndarray | None


@dataclass(frozen=True, eq=False)
class Trace:
    """All decisions and delayed edges. Periods include only complete rising-to-rising intervals."""

    status: Status
    duration_s: float
    initial_state: State
    final_state: State
    comparator_times_s: np.ndarray
    switching_times_s: np.ndarray
    switching_levels: np.ndarray
    _steps: np.ndarray = field(repr=False)
    timing_uncertainty_s: float
    sensitivity_gain: float
    numerically_uncertain: bool
    matrix_retry: bool

    @property
    def sensitive(self):
        """Large propagation of decision timing perturbations, not a solver failure."""
        return self.sensitivity_gain > 1e7

    @property
    def periods_s(self):
        return np.diff(self.switching_times_s[self.switching_levels == 1])

    @property
    def frequency_hz(self):
        return 1 / self.periods_s

    @property
    def duty(self):
        rise = np.flatnonzero(self.switching_levels == 1)[:-1]
        return (self.switching_times_s[rise + 1] - self.switching_times_s[rise]) / self.periods_s

    def sample(self, sample_rate_hz: float) -> Waveform:
        """Right-continuous samples on [0, duration_s). Replay never changes event timing."""
        rate = _positive(sample_rate_hz, "sample_rate_hz")
        times = np.arange(0.0, self.duration_s, 1 / rate)
        times = times[times < self.duration_s]
        state, switches = self.initial_state, self.switching_times_s
        m = state.loop._system
        levels = np.r_[state.bridge, self.switching_levels][np.searchsorted(switches, times, side="right")]
        steps = self._steps[np.searchsorted(self._steps[:, 0], times, side="right") - 1]
        output = None
        ac = sum(t.amplitude * np.sin(2 * np.pi * t.frequency_hz * times + t.phase_rad) for t in state.tones)
        if isinstance(m, Modes):
            values = _events.sample_feedback(m.poles, m.weights, state.x, state.bridge, switches, times)
        else:
            op, c, d, x, meter = _dynamics(state)
            values, measured = _events.sample_matrix(
                op, c, d, meter, x, state.bridge, switches, self._steps, times
            )
            # The augmented comparator row includes the oscillator feedthrough.
            values -= (m.input_d if meter is not None else -1.0) * ac
            if meter is not None:
                output = measured
        if output is None:
            drive = threshold = steps[:, 1] + ac
        else:
            drive = steps[:, 2] + ac
            threshold = -m.input_d * drive
        return Waveform(times, levels, drive, values, threshold, output)


def _positive(value, name):
    x = scalar(value, name)
    if x <= 0:
        raise ValueError(f"{name} must be positive")
    return x


def _schedule(excitation, duration):
    steps = real(excitation, "excitation")
    if steps.ndim == 0:
        return np.array([[0.0, steps.item(), 0.0]])
    if (
        steps.ndim != 2
        or steps.shape[1] != 2
        or steps[0, 0] != 0
        or steps[-1, 0] > duration
        or np.any(np.diff(steps[:, 0]) <= 0)
    ):
        raise ValueError(
            "excitation must be a level or increasing (time, level) pairs from t=0 through duration"
        )
    return np.column_stack((steps, np.zeros(len(steps))))


def _dynamics(state, driven=None):
    """Append exact sine generators so the event search sees continuous input between steps."""
    m, tones = state.loop._system, state.tones
    if isinstance(m, Modes):
        op, c, d, x, meter = m.poles, m.weights, 0.0, state.x, None
    else:
        op = m.driven if driven is None else driven
        c, d, x, meter = m.c, m.d, state.x / m.scale, m.measurement
    if not tones:
        return op, c, d, x, meter
    omega = 2 * np.pi * np.array([t.frequency_hz for t in tones])
    amplitudes = np.array([t.amplitude for t in tones])
    phases = np.array([t.phase_rad for t in tones])
    if isinstance(m, Modes):
        return np.r_[op, 1j * omega], np.r_[c, -amplitudes], d, np.r_[x, -1j * np.exp(1j * phases)], None
    n = x.size
    aug = np.zeros((n + 2 * len(tones) + 2,) * 2)
    aug[:n, :n], aug[:n, -2:] = m.a, op[:n, -2:]
    sine = np.arange(n, len(aug) - 2, 2)
    aug[sine, sine + 1], aug[sine + 1, sine] = omega, -omega
    aug[:n, sine] = np.outer(m.input_b, amplitudes)
    weights = np.zeros(2 * len(tones))
    weights[::2] = amplitudes
    c = np.r_[c, weights * (m.input_d if meter is not None else -1.0)]
    if meter is not None:
        meter = np.r_[meter[:-2], weights * meter[-1], meter[-2:]]
    oscillators = np.column_stack((np.sin(phases), np.cos(phases))).ravel()
    return aug, c, d, np.r_[x, oscillators], meter


def _tones(values):
    tones = tuple(values)
    if not all(isinstance(t, Tone) for t in tones):
        raise ValueError("expected a sequence of Tone objects")
    return tones


def _initial(loop, initial, bridge, tones):
    modal = isinstance(loop._system, Modes)
    n = loop.poles.size
    if initial is not None:
        if isinstance(initial, Cycle):
            initial = initial.state
        if not isinstance(initial, State) or initial.loop is not loop:
            raise ValueError("expected a feasible cycle or state from this loop")
        bridge = initial.bridge
    if bridge not in (-1, 1) or isinstance(bridge, bool):
        raise ValueError("bridge must be -1 or +1")
    if initial is None:
        return State(loop, np.zeros(n, complex if modal else float), int(bridge), tones=tones or ())
    if not modal and np.iscomplexobj(initial.x):
        raise ValueError("physical state must be real")
    x = np.array(initial.x, complex if modal else float)
    if np.iscomplexobj(initial.pending_s):
        raise ValueError("pending delays must be real")
    pending = np.array(initial.pending_s, float)
    if (
        x.shape != (n,)
        or not np.isfinite(x).all()
        or pending.ndim != 1
        or not np.isfinite(pending).all()
        or np.any(np.diff(pending) <= 0)
        or np.any((pending <= 0) | (pending > loop.delay))
    ):
        raise ValueError("invalid state or pending toggle times")
    if modal:
        p = loop.poles
        conjugates = np.argmin(abs(p[:, None] - p.conj()), axis=1)
        if not np.allclose(x, x[conjugates].conj(), atol=1e-13, rtol=1e-12):
            raise ValueError("modal state must preserve conjugate pairs")
    if tones is None:
        tones = _tones(initial.tones)
    return State(loop, x, int(initial.bridge), scalar(initial.drive, "drive"), pending, tones)


@dataclass(frozen=True, kw_only=True)
class Switching:
    """Event-driven simulation. time_tol_s is a local root tolerance, not a time step."""

    backend: Backend = "cpu"
    time_tol_s: float = 1e-15
    max_events: int = 100_000
    max_windows: int = 8192

    def __post_init__(self):
        object.__setattr__(self, "time_tol_s", _positive(self.time_tol_s, "time_tol_s"))
        for limit in (self.max_events, self.max_windows):
            if isinstance(limit, bool) or index(limit) < 1:
                raise ValueError("event and window limits must be positive integers")

    def run(
        self,
        loop: Loop,
        duration: float,
        *,
        drive: ArrayLike | None = None,
        tones: Iterable[Tone] | None = None,
        initial: State | Cycle | None = None,
        initial_bridge: int = 1,
    ) -> Trace:
        """Drive is a constant or increasing (seconds, level) steps from t=0. Omit to inherit."""
        return self.batch(
            [loop], duration, drive=drive, tones=tones, initial=[initial], initial_bridge=initial_bridge
        )[0]

    def batch(
        self,
        loops: list[Loop],
        duration: float,
        *,
        drive: ArrayLike | None = None,
        tones: Iterable[Tone] | None = None,
        initial: list[State | Cycle | None] | None = None,
        initial_bridge: int = 1,
    ) -> list[Trace]:
        """Independent trajectories in circuit order. Supplied tones are summed and shared.
        Omit tones to inherit a separate excitation from each initial state.
        """
        device = backend(self.backend)
        duration = _positive(duration, "duration")
        if initial is None:
            initial = [None] * len(loops)
        if len(initial) != len(loops):
            raise ValueError("provide one initial condition per loop")
        schedule = None if drive is None else _schedule(drive, duration)
        if tones is not None:
            tones = _tones(tones)
        states, steps, edges = [], [], []
        for loop, seed in zip(loops, initial, strict=True):
            state = _initial(loop, seed, initial_bridge, tones)
            applied = schedule if schedule is not None else np.array([[0.0, state.drive, 0.0]])
            control, edge = _controls(state, applied, isinstance(seed, Cycle))
            steps.append(control)
            edges.append(edge)
            states.append(state if schedule is None else replace(state, drive=applied[0, 1]))

        driven = {}

        def prepare(i):
            state = states[i]
            m = state.loop._system
            if isinstance(m, Matrix) and id(m) not in driven:
                driven[id(m)] = m.driven
            return _job(state, steps[i], edges[i], driven.get(id(m)))

        results, retried = _basis.simulate(states, steps, edges, duration, self, device, prepare)
        return [
            _trace(state, steps[i], results[i], self.time_tol_s, i in retried)
            for i, state in enumerate(states)
        ]


def _controls(state, schedule, periodic):
    loop = state.loop
    m = loop._system
    port = isinstance(m, Matrix) and m.measurement is not None
    if port:
        steps = np.column_stack((schedule[:, 0], -m.input_d * schedule[:, 1], schedule[:, 1]))
    else:
        steps = schedule
    ac = sum(t.amplitude * np.sin(t.phase_rad) for t in state.tones)
    on_edge = (
        periodic
        and schedule[0, 1] + ac == state.drive
        and (loop.delay > 0 or isinstance(m, Modes) or not m.d)
    )
    return steps, on_edge


def _job(state, steps, on_edge, driven=None):
    op, c, d, x, _ = _dynamics(state, driven)
    return Trajectory(op, c, d, state.loop.delay, x, state.bridge, state.pending_s, steps, on_edge)


def _prepare(state, schedule, periodic):
    return _job(state, *_controls(state, schedule, periodic))


def _trace(state, steps, result, tol, retried):
    code, t, bridge, step, head, x, decisions, uncertainty, gain = result
    loop = state.loop
    m = loop._system
    switches = np.concatenate((state.pending_s, decisions + loop.delay))
    level = steps[step, 2 if isinstance(m, Matrix) and m.measurement is not None else 1]
    x = x[: loop.poles.size].copy()
    if isinstance(m, Matrix):
        x *= m.scale
    pending = np.minimum(switches[head:] - t, loop.delay)
    phases = tuple(
        Tone(a.frequency_hz, a.amplitude, (a.phase_rad + 2 * np.pi * a.frequency_hz * t) % (2 * np.pi))
        for a in state.tones
    )
    final = State(loop, x, bridge, level, pending, phases)
    levels = np.empty(head, dtype=int)
    levels[::2], levels[1::2] = -state.bridge, state.bridge
    uncertain = code == Status.UNRESOLVED or not uncertainty <= tol or not np.isfinite(x).all()
    return Trace(
        Status(code),
        t,
        state,
        final,
        decisions,
        switches[:head],
        levels,
        steps,
        float(uncertainty),
        float(gain),
        bool(uncertain),
        retried,
    )
