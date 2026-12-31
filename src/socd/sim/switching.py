"""Free-running relay simulation and event replay."""

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from operator import index

import numpy as np
from numpy.typing import ArrayLike

from . import _basis, _events
from ._backend import Backend, Trajectory, backend
from ._batch import ResultBatch, column, offsets
from ._events import Status
from .analytic import Cycle
from .model import Loop, Matrix, Modes, State, Tone, positive, real, scalar

_SENSITIVE_GAIN = 1e7


@dataclass(frozen=True, eq=False)
class Waveform:
    """Uniform right-limit samples. Comparator error is feedback minus threshold."""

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
        return self.sensitivity_gain > _SENSITIVE_GAIN

    @property
    def periods_s(self):
        """Complete rising-to-rising intervals after transport delay."""
        return np.diff(self.switching_times_s[self.switching_levels == 1])

    @property
    def frequency_hz(self):
        """Reciprocal period for each complete bridge cycle."""
        return 1 / self.periods_s

    @property
    def duty(self):
        """Fraction of each complete cycle spent at +1."""
        rise = np.flatnonzero(self.switching_levels == 1)[:-1]
        return (self.switching_times_s[rise + 1] - self.switching_times_s[rise]) / self.periods_s

    def sample(self, sample_rate_hz: float) -> Waveform:
        """Right-continuous samples on [0, duration_s). Replay never changes event timing."""
        rate = positive(sample_rate_hz, "sample_rate_hz")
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


class TraceBatch(ResultBatch):
    """Store comparator events together; reconstruct a trace only when indexed."""

    status = column("_status")
    duration_s = column("_duration")
    timing_uncertainty_s = column("_uncertainty")
    numerically_uncertain = column("_uncertain")
    sensitivity_gain = column("_gain")
    matrix_retry = column("_retry")

    def __init__(self, states, steps, results, retried, tol, workers, *, physical=False):
        self._workers = workers
        self._tol = tol
        super().__init__((len(states),))
        self._states, self._steps = states, steps
        self._status = np.array([r.status for r in results], dtype=int)
        self._duration = np.array([r.elapsed for r in results], dtype=float)
        self._uncertainty = np.array([r.uncertainty for r in results], dtype=float)
        self._gain = np.array([r.gain for r in results], dtype=float)
        self._retry = np.zeros(len(states), bool)
        self._retry[list(retried)] = True
        self._uncertain = (self._status == Status.UNRESOLVED) | ~(self._uncertainty <= tol)
        rows = [r.decisions for r in results]
        bounds = offsets(rows)
        events = np.concatenate(rows) if len(rows) > 1 else None
        for i, r in enumerate(results):
            loop = states[i].loop
            x = r.x  # Physical states, then the tone oscillators needed to continue exactly.
            if not physical and isinstance(loop._system, Matrix):
                n = loop.poles.size
                x = np.concatenate((x[:n] * loop._system.scale, x[n:]))
            self._uncertain[i] |= not np.isfinite(x).all()
            times = r.decisions if events is None else events[bounds[i] : bounds[i + 1]]
            results[i] = r._replace(x=x, decisions=times)
        self._results = results

    @classmethod
    def _concat(cls, parts):
        states, steps, results, retried = [], [], [], []
        for part in parts:
            for i in part._indices:
                if part._retry[i]:
                    retried.append(len(states))
                states.append(part._states[i])
                steps.append(part._steps[i])
                results.append(part._results[i])
        # The device batches have already restored physical state units.
        return cls(states, steps, results, retried, parts[0]._tol, parts[0]._workers, physical=True)

    @property
    def sensitive(self):
        return self.sensitivity_gain > _SENSITIVE_GAIN

    def _item(self, i):
        return _trace(
            self._states[i], self._steps[i], self._results[i], bool(self._uncertain[i]), bool(self._retry[i])
        )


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
    hz, amplitudes, phases = np.array([(t.frequency_hz, t.amplitude, t.phase_rad) for t in tones]).T
    omega = 2 * np.pi * hz
    if isinstance(m, Modes):
        x = np.concatenate((x, -1j * np.exp(1j * phases)))
        return np.concatenate((op, 1j * omega)), np.concatenate((c, -amplitudes)), d, x, None
    n = x.size
    aug = np.zeros((n + 2 * len(tones) + 2,) * 2)
    aug[:n, :n], aug[:n, -2:] = m.a, op[:n, -2:]
    sine = np.arange(n, len(aug) - 2, 2)
    aug[sine, sine + 1], aug[sine + 1, sine] = omega, -omega
    aug[:n, sine] = np.outer(m.input_b, amplitudes)
    weights = np.zeros(2 * len(tones))
    weights[::2] = amplitudes
    c = np.concatenate((c, weights * (m.input_d if meter is not None else -1.0)))
    if meter is not None:
        meter = np.concatenate((meter[:-2], weights * meter[-1], meter[-2:]))
    oscillators = np.column_stack((np.sin(phases), np.cos(phases))).ravel()
    return aug, c, d, np.concatenate((x, oscillators)), meter


def _tones(values):
    tones = tuple(values)
    if not all(isinstance(t, Tone) for t in tones):
        raise ValueError("expected a sequence of Tone objects")
    return tones


def _initial(loop, initial, bridge, tones):
    modal = isinstance(loop._system, Modes)
    n = loop.poles.size
    if initial is not None:
        if not isinstance(initial, State) or initial.loop is not loop:
            raise ValueError("expected a cycle or state from this loop")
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
    """Run an event-driven relay with transport delay.

    time_tol_s controls local crossing refinement, not the sampling rate.
    max_events caps decisions per trace and max_windows bounds the search
    per segment. cpu_threads limits host switching workers.
    """

    backend: Backend = "cpu"
    time_tol_s: float = 1e-15
    max_events: int = 100_000
    max_windows: int = 8192
    cpu_threads: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "time_tol_s", positive(self.time_tol_s, "time_tol_s"))
        if self.cpu_threads is not None and (
            isinstance(self.cpu_threads, bool) or index(self.cpu_threads) < 1
        ):
            raise ValueError("cpu_threads must be a positive integer")
        for limit in (self.max_events, self.max_windows):
            if isinstance(limit, bool) or index(limit) < 1:
                raise ValueError("event and window limits must be positive integers")

    def run(
        self,
        loop: Loop | Iterable[Loop],
        duration: float,
        *,
        drive: ArrayLike | None = None,
        tones: Iterable[Tone] | None = None,
        initial: State | Cycle | None | list[State | Cycle | None] = None,
        tones_by_row: Iterable[Iterable[Tone]] | None = None,
        initial_bridge: int = 1,
    ) -> Trace | TraceBatch:
        """Simulate for duration seconds and return a trace or ordered trace batch.

        Use a scalar drive or increasing (seconds, level) steps from zero.
        Omit drive and tones to inherit from the initial state. Tones sum
        within one row; tones_by_row gives each circuit its own excitation.
        Supply one seed per circuit for collections. A seed overrides
        initial_bridge, which otherwise must be +1 or -1.
        """
        one = isinstance(loop, Loop)
        rows = self._run(
            [loop] if one else list(loop),
            duration,
            drive=drive,
            tones=tones,
            initial=[initial] if one else initial,
            tones_by_row=tones_by_row,
            initial_bridge=initial_bridge,
        )
        return rows[0] if one else rows

    def _run(
        self,
        loops: list[Loop],
        duration: float,
        *,
        drive: ArrayLike | None = None,
        tones: Iterable[Tone] | None = None,
        initial: list[State | Cycle | None] | None = None,
        tones_by_row: Iterable[Iterable[Tone]] | None = None,
        initial_bridge: int = 1,
    ) -> TraceBatch:
        """Independent trajectories in circuit order. Supplied tones are summed and shared.
        Supply tones_by_row to vary excitation without discarding a cycle seed.
        Omit both to inherit the tones of each initial state.
        """
        device = backend(self.backend)
        duration = positive(duration, "duration")
        if initial is None:
            initial = [None] * len(loops)
        if len(initial) != len(loops):
            raise ValueError("provide one initial condition per loop")
        schedule = None if drive is None else _schedule(drive, duration)
        if tones is not None:
            tones = _tones(tones)
        if tones_by_row is not None and tones is not None:
            raise ValueError("provide tones or tones_by_row, not both")
        rows = map(_tones, tones_by_row) if tones_by_row is not None else [tones] * len(loops)
        states, steps, edges = [], [], []
        for loop, seed, excitation in zip(loops, initial, rows, strict=True):
            if isinstance(seed, Cycle):
                seed = seed.state
                if seed is None:
                    raise ValueError("cycle has no feasible bias to start from")
            state = _initial(loop, seed, initial_bridge, excitation)
            applied = schedule if schedule is not None else np.array([[0.0, state.drive, 0.0]])
            # A changed input moves the threshold away from a decision at the boundary.
            edge = seed is not None and bool(seed.on_edge) and _unmoved(seed, applied[0, 1], state.tones)
            steps.append(_controls(state, applied))
            edges.append(edge)
            states.append(replace(state, drive=applied[0, 1], on_edge=edge))

        driven = {}

        def prepare(i):
            state = states[i]
            m = state.loop._system
            if isinstance(m, Matrix) and id(m) not in driven:
                driven[id(m)] = m.driven
            return _prepare(state, steps[i], edges[i], driven.get(id(m)))

        results, retried = _basis.simulate(states, steps, edges, duration, self, device, prepare)
        return TraceBatch(states, steps, results, retried, self.time_tol_s, self.cpu_threads)


def _unmoved(seed, drive, tones):
    """Whether the input at the boundary equals the seed's, to the rounding of the comparator sum."""
    m = seed.loop._system
    if isinstance(m, Modes):
        scale = np.sum(abs(m.weights) * (1 + abs(seed.x)))
    else:
        scale = np.sum(abs(m.c * seed.x / m.scale))
    scale += abs(seed.drive) + sum(abs(t.amplitude) for t in (*seed.tones, *tones))
    step = drive - seed.drive
    step += sum(t.amplitude * np.sin(t.phase_rad) for t in tones)
    step -= sum(t.amplitude * np.sin(t.phase_rad) for t in seed.tones)
    return abs(step) <= 64 * np.finfo(float).eps * scale


def _controls(state, schedule):
    m = state.loop._system
    if isinstance(m, Matrix) and m.measurement is not None:
        return np.column_stack((schedule[:, 0], -m.input_d * schedule[:, 1], schedule[:, 1]))
    return schedule


def _prepare(state, steps, on_edge, driven=None):
    op, c, d, x, _ = _dynamics(state, driven)
    return Trajectory(op, c, d, state.loop.delay, x, state.bridge, state.pending_s, steps, on_edge)


def _trace(state, steps, result, uncertain, retried):
    code, t, bridge, step, head, x, decisions, uncertainty, gain, on_edge, _ = result
    loop = state.loop
    m = loop._system
    switches = np.concatenate((state.pending_s, decisions + loop.delay))
    level = steps[step, 2 if isinstance(m, Matrix) and m.measurement is not None else 1]
    pending = np.minimum(switches[head:] - t, loop.delay)
    # Continue the solver's own oscillators. Recomputing 2πft from the elapsed time
    # rounds differently and can put a resumed comparator on the wrong side of a decision.
    n = loop.poles.size
    if isinstance(m, Modes):
        phase = np.angle(1j * x[n:])
    else:
        phase = np.arctan2(x[n::2], x[n + 1 :: 2])
    tones = tuple(
        Tone(a.frequency_hz, a.amplitude, phi)
        for a, phi in zip(state.tones, (phase % (2 * np.pi)).tolist(), strict=True)
    )
    final = State(loop, x[:n].copy(), bridge, level, pending, tones, on_edge)
    levels = np.empty(head, dtype=int)
    levels[::2], levels[1::2] = -state.bridge, state.bridge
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
