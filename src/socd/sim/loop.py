"""Physical circuits and analysis operations."""
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._branches import branches
from ._characterize import characterize
from ._rational import factors, response, system_rows
from ._state_space import Matrix, Minimality, realizations
from ._symmetry import expand_branches, fold
from .results import (
    Characteristics,
    Solutions,
    SolveStatus,
    Sweep,
    Transient,
    TransientState,
)
from .settings import SolverOptions, _duties, _real_array

_DEFAULT_OPTIONS = SolverOptions()


class _DutyAnalysis:
    def minimality(self) -> Minimality | list[Minimality]:
        """Report unreachable, unseen and free DC state dimensions without reduction."""
        from ._backends.cpu.dynamics import _cascade
        from ._rational import roots

        rows = []
        for num, den, _, system in zip(*self._circuits, strict=True):
            if system is None:
                system = _cascade(roots(num), roots(den), num[-1].real)
            rows.append(system.minimality())
        return rows[0] if self._single else rows

    def _scan(self, axis, settings, **options):
        circuits = self._circuits
        scan = settings._backend.scan(circuits, axis, settings, **options)
        # Harmonics omit DC; keep drifting candidates for inspection only.
        for i, system in enumerate(self._systems):
            if system is None:
                balanced = np.all(circuits[1][i, :-1] != 0)
            else:
                balanced = system.dc_ok or system.can_drive_mean
            if balanced:
                continue
            status = scan.status[:, i]
            status[(status == SolveStatus.OK) & (scan.duties[i] != .5)] = SolveStatus.NO_DC_EQUILIBRIUM
        return scan

    def characterize(self, duty_range: tuple[float, float] = (.05, .95), *,
                     audio_band_hz: tuple[float, float] = (20., 20_000.),
                     target_frequency_hz: float | None = None, mode: Literal["adaptive", "screen"] = "adaptive",
                     include_duties: ArrayLike | None = None, include_branches: bool = True,
                     max_evaluations: int = 500, duty_points: int = 9, min_duty_step: float = 1e-4,
                     refinement_scale: float = 1., audio_points: int = 256,
                     options: SolverOptions = _DEFAULT_OPTIONS) -> Characteristics:
        """Compare two resolutions and summarize one idle-connected mode per row.

        With an amplifier, use its reference to balance a driven integrator
        at each duty. This characterizes the modulator, not input sensitivity.
        A target selects the closest valid idle mode in Hz, not the most stable.
        Check selection_required, full_duty_coverage and converged before ranking.
        Screen samples a fixed grid. Adaptive also probes and refines intervals,
        including changes in the selected mode's stability when enabled.
        Set include_branches=False to retain competitor flags without linked runs.
        """
        return characterize(self, options, duty_range, audio_band_hz, target_frequency_hz, mode,
                            max_evaluations, duty_points, min_duty_step, refinement_scale, audio_points,
                            include_duties, include_branches)


@dataclass(frozen=True, eq=False, init=False)
class Loop(_DutyAnalysis):
    """Autonomous feedback from the bridge to the comparator, before inversion and delay."""

    _num: np.ndarray
    _den: np.ndarray
    delay: np.ndarray
    _single: bool
    _systems: tuple[Matrix | None, ...]

    def __repr__(self):
        if not self._single:
            return f"Loop batch: {len(self.delay)} circuits"
        poles = self.poles[np.isfinite(self.poles)]
        return (f"Loop: poles={poles.size}, zeros={np.isfinite(self.zeros).sum()}, "
                f"delay {float(self.delay)*1e9:g} ns, open-loop stable: {bool(np.all(poles.real < 0))}")
    def __init__(self, A: ArrayLike, B: ArrayLike, C: ArrayLike, D: ArrayLike = 0., delay: ArrayLike = 0.):
        """SISO state space x' = Ax + Bu, feedback = Cx + Du. Preserve all states."""
        systems, batch = realizations(A, B, C, D, ports=1)
        self._set_systems(systems, batch, delay)

    @classmethod
    def _feedback(cls, systems, batch, delay):
        # Project out the ports, not the states: hidden modes still affect stability.
        loop = cls.__new__(cls)
        feedback = tuple(s._replace(input_b=np.broadcast_to(0., s.b.shape), input_d=0.,
                                    mean_per_volt=None if s.dc_ok else 0., measurement=None) for s in systems)
        loop._set_systems(feedback, batch, delay)
        return loop

    def _set_systems(self, systems, batch, delay):
        num, den = system_rows(systems)
        self._set_rows(num if batch else num[0], den if batch else den[0], delay)
        object.__setattr__(self, "_systems", systems * len(self._systems) if len(systems) == 1 else systems)

    def _set_rows(self, num, den, delay):
        delay = _real_array(delay, "delay").copy()
        if delay.ndim > 1 or np.any(delay < 0):
            raise ValueError("expected a nonnegative scalar or vector delay")
        object.__setattr__(self, "_single", num.ndim == den.ndim == 1 and delay.ndim == 0)
        num, den, delay = np.atleast_2d(num), np.atleast_2d(den), np.atleast_1d(delay)
        n, = np.broadcast_shapes(num.shape[:1], den.shape[:1], delay.shape)
        object.__setattr__(self, "_systems", (None,) * n)
        if np.any(np.isfinite(num).sum(axis=1) > np.isfinite(den).sum(axis=1)):
            raise ValueError("a proper loop requires at least as many poles as zeros")
        for name, value in (("_num", num), ("_den", den), ("delay", delay)):
            array = np.broadcast_to(value, (n, *value.shape[1:]))
            object.__setattr__(self, name, array[0] if self._single else array)

    @property
    def _circuits(self):
        return np.atleast_2d(self._num), np.atleast_2d(self._den), np.atleast_1d(self.delay), self._systems

    @property
    def zeros(self):
        return self._num[..., :-1]

    @property
    def poles(self):
        return self._den[..., :-1]

    @property
    def gain(self):
        return self._num[..., -1].real

    def response(self, frequency_hz: ArrayLike):
        """Complex feedback including the transport delay, before comparator inversion."""
        f = _real_array(frequency_hz, "frequency_hz")
        if f.ndim > 1 or np.any(f < 0):
            raise ValueError("expected a nonnegative frequency or frequency vector")
        values = response(2j * np.pi * f, *self._circuits[:3])
        if f.ndim == 0:
            values = values[:, 0]
        return values[0] if self._single else values

    def transient(self, duration: float, *, threshold: ArrayLike | None = None,
                  initial: str | Sweep | tuple[Sweep, int] | TransientState | list = "rest",
                  initial_bridge: int = 1, time_tol_s: float = 1e-15, max_events: int = 100_000,
                  options: SolverOptions = _DEFAULT_OPTIONS) -> Transient | list[Transient]:
        """Free-running CPU simulation; batches return one event trace per circuit.

        Threshold is a constant or (time, level) steps starting at zero.
        Omit it to use zero at rest or resume a saved threshold.
        """
        from ._transient import simulate

        return simulate(self, duration, threshold, initial, initial_bridge, time_tol_s,
                        max_events, options)

    def solve(self, duties: ArrayLike = .5, *, include_invalid: bool = False,
              options: SolverOptions = _DEFAULT_OPTIONS) -> Solutions:
        """Find all detected modes at increasing duties strictly inside (0, 1)."""
        h = _duties(duties).copy()
        axis, folded = fold(h)
        scan = self._scan(axis, options)
        n = len(scan.roots)
        runs = branches(self._circuits, scan, options, [axis] * n, include_invalid)
        if h[-1] > .5:
            runs = expand_branches(runs, [h] * n, [folded] * n)
        codes = scan.status[0][:, np.searchsorted(scan.duties[0], folded)]
        h.flags.writeable = False
        return Solutions(h, runs, codes[0] if self._single else codes)

    @classmethod
    def from_zpk(cls, zeros: ArrayLike, poles: ArrayLike, gain: ArrayLike, delay: ArrayLike = 0.) -> "Loop":
        """Build gain × ∏(s − zero) / ∏(s − pole), with roots in rad/s.

        Vector roots are shared; matrix rows and gain/delay vectors broadcast.
        Supply conjugate pairs within each row. Pad shorter rows with trailing +inf.
        """
        gain = _real_array(gain, "gain")
        if gain.ndim > 1:
            raise ValueError("gain must be a finite real scalar or vector")
        loop = cls.__new__(cls)
        loop._set_rows(factors(zeros, gain), factors(poles, 1.), delay)
        return loop
