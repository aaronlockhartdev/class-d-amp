"""Driven amplifier with a shared state vector and explicit measurement port."""
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._state_space import Matrix, realizations
from .loop import _DEFAULT_OPTIONS, Loop, _DutyAnalysis
from .results import (
    Distortion,
    Intermodulation,
    OperatingPoint,
    OperatingPoints,
    Recovery,
    Sweep,
    Transient,
    TransientState,
)
from .settings import SolverOptions, _real_array


@dataclass(frozen=True, eq=False, init=False)
class Amplifier(_DutyAnalysis):
    """Inputs [bridge, reference], outputs [comparator error, measured voltage].

    Negative comparator error commands +1. Delay applies to the bridge only.
    """

    loop: Loop
    _systems: tuple[Matrix, ...]

    def __repr__(self):
        return f"Amplifier({self.loop!r})"

    def __init__(self, A: ArrayLike, B: ArrayLike, C: ArrayLike, D: ArrayLike, delay: ArrayLike = 0.):
        systems, batch = realizations(A, B, C, D, ports=2)
        loop = Loop._feedback(systems, batch, delay)
        object.__setattr__(self, "loop", loop)
        object.__setattr__(self, "_systems", systems * len(loop._systems) if len(systems) == 1 else systems)

    @property
    def _single(self):
        return self.loop._single

    @property
    def _circuits(self):
        return (*self.loop._circuits[:3], self._systems)

    def solve(self, input_voltage: float, *, options: SolverOptions = _DEFAULT_OPTIONS
              ) -> OperatingPoints | list[OperatingPoints]:
        """Find verified two-edge cycles and rail equilibria for a constant applied input."""
        from ._operating import solve_input

        if not options.stability:
            raise ValueError("fixed-input analysis requires stability")
        return solve_input(self, input_voltage, options)

    def at_idle(self, *, target_frequency_hz: float | None = None,
                options: SolverOptions = _DEFAULT_OPTIONS) -> "Idle":
        """Select one stable orbit per row for independent measurements without repeated scans."""
        target = target_frequency_hz
        if not options.stability:
            raise ValueError("idle analysis requires stability")
        if target is not None and (np.ndim(target) or not np.isfinite(target) or target <= 0):
            raise ValueError("target_frequency_hz must be a positive scalar")
        rows = [[] for _ in self._systems]
        for branch in self.loop.solve(options=options).branches:
            rows[branch.loop_index].append(branch)
        selected = []
        for i, candidates in enumerate(rows):
            if not candidates or (target is None and len(candidates) != 1):
                raise ValueError(f"row {i}: need one idle mode or a target_frequency_hz to select one")
            idle = min(candidates, key=lambda b: abs(b.frequency_hz.item() - (target or 0.)))
            if not idle.stable.item():
                raise ValueError(f"row {i}: selected idle mode is not stable")
            selected.append(idle)
        return Idle(self, tuple(selected), options)

    def response(self, frequency_hz: ArrayLike, *, target_frequency_hz: float | None = None,
                 options: SolverOptions = _DEFAULT_OPTIONS) -> np.ndarray:
        """Averaged complex input-to-measurement gain around a stable idle mode."""
        return self.at_idle(target_frequency_hz=target_frequency_hz, options=options).response(frequency_hz)

    def distortion(self, frequency_hz: float, input_amplitude: float, *, harmonics: int = 5,
                   bandwidth_hz: float | None = None, target_frequency_hz: float | None = None,
                   ramp_s: float = .001, settle_s: float = .001,
                   cycles: int | None = None, options: SolverOptions = _DEFAULT_OPTIONS) -> Distortion:
        """Measure single-tone THD at the output of a CPU switching simulation."""
        if options.backend != "cpu":
            raise ValueError("distortion requires the CPU backend")
        return self.at_idle(target_frequency_hz=target_frequency_hz, options=options).distortion(
            frequency_hz, input_amplitude, harmonics=harmonics, bandwidth_hz=bandwidth_hz,
            ramp_s=ramp_s, settle_s=settle_s, cycles=cycles)

    def imd(self, frequency_hz: ArrayLike, input_amplitude: ArrayLike, *, order: int = 3,
            bandwidth_hz: float | None = None, target_frequency_hz: float | None = None,
            ramp_s: float = .001, settle_s: float = .001, cycles: int | None = None,
            options: SolverOptions = _DEFAULT_OPTIONS) -> Intermodulation:
        """Measure two-tone output IMD over whole cycles of the common period."""
        if options.backend != "cpu":
            raise ValueError("distortion requires the CPU backend")
        return self.at_idle(target_frequency_hz=target_frequency_hz, options=options).imd(
            frequency_hz, input_amplitude, order=order, bandwidth_hz=bandwidth_hz,
            ramp_s=ramp_s, settle_s=settle_s, cycles=cycles)

    def transient(self, duration: float, *, input_voltage: ArrayLike | None = None,
                  initial: str | OperatingPoint | TransientState | list = "rest", initial_bridge: int = 1,
                  time_tol_s: float = 1e-15, max_events: int = 100_000,
                  options: SolverOptions = _DEFAULT_OPTIONS) -> Transient | list[Transient]:
        """Apply a constant voltage or (time, voltage) steps, or resume the saved input."""
        from ._transient import simulate

        return simulate(self, duration, input_voltage, initial, initial_bridge, time_tol_s, max_events, options)

    def recovery(self, target: Sweep | OperatingPoint | list[OperatingPoint], scenarios: list[ArrayLike], *,
                 duration: float, initial: Literal["rest", "target"] | TransientState = "rest", initial_bridge: int = 1,
                 rtol: float = 1e-4, time_tol_s: float = 1e-15, max_events: int = 100_000,
                 options: SolverOptions = _DEFAULT_OPTIONS) -> Recovery:
        """Test input-voltage schedules against a known stable orbit on CPU.

        Use a sweep's idle sample or a fixed-input point per circuit. Each run
        stops on four matching cycles after its last step, or at duration.
        """
        from ._transient import recovery

        return recovery(self, target, scenarios, duration, initial, initial_bridge, rtol, time_tol_s, max_events, options)


@dataclass(frozen=True, eq=False)
class Idle:
    """An amplifier and its selected stable idle branches. No drive state carries between tests."""

    amp: Amplifier
    branches: tuple[Sweep, ...]
    options: SolverOptions

    @cached_property
    def _tone_states(self):
        """Reuse verified idle initial conditions, never a previous stimulus's final state."""
        from ._distortion import _diagonal
        from ._transient import _periodic_state

        return tuple((_periodic_state(model, .5, branch.refined_frequency_hz.item(), delay,
                                      self.options.waveform_points, idle_target=True), _diagonal(model))
                     for model, branch, delay in zip(self.amp._systems, self.branches, self.amp._circuits[2], strict=True))
    def response(self, frequency_hz: ArrayLike) -> np.ndarray:
        f = _real_array(frequency_hz, "frequency_hz")
        if f.ndim > 1 or np.any(f < 0):
            raise ValueError("frequency_hz must be a nonnegative scalar or vector")
        s = np.asarray(2j * np.pi * f)
        result = np.empty((len(self.amp._systems), *f.shape), complex)
        for i, idle in enumerate(self.branches):
            system = self.amp._systems[i]
            n = system.b.size
            gain = idle.dc_gain.item()
            if not np.isfinite(gain) or gain == 0 or np.any(f >= idle.refined_frequency_hz.item() / 2):
                raise ValueError("need finite nonzero modulator gain and frequencies below half the idle rate")
            # Solve for [x, u] together so an integrator need not be inverted at DC.
            lhs = np.empty((*f.shape, n+1, n+1), complex)
            lhs[..., :n, :n] = s[..., None, None] * np.eye(n) - system.a
            lhs[..., :n, n] = -system.b
            lhs[..., n, :n] = system.c
            lhs[..., n, n] = system.d + np.exp(s * self.amp._circuits[2][i]) / gain
            xu = np.linalg.solve(lhs, np.r_[system.input_b, -system.input_d])
            result[i] = np.sum(xu * system.measurement[:-1], axis=-1) + system.measurement[-1]
        return result[0] if self.amp._single else result

    def distortion(self, frequency_hz: float, input_amplitude: float, *, harmonics: int = 5,
                   bandwidth_hz: float | None = None,
                   ramp_s: float = .001, settle_s: float = .001,
                   cycles: int | None = None) -> Distortion:
        """Measure single-tone THD at the output of a CPU switching simulation."""
        from ._distortion import measure, single

        lines = single(frequency_hz, input_amplitude, harmonics, bandwidth_hz)
        return measure(self, lines, ramp_s, settle_s, cycles)

    def imd(self, frequency_hz: ArrayLike, input_amplitude: ArrayLike, *, order: int = 3,
            bandwidth_hz: float | None = None,
            ramp_s: float = .001, settle_s: float = .001, cycles: int | None = None) -> Intermodulation:
        """Measure two-tone output IMD over whole cycles of the common period."""
        from ._distortion import measure, pair

        lines = pair(frequency_hz, input_amplitude, order, bandwidth_hz)
        return measure(self, lines, ramp_s, settle_s, cycles)
