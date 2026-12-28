"""Physical circuits and per-analysis numerical defaults."""
from dataclasses import dataclass, field, fields
from typing import Literal

import numpy as np
from numpy.polynomial import polynomial as poly
from numpy.typing import ArrayLike

from ._branches import branches
from ._characterize import characterize
from ._state_space import Matrix
from ._symmetry import expand_branches, fold
from .results import (
    Characteristics,
    OperatingPoint,
    OperatingPoints,
    Recovery,
    Solutions,
    SolveStatus,
    Sweep,
    Transient,
    TransientState,
)
from .settings import _duties, _Precision, _real_array, _Settings


@dataclass(frozen=True, eq=False)
class Loop(_Settings):
    """One feedback path or a broadcast batch, with immutable numerical defaults.

    Supply real coefficients in ascending powers of s, excluding inversion and
    delay. A matrix or delay vector preserves a batch axis, even for one row.
    """
    numerator: ArrayLike
    denominator: ArrayLike
    delay: ArrayLike = 0.
    _single: bool = field(init=False, repr=False)
    _systems: tuple[Matrix | None, ...] = field(init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()
        num, den, delay = (_real_array(getattr(self, name), name).copy()
                           for name in ("numerator", "denominator", "delay"))
        if num.ndim not in (1, 2) or den.ndim not in (1, 2) or delay.ndim > 1 or np.any(delay < 0):
            raise ValueError("expected coefficient vectors or matrices and nonnegative scalar or vector delay")
        object.__setattr__(self, "_single", num.ndim == den.ndim == 1 and delay.ndim == 0)
        num, den, delay = np.atleast_2d(num), np.atleast_2d(den), np.atleast_1d(delay)
        n, = np.broadcast_shapes(num.shape[:1], den.shape[:1], delay.shape)
        object.__setattr__(self, "_systems", (None,) * n)
        num_degree = np.max(np.where(num != 0, np.arange(num.shape[1]), -1), axis=1)
        den_degree = np.max(np.where(den != 0, np.arange(den.shape[1]), -1), axis=1)
        if np.any(den_degree < 0) or np.any(num_degree > den_degree):
            raise ValueError("each transfer function must be proper with a nonzero denominator")
        for name, value in (("numerator", num), ("denominator", den), ("delay", delay)):
            array = np.broadcast_to(value, (n, *value.shape[1:]))
            object.__setattr__(self, name, array[0] if self._single else array)

    @property
    def _circuits(self):
        return (np.atleast_2d(self.numerator), np.atleast_2d(self.denominator),
                np.atleast_1d(self.delay), self._systems)

    @classmethod
    def from_state_space(cls, A: ArrayLike, B: ArrayLike, C: ArrayLike, D: ArrayLike = 0.,
                         delay: ArrayLike = 0., *, input_B: ArrayLike | None = None,
                         input_D: ArrayLike | None = None, **settings) -> "Loop":
        """Real x' = Ax + Bu + input_B*r, y = Cx + Du + input_D*r.

        The optional external input r defaults to threshold excitation
        (input_B=0, input_D=-1). Supplying input_B defaults input_D to zero.

        A is square; B and C are vectors (or a column and a row). A leading
        batch axis broadcasts with D and delay. State coordinates are preserved.
        """
        a, b, c, d = (_real_array(x, name).copy() for x, name in zip((A, B, C, D), "ABCD"))
        n = a.shape[-1] if a.ndim else 0
        if d.shape[-2:] == (1, 1):
            d = d[..., 0, 0]
        if a.ndim not in (2, 3) or a.shape[-2] != n or d.ndim > 1:
            raise ValueError("expected square A and scalar or vector D")
        if b.shape[-2:] == (n, 1):
            b = b[..., 0]
        if c.shape[-2:] == (1, n):
            c = c[..., 0, :]
        if b.ndim not in (1, 2) or c.ndim not in (1, 2) or b.shape[-1] != n or c.shape[-1] != n:
            raise ValueError("expected one input B and one output C matching A")
        br = np.zeros(n) if input_B is None else _real_array(input_B, "input_B")
        if br.shape[-2:] == (n, 1):
            br = br[..., 0]
        if input_D is None:
            input_D = -1. if input_B is None else 0.
        dr = _real_array(input_D, "input_D")
        if dr.shape[-2:] == (1, 1):
            dr = dr[..., 0, 0]
        if br.ndim not in (1, 2) or br.shape[-1] != n or dr.ndim > 1:
            raise ValueError("input_B must match B and input_D must be scalar or a vector")
        batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-1], c.shape[:-1], d.shape, br.shape[:-1], dr.shape)
        shape = batch or (1,)
        arrays = (np.broadcast_to(x, (*shape, *tail)) for x, tail in
                  ((a, (n, n)), (b, (n,)), (c, (n,)), (d, ()), (br, (n,)), (dr, ())))
        systems = tuple(Matrix.balanced(*row) for row in zip(*arrays, strict=True))
        num, den = np.array([s.coefficients() for s in systems]).transpose(1, 0, 2)
        loop = cls(num if batch else num[0], den if batch else den[0], delay, **settings)
        object.__setattr__(loop, "_systems", systems if batch else systems * len(loop._systems))
        return loop

    def _scan(self, axis, settings, **options):
        circuits = self._circuits
        scan = settings._backend.scan(circuits, axis, settings, **options)
        # Harmonics omit DC; keep drifting candidates for inspection only.
        for i, system in enumerate(self._systems):
            balanced = circuits[1][i, 0] != 0 if system is None else system.dc_ok
            if balanced:
                continue
            status = scan.status[:, i]
            status[(status == SolveStatus.OK) & (scan.duties[i] != .5)] = SolveStatus.NO_DC_EQUILIBRIUM
        return scan

    def _options(self, **overrides):
        return _Settings(**{f.name: getattr(self, f.name) if overrides[f.name] is None else overrides[f.name]
                            for f in fields(_Settings)})

    def transient(self, duration: float, *, threshold: ArrayLike | None = None,
                  input_voltage: ArrayLike | None = None,
                  initial: str | Sweep | tuple[Sweep, int] | TransientState | OperatingPoint | list = "rest",
                  initial_output: int = 1, time_tol_s: float = 1e-15, max_events: int = 100_000,
                  backend: str | None = None) -> Transient | list[Transient]:
        """Free-running CPU simulation; batches return one event trace per circuit.

        Pass either threshold or input_voltage as a constant or (time, level)
        steps starting at zero. If omitted, use zero at rest or retain the saved
        excitation. An OperatingPoint supplies both state and excitation.
        """
        from ._transient import simulate

        return simulate(self, duration, threshold, input_voltage, initial, initial_output, time_tol_s,
                        max_events, self.backend if backend is None else backend)

    def recovery(self, target: Sweep | OperatingPoint | list[OperatingPoint], scenarios: list[ArrayLike], *,
                 duration: float, initial: Literal["rest", "target"] | TransientState = "rest", initial_output: int = 1,
                 rtol: float = 1e-4, time_tol_s: float = 1e-15, max_events: int = 100_000) -> Recovery:
        """Test input-voltage schedules against a known stable orbit on CPU.

        Use a sweep's idle sample or a fixed-input point per circuit. Each run
        stops on four matching cycles after its last step, or at duration.
        """
        from ._transient import recovery

        return recovery(self, target, scenarios, duration, initial, initial_output, rtol, time_tol_s, max_events)

    def solve(self, duties: ArrayLike | None = None, *, input_voltage: float | None = None,
              include_invalid: bool = False,
              backend: str | None = None, precision: _Precision | None = None, stability: bool | None = None,
              harmonics: int | None = None, frequency_range_hz: tuple[float, float] | None = None,
              frequency_points: int | None = None, frequency_rtol: float | None = None,
              waveform_points: int | None = None, max_logit_step: float | None = None,
              cuda_batch_size: int | None = None, cuda_workspace_mib: int | None = None,
              ) -> Solutions | OperatingPoints | list[OperatingPoints]:
        """Find all detected modes, not just those connected to idle.

        Duties must increase strictly inside (0, 1). Each branch retains its
        source row. Check status for missing roots and unresolved brackets.
        include_invalid also exposes rejected comparator waveforms. Alternatively
        pass input_voltage alone to search for verified cycles and rail equilibria.
        """
        settings = self._options(backend=backend, precision=precision, stability=stability, harmonics=harmonics,
                                 frequency_range_hz=frequency_range_hz, frequency_points=frequency_points,
                                 frequency_rtol=frequency_rtol, waveform_points=waveform_points,
                                 max_logit_step=max_logit_step, cuda_batch_size=cuda_batch_size,
                                 cuda_workspace_mib=cuda_workspace_mib)
        if input_voltage is not None:
            from ._operating import solve_input

            if duties is not None or include_invalid or not settings.stability:
                raise ValueError("input_voltage requires stability and cannot combine with duties or include_invalid")
            return solve_input(self, input_voltage, settings)
        return self._solve_duties(.5 if duties is None else duties, settings, include_invalid)

    def _solve_duties(self, duties, settings, include_invalid=False):
        h = _duties(duties).copy()
        axis, folded = fold(h)
        scan = self._scan(axis, settings)
        n = len(scan.roots)
        runs = branches(self._circuits, scan, settings, [axis] * n, include_invalid)
        if h[-1] > .5:
            runs = expand_branches(runs, [h] * n, [folded] * n)
        codes = scan.status[0][:, np.searchsorted(scan.duties[0], folded)]
        h.flags.writeable = False
        return Solutions(h, runs, codes[0] if self._single else codes)

    def characterize(self, duty_range: tuple[float, float] = (.05, .95), *,
                     audio_band_hz: tuple[float, float] = (20., 20_000.),
                     target_frequency_hz: float | None = None, mode: Literal["adaptive", "screen"] = "adaptive",
                     max_evaluations: int = 500, duty_points: int = 9, min_duty_step: float = 1e-4,
                     refinement_scale: float = 1., audio_points: int = 256,
                     backend: str | None = None, precision: _Precision | None = None, stability: bool | None = None,
                     harmonics: int | None = None, frequency_range_hz: tuple[float, float] | None = None,
                     frequency_points: int | None = None, frequency_rtol: float | None = None,
                     waveform_points: int | None = None, max_logit_step: float | None = None,
                     cuda_batch_size: int | None = None, cuda_workspace_mib: int | None = None) -> Characteristics:
        """Compare two resolutions and summarize one idle-connected mode per row.

        A target selects the closest valid idle mode in Hz, not the most stable.
        Check selection_required, full_duty_coverage and converged before ranking.
        Screen samples a fixed grid. Adaptive also probes and refines intervals,
        including changes in the selected mode's stability when enabled.
        """
        settings = self._options(backend=backend, precision=precision, stability=stability, harmonics=harmonics,
                                 frequency_range_hz=frequency_range_hz, frequency_points=frequency_points,
                                 frequency_rtol=frequency_rtol, waveform_points=waveform_points,
                                 max_logit_step=max_logit_step, cuda_batch_size=cuda_batch_size,
                                 cuda_workspace_mib=cuda_workspace_mib)
        return characterize(self, settings, duty_range, audio_band_hz, target_frequency_hz, mode,
                            max_evaluations, duty_points, min_duty_step, refinement_scale, audio_points)

    @classmethod
    def from_zpk(cls, zeros: ArrayLike, poles: ArrayLike, gain: ArrayLike, delay: ArrayLike = 0., *,
                 backend: str = _Settings.backend, precision: _Precision = _Settings.precision,
                 stability: bool = _Settings.stability,
                 harmonics: int = _Settings.harmonics, frequency_points: int = _Settings.frequency_points,
                 frequency_range_hz: tuple[float, float] = _Settings.frequency_range_hz,
                 frequency_rtol: float = _Settings.frequency_rtol, waveform_points: int = _Settings.waveform_points,
                 max_logit_step: float = _Settings.max_logit_step, cuda_batch_size: int | None = None,
                 cuda_workspace_mib: int = _Settings.cuda_workspace_mib) -> "Loop":
        """Build gain × ∏(s − zero) / ∏(s − pole), with roots in rad/s.

        Vector roots are shared; matrix rows and gain/delay vectors broadcast.
        Supply conjugate pairs within each row. Empty root vectors are allowed.
        """
        def coefficients(roots):
            roots = np.asarray(roots, dtype=complex)
            if roots.ndim not in (1, 2) or not len(np.atleast_2d(roots)) or not np.isfinite(roots).all():
                raise ValueError("roots must be finite vectors or matrices")
            values = np.stack([poly.polyfromroots(row) for row in np.atleast_2d(roots)])
            if not np.allclose(values.imag, 0, atol=1e-12 * np.maximum(1., abs(values.real))):
                raise ValueError("complex roots must occur in conjugate pairs")
            return values.real[0] if roots.ndim == 1 else values.real

        gain = _real_array(gain, "gain")
        if gain.ndim > 1:
            raise ValueError("gain must be a finite real scalar or vector")
        return cls(gain[..., None] * coefficients(zeros), coefficients(poles), delay,
                   backend=backend, precision=precision, stability=stability, harmonics=harmonics,
                   frequency_range_hz=frequency_range_hz,
                   frequency_points=frequency_points, frequency_rtol=frequency_rtol, waveform_points=waveform_points,
                   max_logit_step=max_logit_step, cuda_batch_size=cuda_batch_size, cuda_workspace_mib=cuda_workspace_mib)
