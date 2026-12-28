"""Shared result types. Single circuits omit the leading batch axis."""
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from numpy.typing import ArrayLike

from ._state_space import Matrix

type Value = float | np.ndarray
type Flag = bool | np.ndarray


class SolveStatus(IntEnum):
    """Outcome at one duty. Only OK supplies a usable result.

    NO_BRACKET means no qualifying crossing was bracketed; NOT_CONVERGED
    means a nonfinite response or failed refinement. INVALID_WAVEFORM
    indicates incorrect sampled polarity. AMBIGUOUS is only for idle-mode
    selection during characterization, never a multi-root solve.
    """
    OK = 0
    NO_BRACKET = 1
    NOT_CONVERGED = 2
    INVALID_WAVEFORM = 3
    AMBIGUOUS = 4
    BRANCH_LOST = 5
    NO_DC_EQUILIBRIUM = 6


class StabilityStatus(IntEnum):
    """Per-duty outcome. Only the first three codes have computed multipliers.

    INVALID_WAVEFORM means a failed polarity or incoming slope check.
    UNSUPPORTED_LOOP and UNSUPPORTED_DELAY mark limits of this realization.
    UNRESOLVED means an ill-conditioned crossing or failed time-domain refinement.
    """

    STABLE = 0
    UNSTABLE = 1
    MARGINAL = 2
    INVALID_WAVEFORM = 3
    UNSUPPORTED_LOOP = 4
    UNSUPPORTED_DELAY = 5
    UNRESOLVED = 6
    SKIPPED = 7
    NO_DC_EQUILIBRIUM = 8


@dataclass(frozen=True)
class Sweep:
    """A linked branch (one row) or the selected characterization sweep."""

    frequency_hz: np.ndarray
    dc_input: np.ndarray
    dc_gain: np.ndarray
    edge_slope_per_period: np.ndarray
    threshold_clearance: np.ndarray
    status: np.ndarray
    stability_status: np.ndarray
    refined_frequency_hz: np.ndarray
    multipliers: np.ndarray
    spectral_radius: np.ndarray
    decay_time_s: np.ndarray

    duties: np.ndarray
    loop_index: int | None = None

    @property
    def stable(self) -> Flag:
        """True only for a resolved attracting cycle. Check stability_status otherwise."""
        return self.stability_status == StabilityStatus.STABLE

    @property
    def valid(self) -> Flag:
        """Passed sampled waveform and DC balance checks, not necessarily stable."""
        return self.status == SolveStatus.OK

    @property
    def duty_range(self):
        """First and last sampled duty, not extrapolated physical limits."""
        if self.duties.ndim == 1:
            return float(self.duties[0]), float(self.duties[-1])
        return np.column_stack((self.duties[:, 0], np.nanmax(self.duties, axis=1)))


@dataclass(frozen=True)
class Solutions:
    """All detected runs, and scan status even where there are no roots."""

    duties: np.ndarray
    branches: list[Sweep]
    status: np.ndarray


@dataclass(frozen=True)
class Diagnostics:
    """Changes align with the sweep; evaluations count canonical duties, including continuation."""

    frequency_change_hz: np.ndarray
    dc_input_change: np.ndarray
    dc_gain_change: np.ndarray
    converged: np.ndarray
    evaluations: int | np.ndarray
    refinement_complete: Flag
    estimated_crossover_hz: np.ndarray
    estimated_phase_margin_rad: np.ndarray


@dataclass(frozen=True)
class Characteristics:
    """Sampled extrema for a requested range. Reject incomplete or unconverged rows."""

    duty_range: tuple[float, float]
    sweep: Sweep
    diagnostics: Diagnostics
    full_duty_coverage: Flag
    converged: Flag
    idle_frequency_hz: Value
    min_frequency_hz: Value
    max_frequency_hz: Value
    min_edge_slope: Value
    min_threshold_clearance: Value
    peak_dc_nonlinearity: Value
    dc_gain_ripple_db: Value
    min_audio_loop_gain_db: Value
    min_audio_loop_gain_frequency_hz: Value
    max_spectral_radius: Value
    max_decay_time_s: Value
    worst_duty: dict[str, Value]
    selection_required: Flag
    branches: list[Sweep] | None
    has_competitor: Flag
    has_stable_competitor: Flag
    _feedback: tuple = field(repr=False)

    def estimate_distortion(self, frequency_hz: float, amplitude: float, *, harmonics: int = 5,
                            bandwidth_hz: float | None = None) -> "Distortion":
        """First-order bridge THD at a prescribed peak modulation, without another scan."""
        from ._distortion import estimate, single

        return estimate(self, single(frequency_hz, amplitude, harmonics, bandwidth_hz))

    def estimate_imd(self, frequency_hz: ArrayLike, amplitude: ArrayLike, *, order: int = 3,
                     bandwidth_hz: float | None = None) -> "Intermodulation":
        """Estimate two-tone bridge IMD for a pair of prescribed peak modulations."""
        from ._distortion import estimate, pair

        return estimate(self, pair(frequency_hz, amplitude, order, bandwidth_hz))


@dataclass(frozen=True)
class Distortion:
    """Peak magnitudes, fundamental first. THD is relative to the fundamental."""
    frequency_hz: np.ndarray
    amplitudes: np.ndarray
    switching_frequency_hz: Value | None = None
    max_switching_gap_s: Value | None = None

    @property
    def thd(self) -> Value:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.linalg.norm(self.amplitudes[..., 1:], axis=-1) / self.amplitudes[..., 0]

    @property
    def thd_db(self) -> Value:
        with np.errstate(divide="ignore"):
            return 20 * np.log10(self.thd)


@dataclass(frozen=True)
class Intermodulation:
    """Two tone peaks, then the mixed products in ascending frequency order."""
    frequency_hz: np.ndarray
    amplitudes: np.ndarray
    products: np.ndarray
    switching_frequency_hz: Value | None = None
    max_switching_gap_s: Value | None = None

    @property
    def imd(self) -> Value:
        """RSS of the mixed products relative to the RSS of both carriers."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.linalg.norm(self.amplitudes[..., 2:], axis=-1) / np.linalg.norm(self.amplitudes[..., :2], axis=-1)

    @property
    def imd_db(self) -> Value:
        with np.errstate(divide="ignore"):
            return 20 * np.log10(self.imd)


class TransientStatus(IntEnum):
    """OK means the time limit or early recovery criterion was reached without error."""

    OK = 0
    UNRESOLVED = 1
    EVENT_LIMIT = 2


@dataclass(frozen=True)
class TransientState:
    """State coordinates, bridge level, comparator threshold and pending toggle delays."""

    x: np.ndarray
    bridge: int
    threshold: float
    pending_s: np.ndarray
    input_voltage: float = 0.


@dataclass(frozen=True)
class Recovery:
    """Per scenario, with a leading circuit axis for batches. NaN means no confirmation."""
    status: np.ndarray
    confirmation_s: np.ndarray

    @property
    def recovered(self) -> np.ndarray:
        return np.isfinite(self.confirmation_s)


@dataclass(frozen=True)
class Waveform:
    """Bridge level and comparator signals; input/output voltages only for Amplifier."""
    time_s: np.ndarray
    bridge: np.ndarray
    feedback: np.ndarray
    threshold: np.ndarray
    input_voltage: np.ndarray | None
    output: np.ndarray | None


@dataclass(frozen=True)
class Transient:
    """Events in seconds. Periods and duty use complete rising-to-rising bridge cycles."""

    status: TransientStatus
    duration_s: float
    initial_state: TransientState
    final_state: TransientState
    comparator_times_s: np.ndarray
    switching_times_s: np.ndarray
    switching_levels: np.ndarray
    poles: np.ndarray
    _weights: np.ndarray
    _steps: np.ndarray
    _system: Matrix | None
    _source: tuple
    _rise_states: np.ndarray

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
        """Sample the analytical trajectory on [0, duration_s), after simultaneous events."""
        from ._transient import sample

        return sample(self, sample_rate_hz)


class Outcome(IntEnum):
    """Observed behavior at the end of a trace, not a basin guarantee."""
    TARGET = 0
    COMPETING = 1
    RAIL = 2
    PERIODIC_OTHER = 3
    UNSETTLED = 4
    UNRESOLVED = 5


@dataclass(frozen=True)
class OperatingPoint:
    """A verified two-edge orbit at fixed input, sampled at the rising decision."""
    duty: float
    frequency_hz: float
    state: TransientState
    stability_status: StabilityStatus
    multipliers: np.ndarray
    spectral_radius: float
    _source: tuple

    @property
    def free_directions(self) -> np.ndarray:
        """Columns span constant state shifts that preserve this switching orbit."""
        amp, row = self._source
        return amp._systems[row].free_directions

    @property
    def stable(self) -> bool:
        return self.stability_status == StabilityStatus.STABLE


@dataclass(frozen=True)
class Classification:
    outcome: Outcome
    point: OperatingPoint | None = None


@dataclass(frozen=True)
class OperatingPoints:
    """Detected cycles and constant-output equilibria under one applied voltage."""
    input_voltage: float
    points: list[OperatingPoint]
    rails: list[TransientState]
    unresolved: bool
    _source: tuple
    dc_compatible: bool = True
    free_duty: bool = False

    def classify(self, trace: Transient, *, target_frequency_hz: float, rtol: float = 1e-4) -> Classification:
        """Compare the last four complete comparator cycles with the known orbits."""
        from ._operating import classify

        return classify(self, trace, target_frequency_hz, rtol)
