"""Shared result types. Single circuits omit the leading batch axis."""
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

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
        """Passed the harmonic waveform test; not a stability or convergence claim."""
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
    branches: list[Sweep]
    has_competitor: Flag
    has_stable_competitor: Flag
