"""Private compute contract. Only host arrays cross the backend boundary."""
from collections.abc import Callable
from importlib import import_module
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np

from .._state_space import Matrix

if TYPE_CHECKING:
    from ..settings import SolverOptions

type Arrays = tuple[np.ndarray, ...]
type Circuits = tuple[np.ndarray, np.ndarray, np.ndarray, tuple[Matrix | None, ...]]


class Scan(NamedTuple):
    """Sorted duties (row, duty); metrics (level, field, row, duty).

    Fields: frequency, DC input, gain, slope, clearance, crossing direction.
    A nonfinite slope marks a rejected waveform. Metrics are selected only
    for characterization. Status omits the field axis. Counts and completion
    flags are per row.
    """
    duties: np.ndarray
    metrics: np.ndarray
    status: np.ndarray
    evaluations: np.ndarray
    complete: np.ndarray
    # Fine (or only) resolution: sorted rows of duty plus six fields for each root.
    roots: list[np.ndarray]
    # Adaptive selected-mode stability arrays aligned with duties, when enabled.
    timing: Arrays | None = None


class Backend(Protocol):
    """Operations take whole batches, including broadcast (zero-stride) inputs."""

    def scan(self, circuits: Circuits, duties: np.ndarray, settings: "SolverOptions", *,
             target: float = np.nan, mode: str | None = None, budget: int = 500,
             min_duty_step: float = 1e-4, refinement_scale: float = 1.) -> Scan:
        """Scan canonical duties <= 0.5. Characterization also selects a mode at two resolutions."""
        ...

    def prepare_probe(self, circuit: Circuits, settings: "SolverOptions") -> Callable[[float], tuple[np.ndarray, bool]]:
        """One circuit, many successive canonical duties. Return valid frequencies and a failure flag."""
        ...

    def stability_arrays(self, circuits: Circuits, duties: np.ndarray, frequencies: np.ndarray,
                         codes: np.ndarray, enabled: bool, waveform_points: int) -> Arrays:
        """Status, refined Hz, multipliers, spectral radius and decay time."""
        ...

    def frequency_metrics(self, circuits: Circuits, frequencies: np.ndarray, gains: np.ndarray,
                          counts: np.ndarray, audio: tuple[float, float], audio_points: int) -> Arrays:
        """Row audio minima (dB, Hz), then duty-wise crossover and phase margin."""
        ...


# Explicit allowlist: never import a user-supplied module path.
BACKENDS = {"cpu": ".cpu", "cuda": ".cuda"}


def get_backend(name: str) -> Backend:
    return import_module(BACKENDS[name], __name__)
