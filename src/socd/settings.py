"""Numerical parameters shared by all analyses."""
from dataclasses import dataclass
from itertools import pairwise
from operator import index
from typing import Literal

import numpy as np

from ._backends import BACKENDS, Backend, get_backend

_Precision = Literal["double", "mixed"]


def _real_array(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    values = np.asarray(value, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite values")
    return values


def _band(value, name):
    pair = _real_array(value, name)
    if pair.shape != (2,) or not 0 < pair[0] < pair[1]:
        raise ValueError(f"{name} must be a positive increasing pair")
    return float(pair[0]), float(pair[1])


def _duties(value):
    h = np.atleast_1d(_real_array(value, "duties"))
    if h.ndim != 1 or np.any((h <= 0) | (h >= 1)) or np.any(np.diff(h) <= 0):
        raise ValueError("duties must increase strictly within (0, 1)")
    return h


def _track(duties, max_logit_step):
    # Follow intermediate duties even when the requested output grid is sparse.
    stops = np.union1d(duties, [0.5])
    logits = np.log(stops) - np.log1p(-stops)
    segments = []
    for i, (lo, hi) in enumerate(pairwise(logits)):
        inner = np.linspace(lo, hi, int(np.ceil((hi - lo) / max_logit_step)) + 1)[1:-1]
        segments.extend(([stops[i]], np.exp(-np.logaddexp(0, -inner))))
    track = np.unique(np.concatenate(segments + [stops[-1:]]))
    return track


@dataclass(frozen=True, kw_only=True)
class SolverOptions:
    """Immutable numerical settings for an analysis, independent of the circuit."""

    frequency_range_hz: tuple[float, float] = (1e3, 1e6)
    frequency_points: int = 500
    harmonics: int = 500
    frequency_rtol: float = 1e-10
    waveform_points: int = 96
    max_logit_step: float = 0.18
    stability: bool = True
    backend: str = "cpu"
    precision: _Precision = "double"
    cuda_batch_size: int | None = None
    cuda_workspace_mib: int = 128

    @property
    def _backend(self) -> Backend:
        return get_backend(self.backend)

    def __post_init__(self):
        if not isinstance(self.precision, str) or self.precision not in ("double", "mixed"):
            raise ValueError("precision must be 'double' or 'mixed'")
        if not isinstance(self.backend, str) or self.backend not in BACKENDS:
            raise ValueError(f"unknown backend {self.backend!r}; available: {', '.join(BACKENDS)}")
        object.__setattr__(self, "frequency_range_hz", _band(self.frequency_range_hz, "frequency_range_hz"))
        if not 0 < self.frequency_rtol < 1:
            raise ValueError("frequency_rtol must be between 0 and 1")
        if index(self.frequency_points) < 2 or index(self.harmonics) < 1:
            raise ValueError("need at least two frequency points and a positive harmonic count")
        if not 1e-3 <= self.max_logit_step <= 1:
            raise ValueError("max_logit_step must be between 0.001 and 1")
        points = index(self.waveform_points)
        if not 16 <= points <= 256 or points % 16:
            raise ValueError("waveform_points must be a multiple of 16 between 16 and 256")
        object.__setattr__(self, "waveform_points", points)
        if self.cuda_batch_size is not None:
            rows = index(self.cuda_batch_size)
            if rows < 1 or isinstance(self.cuda_batch_size, bool):
                raise ValueError("cuda_batch_size must be a positive integer")
            object.__setattr__(self, "cuda_batch_size", rows)
        workspace = index(self.cuda_workspace_mib)
        if not 1 <= workspace <= 4096 or isinstance(self.cuda_workspace_mib, bool):
            raise ValueError("cuda_workspace_mib must be between 1 and 4096")
        object.__setattr__(self, "cuda_workspace_mib", workspace)
        if not isinstance(self.stability, (bool, np.bool_)):
            raise TypeError("stability must be a boolean")

    def _grid(self):
        return np.geomspace(*self.frequency_range_hz, self.frequency_points)
