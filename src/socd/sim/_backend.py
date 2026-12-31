"""Host array boundary for parallel scans and independent trajectories."""

from typing import NamedTuple

import numpy as np

from .model import Matrix, Modes

type Backend = str  # cpu, cuda (current device), or cuda:N


def backend(name: Backend):
    if name == "cpu":
        from . import _cpu

        return _cpu
    if name == "cuda":
        from . import _cuda

        return _cuda
    if isinstance(name, str) and name.startswith("cuda:") and name[5:].isascii() and name[5:].isdigit():
        from . import _cuda

        return _cuda.Device(int(name[5:]))
    raise ValueError("backend must be 'cpu', 'cuda' or 'cuda:N'")


class Scan(NamedTuple):
    diagonal: tuple | None
    delay: float
    duty: float
    grid: np.ndarray
    system: Matrix | Modes


class Trajectory(NamedTuple):
    operator: np.ndarray
    c: np.ndarray
    direct: float
    delay: float
    x: np.ndarray
    bridge: int
    pending: np.ndarray
    steps: np.ndarray
    on_edge: bool


class EventResult(NamedTuple):
    status: int
    elapsed: float
    bridge: int
    step: int
    head: int
    x: np.ndarray
    decisions: np.ndarray
    uncertainty: float
    gain: float
    on_edge: bool  # The final instant is a decision, exactly on the threshold.
    device_edges: tuple | None
