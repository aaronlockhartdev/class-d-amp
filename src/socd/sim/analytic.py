"""Periodic two-decision orbits. No carrier, timestep or Fourier cutoff is needed."""

from dataclasses import dataclass, field
from operator import index

import numpy as np
from numpy.typing import ArrayLike

from . import _modal, _periodic
from ._backend import Backend, Scan, backend
from ._batch import ResultBatch, column, offsets
from .model import Loop, Modes, State, real, scalar


@dataclass(frozen=True, eq=False)
class Cycle:
    """An equal-edge solution. A missing state means the DC equations are incompatible."""

    duty: float
    frequency_hz: float
    dc_input: float
    dc_gain: float
    _seed: State | Loop | None = field(repr=False)
    multipliers: np.ndarray | None

    @property
    def state(self) -> State | None:
        """Materialize modal initial conditions only for cycles used in a transient."""
        if not isinstance(self._seed, Loop):
            return self._seed
        loop = self._seed
        rise, _ = _modal._edges(loop.poles, self.duty, 1 / self.frequency_hz, loop.delay)
        # Half-wave symmetry makes the idle threshold exactly zero.
        drive = 0.0 if self.duty == 0.5 else float(np.sum(loop._system.weights * rise).real)
        pending = np.array([loop.delay]) if loop.delay else np.empty(0)
        return State(loop, rise, -1 if loop.delay else 1, drive, pending, on_edge=True)

    @property
    def spectral_radius(self) -> float | None:
        """Largest multiplier magnitude, zero for an empty section, None if untested."""
        if self.multipliers is not None:
            return float(np.max(abs(self.multipliers), initial=0.0))
        return None

    @property
    def stable(self) -> bool | None:
        """None for untested, infeasible or numerically marginal cycles."""
        radius = self.spectral_radius
        return None if radius is None or abs(radius - 1) <= 1e-6 else radius < 1


class CycleBatch(ResultBatch):
    """One tuple of detected modes per circuit/duty cell. No branch is selected."""

    count = column("_count")
    rejected = column("_rejected")

    def __init__(self, sweeps, duties, rejected):
        super().__init__((len(sweeps), duties))
        self._rejected = np.asarray(rejected, dtype=int).ravel()
        cells = [modes for sweep in sweeps for modes in sweep]
        self._offsets = offsets(cells)
        self._count = np.diff(self._offsets)
        self._cycles = tuple(c for modes in cells for c in modes)

    @classmethod
    def _concat(cls, parts):
        rows = [row for part in parts for row in part]
        rejected = np.concatenate([part.rejected for part in parts])
        if len(parts[0].shape) == 1:
            return cls([rows], len(rows), rejected)[0]
        return cls(rows, parts[0].shape[1], rejected)

    def _item(self, i):
        return self._cycles[self._offsets[i] : self._offsets[i + 1]]


def _duty(value):
    h = scalar(value, "duty")
    if not 0 < h < 1:
        raise ValueError("duty must be in (0, 1)")
    return h


def harmonic_error(loop: Loop, frequency_hz: ArrayLike, duty: float = 0.5, *, harmonics: int = 500):
    """Putzeys (2009) §§4.2–4.3: falling minus rising feedback, dynamic harmonics plus exact jumps."""
    f, h = real(frequency_hz, "frequency_hz"), _duty(duty)
    if np.any(f <= 0) or np.any(f * loop.delay >= min(h, 1 - h)) or index(harmonics) < 1:
        raise ValueError("need positive frequencies, delay shorter than both pulses and positive harmonics")
    n = np.arange(1, harmonics + 1)
    weights = 2 * np.sin(np.pi * n * h) ** 2 / n
    direct = 0.0 if isinstance(loop._system, Modes) else loop._system.d
    frequencies = f[..., None] * n
    dynamic = loop.response(frequencies) - direct * np.exp(-2j * np.pi * loop.delay * frequencies)
    return 2 * direct - (4 / np.pi) * (dynamic.imag @ weights)


def _diagonal(system):
    if isinstance(system, Modes):
        return system.poles, system.weights, 0.0
    # Use an eigenbasis only for bracketing. Keep all physical states for the orbit and map.
    try:
        p, v = np.linalg.eig(system.a)
        if np.any((p.real == 0) & (p != 0)) or not np.linalg.cond(v) < 1e5:
            return None
        residues = (system.c @ v) * np.linalg.solve(v, system.b)
    except np.linalg.LinAlgError:
        return None
    weights = residues / np.where(p == 0, 1.0, -p)
    return p.astype(complex), weights.astype(complex), system.d


def _identical_edges(m):
    # Without delay or feedthrough, an even transfer (e.g. 1/s²) has equal
    # edges at every frequency. Roundoff must not turn that continuum into roots.
    if m.d:
        return False
    a, reachable = m.a != 0, m.b != 0
    for _ in range(m.b.size):
        if (m.c != 0) @ reachable:
            return False
        reachable = a @ (a @ reachable)
    return True


def _grid(loop, band, grid):
    low, high = band
    # Include the shoulders of narrow resonances that a log grid can straddle.
    extra = []
    for p in loop.poles:
        if p.imag > 10 * abs(p.real):
            extra.extend((p.imag + np.array([-4, -1, 0, 1, 4]) * abs(p.real)) / (2 * np.pi))
    if extra:
        grid = np.union1d(grid, [f for f in extra if low < f < high])
    return grid


@dataclass(frozen=True, kw_only=True)
class Analytic:
    """Find regular two-edge modes, ordered by increasing frequency.

    The frequency range is in Hz. Frequency points seed a logarithmic
    search; waveform points check polarity within constant-drive segments.
    Frequency tolerance is relative. Disable stability only to skip computing
    the return map, not the waveform check.
    """

    backend: Backend = "cpu"
    frequency_range_hz: tuple[float, float] = (1e3, 1e6)
    frequency_points: int = 256
    frequency_rtol: float = 1e-12
    waveform_points: int = 96
    stability: bool = True

    def __post_init__(self):
        band = real(self.frequency_range_hz, "frequency_range_hz")
        if band.shape != (2,) or not 0 < band[0] < band[1]:
            raise ValueError("expected a positive increasing frequency range")
        object.__setattr__(self, "frequency_range_hz", tuple(band.tolist()))
        if index(self.frequency_points) < 2 or index(self.waveform_points) < 2:
            raise ValueError("need at least two points per grid")
        tol = scalar(self.frequency_rtol, "frequency_rtol")
        if not 4 * np.finfo(float).eps <= tol <= 1e-5:
            raise ValueError("frequency_rtol must be between 4 eps and 1e-5")
        object.__setattr__(self, "frequency_rtol", tol)
        if not isinstance(self.stability, bool):
            raise TypeError("stability must be boolean")

    def solve(self, loop: Loop | list[Loop], duty: ArrayLike = 0.5) -> tuple[Cycle, ...] | CycleBatch:
        """Return all detected modes at each circuit and duty in (0, 1).

        A scalar circuit and scalar duty return a tuple, possibly empty.
        Collections form a Cartesian product with circuit first and duty
        second. Singleton collections retain their axis.
        """
        one = isinstance(loop, Loop)
        rows = self._solve([loop] if one else list(loop), duty)
        if one:
            rows = rows[0]
        return rows[..., 0] if np.ndim(duty) == 0 else rows

    def _solve(self, loops: list[Loop], duties: ArrayLike = 0.5) -> CycleBatch:
        """One sweep per circuit, with a common duty axis. Device work spans all rows."""
        device = backend(self.backend)
        h = np.atleast_1d(real(duties, "duties"))
        if h.ndim != 1 or np.any((h <= 0) | (h >= 1)):
            raise ValueError("expected duties in (0, 1)")
        duties = h.tolist()
        results = []
        rejected = np.zeros((len(loops), len(duties)), int)
        jobs, keys = [], []
        base = np.geomspace(*self.frequency_range_hz, self.frequency_points)
        # A complementary duty swaps the event maps AB and BA. The spectrum
        # and gain are unchanged, the offset changes sign. Preserve input order.
        mirrors = {}
        if len(duties) > 1:
            order = np.argsort(h)
            for j, k in zip(order, order[::-1]):
                if h[j] > 0.5 and h[k] < 0.5 and abs((1 - h[j]) - h[k]) <= 2e-15 * h[k]:
                    mirrors[int(j)] = int(k)
        prepared = {}
        for i, loop in enumerate(loops):
            results.append([()] * len(duties))
            if not loop.poles.size:
                continue
            key = id(loop._system)
            if key not in prepared:
                prepared[key] = _diagonal(loop._system), _grid(loop, self.frequency_range_hz, base)
            diagonal, full = prepared[key]
            if diagonal is None and not loop.delay and _identical_edges(loop._system):
                continue
            for j, duty in enumerate(duties):
                if j in mirrors and isinstance(loop._system, Modes):
                    continue
                grid = full
                if loop.delay:
                    limit = min(duty, 1 - duty) / loop.delay
                    if limit <= full[0]:
                        continue
                    if limit <= full[-1]:
                        grid = np.append(full[full < limit], np.nextafter(limit, 0.0))
                jobs.append(Scan(diagonal, loop.delay, duty, grid, loop._system))
                keys.append((i, j))
        retry_jobs, retry_keys = [], []
        roots = device.roots(jobs, self.frequency_rtol)
        for job, (i, j), found in zip(jobs, keys, roots, strict=True):
            cycles, bad = self._cycles(loops[i], job.duty, *found)
            if bad and job.diagonal is not None and not isinstance(job.system, Modes):
                # Rescan whole suspect rows together, not one GPU launch per bad root.
                retry_jobs.append(job._replace(diagonal=None))
                retry_keys.append((i, j))
            else:
                results[i][j], rejected[i, j] = cycles, bad
        if retry_jobs:
            retries = device.roots(retry_jobs, self.frequency_rtol)
            for (i, j), found in zip(retry_keys, retries, strict=True):
                results[i][j], rejected[i, j] = self._cycles(loops[i], duties[j], *found)
        if mirrors:
            for i, (loop, row) in enumerate(zip(loops, results, strict=True)):
                if isinstance(loop._system, Modes):
                    for j, k in mirrors.items():
                        rejected[i, j] = rejected[i, k]
                        row[j] = tuple(
                            Cycle(duties[j], p.frequency_hz, -p.dc_input, p.dc_gain, loop, p.multipliers)
                            for p in row[k]
                        )
        return CycleBatch(results, len(duties), rejected)

    def _cycles(self, loop, duty, frequencies, bad):
        """Accepted cycles and the running count of numerically unusable samples or roots."""
        cycles = []
        for f in frequencies:
            try:
                cycle = self._cycle(loop, duty, f)
            except (_periodic.EdgeMismatch, np.linalg.LinAlgError):
                # One bad candidate says nothing about other modes, duties or circuits.
                bad += 1
                continue
            if cycle is not None:
                cycles.append(cycle)
        return tuple(cycles), bad

    def _cycle(self, loop, h, f):
        m, delay = loop._system, loop.delay
        if delay >= min(h, 1 - h) / f:
            return None
        args = (m, h, 1 / f, delay, self.waveform_points, self.stability)
        if isinstance(m, Modes):
            result = _modal.orbit(*args)
            if result is None:
                return None
            dc, derivative, jac = result
            state = loop
        else:
            result = _periodic.orbit(*args, self.frequency_rtol)
            if result is None:
                return None
            rise, dc, derivative, jac = result
            bias = _periodic.bias(m, 2 * h - 1, 0.0 if h == 0.5 else dc)
            if bias is None:
                state = None
            else:
                offset, drive = bias
                rise = (rise + offset) * m.scale
                pending = np.array([delay]) if delay else np.empty(0)
                # An undelayed feedthrough jump leaves the threshold at once.
                on_edge = bool(delay) or not m.d
                state = State(loop, rise, -1 if delay else 1, drive, pending, on_edge=on_edge)
        multipliers = np.linalg.eigvals(jac) if state is not None and self.stability else None
        return Cycle(
            h,
            f,
            0.0 if h == 0.5 else float(dc),
            float(2 / derivative) if derivative else np.nan,
            state,
            multipliers,
        )
