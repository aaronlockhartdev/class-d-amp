"""Frequency selection and validation shared by switching measurements and bridge predictions."""

from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from operator import index
from typing import NamedTuple

import numpy as np

from socd.sim import Status, Switching, Tone
from socd.sim._batch import ResultBatch, column, offsets
from socd.sim.model import positive, real, scalar

from ._windows import Windows
from .operating import Branch, ModeCheck, ModeCheckBatch, ModeStatus, _check
from .spectrum import _spectrum, check_signal

# Bandwidth limits are inclusive. Forgive the rounding of a line computed as n * f.
_INCLUSIVE = 1 + 1e-12


class _Lines(NamedTuple):
    base: float
    bins: np.ndarray  # Excitation first, then the lines to include in the ratio.
    drive: np.ndarray
    products: np.ndarray | None = None

    @property
    def hz(self):
        return self.base * self.bins


def single(frequency, amplitude, harmonics, bandwidth):
    f = positive(frequency, "frequency_hz")
    count = index(harmonics)
    if bandwidth is not None:
        count = int(min(count, positive(bandwidth, "bandwidth_hz") / f * _INCLUSIVE))
    if count < 2:
        raise ValueError("include at least the fundamental and second harmonic")
    return _Lines(f, np.arange(1, count + 1), np.array([positive(amplitude, "amplitude")]))


def pair(frequency, amplitude, order, bandwidth):
    frequencies = real(frequency, "frequency_hz")
    if frequencies.shape != (2,):
        raise ValueError("expected two frequencies")
    low, high = frequencies
    if not 0 < low < high:
        raise ValueError("expected two increasing positive frequencies")
    drive = real(amplitude, "amplitude")
    if drive.shape != (2,) or np.any(drive <= 0):
        raise ValueError("supply two positive peak amplitudes")
    order = index(order)
    if not 2 <= order <= 9:
        raise ValueError("IMD order must be between 2 and 9")
    limit = np.inf if bandwidth is None else positive(bandwidth, "bandwidth_hz") * _INCLUSIVE
    ratio = Fraction(low / high).limit_denominator(10_000)
    a, b = ratio.as_integer_ratio()
    base = high / b
    if a == b or abs(base * a - low) > 1e-12 * low:
        raise ValueError("tones must share a period of at most 10000 high-tone cycles")
    # Integer bins make coincident mixed products and ordinary harmonics explicit.
    harmonics = {i * f for f in (a, b) for i in range(1, order + 1)}
    lines = {}
    for i in range(1, order):
        for j in range(1, order + 1 - i):
            for m in (i, -i):
                k = m * a + j * b
                if abs(k) * base > limit:
                    continue
                if not k or abs(k) in harmonics or abs(k) in lines:
                    raise ValueError("overlapping products or harmonics: change tone ratio or order")
                lines[abs(k)] = (m, j) if k > 0 else (-m, -j)
    if not lines:
        raise ValueError("bandwidth excludes all mixed products")
    bins = sorted(lines)
    return _Lines(base, np.array([a, b, *bins]), drive, np.array([lines[k] for k in bins]))


@dataclass(frozen=True, eq=False)
class Distortion:
    """Peak amplitudes: fundamentals first, then the included products."""

    frequencies_hz: np.ndarray
    amplitudes: np.ndarray
    products: np.ndarray | None
    reason: str | None = None
    mode: ModeCheck | None = None
    status: Status | None = None
    sensitive: bool | None = None
    matrix_retry: bool | None = None
    method: str = "predicted"
    signal: str = "bridge"

    @property
    def valid(self):
        return self.reason is None

    @property
    def ratio(self):
        if not self.valid:
            return np.nan
        n = 1 if self.products is None else 2
        return np.linalg.norm(self.amplitudes[n:]) / np.linalg.norm(self.amplitudes[:n])

    @property
    def db(self):
        with np.errstate(divide="ignore"):
            return 20 * np.log10(self.ratio)


class DistortionBatch(ResultBatch):
    """Array summaries with exact, unpadded spectral lines on scalar indexing."""

    ratio = column("_ratio")
    reason = column("_reason")
    status = column("_status")
    sensitive = column("_sensitive")
    matrix_retry = column("_retry")
    mode = column("_mode")

    def __init__(self, rows, shape=None):
        if not rows:
            raise ValueError("expected at least one distortion result")
        super().__init__((len(rows),) if shape is None else shape)
        first = rows[0]
        self.method, self.signal = first.method, first.signal
        self._reason = np.array([r.reason or "" for r in rows])
        self._mode = self._status = self._sensitive = self._retry = None
        if first.mode is not None:
            self._mode = ModeCheckBatch([r.mode for r in rows])
            self._status = np.array([r.status for r in rows], dtype=int)
            self._sensitive = np.array([r.sensitive for r in rows])
            self._retry = np.array([r.matrix_retry for r in rows])
        self._bounds = offsets([r.amplitudes for r in rows])
        self._hz = np.concatenate([r.frequencies_hz for r in rows])
        self._peaks = np.concatenate([r.amplitudes for r in rows])
        self._products = None
        n = 1
        if first.products is not None:
            n = 2
            self._products = np.concatenate([r.products for r in rows])
        starts = self._bounds[:-1]
        squares = self._peaks**2
        carriers = starts[:, None] + np.arange(n)
        power = squares[carriers].sum(axis=1)
        squares[carriers] = 0
        self._ratio = np.sqrt(np.add.reduceat(squares, starts) / power)

    @property
    def valid(self):
        return self.reason == ""

    @property
    def db(self):
        with np.errstate(divide="ignore"):
            return 20 * np.log10(self.ratio)

    def _lines(self, values):
        # Padding is only needed on explicit rectangular export of unequal spectra.
        widths = np.diff(self._bounds)
        if widths.min() == widths.max():
            return values.reshape(len(widths), -1)[self._indices]
        widths = widths[self._indices]
        j = np.arange(widths.max(initial=0))
        indices = self._bounds[self._indices][..., None] + j
        return np.where(j < widths[..., None], values[np.minimum(indices, len(values) - 1)], np.nan)

    @property
    def frequencies_hz(self):
        return self._lines(self._hz)

    @property
    def amplitudes(self):
        return self._lines(self._peaks)

    @classmethod
    def _concat(cls, parts):
        shape = (sum(map(len, parts)), *parts[0].shape[1:])
        return cls([part[i] for part in parts for i in np.ndindex(part.shape)], shape)

    def _item(self, i):
        a, b = self._bounds[i : i + 2]
        products = None if self._products is None else self._products[a - 2 * i : b - 2 * (i + 1)]
        return Distortion(
            self._hz[a:b],
            self._peaks[a:b],
            products,
            str(self._reason[i]) or None,
            None if self._mode is None else self._mode[i],
            None if self._status is None else Status(self._status[i]),
            None if self._sensitive is None else bool(self._sensitive[i]),
            None if self._retry is None else bool(self._retry[i]),
            self.method,
            self.signal,
        )


def _measure(trace, branch, mode_rtol, signal, start_s, select, order, bandwidth):
    windows = Windows(trace, start_s)
    check_signal(windows.rows, signal)
    modes = _check(windows, branch, mode_rtol)
    n = 1 if select is single else 2
    groups = defaultdict(list)
    results = [None] * len(modes)
    plans = {}
    tapers = {}
    for i, (t, mode) in enumerate(zip(windows.rows, modes, strict=True)):
        tones = t.initial_state.tones
        if len(tones) != n:
            raise ValueError("THD requires one input tone" if n == 1 else "IMD requires two input tones")
        key = tuple(sorted((a.frequency_hz, abs(a.amplitude)) for a in tones))
        if key not in plans:
            plans[key] = (
                single(*key[0], order, bandwidth)
                if n == 1
                else pair(*zip(*key, strict=True), order, bandwidth)
            )
        lines = plans[key]
        start = windows.start[i]
        reason = None
        if not windows.complete[i]:
            reason = "incomplete"
        elif t.numerically_uncertain:
            reason = "numerically_uncertain"
        elif mode.status is ModeStatus.DUTY_RANGE:
            reason = "duty_range"
        elif not mode.on_branch:
            reason = "mode"
        elif len(t._steps) > 1 and t._steps[-1, 0] > start:
            reason = "drive_step"
        elif lines.hz.max() >= mode.median_frequency_hz / 2:
            reason = "carrier_band"
        else:
            count = (t.duration_s - start) * lines.base
            cycles = round(count)
            if cycles < 2 or abs(count - cycles) * max(lines.bins) > 1e-8:
                reason = "incoherent_window"
            else:
                key = cycles, tuple(lines.bins)
                if key not in tapers:
                    # Odd offsets at two periods avoid neighboring coherent products.
                    shifts = [-3, -1, 0, 1, 3] if cycles == 2 else [-2, -1, 0, 1, 2]
                    bins = cycles * lines.bins[:, None] + shifts
                    tapers[key] = np.unique(bins, return_inverse=True)
                unique, inverse = tapers[key]
                groups[cycles == 2, len(lines.bins), len(unique)].append((i, unique, inverse))
        results[i] = Distortion(
            lines.hz,
            np.full(len(lines.bins), np.nan),
            lines.products,
            reason,
            mode,
            t.status,
            t.sensitive,
            t.matrix_retry,
            "measured",
            signal,
        )

    for (two, _, _), group in groups.items():
        weights = [1 / 16, -9 / 16, 1.0, -9 / 16, 1 / 16] if two else [1 / 6, -2 / 3, 1.0, -2 / 3, 1 / 6]
        indices, frequencies, mapping = zip(*group, strict=True)
        ids = np.asarray(indices)
        duration = windows.end[ids] - windows.start[ids]
        spectrum = _spectrum(windows, ids, np.stack(frequencies) / duration[:, None], signal)
        peaks = 2 * abs(spectrum[np.arange(len(ids))[:, None, None], np.stack(mapping)] @ weights)
        missing = ~np.isfinite(peaks).all(axis=1) | (
            peaks[:, :n].min(axis=1) <= 64 * np.finfo(float).eps * peaks.max(axis=1)
        )
        for j, i in enumerate(ids):
            if missing[j]:
                results[i] = replace(results[i], reason="missing_carrier")
            else:
                results[i].amplitudes[:] = peaks[j]
    return results[0] if windows.scalar else DistortionBatch(results)


def measure_thd(
    trace,
    branch,
    *,
    start_s=0.0,
    signal="output",
    harmonics=5,
    bandwidth_hz=None,
    mode_rtol=0.2,
) -> Distortion | DistortionBatch:
    """Measure harmonics 2 through harmonics (inclusive) relative to one fundamental.

    Pass a trace or trace sequence, the expected Branch (several are matched
    by circuit) and a scalar start time in seconds or one per trace. The
    bandwidth limits included lines. See check_mode for mode_rtol.
    Use signal="bridge" for circuits without a measurement port.
    """
    return _measure(trace, branch, mode_rtol, signal, start_s, single, harmonics, bandwidth_hz)


def measure_imd(
    trace, branch, *, start_s=0.0, signal="output", order=3, bandwidth_hz=None, mode_rtol=0.2
) -> Distortion | DistortionBatch:
    """Measure distinct mixed products relative to both measured fundamentals in RSS.

    Pass two simultaneous tones per trace, the expected Branch (several are
    matched by circuit) and optional per-row start times. Order is total absolute mixing order
    (2–9); bandwidth limits products only. Ambiguous overlaps raise ValueError.
    """
    return _measure(trace, branch, mode_rtol, signal, start_s, pair, order, bandwidth_hz)


def thd_sweep(
    branch,
    frequencies_hz,
    amplitude,
    *,
    settle_s,
    cycles=4,
    switching=None,
    signal="output",
    harmonics=5,
    bandwidth_hz=None,
    mode_rtol=0.2,
):
    """Simulate independent tones and measure the requested final periods after settling.

    Supply one branch or a collection (one per circuit) and a shared frequency
    vector. Every run starts from the branch's idle cycle. The result has shape
    (F,) or (N,F), in original order. Pass a Switching instance to choose the device.
    """
    one = isinstance(branch, Branch)
    branches = [branch] if one else list(branch)
    if not branches or not all(isinstance(b, Branch) for b in branches):
        raise TypeError("expected a Branch or a nonempty collection of branches")
    f = np.atleast_1d(real(frequencies_hz, "frequencies_hz"))
    if switching is None:
        switching = Switching()
    settle = scalar(settle_s, "settle_s")
    amplitude = positive(amplitude, "amplitude")
    cycles = index(cycles)
    if f.ndim != 1 or np.any(f <= 0) or cycles < 2 or settle < 0:
        raise ValueError("need positive frequencies, at least two cycles and nonnegative settling")
    results = [None] * (len(branches) * len(f))
    _, octaves = np.frexp(f)
    for octave in np.unique(octaves):
        ids = np.tile(np.flatnonzero(octaves == octave), len(branches))
        circuits = np.repeat(np.arange(len(branches)), len(ids) // len(branches))
        duration = settle + cycles / min(f[ids])
        tones = [(Tone(f[i], amplitude),) for i in ids]
        traces = switching.run(
            [branches[k].loop for k in circuits],
            duration=duration,
            initial=[branches[k].idle for k in circuits],
            tones_by_row=tones,
        )
        measured = measure_thd(
            traces,
            branches,
            start_s=duration - cycles / f[ids],
            signal=signal,
            harmonics=harmonics,
            bandwidth_hz=bandwidth_hz,
            mode_rtol=mode_rtol,
        )
        for i, r in zip(circuits * len(f) + ids, measured, strict=True):
            results[i] = r
    return DistortionBatch(results, (len(f),) if one else (len(branches), len(f)))
