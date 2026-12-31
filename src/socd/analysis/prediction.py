"""Slow-modulation bridge estimates on a caller-selected periodic branch."""

from collections import defaultdict
from functools import cache

import numpy as np
from numba import njit
from scipy.fft import next_fast_len
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from socd.sim._batch import parallel
from socd.sim.model import Matrix, real

from . import _slew
from .distortion import Distortion, DistortionBatch, pair, single
from .operating import Branch

# Products up to this total order modulate the bridge themselves and shift one another.
_COUPLED_ORDER = 5


@cache
def _coupled(tones, selected, limit):
    """Odd products to balance besides the reported lines. Even ones vanish by symmetry."""
    a, *rest = tones
    b = rest[0] if rest else 0
    span = range(-_COUPLED_ORDER, _COUPLED_ORDER + 1)
    products = {
        abs(i * a + j * b)
        for i in span
        for j in (span if rest else (0,))
        if (i + j) % 2 and abs(i) + abs(j) <= _COUPLED_ORDER
    }
    return np.array(sorted(k for k in products - set(selected) if 0 < k < limit), dtype=int)


@njit(cache=True, nogil=True)
def _residual(sine, cosine, bins, omega, amplitude, knots, coefficients, out, start, stop):
    """Evaluate all seven cubic terms in one pass without a row × sample × term tensor."""
    count = len(sine)
    position = np.empty(bins.shape[1], np.int64)
    for i in range(start, stop):
        position[:] = 0
        for j in range(count):
            m = speed = acc = jerk = 0.0
            for k in range(amplitude.shape[1]):
                # Integer phases index one shared period exactly.
                sn, cs = sine[position[k]], cosine[position[k]]
                position[k] += bins[i, k]
                if position[k] >= count:
                    position[k] -= count
                v, w = amplitude[i, k], omega[i, k]
                y = v.real * sn + v.imag * cs
                dy = w * (v.real * cs - v.imag * sn)
                m += y
                speed += dy
                acc -= w * w * y
                jerk -= w * w * dy
            interval = min(len(knots) - 2, max(0, np.searchsorted(knots, m) - 1))
            c = coefficients[interval]
            x = m - knots[interval]
            terms = (1.0, speed, acc, speed**2, jerk, speed * acc, speed**3)
            value = 0.0
            for k in range(7):
                value += (((c[0, k] * x + c[1, k]) * x + c[2, k]) * x + c[3, k]) * terms[k]
            out[i, j] = value


class DistortionModel:
    """Predict bridge distortion along one branch.

    Every cycle of the branch needs a finite positive gain. The model predicts
    neither mode capture nor the filtered output waveform.
    """

    def __init__(self, branch: Branch):
        if not isinstance(branch, Branch):
            raise TypeError("expected a Branch")
        cycles, duties = branch.cycles, branch.duty
        if any(not np.isfinite(c.dc_gain) or c.dc_gain <= 0 for c in cycles):
            raise ValueError("need positive finite gains")
        self.branch = branch
        self._m = 2 * duties - 1
        idle = np.searchsorted(self._m, 0.0)
        slopes = 1 / np.array([c.dc_gain for c in cycles])
        self._k = slopes[idle]
        dc = np.array([c.dc_input for c in cycles])
        # Move linear terms into the closed-loop denominator before projecting small products.
        curve = CubicHermiteSpline(self._m, dc - self._k * self._m, slopes - self._k)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            coeff = _slew.coefficients(branch.loop, duties, branch.frequency_hz)
        self._linear = coeff[idle, [0, 1, 3]]
        coeff[:, [0, 1, 3]] -= self._linear
        slew = CubicSpline(self._m, coeff)
        self._coeff = np.ascontiguousarray(
            np.concatenate((curve.c[:, :, None], slew.c), axis=2).transpose(1, 0, 2)
        )

    def predict_thd(
        self, frequency_hz, *, drive=None, modulation=None, harmonics=5, bandwidth_hz=None
    ) -> Distortion | DistortionBatch:
        """Supply either input drive peaks or desired bridge fundamental peaks."""
        return self._predict(single, frequency_hz, drive, modulation, harmonics, bandwidth_hz)

    def predict_imd(
        self, frequencies_hz, *, drive=None, modulation=None, order=3, bandwidth_hz=None
    ) -> Distortion | DistortionBatch:
        """Two zero-phase input sines or target modulation sines. Last axis is the tone pair."""
        return self._predict(pair, frequencies_hz, drive, modulation, order, bandwidth_hz)

    def _predict(self, select, frequencies, drive, modulation, order, bandwidth):
        if (drive is None) == (modulation is None):
            raise ValueError("supply exactly one of drive or modulation")
        f = real(frequencies, "frequency_hz")
        a = real(modulation if drive is None else drive, "amplitude")
        if select is pair and (f.shape[-1:] != (2,) or a.shape[-1:] != (2,)):
            raise ValueError("expected pairs of frequencies and amplitudes")
        f, a = np.broadcast_arrays(f, a)
        shape = f.shape[:-1] if select is pair else f.shape

        lines = [select(f[i], a[i], order, bandwidth) for i in np.ndindex(shape)]
        groups = defaultdict(list)
        results = [None] * len(lines)
        limit = min(-self._m[0], self._m[-1])
        for i, line in enumerate(lines):
            if line.hz.max() >= self.branch.min_frequency_hz / 2:
                results[i] = Distortion(
                    line.hz, np.full(len(line.bins), np.nan), line.products, "carrier_band"
                )
            else:
                n = len(line.drive)
                bins = tuple(line.bins.tolist())
                extra = _coupled(bins[:n], bins, self.branch.min_frequency_hz / 2 / line.base)
                highest = max(16 * max(bins), 4 * max(extra, default=0))
                count = next_fast_len(max(1024, highest), real=True)
                groups[count, len(bins), len(extra)].append((i, np.concatenate((line.bins, extra))))
        for (count, shown, _), group in groups.items():
            # Bound FFT scratch even for fine common periods of two close tones.
            size = max(1, (1 << 20) // count)
            for j in range(0, len(group), size):
                ix, bins = zip(*group[j : j + size], strict=True)
                rows = [lines[k] for k in ix]
                estimates = self._estimate(rows, np.stack(bins), shown, drive is not None, count, limit)
                for k, r in zip(ix, estimates, strict=True):
                    results[k] = r
        return DistortionBatch(results, shape) if shape else results[0]

    def _input(self, s):
        # The drive enters the comparator directly or via its own undelayed port.
        m = self.branch.loop._system
        if not isinstance(m, Matrix) or m.measurement is None:
            return 1.0
        state = np.linalg.solve(s[:, None, None] * np.eye(len(m.b)) - m.a, m.input_b)
        return -m.input_d - np.sum(state * m.c, axis=-1)

    def _estimate(self, lines, bins, shown, from_drive, count, limit):
        """Balance every line of bins. The first ones are the carriers, `shown` of them are reported."""
        hz = np.array([line.base for line in lines])[:, None] * bins
        amplitude = np.zeros(hz.shape, complex)
        n = len(lines[0].drive)
        amplitude[:, :n] = [line.drive for line in lines]
        unique, inverse = np.unique(hz, return_inverse=True)
        s = 2j * np.pi * unique
        denominator = (
            self.branch.loop.response(unique) + self._k + self._linear @ np.array([s, s**2, s**3])
        )[inverse]
        omega = 2 * np.pi * hz
        phase = 2 * np.pi * np.arange(count) / count
        tables = np.sin(phase), np.cos(phase)
        peaks = np.full((len(lines), shown), np.nan)
        reasons = np.full(len(lines), "drive_unresolved", dtype="U16")
        active = np.arange(len(lines))
        solvable = np.all(np.isfinite(denominator) & (abs(denominator) > 0), axis=1)
        if from_drive:
            carrier, idx = np.unique(hz[:, :n], return_inverse=True)
            path = np.broadcast_to(self._input(2j * np.pi * carrier), carrier.shape)
            target = path[idx] * amplitude[:, :n]
            missing = ~np.all(np.isfinite(target) & (abs(target) > 0), axis=1)
            reasons[missing] = "missing_carrier"
            active = np.flatnonzero(solvable & ~missing)
            amplitude[active, :n] = target[active] / denominator[active, :n]
        elif not solvable.all():
            raise ArithmeticError("singular loop response at a requested line")

        # Balance carriers and products together. Only unfinished rows enter the next FFT.
        for _ in range(40):
            outside = abs(amplitude[active, :n]).sum(axis=1) > limit + 1e-15
            if not from_drive and outside.any():
                raise ValueError("duty sweep must cover the full requested modulation")
            reasons[active[outside]] = "modulation_range"
            active = active[~outside]
            if not len(active):
                break
            residual = np.empty((len(active), count))
            args = *tables, bins[active], omega[active], amplitude[active], self._m, self._coeff, residual
            parallel(lambda a, b, args=args: _residual(*args, a, b), len(active))
            # Multiply by i to convert Fourier coefficients to sine phasors.
            response = (2j / count) * np.take_along_axis(np.fft.rfft(residual), bins[active], axis=1)
            old = amplitude[active]
            new = -response / denominator[active]
            new[:, :n] = new[:, :n] + target[active] / denominator[active, :n] if from_drive else old[:, :n]
            carrier = abs(old[:, :n]).min(axis=1)
            products = np.linalg.norm(new[:, n:], axis=1)
            # Products can be nine orders below the carrier. Judge them on their own scale.
            done = np.all(abs(new - old)[:, :n] <= 1e-10 * abs(old[:, :n]), axis=1)
            done &= np.linalg.norm((new - old)[:, n:], axis=1) <= 1e-7 * products + 1e-15 * carrier
            amplitude[active] = new
            ids = active[done]
            peaks[ids] = abs(new[done, :shown])
            reasons[ids] = ""
            active = active[~done]
            if not len(active):
                break
        return [
            Distortion(line.hz, peaks[i], line.products, str(reasons[i]) or None)
            for i, line in enumerate(lines)
        ]
