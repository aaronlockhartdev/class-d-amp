"""Slow-modulation bridge estimates on a caller-selected periodic branch."""

from collections import defaultdict

import numpy as np
from numba import njit
from scipy.fft import next_fast_len
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from socd.sim.model import Matrix, real

from . import _slew
from .distortion import Distortion, DistortionBatch, pair, single


@njit(cache=True, nogil=True)
def _residual(count, bins, omega, amplitude, knots, coefficients):
    """Evaluate all seven cubic terms in one pass without a row × sample × term tensor."""
    out = np.empty((len(amplitude), count))
    for i in range(len(amplitude)):
        for j in range(count):
            m = speed = acc = jerk = 0.0
            phase = 2 * np.pi * j / count
            for k in range(amplitude.shape[1]):
                angle = bins[i, k] * phase
                sn, cs = np.sin(angle), np.cos(angle)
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
    return out


class DistortionModel:
    """Predict bridge distortion from an ordered, stable branch of one loop.

    Supply four or more cycles with strictly increasing duties, including
    exactly 0.5. Each must have a finite positive gain. The model predicts
    neither mode capture nor the filtered output waveform.
    """

    def __init__(self, cycles):
        cycles = tuple(cycles)
        duties = np.array([c.duty for c in cycles])
        if len(cycles) < 4 or np.any(np.diff(duties) <= 0) or 0.5 not in duties:
            raise ValueError("provide at least four increasing duty samples including idle")
        if any(c.stable is not True or not np.isfinite(c.dc_gain) or c.dc_gain <= 0 for c in cycles):
            raise ValueError("need stable cycles with positive finite gains")
        self.loop = cycles[0].state.loop
        if any(c.state.loop is not self.loop for c in cycles):
            raise ValueError("cycles must belong to the same loop")
        frequencies = np.array([c.frequency_hz for c in cycles])
        self.min_frequency_hz = frequencies.min()
        self._m = 2 * duties - 1
        idle = np.searchsorted(self._m, 0.0)
        slopes = 1 / np.array([c.dc_gain for c in cycles])
        self._k = slopes[idle]
        dc = np.array([c.dc_input for c in cycles])
        # Move linear terms into the closed-loop denominator before projecting small products.
        curve = CubicHermiteSpline(self._m, dc - self._k * self._m, slopes - self._k)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            coeff = _slew.coefficients(self.loop, duties, frequencies)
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
            if line.hz.max() >= self.min_frequency_hz / 2:
                results[i] = Distortion(
                    line.hz, np.full(len(line.bins), np.nan), line.products, "carrier_band"
                )
            else:
                count = next_fast_len(max(1024, 16 * int(max(line.bins))), real=True)
                groups[count, len(line.bins)].append(i)
        for (count, _), ids in groups.items():
            # Bound FFT scratch even for fine common periods of two close tones.
            size = max(1, (1 << 20) // count)
            for j in range(0, len(ids), size):
                ix = ids[j : j + size]
                estimates = self._estimate([lines[k] for k in ix], drive is not None, count, limit)
                for k, r in zip(ix, estimates, strict=True):
                    results[k] = r
        return DistortionBatch(results, shape) if shape else results[0]

    def _input(self, s):
        # The drive enters the comparator directly or via its own undelayed port.
        m = self.loop._system
        if not isinstance(m, Matrix) or m.measurement is None:
            return 1.0
        state = np.linalg.solve(s[:, None, None] * np.eye(len(m.b)) - m.a, m.input_b)
        return -m.input_d - np.sum(state * m.c, axis=-1)

    def _estimate(self, lines, from_drive, count, limit):
        hz = np.stack([line.hz for line in lines])
        bins = np.stack([line.bins for line in lines])
        amplitude = np.stack([line.drive for line in lines]).astype(complex)
        n = amplitude.shape[1]
        unique, inverse = np.unique(hz, return_inverse=True)
        s = 2j * np.pi * unique
        denominator = (self.loop.response(unique) + self._k + self._linear @ np.array([s, s**2, s**3]))[
            inverse
        ]
        omega = 2 * np.pi * hz[:, :n]
        peaks = np.full(hz.shape, np.nan)
        reasons = np.full(len(lines), "drive_unresolved", dtype="U16")
        active = np.arange(len(lines))
        if from_drive:
            carrier, idx = np.unique(hz[:, :n], return_inverse=True)
            path = np.broadcast_to(self._input(2j * np.pi * carrier), carrier.shape)
            target = path[idx] * amplitude
            missing = ~np.all(np.isfinite(target) & (abs(target) > 0), axis=1)
            reasons[missing] = "missing_carrier"
            valid = np.all(np.isfinite(denominator[:, :n]) & (abs(denominator[:, :n]) > 0), axis=1)
            active = np.flatnonzero(valid & ~missing)
            amplitude[active] = target[active] / denominator[active, :n]

        # Balance complex fundamentals. Only unfinished rows enter the next FFT.
        for _ in range(20):
            outside = abs(amplitude[active]).sum(axis=1) > limit + 1e-15
            if not from_drive and outside.any():
                raise ValueError("duty sweep must cover the full requested modulation")
            reasons[active[outside]] = "modulation_range"
            active = active[~outside]
            if not len(active):
                break
            residual = _residual(count, bins[active], omega[active], amplitude[active], self._m, self._coeff)
            # Multiply by i to convert Fourier coefficients to sine phasors.
            response = (2j / count) * np.take_along_axis(np.fft.rfft(residual), bins[active], axis=1)
            if from_drive:
                updated = (target[active] - response[:, :n]) / denominator[active, :n]
                done = np.all(abs(updated - amplitude[active]) <= 1e-10 * abs(amplitude[active]), axis=1)
            else:
                done = np.ones(len(active), bool)
            ids = active[done]
            peaks[ids, :n] = abs(amplitude[ids])
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                peaks[ids, n:] = abs(response[done, n:] / denominator[ids, n:])
            if not np.isfinite(peaks[ids]).all():
                raise ArithmeticError("nonfinite predicted amplitude")
            reasons[ids] = ""
            if not from_drive or done.all():
                break
            active = active[~done]
            amplitude[active] = updated[~done]
        return [
            Distortion(hz[i], peaks[i], line.products, str(reasons[i]) or None)
            for i, line in enumerate(lines)
        ]
