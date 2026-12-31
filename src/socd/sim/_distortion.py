"""Coherent single- and two-tone bridge prediction and switched output measurement."""
from fractions import Fraction
from functools import lru_cache
from math import ceil
from operator import index
from typing import NamedTuple

import numpy as np
from scipy.fft import next_fast_len
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from ._backends.cpu.transient import run
from ._rational import response
from ._transient import _positive
from .results import Distortion, Intermodulation, TransientStatus
from .settings import _band, _real_array


class _Lines(NamedTuple):
    base: float
    bins: np.ndarray  # Excitation first, then the lines to include in the ratio.
    drive: np.ndarray
    products: np.ndarray | None = None

    @property
    def hz(self):
        return self.base * self.bins

    def result(self, peaks, rates=None, gaps=None):
        if self.products is None:
            return Distortion(self.hz, peaks, rates, gaps)
        return Intermodulation(self.hz, peaks, self.products, rates, gaps)


def single(frequency, amplitude, harmonics, bandwidth):
    f = _positive(frequency, "frequency_hz")
    count = index(harmonics)
    if bandwidth is not None:
        count = int(min(count, _positive(bandwidth, "bandwidth_hz") / f))
    if count < 2:
        raise ValueError("include at least the fundamental and second harmonic")
    return _Lines(f, np.arange(1, count + 1), np.array([_positive(amplitude, "amplitude")]))


def pair(frequency, amplitude, order, bandwidth):
    low, high = _band(frequency, "frequency_hz")
    drive = _real_array(amplitude, "amplitude")
    if drive.shape != (2,) or np.any(drive <= 0):
        raise ValueError("supply two positive peak amplitudes")
    order = index(order)
    if not 2 <= order <= 9:
        raise ValueError("IMD order must be between 2 and 9")
    limit = np.inf if bandwidth is None else _positive(bandwidth, "bandwidth_hz")
    ratio = Fraction(low / high).limit_denominator(10_000)
    a, b = ratio.as_integer_ratio()
    base = high / b
    if a == b or abs(base*a - low) > 1e-12*low:
        raise ValueError("tones must share a period of at most 10000 high-tone cycles")
    # Integer bins make coincident mixed products and ordinary harmonics explicit.
    harmonics = {i*f for f in (a, b) for i in range(1, order+1)}
    lines = {}
    for i in range(1, order):
        for j in range(1, order+1-i):
            for m in (i, -i):
                k = m*a + j*b
                if abs(k)*base > limit:
                    continue
                if not k or abs(k) in harmonics or abs(k) in lines:
                    raise ValueError("overlapping products or harmonics: change tone ratio or order")
                lines[abs(k)] = (m, j) if k > 0 else (-m, -j)
    if not lines:
        raise ValueError("bandwidth excludes all mixed products")
    bins = sorted(lines)
    return _Lines(base, np.array([a, b, *bins]), drive, np.array([lines[k] for k in bins]))


def _stimulus(base, bins, drive):
    count = next_fast_len(max(1024, 16 * int(max(bins))), real=True)
    phase = 2*np.pi*np.arange(count)/count
    m, speed, acc, jerk = np.zeros((4, count))
    for v, k in zip(drive, bins[:len(drive)], strict=True):
        omega = 2*np.pi*base*k
        y, dy = v*np.sin(k*phase), v*omega*np.cos(k*phase)
        m += y
        speed += dy
        acc -= y*omega**2
        jerk -= dy*omega**2
    return m, np.stack((speed, acc, speed**2, jerk, speed*acc, speed**3))


@lru_cache(maxsize=32)
def _projection(grid, base, bins, drive):
    """Compose interpolation and the requested Fourier lines once per shared grid."""
    x = np.asarray(grid)
    m, terms = _stimulus(base, bins, drive)
    eye = np.eye(x.size)
    zeros = np.zeros_like(eye)
    basis = CubicSpline(x, eye)(m)

    def project(y):
        return (2/len(m))*np.fft.rfft(y, axis=0)[list(bins[len(drive):])]

    return np.stack([project(CubicHermiteSpline(x, eye, zeros)(m)),
                     project(CubicHermiteSpline(x, zeros, eye)(m)),
                     *(project(basis*t[:, None]) for t in terms)], axis=-1)


def estimate(result, lines):
    low, high = result.duty_range
    if lines.drive.sum() > min(1 - 2*low, 2*high - 1) + 1e-15:
        raise ValueError("characterized duty range must cover the sum of requested amplitudes")
    n = lines.drive.size
    s = 2j * np.pi * lines.hz[n:]
    sweep = result.sweep
    duties, inputs, gains = map(np.atleast_2d, (sweep.duties, sweep.dc_input, sweep.dc_gain))
    peaks = np.full((len(duties), lines.bins.size), np.nan)
    usable = np.atleast_1d(result.converged) & (lines.hz.max() < np.atleast_1d(result.min_frequency_hz)/2)
    usable &= ((gains > 0) | np.isnan(duties)).all(axis=1)
    usable &= (np.isfinite(result._slew).all(axis=-1) | np.isnan(duties)).all(axis=1)
    groups = {}
    for i in np.flatnonzero(usable):
        groups.setdefault(duties[i].tobytes(), []).append(i)
    if groups:
        feedback = response(s, *result._feedback)
    stimulus = None
    for rows in groups.values():
        width = np.isfinite(duties[rows[0]]).sum()
        x = 2*duties[rows[0], :width] - 1
        idle = np.searchsorted(x, 0.)
        dc, slopes = inputs[rows, :width], 1/gains[rows, :width]
        k = slopes[:, idle, None]
        coeff = result._slew[rows, :width]
        linear = coeff[:, idle][:, [0, 1, 3]]
        # Subtract the idle-linear terms at the knots to retain precision near a null.
        dc -= k*x
        slopes = slopes - k
        coeff[:, :, [0, 1, 3]] -= linear[:, None]
        if len(rows) >= 8 and width <= 128 and lines.bins.max() <= 256 and len(s) <= 32:
            weights = _projection(tuple(x), lines.base, tuple(lines.bins), tuple(lines.drive))
            values = np.concatenate((dc[..., None], slopes[..., None], coeff), axis=-1)
            products = np.einsum('ijk,ljk->il', values, weights)
        else:
            # Ragged grids and long common periods: avoid building a dense basis.
            if stimulus is None:
                stimulus = _stimulus(lines.base, lines.bins, lines.drive)
            m, terms = stimulus
            batch = max(1, 2**20 // len(m))
            products = np.empty((len(rows), len(s)), complex)
            for start in range(0, len(rows), batch):
                part = slice(start, start + batch)
                residual = CubicHermiteSpline(x, dc[part], slopes[part], axis=1)(m)
                slew = CubicSpline(x, coeff[part], axis=1)(m)
                residual += np.einsum('ijk,kj->ij', slew, terms)
                products[part] = (2/len(m)) * np.fft.rfft(residual)[:, lines.bins[n:]]
        denominator = feedback[rows] + k + np.einsum('ij,jk->ik', linear, [s, s**2, s**3])
        peaks[rows, :n] = lines.drive
        with np.errstate(divide='ignore', invalid='ignore'):
            peaks[rows, n:] = abs(products / denominator)
    return lines.result(peaks[0] if sweep.duties.ndim == 1 else peaks)


def _diagonal(model):
    """Stable modal basis, including states with zero bridge excitation."""
    if model.d or not model.b.size:
        return None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            poles, basis = np.linalg.eig(model.a)
            scale = np.ones(poles.size)
            if np.linalg.cond(basis) > 1e4:
                # Equilibrate the left and right eigenvectors in state coordinates.
                scale = np.sqrt(np.linalg.norm(basis, axis=1) / np.linalg.norm(np.linalg.inv(basis), axis=0))
                poles, basis = np.linalg.eig(model.a * scale / scale[:, None])
                if np.linalg.cond(basis) > 1e4:
                    return None
            if (poles.real >= 0).any():
                return None
            keep = poles.imag >= 0
            project = np.linalg.inv(basis)[keep] / scale
            basis *= scale[:, None]
            basis[:, poles.imag > 0] *= 2
            return poles[keep], project, basis[:, keep]
    except (FloatingPointError, np.linalg.LinAlgError):
        return None


def _drive(model, delay, state, omega, amplitude, duration, ramp, modes):
    # Evolve continuous oscillators alongside the circuit. A raised-cosine
    # onset adds two sidebands per sine during the ramp only.
    x, bridge, pending, phase = state
    if ramp:
        side = np.pi / duration
        frequencies = np.concatenate((omega, omega-side, omega+side))
        weights = np.concatenate((.5*amplitude, -.25*amplitude, -.25*amplitude))
        phases = np.tile(phase, 3)
    else:
        frequencies, weights, phases = omega, amplitude, phase
    if modes is not None:
        poles, project, basis = modes
        n = poles.size
        operator = np.r_[poles, 1j*frequencies]
        # Subtract the exact sinusoidal particular solution. Only the residual
        # sees bridge steps; restore the forced state at every segment boundary.
        forced = np.zeros((x.size, len(weights)), complex)
        if model.input_b.any():
            for j, w in enumerate(frequencies):
                forced[:, j] = weights[j] * np.linalg.solve(1j*w*np.eye(x.size) - model.a, model.input_b)
        oscillators = -1j*np.exp(1j*phases)
        c = np.r_[np.einsum('i,ij->j', model.c, basis),
                  np.einsum('i,ij->j', model.c, forced) + model.input_d * weights]
        residual = x - np.einsum('ij,j->i', forced, oscillators).real
        initial = np.r_[np.einsum('ij,j->i', project, residual), oscillators]
        equilibrium = np.r_[-np.einsum('ij,j->i', project, model.b) / poles, np.zeros(len(weights), complex)]
    else:
        n = model.b.size
        size = n + 2*len(weights)
        operator = np.zeros((size+2, size+2))
        operator[:n, :n] = model.a
        operator[:n, -2] = model.b
        operator[:n, n:size:2] = np.outer(model.input_b, weights)
        c = np.zeros(size)
        c[:n], c[n::2] = model.c, model.input_d * weights
        initial = np.empty(size)
        initial[:n] = x
        for j, w in enumerate(frequencies):
            k = n + 2*j
            operator[k, k+1], operator[k+1, k] = w, -w
            initial[k:k+2] = np.sin(phases[j]), np.cos(phases[j])
    status, t, final, output, _, _, switches, head, _, _ = run(
        operator, c, model.d, delay, initial, bridge, pending, np.zeros((1, 3)), duration, 1e-15, 1_000_000,
        # The ramp starts at the idle comparator crossing. Projection roundoff
        # must not schedule a second switch at the same time.
        equilibrium=equilibrium if modes is not None else None, on_edge=ramp and not model.d,
    )
    if status != TransientStatus.OK:
        if modes is not None:
            return _drive(model, delay, state, omega, amplitude, duration, ramp, None)
        raise ArithmeticError(f"tone simulation: {TransientStatus(status).name}")
    x = final[:n] if modes is None else (np.einsum('ij,j->i', basis, final[:n])
                                        + np.einsum('ij,j->i', forced, final[n:])).real
    return (x, output, switches[head:] - t, phase + omega*t), switches[:head]


def _spectrum(model, start, end, switches, lines, duration, cycles):
    # Integrate x' over a coherent window. The boundary term matters because
    # the carrier is asynchronous. Use a quartic taper at the endpoints.
    # Offsets must not hit another coherent line: at two cycles use odd bins.
    if cycles == 2:
        offsets, window = [-3, -1, 0, 1, 3], [1/16, -9/16, 1., -9/16, 1/16]
    else:
        offsets, window = [-2, -1, 0, 1, 2], [1/6, -2/3, 1., -2/3, 1/6]
    bins = cycles*lines.bins[:, None] + offsets
    s = 2j*np.pi*bins/duration
    x, bridge, _, phase = start
    reference = np.zeros_like(s)
    reference[:lines.drive.size, 2] = -.5j*duration*lines.drive*np.exp(1j*phase)
    edges = np.r_[0., switches, duration]
    levels = bridge * (-1.)**np.arange(len(edges)-1)
    jumps = np.r_[levels[0], np.diff(levels), -levels[-1]]
    rotation = np.exp(-2j*np.pi*edges/duration)
    side = rotation**offsets[-1]
    weights = np.stack([side.conj(), rotation.conj(), np.ones_like(side), rotation, side]) * jumps
    u = np.empty_like(s)
    for i, center in enumerate(s[:, 2]):
        u[i] = np.sum(weights * np.exp(-center*edges), axis=1) / s[i]
    cy, du, dr = model.measurement[:-2], *model.measurement[-2:]
    spectrum = du*u + dr*reference
    if cy.any():
        for j in np.ndindex(s.shape):
            rhs = model.b*u[j] + model.input_b*reference[j] + x - end[0]
            response = np.linalg.solve(s[j]*np.eye(x.size)-model.a, rhs)
            spectrum[j] += cy @ response
    return 2/duration * abs(spectrum @ window)


def measure(prepared, lines, ramp, settle, cycles):
    amp, options = prepared.amp, prepared.options
    ramp, settle = _positive(ramp, "ramp_s"), _positive(settle, "settle_s")
    if cycles is None:
        # Round 0.5 ms up to whole stimulus periods (common periods for IMD).
        cycles = max(2, ceil(.5e-3 * lines.base))
    cycles = index(cycles)
    if cycles < 2 or options.backend != 'cpu':
        raise ValueError("distortion requires at least two cycles and the CPU backend")
    duration, omega = cycles / lines.base, 2*np.pi*lines.hz[:lines.drive.size]
    peaks, rates, gaps = [], [], []
    delays = amp._circuits[2]
    for i, idle in enumerate(prepared.branches):
        model, delay = amp._systems[i], delays[i]
        if lines.hz.max() >= idle.refined_frequency_hz.item()/2:
            raise ValueError("all lines must be below half the idle switching frequency")
        seed, modes = prepared._tone_states[i]
        state = seed.x / model.scale, seed.bridge, seed.pending_s.copy(), np.zeros_like(omega)
        state, _ = _drive(model, delay, state, omega, lines.drive, ramp, True, modes)
        start, _ = _drive(model, delay, state, omega, lines.drive, settle, False, modes)
        end, switches = _drive(model, delay, start, omega, lines.drive, duration, False, modes)
        if switches.size < 3:
            raise ArithmeticError("no complete switching cycle in measurement window")
        rate = (switches.size-1) / (2*(switches[-1]-switches[0]))
        if rate <= 2*lines.hz.max():
            raise ArithmeticError("observed switching rate too low for the requested spectrum")
        rates.append(rate)
        gaps.append(np.diff(np.r_[0., switches, duration]).max())
        peaks.append(_spectrum(model, start, end, switches, lines, duration, cycles))
    if amp._single:
        return lines.result(peaks[0], rates[0], gaps[0])
    return lines.result(np.stack(peaks), np.array(rates), np.array(gaps))
