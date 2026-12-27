from dataclasses import dataclass
from operator import index

import numpy as np
from numba import njit, prange
from numpy.polynomial.polynomial import polyval
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class SimulationResult:
    """Arrays indexed by (loop, duty cycle), even for a single loop."""

    frequency_hz: NDArray[np.float64]
    dc_input: NDArray[np.float64]
    dc_gain: NDArray[np.float64]
    phase_margin_rad: NDArray[np.float64]


def simulate(
    numerator: ArrayLike,
    denominator: ArrayLike,
    delay: ArrayLike,
    duty_cycles: ArrayLike,
    *,
    frequency_range_hz: tuple[float, float] = (1.0, 1e7),
    frequency_points: int = 1_000,
    harmonics: int = 100,
) -> SimulationResult:
    """Analyze a binary self-oscillating loop using a truncated harmonic sum.

    Pass coefficients in ascending powers of s, using rows for batched loops.
    A single coefficient row or delay is broadcast across the batch. Delay is
    in seconds; duties are strictly increasing fractions in (0, 1).
    Pass the proper (numerator degree <= denominator degree) feedback path
    from switching node to comparator input, excluding comparator inversion
    and propagation delay.

    DC input uses Putzeys' Eq. (12) polarity (mean minus rising-edge voltage).
    Results are NaN where no oscillation is found; DC gain also requires
    neighboring duty samples with solutions.
    """
    numerator = np.atleast_2d(_real_array(numerator, "numerator"))
    denominator = np.atleast_2d(_real_array(denominator, "denominator"))
    delays = np.atleast_1d(_real_array(delay, "delay"))
    duties = np.atleast_1d(_real_array(duty_cycles, "duty_cycles"))
    if numerator.ndim != 2 or denominator.ndim != 2:
        raise ValueError("coefficients must be vectors or matrices with one loop per row")
    num_degree = np.max(np.where(numerator != 0, np.arange(numerator.shape[1]), -1), axis=1)
    den_degree = np.max(np.where(denominator != 0, np.arange(denominator.shape[1]), -1), axis=1)
    if np.any(den_degree < 0):
        raise ValueError("each denominator must have a nonzero coefficient")
    if delays.ndim != 1 or np.any(delays < 0):
        raise ValueError("delay must be a nonnegative scalar or vector")
    if (
        duties.ndim != 1
        or np.any((duties <= 0) | (duties >= 1))
        or np.any(np.diff(duties) <= 0)
    ):
        raise ValueError("duty_cycles must be strictly increasing and between 0 and 1")
    low, high = _real_array(frequency_range_hz, "frequency_range_hz")
    if not 0 < low < high:
        raise ValueError("frequency_range_hz must be positive and increasing")
    frequency_points, harmonics = index(frequency_points), index(harmonics)
    if frequency_points < 2 or harmonics < 1:
        raise ValueError("need at least two frequency points and one harmonic")

    (n_loops,) = np.broadcast_shapes(numerator.shape[:1], denominator.shape[:1], delays.shape)
    if np.any(num_degree > den_degree):
        raise ValueError("transfer functions must be proper (numerator degree <= denominator degree)")
    frequency_hz = np.geomspace(low, high, frequency_points)
    orders = np.arange(1, harmonics + 1)
    harmonic_s = 2j * np.pi * orders
    duty_angles = 2 * np.pi * duties[:, None] * orders
    # Putzeys' edge difference, rotated to put the oscillation criterion at zero phase.
    edge_weights = (1 - np.cos(duty_angles)) / orders
    dc_weights = np.expm1(-1j * duty_angles) / (2j * orders) * (4 / np.pi)
    frequency, dc_input, margin = _solve(
        np.broadcast_to(numerator, (n_loops, numerator.shape[1])),
        np.broadcast_to(denominator, (n_loops, denominator.shape[1])),
        np.broadcast_to(delays, (n_loops,)),
        frequency_hz,
        harmonic_s,
        frequency_hz[:, None] * harmonic_s,
        edge_weights,
        dc_weights,
        duties,
    )

    dc_gain = np.full_like(dc_input, np.nan)
    if duties.size > 1:
        slope = np.gradient(dc_input, duties, axis=1)
        valid = np.isfinite(dc_input) & np.isfinite(slope) & (slope != 0)
        np.divide(2, slope, out=dc_gain, where=valid)
    return SimulationResult(frequency, dc_input, dc_gain, margin)


def _real_array(value: ArrayLike, name: str) -> NDArray[np.float64]:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    values = np.asarray(value, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite values")
    return values


@njit(inline="always")
def _response(s, numerator, denominator, delay):
    return -polyval(s, numerator) / polyval(s, denominator) * np.exp(-delay * s)


@njit(nogil=True, parallel=True, cache=True)
def _solve(numerators, denominators, delays, frequencies, harmonic_s, s_grid, edge_weights, dc_weights, duties):
    shape = (delays.size, edge_weights.shape[0])
    frequency = np.full(shape, np.nan)
    dc_input = np.full(shape, np.nan)
    margin = np.full(shape, np.nan)

    for i in prange(delays.size):
        _solve_loop(
            numerators[i], denominators[i], delays[i], frequencies, harmonic_s,
            s_grid, edge_weights, dc_weights, duties, frequency[i], dc_input[i], margin[i],
        )
    return frequency, dc_input, margin


@njit(nogil=True, cache=True)
def _solve_loop(
    num, den, delay, frequencies, harmonic_s, s_grid, edge_weights, dc_weights, duties,
    frequency, dc_input, margin,
):
    feedthrough = 0.0
    if delay == 0:
        leading = np.flatnonzero(den)[-1]
        if leading < num.size:
            feedthrough = -num[leading] / den[leading]
    # Fourier samples average each jump; the comparator sees the left limit (Eq. 8).
    edge_shift = 0.5j * np.pi * feedthrough
    response = _response(s_grid, num, den, delay)
    for j in range(edge_weights.shape[0]):
        weights = edge_weights[j]
        edge = np.empty(frequencies.size, dtype=np.complex128)
        for k in range(frequencies.size):
            edge[k] = np.sum(response[k] * weights) - edge_shift
        phase = np.unwrap(np.angle(edge))
        if not np.isfinite(phase).all():
            continue
        # shortcut: a grid can miss crossings, increase frequency_points to resolve them.
        crossings = np.flatnonzero((phase[:-1] >= 0) & (phase[1:] < 0))
        if not crossings.size:
            continue
        k = crossings[-1] + 1

        lo, hi = frequencies[k - 1], frequencies[k]
        for _ in range(48):
            mid = lo + (hi - lo) / 2
            at_root = _response(mid * harmonic_s, num, den, delay)
            residual = np.sum(at_root * weights) - edge_shift
            if mid == lo or mid == hi:
                break
            if residual.imag < 0:
                hi = mid
            else:
                lo = mid
        if not np.isfinite(residual) or residual.real <= 0:
            continue

        frequency[j] = mid
        dc_input[j] = (
            np.sum(((at_root - feedthrough) * dc_weights[j]).real) + 2 * duties[j] * feedthrough
        )
        peak = 0.0
        for m in range(k - 1, -1, -1):
            if phase[m] < 0:
                break
            peak = max(peak, phase[m])
        margin[j] = peak
