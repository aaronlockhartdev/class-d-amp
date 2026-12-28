"""Harmonic edge equations and waveform checks shared by all operations."""

import numpy as np
from numba import njit

from ...results import SolveStatus


@njit(inline="always")
def _product(z, row, differentiate):
    value, derivative = row[-1], 0j
    for root in row[:-1]:
        if not np.isfinite(root):
            break
        if differentiate:
            derivative = derivative * (z - root) + value
        value *= z - root
    return value, derivative


@njit(inline="always")
def _response(s, numerator, denominator, delay, direct):
    dynamic = np.empty_like(s)
    for j in range(s.size):
        n, _ = _product(s[j], numerator, False)
        d, _ = _product(s[j], denominator, False)
        dynamic[j] = -n / d - direct if d != 0 else np.nan + 0j
    return dynamic * np.exp(-delay * s) if delay else dynamic


@njit(cache=True)
def _direct_at(phase, duty, shift):
    t = (phase - shift) % 1.0
    # Treat exact coincident edges as left limits.
    if t < 1e-12 or abs(t - duty) < 1e-12:
        return -1 if t < 1e-12 else 1
    return 1 if t < duty else -1


@njit(cache=True)
def _jump(direct, shift, duty):
    # The dynamic response is continuous. Add the direct term at its exact left limits.
    return (np.pi / 4) * direct * (_direct_at(0., duty, shift) - _direct_at(duty, duty, shift))


@njit(cache=True)
def _edge_grid(response, weights, direct, grid, delay, duties):
    # Reuse each response row across nearby duties without reordering harmonic sums.
    edge = np.zeros((duties.size, grid.size))
    stop = duties.size - duties.size % 4
    for i in range(response.shape[0]):
        for j in range(0, stop, 4):
            for k in range(grid.size):
                v = response[i, k]
                edge[j, k] += v * weights[j, i]
                edge[j + 1, k] += v * weights[j + 1, i]
                edge[j + 2, k] += v * weights[j + 2, i]
                edge[j + 3, k] += v * weights[j + 3, i]
        for j in range(stop, duties.size):
            for k in range(grid.size):
                edge[j, k] += response[i, k] * weights[j, i]
    if direct != 0:
        for j in range(duties.size):
            for k in range(grid.size):
                edge[j, k] += _jump(direct, delay * grid[k], duties[j])
    return edge


@njit(cache=True)
def _root_status(issue, slope):
    if issue == SolveStatus.NOT_CONVERGED:
        return issue
    if np.isfinite(slope):
        return SolveStatus.OK
    if issue == SolveStatus.NO_BRACKET:
        return SolveStatus.INVALID_WAVEFORM
    return issue


@njit(cache=True)
def _solve_duty(num, den, delay, direct, grid, harmonic_s, edge, rtol, duty, weights, dc_weights, points):
    # At most one root per interval; keep the output compact for sparse grids.
    candidates = np.empty((grid.size, 6))
    count = 0
    if not np.isfinite(edge).all():
        return candidates[:0], SolveStatus.NOT_CONVERGED

    issue = SolveStatus.NO_BRACKET
    for k in range(1, grid.size):
        # Enumeration also checks reverse crossings: they may be unstable orbits.
        direction = 1.0 if edge[k - 1] > 0 else -1.0
        if edge[k - 1] == 0 or direction * edge[k] > 0:
            continue
        if edge[k] == 0 and k + 1 < grid.size and direction * edge[k + 1] >= 0:
            continue  # An exact grid sample can touch zero without crossing.
        lo, hi = grid[k - 1], grid[k]
        left, right = edge[k - 1], edge[k]
        for iteration in range(64):
            mid = lo + (hi - lo) / 2
            # Try bracketed secant steps first. Fall back to bisection on stalls.
            if iteration < 8 and hi - lo > rtol * mid and left != right:
                estimate = lo + (hi - lo) * (left / (left - right))
                guard = 0.5 * rtol * lo
                estimate = min(max(estimate, lo + guard), hi - guard)
                if lo < estimate < hi:
                    mid = estimate
            s = mid * harmonic_s
            dynamic = _response(s, num, den, delay, direct)
            residual = 0.
            for i in range(weights.size):
                residual += dynamic[i].imag * weights[i]
            if direct != 0:
                residual += _jump(direct, delay * mid, duty)
            if hi - lo <= rtol * mid or mid == lo or mid == hi or not np.isfinite(residual):
                break
            if direction * residual < 0:
                hi, right = mid, residual
            else:
                lo, left = mid, residual
        scale = np.sum(np.abs(dynamic) * weights) + abs(direct) * np.pi
        if (not np.isfinite(residual) or hi - lo > rtol * mid
                or not np.isfinite(scale) or abs(residual) > 1e-7 * scale):
            issue = SolveStatus.NOT_CONVERGED
            continue
        shift = delay * mid
        dc = np.sum((dynamic * dc_weights).real) + direct * (2 * duty - 1 - _direct_at(0., duty, shift))
        # Use the mean of both edge thresholds so finite bracket error favors neither edge.
        dc = 0. if duty == .5 else dc + (2 / np.pi) * residual
        slope, clearance = _waveform(dynamic, dc_weights, direct, shift, duty, -dc, points)
        gain = _local_gain(num, den, delay, direct, s, dynamic, mid, duty, weights, dc_weights)
        candidates[count] = (mid, dc, gain, slope, clearance, direction)
        count += 1
        issue = _root_status(issue, slope)
    return candidates[:count].copy(), issue


@njit(cache=True)
def _local_gain(num, den, delay, direct, s, dynamic, frequency, duty, weights, dc_weights):
    # Implicit differentiation of the edge equality R(f,h)=0: df/dh = -R_h/R_f.
    # Use log frequency for both partials so the units cancel in the ratio.
    r_h = r_f = v_f = 0.0
    v_h = 2 * direct
    for i in range(s.size):
        z = s[i]
        n, dn = _product(z, num, True)
        d, dd = _product(z, den, True)
        derivative = z * (np.exp(-delay * z) * ((n / d) * dd - dn) / d - delay * dynamic[i])
        angle = 2 * np.pi * (i + 1) * duty
        r_h += 2 * np.pi * np.sin(angle) * dynamic[i].imag
        r_f += weights[i] * derivative.imag
        v_h -= 4 * (np.exp(-1j * angle) * dynamic[i]).real
        v_f += (dc_weights[i] * derivative).real
    if r_f == 0:
        return np.nan
    # The delayed direct term is discontinuous at coincident edges.
    if direct != 0 and delay > 0:
        shift = (frequency * delay) % 1
        if min(shift, 1 - shift, abs(shift - duty), abs(shift + duty - 1)) < 1e-9:
            return np.nan
    slope = v_h - v_f * r_h / r_f
    return 2 / slope if slope != 0 else np.nan


@njit(cache=True)
def _waveform(dynamic, dc_weights, direct, shift, duty, threshold, points):
    coefficients = -dynamic * dc_weights
    clearance = np.inf
    slope = np.inf
    # shortcut: this sampled check can miss extra crossings between samples.
    for start, width, sign in ((0., duty, 1), (duty, 1 - duty, -1)):
        # Horner across independent phases exposes SIMD instead of a long serial chain.
        z = np.empty(points, dtype=np.complex128)
        values = np.zeros(points, dtype=np.complex128)
        for i in range(points):
            phase = start + width * (0.005 + 0.99 * i / (points - 1))
            z[i] = np.exp(2j * np.pi * phase)
        for c in coefficients[::-1]:
            for i in range(points):
                values[i] = (values[i] + c) * z[i]
        for i in range(points):
            fraction = 0.005 + 0.99 * i / (points - 1)
            phase = start + width * fraction
            voltage = values[i].real
            voltage += direct * (_direct_at(phase, duty, shift) - (2 * duty - 1))
            headroom = sign * (voltage - threshold)
            clearance = min(clearance, headroom) if 0.05 <= fraction <= 0.95 else clearance
            # A rejected waveform always has a NaN slope, including in diagnostic scans.
            if not np.isfinite(headroom) or headroom <= 0:
                return np.nan, headroom
            if i == points - 1:
                slope = min(slope, headroom / (0.005 * width))
    return slope, clearance
