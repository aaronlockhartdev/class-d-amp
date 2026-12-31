"""CPU implementations of the batch operations."""

import math

import numpy as np
from numba import njit

from . import _events, _modal, _periodic
from ._backend import EventResult, Scan, Trajectory
from ._batch import parallel


@njit(cache=True, nogil=True)
def _edge(p, c, direct, delay, duty, f):
    if p.ndim == 1:
        return _modal.edge_error(p, c, direct, delay, duty, f)
    return _periodic.edge_error(p, c, direct, delay, duty, f)


@njit(cache=True, nogil=True)
def _refine(p, c, direct, delay, duty, a, b, fa, fb, rtol):
    """Chandrupatla's bracketed inverse quadratic interpolation. NaN if it fails."""
    t = 0.5
    for _ in range(200):
        x = a + t * (b - a)
        f = _edge(p, c, direct, delay, duty, x)
        if not math.isfinite(f):
            return np.nan
        if (f > 0) == (fa > 0):
            old, f_old = a, fa
        else:
            old, f_old, b, fb = b, fb, a, fa
        a, fa = x, f
        best = a if abs(fa) < abs(fb) else b
        limit = 0.5 * rtol * abs(best) / abs(b - a) if a != b else 1.0
        if fa == 0 or limit > 0.5:
            return x if fa == 0 else best
        xi, phi = (a - b) / (old - b), (fa - fb) / (f_old - fb)
        t = 0.5
        if phi * phi < xi and (1 - phi) ** 2 < 1 - xi:
            t = fa / (fb - fa) * f_old / (fb - f_old)
            t += (old - a) / (b - a) * fa / (f_old - fa) * fb / (f_old - fb)
        t = min(1 - limit, max(limit, t))
    return np.nan


@njit(cache=True, nogil=True)
def _roots(p, c, direct, delay, duty, grid, rtol):
    found, count, bad = np.empty(grid.size), 0, 0
    last = np.nan
    for i in range(grid.size):
        value = _edge(p, c, direct, delay, duty, grid[i])
        # Never bracket across an unusable sample. The other intervals remain valid.
        if not math.isfinite(value):
            bad += 1
        elif value == 0:
            found[count] = grid[i]
            count += 1
        elif (last < 0 < value) or (value < 0 < last):  # False after a zero or a NaN.
            root = _refine(p, c, direct, delay, duty, grid[i - 1], grid[i], last, value, rtol)
            if math.isfinite(root):
                found[count] = root
                count += 1
            else:
                bad += 1
        last = value
    # An identically zero response has no isolated frequency.
    if count == grid.size:
        count = 0
    return found[:count].copy(), bad


def roots(rows: list[Scan], rtol):
    """Candidate frequencies and the number of nonfinite samples for each row."""

    def run(start, stop):
        out = []
        for diagonal, delay, duty, grid, m in rows[start:stop]:
            system = (np.column_stack((m.a, m.b)), m.c, float(m.d)) if diagonal is None else diagonal
            found, bad = _roots(*system, delay, duty, grid, rtol)
            out.append((found.tolist(), bad))
        return out

    return [r for part in parallel(run, len(rows)) for r in part]


@njit(cache=True, nogil=True)
def _run(p, c, direct, delay, x, bridge, pending, steps, on_edge, duration, tol, times, shifts, windows):
    workspace = _events._workspace(p) if p.ndim == 2 else None
    x = x.copy()
    status, t, drive, step, count, head, worst, peak, edge = _events.evolve(
        p,
        c,
        direct,
        delay,
        x,
        bridge,
        pending,
        steps,
        duration,
        tol,
        windows,
        on_edge,
        times,
        shifts,
        np.empty_like(x),
        workspace,
    )
    return EventResult(status, t, drive, step, head, x, times[:count].copy(), worst, peak, edge, None)


def trajectories(rows: list[Trajectory], duration, settings):
    def run_batch(start, stop):
        times = np.empty(settings.max_events)
        shifts = np.empty_like(times)
        return [
            _run(*row, duration, settings.time_tol_s, times, shifts, settings.max_windows)
            for row in rows[start:stop]
        ]

    return [r for batch in parallel(run_batch, len(rows), settings.cpu_threads) for r in batch]
