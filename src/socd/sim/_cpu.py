"""CPU implementations of the batch operations."""

import numpy as np
from numba import njit
from scipy.optimize import brentq

from . import _events, _modal, _periodic
from ._backend import EventResult, Scan, Trajectory
from ._batch import parallel


def roots(rows: list[Scan], rtol):
    """Candidate frequencies and the number of nonfinite samples for each row."""
    for row in rows:
        yield _roots(row, rtol)


def _roots(job, rtol):
    diagonal, delay, duty, grid, m = job
    if diagonal is None:

        def error(f):
            try:
                with np.errstate(all="ignore"):
                    rise, fall = _periodic.edges(m, duty, 1 / f, delay)
                    return m.c @ (fall - rise) + 2 * m.d
            except np.linalg.LinAlgError:
                return np.nan  # A singular periodic response is not a root.

        values = np.array([error(f) for f in grid])
    else:

        def error(f):
            return _modal.edge_error(*diagonal, delay, duty, f)

        values = _modal.scan(*diagonal, delay, duty, grid)
    # Never bracket across an unusable sample. The other intervals remain valid.
    bad = np.count_nonzero(~np.isfinite(values))
    sign = np.where(np.isfinite(values), np.sign(values), np.nan)
    if not np.nansum(abs(sign)):
        return (), bad
    roots = grid[sign == 0].tolist()
    for i in np.flatnonzero(sign[:-1] * sign[1:] < 0):
        try:
            roots.append(brentq(error, grid[i], grid[i + 1], xtol=1e-300, rtol=rtol))
        except (ValueError, RuntimeError):  # Nonfinite inside the bracket, or no convergence.
            bad += 1
    return sorted(roots), bad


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
