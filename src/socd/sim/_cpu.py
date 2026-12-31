"""CPU implementations of the batch operations."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import get_num_threads, njit
from scipy.optimize import brentq

from . import _events, _modal, _periodic
from ._backend import EventResult, Scan, Trajectory


def roots(rows: list[Scan], rtol):
    for row in rows:
        yield _roots(row, rtol)


def _roots(job, rtol):
    diagonal, delay, duty, grid, m = job
    if diagonal is None:

        def error(f):
            rise, fall = _periodic.edges(m, duty, 1 / f, delay)
            return m.c @ (fall - rise) + 2 * m.d

        values = np.array([error(f) for f in grid])
    else:

        def error(f):
            return _modal.edge_error(*diagonal, delay, duty, f)

        values = _modal.scan(*diagonal, delay, duty, grid)
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite periodic response; narrow the frequency band")
    if not values.any():
        return ()
    roots = grid[values == 0].tolist()
    for i in np.flatnonzero(np.sign(values[:-1]) * np.sign(values[1:]) < 0):
        roots.append(brentq(error, grid[i], grid[i + 1], xtol=1e-300, rtol=rtol))
    return sorted(roots)


@njit(cache=True, nogil=True)
def _run(p, c, direct, delay, x, bridge, pending, steps, on_edge, duration, tol, times, shifts, windows):
    workspace = _events._workspace(p) if p.ndim == 2 else None
    x = x.copy()
    status, t, drive, step, count, head, worst, peak = _events.evolve(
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
    return EventResult(status, t, drive, step, head, x, times[:count].copy(), worst, peak, None)


def trajectories(rows: list[Trajectory], duration, settings):
    def run_batch(chunk):
        times = np.empty(settings.max_events)
        shifts = np.empty_like(times)
        return [
            _run(*row, duration, settings.time_tol_s, times, shifts, settings.max_windows) for row in chunk
        ]

    workers = settings.cpu_threads or min(8, get_num_threads())
    if len(rows) < 64 or workers == 1:
        yield from run_batch(rows)
        return
    size = (len(rows) + workers - 1) // workers
    with ThreadPoolExecutor(workers) as pool:
        for batch in pool.map(run_batch, (rows[i : i + size] for i in range(0, len(rows), size))):
            yield from batch
