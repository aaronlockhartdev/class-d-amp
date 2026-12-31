"""Stress the experimental switching basis on a pair of nearly equal buffered RC stages."""

from dataclasses import replace
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit

from socd.sim import Loop, State, Status, Switching
from socd.sim._backend import backend
from socd.sim.switching import _prepare


@njit
def crossing_error(times, delay, b):
    """Replay the candidate decisions in physical coordinates. Estimate local |error/slope|."""
    a = 1e5
    x = y = t = worst = 0.0
    u = 1.0
    # Only for this startup: first decision at zero, exactly one bridge edge per interval.
    assert times[0] == 0
    for edge in times[1:]:
        assert edge - t > delay
        for dt in (delay, edge - t - delay):
            r = np.exp(-a * dt)
            cross = -b * r * np.expm1(-(b - a) * dt) / (b - a)
            y = u + (y - u) * np.exp(-b * dt) + (x - u) * cross
            x = u + (x - u) * r
            u = -u
        u = -u
        t = edge
        slope = b * (x - y)
        if u * slope <= 0:
            return np.inf
        worst = max(worst, abs(y / slope))
    return worst


def job(delta):
    b = 1e5 + delta
    loop = Loop.from_state_space([[-1e5, 0], [b, -b]], [1e5, 0], [0, 1], delay=1e-8)
    return _prepare(State(loop, np.zeros(2)), np.zeros((1, 3)), False)


def modal_batch(rows, duration, settings, propagate):
    # Deliberately bypass production preflight to stress cancellation in these two-state RCs.
    a = np.stack([r.operator[:2, :2] for r in rows])
    b = np.stack([r.operator[:2, -2:-1] for r in rows])
    p, v = np.linalg.eig(a)
    basis = v * (-np.linalg.solve(v, b)[:, :, 0] / p)[:, None, :]
    jobs = [
        r._replace(operator=poles.astype(complex), c=T[1].astype(complex), x=np.zeros(2, complex))
        for r, poles, T in zip(rows, p, basis, strict=True)
    ]
    return [
        r._replace(x=T @ r.x.real) for T, r in zip(basis, propagate(jobs, duration, settings), strict=True)
    ]


def compare(device, deltas):
    settings = Switching(backend=device)
    propagate = backend(device).trajectories
    rows = [job(d) for d in deltas]
    duration = 1e-4

    def run(windows):
        if not windows:
            return list(propagate(rows, duration, settings)), 0
        trial = replace(settings, max_windows=windows)
        results = modal_batch(rows, duration, trial, propagate)
        retry = []
        for i, r in enumerate(results):
            if r[0] == Status.UNRESOLVED or (
                r[0] == Status.OK
                and crossing_error(r[6], rows[i].delay, 1e5 + deltas[i]) > settings.time_tol_s
            ):
                retry.append(i)
        if retry:
            # Always restart from original states and restore the full search budget.
            dense = propagate([rows[i] for i in retry], duration, settings)
            for i, r in zip(retry, dense, strict=True):
                results[i] = r
        return results, len(retry)

    reference, _ = run(0)
    timings = {0: [], settings.max_windows: [], 64: []}
    retries = {}
    for rep in range(6):
        for windows in list(timings)[:: 1 if rep % 2 else -1]:
            start = perf_counter()
            results, retries[windows] = run(windows)
            elapsed = 1000 * (perf_counter() - start)
            if rep:
                timings[windows].append(elapsed)
                continue
            for a, b in zip(reference, results, strict=True):
                assert a[0] == b[0] == Status.OK and a[2:5] == b[2:5]
                np.testing.assert_allclose(a[6], b[6], rtol=0, atol=1e-12)
                np.testing.assert_allclose(a[5], b[5], rtol=0, atol=1e-8)
    print(device, sorted(set(deltas)), {w: (round(median(t), 3), retries[w]) for w, t in timings.items()})


def drift():
    # A locally consistent decision train may drift from an independently evolved one.
    settings = Switching(backend="cuda")
    rows = [job(20)]
    (dense,) = backend("cuda").trajectories(rows, 0.003, settings)
    (modal,) = modal_batch(rows, 0.003, settings, backend("cuda").trajectories)
    assert dense[0] == modal[0] == Status.OK
    local = crossing_error(modal[6], rows[0].delay, 100020.0)
    print(f"3 ms, local {local * 1e15:.4g} fs, accumulated {max(abs(modal[6] - dense[6])) * 1e12:.4g} ps")


if __name__ == "__main__":
    print("window budget (0 = direct matrix): (ms, retries) for 128 × 100 µs")
    for name in ("cpu", "cuda"):
        for case in ([100000] * 128, [5] * 128, [20] * 128, [100000, 20, 5, 100000] * 32):
            compare(name, case)
    drift()
