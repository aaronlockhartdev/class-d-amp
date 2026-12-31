"""Component-native generator comparison. No optimizer or archived inputs."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from socd.sim import StabilityStatus
from socd.sim._backends.cpu.stability import _cycle

from .circuits import networks, plant, sample

GRAPHS = tuple(networks())
TARGET = 500e3
MIN_DELAY, MAX_DELAY = 50e-9, 150e-9
GRID = np.r_[np.geomspace(5e3, 400e3, 65), np.linspace(410e3, 650e3, 25), np.geomspace(660e3, 1.5e6, 20)]
DUTIES = np.r_[np.arange(45, 9, -5)/100, .08]


def modes(system):
    a, b, observe = system
    p, v = np.linalg.eig(a)
    c = -(observe[:, 0:1] @ v)[:, 0] * np.linalg.solve(v, b[..., None])[..., 0] / p
    basis = np.linalg.qr(c.conj()[..., None], mode='complete')[0][:, :, 1:]
    # NumPy returns real arrays for an all-real spectrum. The event Jacobian
    # accumulates complex corrections even for that batch.
    return p.astype(complex, copy=False), c.astype(complex, copy=False), basis.astype(complex, copy=False)


@njit(cache=True)
def residual(p, c, duty, f, delay):
    # Half the falling minus rising edge mismatch (_edges), no temporary arrays.
    value = 0.
    for i in range(len(p)):
        x = p[i]/f
        high, low = x*duty, x*(1-duty)
        v = np.exp(low-p[i]*delay)*np.expm1(high)
        if duty == .5:
            v *= 2
        else:
            v += np.exp(high-p[i]*delay)*np.expm1(low)
        value += (c[i]*(1-v/np.expm1(x))).real
    return value


@njit(cache=True)
def root(p, c, duty, delay, lo, hi, left, target=0.):
    for _ in range(32):
        mid = (lo+hi)/2
        y = residual(p, c, duty, target, mid) if target else residual(p, c, duty, mid, delay)
        if y == 0:
            return mid
        if (left < 0) == (y < 0):
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


@njit(cache=True)
def propose(p, c, arm, draw):
    if arm < 2:
        return MIN_DELAY + draw*(MAX_DELAY-MIN_DELAY)
    if arm == 2:
        z = 2j*np.pi*TARGET
        gain = np.sum(c*p/(p-z))
        return np.angle(-gain)/z.imag
    target = TARGET if arm == 3 else 575e3
    a = residual(p, c, .5, target, MIN_DELAY)
    b = residual(p, c, .5, target, MAX_DELAY)
    if a*b > 0:
        return np.nan
    return root(p, c, .5, 0., MIN_DELAY, MAX_DELAY, a, target)


@njit(cache=True)
def radius(model, h, f, delay, matrix):
    status, _ = _cycle(model, h, f, delay, matrix, 32)
    if status is not None:
        return np.nan if status == StabilityStatus.UNRESOLVED else np.inf
    return np.max(np.abs(np.linalg.eigvals(matrix)))


@njit(cache=True)
def track(model, frequency, delay, worst, matrix):
    p, c = model[:2]
    for h in DUTIES:
        # Follow the nearest sampled sign change on either side of the last root.
        step = .025*frequency
        left = right = residual(p, c, h, frequency, delay)
        for i in range(1, 25):
            low, high = frequency-i*step, frequency+i*step
            a = residual(p, c, h, low, delay)
            if a*left <= 0:
                frequency = root(p, c, h, delay, low, low+step, a)
                break
            b = residual(p, c, h, high, delay)
            if b*right <= 0:
                frequency = root(p, c, h, delay, high-step, high, right)
                break
            left, right = a, b
        else:
            return np.inf
        rho = radius(model, h, frequency, delay, matrix)
        if not np.isfinite(rho):
            return np.inf
        worst = max(worst, rho)
        if worst >= 1:
            break
    return worst


@njit(cache=True)
def screen(poles, weights, bases, delays, band=(400e3, 650e3), target=TARGET, max_delay=MAX_DELAY):
    # In-band waveform, stable idle, other stable idle, worst radius, idle Hz, unresolved idle.
    rows = np.zeros((len(delays), 6))
    rows[:, 3] = np.inf
    matrix = np.empty((poles.shape[1]-1, poles.shape[1]-1), np.complex128)
    for j, delay in enumerate(delays):
        if not MIN_DELAY <= delay <= max_delay:
            continue
        p, c = poles[j], weights[j]
        model = p, c, bases[j], np.linalg.norm(c)
        prev = GRID[0]
        left = residual(p, c, .5, prev, delay)
        best, selected, stable = np.inf, 0., 0
        for f in GRID[1:]:
            right = residual(p, c, .5, f, delay)
            if left*right < 0 or right == 0:
                hz = root(p, c, .5, delay, prev, f, left)
                rho = radius(model, .5, hz, delay, matrix)
                if np.isnan(rho):
                    rows[j, 5] = 1
                stable += int(rho < 1)
                if band[0] <= hz <= band[1] and rho < np.inf:
                    rows[j, 0] = 1
                    if rho < 1 and abs(hz-target) < abs(selected-target):
                        best, selected = rho, hz
            prev, left = f, right
        if best < 1:
            rows[j, 1] = 1
            rows[j, 2] = stable > 1
            rows[j, 3] = track(model, selected, delay, best, matrix)
            rows[j, 4] = selected
    return rows


@njit(cache=True)
def proposals(p, c, arm, draws):
    return np.array([propose(p[i], c[i], arm, draws[i]) for i in range(len(p))])


def evaluate(build, arm, draws, delay=None, band=(400e3, 650e3), *, multimode=False):
    model = modes(build(4., slice(None)))
    if delay is None:
        delay = proposals(*model[:2], arm, draws)
    valid = (delay >= MIN_DELAY) & (delay <= MAX_DELAY)
    target = sum(band)/2 if multimode else TARGET
    results = screen(*model, delay, band, target)
    worst = results[:, 3].copy()
    competing = results[:, 2].astype(bool)
    unresolved = results[:, 5].astype(bool)
    eight = 0
    for load in (8., np.inf):
        keep = np.flatnonzero(worst < 1)
        if not len(keep):
            break
        other = screen(*modes(build(load, keep)), delay[keep], band, target)
        competing[keep] |= other[:, 2].astype(bool)
        unresolved[keep] |= other[:, 5].astype(bool)
        worst[keep] = np.maximum(worst[keep], other[:, 3])
        if load == 8.:
            eight = (worst < 1).sum()
    passed = (worst < 1) if multimode else (worst < 1) & ~competing & ~unresolved
    counts = {'attempts': len(draws), 'valid': valid.sum(), 'orbit': int(results[:, 0].sum()),
              'stable': int(results[:, 1].sum()), 'competing': int(results[:, 2].sum()),
              'duty': (results[:, 3] < 1).sum(), 'eight': eight,
              'loads': (worst < 1).sum(), 'uncertain': ((worst < 1) & unresolved).sum(),
              'clean': passed.sum()}
    return counts, delay, worst, passed, results[:, 4]


def passive(task):
    idx, count = task
    graph = GRAPHS[idx]
    u = np.random.default_rng([2718, idx]).random((count, sum(map(len, graph))+1))
    rows = []
    for arm in range(5):
        start = perf_counter()
        r, c = sample(graph, u[:, :-1], arm != 0)

        def build(load, keep, r=r, c=c):
            return plant(graph, (r[keep], c[keep]), load)

        counts, delay, worst, passed, hz = evaluate(build, arm, u[:, -1])
        pick = np.argmin(np.where(passed, worst, np.inf)) if passed.any() else None
        rows.append(dict(graph=idx, arm='ABCDE'[arm], **counts, seconds=round(perf_counter()-start, 5),
                         pick=pick, radius=worst[pick] if pick is not None else None,
                         delay_s=delay[pick] if pick is not None else None,
                         hz=hz[pick] if pick is not None else None))
    return rows


def warm():
    passive((0, 4))


def run(worker, tasks, path, workers, *, append=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = 'a' if append else 'w'
    with ProcessPoolExecutor(workers, initializer=warm) as pool, path.open(mode, newline='') as file:
        writer = None
        for rows in pool.map(worker, tasks):
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=rows[0])
                if not file.tell():
                    writer.writeheader()
            writer.writerows(rows)
            file.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=Path('runs/passive.csv'))
    args = parser.parse_args()
    assert len(GRAPHS) == 528
    warm()
    run(passive, [(i, 256) for i in range(len(GRAPHS))], args.out, args.workers)
