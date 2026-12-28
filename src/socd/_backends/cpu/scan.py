"""Shared scan kernel. Each parallel worker owns one circuit and its response tables."""
import numpy as np
from numba import get_num_threads, njit, prange

from ..._rational import roots as finite_roots
from ...results import SolveStatus
from ...settings import _track
from .. import Scan
from .dynamics import _realization
from .harmonics import _edge_grid, _response, _solve_duty
from .stability import _analyze, _empty_timing


def _landmarks(num, den, low, high, harmonics=1):
    # A logarithmic grid alone can skip both sides of a narrow resonance.
    points = []
    for row in (num, den):
        for root in finite_roots(row):
            center, width = root.imag / (2 * np.pi), abs(root.real) / (2 * np.pi)
            if center <= 0 or width > 0.1 * center:
                continue
            offsets = np.array([-8., -2., -1., -0.5, 0., 0.5, 1., 2., 8.])
            nearby = center + offsets * max(width, center * 1e-10)
            # The nth harmonic encounters this feature at f_center / n.
            first = max(1, int(np.ceil(nearby[0] / high)))
            last = min(harmonics, int(nearby[-1] / low)) if low else harmonics
            if first <= last:
                points.extend((nearby / np.arange(first, last + 1)[:, None]).ravel())
    points = np.asarray(points)
    return np.unique(points[(points >= low) & (points <= high)])


def prepare_probe(circuit, settings):
    num, den, delay = (x[0] for x in circuit[:3])
    landmarks = _landmarks(num, den, *settings.frequency_range_hz, settings.harmonics)
    table = _prepare(num, den, delay, settings._grid(), landmarks, settings.harmonics, settings.frequency_rtol)

    def probe(duty):
        status = np.empty(1, np.int8)
        roots, = _sample_round(table, np.array([duty]), status, settings.waveform_points)
        return roots[np.isfinite(roots[:, 3]), 0], status[0] == SolveStatus.NOT_CONVERGED

    return probe

def _plan(circuits, duties, settings, mode, budget):
    nums, dens, delays = circuits[:3]
    grid = settings._grid()
    seed = _track(duties, settings.max_logit_step)
    if mode is None:
        seed = seed[(seed >= duties[0]) & (seed <= duties[-1])]
    adaptive = mode == "adaptive"
    if not adaptive:
        budget = seed.size
    if budget < seed.size:
        raise ValueError(f"max_evaluations must accommodate the {seed.size} initial duties")
    harmonics = settings.harmonics
    grids = [(grid, harmonics)]
    if mode is not None:
        fine = np.geomspace(grid[0], grid[-1], 2 * grid.size - 1)
        fine[::2] = grid  # Exactly nested: shared samples need only one table evaluation.
        grids.append((fine, 2 * harmonics + 1))
    landmarks = [_landmarks(n, d, *settings.frequency_range_hz, grids[-1][1]) for n, d in zip(nums, dens)]
    n = delays.size
    samples = np.full((n, budget), np.nan)
    data = np.full((len(grids), 6, n, budget), np.nan)
    status = np.full((len(grids), n, budget), SolveStatus.BRANCH_LOST, dtype=np.int8)
    samples[:, :seed.size] = seed
    count = np.full(n, seed.size, dtype=np.int64)
    resolved = np.ones(n, dtype=np.bool_)
    timing = _empty_timing(samples.shape, dens.shape[1] - 1) if adaptive and settings.stability else None
    return seed, grids, landmarks, Scan(samples, data, status, count, resolved, [], timing)


def _rounds(circuits, result, start, stop, duties, adaptive, points, min_duty_step, refinement_scale):
    """Both backends evaluate the same breadth-first batches of new duties."""
    ends = result.evaluations[start:stop]
    starts = np.zeros_like(ends)
    parents = np.empty((*result.duties[start:stop].shape, 2), dtype=np.int64)
    nums, dens, delays = circuits[:3]
    if result.timing is not None:
        modes = [_realization(nums[i], dens[i], circuits[3][i]) for i in range(start, stop)]
    while np.any(starts < ends):
        yield starts, ends, parents
        if not adaptive:
            return
        for k, i in enumerate(range(start, stop)):
            first, size = starts[k], ends[k]
            if first == size:
                continue
            starts[k] = size
            samples = result.duties[i]
            row = result.metrics[-1, :, i]
            state = radius = None
            if result.timing is not None:
                # Include the last (possibly budget-truncated) round in the returned sweep.
                new = slice(first, size)
                _analyze(modes[k], delays[i], samples[new], row[0, new], result.status[-1, i, new],
                         *(x[i, new] for x in result.timing), points)
                state, radius = result.timing[0][i], result.timing[3][i]
            if result.complete[i]:
                ends[k], result.complete[i] = _next_round(
                    samples, row, parents[k], duties[0], duties[-1], first, size, state, radius,
                    min_duty_step, refinement_scale,
                )


def scan(circuits, duties, settings, *, target=np.nan, mode=None, budget=500,
         min_duty_step=1e-4, refinement_scale=1.):
    nums, dens, delays = circuits[:3]
    _, grids, landmarks, result = _plan(circuits, duties, settings, mode, budget)
    grid, harmonics = grids[0]
    adaptive = mode == "adaptive"
    # Keep response tables for one worker group across rounds, not the entire population.
    workers = get_num_threads()
    for start in range(0, len(delays), workers):
        stop = min(start + workers, len(delays))
        block = slice(start, stop)
        offsets = np.cumsum([0] + [x.size for x in landmarks[block]])
        flat = np.concatenate(landmarks[block])
        lengths = sum((axis.size + np.diff(offsets)) * h for axis, h in grids)
        bounds = np.cumsum(np.r_[0, lengths])
        workspace = np.empty(bounds[-1])
        rounds = []
        schedule = _rounds(circuits, result, start, stop, duties, adaptive, settings.waveform_points,
                           min_duty_step, refinement_scale)
        for starts, ends, parents in schedule:
            rounds.append(_batch(nums[block], dens[block], delays[block], grid, grids[-1][0], flat, offsets,
                                 harmonics, settings.frequency_rtol, settings.waveform_points, target,
                                 result.duties[block],
                                 result.metrics[:, :, block], result.status[:, block], starts, ends,
                                 parents, workspace, bounds))
        if adaptive:
            result.roots.extend(np.concatenate(parts) for parts in zip(*rounds, strict=True))
        else:
            result.roots.extend(rounds[0])
    return _sorted(result) if adaptive else result


def _sorted(result):
    samples, data, status, count, resolved, roots, timing = result
    for i, row in enumerate(roots):
        roots[i] = row[np.argsort(row[:, 0], kind="stable")]
    order = np.argsort(samples, axis=1)[:, :count.max()]
    samples = np.take_along_axis(samples, order, axis=1)
    data = np.take_along_axis(data, order[None, None, :, :], axis=-1)
    status = np.take_along_axis(status, order[None, :, :], axis=-1)
    if timing is not None:
        timing = tuple(x[np.arange(len(order))[:, None], order] for x in timing)
    return Scan(samples, data, status, count, resolved, roots, timing)


@njit(parallel=True, cache=True)
def _batch(nums, dens, delays, grid, fine, landmarks, offsets, harmonics, rtol, points, target,
           samples, data, status, starts, ends, parents, workspace, bounds):
    rows = [np.empty((0, 7)) for _ in range(len(delays))]
    for i in prange(len(delays)):
        if starts[i] < ends[i]:
            rows[i] = _evaluate_round(
                nums[i], dens[i], delays[i], grid, fine, landmarks[offsets[i]:offsets[i + 1]],
                harmonics, rtol, points, samples[i], data[:, :, i], status[:, i], target,
                starts[i], ends[i], parents[i], workspace[bounds[i]:bounds[i + 1]],
            )
    return rows


@njit(cache=True)
def _prepare(num, den, delay, grid, landmarks, harmonics, rtol, workspace=None, build=True):
    if landmarks.size:
        grid = np.unique(np.concatenate((grid, landmarks)))
    direct = -num[-1].real if np.isfinite(num[:-1]).sum() == np.isfinite(den[:-1]).sum() else 0.
    harmonic_s = 2j * np.pi * np.arange(1, harmonics + 1)
    # The bracket scan needs only the imaginary part, laid out by harmonic.
    if workspace is None:
        workspace = np.empty(harmonics * grid.size)
    response = workspace[:harmonics * grid.size].reshape((harmonics, grid.size))
    if build:
        for i in range(harmonics):
            values = _response(harmonic_s[i] * grid, num, den, delay, direct)
            for k in range(grid.size):
                response[i, k] = values[k].imag if np.isfinite(values[k]) else np.nan
    return num, den, delay, direct, grid, harmonic_s, response, rtol


@njit(cache=True)
def _sample_round(table, duties, status, points):
    num, den, delay, direct, grid, harmonic_s, response, rtol = table
    orders = np.arange(1, harmonic_s.size + 1)
    records = []
    for start in range(0, duties.size, 8):
        tile = duties[start:start + 8]
        angles = 2 * np.pi * tile[:, None] * orders
        weights = (1 - np.cos(angles)) / orders
        edges = _edge_grid(response, weights, direct, grid, delay, tile)
        for j, duty in enumerate(tile):
            dc = np.expm1(-1j * angles[j]) / (2j * orders) * (4 / np.pi)
            roots, code = _solve_duty(num, den, delay, direct, grid, harmonic_s, edges[j], rtol,
                                      duty, weights[j], dc, points)
            records.append(roots)
            status[start + j] = code
    return records


@njit(cache=True)
def _select(roots, code, data, j, anchor, target):
    if code != SolveStatus.OK:
        return code
    idle = j == anchor
    reference = target if idle else data[0, anchor]
    if not idle and not np.isfinite(reference):
        return np.int8(SolveStatus.BRANCH_LOST)
    choice = -1
    for k, root in enumerate(roots):
        if not np.isfinite(root[3]):
            continue
        if not idle and (root[5] != data[5, anchor] or not 0.8 <= root[0] / reference <= 1.25):
            continue
        if choice >= 0:
            if not np.isfinite(reference):
                return np.int8(SolveStatus.AMBIGUOUS)
            if abs(root[0] - reference) >= abs(roots[choice, 0] - reference):
                continue
        choice = k
    if choice < 0:
        return np.int8(SolveStatus.BRANCH_LOST)
    data[:, j] = roots[choice]
    return np.int8(SolveStatus.OK)


@njit(cache=True)
def _continuation(step, first, end, parents):
    # The interface folds to h <= 0.5, so the right endpoint is always nearer idle.
    if first:
        return step, parents[step, 1]
    j = end - 1 - step
    return j, min(j + 1, end - 1)


@njit(cache=True)
def _evaluate_round(num, den, delay, grid, fine, landmarks, harmonics, rtol, points, samples,
                    data, status, target, first, end, parents, workspace):
    nested = data.shape[0] == 2 and not landmarks.size
    tables = [_prepare(num, den, delay, grid, landmarks, harmonics, rtol, workspace, first == 0 and not nested)]
    if data.shape[0] == 2:
        rest = workspace[tables[0][6].size:]
        tables.append(_prepare(num, den, delay, fine, landmarks, 2 * harmonics + 1, rtol, rest, first == 0))
        if nested and first == 0:
            coarse_response, fine_response = tables[0][6], tables[1][6]
            coarse_response[:] = fine_response[:harmonics, ::2]
    for level, table in enumerate(tables):
        records = _sample_round(table, samples[first:end], status[level, first:end], points)
        if len(tables) == 2:
            for step in range(first, end):
                j, anchor = _continuation(step, first, end, parents)
                status[level, j] = _select(records[j - first], status[level, j], data[level], j, anchor, target)
    count = 0
    for roots in records:
        count += len(roots)
    packed = np.empty((count, 7))
    offset = 0
    for k, roots in enumerate(records):
        last = offset + len(roots)
        packed[offset:last, 0] = samples[first + k]
        packed[offset:last, 1:] = roots
        offset = last
    return packed


@njit(cache=True)
def _next_round(samples, row, parents, low, high, first, size, state, radius, min_step, scale):
    # Probe each seed interval, then process children in FIFO order.
    end = size
    for j in range(first, size - 1 if first == 0 else size):
        if first == 0:
            a, b = j, j + 1
            if samples[a] < low or samples[b] > high:
                continue
        else:
            a, b = parents[j]
            split = not (np.isfinite(row[0, a]) and np.isfinite(row[0, b]) and np.isfinite(row[0, j]))
            for metric, tolerance in ((0, 1e-4), (2, 1e-3), (3, 5e-3), (4, 5e-3)):
                midpoint = (row[metric, a] + row[metric, b]) / 2
                if abs(row[metric, j] - midpoint) > scale * tolerance * abs(row[metric, j]):
                    split = True
            if state is not None and radius is not None:
                if state[a] != state[j] or state[j] != state[b]:
                    split = True
                elif np.isfinite(radius[j]):
                    # The largest multiplier magnitude controls local stability.
                    gap = min(abs(1 - radius[a]), abs(1 - radius[j]), abs(1 - radius[b]))
                    error = abs(radius[j] - (radius[a] + radius[b]) / 2)
                    tolerance = max(1e-5, min(1e-3, 0.1 * gap))
                    if error > scale * tolerance or (gap < .01 and samples[b] - samples[a] > .001):
                        split = True
            if not split:
                continue
        for side in range(1 if first == 0 else 2):
            left = a if side == 0 else j
            right = b if first == 0 or side == 1 else j
            if samples[right] - samples[left] <= min_step:
                continue
            if not np.isfinite(row[0, right]):
                continue
            midpoint = (samples[left] + samples[right]) / 2
            if not samples[left] < midpoint < samples[right]:
                continue
            if end == samples.size:
                return end, False
            samples[end] = midpoint
            parents[end] = (left, right)
            end += 1
    return end, True