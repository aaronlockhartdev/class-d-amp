"""CUDA harmonic scans with host-side mode selection and adaptive scheduling."""
from functools import cache
from pathlib import Path

import numpy as np
from numba import njit

from ..results import SolveStatus
from .cpu import frequency_metrics, stability_arrays
from .cpu.harmonics import _root_status
from .cpu.scan import _continuation, _landmarks, _plan, _rounds, _select, _sorted

__all__ = ["frequency_metrics", "prepare_probe", "scan", "stability_arrays"]

try:
    import cupy as cp
except ImportError as exc:
    raise ImportError("CUDA requires the cuda extra on Linux x86-64: uv sync --extra cuda") from exc

_SOURCE = Path(__file__).with_name("harmonics.cu").read_text()


@cache
def _module(points):
    return cp.RawModule(code=_SOURCE, options=(f"-DPOINTS={int(points)}",))


def _blocks(circuits, grids, landmarks, duties, budget, settings):
    nums, dens, delays = circuits[:3]
    same_degree = np.isfinite(nums).sum(axis=1) == np.isfinite(dens).sum(axis=1)
    direct = np.where(same_degree, -nums[:, -1].real, 0.)

    limit = int(settings.cuda_workspace_mib) << 20
    max_rows = settings.cuda_batch_size or delays.size
    # The widest row in each block sets its stride, not the widest in the population.
    start = 0
    while start < delays.size:
        stop = start
        width = 0
        while stop < min(start + max_rows, delays.size):
            width = max(width, len(landmarks[stop]))
            columns = grids[-1][0].size + width
            row_bytes = 8 * sum((grid.size + width) * h for grid, h in grids)
            edge_bytes = 8 * duties * columns
            workspace = 8 * ((budget + 7) // 8 * 8) * max(columns, grids[-1][1])
            if stop > start and (stop-start+1) * max(row_bytes, edge_bytes, workspace) > limit:
                break
            if max(row_bytes, edge_bytes) > limit:
                raise MemoryError("CUDA row exceeds cuda_workspace_mib; increase it or reduce resolution")
            stop += 1
        num, den, delay, feedthrough = (
            cp.asarray(np.ascontiguousarray(x[start:stop])) for x in (*circuits[:3], direct)
        )
        params = num, np.int32(num.shape[1]), den, np.int32(den.shape[1]), delay, feedthrough
        yield start, stop, params
        start = stop


def _axes(grid, landmarks):
    axes = [np.union1d(grid, x) if x.size else grid for x in landmarks]
    lengths = np.array(list(map(len, axes)), dtype=np.int32)
    width = int(lengths.max())
    padded = np.zeros((len(axes), width))
    for j, axis in enumerate(axes):
        padded[j, :axis.size] = axis
    return padded, lengths


def _response(module, params, grid, harmonics, landmarks):
    padded, lengths = _axes(grid, landmarks)
    grid = cp.asarray(padded)
    width = padded.shape[1]
    out = cp.empty((len(landmarks), harmonics, width), dtype=cp.float64)
    module.get_function("response")(((out.size + 255) // 256,), (256,), (
        *params, grid, np.int32(width), np.int32(harmonics), np.int32(out.size), out,
    ))
    return out, grid, cp.asarray(lengths)


def _tables(module, params, grids, landmarks):
    full = _response(module, params, *grids[-1], landmarks)
    if len(grids) == 1:
        return [full]
    grid, harmonics = grids[0]
    if any(x.size for x in landmarks):
        # Both grids include the same landmarks; only the column stride changes.
        axes, lengths = _axes(grid, landmarks)
        cols = np.zeros_like(axes, dtype=np.int32)
        for i, extra in enumerate(landmarks):
            axis = np.union1d(grids[1][0], extra)
            cols[i, :lengths[i]] = np.searchsorted(axis, axes[i, :lengths[i]])
        table = cp.take_along_axis(full[0][:, :harmonics], cp.asarray(cols)[:, None, :], axis=2)
        coarse = table, cp.asarray(axes), cp.asarray(lengths)
    else:
        coarse = (cp.ascontiguousarray(full[0][:, :harmonics, ::2]),
                  cp.ascontiguousarray(full[1][:, ::2]), cp.full(len(landmarks), grid.size, dtype=cp.int32))
    return [coarse, full]


def _crossings(module, params, table, grid, lengths, duties, count, settings):
    rows, harmonics, width = map(np.int32, table.shape)
    # The initial grid is shared; subsequent rounds have distinct rows.
    stride = np.int32(0 if duties.shape[0] == 1 else duties.shape[1])
    weights = cp.empty((duties.size, harmonics), dtype=cp.float64)
    module.get_function("weights")(((weights.size + 255) // 256,), (256,), (
        duties, harmonics, np.int32(weights.size), weights,
    ))
    edge = cp.empty((rows, count, width), dtype=cp.float64)
    bad = cp.zeros((rows, count), dtype=cp.int32)
    args = table, grid, lengths, rows, width, harmonics, *params[-2:], duties, count, stride, weights
    # Keep H times FP32 unit roundoff below 1/16 for the sign error estimate.
    if settings.precision == "mixed" and harmonics < (1 << 20):
        signs = cp.empty(edge.shape, dtype=cp.int8)
        blocks = (int(width) + 127) // 128
        module.get_function("edge_signs")((blocks * int(rows), (count + 15) // 16), (128,), (*args, signs))
        module.get_function("verify_edges")((blocks * int(rows) * int(count),), (128,), (*args, signs, edge, bad))
        del signs
    else:
        module.get_function("edges")(((grid.size + 127) // 128, (count + 7) // 8), (128,), (*args, edge, bad))
    found = cp.empty(edge.shape, dtype=cp.bool_)
    module.get_function("brackets")(((edge.size + 255) // 256,), (256,), (
        edge, width, lengths, count, np.int32(edge.size), bad, found,
    ))
    indices = cp.flatnonzero(found)
    roots = cp.empty((indices.size, 7), dtype=cp.float64)
    if indices.size:
        module.get_function("refine")((indices.size,), (2 * settings.waveform_points,), (
            *params, grid, width, harmonics, duties, count, stride, weights,
            edge, indices, np.float64(settings.frequency_rtol), roots,
        ))
    # Both transfers use the current stream; the mandatory flags read waits for both.
    host_roots = roots.get(blocking=False)
    return host_roots, bad.get()


@njit(cache=True)
def _collect(roots, bad, samples, starts, ends, parents, data, status, target, select):
    # Compact failed brackets out of the sorted root list without losing their statuses.
    offsets = np.empty(bad.shape[1] + 1, dtype=np.int64)
    packed = []
    p = 0
    n = 0
    for i in range(len(bad)):
        first = n
        start = starts[i]
        count = ends[i] - start
        for k in range(count):
            offsets[k] = n
            code = SolveStatus.NOT_CONVERGED if bad[i, k] else SolveStatus.NO_BRACKET
            while p < len(roots) and roots[p, 0] == i * bad.shape[1] + k:
                if not np.isfinite(roots[p, 1]):
                    code = SolveStatus.NOT_CONVERGED
                else:
                    code = _root_status(code, roots[p, 4])
                    roots[n, 1:] = roots[p, 1:]
                    roots[n, 0] = samples[i, start + k]
                    n += 1
                p += 1
            status[i, start + k] = code
        offsets[count] = n
        if select:
            for step in range(start, ends[i]):
                j, anchor = _continuation(step, start, ends[i], parents[i])
                k = j - start
                candidates = roots[offsets[k]:offsets[k+1], 1:]
                status[i, j] = _select(candidates, status[i, j], data[:, i], j, anchor, target)
        packed.append(roots[first:n])
    return packed


def prepare_probe(circuit, settings):
    module = _module(settings.waveform_points)
    grid, h = settings._grid(), settings.harmonics
    landmarks = [_landmarks(circuit[0][0], circuit[1][0], *settings.frequency_range_hz, h)]
    _, _, params = next(_blocks(circuit, [(grid, h)], landmarks, 1, 0, settings))
    table = _response(module, params, grid, h, landmarks)

    def probe(duty):
        # The FP64 edge kernel reads full eight-duty tiles.
        duties = cp.asarray([[duty, 0., 0., 0., 0., 0., 0., 0.]])
        roots, bad = _crossings(module, params, *table, duties, np.int32(1), settings)
        valid = roots[np.isfinite(roots[:, 1])]
        return valid[np.isfinite(valid[:, 4]), 1], bool(bad.item() or len(valid) != len(roots))

    return probe


def scan(circuits, duties, settings, *, target=np.nan, mode=None, budget=500,
         min_duty_step=1e-4, refinement_scale=1.):
    seed, grids, landmarks, result = _plan(circuits, duties, settings, mode, budget)
    adaptive = mode == "adaptive"
    module = _module(settings.waveform_points)
    # Group similar grid widths and keep landmark-free rows together for nested tables.
    widths = np.fromiter(map(len, landmarks), dtype=int)
    order = None
    if np.any(widths[1:] < widths[:-1]):
        order = np.argsort(widths, kind="stable")
        circuits = (*(x[order] for x in circuits[:3]), tuple(circuits[3][i] for i in order))
        landmarks = [landmarks[i] for i in order]
    blocks = _blocks(circuits, grids, landmarks, seed.size, budget if adaptive else 0, settings)
    for start, stop, params in blocks:
        # Both resolutions stay resident across all midpoint refinement rounds.
        tables = _tables(module, params, grids, landmarks[start:stop])
        samples = result.duties[start:stop]
        data = result.metrics[:, :, start:stop]
        status = result.status[:, start:stop]
        rounds = []
        schedule = _rounds(circuits, result, start, stop, duties, adaptive, settings.waveform_points,
                           min_duty_step, refinement_scale)
        for starts, ends, parents in schedule:
            counts = ends - starts
            count = int(counts.max())
            shared = not rounds
            rows = 1 if shared else len(samples)
            width = (count + 7) // 8 * 8
            workspace = max(rows * width * grids[-1][1], count * tables[-1][1].size)
            if width > 8 * 65535 or 8 * workspace > (int(settings.cuda_workspace_mib) << 20):
                raise MemoryError("CUDA duty grid too large; raise cuda_workspace_mib or reduce resolution")
            # Zero padding gives identically zero edge sums, so no spurious brackets.
            batch = np.zeros((rows, width))
            for i in range(rows):
                n = count if shared else counts[i]
                batch[i, :n] = samples[i, starts[i]:starts[i]+n]
            device = cp.asarray(batch)
            for level, table in enumerate(tables):
                roots, bad = _crossings(module, params, *table, device, np.int32(count), settings)
                packed = _collect(roots, bad, samples, starts, ends, parents,
                                  data[level], status[level], target, mode is not None)
            rounds.append(packed)
        del tables, table
        if adaptive:
            result.roots.extend(np.concatenate(parts) for parts in zip(*rounds, strict=True))
        else:
            result.roots.extend(rounds[0])
    if adaptive:
        result = _sorted(result)
    if order is None:
        return result
    original = np.argsort(order)
    timing = None if result.timing is None else tuple(x[original] for x in result.timing)
    return result._replace(duties=result.duties[original], metrics=result.metrics[:, :, original],
                           status=result.status[:, original], evaluations=result.evaluations[original],
                           complete=result.complete[original], roots=[result.roots[i] for i in original],
                           timing=timing)
