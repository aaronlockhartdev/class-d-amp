"""CUDA batch launchers. Only compact root and event results return to the host."""

from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
from numba import cuda

from . import _events
from ._backend import Scan, Trajectory

_THREADS = 128
_WORKSPACE = 64 << 20


@cache
def _kernels():
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError("install the cuda extra to use the CUDA analytic backend") from exc
    module = cp.RawModule(code=Path(__file__).with_name("edges.cu").read_text())
    return cp, module.get_function("bracket"), module.get_function("refine")


def _groups(rows, key):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[key(row)].append(i)
    return groups.items()


def _chunks(indices, row_bytes):
    count = min(65535, max(1, _WORKSPACE // row_bytes))
    for i in range(0, len(indices), count):
        yield indices[i : i + count]


def _upload(values):
    return cuda.to_device(np.ascontiguousarray(values))


def roots(rows: list[Scan], rtol):
    if any(r.diagonal is None for r in rows):
        raise NotImplementedError(
            "CUDA scanning needs a well-conditioned eigenbasis; use backend='cpu' for this batch"
        )
    cp, bracket, refine = _kernels()
    values = [[] for _ in rows]
    for (n, width), indices in _groups(rows, lambda r: (r.diagonal[0].size, r.grid.size)):
        for ids in _chunks(indices, 32 * n + 32 * width + 32):
            # Duty rows share the same modal coefficients and usually the same frequency grid.
            circuits, grids = {}, {}
            representatives, axes, lookup = [], [], []
            for i in ids:
                job = rows[i]
                circuit = circuits.setdefault(id(job.diagonal), len(circuits))
                axis = grids.setdefault(id(job.grid), len(grids))
                if circuit == len(representatives):
                    representatives.append(job)
                if axis == len(axes):
                    axes.append(job.grid)
                lookup.append((circuit, axis))
            lookup = np.asarray(lookup, np.int32)
            p, c, d = zip(*(r.diagonal for r in representatives), strict=True)
            args = (
                cp.asarray(np.stack(p)),
                cp.asarray(np.stack(c)),
                cp.asarray(d),
                cp.asarray([r.delay for r in representatives]),
                cp.asarray([rows[i].duty for i in ids]),
                cp.asarray(np.stack(axes)),
                cp.asarray(lookup),
                np.int32(n),
                np.int32(width),
            )
            hits = cp.empty((len(ids) * width, 2), dtype=cp.int32)
            counts = cp.zeros(2, dtype=cp.int32)
            bracket(((width + 255) // 256, len(ids)), (256,), (*args, hits, counts))
            size, bad = counts.get()
            if bad:
                raise ArithmeticError("nonfinite periodic response; narrow the frequency band")
            if not size:
                continue
            out = cp.empty((size, 2), dtype=cp.float64)
            refine(((int(size) + 127) // 128,), (128,), (*args, hits, size, np.float64(rtol), out))
            records = out.get()
            if not np.isfinite(records).all():
                raise ArithmeticError("CUDA root did not converge")
            for row, frequency in records.tolist():
                values[ids[int(row)]].append(frequency)
    for group in values:
        group.sort()
    return values


@cuda.jit
def _simulate(
    op,
    c,
    direct,
    delay,
    states,
    bridge,
    pending,
    steps,
    on_edge,
    duration,
    tol,
    windows,
    events,
    following,
    norms,
    offsets,
    columns,
    terms,
    coeff,
    summary,
):
    i = cuda.grid(1)
    if i >= states.shape[0]:
        return
    workspace = (norms[i], offsets, columns, terms[i], coeff[i])
    code, t, level, step, count, head = _events.evolve(
        op[i],
        c[i],
        direct[i],
        delay[i],
        states[i],
        bridge[i],
        pending[i],
        steps[i],
        duration,
        tol,
        windows,
        on_edge[i],
        events[:, i],
        following[i],
        workspace,
    )
    summary[i, 0] = code.value
    summary[i, 1] = t
    summary[i, 2] = level
    summary[i, 3] = step
    summary[i, 4] = count
    summary[i, 5] = head


def _launch(jobs, duration, settings, capacity):
    operators, c, direct, delay, x, bridge, pending, steps, on_edge = zip(*jobs, strict=True)
    op = np.stack(operators)
    states = _upload(x)
    count, n = states.shape
    # Dense indexing is shared across the block. The CPU uses per-circuit sparse indices.
    order = n if op.ndim == 3 else 0
    norms = np.max(np.sum(abs(op[:, :n, :n]), axis=2), axis=1) if order else np.zeros(count)
    offsets = np.arange(order + 1, dtype=np.int64) * order
    columns = np.tile(np.arange(order, dtype=np.int64), order)
    size = max(33, order + 1) if order else 1
    terms = cuda.device_array((count, size, max(1, order)), dtype=np.float64)
    coeff = cuda.device_array((count, size), dtype=np.float64)
    summary = cuda.device_array((count, 6), dtype=np.float64)
    events = cuda.device_array((capacity, count), dtype=np.float64)
    _simulate[(count + _THREADS - 1) // _THREADS, _THREADS](
        _upload(op),
        _upload(c),
        _upload(direct),
        _upload(delay),
        states,
        _upload(bridge),
        _upload(pending),
        _upload(steps),
        _upload(on_edge),
        duration,
        settings.time_tol_s,
        settings.max_windows,
        events,
        cuda.device_array_like(states),
        _upload(norms),
        _upload(offsets),
        _upload(columns),
        terms,
        coeff,
        summary,
    )
    info = summary.copy_to_host()
    used = int(info[:, 4].max())
    times = events[:used].copy_to_host() if used else np.empty((0, count))
    return [
        (int(code), t, int(level), int(step), int(head), state, times[: int(length), i].copy())
        for i, ((code, t, level, step, length, head), state) in enumerate(
            zip(info, states.copy_to_host(), strict=True)
        )
    ]


def trajectories(rows: list[Trajectory], duration, settings):
    # Parallelism is across independent traces, never across dependent relay decisions.
    from importlib.util import find_spec

    # The legacy CUDA module bundled with Numba isn't the CUDA 13 driver binding.
    if find_spec("numba_cuda") is None or not cuda.is_available():
        raise RuntimeError("install the cuda extra and a compatible NVIDIA driver for CUDA switching")
    results = [None] * len(rows)
    for _, ids in _groups(rows, lambda r: (r.operator.shape, r.pending.size, len(r.steps))):
        row = rows[ids[0]]
        n = row.x.size
        fixed = row.operator.nbytes + row.steps.nbytes + row.pending.nbytes + 48 * n + 128
        if row.operator.ndim == 2:
            fixed += 8 * max(33, n + 1) * (n + 1)
        capacity = min(settings.max_events, 512)
        while ids:
            retry = []
            for chunk in _chunks(ids, fixed + 8 * capacity):
                outputs = _launch([rows[i] for i in chunk], duration, settings, capacity)
                for i, result in zip(chunk, outputs, strict=True):
                    if result[0] == _events.Status.EVENT_LIMIT and capacity < settings.max_events:
                        retry.append(i)
                    else:
                        results[i] = result
            ids, capacity = retry, min(settings.max_events, capacity * 4)
    return results
