"""CUDA batch launchers. Only compact root and event results return to the host."""

from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

from . import _events
from ._backend import EventResult, Scan, Trajectory

# One warp per block distributes even modest batches across more SMs.
_THREADS = 32
_WORKSPACE = 64 << 20


class Device:
    """Bind launches to the requested CUDA device without changing the caller's device."""

    def __init__(self, index):
        self.index = index

    def roots(self, rows, rtol):
        with _cupy().cuda.Device(self.index):
            return roots(rows, rtol)

    def trajectories(self, rows, duration, settings):
        with _cupy().cuda.Device(self.index):
            return trajectories(rows, duration, settings)


def _cupy():
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError("install the cuda extra to use a CUDA backend") from exc
    return cp


@cache
def _kernels(device_id, matrix_order):
    cp = _cupy()
    code = Path(__file__).with_name("edges.cu").read_text()
    if matrix_order:
        matrix = Path(__file__).with_name("matrix.cu").read_text()
        code = f"#define MATRIX_ORDER {matrix_order}\n{matrix}\n{code}"
    module = cp.RawModule(code=code)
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


def roots(rows: list[Scan], rtol):
    """Candidate frequencies and the number of nonfinite samples for each row."""
    device_id = _cupy().cuda.runtime.getDevice()
    values = [[] for _ in rows]
    rejected = [0] * len(rows)

    def group(row):
        if row.diagonal is None:
            return True, row.system.b.size, row.grid.size
        return False, row.diagonal[0].size, row.grid.size

    for (matrix, n, width), indices in _groups(rows, group):
        cp, bracket, refine = _kernels(device_id, n if matrix else 0)
        row_bytes = 8 * n * (n + 2) if matrix else 32 * n
        for ids in _chunks(indices, row_bytes + 32 * width + 32):
            # Duty rows share the same modal coefficients and usually the same frequency grid.
            circuits, grids = {}, {}
            representatives, axes, lookup = [], [], []
            for i in ids:
                job = rows[i]
                circuit = circuits.setdefault((id(job.system), job.delay), len(circuits))
                axis = grids.setdefault(id(job.grid), len(grids))
                if circuit == len(representatives):
                    representatives.append(job)
                if axis == len(axes):
                    axes.append(job.grid)
                lookup.append((circuit, axis))
            lookup = np.asarray(lookup, np.int32)
            if matrix:
                p = [np.append(r.system.a, r.system.b) for r in representatives]
                c = [r.system.c for r in representatives]
                d = [r.system.d for r in representatives]
            else:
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
            counts = cp.zeros(1 + len(ids), dtype=cp.int32)  # Hits, then nonfinite samples per row.
            bracket(((width + 255) // 256, len(ids)), (256,), (*args, hits, counts))
            size, *bad = counts.get().tolist()
            for i, n_bad in zip(ids, bad, strict=True):
                rejected[i] = n_bad
            if not size:
                continue
            out = cp.empty((size, 2), dtype=cp.float64)
            refine(((size + 127) // 128,), (128,), (*args, hits, np.int32(size), np.float64(rtol), out))
            for row, frequency in out.get().tolist():
                i = ids[int(row)]
                if np.isfinite(frequency):
                    values[i].append(frequency)
                else:
                    rejected[i] += 1
    return [(sorted(group), bad) for group, bad in zip(values, rejected, strict=True)]


_SPECIALIZE_THROUGH = 16


def _scratch(n, matrix):
    # Saved state, timing tangent, plus either modal derivatives or two vectors, Taylor terms and coefficients.
    return 4 * n + max(33, n + 1) * (n + 1) if matrix else 3 * n


@cache
def _switch_kernel(device_id, n, matrix):
    import cupy as cp

    options = (f"-DORDER={n}",) + (("-DMATRIX",) if matrix else ())
    code = Path(__file__).with_name("switching.cu").read_text()
    return cp.RawModule(code=code, options=options).get_function("simulate")


def _device_batch(jobs, duration, settings, capacity, stride):
    import cupy as cp

    operators, c, direct, delay, x, bridge, pending, steps, on_edge = zip(*jobs, strict=True)
    count, n = len(jobs), len(x[0])
    matrix = operators[0].ndim == 2
    order = n if n <= _SPECIALIZE_THROUGH else 0
    pitch = 0 if order else _scratch(n, matrix)
    states = cp.asarray(np.stack(x))
    events, summary = cp.empty((capacity, stride)), cp.empty((count, 9))
    args = (
        cp.asarray(np.stack(operators), order="C"),
        cp.asarray(np.stack(c)),
        states,
        cp.asarray(delay),
        cp.asarray(bridge, dtype=cp.float64),
        cp.asarray(np.stack(steps), order="C"),
        cp.asarray(direct),
        cp.asarray(np.stack(pending)),
        cp.asarray(on_edge, dtype=cp.bool_),
        events,
        cp.empty_like(events),  # Timing shifts follow the same transport FIFO.
        summary,
        np.float64(duration),
        np.float64(settings.time_tol_s),
        np.int64(settings.max_windows),
        np.int32(count),
        np.int32(capacity),
        np.int32(stride),
        np.int32(len(pending[0])),
        np.int32(len(steps[0])),
        np.int32(n),
        cp.empty((count, pitch), dtype=states.dtype),
        np.int32(pitch),
    )
    kernel = _switch_kernel(cp.cuda.runtime.getDevice(), order, matrix)
    kernel(((count + _THREADS - 1) // _THREADS,), (_THREADS,), args)
    return summary, states, events


def _launch(jobs, duration, settings, capacity, budget):
    import cupy as cp

    count = len(jobs)
    # Avoid power-of-two strides thrashing the CPU cache when gathering traces.
    stride = count + 16 if count % 512 == 0 else count
    summary, states, events = _device_batch(jobs, duration, settings, capacity, stride)
    info = summary.get()
    used = events[: int(info[:, 4].max()), :count]
    times = used.get()
    # Keep only the used part of the event buffer for on-device spectral work.
    # Copy to row-major order so adjacent reduction lanes read adjacent switches.
    edges = None
    width = int(info[:, 5].max())
    if width and count * width * 8 <= budget:
        pending = jobs[0].pending.size
        edges = cp.empty((count, width))
        if pending:
            edges[:, : min(width, pending)] = cp.asarray(np.stack([j.pending for j in jobs])[:, :width])
        if width > pending:
            cp.add(
                used[: width - pending].T,
                cp.asarray([j.delay for j in jobs])[:, None],
                out=edges[:, pending:],
            )
    final = states.get()
    return [
        EventResult(
            int(code),
            t,
            int(level),
            int(step),
            int(head),
            state,
            times[: int(length), i].copy(),
            worst,
            peak,
            bool(edge),
            None if edges is None else (edges, i),
        )
        for i, ((code, t, level, step, length, head, worst, peak, edge), state) in enumerate(
            zip(info, final, strict=True)
        )
    ]


def trajectories(rows: list[Trajectory], duration, settings):
    # Parallelism is across independent traces, never across dependent relay decisions.
    cp = _cupy()
    if not cp.cuda.is_available():
        raise RuntimeError("CUDA switching requires a compatible NVIDIA driver")
    results = [None] * len(rows)
    budget = _WORKSPACE if len(rows) > 1 else 0
    for _, ids in _groups(rows, lambda r: (r.operator.shape, r.pending.size, len(r.steps))):
        row = rows[ids[0]]
        n = row.x.size
        fixed = row.operator.nbytes + row.steps.nbytes + row.pending.nbytes + 48 * n + 128
        if not 0 < n <= _SPECIALIZE_THROUGH:
            fixed += row.x.itemsize * _scratch(n, row.operator.ndim == 2)
        # Estimate two events per 500 kHz cycle, then grow on demand.
        capacity = min(settings.max_events, max(512, int(min(duration * 1e6, 8192))))
        while ids:
            retry = []
            for chunk in _chunks(ids, fixed + 16 * capacity):
                outputs = _launch([rows[i] for i in chunk], duration, settings, capacity, budget)
                if outputs[0].device_edges is not None:
                    budget -= outputs[0].device_edges[0].nbytes
                for i, result in zip(chunk, outputs, strict=True):
                    if result.status == _events.Status.EVENT_LIMIT and capacity < settings.max_events:
                        retry.append(i)
                    else:
                        results[i] = result
            ids, capacity = retry, min(settings.max_events, capacity * 4)
    return results
