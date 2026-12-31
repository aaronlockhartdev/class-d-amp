"""Independent device queues with measured partitions and stable result order."""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from operator import index
from threading import Lock
from time import perf_counter

import numpy as np

from socd.sim import Analytic, State, Switching
from socd.sim._backend import backend
from socd.sim._batch import ResultBatch
from socd.sim.model import scalar

from .calibration import Plan, benchmark


def _positive(value):
    if isinstance(value, bool) or index(value) < 1:
        raise ValueError("thread and repeat counts must be positive integers")
    return index(value)


class Batch:
    """One independently executable simulation and optional batched analysis.

    Supply an Analytic or Switching engine, a nonempty sequence of loops,
    and keyword arguments for solve or run. The optional analyze callback
    receives a complete device slice and must preserve the circuit axis.
    """

    def __init__(self, engine, loops, *, analyze=None, **options):
        if not isinstance(engine, (Analytic, Switching)):
            raise TypeError("expected Analytic or Switching")
        self.engine = engine
        self.loops = tuple(loops)
        if not self.loops:
            raise ValueError("expected a nonempty batch")
        self.analyze = analyze
        if options.get("tones") is not None:
            options["tones"] = tuple(options["tones"])
        if "duration" in options:
            options["duration"] = scalar(options["duration"], "duration")
        self._per_row = {}
        for name in ("initial", "tones_by_row"):
            values = options.pop(name, None)
            if values is not None:
                rows = tuple(map(tuple, values)) if name == "tones_by_row" else tuple(values)
                if not isinstance(engine, Switching) or len(rows) != len(self.loops):
                    raise ValueError(f"provide one {name} entry per switching row")
                self._per_row[name] = rows
        self._options = options

        groups = defaultdict(list)
        for i, loop in enumerate(self.loops):
            tones = options.get("tones")
            if "tones_by_row" in self._per_row:
                tones = self._per_row["tones_by_row"][i]
            if tones is None and "initial" in self._per_row:
                seed = self._per_row["initial"][i]
                tones = seed.tones if isinstance(seed, State) else ()
            shape = (type(loop._system).__name__, loop.poles.size, len(tones) if tones is not None else 0)
            groups[shape].append(i)
        self._groups = dict(sorted(groups.items()))
        self._signature = (
            engine,
            tuple((key, len(ids)) for key, ids in self._groups.items()),
            len(set(self.loops)),
            options.get("duration"),
            np.shape(options.get("drive")),
            np.shape(options.get("duty", 0.5)),
            analyze,
        )

    def _run(self, engine, indices):
        kwargs = self._options.copy()
        for name, values in self._per_row.items():
            kwargs[name] = [values[j] for j in indices]
        solve = engine.solve if isinstance(engine, Analytic) else engine.run
        rows = solve([self.loops[j] for j in indices], **kwargs)
        values = rows if self.analyze is None else self.analyze(rows)
        if len(values) != len(indices):
            raise ValueError("analysis must return one result per circuit")
        return values


def _ordered(parts):
    """Join device slices without flattening duty axes or losing result diagnostics."""
    indices, values = zip(*parts, strict=True)
    if len(parts) == 1 and list(indices[0]) == list(range(len(values[0]))):
        return values[0]
    order = np.argsort(np.concatenate(indices))
    first = values[0]
    if isinstance(first, ResultBatch):
        return type(first)._concat(values)[order]
    if isinstance(first, np.ndarray):
        return np.concatenate(values)[order]
    rows = [row for group in values for row in group]
    return [rows[i] for i in order]


def _execute(groups, plan, work):
    queues = [defaultdict(list) for _ in plan.counts[0]]
    out = []
    for (batch, ids), counts in zip(groups, plan.counts, strict=True):
        if batch == len(out):
            out.append([])
        start = 0
        for queue, count in zip(queues, counts, strict=True):
            if count:
                queue[batch].extend(ids[start : start + count])
            start += count
        assert start == len(ids)

    if plan.policy == "sequential":
        for k in range(len(out)):
            _launch([deque([(k, q[k])]) if k in q else deque() for q in queues], work, out, False)
    else:
        _launch([deque(q.items()) for q in queues], work, out, plan.policy == "steal")
    return [_ordered(parts) for parts in out]


def _launch(pending, work, out, steal):
    # Reserve each device's first launch. Only unclaimed, whole solver calls may move.
    active = [(i, q.popleft()) for i, q in enumerate(pending) if q]
    lock = Lock()

    def process(item):
        i, task = item
        while True:
            batch, ids = task
            values = work(i, batch, ids)
            out[batch].append((ids, values))
            with lock:
                if pending[i]:
                    task = pending[i].popleft()
                elif steal and any(pending):
                    task = max(pending, key=len).pop()
                else:
                    return

    if len(active) == 1:
        process(active[0])
    else:
        with ThreadPoolExecutor(len(active)) as pool:
            list(pool.map(process, active))  # Propagate worker exceptions.


class Scheduler:
    """Select a measured allocation across distinct CPU and indexed CUDA devices.

    Devices are ordered. The scheduler maps cuda to cuda:0 and overrides
    engine backends and CPU switching thread counts on its worker copies.
    Multi-device runs require prior calibration on the same workload shape.
    """

    def __init__(self, devices, *, cpu_threads=8):
        self.devices = tuple("cuda:0" if d == "cuda" else d for d in devices)
        for d in self.devices:
            backend(d)
            if d.startswith("cuda:") and d != f"cuda:{int(d[5:])}":
                raise ValueError("use canonical CUDA indices")
        if not self.devices or len(self.devices) != len(set(self.devices)):
            raise ValueError("select one or more distinct devices")
        self.cpu_threads = _positive(cpu_threads)
        self._profiles = {}

    def calibrate(self, engine, loops, *, repeats=3, analyze=None, **options) -> dict[Plan, float]:
        """Time warmed plans including analysis. Return median seconds by plan."""
        batch = Batch(engine, loops, analyze=analyze, **options)
        return self.calibrate_mixed([batch], repeats=repeats)

    def run(self, engine, loops, *, analyze=None, **options):
        """Return one sweep, trace or analysis result per loop, in caller order."""
        return self.run_mixed([Batch(engine, loops, analyze=analyze, **options)])[0]

    def calibrate_mixed(self, batches, *, repeats=3) -> dict[Plan, float]:
        """Return median seconds for joint plans, including contention and analysis."""
        return self._dispatch(tuple(batches), _positive(repeats))

    def run_mixed(self, batches):
        """Return one result collection per independent Batch, preserving both batch and circuit order."""
        return self._dispatch(tuple(batches), None)

    def _dispatch(self, batches, repeats):
        if not batches or not all(isinstance(b, Batch) for b in batches):
            raise ValueError("provide one or more Batch objects")
        signature = tuple(b._signature for b in batches)
        groups = [(k, ids) for k, b in enumerate(batches) for ids in b._groups.values()]
        engines = []
        for b in batches:
            row = [replace(b.engine, backend=d) for d in self.devices]
            if isinstance(b.engine, Switching) and "cpu" in self.devices:
                i = self.devices.index("cpu")
                row[i] = replace(row[i], cpu_threads=self.cpu_threads)
            engines.append(row)

        def work(i, k, ids):
            return batches[k]._run(engines[k][i], ids)

        def execute(plan):
            return _execute(groups, plan, work)

        if repeats is not None:
            independent = []
            if len(batches) > 1 and len(self.devices) > 1:
                for b in batches:
                    profile = self._profiles.get((b._signature,))
                    if profile is None:
                        profile = self._dispatch((b,), repeats)
                    independent.extend(min(profile, key=profile.get).counts)
            families = [type(batches[k].engine) for k, _ in groups]
            scores = benchmark(groups, families, self.devices, execute, work, repeats, tuple(independent))
            self._profiles[signature] = scores
            return scores.copy()
        if len(self.devices) == 1:
            return [work(0, k, range(len(b.loops))) for k, b in enumerate(batches)]
        if signature not in self._profiles:
            raise ValueError("calibrate this workload shape and analysis first")
        scores = self._profiles[signature]
        plan = min(scores, key=scores.get)
        start = perf_counter()
        results = execute(plan)
        elapsed = perf_counter() - start
        scores[plan] += 0.2 * (elapsed - scores[plan])
        return results
