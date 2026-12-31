"""Normalize analysis inputs once, including the device backing of sliced trace batches."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import get_num_threads

from socd.sim import Status, Trace, TraceBatch
from socd.sim.model import real


class Windows:
    def __init__(self, trace, start_s):
        self.scalar = isinstance(trace, Trace)
        self.rows = [trace] if self.scalar else list(trace)
        if not self.rows or not all(isinstance(t, Trace) for t in self.rows):
            raise ValueError("expected one trace or a nonempty sequence of traces")
        n = len(self.rows)
        start = real(start_s, "start_s")
        self.start = np.ascontiguousarray(np.broadcast_to(start, (n,)))
        self.end = np.array([t.duration_s for t in self.rows])
        self.complete = np.array([t.status == Status.OK for t in self.rows])
        if np.any(self.start < 0) or np.any(self.complete & (self.start >= self.end)):
            raise ValueError("need 0 <= start_s < duration")
        if isinstance(trace, TraceBatch):
            self.device = [trace._results[i].device_edges for i in trace._indices]
            self.workers = trace._workers
        else:
            self.device = [None] * n
            self.workers = None

    def parallel(self, fn, n):
        workers = self.workers or min(8, get_num_threads())
        if n < 32 or workers == 1:
            fn(0, n)
        else:
            size = (n + workers - 1) // workers
            with ThreadPoolExecutor(workers) as pool:
                tasks = [pool.submit(fn, i, min(i + size, n)) for i in range(0, n, size)]
                for task in tasks:
                    task.result()
