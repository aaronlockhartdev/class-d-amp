"""Bounded, single-host scheduling for independent search and verification batches."""
from collections import Counter, deque
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass
from multiprocessing import get_context
from time import perf_counter


def _worker(cuda=False):
    from numba import set_num_threads

    set_num_threads(1)
    if cuda:
        import cupy as cp

        cp.cuda.Stream(non_blocking=True).use()


@dataclass(frozen=True)
class Resources:
    """Total runnable workers, including one host worker per active analysis stream."""
    cpu_workers: int
    gpu_streams: int = 0

    def __post_init__(self):
        if (type(self.cpu_workers) is not int or type(self.gpu_streams) is not int
                or self.cpu_workers < 1 or not 0 <= self.gpu_streams <= self.cpu_workers):
            raise ValueError('need positive cpu_workers and 0 <= gpu_streams <= cpu_workers')

    def _analysis_pool(self, processes):
        streams = self.gpu_streams or 1
        args = (bool(self.gpu_streams),)
        if processes:
            return ProcessPoolExecutor(streams, mp_context=get_context('spawn'), initializer=_worker, initargs=args)
        return ThreadPoolExecutor(streams, initializer=_worker, initargs=args)

    def execute(self, jobs, *, analysis_processes=False):
        """Advance each generator on the caller thread, without waiting on unrelated jobs.

        Yield (stage, function, inputs) and receive results in input order. Search and
        scan share streams; switching runs in isolated single-threaded processes.
        Use analysis_processes for GIL-heavy, picklable search and scan calls;
        each spawned worker then needs its own CUDA context and memory pool.
        Set numerical library thread limits before importing NumPy/Numba.
        """
        ready = {stage: deque() for stage in ('search', 'scan', 'switching')}
        active, pending = Counter(), {}
        streams = self.gpu_streams or 1  # CPU Numba workqueue isn't reentrant.
        counts, seconds = Counter(), Counter()
        start = perf_counter()

        def advance(job, values=None):
            while True:
                try:
                    stage, fn, items = job.send(values)
                except StopIteration:
                    return
                if stage not in ready:
                    raise ValueError(f'unknown stage: {stage}')
                items = list(items)
                values = [None]*len(items)
                if items:
                    pending[job] = len(items)
                    ready[stage].extend((job, fn, item, i, values) for i, item in enumerate(items))
                    return

        for job in jobs:
            advance(job)
        running = {}
        with (self._analysis_pool(analysis_processes) as analysis,
              ProcessPoolExecutor(self.cpu_workers, mp_context=get_context('spawn'), initializer=_worker) as switching):
            while pending:
                while len(running) < self.cpu_workers:
                    reserve = int(self.cpu_workers > 1 and bool(ready['switching']))
                    limit = min(streams, self.cpu_workers - reserve)
                    if active['scan'] + active['search'] < limit and (ready['scan'] or ready['search']):
                        # Leave one stream for verification while searches continue on the rest.
                        stage = 'scan' if ready['scan'] and (not active['scan'] or not ready['search']) else 'search'
                        pool = analysis
                    elif ready['switching']:
                        stage, pool = 'switching', switching
                    else:
                        break
                    job, fn, item, index, values = ready[stage].popleft()
                    future = pool.submit(fn, item)
                    running[future] = stage, job, index, values
                    active[stage] += 1
                before = perf_counter()
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                seconds['+'.join(s for s in ready if active[s])] += perf_counter() - before
                for future in done:
                    stage, job, index, values = running.pop(future)
                    active[stage] -= 1
                    counts[stage] += 1
                    values[index] = future.result()
                    pending[job] -= 1
                    if not pending[job]:
                        del pending[job]
                        advance(job, values)
        return {'wall_s': perf_counter()-start, 'tasks': dict(counts), 'wait_s': dict(seconds)}
