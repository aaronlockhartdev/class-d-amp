"""Replay equal work on independent CUDA streams, including the CPU screening work."""
import argparse
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from unittest.mock import patch

import numpy as np

from socd.opt import DEFAULT_OPTIONS
from socd.opt.benchmark import _load, optimize

from .convergence import study
from .performance import _check


def energy_meter():
    import cupy as cp

    nvml = ct.CDLL('libnvidia-ml.so.1')
    device = ct.c_void_p()
    # CUDA_VISIBLE_DEVICES can remap ordinal 0 to a different physical GPU.
    bus = cp.cuda.Device().pci_bus_id
    if nvml.nvmlInit_v2() or nvml.nvmlDeviceGetHandleByPciBusId_v2(bus.encode(), ct.byref(device)):
        raise RuntimeError(f'Cannot initialize NVML on GPU {bus}')

    def joules():
        value = ct.c_ulonglong()
        if nvml.nvmlDeviceGetTotalEnergyConsumption(device, ct.byref(value)):
            raise RuntimeError('No NVML energy counter')
        return value.value / 1000

    return joules


def populations(directory, order):
    for generation in (62, 63):
        for seed in range(229, 233):
            path = directory / f'{order}-{seed}-nsga2' / f'screen/{generation+1:06d}.npz'
            with np.load(path, allow_pickle=False) as data:
                points = data['points']
            yield points, _load(path, points)[0]


def timed(order, options, workers, pipeline, n, joules, run):
    import cupy as cp

    cp.cuda.nvtx.RangePush(f'order={order} workers={workers} pipeline={pipeline}')
    energy = joules()
    start = perf_counter()
    try:
        results = run()
    finally:
        cp.cuda.nvtx.RangePop()
    duration = perf_counter() - start
    energy = joules() - energy
    print(f'{order},{options.precision},{workers},{int(pipeline)},{n},'
          f'{duration:.3f},{n/duration:.1f},{energy/duration:.1f},{1000*energy/n:.2f}', flush=True)
    return results


def live(problem, options, joules, counts):
    """Include NSGA-II, archive updates and checkpoint writes, not finalist verification."""
    import cupy as cp

    with TemporaryDirectory() as directory:
        def run(workers, seed):
            path = Path(directory) / f'{workers}-{seed}'
            with cp.cuda.Stream(non_blocking=True):
                optimize(path, problem, 'nsga2', population=128, generations=4, seed=seed, options=options)
            return path

        run(0, 228)  # Compile before timing.
        seeds = range(229, 237)
        for workers in counts:
            def search(count=workers):
                with ThreadPoolExecutor(count) as pool:
                    return list(pool.map(run, [count]*len(seeds), seeds))

            paths = timed(problem.space.order, options, workers, False, 128*4*len(seeds), joules, search)
            for seed, path in zip(seeds, paths, strict=True):
                for generation in range(4):
                    name = f'screen/{generation+1:06d}.npz'
                    reference = Path(directory) / f'1-{seed}' / name
                    with np.load(reference, allow_pickle=False) as data:
                        x = data['points']
                    _check(_load(path / name, x)[0], _load(reference, x)[0])
            cp.get_default_memory_pool().free_all_blocks()


def bench(problem, batches, options, workers, pipeline, repeats, joules):
    import cupy as cp

    from socd.sim._backends import cuda

    scan = cuda.scan
    lock = Lock()

    def serial_scan(*args, **kwargs):
        # Double buffering: the previous batch can do CPU stability while this one scans.
        with lock:
            return scan(*args, **kwargs)

    def worker(i, rounds):
        with cp.cuda.Stream(non_blocking=True):
            return [(j, problem.evaluate(batches[j][0], options=options))
                    for _ in range(rounds) for j in range(i, len(batches), workers)]

    def run(rounds):
        jobs = [pool.submit(worker, i, rounds) for i in range(workers)]
        return [row for job in jobs for row in job.result()]

    with patch.object(cuda, 'scan', serial_scan if pipeline else scan), ThreadPoolExecutor(workers) as pool:
        for j, result in run(1):
            _check(result, batches[j][1])
        n = sum(len(x) for x, _ in batches) * repeats
        results = timed(problem.space.order, options, workers, pipeline, n, joules, lambda: run(repeats))
        for j, result in results:
            _check(result, batches[j][1])
    cp.get_default_memory_pool().free_all_blocks()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--order', nargs='+', type=int, default=[3, 6, 10])
    parser.add_argument('directory', type=Path, nargs='?', help='convergence checkpoints to replay')
    parser.add_argument('--live', action='store_true', help='run eight short independent NSGA-II searches instead')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--precision', choices=('double', 'mixed'), default='double')
    parser.add_argument('--workspace-mib', type=int, default=DEFAULT_OPTIONS.cuda_workspace_mib,
                        help='CUDA workspace budget per worker, not a device-wide memory cap')
    parser.add_argument('--workers', type=int, nargs='+', choices=range(1, 9), default=[2, 4, 8],
                        help='streams to compare against the serial baseline (default: 2 4 8)')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    if args.live == (args.directory is not None):
        parser.error('supply a checkpoint directory or --live')
    options = replace(DEFAULT_OPTIONS, backend='cuda', precision=args.precision,
                      cuda_workspace_mib=args.workspace_mib)
    counts = sorted({1, *args.workers})
    joules = energy_meter()
    print('order,precision,workers,pipeline,rows,seconds,rows_per_s,watts,mJ_per_row', flush=True)
    for order in args.order:
        problem = study(order)
        if args.live:
            live(problem, options, joules, counts)
            continue
        batches = list(populations(args.directory, order))
        for workers in counts:
            bench(problem, batches, options, workers, False, args.repeats, joules)
        if 2 in counts:
            bench(problem, batches, options, 2, True, args.repeats, joules)


if __name__ == '__main__':
    main()
