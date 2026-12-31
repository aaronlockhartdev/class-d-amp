"""Run against a trusted checkout of archive/pre-redesign as described in README.md."""

import sys
from statistics import median
from time import perf_counter

import cupy as cp
import numpy as np
from reference_loops import figure2

from socd.sim import Analytic, Loop, Switching


def measure(call):
    call()  # Warm JIT, CUDA context, and memory pools.
    cp.cuda.runtime.deviceSynchronize()
    times = []
    for _ in range(5):
        start = perf_counter()
        result = call()
        cp.cuda.runtime.deviceSynchronize()
        times.append(1000 * (perf_counter() - start))
    return median(times), result


def main():
    # The archive's package uses relative imports. Do not import two versions as socd.
    sys.path.insert(0, sys.argv[1] + "/src/socd")
    import sim as old

    num, den = figure2(4)
    zpk = num.roots(), den.roots(), num.coef[-1] / den.coef[-1]
    slower = []
    for count, samples in [(1024, 1), (256, 21), (512, 41)]:
        delays = np.linspace(150e-9, 160e-9, count)
        duties = np.linspace(0.1, 0.9, samples) if samples > 1 else np.array([0.5])
        archive = old.Loop.from_zpk(*zpk, delay=delays)
        loops = [Loop.from_zpk(*zpk, delay=d) for d in delays]
        for stability in (False, True):
            opts = old.SolverOptions(backend="cuda", frequency_points=500, harmonics=500, stability=stability)
            engine = Analytic(backend="cuda", frequency_points=500, stability=stability)
            before, baseline = measure(lambda a=archive, h=duties, o=opts: a.solve(h, options=o))
            after, rows = measure(lambda a=engine, l=loops, h=duties: a.batch(l, h))
            points = [p for row in rows for (p,) in row]
            assert len(points) == samples * count == sum(len(b.duties) for b in baseline.branches)
            for key, tol in [("frequency_hz", 1.0), ("dc_input", 1e-7), ("dc_gain", 0.2)]:
                expected = np.concatenate([getattr(b, key) for b in baseline.branches])
                np.testing.assert_allclose([getattr(p, key) for p in points], expected, atol=tol, rtol=0)
            if stability:
                expected = np.concatenate([b.spectral_radius for b in baseline.branches])
                np.testing.assert_allclose([p.spectral_radius for p in points], expected, atol=1e-7)
            name = f"{count}x{samples}, stability={stability}"
            print(
                f"{name}: archive {before:.2f} ms, current {after:.2f} ms ({before / after:.2f}x)", flush=True
            )
            if after > before:
                slower.append(name)

    # The archived solver did not scan arbitrary state matrices. Use the CPU matrix solver.
    rates = 1 / (330e-12 * np.array([1000, 1010, 1020, 1030]))
    a = -np.diag(rates) + np.diag(rates[1:], -1)
    loops = [
        Loop.from_state_space(a, [rates[0], 0, 0, 0], [0, 0, 0, 1], delay=d)
        for d in np.linspace(29.7e-9, 36.3e-9, 32)
    ]
    duties = [0.3, 0.5, 0.8]
    cpu_ms, cpu = measure(lambda: Analytic().batch(loops, duties))
    gpu_ms, gpu = measure(lambda: Analytic(backend="cuda").batch(loops, duties))
    for left, right in zip(cpu, gpu, strict=True):
        for (p,), (q,) in zip(left, right, strict=True):
            np.testing.assert_allclose(p.frequency_hz, q.frequency_hz, rtol=1e-9)
    print(f"32×3 coupled RC scans: CPU {cpu_ms:.2f} ms, CUDA {gpu_ms:.2f} ms")

    # The archive had no GPU switching backend. Compare its threaded CPU implementation.
    delays = np.linspace(150e-9, 160e-9, 4096)
    archive = old.Loop.from_zpk(*zpk, delay=delays)
    loops = [Loop.from_zpk(*zpk, delay=d) for d in delays]
    before, reference = measure(lambda: archive.transient(0.0005))
    after, actual = measure(lambda: Switching(backend="cuda").batch(loops, 0.0005))
    for a, b in zip(reference, actual, strict=True):
        assert a.status == b.status == 0
        np.testing.assert_allclose(a.switching_times_s, b.switching_times_s, atol=1e-12, rtol=0)
    print(f"4096 traces, 0.5 ms: archive CPU {before:.2f} ms, current CUDA {after:.2f} ms")
    if slower:
        raise SystemExit(f"Slower than archived CUDA: {slower}")


if __name__ == "__main__":
    main()
