"""Bridge-line reduction experiment, not a distortion estimator. Run on a CUDA host."""

import math
from statistics import median
from time import perf_counter

import cupy as cp
import numpy as np
from numba import get_num_threads, njit, prange
from reference_loops import figure2

from socd.sim import Loop, State, Switching, Tone, _cuda
from socd.sim.switching import _prepare

_THREADS = 128


@njit
def _interval(start, stop, hz):
    # Integral of exp(-2πift) over one constant bridge interval, including DC.
    width = stop - start
    z = math.pi * hz * width
    amplitude = width * (math.sin(z) / z if z else 1.0)
    phase = -math.pi * hz * (start + stop)
    return amplitude * math.cos(phase), amplitude * math.sin(phase)


@njit(parallel=True)
def host(events, info, delays, frequencies):
    out = np.empty((len(info), len(frequencies)), dtype=np.complex128)
    for i in prange(len(info)):
        n = int(info[i, 5])
        duration = info[i, 1]
        for k in range(len(frequencies)):
            total = 0j
            start = 0.0
            for j in range(n + 1):
                stop = events[i, j] + delays[i] if j < n else duration
                a, b = _interval(start, stop, frequencies[k])
                total += (-1 if j % 2 else 1) * complex(a, b)
                start = stop
            out[i, k] = total / duration
    return out


# Both kernels use the same actual bridge edges: +1 start, no pending queue.
_module = cp.RawModule(
    code=r"""
extern "C" __global__ void lines(const double *events, const double *info, const double *delay,
                                 int stride, const double *hz, double2 *out) {
    int i = blockIdx.x, k = blockIdx.y, lane = threadIdx.x, n = int(info[8*i+5]);
    double duration = info[8*i+1], omega = 3.141592653589793 * hz[k];
    double2 sum = {};
    for (int j = lane; j <= n; j += blockDim.x) {
        double start = j ? events[(j-1)*stride+i] + delay[i] : 0.;
        double stop = j < n ? events[j*stride+i] + delay[i] : duration;
        double width = stop-start, z = omega*width;
        double a = (j%2 ? -width : width) * (z ? sin(z)/z : 1.);
        double s, c;
        sincos(-omega*(start+stop), &s, &c);
        sum.x += a*c;
        sum.y += a*s;
    }
    extern __shared__ double2 work[];
    work[lane] = sum;
    for (int w = blockDim.x/2; w; w /= 2) {
        __syncthreads();
        if (lane < w) {
            work[lane].x += work[lane+w].x;
            work[lane].y += work[lane+w].y;
        }
    }
    if (!lane) out[i*gridDim.y+k] = {work[0].x/duration, work[0].y/duration};
}

extern "C" __global__ void sample(const double *events, const double *info, const double *delay,
                                  int stride, int samples, double rate, double *out) {
    int i = blockIdx.y, j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= samples) return;
    int lo = 0, hi = int(info[8*i+5]);
    while (lo < hi) {
        int mid = (lo+hi)/2;
        if (events[mid*stride+i] + delay[i] <= j/rate) lo = mid+1;
        else hi = mid;
    }
    out[i*samples+j] = lo%2 ? -1. : 1.;
}
"""
)
accumulate = _module.get_function("lines")
sample = _module.get_function("sample")


def compare(count, duration, bins):
    num, den = figure2(4)
    zpk = num.roots(), den.roots(), num.coef[-1] / den.coef[-1]
    delays = np.linspace(150e-9, 160e-9, count)
    loops = [Loop.from_zpk(*zpk, delay=d) for d in delays]
    tone = (Tone(1000, 0.08),)
    jobs = [
        _prepare(State(loop, np.zeros(loop.poles.size, complex), tones=tone), np.zeros((1, 3)), False)
        for loop in loops
    ]
    settings = Switching(backend="cuda")
    hz = np.arange(bins, dtype=float) * 1000
    stride = count + 16 if count % 512 == 0 else count
    capacity = int(duration * 1.2e6)

    def simulate():
        return _cuda._device_batch(jobs, duration, settings, capacity, stride)

    def reduce(batch, mode):
        summary, states, events = batch
        info = summary.get()
        assert not info[:, 0].any() and np.all(info[:, 1] == duration)
        states.get()
        args = events, summary, cp.asarray(delays), np.int32(stride)
        if isinstance(mode, int):
            rate = mode * 1e6
            size = round(duration * rate)
            wave = cp.empty((count, size))
            sample(((size + 255) // 256, count), (256,), (*args, np.int32(size), np.float64(rate), wave))
            indices = cp.asarray(np.rint(hz * duration).astype(int))
            result = (cp.fft.rfft(wave)[:, indices] / size).get()
        elif mode != "host":
            out = cp.empty((count, bins), dtype=cp.complex128)
            accumulate((count, bins), (_THREADS,), (*args, cp.asarray(hz), out), shared_mem=16 * _THREADS)
            result = out.get()
        if mode != "compact":
            times = events[: int(info[:, 4].max())].get()
            if mode == "host":
                result = host(np.ascontiguousarray(times[:, :count].T), info, delays, hz)
        return result

    modes = ["host", "gpu+events", "compact", 5, 50]
    batch = simulate()
    reference = reduce(batch, "host")
    for mode in modes[1:3]:
        np.testing.assert_allclose(reduce(batch, mode), reference, atol=1e-12, rtol=0)
    # Independent check via the actual delayed jumps, including both window boundaries.
    trace = settings.run(loops[0], duration, tones=tone)
    edges, levels = trace.switching_times_s, trace.switching_levels
    dc = np.diff(np.r_[0, edges, duration]) @ np.r_[1, levels] / duration
    s = 2j * np.pi * hz[1:]
    jumps = np.exp(-s[:, None] * edges) @ (2 * levels)
    lines = (1 + jumps - trace.final_state.bridge * np.exp(-s * duration)) / (s * duration)
    np.testing.assert_allclose(reference[0], np.r_[dc, lines], atol=1e-12, rtol=0)
    for mhz in modes[3:]:
        sampled = reduce(batch, mhz)
        rate = mhz * 1e6
        indices = np.rint(hz * duration).astype(int)
        fft = np.fft.rfft(trace.sample(rate).bridge, norm="forward")
        np.testing.assert_allclose(sampled[0], fft[indices], atol=1e-12, rtol=0)
        print(f"{mhz} MHz FFT: max absolute line error {np.max(abs(sampled - reference)):.3g}")
    for full in (False, True):
        samples = {mode: [] for mode in modes}
        for rep in range(5):
            for mode in modes[rep:] + modes[:rep]:
                cp.cuda.runtime.deviceSynchronize()
                start = perf_counter()
                reduce(simulate() if full else batch, mode)
                cp.cuda.runtime.deviceSynchronize()
                samples[mode].append((perf_counter() - start) * 1000)
        print(
            count,
            duration,
            bins,
            "with simulation" if full else "reduction only",
            {k: round(median(v), 3) for k, v in samples.items()},
            flush=True,
        )


if __name__ == "__main__":
    print("Host threads:", get_num_threads())
    for case in [(256, 0.001, 6), (1024, 0.003, 6), (1024, 0.003, 32)]:
        compare(*case)
