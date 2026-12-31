"""Compare specialized and runtime-sized FP64 switching kernels on CUDA."""

from statistics import median
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import numpy as np
from reference_loops import AES_SECOND, NCORE, figure2, fixture_loop, reconstructed
from scipy.signal import tf2ss

from socd.sim import Loop, Status, Switching, Tone, _cuda


def compare(label, loops, duration, tones=()):
    engine = Switching(backend="cuda")

    def run(i):
        if i:
            return engine.batch(loops, duration, tones=tones)
        with patch.object(_cuda, "_SPECIALIZE_THROUGH", 0):
            return engine.batch(loops, duration, tones=tones)

    # Warm both kernels and verify the actual batch, including delayed events beyond the window.
    edges = 0
    for a, b in zip(run(0), run(1), strict=True):
        edges += len(a.switching_times_s)
        assert a.status == b.status == Status.OK
        assert a.final_state.bridge == b.final_state.bridge
        for left, right in (
            (a.comparator_times_s, b.comparator_times_s),
            (a.switching_times_s, b.switching_times_s),
            (a.final_state.pending_s, b.final_state.pending_s),
        ):
            np.testing.assert_allclose(left, right, rtol=0, atol=1e-12)
        np.testing.assert_allclose(a.final_state.x, b.final_state.x, rtol=0, atol=1e-8)

    times = [[], []]
    for rep in range(7):
        for i in (rep % 2, 1 - rep % 2):
            cp.cuda.runtime.deviceSynchronize()
            start = perf_counter()
            run(i)
            cp.cuda.runtime.deviceSynchronize()
            times[i].append(1000 * (perf_counter() - start))
    before, after = map(median, times)
    print(
        f"{label}, {len(loops)} × {duration * 1000:g} ms ({edges / len(loops):.1f} edges/trace): "
        f"generic {before:.2f} ms, specialized {after:.2f} ms ({before / after:.2f}×)",
        flush=True,
    )


def main():
    num, den = figure2(4)
    z, p, k = num.roots(), den.roots(), num.coef[-1] / den.coef[-1]
    tone = (Tone(1000, 0.08),)
    pair = (Tone(19000, 0.1), Tone(20000, 0.1))
    for count, dt, tones in [
        (256, 0.0001, ()),
        (4096, 0.0005, ()),
        (1024, 0.001, ()),
        (1024, 0.0005, tone),
        (256, 0.003, pair),
    ]:
        loops = [Loop.from_zpk(z, p, k, delay=d) for d in np.linspace(150e-9, 160e-9, count)]
        compare(f"Fig. 2 ({len(tones)} tones)", loops, dt, tones)
    for label, params in [("Ncore", NCORE), ("AES II", AES_SECOND)]:
        compare(label, [fixture_loop(*reconstructed(params))] * 512, 0.0005)
    compare("RC", [Loop.from_zpk([], [-1e5], 1e5, delay=d) for d in np.linspace(8e-7, 12e-7, 1024)], 0.001)

    for count, dt, tones in [(1024, 0.0005, ()), (256, 0.001, pair)]:
        loops = [
            Loop.from_ports(
                [[-1e5, 0], [1e5, -1e5]], [[1e5, 0], [0, 0]], [[0, 1], [0, 1]], [[0, -1], [0, 0]], delay=d
            )
            for d in np.linspace(0.9e-6, 1.1e-6, count)
        ]
        compare(f"RC cascade ports ({len(tones)} tones)", loops, dt, tones)
    num, den, _ = reconstructed(NCORE)
    a, b, c, _ = tf2ss(num[::-1], den[::-1])
    loops = [
        Loop.from_ports(a, np.column_stack((b, 0 * b)), np.vstack([c, c]), [[0, -1], [0, 0]], delay=d)
        for d in np.linspace(170e-9, 175e-9, 256)
    ]
    compare("Ncore ports", loops, 0.0005)
    compare("Ncore ports (1 kHz)", loops, 0.0005, tone)
    # At the larger drive the fit starts in its competing low-frequency mode.
    compare("Ncore ports (19+20 kHz, .01 each)", loops, 0.0005, (Tone(19000, 0.01), Tone(20000, 0.01)))
    compare("Ncore ports (19+20 kHz, .1 each)", loops, 0.0005, pair)


if __name__ == "__main__":
    main()
