"""Warm batch timings, including device transfers, analysis and scheduler reassembly."""

from functools import partial
from statistics import median
from time import perf_counter

import numpy as np

from socd.analysis import DistortionModel, check_mode, measure_thd
from socd.execution import Scheduler
from socd.sim import Analytic, Loop, Switching, Tone


def elapsed(fn):
    fn()
    samples = []
    for _ in range(5):
        start = perf_counter()
        fn()
        samples.append(1000 * (perf_counter() - start))
    return round(median(samples), 2)


def compare(amp, count):
    loops = [amp] * count
    band = (2e5, 3e5)
    opts = {"duration": 0.003, "tones_by_row": [(Tone(1000, 0.01 + i * 0.0001),) for i in range(count)]}
    score = partial(measure_thd, frequency_range_hz=band, start_s=0.001, signal="bridge")
    reference = None
    for device in ("cpu", "cuda:0"):
        run = partial(Switching(backend=device).run, loops, **opts)
        rows = run()
        result = score(rows)
        assert result.valid.all()
        if reference is None:
            reference = result.amplitudes
        else:
            np.testing.assert_allclose(result.amplitudes, reference, atol=1e-10)
        timings = {
            "simulate": elapsed(run),
            "mode": elapsed(partial(check_mode, rows, band)),
            "bridge": elapsed(partial(score, rows)),
            "output": elapsed(partial(score, rows, signal="output")),
            "simulate+bridge": elapsed(lambda run=run: score(run())),
        }
        print(count, device, timings, flush=True)
    queue = Scheduler(["cpu", "cuda:0"])
    engine = Switching()
    queue.calibrate(engine, loops, analyze=score, **opts)
    run = partial(queue.run, engine, loops, analyze=score, **opts)
    np.testing.assert_allclose(run().amplitudes, reference, atol=1e-10)
    print(count, "scheduled simulate+bridge", elapsed(run), flush=True)


if __name__ == "__main__":
    amp = Loop.from_ports([[-1e5]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], delay=1e-6)
    model = DistortionModel(c for (c,) in Analytic().solve(amp, np.linspace(0.2, 0.8, 17)))
    print(
        "Median milliseconds; predict 256:",
        elapsed(lambda: model.predict_thd(1000, drive=np.linspace(0.04, 0.2, 256))),
    )
    for size in (256, 1024):
        compare(amp, size)
