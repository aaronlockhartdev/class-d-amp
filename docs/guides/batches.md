# Run batches on CPU and CUDA

## Choose the axes

| Call | Evaluation axes |
| --- | --- |
| `solve(loop, duty)` | None; returns a tuple of modes |
| `solve(loops, duties)` | Circuit × duty; either scalar removes its own axis |
| `run(loops, duration, tones=...)` | One trajectory per circuit with shared tones |
| `run(loops, duration, tones_by_row=...)` | One trajectory per circuit with independent tones |
| `measure_spectrum(traces, frequencies)` | Trace × Fourier line |
| `measure_thd(traces, branch)`, `measure_imd(traces, branch)` | One result per trace |
| `model.predict_thd(f, drive=a)` | Broadcast shape of `f` and `a` |
| `model.predict_imd(f, drive=a)` | Broadcast leading axes; last axis holds a pair |

Singleton collections keep their axes. Indexing all evaluation axes returns a scalar result, except that an analytic cell always holds a tuple. Slices and masks retain batch behavior. Index a single row before reading its exact variable-length data.

```python
import numpy as np
from socd.sim import Analytic, Loop, Switching, Tone
from socd.analysis import Branch, DistortionModel, measure_thd

amp = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
duties = np.linspace(.2, .8, 17)
cells = Analytic().solve([amp, amp], duties)
assert cells.shape == (2, 17)
branch = Branch(c for (c,) in cells[0])
model = DistortionModel(branch)
freq = np.array([1000, 2000, 5000])
grid = model.predict_thd(freq[:, None], drive=[.04, .08])
assert grid.shape == (3, 2)

loops = [amp] * len(freq)
options = dict(duration=.006, tones_by_row=[(Tone(f, .08),) for f in freq])
runs = Switching().run(loops, **options)
results = measure_thd(runs, branch, start_s=.002, signal="bridge")
print(results[results.valid].db)
print(results[0].frequencies_hz, results[0].amplitudes)
```

To excite one circuit simultaneously at two frequencies, pass two tones in `tones`, not two rows. To measure rows with different settling times, pass a vector of `start_s` values. Use [thd_sweep](../api/distortion.md) for widely spaced independent frequencies that need different run lengths.

## Include analysis in calibration

```python
from functools import partial
from socd.execution import Batch, Scheduler

score = partial(measure_thd, branch=branch, signal="bridge", start_s=.002)
jobs = [
    Batch(Analytic(), loops, duty=[.4, .5, .6]),
    Batch(Switching(), loops, analyze=score, **options),
]
scheduler = Scheduler(["cpu"])  # use ["cpu", "cuda:0"] on a CUDA host
timings = scheduler.calibrate_mixed(jobs, repeats=2)
print(min(timings, key=timings.get))
cycles, measured = scheduler.run_mixed(jobs)
assert cycles.shape == (3, 3)
np.testing.assert_allclose(measured.db, results.db, atol=1e-5)
```

A callback receives **one batch per device slice** and must return one row per input circuit, in the same order. It may run concurrently and repeatedly during calibration. It must not depend on a fixed partition size, mutate the inputs or combine unrelated rows. Do not close over a full-batch vector of start times unless the callback derives the appropriate slice itself. A collection of branches is safe: each trace finds its own by circuit, whatever the slice.

For one job, use `calibrate` and `run` with identical engine settings and the same callback object. One device can run without calibration. For several devices, recalibrate after changing a workload's shape or analysis. Recalibrate after substantial changes to circuit behavior even if the shape still matches.

## Measure throughput

For CUDA use an indexed device, for example `Switching(backend="cuda:0")`. Keep the returned `TraceBatch` intact when measuring: extracting scalar traces first discards the device-side reduction path. GPU execution still uses the host for verification and output reconstruction.

Time the operation you intend to repeat, including analysis. Exclude cold compilation unless startup latency is the goal. Run `uv run --extra cuda python tests/bench_pipeline.py` for a CPU/CUDA comparison. Results depend on the device, circuit order, event count, number of lines and sharing of circuit objects.
