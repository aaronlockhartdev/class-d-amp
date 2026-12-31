# Compare prediction and measurement

A drive amplitude and a bridge amplitude are generally different. Match the **drive**, **signal**, **line selection** and **branch** before comparing dB values.

## Characterize once

```python
import numpy as np
from socd.sim import Analytic, Loop, Switching, Tone
from socd.analysis import Branch, DistortionModel, measure_thd, measure_imd

amp = Loop.from_ports(
    [[-2e6, 0], [1e6, -1e6]], [[2e6, 0], [0, 0]],
    [[0, 1], [0, 0]], [[0, -1], [1, 0]], delay=300e-9,
)
duties = np.linspace(.2, .8, 17)
sweep = Analytic().solve(amp, duties)
branch = Branch(c for (c,) in sweep)  # require exactly one detected mode per duty
model = DistortionModel(branch)
idle = branch.idle
```

The characterized modulation range here is −0.6 to +0.6 because `m = 2 duty − 1`. A two-tone prediction must accommodate both signs of the **sum** of the bridge peaks. For a multimode circuit, select one continuous, stable branch explicitly before constructing the model.

## Compare a single tone

```python
sim = Switching()
pred = model.predict_thd(1000, drive=.25)
trace = sim.run(amp, .006, initial=idle, tones=[Tone(1000, .25)])
obs = measure_thd(trace, branch, start_s=.002, signal="bridge")
assert pred.valid and obs.valid
print(pred.amplitudes[0], obs.amplitudes[0])  # about 0.1911, not 0.25
print(pred.db, obs.db)  # both about -62.61
```

Use `modulation=.25` instead to request a bridge fundamental of 0.25. That is a different experiment. The predictor estimates the bridge only. For actual filtered voltage, measure `signal="output"` on a circuit built with `Loop.from_ports`.

## Compare two tones

```python
freq = [19_000, 20_000]
drive = [.2, .2]
tones = [Tone(f, a) for f, a in zip(freq, drive, strict=True)]
pair = sim.run(amp, .006, initial=idle, tones=tones)
predicted = model.predict_imd(freq, drive=drive, order=3, bandwidth_hz=22_000)
measured = measure_imd(pair, branch, start_s=.002, signal="bridge",
                       order=3, bandwidth_hz=22_000)
assert predicted.valid and measured.valid
print(measured.frequencies_hz)  # 19000, 20000, 1000, 18000, 21000
print(measured.products)        # (-1,1), (2,-1), (-1,2)
```

The common period is 1 ms. A 4 ms window contains four periods. A 4.1 ms window does not; measurements reject it instead of silently moving lines to nearby bins. Both carriers enter the denominator, including when the product bandwidth excludes a carrier.

## Check convergence

1. Repeat the measurement with more settling time and the same coherent window. Then increase the number of complete periods. Compare the individual products as well as the ratio.
2. Refine the duty grid and repeat the analytic calculation. The interpolation error can dominate very small products: at −159 dB a 17-point sweep was 0.2 dB off, a 33-point one 0.01 dB.
3. Inspect `measured.mode`, `measured.sensitive` and the trace diagnostics. A predicted value does not establish that the simulated amplifier stayed on the selected branch.

For automated sweeps, mask invalid rows before ranking. An invalid result has a reason and a NaN ratio; zero distortion has a valid ratio of zero and a level of negative infinity. See the [reference](../api/distortion.md) for rejection reasons.
