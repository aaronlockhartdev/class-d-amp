# Plotting computed results

Install the optional extra with `uv sync --locked --extra plot` and run examples
with `uv run --locked --extra plot python`. Simulation alone does not import
Matplotlib. The helpers return Matplotlib axes and never call a solver, `show()`
or `savefig()`. You control layout and output.

```python
import numpy as np
import matplotlib.pyplot as plt
from socd import plot
from socd.sim import Loop

loop = Loop.from_zpk([], [-1e5], 1e5, delay=[1e-6, 1.1e-6])
modes = loop.solve(np.linspace(.2, .8, 31))
fig, axes = plt.subplots(2, sharex=True, layout="constrained")
plot.switching_frequency(modes, row=0, ax=axes[0])
plot.stability(modes, row=0, ax=axes[1])
# fig.savefig("cycles.svg")

f = np.geomspace(20, 1e6, 500)
feedback = loop.response(f)
gain, phase = plot.response(f, feedback, row=0)
plot.response(f, feedback, row=1, axes=(gain, phase))
# plt.show()
```

For a batch, choose one circuit with `row=`. For a single circuit or an
individual branch, omit it. Supply an existing `ax=` to overlay curves.

- `switching_frequency`, `dc_gain` and `stability` accept `Solutions` (a line
  per detected branch), `Sweep` (one branch) or `Characteristics` (the selected
  sweep). Invalid samples leave gaps. The dashed line at radius one marks
  the local stability boundary. Inspect `stability_status` for marginal points.
- `response(f, values)` takes positive increasing frequencies and complex gains
  from `loop.response(f)` or `amp.response(f)`. Sample densely enough for
  phase unwrapping, especially when the delay is large.
- `spectrum(result)` shows the discrete lines in a `Distortion` or
  `Intermodulation` result, in dB relative to the root-sum-square of the
  carrier peaks. Two equal carriers each read −3.01 dB. This is not a broadband
  noise spectrum. Keep bridge estimates and measured outputs distinct.
- `waveform(wave)` takes an already sampled `Waveform`. It displays the bridge
  and either feedback/threshold or measured output/input. For a batch, sample
  one trace, e.g. `wave = traces[0].sample(20e6)`. Consult the trace's
  switching times for pulses too short to see at that sample rate.

## Overview and comparison

`plot.characteristics(result)` returns a 3×2 grid of axes for switching
frequency, gain, stability, comparator input, clearance and slope. Invalid
and unconverged samples are marked on the frequency panel for a characterization.
`plot.compare({"A": first, "B": second})` overlays frequency, gain and stability
for named single-circuit characterizations. Neither calls the simulator.
See the [mode dashboard](quickstart.md#follow-the-fast-mode) and the
[interactive Pareto explorer](first-search.md#3-read-the-tradeoff).
See the [CLI guide](cli.md) for saving the same dashboard with `socd sim`.
