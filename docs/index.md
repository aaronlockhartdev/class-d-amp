# Simulating a self-oscillating amplifier

Use **socd** to answer three different questions about one circuit:

| Question | Start with | What you get |
| --- | --- | --- |
| Which periodic modes can exist? | [Analytic.solve](api/analytic.md) | Candidate cycles, gains and local stability |
| Which mode does the circuit reach? | [Switching.run](api/switching.md) | Comparator decisions, delayed bridge edges and final state |
| How large are the unwanted products? | [Distortion](api/distortion.md) | A bridge prediction or a measurement of a simulated signal |

The circuit is linear and time invariant. The relay is ideal, the bridge levels are −1 and +1, and the propagation delay transports every command. Power-stage losses, dead time, protection and nonlinear device behavior are not included. Results describe the model, not measurements on hardware.

## Install from a checkout

Use Python 3.13. From the project root:

```sh
uv sync --locked
uv run python
```

For CUDA, use `uv sync --locked --extra cuda` and `uv run --extra cuda python` on Linux x86-64 with a compatible NVIDIA driver. The CPU path needs no CUDA runtime. First calls can compile kernels; warm them before timing.

## A complete measurement

The following one-state circuit obeys `x′ = 100000 (bridge − x)`. Its comparator sees `x − drive`. The second output measures `x`. A negative comparator error requests +1, applied one microsecond later.

```python
from socd.analysis import check_mode, measure_thd
from socd.sim import Analytic, Loop, Status, Switching, Tone

amp = Loop.from_ports(
    A=[[-1e5]],
    B=[[1e5, 0]],
    C=[[1], [1]],
    D=[[0, -1], [0, 0]],
    delay=1e-6,
)
idle, = Analytic().solve(amp)  # this circuit has one detected idle mode
assert idle.stable
print(round(idle.frequency_hz))  # 261913

trace = Switching().run(amp, .006, initial=idle, tones=[Tone(1000, .08)])
assert trace.status is Status.OK
band = (200_000, 300_000)
mode = check_mode(trace, band, start_s=.002)
assert mode.in_band

result = measure_thd(trace, band, start_s=.002)
if not result.valid:
    raise RuntimeError(result.reason)
print(result.signal, result.db)
```

The **band** checks the switching frequency, not the audio spectrum. The last four milliseconds contain four complete input periods. The measurement uses the output port, so the filter matters. To compare with an analytic prediction, use `signal="bridge"` instead.

## Where to go next

- [Choose a mode and simulate a restart](guides/modes.md) when several cycles are possible.
- [Compare prediction and measurement](guides/distortion.md) at the same drive and on the same signal.
- [Run a batch](guides/batches.md) to vary circuits, tones and devices without changing the analysis.
- [Read the design decisions](architecture/index.md) for numerical assumptions, failure modes and performance tradeoffs.

The reference pages use the public imports in `socd.sim`, `socd.analysis` and `socd.execution`. Times are seconds, frequencies are Hz, roots are rad/s, phases are radians, and amplitudes are peaks unless stated otherwise.
