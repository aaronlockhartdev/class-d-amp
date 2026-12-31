# socd

Two simulators for a self-oscillating Class-D amplifier with a linear feedback
network, an ideal comparator and a ±1 bridge. Use **Analytic** to find possible
periodic modes at a duty fraction. Use **Switching** to see which trajectory a
particular initial state and input produce. Neither needs the other to run.

```sh
uv sync --locked
uv run --locked python -W error -m unittest discover -s tests
```

Python 3.13. The first call compiles Numba kernels. The public API is in
`socd.sim`. The previous API and studies are on the local Git branch
`archive/pre-redesign` at `bd51925`.

## Compare both solvers

```python
from socd.sim import Analytic, Loop, Status, Switching, Tone

# x' = 100000 (bridge - x). Command +1 when x < drive.
loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
analytic = Analytic()
switching = Switching()

idle, = analytic.solve(loop)  # Unpack only when you expect exactly one mode.
print(round(idle.frequency_hz), idle.stable)  # 261913 True
trace = switching.run(loop, 100e-6)  # Independent startup from zero.
assert trace.status is Status.OK
assert abs(trace.frequency_hz[-1] - idle.frequency_hz) < 1e-3

for modes in analytic.sweep(loop, [.3, .5, .7]):
    for mode in modes:
        print(mode.duty, mode.frequency_hz, mode.dc_gain, mode.spectral_radius)
        if mode.state is not None:
            check = switching.run(loop, 20e-6, initial=mode)
            assert check.status is Status.OK
            assert abs(check.duty[0] - mode.duty) < 1e-8
```

One `Loop` represents one circuit. Use seconds, Hz, duty in (0, 1), and
**rad/s** for poles and zeros. Supply the path **before** inversion and delay.
`loop.response(f)` includes the delay but not inversion. For physical states
use `Loop(A, B, C, D=0, delay=...)`: x′ = Ax + Bu, feedback = Cx + Du,
where u is the bridge level. Both constructors take the comparator threshold
as the drive. The loop owns a snapshot of the supplied circuit.

### Explicit input and measurement

```python
# Inputs [bridge, drive]; outputs [comparator error, measured voltage].
# x' = 100000 (bridge - x), error = x - drive, measured = x.
amp = Loop.from_ports([[-1e5]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], delay=1e-6)
trace = switching.run(amp, .002, drive=[(0, 0), (.001, .1)], tones=(Tone(1000, .2),))
assert trace.status is Status.OK
wave = trace.sample(5e6)
assert wave.output is not None
continued = switching.run(amp, .001, initial=trace.final_state)
assert continued.status is Status.OK
```

Negative error commands +1. The second column of B drives the states; the
second column of D gives direct feedthrough. No audio wiring or filter is
inferred from the feedback path. For a prescribed duty the analytic solver
finds the constant drive and mean state together. If nonunique, it returns
one representative, not a classification of all equilibria.

## CPU and CUDA

CPU is the default. On Linux x86-64 with an NVIDIA driver supporting CUDA
13, install with `uv sync --locked --extra cuda` and keep `--extra cuda` on
`uv run`. Both solvers accept `backend="cpu"` or `backend="cuda"` and return
the same host types. A requested but unavailable backend raises an error.

```python
loops = [Loop.from_zpk([], [-1e5], 1e5, delay=d) for d in (1e-6, 1.1e-6)]
device = "cpu"  # or "cuda"
rows = Analytic(backend=device).batch(loops, duties=[.3, .5])
seeds = [row[1][0] for row in rows]  # Each RC has one idle solution.
traces = Switching(backend=device).batch(loops, 50e-6, initial=seeds)
assert all(t.status is Status.OK for t in traces)
```

- Analytic batches return `rows[circuit][duty][mode]`. Hand-written FP64
  CUDA kernels in `edges.cu` bracket roots across circuits, duties and
  frequencies, compact hits and refine on-device. Host code checks polarity,
  computes gain and solves the return map. The CUDA scan needs a well-conditioned
  eigenbasis; for defective systems use CPU. Complementary modal duties share
  a solve. Their edge order reverses, preserving the return-map spectrum.
- Switching batches return `traces[circuit]`. Use the same circuit multiple
  times with different initial states to test perturbations. A Numba CUDA
  thread follows one trajectory, using the same event code as CPU. Event
  order within each trace is sequential. Batches group compatible shapes
  and grow event buffers only for traces that need them. Sampling is on
  the host. For a single trace prefer CPU: launch overhead can dominate.

## Fidelity and interpretation

- `Analytic(frequency_range_hz=(1e3, 1e6), frequency_points=256,
  frequency_rtol=1e-12, waveform_points=96, stability=True)`. Search both
  crossing directions on a logarithmic grid, refine brackets and check
  comparator polarity on each constant-drive segment. Increase both point
  counts and compare modes. `stability=False` skips the return map, not
  polarity checks. `solve` returns a frequency-sorted tuple; `sweep` returns
  one tuple per duty in the order supplied. **Index is not branch identity.**
  An empty tuple means no accepted root was detected, not proof of absence.
- A `Cycle` gives the frequency, modulator offset `dc_input`, local gain
  `dc_gain = d(2h−1)/d(dc_input)`, and a state immediately after the rising
  comparator decision. **Pass the cycle itself** as `initial`. A missing state
  means DC balance failed: the AC solution cannot run on this circuit.
  For example, changing the threshold cannot stop an integrator drifting.
  A singular derivative yields NaN gain. `stable` is true for attracting
  cycles, false for repelling ones and None when untested, infeasible or
  within 1e-6 of unit spectral radius. Attraction is local, not a startup test.
- `Switching(time_tol_s=1e-15, max_events=100_000, max_windows=8192)`.
  Change the event-time tolerance to trade refinement work for accuracy on
  numerical crossings. Scalar exponential crossings use closed forms.
  The other settings bound decisions per run and search intervals per
  segment. Check `trace.status`: `EVENT_LIMIT` or `UNRESOLVED` means a partial
  trace. `OK` means elapsed time, even on a rail. A near-tangent contact,
  instantaneous chatter or exhausted search budget can be unresolved.
- `drive` is a level or increasing (time, level) steps starting at zero.
  `tones` adds continuous sinusoids with peak amplitude and optional phase in
  radians. On restart with the same loop, time starts at zero and drive,
  tone phases and pending transitions carry over. Pass `tones=()` to stop
  them. At rest `initial_bridge` defaults to +1. Explicit matrices retain
  physical coordinates; ZPK state coordinates are internal to that loop.
- `comparator_times_s` records decisions. `switching_times_s` records actual
  delayed transitions, including pulses shorter than the delay. Frequency
  and duty use complete rising-to-rising bridge cycles. `sample(rate)` replays
  events on [0, duration), taking right limits. Changing rate cannot move
  edges. Comparator error is `wave.feedback - wave.threshold`.

The periodic analysis requires two transverse decisions per period and
delay shorter than **both** pulse widths. Switching has no such restriction.
A finite grid can miss tangencies, closely spaced roots or short extra
pulses. Singular resonances, very stiff or growing dynamics and ill-conditioned
realizations may defeat floating-point analysis. Neither solver includes
dead time, saturation, overload protection or component nonlinearities.

## Numerical basis and review of the archived design

The starting point is Bruno Putzeys,
[*Globally Modulated Self-Oscillating Amplifier with Improved Linearity*](https://www.hypex.nl/media/3f/62/4a/1682342035/Globally%20modulated%20self-oscillating%20amplifier.pdf)
(AES 2009, §§4–5). With signed feedback H = −G exp(−s delay), the comparator
must see the same value immediately **before** both decisions. Equality
alone is insufficient: §6.2 notes that resonances can force extra transitions.
The independent `harmonic_error(loop, f, duty, harmonics=N)` evaluates falling
minus rising feedback using weights (1−cos(2πnh))/n. It handles the direct
term at its left limits. For strictly proper loops at idle, N=1 recovers
the classical phase test, not the square-wave solution.

1. **One orbit for frequency, gain and stability.** The archive differentiated
   a truncated Fourier sum in `_backends/cpu/harmonics.py`, then separately
   refined the period in `stability.py`. At 500 harmonics the RC example above
   gave gain 10.163318; the closed-form derivative gives 10.153669. The new
   solver propagates both pulse widths analytically and differentiates edge
   equality including the variation of period. It uses the offset polarity of
   Eq. 12 and Fig. 11: feedback at the edge minus mean feedback in our G
   convention. This is generally **not** the applied drive.
2. **Separate ripple and DC balance.** For zero-mean bridge ripple the mean
   state is zero. Integrating x′ over a period then enforces periodic closure
   without inverting A. `_periodic.py` solves for that state using integrals
   of the matrix exponential; `_modal.py` uses scalar exponentials for
   well-separated stable poles. The mean state and external bias are solved
   separately. Repeated poles and hidden physical states are retained.
3. **Keep competing modes visible.** The old branch matcher used a frequency
   ratio gate and added intermediate duties. A missing sample could split a
   branch. The new API reports modes independently instead of silently
   selecting or linking them. For stability each interval maps perturbations
   by (I − vC/(Cv)) exp(A Δt), with v the incoming state velocity. Restrict
   the two-step product to C δx = 0 to remove the arbitrary time shift.
   Tests independently perturb and re-time both events.
4. **Keep event search, remove duplicated work.** The useful parts of the
   archived switching solver were bounded first-crossing searches and the
   transport queue. Sampling now reuses the bounded exponential expansion
   instead of calling a dense matrix exponential at every split. Continuous
   tones, steps and startup use the same event engine.
5. **Smaller API, breaking change.** Replace `Amplifier` with `Loop.from_ports`,
   `loop.solve` with `Analytic.solve`, and `loop.transient` with `Switching.run`.
   Use `batch` instead of broadcasting circuit axes across constructors.
   Optimizer-specific characterization, fixed-input mode enumeration,
   THD/IMD estimators, plotting, CLI and studies remain in the archive.

### Cross-checks

- AES Fig. 2, 4 Ω: with the drawn **160 ns** delay the loaded circuit gives
  475.92 kHz by phase and 449.37 kHz by periodic solution. Changing only
  the delay to **150 ns** gives 494.09 and 466.26 kHz, matching the printed
  494 and 466 kHz. Both cases are tested; the cause is unknown.
- Fig. 4, H = 1 − 10⁶/s: the archived default gave 249.797 kHz before
  refinement. The new solution gives 250 kHz directly. With mean drive
  cancelled, f = 10⁶ h(1−h) Hz. See `tests/test_putzeys.py`.
- Figs. 16 and 20: the reconstructed loops predict 14 held-out normalized
  gain readings each with RMS errors 0.0092 and 0.0045. The test interpolates
  against normalized modulator input, not duty. These readings were digitized
  from model plots in the archive.
- Putzeys’ [Ncore paper, §§5.2–5.3](https://www.hypex.nl/media/41/a4/c1/1697639958/Ncore%20Technology.pdf)
  discusses competing solutions near 26 and 500 kHz. The archived fit in
  `tests/reference_loops.py` gives attracting modes at 25.59 and 496.15 kHz
  and a repelling one at 68.21 kHz. This last result belongs to the fit.
  The Ncore and AES prototype parameters are reconstructions of published
  plots, not schematics. The overload test omits active stabilization.
  These are model checks, not bench validation.

### Local CPU timings

Warm Python 3.13 on Apple silicon, median of five batches of five calls,
milliseconds per call, excluding circuit construction and JIT compilation.
Both analytic runs used 500 frequency points, 96 polarity checks per segment
and stability enabled. The archive also used 500 harmonics and branch tracking.

| Case | Archive | Rewrite |
|---|---:|---:|
| Fig. 2 ZPK, 160 ns, idle | 3.63 | 0.081 |
| Same, 41 duties from 0.1 to 0.9 | 6.53 | 1.26 |
| Same, 1 ms switching from rest | 0.77 | 0.55 |
| Ncore fit, explicit ports, 1 ms switching | 2.43 | 2.02 |
| Same including 5 MHz replay | 14.64 | 3.16 |

The largest gain is in the modal frequency search. General systems without
a well-conditioned eigenbasis use matrix exponentials on the search grid
and can be slower. Timings are workload-specific, not performance guarantees.

### CUDA benchmark and parity gate

Measured on an RTX 4070 Ti (driver 620.85.02), Python 3.13, CUDA 13,
CuPy 14.3 and numba-cuda 0.30.4. Each entry is the median of five warm,
synchronized end-to-end calls in milliseconds, including transfers and
host processing. Fig. 2 at 4 Ω, delays from 150 to 160 ns, 500 frequency
points. One duty means idle; otherwise sweep 0.1–0.9.

| Circuits × duties | Archive, no stability | Current, no stability | Archive, stability | Current, stability |
|---|---:|---:|---:|---:|
| 1024 × 1 | 139.26 | 9.99 | 203.73 | 15.31 |
| 256 × 21 | 54.65 | 28.70 | 87.45 | 43.87 |
| 512 × 41 | 115.60 | 101.47 | 212.90 | 158.14 |

An initial Numba scan that returned the full grid to Python took **666 ms**
in the last case and was discarded. Both columns now compare custom CUDA
implementations, not isolated kernel times. The methods differ: the archive
sums 500 harmonics and links branches; the rewrite solves periodic segments.
For 4096 switching traces of 0.5 ms, Numba CUDA took 216 ms versus 325 ms
for the archived threaded CPU solver. There was no archived CUDA switching
kernel. Do not extrapolate these ratios to smaller batches or different models.

From a checkout with the archive branch available, run the hardware tests
and benchmark against a **trusted** archive worktree:

```sh
uv sync --locked --extra cuda
export SOCD_TEST_CUDA=1 NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS=0 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m unittest discover -s tests
tmp=$(mktemp -d)
git worktree add --detach "$tmp/old" archive/pre-redesign
NUMBA_CACHE_DIR="$tmp/cache" .venv/bin/python tests/bench_cuda.py "$tmp/old"
git worktree remove "$tmp/old"
```

The benchmark checks frequency, DC offset, gain, spectral radius and
switching timestamps. It exits nonzero if any analytic case is slower than
the archive. Use an idle GPU; a small timing difference can be noise.
