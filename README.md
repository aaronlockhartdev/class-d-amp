# socd

Two simulators for a self-oscillating Class-D amplifier with a linear feedback
network, an ideal comparator and a ±1 bridge. Use **Analytic** to find possible
periodic modes at a duty fraction. Use **Switching** to see which trajectory a
particular initial state and input produce. Neither needs the other to run.

```sh
uv sync --locked
uv run --locked python -W error -m unittest discover -s tests
```

Python 3.13. CPU kernels use Numba; CUDA kernels use CuPy and NVRTC. The public API is in
`socd.sim`, with measurement checks in `socd.analysis`. The previous API and studies are on the local Git branch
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
use `Loop.from_state_space(A, B, C, D=0, delay=...)`: x′ = Ax + Bu,
feedback = Cx + Du, where u is the bridge level. B and C may be vectors
or a column and row, respectively. D is scalar. Like `from_zpk`, this uses
the drive as the comparator threshold, not an input to A's dynamics.
The loop owns a snapshot of the supplied circuit.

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

### Simultaneous tones versus independent frequency sweeps

`tones` accepts an iterable of `Tone` objects, not bare frequencies. Passing
multiple tones adds them to the **same** drive. For a single-tone sweep,
use one initial state per frequency and omit the shared `tones` argument:

```python
import numpy as np
from socd.sim import State

pair = [Tone(f, 0.05) for f in [19000, 20000]]
two_tone = switching.run(amp, .001, tones=pair)
freqs = np.geomspace(1000, 20000, 16)
seeds = [State(amp, np.zeros(amp.poles.size), tones=(Tone(f, .08),)) for f in freqs]
traces = switching.batch([amp] * len(seeds), .001, initial=seeds)
assert len(traces) == len(freqs) and all(t.status is Status.OK for t in traces)
```

These examples illustrate excitation, not a settled distortion measurement.
For a linear dynamic load, include its states and coupling in `from_ports`
and select the desired terminal voltage or current as the second output.
Post-filtering a previously simulated trace is invalid if the load changes
the feedback or switching times.

### Choosing a circuit representation

All constructors support both solvers, CPU/CUDA, batches, tones, steps, replay
and restart. The differences are physical information and execution cost:

| Constructor | Drive | State | Measured output |
|---|---|---|---|
| `Loop.from_zpk` | Comparator threshold | Internal realization | None |
| `Loop.from_state_space` | Comparator threshold | Supplied coordinates | None |
| `Loop.from_ports` | Second input to states and comparator | Supplied coordinates | Second output |

Only ports define `Waveform.output`. All provide bridge and feedback;
`Loop.response` is always the bridge-to-comparator path, **not** closed-loop
audio gain. ZPK cannot infer hidden physical states or the measurement filter.
State matrices preserve those states even if they are invisible in the transfer
function. Both switching backends can change computational basis internally.
This never changes the state coordinates used for restart or measurement.

### Check the operating mode

`Status.OK` means the requested time elapsed, not that the intended mode ran.
Choose a switching band covering the expected duty and load variations. Exclude
startup explicitly. For the first RC example:

```python
from socd.analysis import check_mode

observation = switching.run(loop, 100e-6)
check = check_mode(observation, (200e3, 300e3), start_s=20e-6)
assert check.in_band  # For diagnostics, inspect check.status and check.median_frequency_hz.
```

The check uses complete rising-to-rising **bridge** periods after `start_s`.
It returns the median frequency, cycle count and out-of-band count. Fewer
than `min_cycles` (default 5), including rail traces, gives `INSUFFICIENT`.
Partial simulations give `INCOMPLETE`. All cycles below or all above the band
gives `OUT_OF_BAND`. Excursions or gaps longer than the slowest allowed period
at the boundaries of an otherwise in-band run give `MIXED`. Only `IN_BAND`
passes. Retain the trace and reject other windows for scoring; do not turn
missing measurements into zero distortion. A band cannot distinguish two
orbits with overlapping frequencies or establish local stability.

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
  computes gain and solves the return map. Complementary modal duties share
  a solve. Their edge order reverses, preserving the return-map spectrum.
- Switching batches return `traces[circuit]`. Use the same circuit multiple
  times with different initial states to test perturbations. Each CUDA thread
  follows one trajectory. `switching.cu` specializes FP64 event search for
  1–16 states (including tone generators). Other orders use runtime-sized
  C++ kernels compiled from the same source. Scalar matrices use a closed
  form for monotone crossings. No CPU fallback. Batches group compatible shapes
  and grow event buffers only for traces that need them. Sampling is on
  the host. For a single trace prefer CPU: launch overhead can dominate.

The switching cutoff bounds per-order JIT compilation and thread-local
storage, not the model order. The C++ matrix kernel unrolls the state
loops and keeps a dense matrix and 33 Taylor vectors per thread. The
generic GPU implementation uses runtime-sized workspaces instead. For
scalar matrices its closed form also handles integrators and a threshold
approached asymptotically without spending the search-window budget.

### Automatic kernel selection

`Analytic(backend="cuda")` chooses **per circuit**, even in mixed batches.
It prefers the fast modal scan. If independent exponential modes are unsafe,
it brackets and refines on the GPU with `matrix.cu`. No option, pole splitting,
or CPU retry is needed. Results stay in circuit and duty order.

For physical matrices, the solver checks each candidate against the original
periodic equations, including the sensitivity of the edge mismatch to the
period. If a modal root fails that check, the **whole duty row** is rescanned
once in matrix form on the selected device. Failed rows are grouped into a
single retry batch, preserving the original order. A second mismatch raises
`ArithmeticError`. This does not detect roots missed by a coarse grid.

- The Fig. 2, fitted AES and Ncore loops use the fast path. For a state matrix
  the scan can also use an eigenbasis `A = V diag(p) V⁻¹` if `cond₂(V) < 1e5`
  after state scaling. An integrator at zero has a special formula. Damped
  LC pairs are fine; nonzero purely imaginary poles use the matrix path.
- Two independent states with the same decay rate can use the fast path.
  Two identical RC stages in cascade need a `t exp(p t)` term instead.
  Even distinct poles can have nearly parallel eigenvectors, making a small
  response the difference of huge terms. A finer scan cannot fix this.
- The matrix kernel propagates the coupled equations by scaling and squaring
  the exponential and its integral, then solves for the difference between
  decision states with partial pivoting. It costs more per point and compiles
  once per state count. A genuinely singular periodic response can still
  fail. Neither switching backend requires an eigenbasis.

**Switching (CPU and CUDA).** Reuse the same loop object in a batch to
share circuit preparation across excitations. For eligible physical matrices
the simulator checks the eigenbasis, bridge normalization, comparator
reconstruction and residue cancellation once per circuit. It checks each
excitation's forced response and initial state separately. A sinusoid needs
one rotating complex phasor in the modal kernel. Matrix switching keeps the
original coupled equations, including two real states per tone.

Scalar systems, nondecaying or poorly conditioned modes, unreachable states,
bridge feedthrough, stepped drive and nonzero DC on the drive port stay in
matrix form. Short explicit runs also skip conversion (currently ≤250 µs
for two states, ≤100 µs above that). These are cost heuristics. Native modal
ZPK models do not need conversion.

Each modal attempt uses at most 64 search windows per segment, or the user's
smaller limit. Unresolved searches, nonfinite final states and excessive
local crossing uncertainty trigger one batched matrix retry from the original
seeds with the full user budget on the same device. Native modal ZPK retries
use the equivalent real block equations. Sensitivity alone **does not**
trigger a restart or change the observed operating mode.

For example, the RC cascade below uses the matrix scan. You can pass a cycle
to either switching backend with the **same loop object**:

```python
cascade = Loop.from_state_space([[-1e5, 0], [1e5, -1e5]], [1e5, 0], [0, 1], delay=1e-6)
(idle,) = Analytic(backend="cuda").solve(cascade)  # 67.305 kHz
trace = Switching(backend="cuda").run(cascade, 100e-6, initial=idle)
assert trace.status is Status.OK
```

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
- `trace.timing_uncertainty_s` is the largest estimated local timing error at
  a smooth crossing (residual plus roundoff allowance divided by slope).
  `trace.matrix_retry` records an actual retry, not direct matrix routing.
  Check `trace.numerically_uncertain` even on `OK`: the returned run can
  still exceed `time_tol_s` after a retry. An unresolved run is also uncertain.
- `trace.sensitivity_gain` measures amplification of signed unit timing
  perturbations. `trace.sensitive` flags a gain above 10⁷ for investigation.
  This is a heuristic, not an error bound or a stability classification.
  The diagnostics cover only the returned run. On restart, pending times
  are fixed initial conditions and monitoring starts afresh.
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
CuPy 14.3 (historical environment also had numba-cuda 0.30.4). Each entry is the median of five warm,
synchronized end-to-end calls in milliseconds, including transfers and
host processing. Fig. 2 at 4 Ω, delays from 150 to 160 ns, 500 frequency
points. One duty means idle; otherwise sweep 0.1–0.9.

| Circuits × duties | Archive, no stability | Current, no stability | Archive, stability | Current, stability |
|---|---:|---:|---:|---:|
| 1024 × 1 | 139.26 | 9.99 | 203.73 | 15.31 |
| 256 × 21 | 54.65 | 28.70 | 87.45 | 43.87 |
| 512 × 41 | 115.60 | 101.47 | 212.90 | 158.14 |

The matrix benchmark uses four buffered RC stages (1.00–1.03 kΩ in 10 Ω
steps, 330 pF each), delays from 29.7 to 36.3 ns and duties 0.3, 0.5 and 0.8.
The eigenvector condition number is 1.54 million. With 256 frequency points
and stability enabled, 32 circuits × 3 duties took **17.69 ms on CUDA**
versus **628.94 ms on CPU**. This compares the current solvers, not the
archive. At 33 ns and idle both predict 450.517 kHz.

An initial Numba scan that returned the full grid to Python took **666 ms**
in the last case and was discarded. Both columns now compare custom CUDA
implementations, not isolated kernel times. The methods differ: the archive
sums 500 harmonics and links branches; the rewrite solves periodic segments.

The archive had no CUDA switching kernel. For historical comparison, these
are the first CUDA implementation (`4f65c42`) and its tuned Numba successor
before C++ specialization. Same GPU, starting from rest, no sampling.

| Fig. 2 traces × duration | Initial CUDA | Tuned Numba CUDA | CPU |
|---|---:|---:|---:|
| 4096 × 0.5 ms | 168.44 | 76.47 | 204.33 |
| 1024 × 1 ms | 258.15 | 69.48 | 91.25 |
| 1024 × 0.5 ms, 1 kHz tone at 0.08 | 129.57 | 60.51 | 77.32 |
| 256 × 0.1 ms | 21.76 | 8.83 | 4.84 |

One warp per block distributes work across more GPU cores for modest batches.
The initial event buffer now estimates two decisions per 500 kHz cycle to
avoid replaying long traces unnecessarily. This is an allocation hint, not
a carrier assumption or frequency limit. The event search and tolerance
still determine the timestamps. CPU can win on short traces.

From a checkout with the archive branch available, run the hardware tests
and benchmark against a **trusted** archive worktree:

```sh
uv sync --locked --extra cuda
export SOCD_TEST_CUDA=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m unittest discover -s tests
tmp=$(mktemp -d)
git worktree add --detach "$tmp/old" archive/pre-redesign
NUMBA_CACHE_DIR="$tmp/cache" .venv/bin/python tests/bench_cuda.py "$tmp/old"
git worktree remove "$tmp/old"
```

The benchmark checks frequency, DC offset, gain, spectral radius and
switching timestamps. It exits nonzero if any analytic case is slower than
the archive. Use an idle GPU; a small timing difference can be noise.

### Switching CUDA specialization

Run `.venv/bin/python tests/bench_switching.py` with the CUDA environment above.
It compares runtime-sized and specialized C++ kernels, including trace
assembly, on 14 workloads. It checks decisions, bridge and pending timestamps
(1 ps absolute), final bridge level and state (1e-8 absolute) before timing.
Selected RTX 4070 Ti results, median of seven alternating warm calls in ms:

| Model, drive | Traces × duration | Runtime-sized | Specialized | Speedup |
|---|---:|---:|---:|---:|
| Fig. 2 modal, idle | 4096 × 0.5 ms | 69.11 | 66.81 | 1.03× |
| Fig. 2 modal, 19 + 20 kHz | 256 × 3 ms | 231.00 | 201.79 | 1.14× |
| RC cascade ports, 19 + 20 kHz | 256 × 1 ms | 100.48 | 34.15 | 2.94× |
| Ncore fit ports, 1 kHz | 256 × 0.5 ms | 321.63 | 95.47 | 3.37× |
| Ncore fit ports, 19 + 20 kHz at 0.01 each | 256 × 0.5 ms | 537.69 | 136.72 | 3.93× |

Compare like operating modes: at 0.1 per tone the Ncore fit starts near
25.5 kHz instead of 500 kHz and produces only 26 edges instead of about 497.

### Switching basis benchmark

`tests/bench_basis.py` compares production CUDA routing against forced
matrix switching, including state conversion. It also checks pending and
bridge times, physical final states, restarts and sampled output. After
balancing, write `x = T z`, with eigenvectors scaled so
`z′ = p (z − bridge)`. For each tone, subtract its forced response
`(jωI − A)⁻¹ B_drive` times the input phasor before transforming the initial
state. Add the evolved response back at the end. The measurement still
uses the physical equations.

### Switching fallback stress test

`tests/bench_fallback.py` compares the experimental modal path against
matrix switching on two buffered RC stages. It replays decisions in the
physical RC equations and divides the residual by crossing slope to estimate
local timing error. Inconclusive searches and excessive errors are retried
together from their original states with the full matrix search budget.

With poles −100000 and −100020 rad/s, 10 ns delay and 3 ms duration, the
CUDA modal path returned OK but differed from matrix by up to 3.79 ps over
the trajectory (maximum local estimate 2.96 fs). A 64-window speculative
limit cut the 128 × 100 µs CUDA trial including retries from 237 to 16.5 ms,
versus 15.4 ms for matrix alone. The cap is a cost limit, not an accuracy
criterion. Neither local residuals nor conditioning certify cumulative phase
accuracy or exclude missed crossings.

### Reusing a circuit across excitations and testing sensitivity

`tests/bench_sensitivity.py` compares automatic routing with forced
matrix switching for the same 1,024 two-tone trajectories. Both include
the two monitors. Median of seven warm full CUDA batches on an RTX 4070 Ti
(0.5 ms each, no retries):

| Circuit | Matrix | Automatic |
|---|---:|---:|
| Two-state, coupled input | 67.55 ms | 42.52 ms |
| Ncore fit, ports | 237.33 ms | 84.73 ms |

The sensitivity monitor injects a repeatable sequence of
signed unit timing perturbations. Between events the state perturbation
evolves with the same exponentials. A delayed bridge change adds
`(f_before − f_after) × decision_time_perturbation` to it, where f is the
state derivative. At the next crossing, divide the negative comparator
perturbation by its slope to get the inherited timing shift. The largest
absolute shift is a sensitivity indicator, not a bound.

For the Ncore fit at 19 + 20 kHz, a uniform amplitude sweep agreed with
matrix switching. Deliberately concentrating inputs around the startup
boundary near 0.04457 per tone exposed different event counts and timing
errors above 1 ps despite small local residuals. Sensitivity flagged all
527 disagreements and 96 additional traces out of 1,024 targeted inputs
on this GPU. Counts depend on floating-point behavior. This stress sweep
is not an estimate of failure prevalence, and the monitor checks only one
perturbation sequence.

### Spectral accumulation experiment

`.venv/bin/python tests/bench_spectrum.py` integrates the ±1 bridge directly
between delayed transitions. It compares a 16-thread Ryzen 7 9800X3D host
reduction with a separate GPU reduction on resident events. The GPU can still
return the timestamps, or transfer compact results only. It checks complex
Fourier coefficients including DC to 1e-12 absolute against the host, plus an
independent jump calculation for the first trace. This measures neither
filtered output nor THD/IMD.

For the sampled comparison only, install cuFFT with
`uv pip install 'cuda-toolkit[cufft]>=13,<14'` before running the script.
Both methods use exactly the same simulated events. The FFT samples the raw
bridge at 5 or 50 MHz on the GPU and uses bins aligned with the requested
frequencies. No output filter or anti-alias filter is applied.

Fig. 2 with a 1 kHz tone, pre-prepared jobs, medians of five warm runs in ms.
Includes switching, transfers and reduction, not Python trace construction.
All columns except compact return event times.

| Traces × duration | Lines incl. DC | Host | GPU + events | GPU compact | FFT 5 MHz | FFT 50 MHz |
|---|---:|---:|---:|---:|---:|---:|
| 256 × 1 ms | 6 | 53.00 | 51.57 | 51.25 | 51.48 | 54.74 |
| 1024 × 3 ms | 6 | 172.15 | 155.13 | 152.98 | 156.58 | 203.94 |
| 1024 × 3 ms | 32 | 263.85 | 170.04 | 167.90 | 156.66 | 204.04 |

For the 32-line case, reduction and transfers alone took 19.86 ms for GPU
integration with events vs 6.94 and 54.31 ms for the FFTs. The maximum absolute
complex coefficient differences from direct integration were 0.0148 and
0.000899 respectively, in normalized bridge units, **not** THD errors.
An FFT can be cheaper for many bins but sampling quantizes the edges and
aliases the unfiltered switching harmonics.

Most of the gain comes from reducing on-device, not dropping the events.
Keep the timestamps for mode checks. This benchmark is not a public spectrum
API: it assumes +1 startup without a pending queue.

For a line at frequency f, each constant bridge interval contributes
`level × width × sinc(f × width) × exp(−2πi f × midpoint)`, with NumPy's
normalized sinc. Sum these terms and divide by the observation time. At DC
this is just the time-weighted average. Use actual delayed bridge transitions,
including the partial intervals at the window boundaries. No sampling grid
or FFT is needed, but a finite window can still leak switching energy into
an audio line. A distortion measurement also needs a settled, valid operating
window, a specified output, product frequencies and a normalization rule.
