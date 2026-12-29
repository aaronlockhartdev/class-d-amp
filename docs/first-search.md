# First controller search

Design a feedback network with one adjustable pole and zero. You’ll compare
a Sobol sample with NSGA-II, then take one design out of the search and
check a distortion prediction. Use the repository root and a new
`runs/lead` directory on Linux or macOS. If you already ran the README example, reuse it
from step 3.

## 1. Set the design limits

```sh
uv sync --locked --extra opt --extra plot
source .venv/bin/activate
socd opt describe examples/optimization/lead.py
```

Open `examples/optimization/lead.py`. The study uses this definition:

```python
from socd.opt import Architecture, Controller, Objective, Problem, Range, RealPole, RealZero, Study

lead = Controller(
    poles=[RealPole(Range(220e3, 660e3, "pole_hz"))],
    zeros=[RealZero(Range(60e3, 210e3, "zero_hz"))],
)
problem = Problem(
    Architecture.from_paths(lead),
    [Objective("distortion_db", -40, 50), Objective("audio_gain_db", 65, 15)],
)
study = Study(problem, methods=["sobol", "nsga2"], seeds=[229],
              population=16, budgets=[32, 64], verify=2, simulate=1)
assert study.evaluations == 128
```

This is an order-three loop: one controller state plus the two states of
the default output filter (30 µH, 680 nF, 4 Ω, 150 ns delay). Controller
frequencies here are **Hz**. The feedback comes from the capacitor voltage.

The [default requirements](optimization.md#requirements) include 400–600 kHz
idle and local stability over 10–90% duty. Keep those constraints for the
first run. The two objectives ask for lower distortion and higher minimum
audio loop gain. The numbers in `Objective` set the direction and scale;
they don't reject designs.

## 2. Start the search

```sh
socd opt run examples/optimization/lead.py --out runs/lead
```

The first checkpoint screens 32 designs for each method. The next one
adds 32 per method, for 128 screen evaluations in total. At each
checkpoint, each method also rechecks up to two candidates adaptively
and tests one passing candidate in a switching simulation.

For longer runs, use `socd opt watch runs/lead` in another terminal. If
interrupted, use `socd opt resume runs/lead` instead of starting over.

## 3. Read the tradeoff

```sh
socd opt report runs/lead
socd opt pareto runs/lead
```

With the locked dependencies and seed above, the last checkpoint gave:

| Method | Feasible | Screen hypervolume | Adaptive passed | Switching on mode |
| --- | ---: | ---: | ---: | ---: |
| Sobol | 32/64 | 0.1725 | 2/2 | 1/1 |
| NSGA-II | 46/64 | 0.1811 | 2/2 | 1/1 |

NSGA-II covered more of the objective space in this small run. One seed
isn't enough to choose an algorithm. And the last column only checks
whether the spectrum is usable. Even a design marked `ok` can miss the
distortion targets.

For a visual comparison, launch the optional read-only explorer:

```sh
uv run --locked --extra opt --extra plot --with marimo marimo run examples/optimization/explorer.py
```

Select `sobol-229:3:4` in the table. Moving left reduces estimated distortion;
moving up increases gain. The circled design trades a little gain for a
lower distortion estimate. The two methods have separate Pareto fronts.

![Explorer with the Sobol design selected, its position in the tradeoff plot and its pole and zero below](images/explorer.png)

## 4. Check the same design in the simulator

Return to the activated environment and start `python`. The selected design has a pole near 389 kHz and a zero near 136 kHz.
The switching report uses a different ID because it records the row in
the adaptive recheck. Match coordinates before comparing results.

```python
from socd.opt import Run

run = Run.open("runs/lead")
screen = run.candidate("sobol-229:3:4")
checked = run.candidate("sobol-229:adaptive-4-2:0")
assert screen.coordinates == checked.coordinates
print(checked.parameters, checked.metrics)
print(checked.switching[0])  # first plant, CSV fields are strings

amp = checked.amplifier()
result = amp.characterize((.1, .9))
assert result.full_duty_coverage and result.converged
print(round(result.idle_frequency_hz))  # 496385
```

In the same Python session, repeat one test outside the optimizer. Scale
the input for a **bridge** fundamental of 0.25 peak at 1 kHz:

```python
drive = .25 / abs(amp.response(1000))
tone = amp.distortion(1000, input_amplitude=drive, cycles=16, bandwidth_hz=22000)
print(round(tone.thd_db, 1))  # -112.6 dB
assert abs(tone.thd_db + 112.55) < .1
```

That one tone beats the −110 dB THD target. The report gives **−88.61 dB**
because it records the worst of four THD tests, including larger amplitudes
and 6 kHz. The worst simulated IMD was −95.26 dB. The adaptive estimate
predicted only 4.51 dB excess distortion, but the switching result exceeds
the THD target by 21.39 dB. This design needs work.

Next, [interpret the metrics](results.md) or [add a second load](optimization.md#python-experiments).
