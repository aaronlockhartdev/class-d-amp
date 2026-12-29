# socd

Use socd to study self-oscillating Class-D amplifiers. Find the switching
modes of a feedback loop, test a driven amplifier, or search for a controller
that meets a set of design requirements.

## Start here

- [First simulation](quickstart.md) · Find three oscillations in one model and
  plot the stability of the one you want. Python 3.13, CPU only.
- [First controller search](first-search.md) · Compare two search methods,
  read the tradeoffs and test a saved design by switching simulation.

## Choose the model

| What do you have? | Where to start |
| --- | --- |
| Feedback poles, zeros and a delay | [Loop.from_zpk](api.md#loop) |
| Controller and filter states, possibly shared between paths | [Feedback models](models.md) |
| An input path and a measured output | [Amplifier](api.md#amplifier) and [distortion](distortion.md) |
| A circuit that starts correctly but fails after clipping | [Transient recovery](transients.md#overload-and-recovery) |
| Design bounds, loads and performance targets | [Configure a search](optimization.md) |
| A saved study directory | [Read the results](results.md) or [resume a run](cli.md) |

## What can I conclude?

A periodic solution tells you a cycle exists in the model. [Switching
stability](stability.md) tests small disturbances near that cycle. A
[transient](transients.md) tests what happens from a particular starting
state. None of these alone establishes how hardware will behave.

See [reference circuits](putzeys-validation.md) for the differences between
analytical checks, fitted models and published hardware measurements.
