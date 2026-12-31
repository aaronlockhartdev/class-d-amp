# Switching and replay

Import from `socd.sim`. Switching follows the first comparator crossing and applies queued transitions in time order. No sample clock determines the edge times.

::: socd.sim.Switching

`backend` selects `"cpu"`, `"cuda"` or `"cuda:N"`. Positive `time_tol_s` is a local tolerance in seconds. Positive integer `max_events` and `max_windows` limit event storage and search work respectively. `cpu_threads=None` uses all available Numba threads (see `NUMBA_NUM_THREADS`) for any batch of two or more rows; an explicit value must be a positive integer.

### Run arguments

| Argument | Contract |
| --- | --- |
| `loop` | One loop returns a trace. A collection, even one element, returns a batch. |
| `duration` | Positive elapsed time in seconds, shared across the batch |
| `drive` | Constant or increasing `(time_s, level)` rows starting at zero and ending no later than duration. The final level persists. Omit to inherit, otherwise starts at zero at rest. |
| `tones` | Iterable of [Tone](model.md) summed with the drive, shared by all rows. An empty sequence clears inherited tones. |
| `tones_by_row` | One iterable of simultaneous tones per circuit. Mutually exclusive with `tones`. |
| `initial` | None for rest, a feasible cycle or a state from this loop. For collections supply one seed per row, or omit for all-rest startup. |
| `initial_bridge` | Initial ±1 level when no seed is given |

::: socd.sim.Status
    options:
      merge_init_into_class: false
      members: [OK, UNRESOLVED, EVENT_LIMIT]

| Status | Meaning and next action |
| --- | --- |
| `OK` | Elapsed time reached the request. The bridge may still be stuck on a rail. Check the operating mode. |
| `UNRESOLVED` | A crossing or search interval could not be resolved. Inspect grazing, instantaneous chatter and the search budget. |
| `EVENT_LIMIT` | The decision budget ran out. Shorten the run or increase `max_events`. |

::: socd.sim.Trace
    options:
      merge_init_into_class: false

| Attribute | Meaning |
| --- | --- |
| `status`, `duration_s` | Completion code and actual elapsed time, possibly partial |
| `initial_state`, `final_state` | Boundary states including tone phases and pending transitions |
| `comparator_times_s` | Times of newly made decisions, before transport delay |
| `switching_times_s`, `switching_levels` | Actual edge times including pending toggles and level immediately after each edge |
| `periods_s`, `frequency_hz`, `duty` | Per-cycle arrays; no partial periods. Empty arrays are possible. |
| `timing_uncertainty_s` | Largest estimated local crossing-time error; not cumulative phase error |
| `numerically_uncertain` | Unresolved status, excessive timing uncertainty or nonfinite final state |
| `sensitivity_gain`, `sensitive` | Peak timing-response diagnostic and whether it exceeds 10⁷. A warning, not a solver failure. |
| `matrix_retry` | A modal attempt was repeated with matrix equations. False for direct matrix routing. |

A retry replaces the attempt. Diagnostics describe the returned run only. Restarting resets monitoring. `sample` accepts a positive sample rate in Hz and replays the recorded trajectory without moving its edges.

::: socd.sim.TraceBatch
    options:
      merge_init_into_class: false

`status` is an integer array comparable to `Status.OK`. `duration_s`, `timing_uncertainty_s`, `numerically_uncertain`, `sensitivity_gain`, `sensitive` and `matrix_retry` are per-row arrays. Use `runs[i]` for states, variable-length event arrays and replay.

```python
from socd.sim import Loop, Switching, Status

loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
runs = Switching().run([loop, loop], .001, drive=[(0, 0), (.0005, .1)])
usable = runs[(runs.status == Status.OK) & ~runs.numerically_uncertain]
samples = usable[0].sample(5e6)
assert samples.output is None
```

::: socd.sim.Waveform
    options:
      merge_init_into_class: false

All sampled arrays align with `time_s` on the half-open interval from zero to elapsed duration. At a transition the sample uses the right limit. `bridge` is the applied level and `drive` includes the tones. `feedback − threshold` gives comparator error. `output` is the second port's measurement or `None` for a single-path model. Use [event spectra](measurements.md) instead of a sampled FFT for precision line measurements.
