# Architecture decisions

These notes explain which invariants a change must preserve. The public contracts live in the [API reference](../api/model.md).

## 1. One circuit, two independent solvers

**Decision.** `socd.sim.model.Loop` owns a snapshot of the continuous-time equations and the bridge delay. The periodic solver and the switching solver both consume it. Analysis takes results; execution chooses where to compute them. Neither solver imports the analysis or scheduling packages.

```text
Loop ── Analytic.solve ── candidate cycles ── selected branch ── DistortionModel
  │                             │                                     │
  │                      optional seed                         predicted peaks
  └──── Switching.run ──────── Trace ── windows / mode / spectrum ── measured peaks
```

**Why.** A frequency solution can exist without being reachable at startup. Building switching on an assumed periodic solution would make a comparison circular. A cycle is an explicit optional seed; switching also starts from rest or a saved state. A two-port model preserves dynamics that would be lost in a bridge-to-comparator transfer function, including load states and the measured output.

**Consequence.** Cycle selection belongs to the caller. Returning every accepted mode leaves missing points and multiple solutions visible. A frequency sorting index is not a branch label. A seed is valid only for its original loop instance. Do not deduplicate states based on equal transfer functions.

The caller collects the chosen cycles in a `Branch`. Measurements and predictions take that object rather than a frequency band: a band is shared by circuits that switch at different rates, cannot separate two modes inside it and says nothing about duty. The comparison happens on the finished trace, so the simulation stays independent of the periodic solution.

## 2. Separate persistent data from operations

Models and solver settings are reusable. A prediction model owns expensive characterization. A trace owns an event record and can replay it. Stateless measurements remain functions: a simulation must not need to know which distortion metric will be requested later. The scheduler accepts an operation on a complete slice rather than a catalog of special-cased metrics.

Matching result fields make prediction and measurement comparable, but a method and signal tag are required to distinguish the quantities. A measured output voltage is not a predicted bridge modulation. A prediction has no observed mode or solver status.

## 3. Make failure visible at the right boundary

- Invalid input shapes, missing measurement ports and ambiguous mixed-product definitions are request errors.
- A failed event search returns a partial record, not a shortened success. A missing analytic mode is an empty tuple.
- A rejected distortion row retains the selected lines and diagnostics, with NaN amplitudes. Returning zero would reward a broken circuit in an objective function.
- An untrustworthy numerical crossing and a physically sensitive trajectory are different. Only the former triggers fallback. Neither finite precision nor agreement between two implementations certifies a trajectory.

## Further decisions

- [Solvers and numerical checks](solvers.md): periodic closure, event timing, basis selection and retries.
- [Spectra and prediction](analysis.md): exact integration, output reconstruction and drive balancing.
- [Batching and scheduling](execution.md): layouts, CPU/CUDA ownership, calibration and benchmarks.
