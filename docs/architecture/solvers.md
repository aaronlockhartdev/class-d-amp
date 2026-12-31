# Solvers and numerical checks

## Periodic closure instead of a harmonic cutoff

**Problem.** A single-harmonic phase test need not locate a square-wave orbit. A truncated harmonic sum also makes the gain derivative depend on the cutoff. The reference is the equal-edge condition in Putzeys, [Globally Modulated Self-Oscillating Amplifier with Improved Linearity](https://www.hypex.nl/media/3f/62/4a/1682342035/Globally%20modulated%20self-oscillating%20amplifier.pdf), sections 4–6.

**Decision.** For each duty, bracket both directions of edge-error sign change on a logarithmic frequency grid. Include extra samples around narrow resonances. Reject delays at least as long as either pulse. Evaluate falling minus rising feedback at the left limits, retaining the direct jump. Refine candidates, then check comparator polarity within each constant-drive interval. Equal edges alone allow spurious extra transitions.

`_modal.py` uses scalar exponentials for separated stable poles. `_periodic.py` propagates physical matrix states, including repeated poles and hidden states. It is compiled and releases the GIL. Like `matrix.cu` it scans the difference of the two edge equations rather than subtracting two solved states, which keeps about one more digit. An explicit circuit may use a diagonal scan but must pass the physical orbit check. A suspect diagonal result triggers a grouped matrix rescan. A candidate that still violates the periodic equations is dropped and counted in `CycleBatch.rejected`, never raised: an unloaded LC filter produces such sign changes at subharmonics of its resonance, and they say nothing about other modes or circuits. Complementary duties on native modal systems can reuse the solution because swapping the two interval maps preserves the nonzero eigenvalues.

**Why split ripple and bias?** A periodic zero-mean ripple can be solved with integrated state transitions without inverting a singular A. The separate mean equations determine whether an external constant drive and physical bias actually exist. A valid AC frequency can therefore have no restart state. Differentiate the edge condition including period variation for the local gain. The independent `harmonic_error` function remains a cross-check, not an alternate production root solver.

## Stability is a transverse property

At a transverse decision the incoming velocity `v` and comparator row `C` correct the fixed-time perturbation by `I − v C / (C v)`. Compose the interval maps and restrict the result to the comparator section. This removes arbitrary time translation from the stability test. A multiplier magnitude within 1e−6 of unity is deliberately unclassified. A local multiplier never proves capture from rest.

The reconstructed [Ncore example](https://www.hypex.nl/media/41/a4/c1/1697639958/Ncore%20Technology.pdf) in `tests/reference_loops.py` is useful because multiple basins coexist. Its parameters are a fit, not a hardware schematic. See `tests/test_putzeys.py` and `tests/test_stability.py` for periodic checks.

## Event transport, not a sampled comparator

The free-running engine advances to the next decision, drive step or delayed toggle. Store decisions and applied edges separately: pulses shorter than the delay must survive, including across a continuation boundary. A fixed integration timestep can miss those pulses. The local search uses analytic scalar crossings where available and bounded exponential expansions otherwise. In modal form a bound on the second derivative gives the largest step that provably contains no crossing or is monotone; a crossing is then refined by Newton from an inverse cubic through both ends. Any change to these bounds must be compared with the matrix form on random resonant circuits, since a missed pulse raises no error. Replay uses the recorded switches; a sample rate cannot alter the simulation.

A run can end exactly on a decision. The comparator error is then zero by definition but not after rounding, so re-evaluating it on restart can insert a zero-width pulse. Both engines therefore return whether the final instant is a decision (`State.on_edge`), and the final tone phases come from the solver's own oscillators instead of `2πft`. A changed drive or tone set at the boundary clears the mark.

The state boundary is always the caller's coordinate system for physical matrices. Balancing and modal conversion are internal. Continuous inputs are represented by exact sine generators. For an eligible circuit, subtract the forced response before transforming the homogeneous state and restore it on return. This shares the circuit decomposition across tone sets without pretending the input port is a threshold.

## Modal trial with a bounded retry

**Decision.** `_basis.py` uses native modal ZPK rows directly. Explicit matrices need at least two states and no bridge feedthrough. A constant level at a dynamic drive port becomes a shifted equilibrium and threshold. Steps are allowed where they only move the threshold; steps into the state equation stay in matrix form. There is no minimum duration: all circuits of one order are decomposed in a single stacked call, so conversion costs about as much as building the matrix problem.

Require stable poles, conditioning below 10⁵ for both eigenvectors and normalized basis, bounded residue cancellation and small scaled residuals for dynamics, input, observation and reconstructed state. Invalid rows stay in matrix form. Key the decomposition by system identity within the batch, while retaining each delay and seed separately. Judge the converted values, never floating-point flags: Apple's Accelerate raises spurious ones in large matrix products, which used to send whole batches down the slow route.

Cap the speculative modal search at 64 windows or the smaller requested limit. On an unresolved crossing, excessive local uncertainty or nonfinite state, rerun that row once from its original state with the full matrix budget. Group retries with directly routed matrix jobs. Do not resume from a suspect state or retry a mere event-count limit.

**Why monitor two quantities?** Residual divided by crossing slope estimates local time error; a shallow crossing amplifies roundoff even for a well-conditioned basis. An independent signed timing tangent tracks amplification through later decisions. Its peak above 10⁷ is a heuristic warning only. Retrying every sensitive row could replace a real basin transition with a different rounded trajectory. The matrix result is not an accuracy oracle. Monitor the returned attempt and explicitly recheck sensitive designs.

Keep CPU and CUDA summary fields aligned: status, elapsed time, bridge, step, decision count, consumed toggle count, worst timing uncertainty, peak gain and the on-edge mark. Changes affect `switching.cu`, `_cuda.py`, `_backend.py` and direct kernel benchmarks. Check `tests/test_switching_basis.py` and `tests/test_backends.py` on hardware.
