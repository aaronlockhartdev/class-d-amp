# Stage 2 proposal: synthesize the controller and its clipping recovery together

Research plan, not a qualification result. The experiment should answer two questions:

1. With the same hardware budget, does searching for a recoverable realization from the start beat adding protection to a finished audio controller?
2. Does keeping a simple fast loop active help enough to justify constraining the architecture? Keep a search arm that can answer **no**.

## Evidence from this project

The [Stage 1 validation](stage1_validation.py) selected for normal operation. Its 64 passes do not establish recovery. The results below are from **earlier controllers**, not the Stage 1 shortlist.

- [Splitting 91 realizations](README.md#finding-a-recovery-loop-inside-the-nominal-controller) produced 12 reduced loops that passed the single-mode screen. All retained just the fast real voltage pole in the voltage path. Simply removing two poles was unreliable. This is a useful starting distribution, not a theorem about required order.
- [Reference routing](README.md#is-it-worth-driving-individual-controller-states) matters in both modes. Adding unrestricted taps improved worst nominal gain error from 0.00299 to 0.00159 dB but reversed bypass DC polarity. Nonzero carrier recapture at 2 ms fell from 374/384 to 5/384. Calibrated bridge distortion alone misses this failure.
- [Autonomous detector comparison](data/deviation.csv), panel 1455: native bridge watchdog versus raw error with 30 µs decay gave 857 vs 858 tracking passes out of 864, 809 vs 808 passes without a sub-delay pulse anywhere, 19 vs 123 traces with repeated visits, and 201 vs 86 µs median final restoration after step release. Restoration is not settling. Repeated visits during repeated overload are not necessarily chatter.
- [The physical pilot](README.md#physical-design-priorities) found nine instability misses, all at maximum delay on open circuit, and five over-frequency misses on loaded plants. Test low ESR with slow electronics and high ESR with fast electronics separately. Do not assume the pilot's single extra pole is the response of a real amplifier.

## Representation and search
## Representation and search

Use [fixed priorities](priorities.md) throughout. Keep qualification failures first. For detector tuning, rank parents by pulse deferrals, worst restoration time, limiting time and entries, in that order. For implementation selection, put entries first among these tie-breaks. Do not rotate or shuffle objectives.
Each candidate specifies one component graph, accessible measurement ports, controllable connections, and a causal protection policy. Compile normal and protected operation from **the same parts and physical storage**. A protection-free design is the special case with no switched connections. Use static graph structure to batch matrix assembly, not to restrict the population to one topology.

- Start with fresh component graphs. Keep reference and feedback paths distinct. Charge for sensor loading, polarity inversions, noise and delay. Derive transfer functions for diagnostics; do not fit to a Stage 1 controller.
- Explore changes in order, connections, section pairing, state scaling, sensor routing and switch locations throughout search. Refit continuous values after a graph edit. Keep candidates from different structures and cost bands, including fresh starts. Two graphs with the same nominal transfer can differ in noise, headroom or recovery; do not merge them on that basis.
- Stamp resistors, capacitors, switches and finite amplifiers into nodal equations. For example, switching a conductance between two nodes changes the conductance matrix by `g a aᵀ`, with `a` the branch incidence vector. A cheap switch cannot implement an arbitrary replacement state matrix. Preserve capacitor voltages and inductor currents for finite-resistance switching. Explicitly model any charge sharing and switch injection. Reject singular or physically inconsistent connections.

### Candidate generation

[First graph experiments](generation.md) compare enumeration, direct construction, inheritance and growth. Stage 1 is a benchmark only, never a source of topologies, parameters, priors or training data. Use only independently generated parents for subsequent growth and recovery experiments.

## Paired experiment

Draw the starting population from the same independent generator in each arm. Keep total order (including LC) distinct from physical active channel and storage counts.

| Arm | Question |
|---|---|
| Freeze nominal design, retrofit protection | How good is sequential synthesis? |
| Joint search with retained fast path and switchable correction | Does a deliberate recovery structure help? |
| Joint search with unrestricted legal graph edits | Is there a better solution, including intrinsic recovery or distributed local limiting? |

Replay each finalist with its protection disabled as a diagnostic control. Use the same plant draws, stimulus phases, hardware ceilings and total simulation budget per arm, including failed proposals and protection tuning. Record expensive switching replays separately from cheap screens. Compare a fresh-start subset to warm starts before attributing success to topology. Do not change held-out scenarios after seeing results.

1. **Screen both configurations.** Retain Stage 1's normal 400–650 kHz idle band and 8–92% duty range. Check DC compatibility, reference polarity, fixed-source tracking, competing modes, threshold slope and internal headroom. In a sustained fallback check for a usable carrier after the input returns in range. Treat the historical 300–800 kHz reduced idle screen as exploratory. Do not demand an idle orbit during hard clipping or from a momentary handoff state.
2. **Run short recovery tests inside optimization.** Include both clip signs, return to zero and opposite-sign nonzero input, a moving 20 kHz return near 0.84 rail, clean starts, and maximum-delay open circuit. Use a continuous error detector with hysteresis or a bridge-edge timeout. Compare early error entry plus edge-qualified release against each detector separately. Test finite discharge, added damping and local limiting. Include untouched operation. No policy sees the clip schedule, future reference, ideal target state or load identity.
3. **Simulate every transition.** Keep physical states, delayed commands, bridge level and detector memory. Measure pulse widths from stimulus onset, not only after detection. Sub-delay pulses are a diagnostic; qualify against actual driver minimum pulse, dead time and pulse acceptance behavior. Also bound peak current, excursion, slew, DC error and switch transients. Independent power-stage fault protection is still required.
4. **Challenge survivors.** Sweep duration, phase, just-over-rail inputs, reversal, sustained bursts, reactive loads, overload at no load, startup and clean rated audio. Search for worst corners including component mismatch, detector tolerances and switching skew. Add training failures to the active set. Use fresh drivers, phases and component lots for confirmation. Retest numerical misses at higher resolution; unresolved is not a pass.
5. **Rank feasible designs.** Reject failures of hardware limits, steady operation, autonomous recovery and clean-signal behavior. Report time to last handoff, carrier recapture, terminal settling and full-state convergence separately. Compare worst fixed-source terminal distortion, output noise, recovery time and BOM cost at equal constraints. For continuity, report the prior 250 µs handoff plus 1 ms tracking test separately from tighter hardware gates. A low THD result cannot compensate for a latched rail.

## Research basis and limits

- [Snelgrove & Sedra (1986), Eqs. 12–16](https://dissonance.com/archive/journals/Snelgrove86.pdf): choose internal transfer functions to synthesize integrator networks and study sensitivity. [Johns, Snelgrove & Sedra (1989), Eqs. 14–17](https://www.eecg.utoronto.ca/~johns/nobots/papers/pdf/1989_johns.pdf): structured orthonormal ladder for stable poles. Handle an origin pole separately. White-noise scaling does not bound switching peaks.
- [Koziel & Szczepański, Eqs. 1, 7–8, 22](https://journals.pan.pl/Content/111693/PDF/(54-1)89.pdf?handler=pdf): nodal active-RC representation. It supplies analysis machinery, not an end-to-end synthesis algorithm.
- [Putzeys, §2.1](https://www.hypexdirect.com/media/5c/19/2e/1682341812/Simple%20self-oscillating%20class%20D%20amplifier.pdf): use LC phase, lead and delay to seed oscillation; beware resonance at no load. [Høyerby & Andersen, §II](https://backend.orbit.dtu.dk/ws/portalfiles/portal/4386094/H_yerby.pdf): alternative sensing paths. Capacitor current is not generally inductor current.
- [US8049557B2, Figs. 4–5](https://patents.google.com/patent/US8049557B2/en) and [EP2425528B1, ¶¶16–17](https://data.epo.org/publication-server/rest/v1.0/publication-dates/20141119/patents/EP2425528NWB1/document.html): suppress a forward correction or locally reduce integrator gain. These are design precedents, not proof of recovery for our loop.
- [Kothare et al. (1994)](https://www.sciencedirect.com/science/article/pii/0005109894900485) and [Hanus et al. (1987)](https://www.sciencedirect.com/science/article/pii/000510988790029X): anti-windup and conditioning motivate managing inactive states. A binary bridge minus an average command is not a static saturation residual. Do not claim an averaged anti-windup certificate guarantees recapture of the desired switching orbit.
