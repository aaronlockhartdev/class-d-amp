# Low-level search benchmarks

Use this runner for a fixed comparison of search methods and controller
families. It writes its own directory of checkpoints and reports. For a
custom objective set or monitoring with `socd opt watch`, use a
[Study](opt-api.md#study) instead. Don’t mix the two formats in one directory.

## Sobol baseline

```bash
uv run --locked python -m socd.opt --power 7 --seed 229 --out baseline.csv
uv run --locked --extra cuda python -m socd.opt --backend cuda --orders 3 5 8 --feedback mixed --power 7
```

`--power m` draws 2^m scrambled Sobol points **per order and feedback family**.
Defaults: power 5, seed 229, orders 3–12, both families, CPU. The runner slices
one net into batches of at most 128. With the same order and seed, the voltage
family uses the same controller coordinates as the mixed family, without the two
sensor weights. Times include model construction, analysis and any initial JIT.

`--out` creates a new CSV and refuses to overwrite a file unless you pass `--force`. It records every
row, including failures. The `coordinates` and `requirements` columns are JSON;
replay the decoded values with
`Problem(Space(order, feedback), requirements=Requirements(**requirements)).evaluate([coordinates])`.
Indices are zero-based within each family and order.

## Algorithm benchmark

```bash
uv run --locked --extra opt python -m socd.opt.benchmark --out runs/experiments/benchmark --orders 5 --adaptive 6
# Extend these runs to 20 total generations without resimulating the first 10:
uv run --locked --extra opt python -m socd.opt.benchmark --out runs/experiments/benchmark --orders 5 --adaptive 6 --resume --generations 20
```

Use `--extra cuda` before `python` and `--backend cuda` after `socd.opt.benchmark`
for the GPU evaluator. `--requirements` accepts the same JSON as the baseline.
The `opt` extra installs pymoo, cma and moocore in the development environment,
not as dependencies of the simulator.

CUDA defaults to four concurrent searches. Each uses its own nonblocking
stream, population and checkpoints. Only the coordinator merges archives
and writes shared reports, in submission order. CPU switching checks are
serialized because Numba's workqueue is not reentrant. Reduce `--workers`
if VRAM is tight; the workspace budget applies to each concurrent search.
Use `--workers 1` for isolated timing. CPU-only runs require one worker.

Each order, feedback family and seed is an independent comparison. Population
must be a power of two ≥16. Every method starts from the **same** scrambled
Sobol batch for that cell. That batch counts as generation one; repeats count
against the budget. The default is 64 × 10 screen evaluations per method per
seed (229, 230, 231). There are no free retries. Use `--methods` to select:

| Method | Search after initialization |
| --- | --- |
| `sobol` | Continue the same net without selection. |
| `nsga2` | Non-dominated sorting and crowding distance. |
| `nsga3` | Reference-direction survival with seeded tournament tie breaks. |
| `moead` | Parallel MOEA/D, one child per neighborhood, Tchebycheff decomposition. |
| `gde3` | Multi-objective differential evolution (`rand/1/bin`). |
| `cmaes` | Four equal subpopulations seeded at the best initial balanced, distortion, gain and ripple/depth scores. Initial σ = 0.15 in unit coordinates. |

NSGA-III and MOEA/D share directions (objective axes plus seeded uniform-simplex
draws). Constraint violation sums positive excesses, counting each failed flag,
nonfinite constraint and missing objective vector as one. MOEA/D and CMA-ES use
`0.5 + atan(scaled - 0.5)/π` for each feasible objective and `1 + violation`
for every infeasible coordinate. CMA-ES uses weighted sums with all weights one,
except a factor of 4 for both distortion metrics, 8 for gain, or 4 for both ripple
and modulation depth in the respective specialist searches. Archive membership
never uses these preferences. With custom objectives the four weight vectors
are all ones, then multipliers of 4, 7, 10 applied to one column each in
turn, cycling back to the first column as needed.

```python
from socd.opt import Problem, Space
from socd.opt.search import Search

problem = Problem(Space(5))
search = Search(problem, "nsga2", population=32, seed=229)
for _ in range(5):
    x = search.ask()
    search.tell(x, problem.evaluate(x))
print(len(search.front.points), search.front.hypervolume)
```

Set `plants` on the `Problem` for multi-plant evaluations. `search.front.points` are replayable coordinates; `front.values` are
normalized, minimized objectives. Every feasible non-dominated objective vector
seen so far survives, even if the algorithm discarded it. Exact duplicate vectors
count once.

### Reading the results

- `summary.csv` describes the latest invocation. Per-run folders retain config,
  numbered NumPy batches (including failures), `history.csv` with cumulative
  counts, timing and hypervolume, and `pareto.csv` with `generation`, `row`, physical
  objective columns and `x0`, `x1`, … . Search time includes ask, evaluate, tell
  but not niche maintenance, warm-up, reporting, checkpoint I/O or rechecks.
  Resumed jobs skip warm-up, so new batches can include cold-start overhead.
- `--resume` regenerates proposals from the seed and replays saved evaluations.
  Use the same locked environment, code, options and hardware. A changed
  configuration, reduced budget or differing proposal stops replay. Use a
  new directory after changing the model or evaluator.
- Hypervolume is higher for a better or broader front. Physical metrics use fixed
  linear scales (best → reference): THD −130 → −60 dB, IMD −135 →
  −60 dB, gain 60 → 15 dB, ripple 0 → 20 dB, stable depth
  1 → 0.7, and, with corners, idle spread 0 → 200 kHz. Designs outside the
  reference point contribute zero volume but remain eligible for the archive.
  This is not a percentage or a universal ranking; compare like problems only.
- `--adaptive N` spends a **separate** adaptive budget on up to N members of each
  final front at ≥1,500 base harmonics and a CUDA workspace budget of at least
  1,024 MiB (versus 512 MiB for screening). First take the largest individual volume,
  then repeatedly maximize distance to the nearest already selected point.
  `adaptive_hv` covers only the rechecked, feasible subset, **not** the full front.
  Recheck batches are saved as `adaptive/000010.npz` (generation 10). They still use
  estimated distortion. Confirm promising tradeoffs by switching simulation.

### Global search, local refinement and order

```bash
uv run --locked --extra opt python -m experiments.neighborhood --out runs/experiments/neighborhood \
  --architecture v-r-r+i-r-r --method moead --seed 229 \
  --population 64 --generations 6 --count 3 --radius 0.04 \
  --corner '{"load_ohm":3}' --corner '{"load_ohm":6}' --adaptive 4 --switching 1
```

In this standalone experiment, with `--count N`, the global search evaluates **nominal only**. Each run then
chooses up to N distinct parents from its feasible front and behavioral
elites using the same volume and distance rule as verification. Around each
parent it samples one new scrambled Sobol population in the intersection
of the unit cube and ±`--radius` per coordinate. The first row is the parent.
All local rows face **all** plants; the parent gets no free pass. An empty
global archive skips refinement. Adaptive and switching checks now draw
from the local front. The regular benchmark searches all plants directly.

The example budgets 384 nominal screens plus up to 192 local screens per
run, each local screen costing three plant evaluations. The `local_*` summary
columns account for the second budget. `local/<generation>-<parent>.npz`
checkpoints replay under the same configuration. Use a new directory for
changes to the refinement settings or corners.

The benchmark CLI merges runs **within the invocation** by stage. The
neighborhood experiment reports one run at a time. See `global-archive.csv`,
`local-archive.csv` (experiment only) and `adaptive-archive.csv` for nonempty stages.
Each holds the per-structure fronts plus one feasible elite per behavioral cell,
even when dominated. Both `coordinates` and `architecture` are JSON. The latter
records the complete versioned space including reference routing and shared
ranges. The feedback label alone cannot reproduce a circuit. Start a new
directory for runs made with the previous format.

- `pareto=True` means nondominated across structures with **total realized
  order minimized as an extra objective**. A higher order must buy something
  to beat a simpler design. Order includes both LC states, counts shared
  states once and retains hidden or cancelled states. It is constant within
  a run, so it does not dilute selection or enter the per-run hypervolume.
  Order is not a component count or a measure of implementation cost.
- A nonempty `cell` identifies an elite. Cells are specific to the order and
  feedback structure; the JSON fields are the 25 kHz nominal idle bin, 0.02
  stable modulation bin (both zero-based), and stable-competitor flag. Highest
  individual volume wins, with smaller summed scaled objectives breaking ties.
  Occupying a cell is not a performance requirement.
- Stages use separate archives. Even adaptive scores are estimated distortion,
  not switching measurements. The switching CSV remains a separate check.

In a historical single-seed CUDA comparison across ten spaces and two methods, 2,612 of 7,680 nominal screens
passed. The local stage passed 1,544 of 3,200 candidates on all three plants.
58 of 68 adaptive rechecks passed, and 17 of 17 selected switching checks
stayed on target by the criteria below. The adaptive archive retained 55
designs from nine structures, 45 on the order-aware front. The shared-state
`viu-r-r` structure had no nominal passes here. That is not an infeasibility
proof: even the free order-10 voltage structure had only two nominal passes
and one method found neither. Do not infer a performance limit or a winning
architecture from this small run.

### Corner search and switching checks

```bash
uv run --locked --extra opt python -m socd.opt.benchmark --out runs/experiments/benchmark-corners \
  --methods moead cmaes --orders 10 --seeds 231 --generations 20 \
  --corner '{"load_ohm":2,"inductance_h":27e-6,"capacitance_f":646e-9,"delay_s":142.5e-9}' \
  --corner '{"load_ohm":2,"inductance_h":33e-6,"capacitance_f":714e-9,"delay_s":157.5e-9}' \
  --corner '{"load_ohm":8,"inductance_h":27e-6,"capacitance_f":646e-9,"delay_s":142.5e-9}' \
  --corner '{"load_ohm":8,"inductance_h":33e-6,"capacitance_f":714e-9,"delay_s":157.5e-9}' \
  --adaptive 6 --switching 1
```

Each `--corner` adds **one** plant to the nominal plant, not a Cartesian product.
Unspecified fields take nominal values. The optimizer sees the worst value of
each constraint across all plants. Performance and idle spread use loaded plants only.
Each candidate therefore costs five plant evaluations in this example. Do not
compare the six-objective hypervolume to a five-objective nominal run.

`--switching N` checks up to N adaptive passes per run, in descending individual
hypervolume. It does not affect selection. Use `--resume` to add these checks
to a completed search with the same corners and verification budget. Each
`switching/000010.csv` (generation 10) row identifies a zero-based candidate
in the adaptive NPZ `points` array and a plant in the job’s `manifest.json` (nominal first).
A completed CSV is reused on replay.

- `Space.amplifier(point, plant)` subtracts the reference from capacitor
  voltage before the controller and measures the bridge. Mixed sensing adds
  current and bridge feedback without extra reference terms. `socd.opt.verify.switching`
  scales the drive for each tone using the averaged response, then repeats
  the screen's six tests by CPU switching simulation (1 ms ramp, 1 ms settle,
  at least 0.5 ms and two whole periods, 22 kHz bandwidth). The CSV records the worst THD and
  IMD per plant. These are intrinsic bridge metrics, not loudspeaker THD.
- `on_target` counts designs with usable spectra at **every loaded** plant. Reject
  carrier errors above 1%, mean rates at or below half idle, or edge gaps
  of five idle periods or longer. These checks catch obvious mode excursions,
  not every loss of lock. Off-target or unresolved rows get no distortion score.
- Separately, test startup from rest for 3 ms, then test each ±2 input pulse
  (0.5–1 ms) from the intended idle orbit. A timeout means four matching cycles
  were not confirmed by 3 ms. Neither timeout nor a competing mode vetoes an
  otherwise good feedback design. Recovery and distortion use the same idle
  orbit but report numerical failures independently. No overload protection is modeled.

See the [pilot results and order-10 study](search-results.md) for example
reports and follow-up checks.
