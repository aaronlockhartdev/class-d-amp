# From-scratch component study at 500 kHz

Can the search find competitive circuits without being given an architecture?

[Generator](scratch.py) · [evolution](parts.py) · [plant](parts_plant.py) · [held-out panel](scratch_check.py) · [report](scratch_report.py)

## Protocol

32 independent seeds (11001–11032), 128 batches of 64 proposals each: **262,144 proposals**, 51.2 times the independent-start budget of the [component pilot](parts.md). One arm. No donor files, saved scores, prewired starting circuits or migration between seeds. Offspring can inherit only from their own run. The pilot's fresh generator, which always tied specific comparator and detector pins to the command and amplifier 1, is not used either.

The distribution is not uniform. Each new circuit gets DC paths in both switch states. Wiring probabilities favor local negative feedback, terminal sensing and reference tracking, but no particular wire, amplifier order or input route is required. Resistances and capacitances are drawn in log units. The generator can switch either sense input, and makes zero to three additional random topology edits before handing the circuit to evolution. The same generator supplies immigrants (at least four per batch). There is no scoring bonus for a circuit family. The six-parent pool reserves room for distinct labeled wiring patterns; these are not necessarily electrically distinct.

The hardware envelope stays fixed: two to five differential amplifiers, 44 component slots, five passive junctions, a comparator, a detector and one shared protection bit. The power stage, LC family, 53–200 ns delay range and 2% nominal damper ceiling are shared engineering assumptions, not search results. Disconnected signal paths are allowed at proposal time. A zero command response cannot be calibrated and the nonfinite score is discarded.

## Selection and validation

Keep the pilot's training criteria and composite loss: worst target shortfall plus 10% of the mean, in dB. Targets are −110/−100 dB at 6 kHz and 50/84% modulation, −115 dB 19+20 kHz IMD at 20% each, 3 mΩ maximum output impedance and 60 dB minimum disturbance rejection. Exploration may leave the 450–550 kHz band. Only in-band zero-miss training survivors at 4 Ω, 8 Ω and open load can become finalists. Freeze the lowest-loss survivor per seed (earliest batch on ties) before validation. Count seeds with no survivor in the denominator; no replacement after testing.

The optimizer never imports the panel. Each finalist faces 13 corners × eight new stimuli × two time grids = 208 protection simulations, stability inventories, response checks, and nominal calibrated bridge and fixed-source terminal audio tests. Independently measure small-signal response and frequency spread over 64 more component lots at 4 Ω without retuning. These spread measurements are diagnostic, not a selection criterion. Audio measurements are model distortion, not hardware THD+N. This is a standalone search, not a matched test of the benefit of ancestry.

## Results

[Training](data/scratch.csv) · [held-out checks](data/scratch-check.csv) · [audio](data/scratch-audio.csv) · [spread](data/scratch-lots.csv)

Of 262,144 proposals, 113,686 had finite scores, 14,259 reached nonlinear testing and 13,010 passed training. There were 22, 26, 27 and 27 in-band survivors across the 32 populations by batches 16, 32, 64 and 128. Median best loss among survivors fell from 28.58 to 25.85, 24.21 and 22.76 dB. **17 of 32 starts qualified under the original protocol.** The first 15 completed seeds were preserved across a numerical failure; the remaining 17 used single-candidate isolation for unresolved solves. No scoring thresholds changed.

| Seed | Bridge 50 / 84 / IMD (dB) | Fixed 50 / 84 / IMD (dB) | mΩ / rejection dB | Complete corners | Lots in band |
|---|---|---|---|---|---|
| 11023 | −113.54 / −99.66 / −119.95 | −112.98 / −99.43 / −122.04 | 3.09 / 59.68 | 13/13 | 30/64 |
| 11028 | −131.82 / −111.30 / −127.75 | −130.74 / −111.31 / −132.17 | 0.64 / 62.32 | 10/13 | 32/64 |

Both passed all 104 time-domain cases on both grids. The lowest-loss design, 11028, failed the recovery inventory on the three reactive component corners (11101–11103). It is not a qualified winner. Seed 11023 was the best original qualifier, but a later diagnostic with its orphan amplifier removed found clipping on a remaining amplifier during the clean two-tone stimulus at nominal 4 Ω (0.576 and 0.158 µs at 2.5 and 1.25 ns). The linear audio model does not include that clipping. The [next experiment](evolution.md) applies an explicit clean headroom gate to every arm; these original results are not its control.

## Run

```sh
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.scratch && python -m experiments.scratch_check
python -m experiments.scratch_report
```

The search writes `runs/scratch.csv` in seed order, 128 batch rows at a time. Validation requires the complete 4,096-row search and writes `runs/scratch-{check,lots,audio}.csv`. The report verifies the finalist and step keys before combining results. Running the search again overwrites the existing search CSV.

To recover after an interrupted run, use `python -m experiments.scratch --resume && python -m experiments.scratch_check`. This checks the CSV for an ordered prefix of complete seeds, then appends only the remaining seeds. A partial seed or out-of-order row stops the resume. No completed seed's circuit is used to initialize another seed. If transmission-zero or other linear algebra errors occur during scoring, split the batch until the unresolved proposal can be logged and rejected individually.
