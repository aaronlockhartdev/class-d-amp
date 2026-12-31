# Batching and scheduling

## Preserve shape without padding the computation

Circuit, excitation and measured line are separate axes. The analytic solver forms a Cartesian product of circuit and duty. Switching pairs each circuit with its own state and tone tuple. Prediction broadcasts continuous parameters and reserves the last IMD axis for a simultaneous pair. Mixing these conventions into a universal broadcast rule would make two simultaneous tones indistinguishable from two trials.

Result batches expose fixed-size numerical columns, not NumPy arrays of Python objects. `_batch.py` stores an index map for slices. Analytic mode tuples and distortion peak vectors have offsets into concatenated storage. Switching groups comparator decisions and creates an individual trace on demand. Scalar retrieval returns the exact record. Rectangular spectral exports insert NaNs only when requested. This avoids arbitrary caps on mode counts or harmonic counts and preserves failed rows.

## Group by numerical work

**CPU.** Independent trajectories use host threads from two rows up, in about four chunks per worker so rows with many events do not hold up the rest. Analysis normalizes windows once, compiles rising-edge statistics over packed times and distributes interval reductions and boundary replay over worker chunks. Avoid one thread pool per row.

**CUDA.** Parallelism is across independent trajectories, not dependent events. Group compatible operators, pending queues and control lengths. Specialize common small orders through 16 and use generic scratch above that. Grow event capacity on demand and rerun only capped rows until the requested event limit.

A CUDA trajectory pass can retain up to 64 MiB of used-width delayed edges in device memory for multi-row reductions. The host still receives decision times and final states for replay, diagnostics and physical reconstruction. Transpose the retained edges so adjacent lanes read consecutive times. Group slices by backing allocation and launch one 128-thread reduction block per requested coefficient. Each block clips the first interval, handles DC and reduces in double precision. Only coefficient results return from the reduction. Scalar traces, host lists and rows outside the retention budget use the CPU implementation. A slice keeps its backing storage alive.

**Why not keep everything on device?** The public trace must support restart, CPU inspection and irregular pole-adjacent output integration. Keeping a bounded mirror avoids uploading events again for the common batch measurement without making CuPy a CPU dependency. A wider or more persistent device cache would need evidence that transfers dominate.

## Calibrate the operation, not the solver alone

The scheduler groups rows by representation, state count and tone count. It copies immutable engine settings for each device. A device receives complete assigned slices and runs analysis before returning its results. Reassemble by original indices, retaining typed results, diagnostics and trailing axes. Distinct callbacks may change the fastest plan even for identical circuits.

Warm JITs and allocation pools. Measure median elapsed time for whole-device plans, rate splits, smaller CPU shares and suitable whole-group placements. Largest-remainder rounding assigns every row exactly once. For mixed workloads also compare separate solver placements, independently calibrated splits, sequential execution and stealing unstarted slices. A launch already in flight never migrates. Sequential execution can win when device workers compete for host resources.

Cache profiles by workload signature in the scheduler instance. After each multi-device run, move the chosen score 20% toward the observation. This is not continuous exploration: if hardware availability or event density changes substantially, recalibrate. Do not infer dependencies between jobs.

## Verification and performance

Run `tests/bench_pipeline.py` on a CUDA host after the test suite. Compare warmed medians at matching event counts and measured lines. The benchmark times prediction, mode checks, both signal paths and switching plus analysis. Check numerical agreement before interpreting speedups.

`tests/test_pipeline.py` forces split plans, checks that callbacks receive batches, exercises mixed systems and verifies device reduction with repeated indices, pending toggles, negative frequencies and DC. `tests/test_execution.py` checks queue ownership, worker errors, policy ordering and CPU/CUDA calibration. Hardware tests require `SOCD_TEST_CUDA=1`.

### Reference run

On §shiro§ (Ryzen 7 9800X3D, RTX 4070 Ti, §OPENBLAS_NUM_THREADS=1§), five warmed calls gave the following medians in milliseconds. The workload used 1,024 rows of the same one-state two-port circuit, varying 1 kHz drive peaks, 3 ms runs and a 2 ms measurement window through harmonic five. The baseline used the same simulation workload with scalar analysis per row.

| Operation | Baseline | Batched |
| --- | ---: | ---: |
| CPU bridge THD, simulation excluded | 273.89 | 52.99 |
| CUDA trace batch, bridge THD, simulation excluded | 273.87 | 29.70 |
| CUDA trace batch, physical output THD, simulation excluded | 396.25 | 103.05 |
| CPU switching + bridge THD | 564.23 | 341.11 |
| CUDA switching + bridge THD | 379.55 | 138.92 |
| Calibrated switching + bridge THD | — | 134.75 |

A separate 256-drive analytic THD sweep took 23.12 ms versus 97.62 ms with independent predictions. The smaller 256-row switching workload took 86.92 ms on CPU versus 91.67 ms on CUDA, so batch size alone does not justify forcing the GPU. These are observations for this circuit and host, not portable dispatch thresholds.
