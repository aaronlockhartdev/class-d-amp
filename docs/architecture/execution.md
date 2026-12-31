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

On §shiro§ (Ryzen 7 9800X3D, RTX 4070 Ti, §OPENBLAS_NUM_THREADS=1§), five warmed calls of `tests/bench_pipeline.py` gave the following medians in milliseconds. The workload uses rows of the same one-state two-port circuit, varying 1 kHz drive peaks, 3 ms runs and a 2 ms measurement window through harmonic five.

| Operation | 256 rows, CPU | 256 rows, CUDA | 1,024 rows, CPU | 1,024 rows, CUDA |
| --- | ---: | ---: | ---: | ---: |
| Switching | 58.7 | 83.5 | 207.2 | 106.3 |
| Mode check | 4.9 | 5.0 | 16.4 | 17.0 |
| Bridge THD | 13.4 | 8.7 | 48.0 | 31.2 |
| Physical output THD | 22.5 | 17.7 | 78.2 | 60.8 |
| Switching + bridge THD | 72.1 | 92.6 | 259.7 | 138.3 |

A separate 256-drive analytic THD sweep took 8.8 ms. At 256 rows the CPU wins, so batch size alone does not justify forcing the GPU. A few long runs are much worse on CUDA: one 50 ms trace takes seconds, against tens of milliseconds on the CPU, because the events of one trace cannot run in parallel. These are observations for these circuits and this host, not portable dispatch thresholds.
