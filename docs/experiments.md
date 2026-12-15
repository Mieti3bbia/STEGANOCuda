# Experimental protocol

**Planned for UC-05.** There is no benchmark executable, workload data or
speedup measurements. Build checks and lecture timings are excluded from
the research data. The [project specification](../Documents/SteganoCUDA_Project_Specification.pdf)
defines the research questions and proposed experiments on pp. 2 and 9.

## Questions and comparisons

| Question | Planned comparison | Controls |
| --- | --- | --- |
| RQ1 · transfer cost and crossover | Optimized serial C++ versus naive and optimized CUDA | Identical host-resident inputs, outputs, precision and timing boundaries |
| RQ2 · histogram contention | Direct global atomics versus shared partial histograms and merge | Constant, narrow-range, gradient, checkerboard and seeded texture inputs |
| RQ3 · memory and geometry | Supported launch geometries and aggregation variants | Same algorithm version, group rules and input order |
| RQ4 · scaling | One GPU versus static image-level distribution over distinct GPUs | Same variant, fixed batch for strong scaling, fixed work per GPU for weak scaling |
| RQ5 · interpretation | Clean inputs, paired controlled fixtures and benign transformations | Keep provenance and ground truth outside the analyzer. Report false positives and statistical limitations |

Start with tiny, odd-sized and hand-counted inputs. For performance experiments
vary resolution from 256² through 8192² and batches of 1, 10, 100 and 1000
images as resources permit. Compare 128, 256 and 512 threads for linear
kernels where legal. Consider 8×8, 16×16 and 32×8 only for spatial work.
Record memory limits and unavailable cases. These are candidate settings,
not results. External datasets require documented permission and conversions.

CPU threading is an additional comparator. Dynamic assignment, spatial
decomposition, stream overlap, JPEG and DCT require separate approval.
Keep whole images independent for the initial multi-GPU study. Use bounded
in-flight data, one worker per distinct selected GPU and stable output order.

## Run procedure

1. Use a clean, pinned revision on one Colab host for all compared CPU and GPU
   runs. Build Release binaries with equivalent optimizations and record the
   build flags. Restart the comparison if the host changes.
2. Select a versioned configuration in [benchmarks/configs/](../benchmarks/configs/).
   Record algorithm versions, workload order, seeds, image identities and
   hashes, dimensions, distributions, batch size, device IDs, block geometry,
   thread counts and scheduling choices.
3. Compute the serial reference. Require exact integer counts and totals,
   consistent validity states and predefined absolute and relative tolerances
   for floating metrics. Preserve mismatch records and exclude the affected
   comparisons. Never silently replace a requested backend.
4. Measure initialization separately. Warm up before timing and record the
   number of warmups. Collect at least 10 repetitions per feasible measured
   configuration, retain every observation and report median and interquartile
   range. Include a slowdown if observed.
5. Record hardware, driver, runtime, compiler, toolkit, flags, commit SHA, clean
   status, timestamps, repetitions, warmups, per-worker load and failures.
   Export configuration and raw CSV/JSON together with the summary and logs.
   Represent unavailable or non-finite numeric values as JSON null with a status.

## Timing boundaries

| Measurement | Clock and included work |
| --- | --- |
| Device kernels | CUDA events on the relevant device and stream, with completion checked |
| Transfers | Separate host-to-device and device-to-host event intervals where measurable |
| Compute path | Host monotonic clock from resident inputs to completed host results, including applicable copies, synchronization, aggregation and common interpretation |
| Pipeline | Host monotonic wall time including I/O, dispatch, processing and output serialization |

Exclude checkout, build, input preparation, downloads, archive export and
profiling sessions from timed comparisons. Compare matching boundaries.
Use host makespan across joined workers. Overlapping device durations cannot
be added to obtain elapsed time.

## Metrics and hardware evidence

- CPU speedup is serial CPU time divided by variant time. Throughput is
  completed images or samples per elapsed second.
- Strong scaling is single-GPU time divided by time on p GPUs for the same
  workload. Efficiency is that ratio divided by p. For weak scaling hold the
  work per GPU constant and report total work and wall time.
- Report distinct physical device identities and heterogeneous hardware.
  With one GPU, run single-GPU checks and mark physical scaling unavailable.
  With zero GPUs, run CPU checks only. Mock scheduling tests are separate
  evidence. A failed computation has a failure status, never an invented time.

The final course report is limited to ten pages. Compare configurations,
cite the versions actually reviewed, discuss limitations and prepare the
presentation from verified observations.
