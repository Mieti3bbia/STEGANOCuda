# Experimental protocol

**M07 provides [controlled sweeps](../benchmarks/README.md).** Use repeated
single-image or batch measurements. Build checks and lecture timings are excluded from
the research data. The [project specification](../Documents/SteganoCUDA_Project_Specification.pdf)
defines the research questions and proposed experiments on pp. 2 and 9.

The [M03 controlled trials](algorithm_traceability.md#m03-controlled-experiments)
check reproducibility, recovery and image distortion. They provide no timing
data or estimate of detection accuracy. Record the manifest, original image,
requested rate and effective rate K/N together. The fraction of pixels
that changed is a separate measurement.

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

The [execution configuration architecture](execution_configuration.md)
defines legal shapes and workload ownership. M04 compares linear and spatial
indexing on one GPU. M05 introduces eligible transfer and overlap strategies.
M06 assigns whole images to distinct GPUs with bounded in-flight data, one
worker per device and stable output order. M08A adds CPU threading and dynamic
CPU scheduling. Splitting one image across GPUs, JPEG and DCT remain extensions.

## M06 batch timing

Section 11d of the [notebook](../notebooks/SteganoCUDA_Colab.ipynb) checks
one fixed collection on CPU, one available GPU and, when supported, multiple
physical GPUs. Use the same ordered collection and contiguous policy while
varying the number of devices. Keep the
variant, transfer policy and image seeds fixed. The round-robin and packed
checks are separate correctness cases.

Each timing sample uses a fresh batch. The interval covers thread dispatch,
backend setup, input generation or reading, checks against CPU and worker
cleanup. Each worker can reuse buffers across its assigned jobs. Exclude one
warm-up pair and alternate invocation order for ten measured pairs. Record
the raw times, medians and interquartile ranges. Compute S(p) = median T(1) /
median T(p) and E(p) = S(p) / p only if p distinct devices complete work and
every result agrees. This measures the checked pipeline including host costs.
It cannot establish kernel-only speedup. With one GPU the notebook leaves
physical scaling unavailable.

## M08A CPU study

Use the [CPU sweep](../benchmarks/configs/cpu-threaded.json) to compare
static and dynamic assignment with identical workloads. For mixed sizes,
use a fixed ordered PGM list. Repeat with the largest inputs clustered and
interleaved, retaining order within each comparison. Report the logical CPU
limit and physical core count separately from the software worker count p.

Use the same [timing scope](../benchmarks/README.md#cpu-multithread) throughout.
For each candidate the runner times the serial implementation, a one-worker
run of that same policy and the p-worker run. It alternates order and checks
integer counts, fixture bytes or individual batch results outside timing.
At p = 1 the one-worker series is reused. `speedup` divides the serial median
by the target median. `strong_scaling_speedup` divides the one-worker median
by the target median, and `parallel_efficiency` divides that ratio by p.
Include idle workers in p. Report the actual assignments and time spent
waiting for a batch slot. Worker time includes scheduling and waiting.

Compare `samples.csv` with the last assignment in `report.json`. The latter
is one observation. For unequal image sizes, use pixels per worker alongside
image counts. Report the IQR and retain slowdowns. The bounded ownership
trace, per-worker counters, thread creation and joins are part of the measured cost.

## M08B scheduling study

**RQ6. When does dynamic tile assignment repay its coordination cost on one GPU?**
Follow the [seven stages](milestones.md#m08b-gpu-workload-distribution-and-dynamic-scheduling).
Use M07 to compare static contiguous, static cyclic and dynamic claims with
the same block count, block shape, tile size, input, aggregation and timing
scope. Include one block per tile as a separate baseline. Sweep chunk size
at fixed tile size, then vary tile size at fixed chunk size.

Compare constant, uniform random and spatially mixed regions. For histogram
contention, rearrange the same pixels to preserve global bin counts. Recompute
the CPU reference for each layout because RS depends on pixel order.

| Metric | Definition |
| --- | --- |
| Scheduling speedup | Median static time / median dynamic time for each named static baseline |
| Throughput | Pixels processed per elapsed second for the declared timing scope |
| Task distribution | Actual tiles and useful items per block, including idle blocks |
| Load balance efficiency | Mean / maximum useful items per block |
| Workload imbalance | Maximum / mean useful items per block minus one |
| Coefficient of variation | Population standard deviation / mean useful items per block |
| Atomic queue access count | Count claim attempts, distinguishing successful and exhausted claims |
| Scheduling overhead | Estimate coordination cost with matched control runs. Report total runtime differences separately. |

Use pixels for histogram work and complete groups for RS. Leave undefined
ratios null. Item counts describe assignments, not time spent. Collect traces
separately from timed runs. Plot median runtime and IQR against chunk size,
speedup by workload, and per-block work distributions. Preserve seeds,
configurations, raw samples and figure inputs.

## M07 sweep design

Follow the [M07 acceptance criteria](milestones.md#m07-benchmarking).
Change one quantity at a time for controlled comparisons. For a fixed
input and kernel, first hold block shape constant and vary grid size.
Then fix the grid and vary threads per block. Finally compare 16 × 16
with 32 × 8 at equal block count to isolate the effect of shape. Record
the number of useful work items and launched threads separately for each
kernel. In an automatic grid, changing the block can also change the grid.

Keep requested and effective configurations in the export. For example,
on a device with 32-thread warps, requests for four full warps and for
128 linear threads resolve to the same block. Preserve both request IDs
and execute one equivalent point per repetition. A 16 × 8 block has the
same number of threads but a different shape and remains a separate point.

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
| Setup and allocation | Report context initialization, host preparation, device allocation and workspace growth separately. Identify which costs recur in each timed path. |
| Device kernels | CUDA events on the relevant device and stream, with completion checked |
| Transfers | Separate host-to-device and device-to-host event intervals where measurable |
| Compute path | Host monotonic clock from resident inputs to completed host results, including applicable copies, synchronization, aggregation and common interpretation |
| Pipeline | Host monotonic wall time including I/O, dispatch, processing and output serialization |

Exclude checkout, build, input preparation, downloads, archive export and
profiling sessions from timed comparisons. Compare matching boundaries.
Use host makespan across joined workers. Overlapping device durations cannot
be added to obtain elapsed time.

### Current single-input measurements

The [runner](../src/application/benchmark_runner.hpp) uses one process and
one backend instance per implementation. The resident image, configuration,
trial seed and shared host interpretation are identical for each pair.
It alternates CPU-first and CUDA-first, starting with CPU for the first
warmup. Each host interval uses `steady_clock`. It includes backend planning,
any recurring allocations, transfers, synchronization, aggregation and the
common result construction. For generation this includes fingerprinting
the generated raster. For verification this includes the observed raster
fingerprint and fidelity interpretation. Initial backend construction,
input preparation, manifest prechecks, agreement checks and I/O are excluded.
Buffer reuse follows the selected policy, including across warmups.

The CLI validates every pair, including warmups, by exact agreement on
counts or generated pixels. A failed comparison aborts publication.
The [summary](../src/execution/performance.cpp) retains both series in
acquisition order. Quantiles interpolate linearly at zero-based index
`(n - 1) q`. IQR is Q3 minus Q1. Speedup divides median CPU time by
median CUDA time and retains slowdowns. Zero medians prevent division.
Use Release builds for comparisons. For the original single-command execution report,
the CUDA event breakdown covers the final invocation. M07 keeps the
intervals of every measured repetition in `samples.csv`. The [Performance Colab run](algorithm_traceability.md#performance-colab-validation)
provides the first paired samples. Each CUDA backend has its own CPU series.

### M07 batch measurements

The [batch runner](../src/application/batch_benchmark.cpp) alternates CPU
and target order. It reads or generates the same images for each pipeline,
starts fresh workers and serializes the result to memory. This includes
worker and workspace setup. The timer stops before checking paired raster
identities and integer results. M06 section 11d uses a different boundary
that includes validation. Keep the two series separate.

For scaling, the first device also processes all jobs. A strong scaling
ratio requires matching worker settings apart from device selection, at
least two distinct physical GPUs, work on each GPU and exact agreement.
Review the recorded hardware before interpreting heterogeneous results.
Each worker's event sums describe work across its streams. Use the host
pipeline time for speedup, including in overlapping runs.

## Metrics and hardware evidence

- CPU speedup is serial CPU time divided by variant time. Throughput is
  completed images or samples per elapsed second.
- For one launch, thread efficiency divides threads assigned any item by
  launched threads. Load balance efficiency divides mean items per launched
  thread by the largest assignment. Both count logical items, ignoring
  differences in instruction count, memory contention and synchronization.
  Neither indicates measured SM utilization. See the [worked example](../README.md#6-speedup-ed-efficienza).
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
