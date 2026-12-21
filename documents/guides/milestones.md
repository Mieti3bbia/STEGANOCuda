# Milestone acceptance criteria

**M04 and M05 passed independent single-GPU validation on 17 December 2026.**
M06 [passed CPU and single-GPU validation](algorithm_traceability.md#m06-colab-validation)
on 18 December 2026. Execution on two physical GPUs remains unverified.
M07 implements [bounded sweeps](../../benchmarks/README.md). The smoke benchmark
passed on CPU and one Tesla T4. The extended scaling experiment remains open.
M08A passed CPU validation locally and on Colab. M07B passed the
[four-backend comparison on a Tesla T4](algorithm_traceability.md#m07b-colab-validation)
on 20 December 2026.
M08B passed [host checks](algorithm_traceability.md#m08b-validation) and
[single-GPU validation on a Tesla T4](algorithm_traceability.md#m08b-colab-validation).
M09 integrates the public CLI and both notebooks. On 21 December 2026 the
standalone notebook passed [CPU](algorithm_traceability.md#m09-colab-cpu-validation)
and [single-GPU validation](algorithm_traceability.md#m09-colab-cuda-validation) on Colab.
This document refines
[the original sequence](../specifications/SteganoCUDA_Implementation_Context.md)
§11 using the [execution configuration architecture](execution_configuration.md)
and the [specification](../specifications/SteganoCUDA_Project_Specification.pdf)
pp. 6–9. A design, a successful build, a device discovery check and a
validated implementation are separate kinds of evidence.

| Stage | Scope | Required evidence |
| --- | --- | --- |
| M00 | Repository and reproducible workflow | Separate source, build and results, CPU path independent of CUDA |
| M01 · FR01 | Image and PGM I/O | [Independent CPU and CUDA discovery checks](algorithm_traceability.md#m01-validation) |
| M02 · FR03–04 | Sequential analysis | [Eight CPU tests and hand-calculated reference values](algorithm_traceability.md#m02-colab-validation) |
| M03 · FR02 | Controlled experiments and fidelity | [Twelve CPU tests and verified Colab export](algorithm_traceability.md#m03-colab-validation) |
| [M04](#m04-naive-cuda) · FR05 | One physical GPU | [15 CPU and two CUDA tests passed on Colab](algorithm_traceability.md#m04-colab-validation) |
| [M05](#m05-optimized-cuda) · FR06 | Optimized kernels and transfers | [16 CPU and three CUDA tests passed on Colab](algorithm_traceability.md#m05-colab-validation) with agreement across all three backends. |
| [Performance](#single-input-measurements-after-m05) · FR08 subset | Single-input timing and work distribution | [17 CPU and three CUDA tests passed on Colab](algorithm_traceability.md#performance-colab-validation) with paired speedups verified for both CUDA backends. |
| [M06](#m06-multi-gpu-execution) · FR07 | Static distribution of independent images | [19 CPU and four CUDA tests passed on one Tesla T4](algorithm_traceability.md#m06-colab-validation). Only `cuda.multi_gpu` was skipped. |
| [M07](#m07-benchmarking) · FR08 | Controlled parameter sweeps | [20 CPU and four CUDA tests passed on Colab](algorithm_traceability.md#m07-colab-validation). Five measured cases and one equivalent request. |
| [M08A](#m08a-cpu-threading-and-scheduling) · FR09 and FR11 | CPU threading and scheduling | 22 CPU tests passed [locally](algorithm_traceability.md#m08a-cpu-validation) and [on Colab](algorithm_traceability.md#m08a-colab-validation). All 16 CPU benchmark cases passed. |
| [M07B](#m07b-comparative-performance) · FR08, RQ1 and RQ2 | Size, distribution and crossover | [Local CPU checks](algorithm_traceability.md#m07b-validation) and [72 cases on Colab](algorithm_traceability.md#m07b-colab-validation). All four backends agreed on 18 inputs. |
| [M08B](#m08b-gpu-workload-distribution-and-dynamic-scheduling) · Paper focus | Static and dynamic tile assignment on one GPU | [25 CPU and five CUDA tests passed](algorithm_traceability.md#m08b-colab-validation). All 36 cases passed with 1,080 paired samples. |
| [M09](#m09-final-integration) | CLI, notebooks and replay | [Both notebooks passed local CPU checks](algorithm_traceability.md#m09-validation). [The standalone run on a T4](algorithm_traceability.md#m09-colab-cuda-validation) passed 26 CPU and five CUDA tests. Replay reproduced all five measured smoke results. Only `cuda.multi_gpu` was skipped. |

Retain the existing scientific methods and all M00–M03 regression checks.
The serial CPU remains available without a toolkit. No AI or ML, arbitrary
payloads, unrelated matrix algorithms or simulated hardware results enter
these milestones. FR10 and FR12 remain separate extensions.

## M04 naive CUDA

The [local checks](algorithm_traceability.md#m04-local-validation) and
[independent Colab run](algorithm_traceability.md#m04-colab-validation)
confirmed agreement with the serial reference on one Tesla T4. The
[reproduction steps](colab_workflow.md#validate-m04-on-colab) include
the required build, launch and export checks.

The goal is to vary launch policy on one real GPU using the same executable
and obtain the same numerical results as the sequential reference. Keep
global atomics, single-stream execution and a simple transfer path. Defer
shared partials, shuffle reductions, tuning, automated sweeps and scheduling
to their own milestones.

### Required checks

| ID | Pass condition |
| --- | --- |
| 04.1 · Build and discovery | CPU-only build passes all 12 existing tests and new host configuration checks. CUDA-enabled build retains the CPU suite and `build.cuda`. Query actual device, toolkit, driver and compiled kernel limits. Reject unavailable devices and CUDA requests in a CPU-only build. |
| 04.2 · Runtime controls | On one binary vary only block count, then only threads per block. Verify requested and effective values per kernel. Exercise full-warp shorthand, 1D and 2D tuples, auto, manual, hybrid and a scoped override. Use the same resolver for CLI and Colab. |
| 04.3 · Inputs | Run both bundled PGM files, an M03 generated trial and control, plus all six [synthetic distributions](execution_configuration.md#matrix-inputs). Compare identical host rasters for equal seeds. Verify square, rectangular, single-row, single-column and odd extents. Reject mixed file and synthetic options. |
| 04.4 · Coverage | For histogram, RS, fixture and fidelity test fewer, equal and more launched threads than work items. Check exact ownership with a host enumeration of small shapes and device results on the same cases. Exercise rows ending in 0, 1, 2 and 3 unused RS pixels. |
| 04.5 · Safety | Reject malformed values, conflicting aliases, illegal axes, unsupported strategies, arithmetic overflow and device or kernel resource violations. Exercise boundary values with supplied test limits and with discovered hardware limits. Never launch an invalid grid. |
| 04.6 · Correctness | Require the numerical checks below per exercised configuration. Preserve invalid and inconclusive statuses. Confirm failures cannot emit a successful result or leave partially accepted outputs. |
| 04.7 · Reporting | Export requested and effective configurations, input identity, per-kernel dimensions, thread and warp counts, lane utilization, kernel attributes and occupancy estimates with their sources. Keep unavailable metrics null with reasons. |
| 04.8 · Independent validation | Preserve one complete Colab run on a real GPU, with CPU and CUDA builds from the same source, references, configurations and results. A skip or discovery-only run leaves GPU equivalence unverified. |

### Worked acceptance vectors

The following values are calculated expectations. See the
[validation record](algorithm_traceability.md#m04-colab-validation) for
the observed results. Use legal device limits or mark the case unsupported.

| Workload and geometry | Expected result |
| --- | --- |
| 37 × 11, 2D block 8 × 4, automatic grid with sufficient limits | Histogram domain 37 × 11 gives grid 5 × 3, 480 threads and 407 samples. RS domain 9 × 11 gives grid 2 × 3, 192 threads, 99 groups and 11 ignored pixels. |
| Same image and block, manual grid 1 × 1 | Each kernel launches 32 threads. Multiple passes along both axes still cover exactly 407 pixels or 99 groups. |
| Same image and block, hybrid grid 2 × auto | Both kernels use grid 2 × 3. Histogram requires additional X passes. RS bounds checks discard extra coordinates. |
| Same image, 1D block 33, grid 3, hardware warp size 32 | Each kernel launches 99 threads in six warps. Logical lane utilization is 33/64. RS has one thread per group. Histogram work exceeds thread count. |
| Same image, 1D block 32, hybrid limit 2 | Both grids have two blocks if supported. Compare with manual grids of one and four blocks using the same block size. |
| `analysis.pgm`, 5 × 6, 2D block 16 × 16, grid 2 × 2 | Each kernel launches 1024 threads. Require the [hand-calculated histogram and statistics](algorithm_traceability.md#acceptance-evidence). |
| `tiny.pgm`, 3 × 2, 1D block 3, grid 2 | Exactly six histogram samples. Zero RS launches, all six pixels excluded from RS and the original inconclusive statuses preserved. |
| `tiny.pgm` trial, rate 0.5 and seed 42 | Exact raster [11, 34, 0, 32, 254, 13], experiment ID `2637aeaf7265bf9e`, BER 0, MSE 0.5 and PSNR ≈ 51.1411035653 dB. Repeat on the zero-rate control and altered inputs. |

Also try 128, 256 and 512 threads, and blocks of 8 × 8, 16 × 16 and
32 × 8 where legal. Vary X and Y independently. Hold total threads constant
in one comparison while changing the shape. A non-warp multiple must run
where legal. Include a concentrated image and a dispersed seeded image.

### Comparison and failure rules

- Compare all 256 bins and the total W × H exactly. For each of the four RS
  cases compare every regular, singular and unchanged tally, their sum
  floor(W/4) × H, and the number of excluded pixels. Include 0 and 255
  endpoint transformations. Never form groups across rows.
- Compare generated bytes, manifest identity and every raw fidelity counter
  exactly. Verify the M03 clean control, selected-bit errors, other pixel
  changes, wrong references, preservation of originals and overflow bounds.
- Compare statuses and null presence exactly. For finite CPU reference r and
  candidate v require `abs(v − r) ≤ max(1e−12, 1e−12 × abs(r))`.
  Preserve the [RS absolute tolerance](rs_method.md) of 1e−12 for rates.
  Compare full-precision values before display rounding. Reject unexpected
  non-finite values. Retain the first differing field and both values.
- Reject zero or negative counts, omitted manual grids, a manual grid
  combined with automatic mode, duplicate aliases, nonunit Z, Y > 1 in
  1D, unknown kernel scopes and options for inactive kernels. Check the
  last legal value and one above each applicable limit in the resolver.
  Test oversized products and memory requirements without allocating them.
- Detect allocation, launch and synchronization failures. Check for memory
  errors and races with suitable tools where available and record any
  missing checks. A correctness failure excludes that comparison from
  performance summaries.

### M04 CLI examples

Use the [build and test scripts](colab_workflow.md#project-notebook-and-optional-cuda-discovery)
to build a single CUDA-enabled Release binary. Choose a fresh execution
report path on each run.

```bash
cli=./build/cuda/steganocuda
"$cli" analyze --input tests/fixtures/analysis.pgm --backend cpu --format json
"$cli" analyze --input tests/fixtures/analysis.pgm --backend cuda-naive \
  --grid-mode manual --num-blocks 128 --threads-per-block 256 --format json
"$cli" analyze --synthetic uniform --width 37 --height 11 --seed 42 \
  --backend cuda-naive --geometry 2d --block-dim 8,4 --grid-mode auto \
  --execution-output build/auto-37x11.json
"$cli" analyze --synthetic uniform --width 37 --height 11 --seed 42 \
  --backend cuda-naive --geometry 2d --block-dim 8,4 \
  --grid-mode hybrid --grid-dim 2,auto --rs-grid-mode manual --rs-grid-dim 1,1
"$cli" analyze --input tests/fixtures/analysis.pgm --backend cuda-naive \
  --warps-per-block 4 --grid-mode hybrid --grid-limit 2
```

The [launch contract](execution_configuration.md#m04-launch-contract)
documents the available controls and restrictions. Independent M04
validation is complete.

## M05 optimized CUDA

The [implementation](execution_configuration.md#m05-optimized-execution)
passed [independent validation on a Tesla T4](algorithm_traceability.md#m05-colab-validation).
See the [Colab procedure](colab_workflow.md#validate-m05-on-colab) to reproduce the checks.
The following criteria apply to a single physical GPU.

- Keep `cuda-naive` as a selectable baseline. Compare it with optimized
  alternatives on identical data. Require exact raw results and the same
  interpretation, including on partial tiles and partially filled warps.
- Offer meaningful combinations of thread-local accumulation, block-local
  shared partial histograms, global or warp-aggregated atomics, logical
  subgroups, shuffle or shared-memory reductions and multi-stage merges.
  Document permitted subgroup sizes, active masks, participation in
  barriers and per-stage ownership. Prove partial counts cannot overflow.
- Expose elements per thread, tile shape, traversal, padding, partial count
  and dynamic shared bytes only for compatible kernels. Derive tile area
  from its axes. Check byte formulas, alignment, limits and synchronization.
  Keep 256 scientific bins regardless of padding.
- Compare pageable and pinned host storage, synchronous and asynchronous
  copies, allocation per execution and reuse, and one or multiple streams.
  Bound buffer lifetime and memory per stream. For copy/compute overlap
  require device capability, pinned staging, independent chunks and
  correctly ordered streams. Confirm actual overlap with a timeline before
  claiming it. See [NVIDIA transfer guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation).
- Compare theoretical occupancy with profiler observations where available.
  Report slowdowns and missing profiler access. No minimum speedup is required.

### M05 acceptance evidence

| Check | Required evidence |
| --- | --- |
| 05.1 · Regression | All 16 CPU tests and all three CUDA tests run and pass on the same source. A skip leaves GPU validation incomplete. |
| 05.2 · Correctness | Compare exact counts, images, statuses and full-precision metrics using the M04 comparison rules. Include both PGM files, all distributions, altered trials, a zero-rate control and a squared-error sum above 32 bits. |
| 05.3 · Geometry | Exercise undersized, exact and oversized grids, unequal row chunks, tile edges, 1D and 2D overrides, odd blocks and incomplete subgroups. Require one owner per work item. |
| 05.4 · Strategy | Check all four histogram paths, the separate merge, all three reduction methods, padded replicas, occupancy with actual dynamic bytes and rejection of invalid options. |
| 05.5 · Memory | Exercise pageable and pinned storage, synchronous and asynchronous copies, single and multiple streams, allocation, repeated calls, growth and independent row bands. Check overlap eligibility wherever supported. |
| 05.6 · Evidence | Save the complete diagnostics ZIP with both baselines and optimized outputs. Record unavailable profiling and sanitizer checks. A scheduling request alone cannot establish overlap. |

The default 37 × 11 validation case uses a 2D block of 8 × 4 and two
elements per thread. Expect a 3 × 3 histogram grid, 4,112 shared bytes per
block, 18,432 bytes of dense partials, a 256-bin merge and a 1 × 3 RS grid
with default device limits.

### Single-input measurements after M05

The [performance extension](experiments.md#current-single-input-measurements)
adds a seventeenth CPU test, `execution.performance`. On 17 December 2026
the [Performance snapshot](algorithm_traceability.md#performance-colab-validation)
passed all 17 CPU and three CUDA tests on one Tesla T4. Both CUDA backends
agreed with the serial reference. The 37 × 11 case confirmed the timing
arithmetic and recorded slowdowns. Full parameter sweeps follow in M07.

## M06 multi-GPU execution

**Implemented and verified on CPU and one GPU.** The seven-image batch
matched the serial reference. Concurrent execution on distinct physical GPUs
remains unverified. See the [batch controls](execution_configuration.md#m06-image-batches)
and [Colab checks](colab_workflow.md#validate-m06-on-colab).
[Lecture 10–11, slide 37](../references/Lectures%20Slides/Lecture%2010-11.pdf#page=37)
requires multi-GPU code even when Colab exposes only one GPU. M06 distributes
whole images across devices. Scheduling tiles within one GPU is a separate
experiment.

- Select an explicit list of device IDs or a device count. Resolve a count
  deterministically in visible ordinal order, verifying distinct physical
  devices. Reject disagreement, duplicate devices, insufficient devices or
  ambiguous physical identities. Multiple logical instances of one board do
  not establish physical scaling.
- Support static contiguous partitioning and round-robin assignment, bounded
  batches, batched transfers where supported, explicit image quotas for
  contiguous partitions and per-device launch and stream settings. Quotas
  must sum to the image count. Record planned and actual image IDs per GPU.
- Use one host worker and private workspace per device, validate per-device
  limits and join all workers. Verify exactly-once processing, ordered results,
  corrupt input handling and per-job or worker failures. Reject empty workloads. Test uneven
  batches and workloads with fewer images than selected devices.
- Keep host scheduling tests separate from runs on two or more physical GPUs.
  If hardware is unavailable, retain the implementation and mark physical
  validation unavailable. Never substitute repeated runs on a single GPU.

### Validation by available hardware

| Environment | Evidence to collect |
| --- | --- |
| CPU only | Test partitioning, coverage, ordering and error propagation with synthetic device descriptions. |
| CUDA toolkit | Build the multi-device path and its integration tests. |
| One GPU | Compare one-worker batch results with serial CPU. Verify that requesting two devices fails explicitly. |
| At least two distinct GPUs | Compare each result with CPU and one GPU, check actual assignments and record wall time for the full batch. |

Track implementation and hardware validation separately. Missing hardware
leaves physical validation pending without blocking M07 on available devices.

## M07 benchmarking

The [benchmark command](../../benchmarks/README.md) supports explicit cases,
lazy products and CSV, JSON and SVG output. See [CPU coverage and single-GPU results](algorithm_traceability.md#m07-benchmark-validation).

The [M08B scheduling study](experiments.md#m08b-scheduling-study) uses the same
case protocol and records unavailable devices explicitly.

- Accept versioned configuration files, explicit cases and Cartesian products.
  Sweep independent block counts, thread or warp requests, block and grid
  shapes, widths, heights, distributions, tile shapes, elements per thread,
  memory, aggregation, reduction, transfers, streams, batch sizes, GPU counts
  and scheduling policies. Include CPU thread counts and dynamic policies
  as candidates only when supported, otherwise record the reason.
- Treat alternative spellings as a union of choices. Resolve every candidate
  with the ordinary validator. Deduplicate by normalized effective plan,
  workload identity, hardware, scientific method and timing policy. Preserve
  aliases and their requested settings. Never collapse intentional repetitions
  or different shapes with equal products.
- Bound candidate expansion, elapsed time and peak memory. Check product
  overflow before enumeration, use bounded iteration and stop dispatch at a
  limit. Preserve completed results and label omitted work with a reason.
  Test duplicate, unsupported, skipped, failed and numerically mismatched cases.
- Apply the [experimental protocol](experiments.md). Compare on one host and
  source revision, warm up, record each repetition and export machine-readable
  JSON and CSV plus plots. Preserve raw configuration, hardware, comparison,
  allocation, H2D, kernel, D2H and host timings. Exclude unverified comparisons.

## M08A CPU threading and scheduling

Implemented with [native C++17 threads](execution_configuration.md#m08a-cpu-scheduling)
and a [16-case study](experiments.md#m08a-cpu-study). No CUDA toolkit is required.

- Retain the serial reference. Vary worker counts including one, chunk size
  in declared units, static and dynamic scheduling and thread-local
  aggregation. Check exact coverage and race-free merging on uneven workloads.
- Compare static CPU assignment with bounded dynamic queues, chunking and
  load balancing on mixed image sizes. Preserve job IDs, stable outputs and
  error isolation. Record actual assignments, per-worker time, idle time
  when observable, peak memory and total makespan.

## M07B comparative performance

The [comparative study](experiments.md#m07b-crossover-study) reuses the M07
timers and M08A CPU backend. Check the following before using data in the paper.

| Stage | Required evidence |
| --- | --- |
| M07B.1 | Serial CPU, threaded CPU, naive CUDA and optimized CUDA agree on identical rasters. |
| M07B.2 | Increase square sides from 32 to 8192 with fixed per-backend settings. |
| M07B.3 | Identify observed crossover intervals, ties, reversals and missing points. |
| M07B.4 | Compare naive and optimized median wall times within one run and GPU. |
| M07B.5 | Retain allocation, H2D and D2H samples and medians for both CUDA variants. |
| M07B.6 | Distinguish kernel-only ratios from full in-memory analysis. |
| M07B.7 | Separate uniform and skewed inputs with fixed seed and matched raster IDs. |
| M07B.8 | Export tables, raw data and size curves. Keep partial and CPU-only runs identifiable. |

## M08B GPU workload distribution and dynamic scheduling

**Research priority.** M06 assigns images to devices. M08B assigns
tiles of one image to CUDA blocks on one device for histogram and RS.
The [36-case experiment](../../benchmarks/configs/scheduling.json) ran on
one Tesla T4 on 20 December 2026. The [verified results](algorithm_traceability.md#m08b-colab-validation)
cover all seven stages. Repeat [Colab 12c](colab_workflow.md#validate-m08b-on-colab)
across sessions and seeds before generalizing the observed differences.

| Stage | Scope | Acceptance evidence |
| --- | --- | --- |
| M08B.1 | Task decomposition and workloads | Define tile IDs, clipped edges and heterogeneous inputs. Cover every pixel or complete horizontal RS group exactly once. Preserve excluded pixels. |
| M08B.2 | Static scheduling | Compare contiguous ranges and cyclic assignment against one block per tile. Check uneven partitions and more blocks than tasks. |
| M08B.3 | Dynamic scheduling | Persistent blocks claim chunks through a global atomic counter. Test reset between calls, partial final chunks, empty domains and uniform exit at block barriers. |
| M08B.4 | Instrumentation and load balancing | Record actual assignments per block in diagnostic runs. Check duplicates, omissions, idle blocks and total work. |
| M08B.5 | Granularity | Vary tile dimensions and tiles per claim independently. Include irregular edges and chunks larger than the queue. |
| M08B.6 | Contention and overhead | Separate histogram updates from queue claims. Compare homogeneous and heterogeneous inputs with matched static controls. |
| M08B.7 | Paper results | Export raw JSON/CSV, reproducible figures and dispersion. Explain slowdowns, missing observations and hardware limits. |

Require agreement with serial CPU and the existing CUDA reference before
including a case in the [study](experiments.md#m08b-scheduling-study).
Report host coverage tests separately from physical CUDA execution.

## M09 final integration

| Check | Evidence |
| --- | --- |
| CLI, JSON and [Colab](colab_workflow.md#validate-m09-on-colab) | The same executable resolves defaults, overrides and incompatible combinations. Section 11a selects PGM or synthetic input. Section 12 accepts an extra JSON campaign and CLI overrides. |
| Repeatability | [Replay](../../benchmarks/README.md#ripetere-un-benchmark-m09) checks requests, budgets and available raster identities. A new measurement series links to the original report. |
| Regression matrix | `cli.integration` exercises the public CLI. [Section 10](colab_workflow.md#colab-acceptance) checks all CPU and selected CUDA test identities. A single GPU leaves `cuda.multi_gpu` skipped. |
| Evidence for the paper | Section 13 checks the ZIP, reports exclusions and missing metrics, and saves build inputs, environment, commands, configurations, samples and charts. Keep external data separately. |

Use the [validation record](algorithm_traceability.md#m09-validation) to
distinguish completed tests from unavailable hardware. A complete CPU archive
supports CPU claims only.
