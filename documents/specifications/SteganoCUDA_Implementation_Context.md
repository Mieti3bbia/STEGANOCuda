# SteganoCUDA — Implementation Context and Architecture

**Status:** proposed design for review, not approved by the lecturer or implemented.  
**Course:** Parallel and Distributed Programming, MSc in Computer Science, University of Camerino.  
**Track:** 3 — Image Processing and Manipulation (Parallelized).

## 1. Design basis and objective

Read these project sources if available in the repository:

- `SteganoCUDA_Preliminary_Project_Proposal.pdf`, pp. 1–3: scope, logical architecture, configurations and research questions.
- `SteganoCUDA_Use_Case_Definition.pdf`, pp. 1–4: UC-01 through UC-05 and acceptance checks.
- `SteganoCUDA_Project_Specification.pdf`, especially pp. 2–7: numerical algorithms, memory optimization and multi-GPU strategy.
- `Lecture 10-11.pdf`, slides 31–37: spatial parallelism, image processing and official assignment. Slide 37 requires sequential and parallel code, multi-GPU support even if hardware is unavailable, presentation, and a report of at most 10 pages with analysis of parallelization configurations and recent related work.

The system is a local C++/CUDA command-line tool that produces controlled lossless test images and computes classical statistical indicators of possible LSB manipulation. The research contribution is the experimental comparison of equivalent CPU, GPU and multi-GPU computations, especially histogram contention, neighborhood analysis, reduction, memory movement and scheduling. Statistical analysis operates on the input image alone; no cover image, test data or annotations are needed. Indicators are not proof of hidden information.

**Hard constraint:** no AI, ML, trained classifiers, pretrained models, inference frameworks, external recognition services or AI-dependent preprocessing. No GUI, web API, database, network protocol or concealment optimizer. Use synthetic, reproducible test bits only in the controlled experiment mode; do not turn it into a general-purpose covert communication tool. Do not invent benchmark results or claim security/undetectability.

The following architecture, CLI names, file formats, policies, and milestones are proposed implementation decisions, not additional lecturer requirements. Prefer the smaller core over speculative extensions.

## 2. Scope and use-case traceability

| ID | User goal | Application operation | Acceptance summary |
|---|---|---|---|
| UC-01 | Generate controlled test images | `FixtureService.generate` | Valid supported cover, known deterministic test configuration within capacity, lossless output and manifest, unchanged original. |
| UC-02 | Verify recovery and fidelity | `FixtureService.verify` | Matching cover, fixture and manifest; BER, MSE, PSNR, changed fraction, max absolute difference; report mismatch and invalid references. |
| UC-03 | Analyze a single image | `AnalysisService.analyze` | Image-only histogram, pair statistic, RS counts and estimator validity; no mutation or hidden-data verdict. |
| UC-04 | Analyze a collection | `BatchExecutor.run` + `AnalysisService` | Independent image jobs, explicit backend/device selection, stable result order, per-image error records, real multi-GPU path. |
| UC-05 | Benchmark backends | `BenchmarkRunner.run` | CPU reference, equivalent variants, correctness checks, recorded configuration, end-to-end/kernel/transfer timing, speedup and throughput; unavailable variants unexecuted. |

Core: serial CPU, naive CUDA, optimized CUDA, static image-level multi-GPU. Recommended additional comparison: multithreaded CPU. Optional after core: dynamic assignment, CUDA stream overlap, DCT descriptors, spatial decomposition. Not all combinations need a separate class or kernel. Optimize only where the computation benefits.

## 3. Component architecture

```mermaid
flowchart TD
  U[Researcher / operator] --> CLI[CLI & configuration]
  CLI --> FS[Fixture service UC01-02]
  CLI --> AS[Analysis service UC03]
  CLI --> BE[Batch executor UC04]
  CLI --> BR[Benchmark runner UC05]
  BR --> FS
  BR --> AS
  BR --> BE
  CLI --> IO[Image I/O and fixture manifests]
  BE --> IO
  BE --> AS
  FS --> P[Compute backend interface]
  AS --> P
  BE --> F[Backend factory and device discovery]
  F --> P
  P --> CPU[CPU serial / optional multithreaded]
  P --> GPU[CUDA naive / optimized, one device each]
  CPU --> ALG[Raw numerical primitives]
  GPU --> ALG
  ALG --> ST[Common host-side statistics / interpretation]
  CLI --> RW[Report exporter]
```

Arrows indicate logical use, not a second execution stage. Raw primitives execute inside the selected backend; common host-side interpretation consumes their results. Services return typed results; CLI owns export orchestration. The report exporter must not perform computation. The batch executor composes backends rather than implementing a second set of algorithms.

| Component | Responsibility | Must not do |
|---|---|---|
| CLI / configuration | Parse commands, validate options, call use-case services, choose outputs | Numerical image analysis |
| Domain | Image, configuration and result value types, invariants | CUDA calls, file I/O |
| Image I/O | Decode/encode PGM, validate file structure, manifest I/O | Statistical interpretation |
| Application services | Orchestrate test generation, verification, image analysis and benchmarking | Duplicate numerical kernels |
| Compute abstraction | Backend contract, capability checks, factory | Read or export files |
| CPU compute | Reference numerical implementation; optional CPU worker strategy | Depend on CUDA runtime |
| CUDA compute | Device buffers, kernels, launch geometry, timings; naive/optimized variants | Parse CLI or decide scientific conclusions |
| Execution / scheduling | Image jobs, one worker per selected physical device, ordered collection | Pixel-level algorithm implementation |
| Statistics / validation | Interpret raw counts, compute metrics, compare against CPU reference | Train classifiers |
| Reporting | JSON/CSV serialization, provenance, statuses and timing fields | Fabricate missing outputs |

## 4. Proposed class architecture

Use composition and value types first. Avoid excessive inheritance; the principal polymorphic boundary is `IComputeBackend`. Names below are conceptual C++ APIs; implement minimal signatures and adjust them if necessary while preserving responsibilities. Use `std::vector<uint8_t>` for images and fixed-width integer types for counts.

```mermaid
classDiagram
  class ApplicationController
  class FixtureService {
    +generate(request, backend) FixtureResult
    +verify(request, backend) FidelityResult
  }
  class AnalysisService {
    +analyze(image, config, backend) AnalysisResult
  }
  class BatchExecutor {
    +run(jobs, executionConfig) BatchResult
  }
  class BenchmarkRunner {
    +run(config) BenchmarkReport
  }
  class IComputeBackend {
    <<interface>>
    +descriptor() BackendDescriptor
    +analyzeRaw(image, config) RawAnalysis
    +generateFixture(cover, config) FixtureData
    +verifyFixture(cover, fixture, config) RawFidelity
  }
  class CpuSerialBackend
  class CpuThreadedBackend
  class CudaBackend {
    -deviceId: int
    -variant: KernelVariant
    -workspace: CudaWorkspace
  }
  class BackendFactory
  class DeviceRegistry
  class CudaWorkspace
  class PgmCodec
  class StatisticsInterpreter
  class ResultComparator
  class ReportWriter
  class Image {
    +width: size_t
    +height: size_t
    +pixels: vector
  }
  class RawAnalysis {
    +histogram: Histogram256
    +rsCounts: RsCounts
    +timing: TimingBreakdown
  }
  class AnalysisResult
  ApplicationController --> FixtureService
  ApplicationController --> AnalysisService
  ApplicationController --> BatchExecutor
  ApplicationController --> BenchmarkRunner
  ApplicationController --> PgmCodec
  ApplicationController --> BackendFactory
  ApplicationController --> ReportWriter
  FixtureService --> IComputeBackend
  FixtureService --> StatisticsInterpreter
  AnalysisService --> IComputeBackend
  AnalysisService --> StatisticsInterpreter
  BatchExecutor --> AnalysisService
  BatchExecutor --> PgmCodec
  BatchExecutor --> BackendFactory
  BenchmarkRunner --> FixtureService
  BenchmarkRunner --> AnalysisService
  BenchmarkRunner --> BatchExecutor
  BenchmarkRunner --> BackendFactory
  BenchmarkRunner --> ResultComparator
  BackendFactory --> DeviceRegistry
  BackendFactory ..> IComputeBackend : creates
  IComputeBackend <|.. CpuSerialBackend
  IComputeBackend <|.. CpuThreadedBackend
  IComputeBackend <|.. CudaBackend
  CudaBackend *-- CudaWorkspace
  IComputeBackend ..> Image
  IComputeBackend ..> RawAnalysis
  StatisticsInterpreter ..> RawAnalysis
  StatisticsInterpreter ..> AnalysisResult
```

### 4.1 Domain and interfaces

| Type | Responsibility / invariants |
|---|---|
| `Image` | Owning row-major contiguous grayscale 8-bit data; positive dimensions; checked width × height; exact pixel count. No device pointers. |
| `AnalysisConfig` | Explicit enabled algorithms, RS grouping/mask definition and parameters, algorithm version. Same config for all backends. |
| `FixtureConfig`, `FixtureManifest` | Fixed synthetic test configuration, known bit count, deterministic seed/version or expected bits; reference dimensions and IDs. No keys or arbitrary secret input. |
| `BackendDescriptor`, `KernelConfig`, `ExecutionConfig` | Backend kind, CUDA variant, block size, selected physical GPU IDs, scheduling policy; distinguish one-device computation from batch topology. |
| `Histogram256` | 256 `uint64_t` counts; sum equals analyzed sample count. |
| `RsCounts` | Regular/singular/unchanged counts for each required mask/transformation and number of eligible groups; exact definition documented. |
| `RawAnalysis`, `RawFidelity` | Raw counts and integer sums where possible; timing metadata; optional disabled metrics explicitly absent. |
| `AnalysisResult`, `FidelityResult` | Interpreted metrics, validity/reason per metric, image identity, warnings. No definitive steganography label. |
| `ImageJob`, `JobResult`, `BatchResult` | Stable job index and source, status, result or diagnostic, assigned physical device where applicable. |
| `TimingBreakdown`, `BenchmarkReport` | Host duration, device kernel and transfer durations where measured, configuration, repetition statistics and correctness status. |

`IComputeBackend` operates synchronously at its public boundary (it returns completed host results). Internal CUDA calls may be asynchronous. Each backend instance is owned by one worker; it is not shared across threads. Its implementation can retain workspace capacity between images. A factory creates an instance from a validated descriptor. Multi-GPU is not a subclass: `BatchExecutor` creates multiple independent `CudaBackend` instances. `CudaWorkspace` owns per-device RAII buffers, streams and events; destruction happens on the correct device. Kernels are free functions in `.cu` translation units, not virtual member functions. Do not expose CUDA headers in public CPU/domain headers.

`StatisticsInterpreter` is a pure host-side module: pair-of-values scoring and RS estimation use identical formulas for all backends. `ResultComparator` checks raw counts exactly and floating metrics with documented tolerances, including status and infinity. The CLI writes structured results through `ReportWriter`; services return results without filesystem side effects. The CLI handles single-image and fixture I/O, and the batch executor handles streaming input I/O for its jobs. Keep application logic and GPU resource ownership separated.

## 5. Numerical requirements and correctness

### Controlled experimental fixtures (UC-01, UC-02)

Initially support PGM P5, maxval 255, one channel. Validate file and capacity before creating output. Use a fixed documented synthetic-bit generation procedure and manifest; preserve the input. Verify the saved and reloaded image against the known fixture; report BER, MSE, PSNR, changed-sample fraction and maximum absolute difference. MSE = sum squared difference / sample count; PSNR = 10 log10(255²/MSE), positive infinity if MSE=0. Use wide accumulators and distinguish numerical fidelity from security. Empty test data must either be explicitly rejected or treated as a clean control with BER not applicable; document the choice. Never accept arbitrary secret messages or add covert transport, evasion or concealment optimization.

### Analysis (UC-03, UC-04)

Histogram: count all 8-bit intensities. Pair diagnostic: Q = sum over k=0..127 of (H[2k] - H[2k+1])² / (H[2k] + H[2k+1]), omitting zero-total pairs. Convert operands before subtraction and squaring to avoid overflow. Report valid pair count and insufficient statistical support. This diagnostic is not automatically a p-value or a universal probability. Do not label it as a faithful reproduction of a specific paper's full test without verification. P-values are not a core requirement.

RS: implement the exact grouping, masks, boundary-value handling, transformations, classification and estimator of a documented classical method. The provided specification describes the smoothness example and required outputs, not the complete estimator. Before implementing RS, read the primary reference, write `documents/guides/rs_method.md` with definitions, citations and hand-checked vectors, and ensure the CPU and CUDA variants share identical group semantics. Invalid roots/denominators or insufficient groups must produce an explicit invalid/inconclusive estimate, not a clipped or invented value. If the primary source cannot be accessed, report a blocker; complete the histogram path and do not claim RS completeness. The analysis must never consume the fixture manifest, known payload or cover image. DCT and window-based diagnostic maps are optional, not part of MVP.

Reference starting points retained from the project specification (not newly verified in this design revision):

- Westfeld & Pfitzmann, *Attacks on Steganographic Systems*: https://dblp.org/rec/conf/ih/WestfeldP99.html
- Fridrich, Goljan & Du, *Detecting LSB Steganography in Color and Gray-Scale Images*: https://doi.org/10.1109/93.959097
- NVIDIA CUDA C++ Best Practices Guide: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- Optional DCTR feature-extraction precedent: https://library.imaging.org/ei/articles/28/8/art00013 (not a learned detector requirement).

## 6. Backend and scheduling design

| Variant | Behavior | Experiment |
|---|---|---|
| CPU serial | Optimized C++ loops, single thread, same raw results | Reference and speedup denominator |
| CPU threaded (recommended) | Disjoint chunks/groups, per-thread counts, merge | CPU scaling; no racy shared counter |
| CUDA naive | Coalesced input where natural, direct global histogram atomics, simple raw group counts/metric reductions | Isolate basic GPU implementation |
| CUDA optimized | Per-block shared histograms and merge; block-local counters and reductions; tune block sizes, reuse buffers | Contention, memory traffic, synchronization |
| Multi-GPU static | Same CUDA variant per selected device; distribute whole independent images deterministically, e.g. round-robin | Inter-image scaling |
| Multi-GPU dynamic (optional) | Bounded job queue, one worker per GPU, stable output order | Load imbalance vs scheduler overhead |

Keep variants scientifically comparable: same image, algorithm definitions, precision, group policy and outputs. No intentionally inefficient CPU baseline. CUDA integer totals must not overflow; shared partial counts need proven bounds or sufficiently wide type. Every block participant reaches required barriers; handle tail elements and odd image widths. Check CUDA errors after API calls, kernel launch and synchronization. Reuse device buffers only when safely sized and synchronized. Measure global atomics vs partial histogram merge independently where practical.

Multi-GPU lifecycle:

1. Discover devices at runtime and validate unique requested IDs. A multi-GPU run explicitly requires >=2 distinct accessible physical devices. Return a clear error otherwise; never silently fake a multi-GPU run.
2. Assign whole image jobs (not slices) to each worker. In each worker select its CUDA device before creating the backend, workspace or stream. Each job is processed by the same `AnalysisService` using that worker's backend. No shared writable device buffers, no MPI/NCCL required, no inter-GPU halo exchange for independent images.
3. Collect outputs by stable input index with per-job failures. Worker-level failures are recorded; continue independent jobs where safe. Join all workers before returning, destroy device resources on the owning device. No concurrent mutation of shared report containers without an explicit safe ownership/synchronization strategy.
4. Single-GPU and CPU collection runs use the same job/result contract. Cap in-flight decoded images and workspace allocations; stream dataset processing rather than load everything into memory. For strong scaling report same fixed batch, for weak scaling same work per GPU (if enough devices). Record actual hardware and counts.

Multi-GPU on one machine is device-level parallelism; it is not a multi-node distributed deployment. MPI and spatial halo exchange are out of baseline scope.

## 7. Proposed repository layout

```text
SteganoCUDA/
  CMakeLists.txt
  README.md
  documents/
    specifications/     # Project definition and implementation context
    guides/             # Method, architecture, experiments and validation
    references/         # Lectures and bibliography
  include/stegano/
    domain/             # Image, configuration, results
    application/        # services, batch, benchmarks
    compute/            # interface, factory
    io/                 # codecs, manifest and reports
    statistics/         # interpretation and comparison
  src/
    cli/main.cpp
    application/
    io/
    statistics/
    compute/cpu/
    compute/cuda/       # backend, workspace, kernels/*.cu
    execution/          # device discovery, worker scheduling
  tests/
    unit/
    integration/
    fixtures/
  benchmarks/
    configs/
  scripts/              # optional benchmark automation/plots
  data/                 # ignored raw datasets
  results/              # ignored generated experiment output
```

Use CMake, C++17 and CUDA C++17 where supported. CPU-only build must configure, compile and run tests without toolkit/GPU; CUDA support is an explicit build option (e.g. `STEGANO_ENABLE_CUDA`), with clear configure errors when requested but absent. CPU-only build must return unavailable for CUDA requests. Link threads using CMake; keep dependencies minimal, document any added JSON library or test framework. No unnecessary dependency downloads. `Release` builds for benchmarks. Use `ctest`; conditionally register/skip hardware-dependent tests honestly. Use `.gitignore` for generated builds, raw datasets, and results. Do not alter unrelated existing files.

## 8. Proposed CLI contract (illustrative, not frozen)

```
steganocuda generate --input cover.pgm --output fixture.pgm --manifest fixture.json --rate 0.1 --seed 42 --backend cpu
steganocuda verify --cover cover.pgm --input fixture.pgm --manifest fixture.json --backend cpu
steganocuda analyze --input image.pgm --backend cuda-optimized --devices 0 --output report.json
steganocuda batch --input-dir data/ --backend cuda-optimized --devices 0,1 --schedule static --output results.csv
steganocuda benchmark --config benchmarks/configs/smoke.json --output results/benchmark.csv
```

Keep `cpu`, `cpu-threaded` (if implemented), `cuda-naive`, `cuda-optimized` as backend variants; device list and scheduling define topology, not a new algorithm. Validate malformed options, unsupported combinations, invalid inputs, accidental overwrite, insufficient capacity, duplicate GPU IDs and unavailable backends. Explicit `--force` only if deliberately supported. Batch report records successes and errors; nonzero exit on partial or total failure, with documented exit convention. JSON numbers must be standards-compliant: represent infinite PSNR or absent metrics with null plus explicit status rather than invalid JSON tokens. For CSV document representation and escape fields correctly.

## 9. Experimental protocol

Use deterministic synthetic images (constant, gradient, checkerboard, seeded texture, odd dimensions) for correctness and contention tests, BOSSbase subset for classical statistical tests, and high-resolution inputs such as DIV2K for throughput (convert to documented grayscale lossless representation outside timed runs). Use ground truth only for evaluation. Dataset files are not mandatory to build/run tests. Measure false-positive behavior on clean images and statistical response to fixed synthetic test rates; any threshold sweep is evaluation only, not a trained classifier.

Compare 128/256/512 threads for linear kernels where valid; optional 8×8/16×16/32×8 spatial configurations if a spatial kernel is used. Vary resolution, batch size, intensity concentration, and actual GPU count. Record compiler, optimization flags, CUDA runtime/toolkit, driver, GPU model/device IDs, CPU, repetitions, warmups, algorithm version, seeds and all configuration values. Use a documented timing boundary: compute-only includes transfer+execution for GPU (host-resident input through completed host result), pipeline end-to-end additionally includes I/O and orchestration. Compare like-for-like across backends; do not compare CPU full pipeline against GPU kernel-only. Use steady-clock host timing and CUDA events per stream/device; report kernel, H2D and D2H times separately where measured. Device times summed across workers are not elapsed makespan; use host wall time for speedup and throughput. Warm-up, then report repeated runs with median and dispersion. Separate initialization/cold runs from steady-state buffer reuse; record failures and correctness mismatch. Speedup = CPU serial time / variant time; multi-GPU strong scaling = one GPU time / p GPU time, same workload; efficiency = scaling / p. No speedup is a valid result.

## 10. Tests and definition of done

| Area | Acceptance tests |
|---|---|
| Image I/O | Valid P5, comments/header checks, exact raster, malformed/truncated/unsupported data, dimension overflow; original remains unchanged. |
| Fixtures | Fixed seed reproducibility; capacity validation; save/reload verification; zero BER for valid lossless fixture; max change <=1 for simple LSB test; identical-image PSNR infinity. |
| Histogram | Exact 256 bins for small hand-counted and constant images; count sum invariant; empty/invalid input rejected. |
| Pair statistic | Hand-counted balanced/unbalanced pairs, zero pairs, wide counts; documented validity. |
| RS | Hand-verified groups/masks, edge values, odd dimensions, degenerate estimate handling, CPU/GPU count agreement. |
| Backends | CPU/naive/optimized raw counts equal; metrics within documented tolerance; tail blocks and varying block sizes; no races/memory errors. |
| Batch | Stable job IDs/order, exactly-once completion per job, corrupt image handling, device validation, one/two-device behavior when hardware available. |
| Benchmark | Same workload, CPU correctness baseline, usable CSV/JSON; no reported times for skipped variants; invalid comparisons flagged. |

## 11. Implementation sequence (approval gates)

1. **Foundation:** inspect repo, establish CMake CPU-only build, domain types, PGM codec, minimal CLI and tests. No CUDA requirement for first build.
2. **Core CPU analysis:** implement histogram and pair statistic with UC-03 tests; resolve RS primary-source semantics and implement/test RS; explicitly mark incomplete algorithms until validated.
3. **Controlled experiment:** UC-01/02 synthetic fixtures and fidelity tests; no arbitrary payload support.
4. **Single GPU:** CUDA device abstraction, RAII, naive then optimized core primitives; compare raw results with CPU. Optional CPU multithreading can be introduced as an isolated comparison.
5. **Batch & multi-GPU:** UC-04 static assignment, real distinct devices, error handling, deterministic order; test CPU and single GPU even if only these are available. Record untested multi-GPU execution explicitly.
6. **Benchmark:** UC-05 experiment config, timing, reference validation, reproducible output; document actual environment and limitations. Add dynamic scheduling/DCT only after core is complete and approved.

For every milestone report actual files changed, build/test commands and outcomes, remaining gaps, decisions and whether physical CUDA/multi-GPU tests ran. Do not substitute stubs for finished functionality or claim tests that were not executed. The architecture is a starting point for review; explain changes rather than silently expanding scope.
