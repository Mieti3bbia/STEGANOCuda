# Algorithm traceability

M01 implements the shared FR01 image input and output path. The remaining
rows describe planned work. The CPU and CUDA smoke tests cover toolchain
and device discovery separately. Use the [source inventory](source_inventory.md)
to identify the reviewed versions of P01–P20 and T01–T07.

The [use cases](../Documents/SteganoCUDA_Use_Case_Definition.pdf) define the
operator's goals. The [specification](../Documents/SteganoCUDA_Project_Specification.pdf)
and [implementation context](../Documents/SteganoCUDA_Implementation_Context.md)
supply the proposed numerical and architectural contracts.

## Use cases and acceptance evidence

| UC and requirement | Operation and evidence | Implementation paths | Tests and expected evidence |
| --- | --- | --- | --- |
| All, FR01 (M01) | Single grayscale PGM P5 image. Specification §2.2, [Netpbm](https://netpbm.sourceforge.net/doc/pgm.html) | `src/domain/image.cpp`, `src/io/pgm_codec.cpp`, `src/cli/main.cpp` | `tests/unit/image.cpp`, `tests/unit/pgm_codec.cpp`, `tests/integration/cli.cmake` for size, exact samples, invalid files, exit codes and preservation of originals |
| UC-01, FR02 | Controlled synthetic fixture and manifest. Specification §2.2 and use cases p. 2. P06 is background | `src/application/fixture_service.cpp`, `src/compute/cpu/`, `src/io/` | `tests/integration/fixture_generation.cpp` for deterministic seeds, capacity errors, no partial outputs and preservation of the original |
| UC-02, FR02 | Recovery and fidelity against matching references. Specification §2.3 | `src/application/fixture_service.cpp`, `src/statistics/statistics_interpreter.cpp` | `tests/unit/fidelity.cpp` for lossless recovery, mismatched references, identical images, changed fraction, maximum difference and invalid statuses |
| UC-03, FR03 | Histogram and project pair diagnostic. Context §5, specification §3.1, P01 §4.1 pp. 8–11 in local copy | `src/compute/cpu/cpu_serial_backend.cpp`, `src/statistics/statistics_interpreter.cpp` | `tests/unit/histogram.cpp` and `tests/unit/pair_score.cpp` for hand counts, exact sum, balanced and sparse inputs, wide arithmetic |
| UC-03, FR04 | RS counts and estimator status. P02 §§2–3.1, P03 pp. 23–25, [method decisions pending](rs_method.md) | `src/application/analysis_service.cpp`, `src/compute/cpu/`, `src/statistics/` | `tests/unit/rs.cpp` for hand-checked groups, endpoints, incomplete groups, degenerate cases and validity reasons |
| UC-01–03 and UC-05, FR05–06 | Equivalent serial, naive CUDA and optimized CUDA computations. Specification §5, P07, P11–P14, T01–T04 | `include/stegano/compute/`, `src/compute/cpu/`, `src/compute/cuda/kernels/` | `tests/integration/backend_agreement.cpp` for exact raw outputs, floating tolerances, block tails and unsupported configurations |
| UC-04, FR07 | Bounded independent jobs, stable per-image results. Specification §6.1, P15–P16 and T06 | `src/application/batch_executor.cpp`, `src/execution/` | `tests/integration/batch.cpp` for ordering, exactly-once completion, corrupt images, duplicate IDs and conditional physical device checks |
| UC-05, FR08 | Comparable workloads, validation, timing and export. Specification §8, P07, P13–P14, T02, T07 | `src/application/benchmark_runner.cpp`, `src/statistics/result_comparator.cpp`, `src/io/report_writer.cpp` | `tests/integration/benchmark_report.cpp` for metadata, mismatches, missing hardware, valid JSON and escaped CSV |

## M01 · FR01 validation

[`Image`](../include/stegano/domain/image.hpp) owns one contiguous row-major
buffer of unsigned bytes. [`PgmCodec`](../include/stegano/io/pgm_codec.hpp)
checks decimal fields, the product of the dimensions and the remaining length
of a seekable input before allocating. For H header bytes and N samples, a
read takes O(H + N) time and O(N) image storage. A copy writes a canonical
header and the same N bytes to an exclusively created file. The
[CLI format contract](../README.md#inspect-or-copy-an-image) records the
CRLF convention and the single-image restriction.

The hand-authored `tests/fixtures/tiny.pgm` has rows `[10, 35, 0]` and
`[32, 255, 13]`. Its first byte is LF. `cli.pgm` checks the metadata,
byte equality, invalid arguments and existing-file protection. `io.pgm`
also exercises all 256 gray levels, constant and checkerboard images,
a fixed seeded texture, header comments and malformed rasters.
`domain.image` checks ownership, dimensions and overflow. All three and
`build.cpu` passed locally on Windows with Clang in Debug and Release.
These checks cover file handling only.

## Boundaries for future implementation

- `ApplicationController` validates requests and delegates to `FixtureService`,
  `AnalysisService`, `BatchExecutor` or `BenchmarkRunner`. Only controlled
  evaluation uses covers and manifests. The analyzer accepts an image alone.
- `Image` and `ExecutionConfig` are host value types. `IComputeBackend` returns
  completed host results such as `RawAnalysis` with `Histogram256` and `RsCounts`.
  `StatisticsInterpreter` produces an `AnalysisResult` with validity information.
  The project pair diagnostic is distinct from reproducing P01's full test.
  It supplies no probability of hidden information.
- `BackendFactory` selects `CpuSerialBackend`, optional `CpuThreadedBackend`
  or a single-device `CudaBackend` with a private RAII `CudaWorkspace`.
  `DeviceRegistry` validates availability. Keep CUDA headers private.
- Multi-GPU execution composes workers and per-device backends. Scheduling
  must leave the numerical method unchanged. `ResultComparator` checks the CPU
  reference before the runner records a comparison in `BenchmarkReport`.

## Record to complete for each numerical method

| Field | Evidence required before marking the method validated |
| --- | --- |
| Identity | UC, requirement, algorithm ID and version, owner module |
| Scientific basis | Bibliographic ID, actual edition, page, section or equation, review status |
| Definition | Formula, assumptions, input domain, output units and interpretation limits |
| Boundaries | Dimensions, overflow bounds, group ownership, tails, invalid inputs and statuses |
| Execution | Sequential complexity, parallel decomposition, memory and synchronization costs |
| Implementation | Exact header and source paths, revision, deviations and rationale |
| Validation | Hand-checked inputs and expected values, test IDs, tolerances, hardware and observed results |

Track source review, implementation and validation independently.
FR09–FR12 cover optional or subsequent work, including CPU threading,
additional formats, dynamic scheduling and DCT.
