# Algorithm traceability

M01 implements the shared FR01 image input and output path. M02 implements
UC-03 on the sequential CPU. The remaining rows describe planned work.
The CPU and CUDA smoke tests cover toolchain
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
| UC-03, FR03 (M02) | Histogram, Q and grayscale chi-square. Context §5, specification §3.1, P01 §4.1 pp. 8–11 | `src/compute/cpu/cpu_serial_backend.cpp`, `src/statistics/statistics_interpreter.cpp` | `tests/unit/histogram.cpp` and `tests/unit/pair_score.cpp` cover hand counts, exact sums, sparse pairs, pooling, wide arithmetic and reference tails |
| UC-03, FR04 (M02) | RS counts and estimator. P02 §§2–3.1, P03 pp. 23–25, [RS specification](rs_method.md) | Same backend and interpreter, `src/application/analysis_service.cpp` | `tests/unit/rs.cpp` covers hand-checked groups, signed endpoints, incomplete groups, degenerate cases and validity reasons |
| UC-01–03 and UC-05, FR05–06 | Equivalent serial, naive CUDA and optimized CUDA computations. Specification §5, P07, P11–P14, T01–T04 | `include/stegano/compute/`, `src/compute/cpu/`, `src/compute/cuda/kernels/` | `tests/integration/backend_agreement.cpp` for exact raw outputs, floating tolerances, block tails and unsupported configurations |
| UC-04, FR07 | Bounded independent jobs, stable per-image results. Specification §6.1, P15–P16 and T06 | `src/application/batch_executor.cpp`, `src/execution/` | `tests/integration/batch.cpp` for ordering, exactly-once completion, corrupt images, duplicate IDs and conditional physical device checks |
| UC-05, FR08 | Comparable workloads, validation, timing and export. Specification §8, P07, P13–P14, T02, T07 | `src/application/benchmark_runner.cpp`, `src/statistics/result_comparator.cpp`, `src/io/report_writer.cpp` | `tests/integration/benchmark_report.cpp` for metadata, mismatches, missing hardware, valid JSON and escaped CSV |

## M01 validation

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

The project owner independently validated commit
`080724791a2fc42912910b2c51dca2faf7991597` on Google Colab. The reported
host ran Ubuntu 24.04 with GCC 13.3.0 and CMake 3.31.10. One NVIDIA Tesla T4
was available with compute capability 7.5, 15360 MiB of memory, driver
580.82.07 and CUDA Toolkit 13.0.88.

| M01 configuration | Configure and build | CTest | CLI |
| --- | --- | --- | --- |
| CPU only | Passed | 4/4 passed | Usage verified |
| CUDA enabled, architecture 75 | Passed | 5/5 passed, including device discovery | Usage verified |

This evidence covers the M01 revision and CUDA runtime discovery on one
device. Statistical kernels and multi-GPU computation remain untested.

## M02 sequential analysis

The `steganocuda.analysis.v1` report identifies the input path, dimensions
and actual backend. [AnalysisService](../src/application/analysis_service.cpp)
gets completed host counts from [IComputeBackend](../include/stegano/compute/compute_backend.hpp).
[CpuSerialBackend](../src/compute/cpu/cpu_serial_backend.cpp) scans N pixels
and G disjoint horizontal groups in two passes. The 256 histogram counters
and four sets of RS counts are unsigned 64-bit integers. Each count is
bounded by the validated image size. Runtime is O(N) and auxiliary space
is O(1). [StatisticsInterpreter](../src/statistics/statistics_interpreter.cpp)
checks each count against a remaining budget before interpretation. This
rejects erroneous totals even when naive unsigned addition would wrap.
[ReportWriter](../src/io/report_writer.cpp) serializes the typed result.
Only one fixed configuration is implemented. No backend has access to a
cover, fixture metadata, reports or device selection for this computation.

### Histogram and pair diagnostic

Each sample increments H[v] exactly once, including RS row tails.
For k from 0 to 127, define E = H[2k], O = H[2k+1] and T = E + O.
Omit empty pairs and sum `Q = Σ (E−O)²/T` over the remaining pairs, as
specified in project §3.1 and implementation context §5. Form the unsigned
absolute difference first, then widen to long double before squaring.
The report includes the number of nonempty pairs and those with T < 9.
Q is descriptive even when support is weak. Fewer than two nonempty pairs
give `insufficient_pairs`. Otherwise support is `sparse_pairs` if any pair
has T < 9, or `adequate_counts` if all meet that count threshold.

### Chi-square statistic and upper tail

[P01, Westfeld and Pfitzmann, §4.1, pp. 8–11](../References/Papers/1%20-%20classical_steganalysis/01-Attacks_on_Steganographic_Systems.pdf)
defines pairs, the expected mean, a single observed representative per
category, the degrees of freedom and equation (1). See also the
[public copy, pp. 10–11](https://users.ece.cmu.edu/~adrian/487-s06/westfeld-pfitzmann-ihw99.pdf#page=10).
Here intensity order replaces the sorted palette. The sample is the whole
image. P01's growing-prefix experiments are outside this baseline.

1. The reference model assumes balanced random replacement and sufficiently
   independent observations. A pair's total is preserved by LSB replacement.
   The even count has expected value T/2. Choosing the odd representative
   yields the same squared residual.
2. P01 requires expected counts strictly greater than 4 and permits merging.
   Our deterministic rule scans pairs from dark to light. Accumulate even
   and odd counts separately until the total reaches at least 9, then close
   the category. Append any short final run to the last complete category.
   If fewer than two complete categories exist, set `insufficient_categories`,
   df = 0 and both statistic and p-value to null. No observations are removed
   to improve the score. Pooling can hide opposing imbalances.
3. For K complete categories compute
   `χ² = Σ (E−T/2)²/(T/2) = Σ (E−O)²/(2T)` with df = K−1, using pooled
   counts. Without pooling this is Q/2. The project Q always uses the
   original pairs. Its value has no associated p-value here.
4. Evaluate the nominal upper-tail probability
   `Γ(df/2, χ²/2) / Γ(df/2)` for that reference distribution. Integer and
   half-integer shapes start with exp and erfc
   ([DLMF 8.4.5–6](https://dlmf.nist.gov/8.4#E5)).
   The [upper gamma recurrence](https://dlmf.nist.gov/8.8#E2) adds
   `exp(a log z − z − log Γ(a+1))` per step with z = χ²/2.
   Zero statistic gives 1 exactly. A tail that underflows double gives
   `tail_underflow` with a null p-value and the finite statistic retained.

The reported tail describes compatibility with the stated model. Natural
correlation, data-dependent pooling, nonuniform replacement and local
structure can invalidate its calibration. It cannot give the probability
that the image contains a message. The [RS decision record](rs_method.md)
separately defines the estimated rate and its invalid states.

### Acceptance evidence

The hand-authored `tests/fixtures/analysis.pgm` has 5 columns and 6 rows.
Four constant groups and two endpoint patterns leave one excluded column
per row for RS. Histogram bins 0, 1, 254 and 255 contain 12, 3, 3 and 12.
Thus Q = 2 × 81/15 = 10.8, χ² = 5.4 and df = 1. The tail is
erfc(√2.7) ≈ 0.02013675155034635. Doubling the three-group RS example
preserves its roots and yields a rate of 0.38196601125010515 bits/pixel.
The 3 × 2 M01 fixture has Q = 6 and insufficient support for both estimates.
These are arithmetic checks on synthetic inputs with no implied ground truth.

Require integer counts and status codes to match exactly. For interpreted
values allow absolute or relative error up to 1e−12. JSON uses round-trip
double precision. The text view is rounded for reading.
`tests/integration/analyze.cmake` parses the reports and checks existing
file protection, invalid arguments and malformed inputs. The local Windows
Clang runs passed all eight CPU tests in Release, Debug and an instrumented
Debug build with AddressSanitizer and UndefinedBehaviorSanitizer.

An independent local check used seed 8227 and mpmath at 65 decimal digits.
For each df from 1 to 127, one histogram with df + 1 supported pairs was
checked against the upper incomplete gamma integral. Maximum relative error
in the reported tail was 1.06 × 10⁻¹⁶ in that run. Another 120 deterministic
images of widths 1–73 and heights 1–37 matched a separate calculation using
the shifted flip identity, explicit variation sums and both quadratic roots.
These checks were performed outside the application. The checked-in CTest
suite uses only C++17 and CMake.

### M02 Colab validation

On 15 December 2026 the project owner independently ran the CPU Release
checks on Google Colab. The notebook verified the source ZIP against SHA-256
`8947c8c5d948219424836d780c18d6fbcc28d8555b2f3ccdf1b8e3186ef707d3`.
This digest identifies the uncommitted M02 snapshot based on the M01
commit recorded above. The run used Ubuntu 24.04.5 LTS on x86-64, two
logical Intel Xeon CPUs at 2.20 GHz, GCC 13.3.0 and CMake/CTest 3.31.10.

Configuration and compilation succeeded. All eight CPU tests passed.
The CLI reproduced the canonical PGM byte for byte. The notebook checked
the 256 bins, RS group and tail counts, Q, χ², upper tail and RS rate
against the reference values above. It also verified null estimates and
the expected statuses for the tiny image. The run generated the diagnostic
archive `20261215T195857Z_8947c8c5d948_cqpu8mqk.zip` in Colab.
CUDA and multi-GPU computation were outside this CPU-only run.

## Boundaries for future implementation

- `ApplicationController` validates requests and delegates to `FixtureService`,
  `AnalysisService`, `BatchExecutor` or `BenchmarkRunner`. Only controlled
  evaluation uses covers and manifests. The analyzer accepts an image alone.
- `Image` is a host value type. `IComputeBackend` returns
  completed host results such as `RawAnalysis` with `Histogram256` and `RsCounts`.
  `StatisticsInterpreter` produces an `AnalysisResult` with validity information.
  Keep the same host interpretation across future backends.
- The `make_backend` factory currently selects `CpuSerialBackend`. Future
  variants include an optional `CpuThreadedBackend`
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
