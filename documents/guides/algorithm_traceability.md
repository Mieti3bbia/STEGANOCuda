# Algorithm traceability

M01 implements the shared FR01 image input and output path. M02 implements
UC-03 on the sequential CPU. M03 adds UC-01 and UC-02 on the same backend.
M04 implements the corresponding single-GPU computations under FR05 and
[passed validation on one Tesla T4](#m04-colab-validation).
M05 implements FR06 and [passed the three-backend comparison](#m05-colab-validation).
The [single-input timing extension](#single-input-speedup-and-work-distribution)
covers part of FR08. M06 implements FR07 with [host checks](#m06-batch-validation)
and [one verified GPU](#m06-colab-validation). Multi-GPU validation remains open.
M07 implements [the FR08 benchmark workflow](#m07-benchmark-validation).
M07B [compares four backends on the same inputs](#m07b-colab-validation).
M08B [distributes tiles across CUDA blocks](#m08b-validation) and
[compares assignment policies on one T4](#m08b-colab-validation).
[M09](#m09-validation) links the requested configuration, current build,
measured inputs and downloadable diagnostics.
The CPU and CUDA smoke tests cover toolchain
and device discovery separately. Use the [source inventory](source_inventory.md)
to identify the reviewed versions of P01–P20 and T01–T07.

The [use cases](../specifications/SteganoCUDA_Use_Case_Definition.pdf) define the
operator's goals. The [specification](../specifications/SteganoCUDA_Project_Specification.pdf)
and [implementation context](../specifications/SteganoCUDA_Implementation_Context.md)
supply the proposed numerical and architectural contracts.
The [execution configuration addendum](execution_configuration.md) defines how
those contracts apply to different launch shapes. The [acceptance criteria](milestones.md)
identify the checks required before claiming backend equivalence.

## Use cases and acceptance evidence

| UC and requirement | Operation and evidence | Implementation paths | Tests and expected evidence |
| --- | --- | --- | --- |
| All, FR01 (M01) | Single grayscale PGM P5 image. Specification §2.2, [Netpbm](https://netpbm.sourceforge.net/doc/pgm.html) | `src/domain/image.cpp`, `src/io/pgm_codec.cpp`, `src/cli/main.cpp` | `tests/unit/image.cpp`, `tests/unit/pgm_codec.cpp`, `tests/integration/cli.cmake` for size, exact samples, invalid files, exit codes and preservation of originals |
| UC-01, FR02 (M03) | Controlled test generation, specification §2.2, use cases p. 2 | `src/application/fixture_service.cpp`, `src/compute/cpu/fixture.cpp`, `src/io/fixture_files.cpp` | `experiment.fixture`, `io.fixture`, `cli.fixture` |
| UC-02, FR02 (M03) | Recovery and fidelity, specification §2.3, use cases p. 2 | `src/compute/cpu/fixture.cpp`, `src/statistics/fidelity.cpp`, `src/io/report_writer.cpp` | `experiment.fidelity`, `io.fixture`, `cli.fixture` |
| UC-03, FR03 (M02) | Histogram, Q and grayscale chi-square. Context §5, specification §3.1, P01 §4.1 pp. 8–11 | `src/compute/cpu/cpu_serial_backend.cpp`, `src/statistics/statistics_interpreter.cpp` | `tests/unit/histogram.cpp` and `tests/unit/pair_score.cpp` cover hand counts, exact sums, sparse pairs, pooling, wide arithmetic and reference tails |
| UC-03, FR04 (M02) | RS counts and estimator. P02 §§2–3.1, P03 pp. 23–25, [RS specification](rs_method.md) | Same backend and interpreter, `src/application/analysis_service.cpp` | `tests/unit/rs.cpp` covers hand-checked groups, signed endpoints, incomplete groups, degenerate cases and validity reasons |
| UC-01–03, FR05 (M04) | Serial CPU and naive CUDA. Specification §5 variant V2, T01–T02 | [Backend](../../src/compute/cuda/cuda_backend.cu), [naive pipeline](../../src/compute/cuda/naive_pipeline.cuh), [kernels](../../src/compute/cuda/kernels/naive.cuh), [launch planning](../../src/compute/cuda/launch_plan.cuh) | `execution.launch`, `execution.matrix`, `cli.execution`, `build.cuda` and `cuda.agreement` |
| UC-01–03, FR06 (M05) | [Optimized CUDA](#m05-optimized-cuda). Specification §5, P11, P13–P14, T01–T04 | `src/compute/cuda/kernels/optimized.cuh`, `src/compute/cuda/optimized_pipeline.cuh`, `src/execution/optimization.cpp` | `execution.optimization`, `cli.execution`, `cuda.optimized` |
| UC-04, FR07 | Bounded independent jobs, stable per-image results. Specification §6.1, P15–P16 and T06 | `src/application/batch_executor.cpp`, `src/execution/batch.cpp`, `src/compute/cuda/optimized_pipeline.cuh`, `src/io/batch_report.cpp` | `execution.batch`, `cli.batch`, `cuda.batch` and `cuda.multi_gpu` |
| UC-05, FR08 | [Single-input timing and validation](#single-input-speedup-and-work-distribution). Specification §8, P07, P13–P14, T02, T07 | `src/application/benchmark_runner.hpp`, `src/execution/performance.cpp`, `src/statistics/result_comparator.cpp`, `src/io/execution_report.cpp` | `execution.performance`, `execution.optimization`, `cli.execution`, `cli.fixture`, `cuda.optimized`. The [sweep driver](../../benchmarks/run.py) and [batch runner](../../src/application/batch_benchmark.cpp) are covered by `cli.benchmark` and notebook section 12. |
| UC-03 and UC-05, M08B | [Tile assignment on one GPU](#m08b-validation) | `src/compute/cuda/kernels/scheduled.cuh`, `src/execution/tile_schedule.cpp`, `benchmarks/scheduling.py` | `execution.tile_schedule`, `cli.scheduling`, `cuda.tile_schedule` and notebook section 12c. |
| UC-05, M09 | [Repeatability and validation](#m09-validation) | [Sweep](../../benchmarks/sweep.py), [driver](../../benchmarks/run.py), [archive verification](../../scripts/evidence.py) | [`cli.integration`](../../tests/integration/replay.py) and notebook sections 07, 10, 11a, 12 and 13. |

## M01 validation

[`Image`](../../include/stegano/domain/image.hpp) owns one contiguous row-major
buffer of unsigned bytes. [`PgmCodec`](../../include/stegano/io/pgm_codec.hpp)
checks decimal fields, the product of the dimensions and the remaining length
of a seekable input before allocating. For H header bytes and N samples, a
read takes O(H + N) time and O(N) image storage. A copy writes a canonical
header and the same N bytes to an exclusively created file. The
[CLI format contract](../../README.md#ispezionare-e-copiare-un-pgm) records the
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
and actual backend. [AnalysisService](../../src/application/analysis_service.cpp)
gets completed host counts from [IComputeBackend](../../include/stegano/compute/compute_backend.hpp).
[CpuSerialBackend](../../src/compute/cpu/cpu_serial_backend.cpp) scans N pixels
and G disjoint horizontal groups in two passes. The 256 histogram counters
and four sets of RS counts are unsigned 64-bit integers. Each count is
bounded by the validated image size. Runtime is O(N) and auxiliary space
is O(1). [StatisticsInterpreter](../../src/statistics/statistics_interpreter.cpp)
checks each count against a remaining budget before interpretation. This
rejects erroneous totals even when naive unsigned addition would wrap.
[ReportWriter](../../src/io/report_writer.cpp) serializes the typed result.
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

[P01, Westfeld and Pfitzmann, §4.1, pp. 8–11](../references/Papers/1%20-%20classical_steganalysis/01-Attacks_on_Steganographic_Systems.pdf)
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

## M03 controlled experiments

### Sources and scope

The [use cases](../specifications/SteganoCUDA_Use_Case_Definition.pdf) on page 2
specify UC-01 and UC-02. The [project specification](../specifications/SteganoCUDA_Project_Specification.pdf)
page 3 §§2.2–2.3 defines the single-bit grayscale baseline, its capacity and
the fidelity formulas. Page 8 lists FR02. The [implementation context](../specifications/SteganoCUDA_Implementation_Context.md)
§5 requires a reproducible procedure and reference checks. The local P06
paper (Sabareesh K and Divya M, 2017, PDF page 2) gives parallel processing
background. The sampling rule, format and rejection policy below are project
choices. The only test source is the built-in synthetic sequence.

### UC-01 generation

1. Read a valid single-image 8-bit P5 cover. Let N = width × height.
   [FixtureConfig](../../src/domain/fixture.cpp) parses a decimal rate r in
   [0,1] with up to nine fractional digits into integer units u = r × 10⁹.
   Use an unsigned decimal seed from 0 to 4294967295. Signs, exponents and
   leading zeroes on integer tokens are rejected. The generator selects
   K = floor(N × r) distinct samples. Compute K as
   `(N div 10⁹) × u + ((N mod 10⁹) × u div 10⁹)` to avoid overflow and
   floating-point rounding. Report K/N separately. Reject a positive rate
   giving K = 0. An explicit zero requests an unchanged control.
2. The [serial implementation](../../src/compute/cpu/fixture.cpp) defines
   `mt19937_64-subset-v1`. Seed one C++ [mt19937_64 engine](https://eel.is/c%2B%2Bdraft/rand.predef)
   per trial using [integer initialization](https://eel.is/c%2B%2Bdraft/rand.eng.mers).
   Traverse pixels once in row-major order. With n pixels left including
   the current one and k remaining selections, skip if k = 0 and select if
   k = n. Neither case consumes a selection draw. Otherwise draw 64-bit
   words until a word w is at least 2⁶⁴ mod n. Select when w mod n < k.
   The accepted interval contains a multiple of n words. This implements
   sampling without replacement at conditional probability k/n under the
   uniform-word model.
3. For each selection take the most significant bit b of the next word,
   replace only the sample's low bit with b and decrement k. Leave all
   other samples unchanged. This sequence is public and deterministic.
   There is no message input, secret key, extraction output or rate tuning.
4. [FixtureService](../../src/application/fixture_service.cpp) returns an
   owned image and manifest. [FixtureFiles](../../src/io/fixture_files.cpp)
   exclusively creates the PGM, reloads it and requires the same shape and
   all the same pixel bytes before exclusively creating the manifest.
   Handled failures during reload or manifest creation roll back the new
   PGM. These are separate filesystem operations. A process crash or power
   loss can leave an incomplete pair. Existing paths are protected and
   verification requires a complete pair.

### Manifest and reference matching

`steganocuda.fixture.v1` is a flat JSON object, at most 4096 bytes. It has
ten mandatory unique fields. Only the versioned schema and method strings,
unescaped ASCII field names, lowercase 16-digit hex identifiers and plain
decimal numbers are accepted. Key order and JSON whitespace may vary.
Malformed, missing, duplicate, unknown or inconsistent fields fail verification.

| Field | Meaning |
| --- | --- |
| `schema`, `method` | Exact format and sequence versions above |
| `width`, `height` | Positive dimensions checked independently of total area |
| `rate_bpp`, `seed`, `bit_count` | Requested rate, seed and recomputed K |
| `cover_id`, `fixture_id` | Fingerprints of the decoded original and expected rasters in row-major order |
| `experiment_id` | Fingerprint of width, height, u, seed, K, cover ID and fixture ID, in that order, each encoded as eight little-endian bytes |

The identifiers use [FNV-1a 64, RFC 9923 §§2 and 5](https://www.rfc-editor.org/rfc/rfc9923.html),
rendered as hexadecimal integers. They detect accidental mixups and can
collide. They provide no authentication. No filename or timestamp enters
the manifest. Repeated trials with the same decoded image, rate and seed
should produce identical PGM and JSON files across host systems.

### UC-02 recovery and image fidelity

Verification validates the manifest, both images' dimensions and the
original raster ID. It replays the synthetic trial and compares all N
observed samples with their expected values. For each of the K selected
pixels, it compares observed parity with the expected test bit. It keeps
this bit-error count B separate from the count of unexpected pixels U,
including changes outside the selected set or to higher bits.

The [host interpreter](../../src/statistics/fidelity.cpp) computes the following
metrics from the [raw counters](../../include/stegano/domain/fixture.hpp).
Let Δ be the absolute difference between the observed and original pixel.

| Metric | Definition and boundary cases |
| --- | --- |
| BER | B/K. When K = 0, JSON null and `ber_status=not_applicable`. |
| Changed fraction | Count of Δ > 0 divided by N, independent of K |
| Maximum absolute difference | Maximum Δ across all N pixels, at most 1 for an exact trial |
| MSE | Sum of Δ² divided by N |
| PSNR | 10 log₁₀(255²/MSE) dB. At zero MSE, positive infinity is encoded as null and `psnr_status=infinite`. |

Compute Δ in signed arithmetic before squaring. For 64-bit sums require
N ≤ floor((2⁶⁴−1)/65025). The bound covers arbitrary observed P5 images.
`steganocuda.fidelity.v1` links to the manifest by experiment ID and
records the actual raster ID. A wrong reference or inconsistent replay
gives exit 1 and no scores. For a valid reference, B > 0 gives
`recovery_mismatch`. If B = 0 and U > 0, the result is `fixture_mismatch`.
Both return exit 3 with measured values. Exact replay gives `ok` and exit 0.
Even zero BER and perfect visual fidelity cannot establish secrecy.

### Complexity and test evidence

Generation and replay require expected O(N) time and constant sequence
state. Storage for decoded images is O(N). Generation holds the original,
the generated image and a temporary reloaded copy during save verification.
For future backend comparisons preserve the exact trial sequence. One option
is to precompute the selection flags and reference bits once, process pixels
independently, then reduce counts, sums and maxima. Account for staging
and transfers separately. M03 implements only the sequential path.

- `experiment.fixture` checks [boundary rates, seeds and golden samples](../../tests/unit/fixture.cpp).
  For `tiny.pgm` with rate 0.5 and seed 42, positions 0, 1 and 4 receive
  test bits 1, 0 and 0. The expected raster is [11, 34, 0, 32, 254, 13].
  The expected experiment ID is `2637aeaf7265bf9e`.
- `experiment.fidelity` checks [measured errors and status handling](../../tests/unit/fidelity.cpp).
  The example has B = U = 0, three changes, MSE = 3/6 and PSNR ≈ 51.1411035653 dB.
  Restoring pixel 0 to 10 gives B = 1, BER = 1/3 and MSE = 2/6.
  A 70,000-pixel extreme comparison has squared error sum 4,551,750,000.
- `io.fixture` checks [save/reload, rollback and manifest validation](../../tests/integration/fixture_generation.cpp).
  `cli.fixture` checks [CLI isolation, exit codes, JSON and overwrite protection](../../tests/integration/fixture_cli.cmake).
  Require exact bytes, integer quantities and statuses. Use absolute or
  relative tolerance 1e−12 for floating-point reference values.

### M03 local validation

The working tree based on M02 commit `96938bd15ab0df66f9f549b972805031cddcaad7`
passed all 12 CPU tests on Windows with Clang 23.1.7, CMake 3.31.6 and Ninja.
The [source snapshot for Colab](colab_workflow.md#validate-m03-on-colab)
has SHA-256 `dcf64a54afc883d020c74fcf046ecf49f2e1d27eeedcee09e8545d91b85809ea`.
The independent CPU run is recorded [below](#m03-colab-validation).

The local Release run used these commands with the LLVM-MinGW toolchain
on the search path and the Ninja generator selected.

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DSTEGANO_ENABLE_CUDA=OFF -DBUILD_TESTING=ON -DCMAKE_EXE_LINKER_FLAGS=-static
cmake --build build/cpu --config Release --parallel 5
ctest --test-dir build/cpu -C Release --output-on-failure --no-tests=error --output-junit report.xml
```

| Additional check | Configuration and outcome |
| --- | --- |
| Debug, `build/m03-debug` | Static linking and `-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror`. All 12 tests passed. |
| Debug, `build/m03-sanitize` | Default linking and `-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer`. All 12 tests passed. |
| Release, `build/m03-no-tests` | Default linking, strict warnings as above and `BUILD_TESTING=OFF`. Build and CLI `--help` succeeded. |
| Independent arithmetic check | A separate Python calculation reproduced the sampled pixels on 36 deterministic synthetic covers. Verification matched counts, statuses, BER, MSE and PSNR for each original trial and a variant with seven altered pixels, 72 comparisons in total. |

These are correctness checks. No CUDA processing or performance measurements
were part of M03.

### M03 Colab validation

On 15 December 2026 the owner independently ran the M03 source snapshot
identified above on Google Colab. The 21:15:10 UTC run used Ubuntu 24.04.5
LTS, two logical Intel Xeon CPUs at 2.20 GHz, GCC 13.3.0 and CMake/CTest
3.31.10. The metadata identifies a CPU Release build from a working-tree
snapshot. The Git base alone cannot identify the tested sources.

The archive `20261215T211510Z_dcf64a54afc8_6bo258ht.zip` contained all
16 expected files. Its diagnostic ZIP SHA-256 is
`9f66bf3f110104c5efd4720e9f4637b095beae9dd0f6ed326458dab4a39756f2`.
The build path, CTest log and JUnit report agreed. All 12 tests ran and
passed. The two analysis reports matched the M02 reference cases.
The repeated trial manifests were byte-identical. The archived trial
matched the expected raster and ID, with zero bit errors, three changed
pixels, maximum change 1, MSE 0.5 and PSNR ≈ 51.1411035653 dB.
The clean control reported zero changes, inapplicable BER and infinite
PSNR. This run establishes the serial reference for M04. It provides
no GPU equivalence or performance evidence.

## M04 single-device CUDA

The [project specification](../specifications/SteganoCUDA_Project_Specification.pdf)
§5 defines the V2 global atomic baseline. The [launch contract](execution_configuration.md#m04-launch-contract)
sets the work domain and ownership rules. The four [CUDA kernels](../../src/compute/cuda/kernels/naive.cuh)
share the [cursor](../../include/stegano/execution/traversal.hpp) exercised
by the host coverage tests. Each traversal partitions one logical domain
by coordinate residues. There are no inter-thread barriers or shared
partial aggregates. Each block can execute independently.

| Kernel | Preserved method | Device storage during the operation |
| --- | --- | --- |
| `histogram` | All N original samples, direct global 64-bit increments at the intensity index | Input plus 256 counters and 12 RS counters for the combined analysis |
| `rs` | [M02 signed transformations](rs_method.md) for all complete groups. Use the original row stride. One increment in each of four triples per group. | Shared input allocation with histogram, no extra raster. Skip an empty domain. |
| `fixture` | The [host sequence](../../src/compute/cpu/fixture.cpp) records a reference bit or the unselected marker 2 per pixel. The device independently applies the decision to the original sample. | Original, decision vector and output, 3N bytes |
| `fidelity` | Replay identical decisions. Atomically accumulate bit errors, unexpected pixels, changed pixels, squared error and maximum absolute difference. Keep the M03 bound for arbitrary observed inputs. | Original, decision vector, observed raster and one fixed-size counter structure |

For N pixels and R groups, analysis visits N + R work items. Controlled
generation and verification each take a linear host preparation pass and
N device work items. Each launch also schedules every requested thread,
including any that immediately exit. Global atomics can serialize on a
concentrated distribution. There are no performance claims for M04.

The [naive pipeline](../../src/compute/cuda/naive_pipeline.cuh) validates both
analysis plans before dispatch. It checks the current memory budget and
actual allocations separately. The [pixel and RS operations](../../src/compute/cuda/kernels/pixel_ops.cuh)
are shared with the optimized kernels. The application compares each completed
candidate with a fresh CPU reference through the [exact comparator](../../src/statistics/result_comparator.cpp).
The shared host interpreter runs only after agreement. Both services
include serial validation overhead. The optional execution JSON records
the first-order launch quantities and [occupancy estimates](execution_configuration.md#warps-and-occupancy).
No profiler observations are synthesized.

### M04 local validation

Source base `ed8dd494a53236a9e7e870e935b30540a68672da` is M03. The
uncommitted M04 source ZIP has SHA-256
`cf5b238b9d984be634c475c7b914572ff3605cd1e82eff163fbb4ddfcb668862`.

| Evidence | Outcome |
| --- | --- |
| Windows C++17, Clang 23.1.7, CMake 3.31.6, Ninja | All 15 CPU tests passed in Release, strict Debug and Debug with AddressSanitizer and UndefinedBehaviorSanitizer. Release with testing disabled built and displayed help. |
| [Launch tests](../../tests/unit/launch.cpp) | Host checks for scope, limits, overflow, partial warps and exact ownership across widths 1–41 and four heights. Supplied limits are test inputs only. |
| [Matrix tests](../../tests/unit/matrix.cpp) and [CLI tests](../../tests/integration/execution_cli.cmake) | All six distributions, seeded vectors, M03 decision mapping, comparison failures, report identity, invalid inputs and file protection passed. |
| Independent CPU calculations | 60 synthetic cases matched independently generated P5 rasters, fingerprints and analysis results. All 36 intact and 36 deliberately altered M03 trials matched the reference calculations. |
| Offline NVIDIA NVRTC 13.0.88 | All four kernels compiled for sm_75, sm_80, sm_90 and sm_120. These targets are compilation checks only. |
| Linux x86-64 cross-build from Windows | Clang compiled all 32 C++ and CUDA translation units with NVIDIA 13.0.88 headers and sm_75 device code. LLD linked the CUDA-enabled CLI and both hardware test binaries against the Linux runtime. |
| Notebook checks on Windows | The source notebook and prepared notebook ran locally in CPU mode with simulated upload, Git Bash and temporary local paths. The prepared notebook rejected the wrong archive and identified incomplete evidence. |

The Windows machine lacked the MSVC host compiler required by NVCC and
an accessible NVIDIA GPU. The Linux executables were cross-linked only.

### M04 Colab validation

On 17 December 2026 the owner independently built and tested the
[M04 source snapshot](#m04-local-validation) in a Google Colab GPU runtime.
All 62 source entries matched the working tree at review. The SHA-256
identifies the tested source separately from the M03 base commit.

| Evidence | Verified result |
| --- | --- |
| Run | `20261217T101204Z_cf5b238b9d98_9c6ac7gi`, started at 10:12:04 UTC |
| Diagnostics ZIP SHA-256 | `6538c66933274d411bbc1fcb450754ab94f2e5f5540f14bfd190344a01058869` |
| Export | All 33 expected entries passed CRC checks. The build and test paths, metadata, agreement record and export refer to the same run. The export reports `complete=true`, `missing=[]` and `gpu_validation=passed`. |
| Release builds | Ubuntu 24.04.5 LTS, GCC 13.3.0, CMake/CTest 3.31.10, NVCC 13.0.88, CUDA architecture selection `native` |
| Hardware | One Tesla T4, compute capability 7.5, 40 SMs, warp size 32, driver 580.82.07, 15,360 MiB reported by `nvidia-smi` |
| CTest and JUnit | All 15 CPU tests, `build.cuda` and [`cuda.agreement`](../../tests/integration/backend_agreement.cpp) ran and passed. No skips or failures. |

The five archived CPU/GPU report pairs agreed exactly after excluding
the backend label. The review also reproduced the uniform raster, histogram,
pair score, chi-square results and four RS tallies independently.

- **Uniform matrix.** Seed 42 produced raster ID `62e8707619e0b4f2` at
  37 × 11. With an 8 × 4 block, automatic grids were 5 × 3 for 407 pixels
  and 2 × 3 for 99 complete RS groups. Eleven row-end pixels were excluded
  from RS. The [RS equation](rs_method.md) reduced to −8x + 4 = 0. Its
  root x = 1/2 makes the rate undefined. Both backends correctly reported
  `singular_denominator` and a null rate.
- **Bundled images.** The manual launch on `analysis.pgm` used three blocks
  of 33 threads each and reproduced the [M02 values](#acceptance-evidence).
  The hybrid grid on `tiny.pgm` covered all six samples. RS recorded
  `no_work` and preserved the `insufficient_groups` result.
- **Controlled trial.** Four warps per block generated the M03 fixture.
  The notebook checked the bytes against the CPU output. Both manifests
  identify experiment `2637aeaf7265bf9e`. A single three-thread block
  verified six pixels with zero bit errors, three changes, MSE 0.5 and
  PSNR ≈ 51.1411035653 dB. The CPU clean control had zero changes.

This run establishes single-device agreement for the exercised cases.
Compute Sanitizer was optional and was not requested. The 50% occupancy
reported for the uniform matrix is theoretical. Achieved occupancy,
speedup and multi-GPU scaling remain unmeasured. See the
[Colab reproduction steps](colab_workflow.md#validate-m04-on-colab).

## M05 optimized CUDA

The [optimized kernels](../../src/compute/cuda/kernels/optimized.cuh) implement
FR06 for the same UC-01–03 inputs and M02/M03 definitions. No statistical
estimator or decision threshold changes. The two CUDA variants return
completed host results, and each service checks raw agreement against
the serial CPU before publishing. The [launch and workspace contract](execution_configuration.md#m05-optimized-execution)
defines the tunable choices, coverage and memory formulas.

| Mechanism | Scientific or technical basis | Correctness condition |
| --- | --- | --- |
| Replicated shared histogram and dense merge | [P11](source_inventory.md) pp. 3–4, P13 pp. 4–5, T04 two-stage histogram | Each input increments one replica. All threads reach both initialization and completion barriers. One owner per bin per block sums replicas. A dense row includes explicit zeros. |
| Warp aggregation | P13 p. 2 and [CUDA warp match functions](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#warp-match-functions) | One participating lane per equal key issues an atomic weighted by group size. The key includes the logical subgroup. The ballot implementation on older compilation targets uses the same keys. |
| Shared tree and shuffle | P14 pp. 2–4, T03 slides 3, 14 and 31, [CUDA shuffle functions](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#warp-shuffle-functions) | A thread without work contributes zero and still participates. The shared tree keeps the middle item on odd rounds and synchronizes every round. A lane lacking a live partner reads itself and discards that read. |
| Group analysis | [RS specification](rs_method.md) and M04 V2 | Tiles count groups horizontally. Each row begins at its original stride. The 12 sums use signed transformations without clamping. Zero groups retain the original inconclusive status. |
| Controlled trials | [M03 experiment](#m03-controlled-experiments) | Generate one decision stream before splitting into rows. Fidelity combines four exact sums and the maximum absolute difference. Changing stream count cannot change the manifest. |

All histogram, RS and fidelity partials use unsigned 64-bit counters.
Each partial sum covers a subset of a disjoint domain, so no sum exceeds
the corresponding complete nonnegative total. Squared errors are bounded
by 65,025 times the image size, checked before dispatch. One partial
histogram row per block has a single writer per bin. The merge reads
those rows in the same stream after the first kernel completes.

### M05 local validation

The tested M05 working-tree snapshot is based on M04 commit
`8f900cf41cfcb15580746b54c866146c1d72e840`. Its source ZIP SHA-256 is
`a585d141af5d1b1dfe60994557f76dac7b0a732ee95375b51281b1552de1b19c`. The [M04 Colab run](#m04-colab-validation) remains
the hardware record for the previous source.

| Check | Local evidence |
| --- | --- |
| Windows Clang 23.1.7, CMake 3.31.6, Ninja | All 16 CPU tests passed in Release, strict Debug and AddressSanitizer plus UndefinedBehaviorSanitizer. Release with testing disabled built and displayed help. |
| [Host optimization tests](../../tests/unit/optimization.cpp) | Tile and stripe ownership, 1–32 active lanes, logical subgroups, shared trees for 1–1,024 threads, band coverage, occupancy arguments, opt-in and rejected sizes. Supplied limits are test inputs. |
| Offline NVRTC 13.0.88 | NVIDIA device binaries compiled for sm_75, sm_80, sm_90 and sm_120. |
| Linux cross-build | Clang compiled 35 translation units with CUDA 13.0.88, targeting sm_75. LLD linked the CLI and all three CUDA test executables. The binaries were inspected without execution. |
| Notebook | Both notebooks passed format and syntax checks. The prepared notebook ran locally in CPU mode with a simulated upload, Git Bash and temporary paths. A wrong digest and incomplete exports were detected. |
| Regression and manual commands | The M05 CPU executable reproduced the saved M04 Colab results for both PGM files, the seeded matrix, trial, manifests, clean control and fidelity. The manual CPU instructions passed in a fresh build. The manual GPU cell passed syntax checks. Eight optimized CLI forms parsed before CPU-only rejection. |

The local Windows toolchain lacks the MSVC host compiler required by
NVCC and an accessible NVIDIA GPU. The following run supplied the hardware evidence.

### M05 Colab validation

On 17 December 2026, [Colab](colab_workflow.md#validate-m05-on-colab) run
`20261217T114435Z_a585d141af5d_bq1v2yxq` used the [source ZIP](#m05-local-validation)
above. All 68 files matched the workspace before the section 11c parser fix.
The original diagnostics ZIP has SHA-256
`f6dc18cd1efd31dac839ceed23dcdbc61b967efc6989aee14e9cb73151b42d07`.
All 45 entries passed CRC checks. The build paths, JUnit reports, agreement
record and export refer to the same run. The export listed no missing files.

Both Release builds used Ubuntu 24.04.5 LTS, GCC 13.3.0 and CMake/CTest
3.31.10. The CUDA build used NVCC 13.0.88 with native architecture selection
on one Tesla T4 (compute capability 7.5, 15,360 MiB, driver 580.82.07).

| Check | Result |
| --- | --- |
| CTest | 16/16 CPU and 3/3 CUDA passed without skips. The CUDA suite ran discovery, naive agreement and [optimized agreement](../../tests/integration/optimized.cpp). |
| Three backends | All ten GPU execution records passed the serial comparison. The five sets of reports matched exactly after excluding the backend name. |
| Seeded matrix | The 37 × 11 uniform matrix with seed 42 yielded 407 pixels, 99 RS groups and 11 excluded pixels. The RS root of 0.5 gave `singular_denominator` and a null rate. Independent recalculation reproduced the histogram, pair scores, chi-square and RS results for this matrix and both PGM files. |
| Launch controls | The 8 × 4 block used a 3 × 3 histogram grid, 4,112 shared bytes per block, 18,432 bytes of partials, a 256-bin merge and a 1 × 3 RS grid. Both backends honored the manual 3 × 33 launch on the reference PGM and skipped RS on the tiny image. |
| Trial and fidelity | The optimized run used two streams with asynchronous pinned transfers. The seed-42 trial reproduced experiment `2637aeaf7265bf9e`, BER 0, MSE 0.5 and PSNR 51.1411035653 dB. The CPU clean control had zero distortion. |

Section 11c profiled a **separate default single-stream launch** on the
same matrix. The original notebook expected bare function names. It saved
`unavailable` in `occupancy.json` because both CSV names included argument
lists. The raw `sm__warps_active.avg.pct_of_peak_sustained_active` column
in `ncu.log` contains both measurements in percent.

| Kernel | Threads per block | Grid blocks | Resource ceiling | Achieved occupancy |
| --- | ---: | ---: | ---: | ---: |
| `shared_histogram` | 256 | 2 | 100% | 24.89% |
| `rs` | 256 | 1 | 100% | 23.05% |

The temporary profiler execution record was absent from the export.
The ceiling uses the [launch calculation](../../src/execution/launch.cpp)
with the logged minimum of the block, register, shared-memory and warp
limits. Both launches allow four resident blocks per SM, each with eight
warps, out of 32 possible warps. The grids contained only two blocks and
one block respectively. These measurements apply only to those launches.

The corrected notebook parser passed local replay against the archived CSV.
The original ZIP remains unchanged. Compute Sanitizer was disabled.
That run did not measure copy/compute overlap, speedup or multi-GPU scaling.

### M05 work mapping refactor

The [walkthrough](execution_configuration.md#dai-pixel-ai-thread) follows the
shared mapping from the host planner to the device callback. The
[coverage test](../../tests/unit/optimization.cpp) checks the 570 × 428 example
on the host, including the incomplete right edge of each RS row.

Local regression checks used commit `e929de702505eb99fb08e40d850b01b8226c6fbe`
as the baseline. All 16 CPU tests passed in Release, strict Debug and
Debug with AddressSanitizer and UndefinedBehaviorSanitizer. Before and after
the refactor, 48 CLI invocations gave identical output, diagnostics and
exit codes. A separate host comparison found identical plans or rejection
messages for 23,520 combinations of kernel, dimensions and launch options.
NVRTC 13.0.88 produced byte-identical kernel binaries for sm_75, sm_80,
sm_90 and sm_120. The Linux CUDA CLI and three test programs linked for
sm_75. The [Performance run](#performance-colab-validation) subsequently
exercised the shared mapping on a Tesla T4.

### Single-input speedup and work distribution

The [paired runner](../../src/application/benchmark_runner.hpp) implements the
single-input part of FR08 for analysis, generation and verification. The
[timing protocol](experiments.md#current-single-input-measurements) defines
the scope. The [performance calculations](../../src/execution/performance.cpp)
derive speedup from host medians and per-kernel work fractions from the
mapping. [Host tests](../../tests/unit/performance.cpp) cover timing arithmetic,
slowdowns and failed comparisons. The [coverage test](../../tests/unit/optimization.cpp)
enumerates the actual index visits to check both assignment counts.
The updated [CUDA test](../../tests/integration/optimized.cpp) requires paired
measurements on both single-device backends.

All 17 CPU tests passed locally in Release and strict Debug with AddressSanitizer
and UndefinedBehaviorSanitizer. The Linux CUDA CLI and three test programs
cross-compiled and linked for sm_75. These checks do not measure T4 speedup.

### Performance Colab validation

On 17 December 2026, run `20261217T175154Z_141a34d7b418_vy03pk8m`
tested the Performance working-tree snapshot on one Tesla T4 (compute
capability 7.5, 15,360 MiB, driver 580.82.07). Both Release builds used
Ubuntu 24.04.5 LTS, GCC 13.3.0 and CMake/CTest 3.31.10. The CUDA build
used NVCC 13.0.88 and native architecture selection.

| Archive | SHA-256 |
| --- | --- |
| Source snapshot | `141a34d7b418b7521c695aa6c788bac433689282e35243aa79090bdac54d2d54` |
| Colab diagnostics | `434bed0ffe53ede7f8521f8e1474fd59db1a5c651f6d1390fbf0c2766ab9c9f2` |

All 44 diagnostics entries passed CRC checks. The build logs, test reports,
`metadata.json`, `m05-agreement.json` and `export.json` identify one run.
The export was complete. **17/17 CPU and 3/3 CUDA tests passed without
skips.** The matrix, two PGM analyses, generated trial and fidelity reports
matched across all three backends after excluding the backend name.
Recomputing the medians, interquartile ranges, speedups and thread assignment
fractions from the exported samples and launch plans reproduced the reports.
An independent Windows Release build from the same source ZIP passed all
17 CPU tests in a fresh directory.

The uniform 37 × 11 matrix (seed 42) contains 407 pixels and 99 complete RS
groups. Each CUDA invocation paired its own CPU reference with one warmup
and ten measured repetitions. Times below are [host wall times](experiments.md#current-single-input-measurements)
in microseconds, converted from milliseconds in `matrix-gpu-execution.json`
and `matrix-optimized-execution.json`.

| CUDA backend | CPU median (µs) | CPU IQR (µs) | CUDA median (µs) | CUDA IQR (µs) | CPU median / CUDA median |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cuda-naive` | 9.6975 | 1.8340 | 344.632 | 23.33475 | 0.02814× |
| `cuda-optimized` | 6.0105 | 0.7955 | 225.459 | 52.969 | 0.02666× |

Both CUDA paths took longer than their paired CPU references. The optimized
CUDA median was 34.58% lower than the naive CUDA median, while its paired
CPU median also fell. The naive launch used default 256-thread blocks.
The optimized launch used 8 × 4 blocks, two elements per thread, partial
histograms with a merge and shuffle reduction. Several settings changed
together. This small correctness case cannot isolate the effect of any
one optimization or establish performance at larger resolutions.

Compute Sanitizer and Nsight Compute were disabled. Achieved occupancy was
unmeasured. The single GPU leaves `parallel_efficiency` null with status
`single_gpu`. See the subsequent [M07 benchmarks](#m07-benchmark-validation) for sweeps.

## M07B validation

The [comparison configuration](../../benchmarks/configs/comparison.json)
uses the native M07 analysis timer. [sweep.py](../../benchmarks/sweep.py)
rotates four fixed implementations over the same square inputs.
[comparison.py](../../benchmarks/comparison.py) checks raster identity,
analysis output and physical GPU identity before computing ratios.
[curves.py](../../benchmarks/curves.py) keeps gaps in the observed series.
The [integration test](../../tests/integration/benchmark_comparison.py)
covers invalid input grids, device and raster changes, ties, multiple
crossings, a time below timer resolution and truncated exports.

On 20 December 2026 both Windows Release and Debug builds passed all
23 CPU tests. Debug used AddressSanitizer and UndefinedBehaviorSanitizer.
For the [notebook](colab_workflow.md#validate-m07b-on-colab) check, local
Windows CMake and CTest commands replaced the Linux wrappers and local
files replaced the upload and download dialogs. The source archive built
from scratch with Clang 23.1.7 in Release mode. The CPU export for run
`b2c1000b4e2a4fa891c42a8f5767ce19` contained 36 passed CPU cases,
36 unavailable CUDA cases, 1080 measured CPU samples and four SVGs.
Recomputing the medians, quartiles, IQRs and threaded-to-serial comparisons
from the CSV samples confirmed both CPU curves.

| Archive | SHA-256 |
| --- | --- |
| M07B source | `efaa0e075036af64037a0da240a6da8c0bb62c6c2ac51e83dd458dd9ca794ad8` |
| Local CPU comparison files | `11b72bdb3d2c36986eb384bc39c1e4589e1654b16425d57f7e7db4ba346bbea9` |

| Distribution | Paired serial / two workers at 512² | At 1024² | Observed gain interval |
| --- | ---: | ---: | --- |
| Uniform | 0.837× | 1.215× | 512² to 1024² |
| Skewed | 0.930× | 1.547× | 512² to 1024² |

For example, the uniform 512² case measured 1.438 ms for its paired serial
reference and 1.717 ms for the two-worker target. The separate serial case
measured 2.027 ms. This variation explains why the standalone timing curves
can intersect at different sizes from the paired speedup curves. Check the
paired ratios for crossover claims. This run covers one CPU environment.

### M07B Colab validation

On 20 December 2026, Colab run `20261220T162903Z_efaa0e075036_jvy1k9gt`
used the M07B source snapshot above. The VM reported one Xeon core with two
logical CPUs and one Tesla T4 with 40 SMs. Both Release builds used GCC 13.3.0
on Ubuntu 24.04.5. The CUDA build used NVCC 13.0.88 and driver 580.82.07.

| Artifact | SHA-256 |
| --- | --- |
| Colab diagnostics | `d4c8e326033770f857c2432d6e92fd24ac78b4928f00a60dbf35481ad8272a43` |
| [Comparison configuration](../../benchmarks/configs/comparison.json) in the source archive | `4322b89d303fb5c9eccacb2d10adbfccc19ad9d3b9c96e671ab06ca5c99bd00d` |
| CUDA executable recorded by the benchmark | `264a599a9f6f6c2b685f338a842d6fdb503cacdfc352d8d485ad15406bea7f3f` |

All 23 CPU tests and four single-GPU tests passed. Only `cuda.multi_gpu`
was skipped. The [section 12b](colab_workflow.md#validate-m07b-on-colab)
export in `m07b-comparison-bb99f4a3` identifies benchmark run
`49bb3d8f3d41450782498007de91b9e2`. All 72 cases passed with no omissions.
For each of 18 inputs, all four backends reported the same raster ID and
identical analysis results after excluding the backend name. The local CPU
archive reproduced the raster IDs and both CPU results within 1e-12.

Each case used three warm-ups and 30 measured repetitions. Recomputing the
quartiles, medians, IQRs and ratios from 2,160 samples reproduced all 18
comparison rows and 12 crossover summaries. All 12 SVGs matched regeneration.
The [study protocol](experiments.md#m07b-crossover-study) compares medians
for in-memory analysis including CUDA allocation and transfers. Each CUDA
speedup uses its own paired serial reference. The CPU column below belongs
to the optimized case. The last column divides the two CUDA wall medians.

| Input | Side (px) | Paired CPU (ms) | Naive (ms) | Optimized (ms) | CPU / optimized | Naive / optimized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 128 | 0.1136 | 0.2271 | 0.2160 | 0.526× | 1.051× |
| Uniform | 256 | 0.5959 | 0.4573 | 0.3062 | 1.946× | 1.494× |
| Uniform | 8192 | 419.0560 | 70.5678 | 34.6729 | 12.086× | 2.035× |
| Skewed | 128 | 0.1603 | 0.2952 | 0.2713 | 0.591× | 1.088× |
| Skewed | 256 | 0.4268 | 0.3466 | 0.2667 | 1.600× | 1.299× |
| Skewed | 8192 | 454.1699 | 105.4714 | 51.8976 | 8.751× | 2.032× |

Both CUDA variants first beat their paired serial CPU at 256² and retained
the lead through 8192² on both distributions. Against two static CPU workers,
both first led at 128² on uniform inputs and 256² on skewed inputs.
These are sampled brackets for one VM and seed. The optimized wall median
beat naive in 17 of 18 cases. At 64² skewed the ratio was 0.983× and the
interquartile ranges overlapped.

At 8192², optimized kernels took 18.24 ms on uniform and 36.00 ms on
skewed inputs. Host-to-device transfers took 15.99 and 14.89 ms respectively.
The kernel-only gains of 3.00× and 2.50× fell to about 2.03× for the full
analysis. Phase medians need not sum to the wall median.

The 16.48× peak at 2048² uniform is sensitive to the CPU reference.
The paired serial median was 37.98 ms while the separate serial case took
25.85 ms. Using the latter gives 11.21× for the same 2.305 ms GPU time.
Both references give the same GPU crossover brackets. Repeat the study at
intermediate sides and across sessions before generalizing the threshold.

## M08A CPU validation

The [scheduler](../../src/execution/cpu_schedule.cpp) uses contiguous static
partitions or an atomic next-chunk index. The [threaded backend](../../src/compute/cpu/cpu_threaded_backend.cpp)
shares the per-group RS arithmetic with the serial backend and uses a separate
group traversal. The [batch executor](../../src/application/batch_executor.cpp)
assigns whole images and writes results by original ID.

Windows Release and Debug builds passed all 22 CPU tests. Debug enabled
AddressSanitizer and UndefinedBehaviorSanitizer. The CPU sweep in section 12
also passed locally for all 16 cases, including 160 measured repetitions.
The two M08A tests cover the following checks.

- [execution.cpu_threaded](../../tests/unit/cpu_threaded.cpp) checks exact
  coverage with atomic visit counters, clipped chunks, empty domains,
  worker exceptions, serial agreement, mixed-size batches and known scaling ratios.
- [cli.cpu_threaded](../../tests/integration/cpu_threaded.py) checks public CLI
  settings, input errors, stable order, all four benchmark operations,
  deduplication and speedup and efficiency recomputed from CSV samples.

### M08A Colab validation

The [Colab run](colab_workflow.md#validate-m08a-on-colab)
`20261220T154733Z_2be65b9dfc03_mbg9sg6j` on 20 December 2026 used GCC 13.3.0
in Release mode. The virtual machine reported two logical CPUs on one core.
The driver detected a Tesla T4. With `MODE = "cpu"` the build had CUDA disabled.
Historical GPU measurements below apply to their original snapshots.

| Archive | SHA-256 |
| --- | --- |
| M08A source | `2be65b9dfc03060b8537c96e9b35151e93a9ac549f14a43201c191d25cdaed92` |
| Colab diagnostics | `387886bb67b4929eee5d9273db571381809e22a4e1d72d22a5c47bbf645763ad` |

All 22 CPU tests passed without skips. The [CPU sweep](../../benchmarks/configs/cpu-threaded.json)
in `m08a-cpu-threaded-f0cb0b8f` covered 16 cases with one warm-up and ten
measured repetitions each. The 160 CSV samples reproduced the JSON medians,
quartiles, IQRs, speedups and efficiencies. Each batch sample assigned IDs
0–6 exactly once. A local serial replay matched all eight single-image
analyses and all 56 batch analyses and raster IDs.

The table shows the two-worker cases. The single image was 1025 × 513.
Each batch contained seven 257 × 129 images. Chunk sizes count pixels for
the histogram, complete four-pixel groups for RS and whole images for batches.
The image timings cover in-memory analysis and the batch timings cover the pipeline.

| Workload | Schedule | Chunk | Median ms | IQR ms | Serial / target | S(2) | E(2) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| image | static | 256 | 3.093 | 0.092 | 1.170 | 1.287 | 64.33% |
| image | static | 4096 | 3.210 | 0.289 | 1.088 | 1.204 | 60.18% |
| image | dynamic | 256 | 3.184 | 0.174 | 1.081 | 1.238 | 61.89% |
| image | dynamic | 4096 | 2.937 | 0.264 | 1.216 | 1.258 | 62.88% |
| batch | static | 1 | 5.378 | 0.449 | 0.997 | 1.001 | 50.03% |
| batch | static | 3 | 5.590 | 0.463 | 0.968 | 0.976 | 48.80% |
| batch | dynamic | 1 | 5.482 | 0.193 | 0.970 | 0.983 | 49.15% |
| batch | dynamic | 3 | 5.493 | 0.296 | 0.992 | 0.999 | 49.95% |

For `image.8.1`, the serial median was 3.572 ms and the matched one-worker
median was 3.694 ms. Only the latter enters S(2) and E(2) in the
[CPU study](experiments.md#m08a-cpu-study). Serial batch medians ranged
from 3.417 to 5.449 ms across cases on the same input. Use the paired
baseline in each row and repeat the study before ranking schedules.

## M08B validation

The [tile planner](../../include/stegano/execution/traversal.hpp) defines
row-major IDs for two domains, pixels and complete horizontal groups of
four. A [block](../../src/compute/cuda/kernels/scheduled.cuh) can take its
range from a fixed partition or from a device queue. Both paths reuse
the [M05 histogram and RS operations](../../src/compute/cuda/kernels/optimized.cuh).
The CPU performs the same statistical interpretation for all four policies.

```mermaid
sequenceDiagram
    participant A as AnalysisService
    participant G as CUDA backend
    participant B as Thread block
    participant Q as Device queue
    loop Warm-ups and paired samples
        A->>G: Analyze the same raster
        G->>G: Clear both counters
        loop Histogram and nonempty RS
            G->>B: Launch with separate work domain
            alt Dynamic
                loop Until the claim is empty
                    B->>Q: Thread 0 requests a ticket
                    Q-->>B: Consecutive tile IDs
                    B->>B: Share ticket and process clipped tiles
                end
            else Fixed assignment
                B->>B: Derive tile IDs from block ID
            end
            B-->>G: Accumulate integer counts
        end
        G-->>A: Return counts
        A->>A: Stop clock and compare with serial CPU
    end
    A->>G: Compare with naive CUDA on the same device
    opt Assignment tracing enabled
        G->>B: Separate instrumented launches
        B-->>G: Owners, claim attempts and counts
        G->>G: Check coverage and numerical agreement
        G->>B: Time separate scheduling controls
    end
```

The [pipeline](../../src/compute/cuda/tile_pipeline.cuh) resets each queue
on every call. An atomic owner check detects duplicate visits. The
[host verifier](../../src/execution/tile_schedule.cpp) checks coverage,
chunk boundaries, ownership and the termination count.
[scheduling.py](../../benchmarks/scheduling.py) independently reconstructs
clipped loads, matches rasters, results and GPU UUID, and pairs medians
within a fixed workload. See [RQ6](experiments.md#m08b-scheduling-study).

On 20 December 2026 Windows Release and Debug each passed 25 CPU tests.
Debug enabled AddressSanitizer and UndefinedBehaviorSanitizer.
[`execution.tile_schedule`](../../tests/unit/tile_schedule.cpp) covers
clipped tiles, empty RS, oversized chunks and idle workers.
[`cli.scheduling`](../../tests/integration/benchmark_scheduling.py) covers
incorrect owners, invalid records, missing baselines and exports.
The CPU-only CLI classified all 36 GPU cases as unavailable.
Clang compiled and linked the Linux CLI and
[`cuda.tile_schedule`](../../tests/integration/tile_cuda.cpp) for sm_75.

The prepared [notebook](colab_workflow.md#validate-m08b-on-colab) and
source ZIP were exercised locally in CPU mode with Windows CMake/CTest
substituted for the Linux scripts. Section 13 produced a complete CPU
archive, reported scheduling as unavailable and rejected stale results
after a configuration reset. A separate export test with artificial
records checked the 36-case layout, all 18 SVGs and rejection of an
altered CSV. The following hardware run provides the measured results.

| Artifact | SHA-256 |
| --- | --- |
| M08B source | `fa69c9483c0802c2c95e2175f381e4b80a12b4d49697a3ac34d2227489b9d02f` |
| M08B validation notebook | `4be612d9901ba7330e0749ee5df63db3f6ebbc9a22658136e90927a26298d659` |

### M08B Colab validation

On 20 December 2026, run `20261220T205244Z_fa69c9483c08_bsup2vk6`
used the source snapshot above. Colab reported one Xeon core with two
logical CPUs and one Tesla T4 with 40 SMs. The Release builds used GCC
13.3.0 on Ubuntu 24.04.5, NVCC 13.0.88 and driver 580.82.07.
All 25 CPU and five single-GPU tests passed, including `cuda.tile_schedule`.
Only `cuda.multi_gpu` was skipped. The optional M07B sweep and Compute
Sanitizer were off. The Nsight trace covers the 37 × 11 regression input
in section 11c. It gives no occupancy measurement for the study below.

| Artifact | SHA-256 |
| --- | --- |
| Colab diagnostics | `4b00183acc2dafbf25ba44f8e9dfc0dee644463068815a3a63622a747d5a7a28` |
| [Scheduling configuration](../../benchmarks/configs/scheduling.json) in the source ZIP | `0442c1e9598782329474237df507da985bc27bc45ac5c027f854f58c65f1bb15` |
| CUDA executable as recorded by the benchmark | `fa459669b7d06568e6812a7331f93d152fda0a01504bd4adae564415cb97cff1` |

[Section 12c](colab_workflow.md#validate-m08b-on-colab) produced
`m08b-scheduling-3228c0f9`, benchmark ID `cc3262b7a1d446f294b9aaa7dbf57e49`.
All 36 plans passed the serial CPU and naive CUDA comparisons with no
omissions. Local CPU replay reproduced all three raster IDs and all 36
results, with exact integer counts and a tolerance of 1e-12 for floating
point values. Each raster has 2,104,323 pixels, 525,824 complete horizontal
RS groups and 1,027 trailing pixels outside the RS domain.

Recomputing the statistics from 1,080 paired samples reproduced the
quartiles, medians, IQRs, throughput and ratios. Reconstructing the 72
kernel assignments from tile owners verified coverage, clipped loads,
queue counts and balance for all 14,874 block records. There were 2,160
separate control samples. Regeneration matched all six CSVs and 18 SVGs
byte for byte.

#### Scheduling results

The [RQ6 protocol](experiments.md#m08b-scheduling-study) used three warm-ups
and 30 repetitions per case, 32 × 8 threads per block, one stream and reused
buffers. Each entry below is a median in-memory analysis time in ms,
including transfers and host interpretation. K counts tiles per dynamic
claim. The last column divides the faster of the two fixed 80-block medians
by the fastest dynamic median in the row, before rounding. This describes
the best observed tuning. The per-tile grid varies with the task count
and is excluded from that ratio.

| Layout | Tile | Per-tile | Contiguous | Cyclic | K = 1 | K = 4 | K = 16 | Best fixed / best dynamic |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant | 64 × 16 | 2.4290 | 2.2347 | 2.5158 | 2.3431 | 2.0258 | 2.1516 | 1.103× |
| Constant | 128 × 32 | 1.8685 | 2.0887 | 1.9188 | 1.9169 | 2.0890 | 3.4901 | 1.001× |
| Uniform | 64 × 16 | 0.7805 | 0.7371 | 0.7800 | 0.8224 | 0.8239 | 0.8434 | 0.896× |
| Uniform | 128 × 32 | 0.7434 | 0.7432 | 0.7990 | 0.7285 | 0.7798 | 0.9618 | 1.020× |
| Mixed | 64 × 16 | 0.9685 | 1.0540 | 0.9102 | 0.9778 | 1.4009 | 1.1076 | 0.931× |
| Mixed | 128 × 32 | 0.9264 | 1.1315 | 0.9781 | 0.9695 | 0.9971 | 1.7668 | 1.009× |

Across all 18 dynamic settings, five beat both fixed 80-block medians,
four beat one and nine beat neither. At 128 × 32 the best dynamic and
best fixed interquartile ranges overlapped on every layout. These are
descriptive results from one session, one size and seed 42 for both
random layouts. Repeat the sweep before treating small gaps as stable.

- **Coordination and granularity.** On the constant raster at 64 × 16,
  K = 4 took 2.0258 ms (Q1–Q3 1.9929–2.0473) against contiguous at
  2.2347 ms (2.1964–2.2673), a 9.35% time saving. The histogram median
  fell from 1.5685 to 1.3716 ms while RS rose from 0.0382 to 0.0415 ms.
  Increasing K from 1 to 4 to 16 reduced histogram queue attempts from
  2,225 to 617 to 215 and separate control medians from 27.66 to 11.14
  to 8.21 µs. K = 16 still took longer overall than K = 4. Controls
  estimate coordination cost and cannot be subtracted from wall time.
- **Idle blocks.** With 128 × 32 tiles and K = 16, 132 RS tiles produced
  nine useful claims and 80 final empty attempts. In all three traces
  71 of 80 RS blocks and 44 of 80 histogram blocks received no work.
  This setting took 29–82% longer than the fastest matched fixed policy.
  No dynamic RS kernel median beat both fixed RS medians. Each assignment
  trace describes one diagnostic launch outside the 30 timed launches.
- **Spatial distribution.** Uniform and mixed rasters have identical
  histograms. At 64 × 16 with cyclic assignment, both traces had 95.1%
  histogram load balance by pixel count. The mixed histogram kernel took
  0.2616 ms versus 0.0817 ms on uniform (a ratio of 3.20×). Equal pixel counts
  can mask different local update costs. Contention is a plausible
  explanation, but these counts alone cannot isolate it.

The paired CPU medians varied even for the same raster (12.69–20.70 ms
for uniform at 64 × 16). Rank GPU policies by matched wall times.
The speedup in `cases.csv` uses each case's serial CPU reference.
The ratios in `scheduling.csv` compare GPU policies at fixed resources.
Classical strong-scaling efficiency remains undefined in this experiment.

## M07 benchmark validation

[UC-05 and FR08](milestones.md#m07-benchmarking) reuse the ordinary workload
parser and device launch planner. `benchmarks/sweep.py` expands requests and
`src/cli/benchmark_point.cpp` prepares and measures one candidate. The
[driver](../../benchmarks/run.py) checks identities and computes medians, IQR,
throughput and ratios. [Exports](../../benchmarks/report.py) include CSV, JSON
and SVG. The [example configurations](../../benchmarks/README.md) are inputs.

- Local Release and strict Debug builds passed all 20 CPU tests.
  `cli.benchmark` covers the four operations, bounded expansion, aliases,
  intentional repeats, invalid requests, output protection, raw samples
  and an injected disagreement. Fixed numerical examples and synthetic
  device identities test formulas and eligibility only.
- Colab section 12 checks actual CUDA launches, a warp alias, optimized
  aggregation, packed batches, sample counts and timing arithmetic.

### M07 Colab validation

Run `20261218T162314Z_23f1a7fd4b5c_83jkajcs` on 18 December 2026 used
a Release build with GCC 13.3.0, CUDA 13.0.88 and one Tesla T4 (40 SMs).
The source was a working-tree snapshot. The following digests identify the two archives.

| Archive | SHA-256 |
| --- | --- |
| M07 source | `23f1a7fd4b5ceaab85eafe9e9b4357e8d6881d6aee173e0657f7045e76c99314` |
| Colab diagnostics | `47e68b42a6cb74091fb6b223e06d48907593f9e8d936b367280c36d7488b14a4` |

All 20 CPU tests and four CUDA tests passed. Only `cuda.multi_gpu` was
skipped. A local serial replay matched the seven GPU raster IDs and analyses
for seeds 42–48. The [smoke configuration](../../benchmarks/configs/smoke.json)
produced five measured cases in `m07-smoke-e953c8a8`. The sixth request,
`naive.2.1`, specified four warps of 32 threads, equivalent to the 128-thread
block in `naive.1.1`. The driver retained the alias without timing it twice.

Section 12 excluded one warm-up per case. Recomputing medians, quartiles
and speedups from all 50 measured samples confirmed the JSON and CSV results.
The four SVG plots separate single-image analysis from batch processing.
Each speedup divides the paired CPU median by the CUDA median for that case.
The standalone CPU rows have their own samples.

| Case | Timing scope | Paired CPU median (ms) | CUDA median (ms) | CUDA IQR (ms) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `naive.1.1` | `compute_wall` | 0.0060035 | 0.2201535 | 0.04673575 | 0.02727× |
| `partial.1.1` | `compute_wall` | 0.0055905 | 0.2029990 | 0.03834675 | 0.02754× |
| `packed.1.1` | `pipeline_wall` | 0.3642225 | 1.4007815 | 0.10609075 | 0.26001× |

Each image contained only 37 × 11 pixels. In `partial.1.1`, median allocation
time alone was 0.07498 ms. The packed benchmark grouped seven images into
transfers of 3, 3 and 1. Section 11d timed a single validation run with four
slots and inline CPU checks. Its wall time has a different scope.
Section 11c measured occupancy on a separate launch (24.89% for
`shared_histogram`, 23.03% for `rs`). The [extended scaling experiment](colab_workflow.md#validate-m07-on-colab)
was disabled and multi-GPU efficiency remains unmeasured.

## M06 batch validation

The [implementation](execution_configuration.md#m06-image-batches) keeps each
image intact and uses the M02 interpretation for all backends. M06 adds
static assignment and packed transfers. No statistical formula changed.

| Check | Local evidence on 18 December 2026 |
| --- | --- |
| Windows host | Clang 23.1.7 and CMake 3.31.6 passed 19/19 CPU tests in Release and strict Debug with AddressSanitizer and UndefinedBehaviorSanitizer. |
| [Scheduling](../../tests/unit/batch.cpp) | Synthetic inventory checks cover invalid identities, counts, quotas, per-device overrides and exact ownership for 1–80 jobs. Host threads test result order, capacity and isolated failure using CPU computation only. |
| [CLI](../../tests/integration/batch_cli.cmake) | Directory order, relative input list, corrupt and missing files, duplicate paths, seed stability, output protection, invalid requests and partial reports. |
| Linux cross-build | Clang compiled 44 C++ and CUDA units including device code for sm_75 with CUDA 13.0.88. LLD linked the CLI and hardware test executables. These Linux binaries were not executed locally. |
| [Physical checks](../../tests/integration/batch_cuda.cpp) | The Colab run below passed `cuda.batch` for serial CPU, naive CUDA, optimized CUDA and packed transfers. `cuda.multi_gpu` requires separate physical identities, compares both schedules with CPU and one GPU and checks an idle device. |

### M06 Colab validation

On 18 December 2026, [Colab](colab_workflow.md#validate-m06-on-colab) run
`20261218T110944Z_0ff1ecbe6822_2far_z7v` used Ubuntu 24.04.5 LTS, GCC 13.3.0,
CMake/CTest 3.31.10, NVCC 13.0.88 and a single Tesla T4 (compute capability
7.5, 15,360 MiB, driver 580.82.07). Both builds used Release mode.

| Archive | SHA-256 |
| --- | --- |
| M06 source snapshot | `0ff1ecbe6822fa4727131f97e6b3938029172dae03b40b614d9254a45aa6a493` |
| Complete Colab diagnostics | `c65ec877cfd6e29c9ee591d9c5014d22ad64e593f1669dbeb72a68de86a906b7` |

The first export for this run lacked the CPU build. After sections 08–13
were repeated, both build logs and both CTest logs identified the same run
directory. The complete archive above passed CRC checks for all 48 entries.
The source hash refers to a working-tree ZIP. The operator reran the original
build cells. The later automatic recovery in section 10 was tested locally.

The JUnit reports show **19 CPU passes, four CUDA passes and zero failures**.
Only `cuda.multi_gpu` was skipped. The runtime exposed one GPU. The CPU and
packed CUDA batches produced the same raster IDs and analysis values for
seven uniform 37 × 11 images with seeds 42–48. Device 0 completed image IDs
0–3 and then 4–6, reusing the buffer for the second transfer. Every ID
appears once. Repeating the CPU batch locally reproduced all integer results
and matched the floating-point values within 1e-12.

#### Timing and occupancy

The [batch wall time](experiments.md#m06-batch-timing) was 0.272690 ms on CPU
and 175.794785 ms with packed CUDA. Each was a single correctness run that
included worker setup and validation. CUDA kernel event intervals summed to
0.111552 ms across both transfers. These intervals do not account for the
entire wall time. The archive leaves multi-GPU speedup unmeasured and
`parallel_efficiency` null.

Section 11a timed the first matrix separately. Each CUDA invocation used one
warmup and ten repetitions with its own CPU reference. Recomputing medians,
interquartile ranges and speedups from the samples confirmed the reports.

| Backend | CPU median (µs) | CUDA median (µs) | CUDA IQR (µs) | CPU median / CUDA median |
| --- | ---: | ---: | ---: | ---: |
| `cuda-naive` | 6.2680 | 243.2835 | 49.25275 | 0.02576× |
| `cuda-optimized` | 6.0295 | 217.1180 | 66.04700 | 0.02777× |

Both CUDA medians exceeded the paired CPU medians on this 407-pixel input.
Section 11c profiled a **separate default launch** with 256 threads per
block. Nsight Compute reported 24.89% achieved occupancy for
`shared_histogram` (two blocks) and 22.86% for `rs` (one block), against
100% theoretical occupancy for each. The raw `ncu.log` confirms the metric
`sm__warps_active.avg.pct_of_peak_sustained_active`. The 8 × 4 configuration
in section 11a used partial histograms and a merge. Its achieved occupancy
remains unmeasured. Compute Sanitizer was not requested.

## M09 validation

The [M09 workflow](colab_workflow.md#validate-m09-on-colab) preserves the
algorithms and timing boundaries of the earlier milestones. The local
validation on 21 December 2026 used Windows, CMake 3.31.6, Clang 23.1.7,
Ninja, Python 3.13 and a Release CPU build.

- All 26 CPU tests passed. `cli.integration` checked default CLI results
  against file-driven cases, precedence, unsupported options, bounded
  expansion, a fresh replay directory and malformed records. Changing a
  single pixel at the original PGM path caused three mismatches and no plots.
- The standalone notebook restored 118 build inputs to a fresh directory.
  Windows CMake and CTest commands substituted for the Linux Bash wrappers.
  The local test used `DOWNLOAD = False`. Run `20261221T135802Z_cfef223d037b_sq0yt9op`
  checked the PGM with two CPU workers, two smoke campaigns with 20 samples
  each, 160 M08A samples and 80 samples from an additional run limited to
  four cases. The export listed 12 omitted cases in that last campaign.
  The comparison sweep was disabled in this run. GPU scheduling was unavailable.
- Section 13 retained incomplete diagnostics after a CSV was truncated
  and after a matrix reset invalidated downstream results.
- A second build from the exported `sources.zip` in an empty directory
  reproduced the four-case request with 80 fresh samples and 12 omissions.
  The verifier also rejected a modified copy of the metadata in the ZIP.
- The first extended notebook attempt reported an incomplete comparison.
  A separate CPU invocation of the unchanged `comparison.json` completed
  all 72 requests. Run `278b5a59f9104a99a4ff32e4c71048a8` recorded 36 CPU
  cases with 1,080 samples over 18 inputs up to 8192 × 8192. All 36 CUDA
  cases were unavailable. Both the section 12b checker and the M09 reader
  confirmed the saved results.
- The final Colab notebook completed the full CPU workflow locally in
  snapshot mode with the exported sources and the same Windows wrappers.
  Run `20261221T151957Z_cfef223d037b_3fep1lc4` passed all 26 tests and
  the section 13 archive check. It retained 1,280 samples including
  1,080 in section 12b. The verifier reported no missing files or omitted
  cases. Neither the live GitHub fetch nor the browser download was tested.
  These local runs exercise the workflow. Use dedicated hardware runs for
  performance claims.
- Clang and LLD cross-compiled and linked the Linux CLI, CUDA smoke test
  and four CUDA integration executables targeting `sm_75`. No NVIDIA device
  was available for local execution. The [Colab T4 run](#m09-colab-cuda-validation)
  supplies single-GPU evidence for this revision.

The source ZIP SHA-256 for the standalone test was
`cfef223d037bc4e7263fca8a5742cd50a50f728a96f235a4267f2abcac6241b8`.
The [standalone generator](../../scripts/make_standalone.py) and the notebook
use the same source selection and deterministic packing routine.

### Compatibility with earlier evidence

The earlier T4 run `20261221T092756Z_bf4d7295d7f8_b3uiv_r6` predates M09.
Its four configuration files were supplied separately after checking
their original SHA-256 values. The M09 reader checked 3,450 historical
samples across smoke, CPU scheduling, comparison and GPU scheduling.
Replaying the T4 smoke report with the current CPU build produced two
CPU cases and four unavailable CUDA requests. The [M09 hardware run](#m09-colab-cuda-validation)
used a separate build and measurement series.

### M09 Colab CPU validation

On 21 December 2026 the standalone notebook produced run
`20261221T152905Z_cfef223d037b_8i0xogzt` on Ubuntu 24.04.5, GCC 13.3.0
and CMake 3.31.10 in Release mode. The VM reported one Xeon core and
two logical CPUs. The diagnostic ZIP had SHA-256
`758effc96b6ce4291c8f4f13dc4dc64566a532e908bb8c125a3afdfb225a5f59`.
Its `sources.zip` matched the standalone source archive above byte for byte.

All 26 CPU tests passed without skips. All 19 recorded commands exited
successfully. The [archive verifier](../../scripts/evidence.py) found
no missing files or omitted cases. Recomputing the median, quartiles
and IQR from the samples confirmed all 156 timing series.

| Campaign | CPU cases passed | CUDA cases unavailable | CPU samples |
| --- | ---: | ---: | ---: |
| Smoke | 2 | 4 | 20 |
| Smoke replay | 2 | 4 | 20 |
| M08A CPU scheduling | 16 | 0 | 160 |
| M07B comparison | 36 | 36 | 1,080 |

The 1,280 samples include the replay. It used the same executable and
configuration under a new run ID. The analysis and the per-image batch
results matched the original run. Timings were measured again.

The serial and threaded analyses agreed on all 18 M07B inputs. With two
workers, static scheduling and chunks of 4,096, the first measured side
with a speedup above 1 was 512 pixels for both distributions.

| Input | 256 × 256 | 512 × 512 |
| --- | ---: | ---: |
| Uniform | 0.870× | 1.093× |
| Skewed | 0.932× | 1.135× |

Each ratio divides the paired serial median by the two-worker median
for the same raster (seed 42, three warmups, 30 measured repetitions).
The observed crossover lies between sampled sizes on this VM.
M08A measures strong scaling separately using the one-worker baseline.

With `MODE = "auto"`, the runtime reported both `nvcc` and `nvidia-smi`
as unavailable. The notebook selected `build_cuda = false`. The archive
supports CPU claims only. The following run used the same sources on a T4.

### M09 Colab CUDA validation

On 21 December 2026 the standalone notebook ran in `MODE = "cuda"` on
one Tesla T4 with 40 SMs. The VM reported one Xeon core and two logical
CPUs at 2.00 GHz. The Release build used Ubuntu 24.04.5, GCC 13.3.0,
CMake 3.31.10, NVCC 13.0.88 and driver 580.82.07.

| Record | Identifier |
| --- | --- |
| Colab run | `20261221T200752Z_cfef223d037b_uqv6v1j_` |
| Diagnostics ZIP SHA-256 | `46320ba5520f5d9e5c7cd63f3b3ca21e17743209acd5065fbc3ca25f65c4bbab` |
| Embedded sources SHA-256 | `cfef223d037bc4e7263fca8a5742cd50a50f728a96f235a4267f2abcac6241b8` |
| CUDA executable SHA-256 recorded by the runner | `9a5e2e7adbf08d5ec74f51b12aa85f1c9d237db82b5ff80fe7945c0a241dab6b` |

The [verifier](../../scripts/evidence.py) checked all 133 entries. The
embedded source ZIP matched the local build inputs byte for byte. All 34
commands succeeded. CTest passed 26 CPU and five CUDA tests, including
`cuda.tile_schedule`. Only `cuda.multi_gpu` was skipped. Both seven-image
batches passed. This run covers the standalone snapshot on one GPU.
Live GitHub checkout, physical multi-GPU scaling, the optional scaling
sweep and Compute Sanitizer were outside this run. The separate Nsight
profile covered only the 37 × 11 regression image.

| Campaign | Measured cases | Samples | Folder in the ZIP |
| --- | ---: | ---: | --- |
| Smoke | 5 | 50 | `m07-smoke-a5ce7586` |
| Smoke replay | 5 | 50 | `m09-replay-bdede51a` |
| CPU scheduling | 16 | 160 | `m08a-cpu-threaded-5c577642` |
| Four backends | 72 | 2,160 | `m07b-comparison-ade354e0` |
| GPU scheduling | 36 | 1,080 | `m08b-scheduling-f3cec599` |
| **Total** | **134** | **3,500** | **No omissions** |

The replay used the original configuration and binary under a new ID.
Plans, input IDs, analyses and ordered batch results matched. Each smoke
series identified `naive.2.1` as equivalent to `naive.1.1` and timed that
plan once. Local CPU checks reproduced 23 distinct single-image inputs
and the batch results, with exact integer counts and tolerance 1e-12
for floating point values. Recomputing 776 timing series and rebuilding
the reports reproduced all 20 CSVs and 46 SVGs byte for byte.

#### GPU crossover on this T4

The [M07B comparison](experiments.md#m07b-crossover-study) matched all
four backends on 18 input rasters. Both CUDA variants first beat their
paired serial CPU baselines at 256 × 256 and retained the lead at every
larger sampled size. The observed transition lies between 128 and 256
pixels per side. Each entry is a ratio of median in-memory analysis times
including transfers, after three warm-ups and 30 measured repetitions.

| Input | CUDA variant | 128² | 256² | 2048² | 8192² |
| --- | --- | ---: | ---: | ---: | ---: |
| Uniform | Naive | 0.499× | 1.650× | 4.239× | 5.924× |
| Uniform | Optimized | 0.473× | 1.980× | 21.587× | 12.223× |
| Skewed | Naive | 0.408× | 1.356× | 3.015× | 4.419× |
| Skewed | Optimized | 0.488× | 1.543× | 6.497× | 7.412× |

For uniform 2048² the paired CPU medians differed substantially between
the naive and optimized cases (25.656 and 40.342 ms). Compare GPU times
directly to isolate the observed difference between implementations.
The naive median was 6.053 ms and the optimized median was 1.869 ms,
giving 3.239×. Dividing the two CPU-relative speedups would mix baselines.

#### Dynamic scheduling on this T4

In the [M08B study](experiments.md#m08b-scheduling-study) five of the
18 dynamic configurations beat both fixed 80-block medians. Two beat
one and eleven beat neither. For the mixed 2049 × 1027 input with 64 × 16
tiles, claiming four tiles at a time took 0.9104 ms (Q1–Q3 0.8972–0.9255).
The faster fixed assignment was contiguous at 1.1380 ms (1.0563–1.1770).
That gives 1.250× or 20.0% less elapsed time. The separate one-block-per-tile
grid took 0.9238 ms. On uniform input with the same tile shape, the fastest
dynamic median was 0.7577 ms against 0.7217 ms for cyclic assignment.

The [20 December run](#m08b-colab-validation) favored cyclic assignment
over four-tile claims on the same mixed raster. The builds and sessions
differ, so keep these observations separate. A consistent limitation
across both runs was the 128 × 32 RS grid at 16 tiles per claim. Only
nine claims could succeed for 132 tiles. The separate diagnostic launches
left 71 of 80 blocks idle on each layout. Reconstructing the 72 assignments
confirmed 14,874 block records. The 2,160 control samples are separate
from the 3,500 benchmark samples.

## Boundaries for future implementation

- `ApplicationController` validates requests and delegates to `FixtureService`,
  `AnalysisService`, `BatchExecutor` or `BenchmarkRunner`. Only controlled
  evaluation uses covers and manifests. The analyzer accepts an image alone.
- `Image` is a host value type. `IComputeBackend` returns
  completed host results such as `RawAnalysis` with `Histogram256` and `RsCounts`.
  `StatisticsInterpreter` produces an `AnalysisResult` with validity information.
  Keep the same host interpretation across future backends.
- The `make_backend` factory selects `CpuSerialBackend`, `CpuThreadedBackend` or the conditional
  single-device `CudaBackend`. M04 uses private per-operation RAII buffers.
  M05 adds an optimized variant with optional reuse. M08A adds CPU threading.
- [M06](milestones.md#m06-multi-gpu-execution) assigns whole images to
  independent per-device workers and preserves input order.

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
M08A covers CPU threading and dynamic scheduling under FR09 and FR11.
[M08B](#m08b-validation) compares static and dynamic assignments
for histogram and RS on one GPU.
Keep the statistical definitions and serial reference fixed across policies.
Additional formats, local maps, DCT and intra-image multi-GPU decomposition
remain separate extensions under FR10 and FR12.
