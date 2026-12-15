# SteganoCUDA

A research project for the MSc in Computer Science at the University of Camerino,
**Parallel and Distributed Programming · Track 3 — Image Processing and Manipulation**.

The project will compare equivalent sequential CPU, naive CUDA, optimized CUDA
and multi-GPU implementations of classical image statistics. Research questions
include the cost of data transfers, histogram contention, reductions and batch
scaling. The CLI analyzes a single image without a cover image or
annotations. Statistical indicators alone cannot establish that an image
contains hidden information. Ground truth belongs only to controlled, reproducible
experiments. All application processing is classical, with no AI or ML.

**M03 · Controlled experiments.** The sequential CPU now generates reproducible
synthetic PGM fixtures and verifies saved samples against the matching cover
and manifest. [All 12 CPU tests passed locally](docs/algorithm_traceability.md#m03-local-validation)
in Release, Debug and a sanitizer build. The [independent Colab CPU run](docs/algorithm_traceability.md#m03-colab-validation)
also passed all 12 tests on 15 December 2026.

**M04 · Design only.** The [execution configuration architecture](docs/execution_configuration.md)
defines runtime launch settings, validation, workload mapping and reporting.
The [M04–M09 acceptance criteria](docs/milestones.md) describe the evidence
required at each stage. The current CUDA build checks device discovery only.
Image processing still uses the sequential CPU.

**M02 · Sequential CPU analysis.** The C++17 CLI validates, inspects, copies
and analyzes 8-bit grayscale PGM files. The CPU reference computes a histogram,
the pair score Q, a chi-square statistic and upper tail, and regular/singular
(RS) counts with an estimated rate when admissible. All eight CPU tests passed
locally and in an [independent Colab Release run](docs/algorithm_traceability.md#m02-colab-validation)
on 15 December 2026. Both fixtures matched their expected results.

**M01 independently validated on Google Colab.** Commit
`080724791a2fc42912910b2c51dca2faf7991597` passed 4/4 CPU tests and
5/5 tests in the CUDA-enabled build on one Tesla T4. Both CLIs ran.
See the [validation record](docs/algorithm_traceability.md#m01-validation)
for the environment and scope.

## Build and test

Use CMake 3.24 or newer with CTest, a C++17 compiler and a compatible build tool
such as Make, Ninja or Visual Studio. Run from the repository root. The tests
use two bundled PGM fixtures and require no external datasets or test framework.

### CPU only (default)

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DSTEGANO_ENABLE_CUDA=OFF
cmake --build build/cpu --config Release --parallel
ctest --test-dir build/cpu -C Release --output-on-failure --no-tests=error
```

This path works without a CUDA toolkit or GPU. Expect twelve passing tests.
Four cover the foundation, four cover analysis and four cover controlled trials.

### Generate and verify a controlled trial

Use the bundled 3 × 2 cover for a deterministic check. Choose fresh paths for
the sample, manifest and optional report. Their parent directories must exist.

```sh
./build/cpu/steganocuda generate --input tests/fixtures/tiny.pgm --output build/trial.pgm --manifest build/trial.json --rate 0.5 --seed 42 --backend cpu
./build/cpu/steganocuda verify --cover tests/fixtures/tiny.pgm --input build/trial.pgm --manifest build/trial.json
./build/cpu/steganocuda verify --cover tests/fixtures/tiny.pgm --input build/trial.pgm --manifest build/trial.json --output build/fidelity.json
```

In PowerShell with Ninja use `.\build\cpu\steganocuda.exe`. The example
selects three pixels. All three test bits should match after reloading the
PGM. Expect BER = 0, MSE = 0.5, PSNR ≈ 51.1411 dB, a changed fraction of
0.5 and a maximum absolute difference of 1.

- `generate` accepts a decimal rate from 0 to 1 bit per pixel with at most
  nine decimal places and an unsigned 32-bit decimal seed. It generates
  only synthetic test bits. The count is the floor of rate × pixel count.
  A positive rate that selects no pixels is rejected. Rate 0 produces a
  clean control. Use `--format json` to print the saved manifest.
- `verify` reads the saved files and checks reference identity, recovery and
  distortion. The default report is text on stdout or JSON with `--output`.
  Override with `--format text` or `--format json`. A clean control has
  `ber: null` with `ber_status: not_applicable`. Identical rasters have
  `psnr_db: null` with `psnr_status: infinite`.
- `analyze` still takes the image alone. Ground truth stays in the two
  experiment commands. Fidelity and recovery establish correctness only.

See the [M03 experiment specification](docs/algorithm_traceability.md#m03-controlled-experiments)
for the exact sequence, manifest format, measurement denominators and limits.

| Exit code | Meaning |
| --- | --- |
| 0 | Command completed. A verified fixture matched exactly. |
| 1 | Image, I/O, capacity or reference error. Invalid references yield a diagnostic without scores. |
| 2 | Invalid CLI options or unsupported backend. |
| 3 | Verification completed with `recovery_mismatch` or `fixture_mismatch`. The report contains measured errors. |

### Analyze one image

```sh
./build/cpu/steganocuda analyze --input tests/fixtures/analysis.pgm
./build/cpu/steganocuda analyze --input tests/fixtures/analysis.pgm --backend cpu --format json
./build/cpu/steganocuda analyze --input tests/fixtures/tiny.pgm --output build/tiny.json
```

In PowerShell with Ninja use `.\build\cpu\steganocuda.exe`. Both `cpu`
(default) and `cpu-serial` select the sequential implementation. Unsupported
backends are rejected. Text is the default on stdout. With `--output` the
default is JSON. Override either with `--format text` or `--format json`.
Reports use exclusive file creation. Choose a fresh file for every export.

| Check on `analysis.pgm` | Expected result |
| --- | --- |
| Histogram | 30 pixels, counts 12, 3, 3, 12 at intensities 0, 1, 254, 255 |
| Pair diagnostic | Q = 10.8 over two nonempty pairs |
| Chi-square | χ² = 5.4, one degree of freedom, upper tail ≈ 0.02013675155 |
| RS | Six complete groups, six excluded pixels, ≈ 0.38196601125 bits/pixel |

This tiny synthetic example checks the arithmetic. Its rate and p-value
cannot establish that any information is hidden. Q uses all nonempty pairs.
The [chi-square model](docs/algorithm_traceability.md#chi-square-statistic-and-upper-tail)
uses one representative per category and pools sparse counts. The
[RS estimator](docs/rs_method.md) assumes spatially scattered replacement.
Small images, noise and the original image structure can bias the estimate.

The `steganocuda.analysis.v1` JSON report contains the source path, backend,
dimensions, all 256 bins, pair support, chi-square results, four RS count
triples and validity statuses. The text view omits empty bins. Successful
analysis returns 0 even when a metric is inconclusive. For example,
`tiny.pgm` gives Q = 6, `insufficient_categories` for chi-square and
`insufficient_groups` for RS. Unavailable values are JSON `null`.

### Inspect or copy an image

```sh
./build/cpu/steganocuda --help
./build/cpu/steganocuda info --input tests/fixtures/tiny.pgm
./build/cpu/steganocuda copy --input tests/fixtures/tiny.pgm --output build/copy.pgm
```

In PowerShell use `.\build\cpu\steganocuda.exe` with Ninja or
`.\build\cpu\Release\steganocuda.exe` with a Visual Studio Release build.
Both commands validate the entire image and print its format, width, height,
maxval and pixel count. The fixture is 3 × 2 with six samples. `copy` writes
the same pixels under a standard LF-delimited header. Header comments and
spacing are discarded. Choose a new output path on every run. The parent
directory must exist and existing files, including the input, are protected.

The codec accepts one [raw PGM (P5)](https://netpbm.sourceforge.net/doc/pgm.html)
with positive decimal dimensions and maxval 255. It checks for overflow and
requires exactly `width × height` raster bytes before allocating the image.
[Header comments](https://netpbm.sourceforge.net/doc/pbm.html) are allowed
before the final whitespace delimiter. From then on, whitespace, NUL and
`#` are data. A CR followed by LF counts as a single delimiter only if
consuming both leaves exactly the required raster length. Truncated rasters,
trailing bytes and concatenated images are rejected.

### Optional CUDA build

First check the compiler with `nvcc --version` and driver visibility with
`nvidia-smi -L`. Use a CUDA C++17 toolkit with a compatible host compiler.
Configuration fails if CUDA is requested and its compiler is unavailable.

```sh
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release -DSTEGANO_ENABLE_CUDA=ON
cmake --build build/cuda --config Release --parallel
ctest --test-dir build/cuda -C Release --verbose --no-tests=error
```

CMake uses its toolchain default unless you supply
`-DCMAKE_CUDA_ARCHITECTURES=native` on a machine with a supported GPU, or an
explicit target list supported by your compiler. Use separate build directories
for different toolchains. The CUDA build adds `build.cuda` to the CPU tests.
It queries runtime device properties and skips on zero devices or a
missing/incompatible driver. A pass establishes device discovery only.

### Bash and Google Colab

On Linux the same build and test commands are available through the scripts.

```bash
bash scripts/check_environment.sh
bash scripts/build.sh --cpu --release
bash scripts/run_tests.sh --cpu
# On a compatible GPU host
bash scripts/build.sh --cuda --release --cuda-architectures native
bash scripts/run_tests.sh --cuda
```

Use `--debug` on both scripts for a Debug build. `--build-dir DIR` overrides
the per-mode paths. The test script selects the requested CTest label.
`--all` runs the default CPU suite and the CUDA suite if configured.

Edit locally in VS Code with Codex. After an authorized commit and push to
GitHub, open [SteganoCUDA_Colab.ipynb](notebooks/SteganoCUDA_Colab.ipynb) in
the browser or the VS Code Colab extension. Select the branch, full commit
SHA and mode in section 01, then run the cells in order. Download the
diagnostic archive before the runtime expires. An authorized source snapshot
also works. See the [Colab workflow](docs/colab_workflow.md) for private
access, reruns, tests and recovery. Python is limited to orchestration and
future result analysis.

## Architecture and repository map

The [design proposal](Documents/SteganoCUDA_Implementation_Context.md) separates
application services, numerical computation, execution policy and host-side
interpretation. The CLI calls `AnalysisService` for a single image and
`FixtureService` for controlled trials. Both use `IComputeBackend` and
`StatisticsInterpreter`. `FixtureFiles` handles manifest I/O and paired
output. `ReportWriter` exports results. CPU and domain headers remain
independent of CUDA.

| Path | Responsibility |
| --- | --- |
| [Documents/](Documents/) | Original proposal, project specification, use cases and architecture |
| [docs/](docs/) | Engineering decisions, source review, numerical traceability and workflows |
| `include/stegano/` | Public domain, application, compute, statistics, execution and I/O headers |
| `src/cli/`, `src/application/` | Command handling and use-case orchestration |
| `src/domain/`, `src/statistics/`, `src/io/` | Value types, interpretation and comparison, codecs and export |
| `src/compute/cpu/`, `src/compute/cuda/` | Sequential CPU reference and reserved space for future CUDA resources and kernels |
| `src/execution/` | Reserved for device discovery, scheduling and bounded workers |
| [scripts/](scripts/), [notebooks/](notebooks/) | Build, test and remote orchestration |
| [tests/](tests/) | Unit tests, integration checks and small deterministic fixtures |
| [benchmarks/](benchmarks/README.md) | Versioned experiment configurations and procedures |
| [References/](References/) | Original scientific papers, NVIDIA material, lecturer slides and example notebooks |
| [data/](data/README.md), [results/](results/README.md), `build/` | Local inputs, generated outputs and out-of-source builds |

## Research and validation

The [scientific bibliography](References/Papers/README.md) preserves the
original reading list. The [source inventory](docs/source_inventory.md)
records the actual local files, versions, access limits and external sources.
See [algorithm traceability](docs/algorithm_traceability.md) and the
[RS method notes](docs/rs_method.md) before numerical work.

The [experiment plan](docs/experiments.md) requires matching workloads on
the same host and revision, exact integer checks and documented tolerances.
Report warmed Release timings separately for kernels, transfers, host compute
and the full pipeline. Physical scaling requires distinct accessible GPUs.
No benchmark results are available yet.
