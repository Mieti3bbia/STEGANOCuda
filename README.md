# SteganoCUDA

A research project for the MSc in Computer Science at the University of Camerino,
**Parallel and Distributed Programming · Track 3 — Image Processing and Manipulation**.

The project will compare equivalent sequential CPU, naive CUDA, optimized CUDA
and multi-GPU implementations of classical image statistics. Research questions
include the cost of data transfers, histogram contention, reductions and batch
scaling. The planned CLI will analyze a single image without a cover image or
annotations. Statistical indicators alone cannot establish that an image
contains hidden information. Ground truth belongs only to controlled, reproducible
experiments. All application processing will be classical, with no AI or ML.

**M01 · CPU foundation.** The C++17 CLI validates, inspects and copies
8-bit grayscale PGM files. It uses an owning image value type and a binary
codec. Statistical analysis starts in M02. Controlled experiments, GPU
computation, batch execution and benchmarks are pending.

## Build and test

Use CMake 3.24 or newer with CTest, a C++17 compiler and a compatible build tool
such as Make, Ninja or Visual Studio. Run from the repository root. The tests
use a bundled six-pixel fixture and require no external datasets or test framework.

### CPU only (default)

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DSTEGANO_ENABLE_CUDA=OFF
cmake --build build/cpu --config Release --parallel
ctest --test-dir build/cpu -C Release --output-on-failure --no-tests=error
```

This path works without a CUDA toolkit or GPU. Expect four passing tests
covering the toolchain (`build.cpu`), image invariants (`domain.image`),
the codec (`io.pgm`) and CLI behavior (`cli.pgm`).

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
Exit codes are 0 for success, 1 for image or I/O errors and 2 for usage errors.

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
interpretation. The planned dependency flow is CLI → services → compute backend
→ raw counts → common statistics. Batch execution composes one backend per
worker. CPU and domain headers must remain independent of CUDA.

| Path | Responsibility |
| --- | --- |
| [Documents/](Documents/) | Original proposal, project specification, use cases and architecture |
| [docs/](docs/) | Engineering decisions, source review, numerical traceability and workflows |
| `include/stegano/` | Public domain, application, compute, statistics, execution and I/O headers |
| `src/cli/`, `src/application/` | Command handling and use-case orchestration |
| `src/domain/`, `src/statistics/`, `src/io/` | Value types, interpretation and comparison, codecs and export |
| `src/compute/cpu/`, `src/compute/cuda/` | Planned serial and threaded implementations, CUDA resources and `kernels/` |
| `src/execution/` | Device discovery, scheduling and bounded workers |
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
