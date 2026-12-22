# SteganoCUDA

SteganoCUDA analyzes grayscale images and compares serial CPU, threaded CPU and CUDA implementations. It looks for statistical patterns consistent with replacing the least significant bit (LSB) of each pixel. **An indicator alone cannot prove that a message is hidden in an image.**

*Parallel and Distributed Programming*, MSc in Computer Science, University of Camerino · Track 3, Image Processing and Manipulation.

[Quick start](#1-quick-start) · [UML architecture](#2-uml-architecture) · [Work partitioning](#3-work-partitioning) · [CUDA](#4-configure-cuda) · [Other commands](#5-other-commands) · [Performance](#6-speedup-and-efficiency) · [Benchmarks](#7-benchmarks) · [Paper and roadmap](#paper-and-roadmap)

## 1. Quick start

### Analyze one image in Colab

Open **one** notebook. Both default to the image workflow.

| Notebook | Where the code comes from |
| --- | --- |
| [Standalone](notebooks/SteganoCUDA_Standalone.ipynb) | Section 05 includes all the source files in readable form. No repository connection or separate source archive is required. |
| [GitHub](notebooks/SteganoCUDA_Colab.ipynb) | Downloads `main` by default. To reproduce a published revision, set `COMMIT_SHA` to its full 40-character ID. |

1. Keep `WORKFLOW = "image"` and `MODE = "auto"` in **01**. Choose **Runtime → Run all**. Select a GPU runtime to try CUDA.
2. In **06c**, upload an image, select `INPUT_SOURCE = "path"` for a file already on the runtime, or use `"example"` for the included PGM.
3. Read the counts, Q, chi-square, RS estimate and any CUDA launch details under the cell. Enable `SHOW_JSON` for all 256 histogram bins. **Rerun only 06c** to change the file or settings.

| Try | Settings in 06c |
| --- | --- |
| Serial reference | `BACKEND = "cpu"`, `INPUT_SOURCE = "example"`. Expect Q = 10.8 and six RS groups. |
| Threaded CPU | `BACKEND = "cpu-threaded"`, `CPU_THREADS = 2`, `CPU_SCHEDULE = "dynamic"`, `CPU_CHUNK_SIZE = 4` |
| Naive CUDA | `BACKEND = "cuda-naive"`, `BLOCKS = 32`, `THREADS_PER_BLOCK = 256`. Zero blocks selects an automatic grid. |
| Tiled CUDA | `BACKEND = "cuda-optimized"`, `GPU_SCHEDULE = "dynamic"`, `HISTOGRAM = "block"`, `BLOCKS = 32`, `THREADS_PER_BLOCK = 256`, `BLOCK_X = 32` for 32 × 8 blocks. |

Pillow applies EXIF orientation and converts the first frame to 8-bit grayscale.
It accepts PNG, JPEG, BMP, WebP, TIFF, GIF, PGM and other installed formats.
Use a lossless 8-bit grayscale original to preserve its LSBs. JPEG compression and color conversion may change them.
Temporary copies are removed when the call finishes. Results remain visible in the cell.
The image workflow creates no result files, archives or statistics across runs.

### Reproduce the experiments

Set `WORKFLOW = "experiments"` in **01** and run from the beginning. Select `MODE = "cuda"` for a GPU run or `MODE = "cpu"` for CPU tests. Experiments use their own inputs, independently of **06c**. To inspect the code, try `SHOW_SOURCE = "analysis"`, `"naive"` or `"optimized"` in **06a**.

| Section | Purpose |
| --- | --- |
| 10 | Run tests. Check any skipped CUDA cases. |
| 11a | Analyze a synthetic matrix or PGM. Set `CPU_OPTIONS` for `MATRIX_BACKEND = "cpu-threaded"` or `LAUNCH` for CUDA geometry. |
| 11d | Check a batch on the CPU and available GPUs. |
| 12 | Replay the smoke benchmark, measure 16 CPU configurations and generate plots, JSON and CSV. Add a custom run with `EXTRA_CONFIG`. |
| 12b | Compare four backends from 32² to 8192² pixels. A full comparison requires a GPU and `MODE = "cuda"`. |
| 12c | Measure [tile scheduling](#gpu-scheduling-m08b) on one GPU. You can leave `RUN_COMPARISON = False` in 12b to focus on M08B. |
| 13 | Validate and download the ZIP. If the browser blocks it, use the **Files** pane and the printed path. `DOWNLOAD = False` keeps it on the runtime. |

In `export.json`, check `complete: true` and `integration_validation: passed`.
Inspect `integration.tests` and `integration.campaigns` for actual coverage.
One T4 skips `cuda.multi_gpu`. Run `python scripts/evidence.py path/to/archive.zip` using the same project revision to check the downloaded file.
See the [Colab workflow](documents/guides/colab_workflow.md#validate-m09-on-colab) for a clean run.

After source edits, `python scripts/make_standalone.py --package` rebuilds the standalone notebook and produces `build/SteganoCUDA-Submission.zip` containing only the two notebooks.

### Run locally on the CPU

Use CMake and CTest 3.24 or newer, a C++17 compiler and a build tool such as Ninja.
From the repository root, run the following commands.

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DSTEGANO_ENABLE_CUDA=OFF
cmake --build build/cpu --config Release --parallel
ctest --test-dir build/cpu -C Release --output-on-failure --no-tests=error
./build/cpu/steganocuda analyze --input tests/fixtures/analysis.pgm
```

In PowerShell, use `.\build\cpu\steganocuda.exe` with Ninja or
`.\build\cpu\Release\steganocuda.exe` with Visual Studio. CMake must detect Python 3.9 or newer for `benchmark`. The CPU suite includes 26 tests with Python and 21 without it.

### Read the first result

| Output for `analysis.pgm` | Meaning |
| --- | --- |
| `0=12 1=3 254=3 255=12` | All 30 pixels are accounted for. The text view shows only nonempty bins. |
| `Q=10.8` | The program compares frequencies within adjacent intensity pairs, here (0, 1) and (254, 255). |
| `Chi-square=5.4`, `df=1`, `p≈0.02014` | The [chi-square model](documents/guides/algorithm_traceability.md#chi-square-statistic-and-upper-tail) gives the upper-tail probability. |
| `RS estimate≈0.38197` bits/pixel | [Regular/Singular analysis](documents/guides/rs_method.md) uses one group of four per row. Six trailing pixels count only toward the histogram. |

Repeat with `tests/fixtures/tiny.pgm`. Rows of three pixels contain no complete RS groups, so the program reports `insufficient_groups`. The chi-square test also lacks enough categories. Unavailable values appear as `null` in JSON. An inconclusive result is a valid outcome.

## 2. UML architecture

### Which classes collaborate?

Start at [`run()`](src/cli/main.cpp). For `analyze`, `generate` and `verify`, the CLI reads the [options](src/cli/options.cpp), creates a backend with [`make_backend()`](src/compute/backend_factory.cpp) and loads the pixels. It then calls one of two application services. Both use the same compute interface.

```mermaid
classDiagram
    direction TB
    class AnalysisService {
        +analyze() AnalysisResult
    }
    class FixtureService {
        +generate() GeneratedFixture
        +verify() FidelityResult
    }
    class BenchmarkRunner {
        +run()
    }
    class IComputeBackend {
        <<interface>>
        +analyze_raw() RawAnalysis
        +generate_fixture() Image
        +verify_fixture() RawFidelity
    }
    class StatisticsInterpreter {
        +interpret() AnalysisResult
        +interpret_fidelity() FidelityResult
    }
    AnalysisService ..> BenchmarkRunner
    FixtureService ..> BenchmarkRunner
    AnalysisService ..> StatisticsInterpreter
    FixtureService ..> StatisticsInterpreter
    BenchmarkRunner ..> IComputeBackend
    IComputeBackend <|.. CpuSerialBackend
    IComputeBackend <|.. CpuThreadedBackend
    IComputeBackend <|.. CudaBackend
```

Dashed arrows indicate dependencies. Triangles point to the interface implemented by the three concrete classes. Both CUDA variants use `CudaBackend`.

| `--backend` | Implementation | Strategy |
| --- | --- | --- |
| `cpu` or `cpu-serial` | [CpuSerialBackend](src/compute/cpu/cpu_serial_backend.cpp) | Serial loops over pixels and RS groups. The default CLI backend and correctness reference. |
| `cpu-threaded` | [CpuThreadedBackend](src/compute/cpu/cpu_threaded_backend.cpp) | Distributes work and sums private counts. Batch workers receive whole images. |
| `cuda-naive` | [Naive kernels](src/compute/cuda/kernels/naive.cuh) | Processes the entire image and updates global counters with atomic operations. |
| `cuda-optimized` | [Optimized kernels](src/compute/cuda/kernels/optimized.cuh) | Can aggregate counts locally, reduce results, process row bands and reuse buffers. |

### What happens during `analyze`?

For a single untimed call, [`AnalysisService::analyze()`](src/application/analysis_service.cpp) passes two functions to [`BenchmarkRunner`](src/application/benchmark_runner.hpp). One computes counts and the other interprets them.

```mermaid
sequenceDiagram
    participant A as AnalysisService
    participant R as BenchmarkRunner
    participant B as Backend
    participant CPU as Serial CPU
    participant S as StatisticsInterpreter
    A->>R: run()
    R->>B: analyze_raw()
    B-->>R: Histogram and RS counts
    opt Threaded CPU or CUDA
        R->>CPU: analyze_raw() on the same image
        CPU-->>R: Reference counts
        R->>R: require_agreement
    end
    R->>S: interpret(counts)
    S-->>R: AnalysisResult
    R-->>A: AnalysisResult
```

The [comparison](src/statistics/result_comparator.cpp) requires identical integer counts.
A mismatch stops the command before it writes results.
[`StatisticsInterpreter`](src/statistics/statistics_interpreter.cpp) computes Q, chi-square and the RS estimate.
The CLI calls `ReportWriter` for the [analysis result](src/io/report_writer.cpp) and optional [execution report](src/io/execution_report.cpp).

## 3. Work partitioning

### Threaded CPU (M08A)

Try two workers on 30 pixels with a chunk size of four elements.

```sh
./build/cpu/steganocuda analyze --input tests/fixtures/analysis.pgm --backend cpu-threaded --cpu-threads 2 --schedule static --chunk-size 4 --execution-output build/static.json
```

The [scheduler](src/execution/cpu_schedule.cpp) splits each stage into chunks.
In `build/static.json`, `effective.stages` records the last iteration's assignments.

| Stage | Work | Thread 0 | Thread 1 |
| --- | --- | --- | --- |
| Histogram | 30 pixels | 16 pixels | 14 pixels |
| RS | 6 groups of 4 pixels | 4 groups | 2 groups |

With `static`, each worker knows its chunks in advance. Try `--schedule dynamic` with a new output file. The next available worker claims the next chunk. Assignments may vary. Counts must stay identical. The histogram still includes the six trailing pixels that RS skips.

For a [batch](src/application/batch_executor.cpp), `--chunk-size 2` assigns two **images** at a time.
Each worker processes its images serially. `--batch-size` limits how many images are in memory at once.
Inspect `workers[].claimed_ids` to reconstruct the assignment.

### GPU

Start at [`CudaBackend::analyze_raw()`](src/compute/cuda/cuda_backend.cu).
The CPU queries the GPU, [reads kernel limits](src/compute/cuda/launch_plan.cuh) and [plans the grid and blocks](src/execution/launch.cpp).
On the GPU the [index mapping](include/stegano/execution/traversal.hpp) determines which elements each thread visits.

| Path | CPU launch code | GPU kernel |
| --- | --- | --- |
| Naive | [`naive_pipeline.cuh`](src/compute/cuda/naive_pipeline.cuh) | [`cursor` and `histogram`](src/compute/cuda/kernels/naive.cuh) update global counters per pixel. |
| Optimized | [`Chunk::dispatch`](src/compute/cuda/optimized_pipeline.cuh) | [`shared_histogram` and `reduce`](src/compute/cuda/kernels/optimized.cuh) combine contributions before writing to global memory. |
| M08B scheduling | [`tiles::execute`](src/compute/cuda/tile_pipeline.cuh) | [`tasks`](src/compute/cuda/kernels/scheduled.cuh) assigns tiles to blocks with a fixed rule or a dynamic queue. |

All CUDA paths classify the same four-pixel RS groups in [`gpu::observe_group`](src/compute/cuda/kernels/pixel_ops.cuh). They differ in where they accumulate and how they combine counts.

```mermaid
classDiagram
    direction LR
    class ExecutionConfig {
        +backend
        +defaults
        +overrides
        +tuning
        +memory
    }
    class Launch {
        +kernel
        +block
        +grid
        +work_items
    }
    class Mapping {
        +columns
        +rows
        +tile_width
        +tile_height
        +visit()
        +visit_tile()
    }
    class TileRange {
        +fixed()
        +claim()
    }
    class WorkCursor {
        +valid()
        +index()
        +advance()
    }
    ExecutionConfig ..> Launch : resolve
    Launch *-- Mapping : mapping
    TileRange ..> Mapping : select tiles in M08B
    Mapping ..> WorkCursor : visit tiles and elements
```

1. **Band.** [`partition()`](src/execution/optimization.cpp) groups whole rows. With one stream and no `--chunk-rows`, a single band covers the image.
2. **Block.** `resolve_block()` selects threads per block within device and kernel limits.
3. **Grid.** `make_mapping()` determines the region covered in one visit, called a tile. `resolve_grid()` chooses the number of blocks.
4. **Thread.** `Mapping::visit()` locates the elements assigned to a thread. Bounds checks discard coordinates outside the domain.

### Trace one pixel in a 570 × 428 image

With 16 × 16 threads per block and one element per visit, each kernel gets a grid for its own domain.

| Kernel | One element | Domain | Automatic grid | Blocks |
| --- | --- | ---: | ---: | ---: |
| Histogram | One pixel | 570 × 428 | 36 × 27 | 972 |
| RS | Four adjacent pixels in one row | 142 × 428 | 9 × 27 | 243 |

Thread `(3,4)` in block `(2,1)` starts at `(2 × 16 + 3, 1 × 16 + 4) = (35,20)`.
In the histogram it reads pixel `20 × 570 + 35 = 11,435`. In RS it reads columns 140–143 of row 20.

With `--grid-mode manual --grid-dim 32,8` the grid has 256 blocks.
The same histogram thread also reaches `(547,20)` because its horizontal stride is `32 × 16 = 512` pixels.
A block can visit many tiles to cover the image.

Without a GPU, set a breakpoint in [`image_example()`](tests/unit/optimization.cpp) and run `test_optimization` in Debug.
The [index walkthrough](documents/guides/execution_configuration.md#from-pixels-to-threads) traces all visits and checks coverage.

## 4. Configure CUDA

Use a CUDA toolkit with `nvcc` and a compatible host compiler.
With a visible GPU, `-DCMAKE_CUDA_ARCHITECTURES=native` selects the local architecture.

```sh
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release -DSTEGANO_ENABLE_CUDA=ON
cmake --build build/cuda --config Release --parallel
ctest --test-dir build/cuda -C Release --verbose --no-tests=error
```

The CUDA build adds six tests. On one GPU, expect `build.cuda`, `cuda.agreement`, `cuda.optimized`, `cuda.tile_schedule` and `cuda.batch` to pass. `cuda.multi_gpu` should report `Skipped`.

### Try the example grid

Use the following command in Bash. In PowerShell, use the Windows executable path and put all arguments on one line without the trailing backslashes.

```bash
./build/cuda/steganocuda analyze --synthetic gradient --width 570 --height 428 \
  --backend cuda-optimized --device 0 --geometry 2d --block-dim 16,16 \
  --grid-mode auto --aggregation-strategy block --reduction-strategy shuffle \
  --output build/analysis.json --execution-output build/execution.json
```

For a manual grid replace `--grid-mode auto` with `--grid-mode manual --grid-dim 32,8` and choose two new output names.
Compare `effective.kernels` in the execution reports. Grids and workloads can differ. The image counts must match.

| Option | Effect |
| --- | --- |
| `--geometry 1d` or `2d` | Traverse a flat array or retain rows and columns. |
| `--block-dim 16,16` | Set the X and Y thread dimensions. `--rs-block-dim 8,8` overrides RS alone. |
| `--grid-dim 2,auto` | Fix two blocks in X and compute Y in hybrid 2D mode. In 1D use `--grid-limit` to cap blocks. |
| `--elements-per-thread 2` | Double the width per visit with `stride`. For `tiled`, set `--tile-width` and `--tile-height`. |
| `--aggregation-strategy` | For histograms, `global` and `warp` update global bins. `block` and `partial` count in shared memory. `partial` adds a merge kernel. |
| `--reduction-strategy` | For RS and verification, `thread` publishes per-thread totals, `shared` combines them in shared memory and `shuffle` exchanges values in warp subgroups. |

The last three options require `cuda-optimized`. See the [full guide](documents/guides/execution_configuration.md#m05-optimized-execution) for constraints, memory, streams and option precedence.

### When does `cudaMalloc` run?

In the optimized pipeline, the CPU prepares buffers before it launches the kernels.
The notebook starts the executable. [`Slot::allocate()`](src/compute/cuda/workspace.cuh) calls `cudaMalloc` in C++.

```mermaid
sequenceDiagram
    participant H as CPU
    participant W as Workspace
    participant C as Chunk
    participant G as GPU
    H->>H: partition and prepare_band
    H->>W: prepare
    opt Missing or insufficient capacity
        W->>G: cudaMalloc
    end
    loop Each band on a stream
        H->>C: upload
        C->>G: Copy pixels
        H->>C: compute
        C->>G: Reset counters and launch histogram
        opt Partial aggregation
            C->>G: Merge per-block counts
        end
        opt At least one complete RS group
            C->>G: rs
        end
        H->>C: download and finish
        G-->>C: Band counts
        C-->>H: Accumulate totals
    end
    opt Reuse disabled
        H->>W: release
        W->>G: cudaFree
    end
```

For one band in this example, 243,960 pixels and 268 eight-byte counters need **246,104 bytes** of global memory.
The histogram reserves 2,048 shared-memory bytes per block at launch.
With `--buffer-reuse on`, the backend can reuse buffers across repetitions.
Check `effective.reused_slots` in `execution.json` for the last call.

With multiple streams, [`process_wave()`](src/compute/cuda/optimized_pipeline.cuh) handles multiple bands at once.
Try `--host-memory pinned --transfer-strategy async --streams 2`.
Use a profiler to confirm whether transfers and computation overlap.

## 5. Other commands

`--help` shows the options available in the current build. Create the parent directory first and choose **new output names**. Commands refuse to overwrite existing files.

### Process an image batch

Run the M06 example on the CPU from the repository root.

```sh
./build/cpu/steganocuda batch --input-dir tests/fixtures --backend cpu --output build/collection.json
```

In `collection.json`, `analysis.pgm` precedes `tiny.pgm` alphabetically.
Each `jobs` entry contains the corresponding `analyze` result.
Alternatively, `--input-list list.txt` reads one PGM path per line, relative to the list's directory.

The first command below uses one GPU. The second requires two physical GPUs.

```sh
./build/cuda/steganocuda batch --input-dir tests/fixtures --backend cuda-optimized --devices 0
./build/cuda/steganocuda batch --synthetic uniform --width 570 --height 428 --seed 42 --matrix-count 7 --backend cuda-optimized --devices 0,1 --batch-size 4 --schedule round-robin --output build/batch.json
```

**Each image stays on one GPU.** The [planner](src/execution/batch.cpp) assigns images.
[BatchExecutor](src/application/batch_executor.cpp) starts one host thread per GPU and preserves input order.
Each GPU then distributes its images' work as described in [section 3](#3-work-partitioning).

| Strategy for seven images | GPU 0 | GPU 1 |
| --- | --- | --- |
| `contiguous` (default) | 0, 1, 2, 3 | 4, 5, 6 |
| `round-robin` | 0, 2, 4, 6 | 1, 3, 5 |

Compare `planned_ids` and `completed_ids` in `workers`. An unreadable image keeps its place with a diagnostic while other jobs continue.
See the [options and sequence diagram](documents/guides/execution_configuration.md#m06-image-batches) and [Colab checks](documents/guides/colab_workflow.md#validate-m06-on-colab).

### Inspect and copy a PGM

```sh
./build/cpu/steganocuda info --input tests/fixtures/tiny.pgm
./build/cpu/steganocuda copy --input tests/fixtures/tiny.pgm --output build/copy.pgm
```

[`PgmCodec`](src/io/pgm_codec.cpp) accepts a single binary [PGM P5](https://netpbm.sourceforge.net/doc/pgm.html) with positive dimensions, `maxval 255` and exactly one byte per pixel.
`copy` preserves the pixels and writes a canonical header. Both commands bypass the compute backend.

<details>
<summary>Format and validation details</summary>

The reader checks dimensions and length before allocating memory.
Header comments are allowed before the final separator. After it, whitespace, NUL and `#` are pixel data.
CR followed by LF counts as one separator only if exactly the expected bytes remain.
Truncated data, extra bytes and concatenated images are rejected.

</details>

### Analyze an image or synthetic matrix

Section **06c** runs the local CLI. For the same JSON on standard output without a result file or repeated timing, use `--format json-inline`.
The `analysis` field holds the image indicators and `effective` describes how the computation ran.

```bash
./build/cpu/steganocuda analyze --input tests/fixtures/analysis.pgm --backend cpu-threaded --cpu-threads 2 --schedule dynamic --chunk-size 4 --format json-inline
```

```sh
./build/cpu/steganocuda analyze --input tests/fixtures/analysis.pgm --format json
./build/cpu/steganocuda analyze --synthetic uniform --width 37 --height 11 --seed 42
```

Replace the path after `--input` with your own PGM. The CLI preserves the dimensions.
Conversion from JPEG or color can change the bits under study.

`uniform`, `mixed`, `binary` and `skewed` require `--seed`.
For the same dimensions and seed, `mixed` reorders the pixels of `uniform` while preserving the global histogram.
`constant` accepts `--intensity 0..255`. `gradient` and `checkerboard` depend only on dimensions.

### Generate and verify a controlled sample

```sh
./build/cpu/steganocuda generate --input tests/fixtures/tiny.pgm --output build/trial.pgm --manifest build/trial.json --rate 0.5 --seed 42
./build/cpu/steganocuda verify --cover tests/fixtures/tiny.pgm --input build/trial.pgm --manifest build/trial.json
```

[`FixtureService`](src/application/fixture_service.cpp) generates reproducible synthetic bits. The manifest identifies the original and the sample.
`verify` uses both to measure bit errors (BER) and pixel distortion (MSE and PSNR). Here three of six pixels are selected, giving **BER = 0, MSE = 0.5 and PSNR ≈ 51.14 dB**.

`--rate` accepts 0 to 1 bit/pixel with up to nine decimal places.
The bit count rounds down. A positive rate must select at least one pixel.
At zero rate the image stays intact, BER is inapplicable and PSNR is infinite. See the [M03 protocol](documents/guides/algorithm_traceability.md#m03-controlled-experiments).

| Exit code | Meaning |
| ---: | --- |
| 0 | Command completed, including an inconclusive statistic. |
| 1 | Runtime, file, capacity or reference error. |
| 2 | Invalid command, options, backend or launch configuration. |
| 3 | `verify` found a mismatch or `batch` recorded errors. |

## 6. Speedup and efficiency

The [CUDA example](#try-the-example-grid) writes two files.

| File | Contents |
| --- | --- |
| `analysis.json` | Histogram, Q, chi-square, RS groups and estimate status. |
| `execution.json` | Requested options, effective configuration, CPU agreement, timings and work per thread. |

`analyze` and `verify` default to text on the terminal and JSON with `--output`.
Override this with `--format text` or `--format json`.
For `generate`, `--output` names the generated image.

### How are times measured?

With `--execution-output` the CLI defaults to **one warm-up and ten measurements**.
Override these with, for example, `--warmup 2 --repetitions 20`.
For one diagnostic call without speedup, use `--repetitions 1` and omit `--warmup`.

Each CUDA repetition also runs the serial CPU, alternating order.
Timing runs from the image in RAM to the result in RAM. It includes recurring allocations, transfers, synchronization and interpretation.
The runner compares results outside the timed interval, including during warm-up. File I/O is excluded.

**CPU-to-GPU speedup = CPU median / CUDA median** for the paired series in one report.
`performance.cpu_ms` and `performance.cuda_ms` contain samples, medians and interquartile ranges.
`effective.timing_ms` covers only the final call.

The [Performance run on a Tesla T4](documents/guides/algorithm_traceability.md#performance-colab-validation) used a 37 × 11 matrix. Each CUDA backend had its own CPU reference series.

| Backend | CPU median | CUDA median | Speedup |
| --- | ---: | ---: | ---: |
| `cuda-naive` | 9.6975 µs | 344.632 µs | 0.02814× |
| `cuda-optimized` | 6.0105 µs | 225.459 µs | 0.02666× |

Both CUDA paths took longer than the CPU on this small input. Optimized CUDA reduced GPU time by 34.58% relative to naive CUDA. Its speedup was slightly lower because its paired CPU median fell by a larger fraction.

### What do the thread metrics mean?

In that run, three 8 × 4 blocks shared 99 groups in the optimized RS kernel.
Of 96 threads, 77 processed one group, 11 processed two and eight had no work.

| Field in `effective.kernels` | Calculation | RS example |
| --- | --- | ---: |
| `thread_efficiency` | Threads with work / launched threads | 88 / 96 = 91.67% |
| `load_balance_efficiency` | Total elements / (launched threads × maximum elements per thread) | 99 / (96 × 2) = 51.56% |

These [metrics](src/execution/performance.cpp) describe index assignments. Empty kernels report `null`. Achieved occupancy requires a separate measurement.

For a fixed workload on $p$ GPUs, parallel efficiency is $T(1\,\mathrm{GPU}) / (p \times T(p\,\mathrm{GPUs}))$.
With one GPU, the execution report leaves `parallel_efficiency` at `null` and reports `single_gpu`.
With at least two GPUs, notebook section 11d compares the same image set on one and multiple devices.
It uses whole-batch time including reading and CPU validation. Keep this timing separate from single-image results.

## 7. Benchmarks

### CPU and GPU comparison (M07B)

To locate a crossover, run [Colab section 12b](documents/guides/colab_workflow.md#validate-m07b-on-colab) with `RUN_COMPARISON = True`. You can leave `RUN_SCALING = False`.
For a local CUDA build, run the following command.

```sh
./build/cuda/steganocuda benchmark --config benchmarks/configs/comparison.json --output build/run-m07b
```

The [comparison](benchmarks/README.md#m07b-comparison) uses identical pixels on serial CPU, two CPU workers, naive CUDA and optimized CUDA.
Open `comparison.csv` for timings and look for `optimized_vs_serial` and `optimized_vs_threaded` in `break-even.csv`.

In the [T4 run](documents/guides/algorithm_traceability.md#m07b-colab-validation), both CUDA variants overtook serial CPU **between 128 × 128 and 256 × 256 pixels** on both distributions.
At 256 × 256, optimized CUDA reached 1.95× on uniform and 1.60× on skewed data, including transfers. Intermediate sizes would narrow this interval.

### GPU scheduling (M08B)

**When a block finishes, should it request more tiles?**
A tile is a rectangular region of the work domain. The threads of a CUDA block cooperate to process it.
Consider seven tiles and a budget of three blocks for the fixed-grid strategies.

| Policy | Assignment |
| --- | --- |
| `per-tile` | Launch seven blocks, one per tile. |
| `contiguous` | Block 0 takes 0, 1, 2. Block 1 takes 3, 4. Block 2 takes 5, 6. |
| `cyclic` | The three blocks take 0, 3, 6 · 1, 4 · 2, 5 respectively. |
| `dynamic` | With K = 2, each available block claims the next pair. The final successful claim returns tile 6 alone. |

The [sequence diagram](documents/guides/algorithm_traceability.md#m08b-validation) shows when a block requests more tiles and when timings are taken.
The histogram counts pixels. RS counts groups of four adjacent pixels in one row.

Run [Colab section 12c](documents/guides/colab_workflow.md#validate-m08b-on-colab) with `RUN_SCHEDULING = True` or use the local CUDA build.

```sh
./build/cuda/steganocuda benchmark --config benchmarks/configs/scheduling.json --output build/run-m08b
```

In [`scheduling.csv`](benchmarks/README.md#gpu-scheduling-m08b), inspect `speedup_vs_contiguous` and `speedup_vs_cyclic`.
Above **1×** the dynamic queue was faster than the named strategy.
`blocks.csv` shows work assignments and `controls.csv` helps estimate claim costs. Both use separate diagnostic launches.

In the [T4 run](documents/guides/algorithm_traceability.md#m08b-colab-validation), with 80 blocks, the dynamic queue beat both fixed strategies in **5 of 18 configurations**.
The largest benefit appeared on the constant image with 64 × 16 tiles.
Claiming four tiles at a time reduced the median from 2.235 ms for contiguous assignment to 2.026 ms.
With 128 × 32 tiles and K = 16, just nine claims covered the 132 RS tasks. In the trace, 71 of 80 blocks received no work.

### CPU scaling and smoke tests

Run the M08A scaling study from the project root.

```sh
./build/cpu/steganocuda benchmark --config benchmarks/configs/cpu-threaded.json --output build/run-m08a
```

In `cases.csv`, **`speedup`** compares the serial code with the selected variant.
**`strong_scaling_speedup`** measures $S(p)=T(1)/T(p)$ using the same threaded implementation, policy and chunk size.
**`parallel_efficiency`** gives $E(p)=S(p)/p$, where $p$ counts requested CPU workers.
One worker has $E(1)=1$ even when the serial implementation runs faster.
See the [CPU benchmark guide](benchmarks/README.md#threaded-cpu) for the plots.

Run the M07 smoke test to check several configurations in one command.

```sh
./build/cpu/steganocuda benchmark --config benchmarks/configs/smoke.json --output results/benchmarks/run-01
```

Choose a fresh output directory for each run. Use the CUDA executable to include GPU cases.
The 37 × 11 fixtures check the method. Use [scaling.json](benchmarks/configs/scaling.json) to vary image size, blocks, threads and transfers.

1. Open **`cases.csv`**. Each row describes one request. On a T4, 128 linear threads and four warps describe the same block. The duplicate points to the original with `duplicate_of`.
2. In the **SVG plots**, a point represents the median time. Each segment spans the first to third quartile. Speedup below 1× favors the reference.
3. Match the `id` in **`samples.csv`** for repetitions, **`kernels.csv`** for launches and **`report.json`** for the full plan and checks.

`analyze` starts with the image in memory. `batch` includes reading or generating images, scheduling and creating JSON in memory.
M07 compares results outside the timed intervals.
To repeat the requests in a fresh directory, keep `config.json` and `report.json` together and run the following command.

```sh
./build/cpu/steganocuda benchmark --replay results/benchmarks/run-01/report.json --output results/benchmarks/run-02
```

The [replay guide](benchmarks/README.md#replay-a-benchmark-m09) explains how to identify a replay and vary one parameter at a time.

## Paper and roadmap

Start with the [LaTeX draft](documents/paper/SteganoCUDA.tex) and [ChatGPT writing prompt](documents/paper/CHATGPT_PROMPT.md). The [document index](documents/README.md) links the guides, specifications and sources.

| Milestone | Recorded validation |
| --- | --- |
| [M07](documents/guides/algorithm_traceability.md#m07-colab-validation) | On 18 December 2026 a Tesla T4 run passed 20 CPU and four CUDA tests. The smoke run measured five configurations and detected one equivalent request. |
| [M07B](documents/guides/algorithm_traceability.md#m07b-colab-validation) | On 20 December all four backends agreed on 18 synthetic images across 72 configurations and 2,160 measurements. |
| [M08A](documents/guides/algorithm_traceability.md#m08a-colab-validation) | 22 CPU tests passed locally and in Colab. The 20 December run measured 16 configurations and 160 samples. Two workers reached 1.216× over serial CPU on one image. The seven-image batch stayed near parity. CPU mode skips CUDA tests even on a GPU runtime. |
| [M08B.1–M08B.7](documents/guides/milestones.md#m08b-gpu-workload-distribution-and-dynamic-scheduling) | [One T4](documents/guides/algorithm_traceability.md#m08b-colab-validation), 36 configurations and 1,080 samples. See the [study protocol](documents/guides/experiments.md#m08b-scheduling-study). |
| [M09](documents/guides/milestones.md#m09-final-integration) | [CPU and one T4](documents/guides/algorithm_traceability.md#m09-colab-cuda-validation), 26 CPU and five CUDA tests, 3,500 measurements including replay. See [Colab validation](documents/guides/colab_workflow.md#validate-m09-on-colab). |

Multi-GPU scaling remains unmeasured. The physical `cuda.multi_gpu` test requires two distinct GPUs.

- **Code** · [Interfaces](include/stegano/) · [Implementations](src/) · [Tests](tests/) · [Build scripts](scripts/)
- **Experiments** · [Configurations](benchmarks/README.md) · [Local data](data/README.md) · [Results](results/README.md)
- **Research** · [Specifications](documents/specifications/) · [Bibliography](documents/references/Papers/README.md) · [Verified sources](documents/guides/source_inventory.md) · [Algorithm traceability](documents/guides/algorithm_traceability.md)
