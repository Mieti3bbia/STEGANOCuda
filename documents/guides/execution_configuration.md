# Execution configuration architecture

**M04–M09 implementation.** Both builds support `cpu`,
`cpu-serial` and `cpu-threaded`. The CUDA-enabled build supports `cuda-naive` and `cuda-optimized` on one device per worker.
Independent [M04](algorithm_traceability.md#m04-colab-validation) and
[M05](algorithm_traceability.md#m05-colab-validation) runs passed on one Tesla T4 each.
See the [milestone acceptance criteria](milestones.md) for
which future controls belong to each backend.

This addendum extends [the architecture](../specifications/SteganoCUDA_Implementation_Context.md)
§§3–6 and [the specification](../specifications/SteganoCUDA_Project_Specification.pdf)
pp. 6–9. It applies to [UC-01 through UC-05](../specifications/SteganoCUDA_Use_Case_Definition.pdf).
It refines the implementation sequence while preserving the original numerical
definitions and documents. Each experiment must be reproducible from its input,
requested settings, effective settings, version and hardware record.

## Dai pixel ai thread

Per seguire `analyze --backend cuda-optimized` in VS Code, apri prima
[launch.cpp](../../src/execution/launch.cpp) e [traversal.hpp](../../include/stegano/execution/traversal.hpp).
Il primo file decide **quanti blocchi e thread lanciare**. Nel secondo,
**`Mapping::visit()` determina quali elementi elabora ciascun thread**.
Con `Ctrl+P` puoi aprire un file per nome e con `Ctrl+Shift+F` cercare le
funzioni della tabella.

| Passo | Dove guardare | Che cosa succede |
| --- | --- | --- |
| 1 · Richiesta | [`parse_config`](../../src/execution/config.cpp) → [`AnalysisService::analyze`](../../src/application/analysis_service.cpp) | La CLI raccoglie i parametri. Il servizio chiede al backend di produrre i conteggi. |
| 2 · Fasce di righe | [`CudaBackend::analyze_raw`](../../src/compute/cuda/cuda_backend.cu) → [`execute`](../../src/compute/cuda/optimized_pipeline.cuh) → [`partition`](../../src/execution/optimization.cpp) | La CPU divide l'immagine in fasce di righe intere. Con uno stream e senza limite di righe, una fascia contiene tutta l'immagine. |
| 3 · Griglia | [`gpu::plan`](../../src/compute/cuda/launch_plan.cuh) → [`resolve`, `resolve_block`, `make_mapping`, `resolve_grid`](../../src/execution/launch.cpp) | Per ogni kernel la CPU verifica i limiti, decide il dominio di lavoro, il numero di thread per blocco, l'area coperta a ogni visita e il numero di blocchi. |
| 4 · Memoria e lancio | [`Slot::allocate`](../../src/compute/cuda/workspace.cuh) → [`process_wave`, `Chunk::launch`](../../src/compute/cuda/optimized_pipeline.cuh) | La CPU prepara la memoria con `cudaMalloc`, trasferisce i dati e lancia i kernel con `<<<grid, block, bytes, stream>>>`. Il terzo argomento specifica i byte di memoria condivisa dinamica per blocco. |
| 5 · Assegnazione | [`traverse`](../../src/compute/cuda/kernels/optimized.cuh) → [`Mapping::visit`](../../include/stegano/execution/traversal.hpp) | Sulla GPU il ciclo esterno seleziona le regioni del blocco. Il ciclo interno assegna a ciascun thread gli elementi della regione. La funzione `fn` elabora ogni indice valido. |
| 6 · Risultati | [`Chunk::finish`](../../src/compute/cuda/optimized_pipeline.cuh) → [`BenchmarkRunner`](../../src/application/benchmark_runner.hpp) | La CPU combina i conteggi delle fasce. In una chiamata singola il runner li confronta con il [calcolo seriale](../../src/compute/cpu/cpu_serial_backend.cpp) prima dell'[interpretazione](../../src/statistics/statistics_interpreter.cpp). Nelle prove ripetute cronometra anche l'interpretazione su entrambi i percorsi, poi confronta i conteggi fuori dal cronometro. |

### Esempio verificabile con 570 × 428 pixel

Con blocchi di 16 × 16 thread, un elemento per visita e una sola fascia,
il kernel dell'istogramma lavora sui pixel. RS lavora su gruppi di quattro
pixel orizzontali. Ogni riga contiene 142 gruppi completi e due pixel
residui. Quei due pixel contribuiscono all'istogramma.

| Kernel | Dominio | Griglia automatica | Griglia manuale `--grid-dim 32,8` |
| --- | ---: | ---: | ---: |
| Istogramma | 570 × 428 pixel | 36 × 27 blocchi | 32 × 8 blocchi |
| RS | 142 × 428 gruppi | 9 × 27 blocchi | 32 × 8 blocchi |

Nell'istogramma, il thread `(3,4)` del blocco `(2,1)` parte da
`(2 × 16 + 3, 1 × 16 + 4) = (35,20)`. Con la griglia manuale passa
poi al pixel `(547,20)`, 32 blocchi più a destra.
Il passo verticale è di 8 × 16 = 128 righe. Visita quindi due colonne
su ciascuna delle righe 20, 148, 276 e 404. La griglia automatica assegna
questi otto pixel a otto blocchi diversi.

Per seguire gli indici anche senza GPU, metti un breakpoint in
[`image_example()`](../../tests/unit/optimization.cpp) e avvia il test
`test_optimization` in Debug. `check_coverage()` verifica che ogni elemento
sia visitato esattamente una volta. Con il backend `cuda-naive` il punto
corrispondente è [`cursor()`](../../src/compute/cuda/kernels/naive.cuh).

## What stays fixed

- [Image](../../include/stegano/domain/image.hpp) holds an owning, contiguous
  row-major 8-bit grayscale raster. An external P5 file supplies its own
  dimensions. Reject resizing options and preserve the original.
- [AnalysisService](../../src/application/analysis_service.cpp) accepts one image
  and a backend. All 256 bins, adjacent intensity pairs, chi-square support
  rules and the [RS definition](rs_method.md) retain their M02 semantics.
  No cover, experiment manifest, learned model or hidden-content verdict
  enters analysis.
- [FixtureService](../../src/application/fixture_service.cpp) owns the controlled
  experiment. Keep the [M03 sequence, manifest and fidelity rules](algorithm_traceability.md#m03-controlled-experiments),
  including exact decimal capacity, no arbitrary payloads, exclusive creation
  and lossless reload. Launch geometry must never change a fixture ID.
- [CpuSerialBackend](../../src/compute/cpu/cpu_serial_backend.cpp) remains the
  reference. Backends return completed host values through
  [IComputeBackend](../../include/stegano/compute/compute_backend.hpp).
  [StatisticsInterpreter](../../include/stegano/statistics/statistics_interpreter.hpp)
  interprets the same raw results on the host. Pair scores, chi-square tails,
  RS roots and final fidelity ratios have no separate launch options.

## Configuration flow

The [CLI](../../src/cli/main.cpp) dispatches commands after the
[argument parser](../../src/cli/options.cpp) consumes command-specific options. The
[execution parser](../../src/execution/config.cpp) groups common and scoped
choices by kernel. [make_backend](../../src/compute/backend_factory.cpp) accepts
the configuration or a backend name. [Launch resolution](../../src/execution/launch.cpp)
combines the device limits from the [CUDA backend](../../src/compute/cuda/cuda_backend.cu)
with the compiled kernel attributes and residency query in [`gpu::plan`](../../src/compute/cuda/launch_plan.cuh).
The [CUDA smoke test](../../tests/integration/cuda_smoke.cu) checks discovery.
The separate [agreement test](../../tests/integration/backend_agreement.cpp)
exercises device computations.

```mermaid
flowchart LR
    S[Defaults, file and CLI] --> R[Requested settings]
    R --> V[Central validator]
    W[Image extent and work units] --> V
    D[Device and kernel capabilities] --> V
    V --> E[Effective plan per device and kernel]
    E --> B[Selected backend]
    B --> C[Completed host counts]
    C --> I[Shared interpretation]
    R --> L[Execution record]
    E --> L
    B --> L
```

| Owner | Responsibilities |
| --- | --- |
| CLI and later file reader | Parse typed requests with explicit presence and source per option. Use the same names, units and validation from notebook and terminal. |
| Domain and execution | A path or [MatrixConfig](../../include/stegano/domain/matrix.hpp) describes the source. [ExecutionConfig and KernelConfig](../../include/stegano/execution/config.hpp) separate backend and device selection from common and local geometry. One Shape represents the three axes. Scientific settings stay in their domain types. |
| Device discovery and backend factory | Discover the selected runtime device, query each compiled kernel, pass plain capability values to validation and construct one backend per worker. Keep CUDA headers and handles private to CUDA builds. |
| Central validator | Merge the request, check use-case compatibility, resolve the input extent, then validate each kernel on its device. Return an immutable effective plan per launch or a precise failure. Use the same resolver for single runs and later sweeps. |
| CUDA backend | Select the device before allocating a device-owned RAII workspace. Dispatch free kernels, check calls and launch errors, synchronize, check completion, copy results and release resources on the owning device. No silent CPU fallback. |
| Application and reporting | Keep execution records alongside numerical results. Require raw agreement before accepting a score comparison. ReportWriter only serializes. Retain the M01–M03 command behavior and versioned report formats. Version any incompatible schema change. |

M05 adds memory policies and M06 adds device lists and static scheduling.
M07 covers benchmark configuration and M08A and M08B cover scheduling. Nest related
values where they are used. A batch composes single-device workers. A single
launch never spans devices.

### Precedence and conflicts

1. Merge sources from lowest to highest priority. Application defaults come
   first, then the M07 configuration file, then explicit CLI options. Colab
   supplies ordinary CLI arguments or a file. It has no separate defaults layer.
2. Within each source apply global settings, then kernel settings, then
   device settings, then device-specific kernel settings. Later entries win
   for the same field. Preserve the overridden request and winning source.
3. Treat each block specification and each grid specification as a whole,
   including its mode. Never merge individual axes from competing shapes.
   Reject duplicate keys, conflicting aliases in the same scope, unknown
   kernels, unused options and inconsistent final combinations. Option order
   cannot break ties.
4. Resolve automatic fields only after input, kernel and device are known.
   Record the policy version, any automatic limit and the reason. Never
   round, clamp, replace or reinterpret an explicit dimension. A failure
   must identify the command, device and kernel where known, offending
   value, applicable limit or conflict, and a corrective action.

M04 and M05 implement application defaults, global CLI arguments and per-kernel
CLI overrides. M06 adds device overrides for batches. M07 [configuration files](../../benchmarks/README.md) use the same options.
For example, in M07 a file with an RS block of `8,8` and a CLI global block of
`16,8` gives both kernels `16,8`. Adding `--rs-block-dim 8,4` on that CLI
changes only RS. A global `--threads-per-block 128` and global
`--block-dim 16,8` on the same CLI are redundant and must fail even though
the products agree.

## Parameter classification

Each row classifies a distinct input or observation. The same concept can
have an input spelling and a separate resolved result. Only direct runtime
inputs are user controls in the executing binary.

| Class | Parameters | Dependencies and scope |
| --- | --- | --- |
| Directly runtime-configurable | Backend, source path, M03 rate and seed | Existing CLI. Backend availability depends on build and device. |
| Directly runtime-configurable | Device ID, geometry, grid mode, requested block and grid dimensions, block count, threads or full warps per block, grid limit, per-kernel overrides | M04. Alternative spellings and exact constraints below. |
| Directly runtime-configurable | Synthetic width, height, distribution, intensity and seed | M04. Separate from file metadata and M03 experiment settings. |
| Directly runtime-configurable | Mapping variant, elements per thread, tile width and height, memory, aggregation and reduction strategies, padding, partial histogram layout or count, dynamic shared bytes | M05 where a kernel implements each choice. |
| Directly runtime-configurable | Host memory policy, transfer mode, allocation or reuse, stream count and requested overlap | M05. Batched transfers require batch support. |
| Directly runtime-configurable | Candidate sets, algorithm selection where independently supported, warmups, repetitions, experiment count, time and memory limits | M07. An algorithm selector can only select defined computations. |
| Directly runtime-configurable | Requested GPU count or IDs, per-device policy, image count, batch size, static assignment, per-device image quotas, streams per GPU | M06. Counts, quotas and assignments must agree. |
| Directly runtime-configurable | CPU thread count, chunk size and unit, static or dynamic scheduling, local aggregation | M08A. Worker count and physical core count are separate. |
| Directly runtime-configurable | Tile assignment, tiles per claim and assignment tracing | M08B. Keep GPU tile scheduling independent of M06 image distribution. |
| Indirectly configurable | Automatic grid size, work per launched thread, contention, resource pressure, residency and opportunities for overlap | Affected by the work domain, distribution, mapping, block size, strategy and queue depth. No target guarantees a hardware outcome. |
| Compile-time configurable | CUDA build inclusion, target architectures, compiler flags, compiled specializations and available kernel variants | CMake and toolchain choices. Runtime selects only variants already built. |
| Derived from configuration | Effective block and grid products, total threads, warps, lane fill, work items, tile area, tails, byte requirements, automatic axes, requested device-list length | Checked calculation from the effective plan, input and queried limits. |
| Derived from configuration | Maximum resident warps, theoretical active warps and occupancy | Hardware and kernel inputs to a capacity estimate. |
| Hardware-dependent | Device identities, model, compute capability, SM count, warp size, dimension and residency limits, register and shared-memory limits, total memory, copy-engine capability, CPU model and cores | Discover on the actual host. Record runtime visibility and physical identity separately. |
| Kernel-dependent | Legal geometries and operations, work unit, static shared bytes, register count per thread, kernel thread limit, required dynamic bytes and permitted maximum | Query the loaded kernel and apply its documented invariants on each target device. |
| Experimentally measured | Free memory at validation time, allocation and transfer times, kernel and wall times, achieved occupancy, overlap, observed device load and correctness | Record method, units and availability. Free memory is a time-dependent observation. |
| Experimentally measured | Throughput, speedup, parallel efficiency, medians and dispersion | Summary statistics and ratios computed from recorded observations. Preserve the inputs and timing boundaries. |

Record Git SHA or source digest, dirty state, OS, compiler and flags, toolkit,
runtime, driver, versions and timestamps as provenance. The number of bins,
RS mask and group width are scientific constants outside the tuning space.

## M04 launch contract

Use the CUDA-enabled binary with `analyze`, `generate` or `verify`.
All legal shapes use the same binary. A CPU-only build explicitly rejects
CUDA requests. The execution report is available on either backend.

| Option | Meaning and validation |
| --- | --- |
| `--backend cuda-naive --device D` | Select one visible runtime ordinal. If omitted for CUDA, use ordinal 0 after discovery and record its identity. The application default remains serial CPU. |
| `--execution-output NEW_JSON` | Export a separate execution record to a fresh path. Enables one warmup and ten measured repetitions by default. Preserve the existing meaning of `--output` for the scientific report or generated image. |
| `--warmup 1..100`, `--repetitions 10..1000` | Enable or customize repeated single-input measurements. Text mode can show them without a file. JSON result mode requires a separate execution output for measurements. Use `--repetitions 1` alone for a single call, with no speedup. With no timing or execution output options the default remains one call. |
| `--geometry 1d` or `2d` | Default linear traversal. Spatial traversal uses independent X and Y coordinates. |
| `--block-dim X[,Y[,Z]]` | Exact thread-block shape. Alternatively use `--threads-per-block T` for `(T,1,1)` or `--warps-per-block P` for `(P × warpSize,1,1)`. |
| `--grid-dim X[,Y[,Z]]` | Exact block counts along each axis. `--num-blocks G` is shorthand for `(G,1,1)`. Both are independent of the block choice. |
| `--grid-mode auto` | Derive each active grid axis from its work extent and block axis. An explicit grid or limit conflicts. An explicit block is allowed. |
| `--grid-mode manual` | Require an exact grid, including a scalar alias. No automatic axis or limit. Preserve legal undersized and oversized grids. |
| `--grid-mode hybrid` | In 1D use `--grid-limit L` to cap the automatic X count. In 2D use `--grid-dim X,auto` or `auto,Y` to fix one axis and derive the other. |
| Kernel overrides | Prefix a launch option with `histogram-`, `rs-`, `fixture-` or `fidelity-`, for example `--rs-grid-dim 3,2`. Only kernels belonging to the command may receive overrides. |

Use positive decimal integers. Omitted trailing axes equal one. X is the
fastest-varying axis. Require Y = Z = 1 for 1D and Z = 1 for 2D in both
`blockDim` and `gridDim`. Reject nonunit Z because a single grayscale
matrix has no third independent coordinate. Keep three components in the
record for future operations. CUDA defines these coordinates in the
[Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html).

An omitted mode means automatic with no grid fields, manual with a complete
grid, or hybrid with a limit or a partially automatic tuple. Infer it within
the winning grid specification. A scalar alias in 2D retains Y = 1.
Use tuples to choose a different aspect ratio. An explicit block and a
manual grid can vary separately, even on a tiny image.

**Default policy.** Start an unspecified block at 256 × 1 in 1D
or 16 × 16 in 2D. Restrict automatic axes to device limits, then halve the
longer axis, rounding up and choosing Y on ties, until the block satisfies
the device and kernel resource checks. If even one thread cannot run, fail.
These are starting choices for reproducibility, with no optimality claim.
For nonempty work compute each automatic grid axis as the smaller of the
device axis limit and `ceil(extent / block_axis)`. Apply the hybrid cap
to X where requested. Compute the ceiling as integer quotient plus a
nonzero-remainder indicator. Never apply this selection to a manual axis.

### Work domains and coverage

| Kernel | Logical extent U × V | M04 baseline and exclusions |
| --- | --- | --- |
| Histogram | W × H pixels | One global 64-bit atomic increment per pixel. All pixels count, including RS tails. |
| RS | floor(W/4) × H groups | One owner per horizontal group starting at (4g, y). For each of the four observed/inverted and positive/negative cases increment exactly one global 64-bit category. Use signed intermediates including −1 and 256. |
| Fixture application | W × H pixels | Preserve the exact M03 host sequence and stage its selection and reference bits. Apply each pixel decision independently. A parallel draw order would change reproducibility. |
| Fidelity | W × H pixels | Compare with the staged trial. Count selected bit errors separately from unexpected pixels, all changes, squared differences and maximum absolute difference. Use exact global integer updates. |

The last two rows specify the CUDA path for the existing M03 operations.
Keep manifest checks, generator state, file I/O and interpretation on the host.
Record host preparation and transfers separately when measuring. Do not send
controlled experiment data to the analyzer. M04 uses global device storage,
ordinary per-thread temporaries, synchronous transfers, one stream and
per-execution allocation. It requests zero dynamic shared bytes. Shared
partials, tuning and overlap belong to M05.

Let `Sx = blockDim.x × gridDim.x`, and similarly for Y. A thread starts at
`x₀ = blockIdx.x × blockDim.x + threadIdx.x` and analogously for Y.

- **1D** visits `i = x₀ + k × Sx` while `i < U × V`. Decode the row and
  column by division and remainder using U, including for the RS domain.
- **2D** visits the Cartesian product of `x₀ + k × Sx < U` and
  `y₀ + j × Sy < V` for independent nonnegative k and j. Address pixels
  with the original row stride W. A single diagonal step would omit work.
- Every in-range coordinate has exactly one starting residue per axis.
  This gives one owner whether the grid is short, exact or oversized.
  Out-of-range threads make no updates. Later cooperative kernels must
  still bring every required participant to each barrier.
- When W < 4, validate the RS request but skip the empty launch before
  division or indexing. Record `no_work`, zero groups and zero launched
  threads and warps. Keep `insufficient_groups` in the analysis result.
  The histogram still runs. For any width the RS tail is `(W mod 4) × H`.

### Matrix inputs

Use `analyze --synthetic DISTRIBUTION --width W --height H` as an
alternative to `analyze --input FILE`. Create one host image first and pass
the resulting pixels through the same analysis service. Make the same
synthetic source available to the serial reference. Reserve `generate`
for M03 controlled trials. Reject mixed sources, unsupported distribution
options, zero sizes, unrepresentable products and insufficient memory.
Square and rectangular images follow the same rules.

| Distribution | Version 1 sample rule, zero-based x and y |
| --- | --- |
| `constant` | `--intensity` in 0…255, default 0 |
| `gradient` | Horizontal floor(255 × x / (W − 1)), zero for W = 1 |
| `checkerboard` | 0 on equal coordinate parities, 255 otherwise |
| `uniform` | Most significant eight bits of the next word |
| `binary` | 255 if the high bit is set, 0 otherwise |
| `skewed` | 255 if the top three bits are all set, 0 otherwise |
| `mixed` | Reorder the seeded uniform raster. Put floor(count/2) occurrences of each value in an ascending prefix. Retain the remaining occurrences in their original relative order, taking the prefix samples from the end of each bin's occurrence list. |

The last four distributions require an unsigned 32-bit `--seed`. Consume
one [mt19937_64](https://eel.is/c%2B%2Bdraft/rand.predef) word per pixel
in row-major order. This stream is independent of M03 test-bit generation.
Record the distribution version, parameters, seed and raster fingerprint.
A fixed workload must be identical across devices, geometries and repetitions.
From M06 keep image count separate from the maximum in-flight batch size.
Preserve input order and record a seed per generated image before scheduling.
Batching and scheduling must not change any sample.

## M05 optimized execution

Select `--backend cuda-optimized` for one GPU. Commands and geometry follow
the [M04 contract](#m04-launch-contract). The [parser](../../src/execution/optimization.cpp)
applies a common option to compatible stages and lets a kernel prefix
override it. A scoped option for the wrong stage, or an option used by
no active stage, is an error. For example, on `analyze` the aggregation
setting targets the histogram and the reduction setting targets RS.
On `verify` the reduction setting targets fidelity. A fixture has no
reduction. M04 and CPU backends reject M05 tuning flags.

### Mapping and aggregation

| Runtime option | Choices and constraints |
| --- | --- |
| `--traversal stride` | Default. `--elements-per-thread E` defaults to 1. One block covers a logical rectangle of width E times block X and height block Y per visit. Linear traversal flattens the work domain first. |
| `--traversal tiled` | Supply both `--tile-width W` and `--tile-height H`. Implies 2D and conflicts with explicit 1D. Omit elements per thread for that stage. Each tile has W × H logical items before clipping. Width counts complete groups for RS. |
| `--aggregation-strategy global` | Accumulate consecutive equal histogram samples in thread-local variables, then issue one global atomic per run. |
| `--aggregation-strategy warp` | Combine participating lanes with equal bin and subgroup keys. The first matching lane atomically adds their population. |
| `--aggregation-strategy block` | Default histogram. Clear block-private shared counters, accumulate locally, then atomically add each nonzero block total to global memory. |
| `--aggregation-strategy partial` | Write one dense row of 256 totals per block. A second kernel sums each column. Only this path accepts `--merge-threads-per-block`, `--merge-num-blocks` and the other 1D `--merge-` launch options. Its 256-bin domain has independent defaults. |
| `--memory-strategy global` or `shared` | Optional histogram selector. Global permits global or warp aggregation. Shared permits block or partial. Without explicit aggregation these choose global or block respectively. |
| `--partial-histograms P`, `--padding D` | Shared histogram replicas per block and extra 64-bit slots per replica. Defaults 1 and 0. Nonzero padding requires P > 1. This changes replica spacing, never bin count. |
| `--reduction-strategy thread` | RS and fidelity accumulate thread-local fields and issue global updates per thread. |
| `--reduction-strategy shuffle` | Default RS and fidelity. Reduce within logical subgroups and publish from one lane per subgroup. |
| `--reduction-strategy shared` | Reduce all fields through a shared tree with one final writer per block to the global atomics. |
| `--subgroup-size S` | 2, 4, 8, 16 or 32 (default). Applies to warp histogram and shuffle reductions. Requires a 32-lane physical warp. |
| `--shared-memory-bytes N` | Positive dynamic bytes per block for stages using shared storage. Omit for the calculated requirement. Explicit larger reservations allow occupancy experiments. |

The [shared host/device traversal](../../include/stegano/execution/traversal.hpp)
assigns logical rectangles to blocks by the two grid strides. Within each
rectangle, thread coordinates visit positions separated by the two block
dimensions. The last rectangle is clipped along each axis. These two
partitions give exactly one owner per item. Automatic grids use the logical
rectangle dimensions in place of block dimensions. A manual grid with
too few threads simply takes multiple passes. Z remains one.

**Scratch limits.** For B threads, the shared histogram uses
`8 × P × (256 + D)` bytes. A shared reduction uses `8 × B × F`, with
F = 12 for RS and 5 for fidelity. Other stages request zero dynamic bytes.
The dense merge additionally needs `8 × 256 × grid_blocks` device bytes
per live histogram. Products and sums are checked before allocation.
An automatic block may shrink to fit the ordinary per-block limit or a
smaller explicit reservation. Explicit block dimensions are preserved.
Larger dynamic reservations require an explicit byte request. The runtime
checks the device opt-in limit including static storage, requests the
[function attribute](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html)
where needed, rechecks the kernel limit and queries residency with the
actual bytes. A zero-residency launch fails.

### Workspace and transfers

| Runtime option | Meaning |
| --- | --- |
| `--host-memory pageable` or `pinned` | Default pageable. Pinned mode stages each stream's input and output in private page-locked host memory. |
| `--transfer-strategy sync` or `async` | Default sync uses one stream. Async requires pinned host memory and uses nonblocking CUDA streams. |
| `--streams S` | Default 1. The workspace bounds S to 1–32 slots. Multiple streams require async transfers. Each stream must receive at least one nonempty row band. |
| `--chunk-rows R` | Optional positive maximum number of whole rows per transfer. Otherwise split the image evenly among S streams with the first remainder bands one row taller. |
| `--buffer-reuse on` or `off` | Default off releases at operation end. On retains capacity across calls to the same backend instance. A new CLI process always starts empty. Both modes reuse slots for successive waves within a call. |
| `--overlap on` or `off` | Default off fences upload and compute phases across streams. On removes those cross-stream fences. Requires at least two asynchronous streams and a device copy engine. |

Each [workspace](../../src/compute/cuda/workspace.cuh) belongs to one device.
The [pipeline](../../src/compute/cuda/optimized_pipeline.cuh) plans both possible
band heights before dispatch. Within a wave, one stream owns each band
from upload through download. Only completed bands contribute to the host
merge. Sums combine by addition and maximum error by maximum. Generation
writes disjoint output slices using a single whole-image M03 decision map.
All streams complete before a slot is reused or the API returns.
A transfer failure invalidates the workspace and prevents publication.

For N pixels in the longest band, the per-slot input and output byte sums
are N + 2,144 for analysis, 3N for generation and 3N + 40 for verification.
Add dense partials only to device storage. Multiply by S for the live
capacity request. A retained workspace can exceed this request. The
execution record distinguishes requested device bytes, reserved capacity,
pinned staging requested, reused slots, and the number of row chunks.
Launches with identical band heights share a record. Multiply work and
thread totals by `instances` for those records. The merge domain is always
256 bins per band.

### Diagnostic timing and occupancy

Both GPU variants record `effective.timing_ms`. The host steady clock
measures workspace setup and the backend compute path, including planning,
trial decisions where applicable, copies, synchronization and host merges.
Device discovery, file I/O, the separate serial comparison and statistical
interpretation fall outside that path. The three CUDA event fields sum
upload, kernel-phase and download intervals across bands. Intervals can
include stream delays and idle gaps. Concurrent intervals can overlap.
These diagnostics belong to the final call. The top-level `performance`
object uses [paired host timings](experiments.md#current-single-input-measurements)
for speedup, with the same interpretation on both sides. A one-shot diagnostic
has `performance: null`.

Each launch records `threads_with_work`, `max_items_per_thread`,
`thread_efficiency` and `load_balance_efficiency`. They follow the [logical
mapping](#dai-pixel-ai-thread), including revisited tiles, clipped edges and
idle threads. They apply per instance. Both efficiencies are null for
`no_work`. These fractions measure neither elapsed time nor warp occupancy.

`achieved_occupancy` remains null in standalone CLI reports. Section 11c
can profile a separate default optimized launch using Nsight Compute,
record the measured and theoretical fractions together in `occupancy.json`,
or explain missing access. A timeline is still required to establish actual
copy/compute overlap. See the [experiment protocol](experiments.md).

## M06 image batches

The [planner](../../src/execution/batch.cpp) assigns whole images to workers.
The [executor](../../src/application/batch_executor.cpp) owns the threads.
Each worker constructs and destroys its own backend on its host thread.
The CUDA path selects its device before workspace construction, following
[NVIDIA device management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html).
There is no GPU-to-GPU transfer. The host checks ownership before starting
threads and stores each result in the preallocated slot for its input ID.

```mermaid
sequenceDiagram
    participant CLI
    participant E as BatchExecutor
    participant A as Worker GPU 0
    participant B as Worker GPU 1
    participant S as AnalysisService
    CLI->>E: Plan and ordered inputs
    Note over E,B: Three images, round-robin, two available slots
    par Worker 0
        E->>A: Assign IDs 0 and 2
        A->>S: Analyze image 0
        S-->>A: CPU-checked result 0
        A->>S: Analyze image 2
        S-->>A: CPU-checked result 2
    and Worker 1
        E->>B: Assign ID 1
        B->>S: Analyze image 1
        S-->>B: CPU-checked result 1
    end
    E->>E: Join all workers
    E-->>CLI: Results in order 0, 1, 2
```

The service is stateless. The diagram shows ordinary transfers. Each CUDA
analysis calls the serial reference on the same raster and must match its
integer counts before the host interprets them.

### Runtime controls

| Selection | Contract |
| --- | --- |
| Source | Select one of `--input-dir DIR` (nonrecursive regular .pgm files, case-insensitive extension, sorted by UTF-8 path), `--input-list FILE` (one UTF-8 path per line, relative to the list, ignoring empty lines), or `--synthetic KIND` with M04 matrix options and `--matrix-count N`. Repeated paths retain separate IDs. Empty collections fail. A count supplied with files must agree. |
| Synthetic images | Preassign random seed `seed + id` before dispatch. Reject unsigned 32-bit overflow. Deterministic patterns retain the same raster for each ID. |
| Backend | `cpu` (default) or `cpu-serial` uses one worker. `cuda-naive` and `cuda-optimized` use the same variant on each selected device. |
| Selection | `--devices 2,0` keeps the supplied order. `--gpu-count N` alone selects visible ordinals 0 through N−1. When combined, the two lengths must agree. `--device ID` is a single-device alternative. The default CUDA device is 0. |
| Identity | Check inventory, compute mode, UUID and PCI bus address before dispatch. Reject repeated ordinals, missing or repeated identities, including logical instances at the same PCI address. Verify the backend UUID again inside its worker. Runtime ordinals can change with visibility settings. |
| Ownership | `--schedule contiguous` (default, alias `static`) gives the first N mod P workers one extra image. `--images-per-device 2,0,5` supplies explicit contiguous quotas in device-list order. They must sum to N. `--schedule round-robin` assigns ID i to worker i mod P and rejects quotas. Idle workers are allowed. |
| Capacity | `--batch-size B` (default 8) limits reserved image slots across **all** workers. A worker reserves a whole group before decoding, then releases it after processing. Job descriptors and ordered results remain in host memory, so total report memory grows with the collection. |
| Device settings | Common options, kernel prefixes, then `--device-ID-option` and `--device-ID-kernel-option` apply in that order. ID is the CUDA ordinal. For example `--device-1-block-dim 16,8 --device-1-rs-block-dim 4,4`. An unselected ordinal or an incompatible effective launch is an error. The merge retains separate geometry. |
| Transfers | Ordinary M04 or M05 transfers handle one image per worker at a time. `--transfer-strategy batched` uses the optimized backend, a single synchronous stream and complete images. It supports pageable or pinned staging and buffer reuse. Combining it with row chunks or multiple streams is invalid. |

With A workers assigned at least one job, the packed group limit is
`max(1, floor(B/A))`. The global capacity still applies if B is smaller
than A. In [execute_packed](../../src/compute/cuda/optimized_pipeline.cuh)
one upload contains all valid rasters in a group. Separate launches retain
each image's dimensions, RS row boundaries and private 268 counters. One
scratch region sized for the largest partial histogram is reused in stream
order. A single download returns the counters for the group. The final group
may be smaller. No padding pixels are added to the scientific inputs.

### Output and failure handling

`batch` defaults to JSON on stdout and supports `--format text` or
`--output NEW_FILE`. The [consolidated report](../../src/io/batch_report.cpp)
uses `steganocuda.batch.v1`. Its `requested` object records original flags.
Each worker records its merged settings, planned and completed IDs,
device identity, elapsed time and CUDA transfer groups. Each group's
`effective.kernels` follows its image ID order. A successful job contains a
standard analysis report. A failure carries a diagnostic and a null result.

An unreadable image fails individually. An invalid launch rejects its transfer
group before launch. A CUDA runtime or agreement failure stops that worker,
marks its outstanding jobs and leaves other workers running. The CLI returns
3 after publishing a partial or failed batch. Invalid selections return 2.
I/O and other fatal errors return 1. No command replaces an existing report.

`gpu_count` counts selected devices. `participating_gpu_count` counts devices
with completed jobs. The host measures `wall_ms` from thread dispatch through
join including backend setup, image input, GPU execution and reference checks.
It excludes directory enumeration, planning and report serialization.
Worker time imbalance is maximum worker time divided by the mean minus one.
It includes idle workers and waiting for slots. Device event durations are
per transfer group. See [M06 validation](colab_workflow.md#validate-m07-on-colab)
for the paired scaling comparison.

## M07 benchmark files

`benchmark --config FILE --output NEW_DIR` accepts `steganocuda.benchmark.v1`.
Use `--algorithm` to choose an existing computation. Bound the candidate prefix,
dispatch time and estimated workload memory with `--max-cases`, `--max-seconds`
and `--max-bytes`. The [schema and examples](../../benchmarks/README.md) specify
how aliases and scopes combine and how the output records limited runs.

### M09 replay and notebook settings

The [notebooks](colab_workflow.md#validate-m09-on-colab) pass `CPU_OPTIONS`
or `LAUNCH` as ordinary arguments for the selected 11a backend. A PGM
supplies its own shape. Synthetic input uses the dimensions and applicable
seed or intensity in that cell. Section 12 uses independent configuration
files. `EXTRA_OVERRIDES` affects only `EXTRA_CONFIG`.

`benchmark --replay DIR/report.json --output NEW_DIR` uses the adjacent
`config.json` and the saved overrides. [The parser](../../benchmarks/sweep.py)
checks the configuration digest, limits and expanded requests before the
driver creates a new output directory. Changing parameters requires a new
`--config` invocation. Device discovery and launch planning run again.
`sources.zip` preserves build inputs. The benchmark records the identity
of the new binary and the source provenance supplied for this run.

## M08A CPU scheduling

Select `--backend cpu-threaded` for `analyze`, `generate`, `verify` and
`batch`. Both the ordinary CLI and benchmarks use the same [parser](../../src/execution/config.cpp).
The serial backend stays the default. CPU scheduling rejects CUDA controls.

| Option | Meaning |
| --- | --- |
| `--cpu-threads P` | 1–256 software workers, default 2. A worker can be idle. Inspect the host topology separately. |
| `--schedule static` | Default. Assign consecutive chunks, distributing the remainder to the first workers. Batch also accepts `contiguous`. |
| `--schedule dynamic` | Workers claim the next chunk ID from one bounded atomic counter. The counter resets for every stage and repetition. |
| `--chunk-size C` | Positive integer, default 4096 elements for single-image operations and 1 image for batch. |

The [scheduler](../../src/execution/cpu_schedule.cpp) starts a fresh team for
each nonempty stage and joins before merging results. A chunk with ID k
covers [kC, min((k+1)C, N)). The [threaded backend](../../src/compute/cpu/cpu_threaded_backend.cpp)
uses pixels for histogram, fixture and fidelity. RS uses complete groups of
four pixels per row. The group index advances to the next row after
`floor(width / 4)` groups. Pixel tails still count in the histogram.
Counts stay local until the merge in worker order. Fixture selection uses
the same serial random stream as CUDA. Workers then process disjoint pixels.

`effective.stages` describes the final call. `chunk_owners[k]` identifies the
worker that processed chunk k. The trace retains up to 4096 entries per stage
and flags truncation. Per-worker counts cover the full input. Empty RS domains
use `no_work`. `wall_ms` per worker runs from gate release on that thread to
completion. `finish_gap_ms` measures the time from its finish to the final
worker's finish. An OS scheduling delay can contribute to this gap.
Stage wall time includes thread startup and joins. `cpu_wall_ms` also includes
local allocation, decision generation and merges. `peak_work_bytes` covers
the private counters and decision map, excluding input/output rasters,
thread stacks and diagnostics.

The [batch executor](../../src/application/batch_executor.cpp) uses one team
for the collection and serial analysis inside each worker. The global
`--batch-size` limit bounds concurrent decoded images independently of C.
Dynamic workers have `planned_ids: null`. Their `claimed_ids` include input
errors and `completed_ids` contain successes. Jobs remain ordered by input ID.
`capacity_wait_ms` records time waiting for a free image slot. `peak_raster_bytes`
counts concurrent decoded pixel buffers from registration to slot release.
Neither memory value estimates process RSS. A direct batch uses the reference
algorithm on each image. The benchmark also compares all raster identities
and counts with a separate serial batch outside the timed interval.

See the [CPU study](experiments.md#m08a-cpu-study) for the two speedup baselines.

## M08B GPU tile scheduling

Use the following command for one analysis and a new execution sidecar.

```sh
./build/cuda/steganocuda analyze --backend cuda-optimized --device 0 \
  --synthetic mixed --width 2049 --height 1027 --seed 42 \
  --traversal tiled --block-dim 32,8 --tile-width 64 --tile-height 16 \
  --tile-schedule dynamic --num-blocks 80 --tiles-per-claim 4 \
  --trace-assignments on --buffer-reuse on --warmup 3 --repetitions 30 \
  --execution-output build/dynamic.json
```

This mode supports single-image `analyze` with `cuda-optimized`, tiled
2D traversal for both kernels, block histogram aggregation, one stream,
pageable host memory and synchronous whole-image transfers. Omitting
`--tile-schedule` preserves the original 2D grid-stride traversal.

| `--tile-schedule` | Grid | Ownership of linear tile IDs |
| --- | --- | --- |
| `per-tile` | Automatic | Block b owns tile b. Each kernel sizes its own grid. |
| `contiguous` | Manual | For N tiles and B blocks each block gets floor(N/B) consecutive tiles. The first N mod B blocks each get one extra. |
| `cyclic` | Manual | Block b visits b, b+B, b+2B and so on. |
| `dynamic` | Manual | Thread 0 claims a ticket t. The block processes IDs from tK through min((t+1)K,N) exclusive. |

Manual grids accept `--num-blocks` or `--grid-dim`. Flatten x first.
Only dynamic mode accepts `--tiles-per-claim K` (positive, default 1).
Every participating block issues a final exhausted claim. The two kernels
have independent counters reset on every call. An empty RS domain launches
no blocks and records no queue attempts.

`--trace-assignments on` enables a separate instrumented pass and control
timings. Use `--execution-output` in the direct CLI. The benchmark driver
collects the record automatically. Tracing defaults to off and supports up
to 1,048,576 tiles and 1,048,576 blocks per kernel. Larger timed jobs can
run without traces subject to device limits. Scheduled kernels leave
analytic thread metrics null. See the [experiment](experiments.md#m08b-scheduling-study)
for block metrics and interpretation.

## Validation and run records

Validate every participating kernel before the first launch. Revalidate
after any change of device, binary, workload or policy.

1. Check build support, requested backend, command, input and active kernel
   names. Reject CUDA options on CPU and unsupported variants on CUDA.
   Treat unknown strategies as errors. Never advertise planned options in
   executable help.
2. Discover runtime devices. Query [device properties](https://docs.nvidia.com/cuda/cuda-runtime-api/structcudaDeviceProp.html)
   and [kernel attributes](https://docs.nvidia.com/cuda/cuda-runtime-api/structcudaFuncAttributes.html)
   on the selected device. Validate each block axis against `maxThreadsDim`
   and each grid axis against `maxGridSize`. Bound the block product by
   both `maxThreadsPerBlock` limits. Check binary compatibility, required
   atomic operations and any kernel geometry restrictions.
3. Validate static and dynamic shared bytes, register pressure and feasible
   block residency. Use the actual loaded kernel, block product and dynamic
   size in the [occupancy API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html).
   Reject zero feasible resident blocks. M05 must check required scratch
   storage, padding and permitted opt-in sizes against both kernel and
   device limits before accepting a requested dynamic allocation.
4. Widen operands before arithmetic. Check products, sums and conversions
   for axes, work extents, strides, offsets, statistics, launch totals,
   allocations and batch capacity against their destination types, including
   64-bit counters, host sizes and CUDA launch components. Stop a stride
   loop before its next addition can wrap. Keep the [M03 squared-error bound](algorithm_traceability.md#uc-02-recovery-and-image-fidelity).
5. Budget live input, output, counters, staging, partials and concurrent
   buffers per device and host. Check [current free memory](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html)
   close to allocation. It can change. Check allocation, copy, launch and
   completion separately and return a failure without fabricated statistics.

For example, a device allowing 1024 threads and a kernel allowing 512 must
reject a requested 32 × 32 block with a message naming the kernel, 1024
requested threads, the limit of 512 and the option to reduce the block.
An unavailable device is an error for an explicit CLI request. A conditional
hardware test can skip with a recorded cause. A benchmark retains a row for
each visited point and an aggregate count and reason for an unexpanded suffix.

### Warps and occupancy

For each **nonempty launch**, let B and G be the products of the three
effective block and grid components, and S the queried hardware warp size.
[Warp membership](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
is block-local. The warp-size field is read-only.

| Quantity | Definition and evidence |
| --- | --- |
| Threads per block, blocks per grid, launched threads | B, G, B × G |
| Warps per block, launched warps | P = ceil(B/S), G × P. Round inside each block. |
| Logical lane utilization | B / (P × S). Counts slots occupied by launched threads, including threads that fail a bounds check. |
| Maximum resident warps per SM | M = floor(maxThreadsPerMultiProcessor / S) |
| Theoretical active warps per SM | A × P, where A is the maximum active blocks per SM from `cudaOccupancyMaxActiveBlocksPerMultiprocessor` |
| Theoretical occupancy | (A × P) / M. A capacity estimate for sufficient work. A small grid can leave SMs idle. |
| Achieved occupancy | Only from a compatible profiler for that kernel and run. Record tool, metric, scope and units. Otherwise store null and a reason. See [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html). |

If S = 32, requesting 1, 4, 8 or 16 full warps requests 32, 128, 256 or
512 threads, subject to resource checks. A manual 33-thread block uses two
warps with logical lane utilization 33/64. Three such blocks launch 99
threads and six warps. No device performance has been inferred from this
example. The count of active lanes during execution requires measurement.

### Evidence per execution

The [execution JSON writer](../../src/io/execution_report.cpp) emits
`steganocuda.execution.v1` when given `--execution-output NEW_JSON`.
`requested` preserves explicit CLI strings, `workload` identifies the
input, and `effective` holds the backend, device and per-kernel plans.
The serial reference has a null device and an empty launch list.
`comparison.status` is `reference` for CPU and `passed` after exact GPU
agreement. A verification mismatch against a modified trial can still
agree with the reference. The top-level status describes that trial outcome.
For an empty RS domain the grid and occupancy are null and both launch
totals are zero. `driver_api_version` is the CUDA driver API level. See
`environment.txt` for the installed driver release and compiler version.

The notebook run directory provides source provenance, environment and
JUnit results. Failed calls report a diagnostic and no successful sidecar.
M07 stores benchmark cases in `report.json`. For M08B, inspect
`measurement.effective.assignment_traces` separately from `measurement.samples`.

| Record | Required fields when applicable |
| --- | --- |
| Identity and workload | Run, job, repetition and kernel IDs, source and binary provenance, scientific method versions, dimensions, element and group counts, distribution, seed, input identity, batch size |
| Requested configuration | Original flags, source of each setting, scopes, automatic markers, exact manual values, selected policies and resource budgets |
| Effective configuration | Actual backend and device, normalized block and grid triples per kernel, resolved strategy, calculated launch and warp quantities, dynamic bytes, automatic choices and reasons |
| Capabilities | Host CPU and core counts, GPU identity and model, compute capability, SMs, warp size, memory, device limits, kernel thread limit, registers per thread, static shared bytes and occupancy inputs |
| Outcome | Execution status and reason, reference identity, exact count comparison, floating differences and validity states. Separate unavailable hardware, unsupported settings, skipped work, execution failure and numerical mismatch. |
| Measurements | When collected, initialization, allocation, host preparation, H2D, kernels, D2H, synchronized compute and end-to-end times, throughput, speedup and scaling. Follow the [timing protocol](experiments.md#timing-boundaries). |

Keep an execution record separate from the scientific JSON and the M03
manifest. Join records by run and input identity. Label observations,
derived fields and estimates explicitly. Record unavailable values as
JSON null with a status. Preserve launch counts of zero for empty domains
and leave occupancy unavailable there. A missing comparison is unverified.
Only a passed comparison can enter a speedup calculation.
