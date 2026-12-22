# SteganoCUDA · Compare configurations

Use `benchmark` to answer one question at a time. For example, how does analysis time change when a block grows from 128 to 256 threads with a fixed grid? The program records both the request and the launch the GPU can execute.

## Quick start

Build in [Release](../README.md#1-quick-start) with Python 3.9 or later available during CMake configuration.
The benchmark driver needs only the Python standard library. The executable calls the scripts in this directory using paths detected by CMake. Reconfigure after moving the project.

Run from the repository root and choose a new output directory.

```sh
./build/cpu/steganocuda benchmark --config benchmarks/configs/smoke.json --output results/benchmarks/first-run
```

Use the CUDA executable to include GPU cases. In Colab, [section 12](../notebooks/SteganoCUDA_Colab.ipynb) chooses the build after the tests.

| Configuration | What it measures |
| --- | --- |
| [smoke.json](configs/smoke.json) | Six requests on 37 × 11 matrices. Two CPU reference cases are available in CPU mode. Expect five measured cases and one duplicate on a T4. |
| [comparison.json](configs/comparison.json) | 72 M07B requests across four backends, nine sizes and two distributions. |
| [scheduling.json](configs/scheduling.json) | 36 M08B requests across four tile assignment strategies on one GPU. |
| [scaling.json](configs/scaling.json) | 45 CUDA requests varying sizes, distributions, grids, blocks, tiles, memory, streams and batch assignments. Two-device cases are `unavailable` on one GPU. |
| [cpu-threaded.json](configs/cpu-threaded.json) | 16 CPU configurations with one or two workers on one 1025 × 513 matrix and a batch of seven 257 × 129 matrices. |

Use the smoke test to check the workflow. For the paper, keep the host and code revision fixed and choose representative inputs. Inspect the effective launches before attributing a change to any one parameter.

## GPU scheduling (M08B)

[Colab section 12c](../documents/guides/colab_workflow.md#validate-m08b-on-colab) and the command below run the same study.

```sh
./build/cuda/steganocuda benchmark --config benchmarks/configs/scheduling.json --output build/run-m08b
```

[scheduling.json](configs/scheduling.json) fixes the image at 2049 × 1027 and the thread block at 32 × 8.
`scheduling.tiles` lists dimension pairs, `chunks` lists tiles per dynamic claim and `blocks` sets the persistent block count. Hold other factors fixed within each comparison.

| Factor | Values |
| --- | --- |
| Image | `constant` at intensity 0, `uniform` and `mixed` with seed 42 |
| Tile | 64 × 16 or 128 × 32 elements. An element is a pixel for the histogram and a four-pixel group for RS. |
| Policy | `per-tile`, `contiguous`, `cyclic`, `dynamic` with K = 1, 4, 16 |
| Resources | One GPU, 80 persistent blocks or one block per tile, one stream, buffer reuse, shared histogram and shuffle reduction. |
| Measurements | Three warm-ups and 30 repetitions per case. The driver rotates the six variants between groups. |

In `scheduling.csv`, select `policy=dynamic` and fix tile size and distribution. Compare the three `chunk` rows. To study tile size, hold K fixed.

- `speedup_vs_contiguous` and `speedup_vs_cyclic` divide the static median by the dynamic median on the same GPU, including transfers. `speedup` in `cases.csv` retains the serial CPU to GPU ratio.
- `wall_delta_vs_…_ms` subtracts static time from dynamic time. Positive values indicate a slowdown. Check `histogram_ms_median` and `rs_ms_median` to locate it, then Q1, Q3 and IQR for dispersion.
- `blocks.csv` includes idle blocks. Find the owner of tile *i* in `owners[i]` under `cases[].measurement.effective.assignment_traces[]` in `report.json`. Each trace describes one diagnostic launch per kernel.
- `controls.csv` holds durations of control kernels without pixel reads. The `*_control_delta_vs_*_ms` columns estimate differences in assignment cost. Keep those estimates separate from production timings.
- `samples.csv` contains 1,080 measurements and `kernels.csv` lists the effective plans. Each distribution and tile size yields three SVGs for time, speedup and work per block. For custom grids above 512 persistent blocks, plot workload from the full CSV.

Look for `scheduling.status = passed` in the report. An absent baseline leaves its ratio blank.
This study requires CUDA. CPU builds report the cases as `unavailable`.
See the [CLI options](../documents/guides/execution_configuration.md#m08b-gpu-tile-scheduling) to try one case.

## M07B comparison

One GPU suffices for the full comparison. Use the same Release CUDA build for all backends.

```sh
./build/cuda/steganocuda benchmark --config benchmarks/configs/comparison.json --output build/run-m07b
```

In Colab set `MODE = "cuda"` in section 01 and enable `RUN_COMPARISON` in **12b**.
The CPU build runs 36 CPU cases and marks 36 CUDA requests `unavailable`. It omits GPU curves.

### Read the comparison

1. Inspect `comparison.status` in `report.json`. A value of `passed` confirms that all four backends completed the comparison. `cpu_only` denotes a CPU run and `incomplete` indicates partial coverage. Either processor can win a valid comparison.
2. Each `comparison.csv` row identifies a distribution, side length and `raster_id`. Columns ending in `_id` refer to cases and samples through `run_id` and `id`. Times are in milliseconds. Timing curves show medians and Q1–Q3 on logarithmic axes.
3. In `break-even.csv`, read `transitions`. A `gain` crosses from ≤ 1× to > 1× and a `loss` crosses back. Endpoints are consecutive tested side lengths in pixels. `ties` lists observed equalities. Missing points break the curve.

| Ratio | Numerator / denominator, both medians |
| --- | --- |
| `threaded_vs_serial`, `naive_vs_serial`, `optimized_vs_serial` | Serial CPU measured in the same series / variant |
| `naive_vs_threaded`, `optimized_vs_threaded` | Threaded CPU / CUDA variant |
| `optimization_speedup` | Naive CUDA / optimized CUDA, from host input to host result |
| `kernel_optimization_speedup` | Naive CUDA / optimized CUDA, kernels only |

A value above one favors the denominator. The `serial` case supplies an independent curve.
For speedups over serial CPU, use the variant's `*_paired_cpu_ms` column.
Phase plots separate allocation, host-to-device (H2D) copies, kernels, device-to-host (D2H) copies and overall time.
Intervals may overlap and medians are not additive.

`first_faster_side` gives the first measured side with a win.
`sustained_from_side` requires a win through the last side across at least two distinct sizes.
Both fields stay blank for incomplete curves. `always_faster` and `no_win` indicate no observed crossing.
With `multiple_crossings`, inspect every reversal. Repeat near the endpoints before proposing a threshold in the paper.

### Refine the experiment

Copy [comparison.json](configs/comparison.json) and change `comparison.sides`, for example to `[128, 160, 192, 224, 256]`.
Choose at least two distinct, increasing positive sides. Each side generates one square image per distribution.
Options are `uniform`, `binary`, `skewed`, `gradient`, `checkerboard` and `constant`. The first three use `comparison.seed`.
The four cases hold each backend's parameters fixed across sizes. The driver rotates backend order across inputs.

In this dedicated `analyze` mode, the CLI can override limits, `--warmup` and `--repetitions`.
Use the regular `sweep` in [scaling.json](configs/scaling.json) to study launch policies.
Keep the run IDs and original configuration as described in the [protocol](../documents/guides/experiments.md#m07b-crossover-study).

## Design an experiment

Save this example as `benchmarks/configs/threads.json`. It fixes the matrix, seed, 128 blocks and backend.

```json
{
  "schema": "steganocuda.benchmark.v1",
  "limits": {"max-cases": 8, "max-seconds": 90, "max-bytes": 134217728},
  "defaults": {
    "algorithm": "analyze", "backend": "cuda-optimized",
    "synthetic": "uniform", "width": 1024, "height": 1024, "seed": 42,
    "warmup": 2, "repetitions": 10
  },
  "cases": [
    {
      "id": "threads",
      "options": {"num-blocks": 128},
      "sweep": {"threads-per-block": [128, 256, 512], "warps-per-block": [4]}
    }
  ]
}
```

On a GPU with 32-thread warps, the fourth case matches the first.
To compare different block shapes with the same thread count, choose `"geometry": "2d"`, a fixed grid such as `"grid-dim": "16,16"` and `"sweep": {"block-dim": ["16,16", "32,8"]}`. Both shapes remain distinct.

### Configuration rules

- Supply `schema` and a nonempty `cases` array. Each case needs a unique `id` of 1–60 ASCII letters, digits, hyphens or underscores. `options` holds fixed values. Without `sweep` a case represents one explicit configuration.
- Use [CLI option names](../documents/guides/execution_configuration.md) without `--`. Values are strings or numbers. Paths are relative to the working directory. Entries in `input-list` are relative to the list.
- `sweep` contains arrays of alternatives. The last axis varies fastest in the Cartesian product. Within a scope, `block-dim`, `threads-per-block` and `warps-per-block` share one axis. Likewise `grid-dim`, `num-blocks` and `grid-limit`. Conflicting fixed aliases or repeated JSON keys invalidate the file.
- Precedence increases from application defaults through `defaults`, `options`, `sweep` and CLI arguments. A new block or grid replaces the entire selection, including subordinate scopes. The `merge` kernel has independent dimensions. Use `--warmup 3 --repetitions 20` to change series length. CLI limits override `limits`.
- A case's `repeat` intentionally repeats **the entire series**. ID `threads.2.1` denotes combination two, series one. Each series excludes 1–100 warm-ups and measures 10–1,000 repetitions. Defaults are one and ten.
- `algorithm` selects `analyze` (default), `generate`, `verify` or `batch`. The default backend is `cpu`. For `generate` use `input`, `rate` and `seed`. The trial stays in memory. For `verify` use `cover`, `input` and `manifest`. For `batch` use `input-dir`, `input-list` or synthetic matrices with `matrix-count`. The driver manages the outputs.

### From configuration to samples

```mermaid
sequenceDiagram
    participant U as Terminal or Colab
    participant C as C++ CLI
    participant D as Python driver
    participant R as Serial CPU
    participant G as CUDA backend
    U->>C: steganocuda benchmark
    alt New run
        C->>D: --config FILE and options
        D->>D: Expand cases and apply precedence
    else Replay
        C->>D: --replay DIR/report.json
        D->>D: Check config.json and reconstruct requests
    end
    D->>C: Resolve request with actual inputs and limits
    C-->>D: Device and kernel plans
    alt Plan already measured
        D->>D: Record request and duplicate_of
    else New CUDA plan
        D->>C: Recheck plan and start series
        loop Warm-ups and repetitions
            C->>R: Reference on the same input
            C->>G: Compute through host result
            C->>C: Compare outside timing intervals
        end
        C-->>D: Verified samples or reason for exclusion
    end
    D-->>U: New directory with config, results, CSV and plots
```

This diagram follows one CUDA case. Replay resolves the plan again on the available hardware and checks data identity.
The [runner](../src/application/benchmark_runner.hpp) alternates CPU and GPU order across pairs.
[sweep.py](sweep.py) expands the configuration. [benchmark_point.cpp](../src/cli/benchmark_point.cpp) calls the normal parser and CUDA planner.
[run.py](run.py) detects equivalent cases within a run using workload, method, hardware, effective plan, timing policy and series number.
[report.py](report.py) exports results. Python execution is outside the timing intervals.

## Threaded CPU

```sh
./build/cpu/steganocuda benchmark --config benchmarks/configs/cpu-threaded.json --output build/m08a
```

Compare rows at the same `p` and `chunk` first. If `dynamic` reduces imbalance but increases time, vary only chunk size to investigate queue overhead. CSV times are in milliseconds. Use medians from the same row.

| Field | Formula | Question |
| --- | --- | --- |
| `speedup` | `cpu_ms / wall_ms` | How much faster is this than the serial implementation? |
| `strong_scaling_speedup` | `one_worker_ms / wall_ms` | How much faster are p workers than one? |
| `parallel_efficiency` | `strong_scaling_speedup / cpu_threads` | What fraction of linear speedup was observed? |

Timing includes startup, assignment, waiting and aggregation.
The one-worker reference keeps all other settings and data fixed. For p = 1 the same measurement is reused.
See `cpu_stages` in `samples.csv` for single-image assignments or `workers` for batches.

To compare **different image sizes in one batch**, use a JSON file like this. Choose `input-dir` for a PGM folder or `input-list` with one path per line to fix the order.

```json
{
  "schema": "steganocuda.benchmark.v1",
  "defaults": {"backend": "cpu-threaded", "algorithm": "batch", "input-dir": "tests/fixtures"},
  "cases": [{"id": "mixed", "sweep": {"cpu-threads": [1, 2], "schedule": ["static", "dynamic"], "chunk-size": [1, 2]}}]
}
```

## Read the results

| File | Contents |
| --- | --- |
| `config.json` | Exact copy of the input configuration. Keep it beside the report for replay. |
| `report.json` | Schema `steganocuda.benchmark-report.v1`, source, build, host, limits, configuration, requests and provenance, plans, results, counts and plots. |
| `cases.csv` | One row per visited request with status, reason, duplicate reference, medians and quartiles in ms, images/s, pixels/s, speedup and efficiency. |
| `samples.csv` | One row per verified repetition with host time, allocation, H2D and D2H transfers, kernels and batch worker details. |
| `kernels.csv` | Final repetition launches, image groups, effective dimensions, work and theoretical occupancy. `instances` counts identical bands when present. |
| `*.svg` | Separate plots by operation and timing scope. Lines span Q1–Q3. The 1× line marks parity. Only verified ratios appear. |

Join tables using `run_id` and `id`. Missing values appear as blank CSV cells and JSON `null` or inapplicable fields.
For a Colab snapshot, the notebook passes `--source-sha256` and `--source-dirty true|false` after verifying the ZIP.
For a checkout, the driver records the Git revision and working tree state.

**Timing.** `compute_wall` starts from host-resident data and includes copies and interpretation.
For batches, `pipeline_wall` includes reading or generation, worker startup and waiting, and JSON serialization in memory.
Numerical comparisons take place outside the timed interval. `setup_ms` and `preparation_ms` describe initial work.
CUDA phases summed over streams or workers can overlap. Use medians of `wall_ms` and `cpu_ms` for speedup.

- `speedup` divides the serial CPU median by the variant median for the same operation.
- For CUDA, `strong_scaling_speedup` divides the one-GPU median by the p-GPU median at fixed work. `parallel_efficiency` divides this ratio by p. The [batch runner](../src/application/batch_benchmark.cpp) requires at least two active physical GPUs with equivalent settings and measures the reference on the first device. The thread efficiencies in `kernels.csv` describe logical work distribution.

### Replay a benchmark (M09)

Each M09 output directory contains the original `config.json` and a `report.json` with the CLI options, their origins and effective limits.
Try this example from the repository root with a CPU build.

```sh
./build/cpu/steganocuda benchmark --config benchmarks/configs/cpu-threaded.json --max-cases 4 --repetitions 20 --output build/first
./build/cpu/steganocuda benchmark --replay build/first/report.json --output build/replay
```

This produces two independent series of 80 samples. Both list the 12 cases beyond the limit in `omitted`.
Run IDs and timings differ. `replay_of` records the prior run ID and report SHA-256.
Use `--config` to change parameters. With `--replay` you can set only a fresh destination and **current source** provenance via `--source-sha256` and `--source-dirty`.

Keep both JSON files together. The driver checks configuration bytes, rebuilds requests and queries the hardware again.
Replay starts at the first case, even after a timeout. Restore external inputs at their original paths.
If a raster differs from a prior valid measurement, the case receives `mismatch` and stays out of the plots.
Pre-M09 archives also need the original configuration with the matching SHA-256.

### Limits and outcomes

By default the driver visits up to 64 requests including duplicates (configurable up to 10,000), allows 120 seconds for the processes and estimates up to 512 MiB of concurrent data per case.
The configuration is limited to 1 MiB and batches to 4,096 images. The product is checked in 64 bits before starting.
A timeout can interrupt an active point. Final export falls outside the time budget.
`max-bytes` estimates rasters, results, buffers, staging and kernel memory. It excludes the CUDA context, interpreter and system memory.
Inspect `omitted` for unvisited requests.

| Status | Meaning |
| --- | --- |
| `passed` | Valid measurement included in the series |
| `duplicate` | Equivalent request |
| `unavailable` | Missing resource |
| `unsupported` | Unsupported combination |
| `skipped` | Limit reached |
| `failed` | Execution error |
| `mismatch` | Results disagree |

Only `passed` enters a series. A CPU reference alone has no speedup.
Exit code 0 requires at least one valid measurement and no errors or mismatches.
Code 2 indicates invalid arguments, configuration or destination.
Code 3 indicates no valid measurement, an error or a mismatch.
Check individual statuses and omissions even with exit code 0.
