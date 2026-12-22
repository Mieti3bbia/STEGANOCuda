# SteganoCUDA on Google Colab

## Which notebook should I open?

Use **one** notebook per run. Both follow the same build, validation and
benchmark cells from section 07 onward.

| Notebook | Sections 05 and 06 |
| --- | --- |
| [Standalone](../../notebooks/SteganoCUDA_Standalone.ipynb) | Run all the source cells. The notebook verifies the embedded files and writes them to a new directory. No repository connection or source upload is required. |
| [GitHub](../../notebooks/SteganoCUDA_Colab.ipynb) | Download the public branch or select an accessible commit. The source settings below also support manually extracted snapshots. |

## Analyze one image (default)

Leave `WORKFLOW = "image"` and `MODE = "auto"` in section 01 and run all cells.
Section 06b builds only the CLI. In 06c select `upload` for one browser upload,
`path` for a runtime file, or `example` for the 5 × 6 fixture. Rerun just
06c to change the image, backend, threads, grid or scheduling policy.

Pillow decodes the first frame, applies EXIF orientation and converts to 8-bit
grayscale. Conversion may change the original LSBs. The CLI receives a temporary
PGM and returns its analysis and effective launch parameters on stdout.
The uploaded copy and PGM are removed on exit. A file selected by path is
read-only. Clear visible cell outputs before sharing. Sections 07–13 remain
inactive and no benchmark, results directory or download is started.

For a local check with Pillow installed, run `python scripts/test_notebook.py build/cpu/steganocuda`
from the repository root after building the CPU CLI and regenerating both notebooks.

## Reproduce the experimental workflow

**For all validation instructions below, set `WORKFLOW = "experiments"` in 01.**
Both notebooks require a Linux runtime with Python, Bash, CMake, CTest and a C++17
compiler. CUDA validation also needs `nvcc` and a compatible device. Choose
`MODE` in section 01, run all cells and check `export.json` in section 13.
Section 06a displays the selected file from the source tree used by CMake.
Use `SHOW_SOURCE = "naive"`, `"optimized"` or `"scheduling"`.

### Keeping the two versions in sync

Edit the original source files and the GitHub notebook. From the repository
root, regenerate the standalone copy with Python 3.9 or newer.

```sh
python scripts/make_standalone.py
python scripts/make_standalone.py --check --package
```

The generator includes build files, headers, implementations, tests, two
binary PGM fixtures and benchmark drivers and configurations. It preserves
binary fixtures byte for byte and normalizes text line endings to LF.
It omits reference materials, user data, build products and notebook outputs.
Use `--check` to detect an outdated notebook. The optional `--package`
flag creates `build/SteganoCUDA-Submission.zip` with just the two notebooks.
Clear the GitHub notebook's outputs before packaging.

The standalone ID is the SHA-256 of the deterministic `sources.zip` saved
with the results. It records `source=snapshot`, `commit=null` and `dirty=true`
because it cannot certify a clean Git checkout. The GitHub ID is the selected
commit. To reproduce the same inputs later, retain the standalone notebook
with the results and pin the published commit in the GitHub version.

The checkout instructions below apply to the GitHub version. For the
standalone version use the embedded cells in place of checkout and fetch.

The local Windows checkout is the source-editing workspace. Colab provides a
separate temporary Linux filesystem, even when the notebook is open in VS Code.
An edited local file reaches that runtime only through an authorized Git
revision or a source snapshot.

## 1. Prepare the source

Edit the project locally in VS Code with Codex. Review the working tree and
test the changes with CMake and CTest. Commit and push only with authorization.
Review permissions for any papers and course materials before sharing them.
The build has no dependency on the reference collection.

Use `git status --short --branch` and `git rev-parse HEAD` to identify a clean
revision that is available on the selected remote branch. A local SHA cannot
identify uncommitted changes. The [validated M03 snapshot](algorithm_traceability.md#m03-colab-validation)
includes `generate` and `verify`. Select a revision containing those commands
or use the matching source archive. Follow the [M09 validation steps](#validate-m09-on-colab)
for the current notebooks. Older milestone instructions describe their original snapshots.

## 2. Connect and configure

Open [SteganoCUDA_Colab.ipynb](../../notebooks/SteganoCUDA_Colab.ipynb) in the
[Colab browser](https://colab.research.google.com/) or connect a Colab kernel
through the [VS Code extension](https://github.com/googlecolab/colab-vscode/wiki/User-Guide).
Choose a CPU runtime for the initial check or a GPU runtime for CUDA work.
Run the sections in order after reviewing the settings.

| Setting | Meaning |
| --- | --- |
| `REPO_URL` | `https://github.com/Mieti3bbia/STEGANOCuda.git` by default |
| `BRANCH` | Select a trusted branch. The initial setting reflects the inspected local branch, `main`. |
| `COMMIT_SHA` | Full 40-character commit for repeatable runs. An empty value selects the fetched branch tip. |
| `CHECKOUT` | Source root, initially `/content/STEGANOCuda` |
| `BUILD_ROOT`, `RESULTS_ROOT` | Separate absolute locations outside the checkout. Each run uses its own subdirectories. |
| `MODE` | `cpu` builds CPU only. `auto` adds CUDA if nvcc works and the driver reports a GPU. `cuda` requires CUDA compilation as well as CPU. |
| `BUILD_TYPE` | `Release` or `Debug`. Use Release for future measurements. |
| `CUDA_ARCHITECTURES` | Optional compiler-supported list separated by semicolons. Empty selects native with a driver-visible GPU or the compiler default otherwise. |
| `EXPORT_DIR`, `DOWNLOAD` | Optional persistent directory. Colab requests a download by default. If blocked, download the ZIP from the printed path in the Files panel. |

Keep the checkout, build trees and input data on local runtime storage.
If using Drive, mount it yourself and use it for persistence after the run.

## 3. Inspect and synchronize

Sections 02–04 check the host, CPU allocation, RAM, Git, compiler, CMake,
CTest, NVIDIA driver and CUDA compiler. A driver's reported CUDA support
does not identify the installed toolkit. Inspect `nvcc --version` separately.

Sections 05–07 initialize a sparse clone when the directory is absent.
The clone requests `scripts/`, `include/`, `src/`, `tests/` and `benchmarks/`
plus root files. An existing clean checkout is reused. The notebook verifies
the repository root and origin, fetches the selected branch and resolves the
requested SHA. A pin must be reachable from the fetched branch. If the
revision changes, the notebook uses a detached checkout with protection
for ignored files. It checks the clean HEAD before each script or CLI command.
A failed fetch, unexpected origin or dirty tree stops execution.

If the checkout contains edits, preserve them and choose a new `CHECKOUT`.
Do not reset or discard files. When changing source, mode or architecture,
rerun from section 01 to avoid mixing state. Every run creates a fresh build
directory and records its source identity in `metadata.json`.

### Private access and snapshot mode

Configure authorized authentication through Git outside the notebook.
Never put access tokens in cells, URLs, logs or outputs. If the runtime
cannot authenticate, manually supply an authorized source archive containing
`CMakeLists.txt`, `scripts/`, `include/`, `src/`, `benchmarks/` and `tests/`. Preserve
both `.pgm` fixtures as binary and the shell scripts with LF endings.

1. Record the original commit and dirty status when preparing the snapshot.
   Record the archive SHA-256 if the source differs from the commit. Verify
   the digest against the transferred archive before extracting it.
2. Extract into a separate directory without Git metadata. Set `SOURCE` to
   `"snapshot"` and `CHECKOUT` to the directory containing `CMakeLists.txt`.
3. Supply `COMMIT_SHA` or `SNAPSHOT_SHA256` and set `SNAPSHOT_DIRTY` to
   `True` or `False`. These values are operator-supplied. The notebook skips
   Git operations and cannot attest to the original repository state.

Use a clean pinned checkout for measured comparisons. A dirty snapshot is
suitable for local development and correctness checks.

## Validate M09 on Colab

1. Pick the standalone notebook or a GitHub revision containing
   `scripts/evidence.py` and `tests/integration/replay.py`. Select one GPU,
   set `MODE = "cuda"` and keep `BUILD_TYPE = "Release"`. Use **Run all**.
   The full CPU path also works with `MODE = "cpu"`.
   For a single GPU, check for `Driver-visible GPUs: 1` in section 03
   and a working `nvcc` in section 04. With `MODE = "auto"` the notebook
   can [complete a CPU-only run](algorithm_traceability.md#m09-colab-cpu-validation)
   when `nvcc` is unavailable. If `metadata.json` shows `build_cuda: false`,
   keep that ZIP for CPU results. To validate CUDA, select a GPU runtime,
   set `MODE = "cuda"` in section 01 and rerun the notebook from the start.
2. In section 10 expect 26 CPU passes. On a single GPU expect five
   additional passes and a skip for `cuda.multi_gpu`. A missing required
   CUDA test leaves the run unverified. Section 07 resets the run ID.
3. Keep the 11a defaults for the three-backend check. To study a specific
   image instead, set `MATRIX_PGM = "tests/fixtures/analysis.pgm"`. To
   investigate CPU chunks, set `MATRIX_BACKEND = "cpu-threaded"` and adjust
   `CPU_OPTIONS`. Repeat 11a through 13 after a change. The PGM supplies
   its dimensions. `matrix.json` records the options and raster identity.
4. Section 12 measures the smoke cases twice, first from the configuration
   and then by replaying the saved request. They get separate run IDs.
   On one GPU expect five measured cases and one duplicate in each series.
   On CPU expect two measured cases and four unavailable. The 16 M08A
   cases run in either mode. `EXTRA_CONFIG` and `EXTRA_OVERRIDES` add an
   independent campaign. The optional scaling sweep remains off by default.
5. Leave `RUN_COMPARISON` and `RUN_SCHEDULING` enabled for the full check.
   With CUDA, section 12b measures 72 cases and 12c measures 36. With
   CPU only, 12b measures 36 and identifies the other 36 as unavailable.
   Section 12c requires one tested GPU. A disabled study is `not_requested`.
6. Save the ZIP from 13. Check `complete`, `missing` and `integration_validation`
   in `export.json`. Under `integration.campaigns` check `exceptions`, `omitted`,
   `speedup_status` and `scaling_status`. The profiler and sanitizer have
   separate statuses in `occupancy.json` and `m05-agreement.json` when applicable.
   Each successful benchmark entry in `commands.jsonl` records the SHA-256
   of its report to detect a file copied from another invocation.
   Keep incomplete diagnostics for troubleshooting. A completed workflow
   can include unavailable hardware and explicitly disabled studies.

### Check and replay a downloaded run

From the matching local project run `python scripts/evidence.py run.zip`.
The verifier reads the archive in place. It checks the file inventory,
byte counts, SHA-256 digests, test results, configuration expansion, case
coverage, sample order and timing ratios. An incomplete archive exits with
an error. The manifest checks consistency within the archive. Keep a
separate trusted copy of the source ID for provenance.

To reproduce a trusted run without Git, use a fresh directory on Linux
containing your `run.zip` and the following commands. This example rebuilds
the CPU version. For a CUDA run replace both `--cpu` options with `--cuda`,
specify `--cuda-architectures native` on the build command and select
`./build/cuda/steganocuda`.

```sh
python3 -m zipfile -e run.zip evidence
python3 -m zipfile -e evidence/sources.zip project
cd project
bash scripts/build.sh --cpu --release
bash scripts/run_tests.sh --cpu --release
folder=$(python3 -c 'import json; print(json.load(open("../evidence/export.json"))["benchmark_folder"])')
digest=$(python3 -c 'import hashlib; print(hashlib.sha256(open("../evidence/sources.zip", "rb").read()).hexdigest())')
./build/cpu/steganocuda benchmark --replay "../evidence/$folder/report.json" --output build/replayed --source-sha256 "$digest"
```

Use `cpu_threaded_folder`, `comparison_folder` or `scheduling_folder` to select
another recorded experiment. Recreate external input files and paths before
replay. `commands.jsonl` is a record of the original arguments, working
directory and exit codes. Commands can reference temporary paths in the old
runtime. [Replay](../../benchmarks/README.md#replay-a-benchmark-m09) uses
the current executable and replans on the current hardware.

## Validate M08B on Colab

One CUDA GPU suffices. For the prepared snapshot open
`build/SteganoCUDA-M08B-Validate.ipynb` and select **Run all**. When
prompted, upload the matching `build/SteganoCUDA-M08B-<sha256>.zip`.
The first cell checks the archive digest. For a Git checkout use the
[project notebook](../../notebooks/SteganoCUDA_Colab.ipynb) with the matching
revision, `MODE = "cuda"` and `DOWNLOAD = True`.

1. Start section 07 once. In 10 expect 25 CPU passes and five CUDA
   passes including `cuda.tile_schedule`. With one GPU `cuda.multi_gpu`
   is skipped. CPU mode records M08B as `unavailable`.
2. Leave section 11a unchanged for the standard regression checks.
   To examine a single queue instead, replace LAUNCH with the commented
   M08B dictionary. Section 11b optionally runs Compute Sanitizer on
   `test_optimized` and `test_tile_cuda`.
3. Keep the smoke and CPU studies in 12. Execute 12b with
   `RUN_COMPARISON = False` to skip the independent M07B run. In 12c
   use `RUN_SCHEDULING = True`. The [fixed study](../../benchmarks/configs/scheduling.json)
   has its own 20-minute budget. Section 12c displays three example plots.
4. Download the **results ZIP** in 13. Check `export.json` for
   `complete: true`, `missing: []`, `gpu_validation: passed` and
   `scheduling_validation: passed`. `comparison_validation: not_requested`
   and `multi_gpu_validation: unavailable` are expected with these settings.
5. Open the directory named by `scheduling_folder`. Require 36 passed
   cases, 1,080 samples, 72 kernel records, 14,874 block records, 2,160
   control samples, 18 SVGs and no omissions. Use the
   [analysis protocol](experiments.md#reading-the-scheduling-results).

To repeat M08B while the runtime is connected, rerun **12c and 13**.
If a test fails, preserve section 13 diagnostics. Repeating section 07
creates new directories and requires a fresh build and tests.

## Validate M07B on Colab

The current [M09 workflow](#validate-m09-on-colab) retains the M07B
study in 12b. Enable `RUN_COMPARISON` and run 12c with
`RUN_SCHEDULING = False` to focus on M07B. The following test counts
refer to the original M07B revision and matching source archive. The
prepared `build/SteganoCUDA-M07B-Validate.ipynb` starts with an upload cell
that checks the exact SHA-256 of `build/SteganoCUDA-M07B-<sha256>.zip`.

1. Select a GPU runtime, open the prepared notebook, run all cells and
   select the source ZIP when prompted. Keep `MODE = "cuda"` for all four
   backends. `MODE = "cpu"` collects the CPU curves only.
2. Section 10 expects 23 CPU tests including `cli.comparison`,
   `cli.benchmark`, `execution.cpu_threaded` and `cli.cpu_threaded`.
   With one usable GPU expect four CUDA passes and one skip named
   `cuda.multi_gpu`. With two suitable physical devices expect five passes.
3. Keep the default matrix settings in 11a. Section 11d checks seven
   images with seeds 42–48 and four live slots. Review CPU agreement and
   the per-worker ID lists. With two GPUs, round-robin yields [0,2,4,6]
   and [1,3,5]. The notebook uses the pair identified in the hardware test.
4. Run section 12 with `RUN_SCALING = False`. This still runs the
   [CPU study](experiments.md#m08a-cpu-study) with 16 cases, 160 measured
   repetitions and a separate one-worker baseline for each two-worker case.
   The separate M07 smoke test also runs. Its [T4 validation](algorithm_traceability.md#m07-colab-validation)
   recorded five measured cases and one equivalent request. CPU-only runs produce two
   measured references and four unavailable CUDA requests.
   For a larger experiment, set `RUN_SCALING = True` on a GPU and rerun
   sections 12 through 13 in the same session. Section 07 would start a new run.
   The [scaling configuration](../../benchmarks/configs/scaling.json) requests 45 cases.
   Four require two physical GPUs. Check the [budgets](../../benchmarks/README.md).
5. In **12b**, keep `RUN_COMPARISON = True` for the
   [four-backend study](experiments.md#m07b-crossover-study). This sweep has
   its own 20-minute dispatch budget. Rerun 12b then 13 to repeat the study
   in this session. The latest validated folder is named in the export.
6. Download the section 13 archive. Inspect `export.json` and
   `m06-batch.json`. Check the run ID, source digest, `complete` and
   `missing` before using any result. For M08A check `cpu_threaded_validation`
   is `passed` and open `cases.csv` in `cpu_threaded_folder`. In CPU mode,
   `benchmark_validation` reads `cpu_only`. Open `report.json` in the folder named by
   `benchmark_folder` for the smoke test and by `scaling_folder` for the extended run.
   A null `scaling_folder` is expected with the default settings. Check `totals`
   and `omitted.count` in each report before plotting results.

For M07B require `complete: true`, `comparison_validation: passed` and
`gpu_validation: passed`. Under `comparison_folder`, expect 72 passed cases,
2160 samples, 18 rows in `comparison.csv`, 12 rows in `break-even.csv`
and 12 SVGs. CPU mode yields `comparison_validation: cpu_only`, 36 CPU
cases, 1080 samples, 36 unavailable GPU requests and four CPU figures.
Disabling the study records `not_requested`. Neither mode establishes GPU
performance without CUDA measurements.

| Runtime | `cpu_batch_validation` | `batch_validation` | `multi_gpu_validation` |
| --- | --- | --- | --- |
| CPU only | passed | unavailable | unavailable |
| One suitable GPU | passed | passed | unavailable |
| Two suitable GPUs with all checks complete | passed | passed | passed |

### Recover from a missing CPU or CUDA build

Section 07 creates a new run ID every time, even with the same source SHA-256.
Compare the directory in each build log with the one printed by CTest. A CPU
build in a previous directory cannot satisfy the current run.

- If the runtime is still connected, resume at 08 and run through 13 in order.
  Leave 07 alone. The updated section 10 also rebuilds missing targets for the
  current run before testing them.
- If the runtime was reset, start the updated notebook from the upload cell
  with the original M07B source ZIP. The archive downloaded by section 13
  contains diagnostics only.
- If compilation or testing fails, inspect the first error before continuing
  to 11. Section 13 can export incomplete diagnostics for troubleshooting.

## Validate M08A on Colab

The [M08A archive](algorithm_traceability.md#m08a-colab-validation) used a
matching notebook and source ZIP with 22 CPU tests. The current
[M07B workflow](#validate-m07b-on-colab) retains its 16 CPU cases in
section 12. For a short CPU regression run, select CPU mode and set
`RUN_COMPARISON = False` in 12b before exporting.

## Validate M07 on Colab

The [historical run](algorithm_traceability.md#m07-colab-validation) used the
M07 ZIP and matching notebook with 20 CPU tests. In the current
[M07B workflow](#validate-m07b-on-colab), section 12 retains the M07 smoke
test and optional CUDA sweep in their own output folders.

## Validate M06 on Colab

For the [archived M06 run](algorithm_traceability.md#m06-colab-validation),
pair the original M06 notebook and ZIP. That version expected 19 CPU tests.
With the current [M07B workflow](#validate-m07b-on-colab), section 11d retains
the same M06 batch checks. Section 12 measures the new benchmark pipeline.
Their timing boundaries differ.

### Check M06 from a terminal

From the extracted source directory, run

```bash
bash scripts/build.sh --cpu --release
bash scripts/run_tests.sh --cpu --release
./build/cpu/steganocuda batch --input-dir tests/fixtures --format text

# On a CUDA host
bash scripts/build.sh --cuda --release --cuda-architectures native
bash scripts/run_tests.sh --cuda --release
cli=./build/cuda/steganocuda
trial=(batch --synthetic uniform --width 37 --height 11 --seed 42 --matrix-count 7 --batch-size 4)
"$cli" "${trial[@]}" --backend cuda-optimized --devices 0 --transfer-strategy batched

# Only on distinct devices 0 and 1
"$cli" "${trial[@]}" --backend cuda-optimized --gpu-count 2 --schedule round-robin
"$cli" "${trial[@]}" --backend cuda-optimized --devices 1,0 --images-per-device 2,5 \
  --device-1-block-dim 128 --device-0-block-dim 256
```

The [batch contract](execution_configuration.md#m06-image-batches) covers
input lists, device overrides, limits and failure records. Preserve the CPU
and single-device results when multiple GPUs are unavailable.

## Validate M03 on Colab

For historical M03 checks use the [verified M03 snapshot](algorithm_traceability.md#m03-colab-validation)
and its matching notebook. M03 provides CPU analysis and CUDA discovery.

## Validate M04 on Colab

For historical M04 runs use the [validated M04 snapshot](algorithm_traceability.md#m04-colab-validation)
and its matching notebook, or the M04 commit
`8f900cf41cfcb15580746b54c866146c1d72e840`. That suite expects
15 CPU and two CUDA tests. Use the same build scripts with the M04 source.

## Validate M05 on Colab

For the historical Performance extension use the notebook and sources
from the same snapshot. Its section 10 expects **17 CPU tests** including
`execution.performance` and three CUDA tests. Section 11a controls `WARMUP`
and `REPETITIONS`. Each measured CUDA call times its own serial reference
in the same executable. The notebook checks medians, IQR, speedup and the
per-kernel work fractions. Section 11c uses `--repetitions 1` for profiling.
Section 13 includes the samples in the execution JSON files. See the
[metrics guide](../../README.md#6-speedup-and-efficiency) and the
[verified Performance run](algorithm_traceability.md#performance-colab-validation).
To explore input size after saving the default run, start a new run at
section 07. In section 11a set both `MATRIX_WIDTH` and `MATRIX_HEIGHT` to
2048, keep all other settings fixed and continue through export. Compare
the two runs using the median times in `matrix-gpu-execution.json` and
`matrix-optimized-execution.json`. Check the speedup against the CPU
median in the same file.

The [validated M05 snapshot](algorithm_traceability.md#m05-colab-validation)
is based on the M04 commit above. Use its recorded source ZIP to reproduce
the compiled code. Section 11c in the updated notebook accepts the kernel
signatures recorded by Nsight Compute in that run. The notebook inside
the original ZIP predates this parser fix.

### Original M05 validation notebook

1. Open `build/SteganoCUDA-M05-Validate.ipynb` in a fresh GPU runtime.
   Keep `MODE = "cuda"` and `DOWNLOAD = True` for the acceptance run.
2. Run all cells in order. Select the local
   `build/SteganoCUDA-M05-<sha256>.zip`. The first cell checks its digest
   before extraction. No GitHub access or push is required.
3. Section 10 must pass 16 CPU tests and three CUDA tests without a skip.
   Leave `MATRIX_BACKEND = "cuda-optimized"` and run all of section 11.
   Look for
   `M05 optimized CUDA verified against serial CPU and naive CUDA.`
4. Save the ZIP downloaded in section 13. Inspect `export.json` for
   `complete = true`, an empty missing list and `gpu_validation = passed`.
   A partial export remains useful for diagnosis. Section 11c records
   profiler availability even when no performance counters are accessible.
5. For a CPU-only check set `MODE = "cpu"` before running the notebook.
   GPU validation then remains unverified.

Each execution of section 07 creates a fresh run ID. If old cell output
is still visible, use the build and test logs inside the downloaded ZIP.
Match their directory names to `metadata.json`, `m05-agreement.json` and
`export.json` before combining results. A browser suffix such as `(1)`
on the ZIP filename does not change the recorded run ID.

### Local source snapshot

For manual validation without the prepared notebook, use these cells.
In a new Colab notebook, run this Python cell and select the locally prepared
`build/SteganoCUDA-M05-<sha256>.zip`. Check the 64-character digest against
the original local filename. Only use an archive you trust. Its source ID is
the archive digest and its original dirty status is true.

```python
from google.colab import files
from pathlib import Path
import hashlib, io, os, tempfile, zipfile

((filename, payload),) = files.upload().items()
digest = hashlib.sha256(payload).hexdigest()
if not filename.startswith(f"SteganoCUDA-M05-{digest}"):
    raise ValueError("Check the archive name and SHA-256.")
root = Path(tempfile.mkdtemp(prefix="m05-", dir="/content"))
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(root)
os.environ["STEGANO_ROOT"] = str(root)
os.environ["STEGANO_SNAPSHOT"] = digest
print(root, digest)
```

For an existing verified M05 Git checkout, skip the upload and set
`os.environ["STEGANO_ROOT"]` to its absolute path in a Python cell after
importing `os`. Remove any stale `STEGANO_SNAPSHOT` environment variable.

### Independent CPU checks

Run the following cell. Every build gets a fresh directory. On a Git
checkout, check the printed SHA against the intended M05 commit. For an
uploaded snapshot the cell prints its digest and original dirty status.

```bash
%%bash
set -euo pipefail
cd "$STEGANO_ROOT"
if [[ -d .git ]]; then
    git rev-parse HEAD
    test -z "$(git status --porcelain)"
else
    echo "Snapshot SHA-256 ${STEGANO_SNAPSHOT:?missing digest} (dirty=true)"
fi
test -f src/compute/cuda/kernels/optimized.cuh
run=$(mktemp -d /content/m05-run-XXXXXXXX)
echo "Validation directory $run"
bash scripts/check_environment.sh
bash scripts/build.sh --cpu --release --build-dir "$run/cpu"
bash scripts/run_tests.sh --cpu --release --build-dir "$run/cpu" --junit "$run/ctest.xml"
cli="$run/cpu/steganocuda"
"$cli" info --input tests/fixtures/tiny.pgm
"$cli" copy --input tests/fixtures/tiny.pgm --output "$run/copy.pgm"
cmp tests/fixtures/tiny.pgm "$run/copy.pgm"
"$cli" analyze --input tests/fixtures/analysis.pgm --backend cpu
"$cli" analyze --input tests/fixtures/analysis.pgm --format json --output "$run/analysis.json"
"$cli" analyze --input tests/fixtures/tiny.pgm --format json --output "$run/tiny.json"
python3 -m json.tool "$run/analysis.json" > /dev/null
python3 -m json.tool "$run/tiny.json" > /dev/null
cover=tests/fixtures/tiny.pgm
for name in trial repeat; do
    "$cli" generate --input "$cover" --rate 0.5 --seed 42 --backend cpu \
        --output "$run/$name.pgm" --manifest "$run/$name.json"
done
cmp "$run/trial.pgm" "$run/repeat.pgm"
cmp "$run/trial.json" "$run/repeat.json"
"$cli" verify --cover "$cover" --input "$run/trial.pgm" --manifest "$run/trial.json" \
    --output "$run/fidelity.json"
python3 -m json.tool "$run/fidelity.json"
"$cli" generate --input "$cover" --rate 0 --seed 42 \
    --output "$run/control.pgm" --manifest "$run/control.json"
cmp "$cover" "$run/control.pgm"
"$cli" verify --cover "$cover" --input "$run/control.pgm" --manifest "$run/control.json" \
    --format json
```

Expect 16 CPU passes for the original M05 snapshot and 17 for the performance
extension. The CLI tests parse JSON and verify error handling.
The 5 × 6 image gives Q = 10.8, χ² = 5.4, df = 1, an upper tail near
0.02013675155 and an RS rate near 0.38196601125 bits/pixel. The tiny image
must have null estimates with `insufficient_categories` and
`insufficient_groups` in the analysis report.

For the M03 trial, expect experiment ID `2637aeaf7265bf9e`, 3 selected bits,
0 bit errors, 3 changed pixels, MSE = 0.5 and PSNR ≈ 51.1411035653 dB.
The control must report a null BER with `not_applicable` and a null PSNR
with `infinite`. Save the outputs, environment, source identifier and
JUnit XML before ending the session.

### Independent CUDA checks

Select a GPU runtime and run the upload and CPU cells above first. Then run
this cell in the same runtime. It requires the already selected source and
a compatible working compiler and GPU. A hardware skip fails the acceptance
check even if CTest itself exits successfully.

```bash
%%bash
set -euo pipefail
cd "${STEGANO_ROOT:?select the M05 source first}"
nvcc --version
nvidia-smi -L
run=$(mktemp -d /content/m05-cuda-XXXXXXXX)
echo "CUDA validation directory $run"
bash scripts/build.sh --cuda --release --cuda-architectures native --build-dir "$run/cuda"
bash scripts/run_tests.sh --cuda --release --build-dir "$run/cuda" --junit "$run/ctest-cuda.xml"
python3 - "$run/ctest-cuda.xml" <<'PY'
import sys
from xml.etree import ElementTree
cases = ElementTree.parse(sys.argv[1]).getroot().findall("testcase")
if ({c.get("name") for c in cases} != {"build.cuda", "cuda.agreement", "cuda.optimized"} or
        any(c.get("status") != "run" or c.find("skipped") is not None for c in cases)):
    raise SystemExit("Missing or skipped CUDA tests. Hardware validation is incomplete.")
PY
cli="$run/cuda/steganocuda"
matrix=(--synthetic uniform --width 37 --height 11 --seed 42)
"$cli" analyze "${matrix[@]}" --backend cpu --output "$run/cpu.json"
"$cli" analyze "${matrix[@]}" --backend cuda-naive --device 0 --geometry 2d \
    --block-dim 8,4 --grid-mode auto --output "$run/gpu.json" \
    --execution-output "$run/execution.json"
"$cli" analyze "${matrix[@]}" --backend cuda-optimized --geometry 2d \
    --block-dim 8,4 --elements-per-thread 2 --aggregation-strategy partial \
    --partial-histograms 2 --padding 1 --reduction-strategy shuffle \
    --output "$run/optimized.json" --execution-output "$run/optimized-launch.json"
python3 - "$run" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
cpu, naive, opt = [json.loads((run / f"{n}.json").read_text()) for n in ("cpu", "gpu", "optimized")]
if [r.pop("backend") for r in (cpu, naive, opt)] != ["cpu-serial", "cuda-naive", "cuda-optimized"]:
    raise SystemExit("Unexpected backend")
if cpu != naive or cpu != opt:
    raise SystemExit("Report mismatch")
plans = json.loads((run / "optimized-launch.json").read_text())["effective"]["kernels"]
print([(p["kernel"], p["grid_dim"], p["dynamic_shared_bytes"]) for p in plans])
PY
cover=tests/fixtures/tiny.pgm
for backend in cpu cuda-naive cuda-optimized; do
    "$cli" generate --backend "$backend" --input "$cover" --rate 0.5 --seed 42 \
        --output "$run/$backend.pgm" --manifest "$run/$backend-manifest.json"
done
cmp "$run/cpu.pgm" "$run/cuda-naive.pgm"
cmp "$run/cpu-manifest.json" "$run/cuda-naive-manifest.json"
cmp "$run/cpu.pgm" "$run/cuda-optimized.pgm"
cmp "$run/cpu-manifest.json" "$run/cuda-optimized-manifest.json"
"$cli" verify --backend cuda-optimized --cover "$cover" --input "$run/cuda-optimized.pgm" \
    --manifest "$run/cuda-optimized-manifest.json" --reduction-strategy shared \
    --host-memory pinned --transfer-strategy async --streams 2
"$cli" verify --backend cuda-naive --cover "$cover" --input "$run/cuda-naive.pgm" \
    --manifest "$run/cuda-naive-manifest.json" --warps-per-block 4 --num-blocks 1
```

With the default matrix, expect naive grids 5 × 3 and 2 × 3 for histogram
and RS. With two elements per thread expect optimized grids 3 × 3 and
1 × 3 and a separate 256-bin merge. Expect 407 histogram samples, 99 complete RS groups and 11 ignored
pixels. The GPU commands also compare their raw results to the serial CPU
internally. The optional CLI memory check is
`compute-sanitizer --tool memcheck --error-exitcode 1 "$run/cuda/test_optimized" tests/fixtures`
within that same Bash cell when the tool is available.

### Project notebook and optional CUDA discovery

For the historical M05 export workflow use its matching notebook. After uploading
the snapshot in that same runtime, set `CHECKOUT = root`, `SOURCE = "snapshot"`,
`SNAPSHOT_SHA256 = digest`, `SNAPSHOT_DIRTY = True`, `COMMIT_SHA = ""` and
`MODE = "cuda"` in section 01. Alternatively use a clean pinned M05 checkout.
Sections 10–11 validate both numerical and inconclusive results automatically.
Section 11a exposes matrix, backend, device and launch choices. Section 11b
runs fixed CUDA cases. `RUN_SANITIZER = True` requests memcheck, synccheck
and racecheck. Section 11c optionally uses Nsight Compute on a separate
default optimized run of the same matrix. Device 0
is used for the CTest suite. The interactive examples use `DEVICE`.

Sections 08–10 use the same scripts as a Linux terminal. The commands below
use default paths from the repository root. The notebook supplies per-run
paths with `--build-dir` and saves a JUnit report using `--junit`.

```bash
bash scripts/check_environment.sh
bash scripts/build.sh --cpu --release
bash scripts/run_tests.sh --cpu
```

With a compatible CUDA compiler and visible GPU, add the following.

```bash
bash scripts/build.sh --cuda --release --cuda-architectures native
bash scripts/run_tests.sh --cuda
```

Both build and test scripts accept `--debug` and `--build-dir DIR`. Relative
paths are resolved from the invoking directory. Use an absolute JUnit path
when invoking CTest from elsewhere. Use `--all` with the default build paths
to run both suites when configured. An explicitly requested missing build
fails, and failures from CMake and CTest propagate to the calling cell.

| Symptom | Action |
| --- | --- |
| Missing CMake, CTest or compiler | Select a Linux environment with CMake 3.24+, a C++17 compiler and a working generator. |
| Missing nvcc | Choose a runtime providing a compatible toolkit and host compiler, or select CPU mode. No drivers or toolkits are installed by the notebook. |
| Unsupported CUDA target | Check `nvcc --list-gpu-code` and the target device. Select a compatible architecture or toolkit and rerun with a fresh build. |
| No driver or zero visible GPUs | Read the explicit skip reason in the verbose CUDA test. The CPU test remains independent. |
| Fewer than two suitable physical devices | Run the available tests and leave physical multi-GPU measurements unavailable. |
| Numerical or build failure | Preserve logs, inspect the first failing step and rerun after correcting the cause. Never substitute stale binaries. |

The CPU suite runs `build.cpu`, `domain.image`, `io.pgm`, `cli.pgm`,
`analysis.histogram`, `analysis.pair_score`, `analysis.rs`, `cli.analyze`,
`experiment.fixture`, `experiment.fidelity`, `io.fixture`, `cli.fixture`,
`execution.launch`, `execution.matrix`, `execution.optimization`, `execution.performance`,
`cli.execution`, `execution.batch`, `cli.batch`, `execution.cpu_threaded`,
`cli.benchmark`, `cli.cpu_threaded` and `cli.comparison`. The current CUDA suite
adds `cuda.batch` and `cuda.multi_gpu` to `build.cuda`, `cuda.agreement`
and `cuda.optimized`. See [M07B](#validate-m07b-on-colab) for hardware requirements.

Section 11 runs the compiled CPU CLI on the 3 × 2 binary PGM in
`tests/fixtures/`. Check for `pixels=6` and a byte-for-byte match. The
fixture already has a canonical header. Each rerun creates a fresh temporary
copy and removes it after verification. The next cell verifies `analyze`
against both bundled fixtures. The M03 demonstration checks the exact
trial bytes, reproducibility, recovery, changed fraction, MSE, PSNR and
clean control. It prints `M03 reproducibility, recovery, fidelity and clean control verified.`

## Experiments, export and recovery

Section 12 explains the single-input and batch measurements. Start with
a small correctness workload before opting into full configurations. Follow
the [experiment protocol](experiments.md). Compare CPU and GPU runs on the
same host, commit and input set.

Section 13 packages the run's source metadata, environment, build output,
test logs, JUnit reports, `info.log`, `copy.log`, `analysis.txt`,
`analysis.json`, `tiny.json`, `trial.pgm`, `trial.json`, `repeat.json`,
`control.json`, `fidelity.json` and `clean-fidelity.json` into a ZIP next
to the run directory.
M04 adds CPU matrix results, an execution record and `export.json`.
The full GPU workflow adds the CUDA build and test logs, JUnit XML, five
reports with execution records for each CUDA backend, `m05-agreement.json`
and `occupancy.json`.
M06 adds `batch-cpu.json`, `m06-batch.json` and reports for available GPU checks.
Section 07 creates a new run directory every time it executes.
Check that the run ID in the ZIP name matches
the metadata, build path and CTest log. If a directory is incomplete, keep
its diagnostics and use the complete run or rerun sections 07–13 in order.
Never combine evidence from different runs.
Set `DOWNLOAD = True` or point `EXPORT_DIR` at
persistent storage before executing the export cell. If an earlier script
fails after creating the run directory, run section 13 manually to save the
available diagnostics. For M07 check `benchmark_validation` (`passed` or `cpu_only`) and open
`benchmark_folder` for JSON, CSV and SVG. The optional `scaling_folder` is
separate. Each invocation gets its own directory. Inspect `omitted` and
the status of each case even when the archive is complete.

[Colab runtimes can expire](https://research.google.com/colaboratory/faq.html).
After replacement, reconnect, restore configuration and inputs, select the
recorded SHA, rerun environment discovery, rebuild and retest. Check the
new hardware before comparing any measurements. Never reuse Windows binaries
or another runtime's build cache.

## Colab acceptance

Sections 11–12c cover single-device execution, batches, CPU scheduling,
comparative benchmarks and GPU tile scheduling. Colab supplies settings
to the same public CLI as a terminal. C++ and CUDA perform the numerical work.

| Notebook section | First stage | Evidence required |
| --- | --- | --- |
| Hardware discovery | M04 | Record visible runtime IDs, physical identities where available, model, capabilities, driver, runtime, toolkit, compiler and actual compiled targets. Discover fresh values after a runtime change. |
| Execution and backend | M04 | Select serial or threaded CPU, naive or optimized CUDA, one device and independent per-kernel geometry. Keep build mode and requested compute backend separate. |
| Matrix workload | M04 | Choose a PGM or synthetic dimensions, distribution and applicable seed. Preserve the raster identity for the comparison. |
| Single configuration | M04 | Print the exact command and record requested and effective values. A changed launch shape requires no rebuild. |
| Numerical comparison | M04 | Run CPU and CUDA on identical inputs. Save exact integer comparisons, floating differences, statuses and negative cases. A skipped device test cannot count as a pass. |
| Memory and transfers | M05 | Select supported variants and record constraints, effective allocation, transfer and stream policies. |
| CPU scheduling | M08A | Compare one and two workers, chunk sizes and static or dynamic assignments. Recompute efficiency from the recorded medians. |
| Comparative benchmark | M07B | Check the four backend curves, per-phase timings, optimization ratios and observed crossover brackets. |
| GPU tile scheduling | M08B | Run the [scheduling study](experiments.md#m08b-scheduling-study) on one GPU. Export assignment traces separately from timed samples. |
| Sweeps and visualization | M07 | Offer an explicit small run and opt-in bounded sweeps. Plot only verified comparisons. Label units, timing boundaries, variability and unavailable combinations. |
| Results and export | M04–M09 | Export logs, reports and configuration with a single run ID. Add raw measurements, CSV, JSON and plots as implemented. Detect incomplete exports and retain failure diagnostics. |

For [M06 acceptance](milestones.md#m06-multi-gpu-execution), preserve the
export for both builds with one run ID. A single GPU can validate the packed
path. Keep the two-device check open until it runs on physical hardware.
