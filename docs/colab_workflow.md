# VS Code → GitHub → Google Colab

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
identify uncommitted changes. The [validated M01 revision](algorithm_traceability.md#m01-validation)
predates `analyze`. Select a revision containing M02 or use snapshot mode for
the current local changes.

## 2. Connect and configure

Open [SteganoCUDA_Colab.ipynb](../notebooks/SteganoCUDA_Colab.ipynb) in the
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
| `MODE` | `cpu` builds CPU only. `auto` adds CUDA if nvcc works. `cuda` requires CUDA compilation as well as CPU. |
| `BUILD_TYPE` | `Release` or `Debug`. Use Release for future measurements. |
| `CUDA_ARCHITECTURES` | Optional compiler-supported list separated by semicolons. Empty selects native with a driver-visible GPU or the compiler default otherwise. |
| `EXPORT_DIR`, `DOWNLOAD` | Optional persistent directory and explicit archive download |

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
`CMakeLists.txt`, `scripts/`, `include/`, `src/` and `tests/`. Preserve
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

## Validate M02 on Colab

The CPU checks need only a standard Linux CPU runtime. The M01 SHA identifies
the base of the uncommitted M02 snapshot. It cannot reproduce the new
implementation by itself. Use either the snapshot instructions below or a
clean M02 checkout after a separately authorized push.

### Local source snapshot

For the prepared local handoff, open `build/SteganoCUDA-M02-Validate.ipynb`
in Colab and run all cells. Choose the matching ZIP when prompted. That
notebook pins the digest, selects CPU mode and runs the full checks.
The notebook and ZIP are local build artifacts. The following manual steps
give the same CPU build and CLI checks without the prepared notebook.

In a new Colab notebook, run this Python cell and select the locally prepared
`build/SteganoCUDA-M02-<sha256>.zip`. Check the 64-character digest against
the original local filename. Only use an archive you trust. Its source ID is
the archive digest and its original dirty status is true.

```python
from google.colab import files
from pathlib import Path
import hashlib, io, os, tempfile, zipfile

((filename, payload),) = files.upload().items()
digest = hashlib.sha256(payload).hexdigest()
if not filename.startswith(f"SteganoCUDA-M02-{digest}"):
    raise ValueError("Check the archive name and SHA-256.")
root = Path(tempfile.mkdtemp(prefix="m02-", dir="/content"))
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(root)
os.environ["STEGANO_ROOT"] = str(root)
os.environ["STEGANO_SNAPSHOT"] = digest
print(root, digest)
```

For an existing verified M02 Git checkout, skip the upload and set
`os.environ["STEGANO_ROOT"]` to its absolute path in a Python cell after
importing `os`. Remove any stale `STEGANO_SNAPSHOT` environment variable.

### Independent CPU checks

Run the following cell. Every build gets a fresh directory. On a Git
checkout, check the printed SHA against the intended M02 commit. For an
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
test -f src/compute/cpu/cpu_serial_backend.cpp
run=$(mktemp -d /content/m02-run-XXXXXXXX)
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
```

Expect eight CPU passes. The CLI test parses JSON and verifies error handling.
The 5 × 6 image gives Q = 10.8, χ² = 5.4, df = 1, an upper tail near
0.02013675155 and an RS rate near 0.38196601125 bits/pixel. The tiny image
must have null estimates with `insufficient_categories` and
`insufficient_groups`. Save the output, environment, source identifier and
JUnit XML before ending the session.

### Project notebook and optional CUDA discovery

For the full export workflow use the updated project notebook. After uploading
the snapshot in that same runtime, set `CHECKOUT = root`, `SOURCE = "snapshot"`,
`SNAPSHOT_SHA256 = digest`, `SNAPSHOT_DIRTY = True`, `COMMIT_SHA = ""` and
`MODE = "cpu"` in section 01. Alternatively use a clean pinned M02 checkout.
Sections 10–11 validate both numerical and inconclusive results automatically.
In `auto` or `cuda` mode, device discovery remains separate from CPU statistics.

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
`analysis.histogram`, `analysis.pair_score`, `analysis.rs` and `cli.analyze`.
The optional `build.cuda` check reports runtime device discovery. It runs
no image kernels. A CTest skip is separate from an executed test.

Section 11 runs the compiled CPU CLI on the 3 × 2 binary PGM in
`tests/fixtures/`. Check for `pixels=6` and a byte-for-byte match. The
fixture already has a canonical header. Each rerun creates a fresh temporary
copy and removes it after verification. The next cell verifies `analyze`
against both bundled fixtures. The CLI logs remain in the run folder.

## Experiments, export and recovery

Section 12 is pending. Once UC-05 is approved and implemented, start with
a small correctness workload before opting into full configurations. Follow
the [experiment protocol](experiments.md). Compare CPU and GPU runs on the
same host, commit and input set.

Section 13 packages the run's source metadata, environment, build output,
test logs, JUnit reports, `info.log`, `copy.log`, `analysis.txt`,
`analysis.json` and `tiny.json` into a ZIP next to the run directory.
Review the archive before sharing it.
Set `DOWNLOAD = True` or point `EXPORT_DIR` at
persistent storage before executing the export cell. If an earlier script
fails after creating the run directory, run section 13 manually to save the
available diagnostics. Future measurement CSV/JSON and plots belong in the
same run directory.

[Colab runtimes can expire](https://research.google.com/colaboratory/faq.html).
After replacement, reconnect, restore configuration and inputs, select the
recorded SHA, rerun environment discovery, rebuild and retest. Check the
new hardware before comparing any measurements. Never reuse Windows binaries
or another runtime's build cache.
