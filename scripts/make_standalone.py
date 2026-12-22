"""Build the self-contained Colab notebook from the GitHub version and build inputs."""

import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
import zipfile

from evidence import pack_sources, read_inputs


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
TEMPLATE = NOTEBOOKS / "SteganoCUDA_Colab.ipynb"
OUTPUT = NOTEBOOKS / "SteganoCUDA_Standalone.ipynb"
DELIVERY = ROOT / "build" / "SteganoCUDA-Submission.zip"

def cell(name, source, kind="code"):
    item = {"cell_type": kind, "id": name, "metadata": {}, "source": source.strip().splitlines(True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def file_cell(name, data):
    # Make the actual UTF-8 input inspectable as multiline code, including
    # backslashes in C++, Python and shell scripts. Only PGM fixtures are binary.
    if name.endswith(".pgm"):
        expression = repr(data)
    else:
        text = data.decode("utf-8")
        delimiter = next(d for d in ("'''", '"""') if d not in text)
        literal = "r" + delimiter + text + delimiter
        if ast.literal_eval(literal) != text:
            raise ValueError(f"Cannot represent {name} as a raw string")
        expression = literal + '.encode("utf-8")'
    identifier = hashlib.sha256(name.encode()).hexdigest()[:16]
    return cell("file-" + identifier, f'source_files["{name}"] = {expression}')


# Lead with the computational differences. Supporting code follows in groups
# that can be collapsed from the Colab table of contents.
READING_ORDER = {
    "A · From backend to threads": [
        "src/compute/cuda/cuda_backend.cu", "src/compute/cuda/launch_plan.cuh",
        "src/execution/launch.cpp", "include/stegano/execution/traversal.hpp",
        "src/compute/cuda/kernels/pixel_ops.cuh",
    ],
    "B · Naive CUDA": [
        "src/compute/cuda/kernels/naive.cuh", "src/compute/cuda/naive_pipeline.cuh",
    ],
    "C · Optimized CUDA": [
        "src/compute/cuda/kernels/optimized.cuh", "src/compute/cuda/optimized_pipeline.cuh",
        "src/compute/cuda/workspace.cuh",
    ],
    "D · GPU tile scheduling": [
        "src/compute/cuda/kernels/scheduled.cuh", "src/compute/cuda/tile_pipeline.cuh",
        "src/execution/tile_schedule.cpp",
    ],
    "E · Serial and threaded CPU": [
        "src/compute/cpu/cpu_serial_backend.cpp", "src/compute/cpu/cpu_threaded_backend.cpp",
        "src/compute/cpu/operations.hpp", "src/execution/cpu_schedule.cpp",
    ],
}


# Each note introduces the code immediately below it in Colab's outline.
GUIDE = {
    "A": "Start with `analyze_raw`. The backend selects a variant, the planner derives each grid "
         "and the cursor maps block and thread indices to image coordinates.",
    "B": "Follow a pixel to `atomicAdd`. Each thread updates a global counter. "
         "Consider what happens when many pixels share an intensity.",
    "C": "Compare `clear_histogram`, `shared_histogram` and `flush_histogram`. "
         "Each block owns its shared memory. Barriers separate zeroing, counting and reading totals.",
    "D": "A tile covers a region of data. A block is a group of threads that may process many "
         "tiles. Find `tasks` to compare fixed assignments with a dynamic queue.",
    "E": "Trace the four pixels in `observe_group` through the serial loop. Then follow "
         "`run_cpu_stage` to see which worker takes a range and how private counters prevent "
         "workers from writing to the same location.",
    "F": "`Image` owns the pixels. `RawAnalysis` stores integer counts. `AnalysisResult` adds "
         "interpreted indicators. `IComputeBackend` gives all backends a common interface.",
    "G": "Follow `main.cpp → AnalysisService → StatisticsInterpreter → ReportWriter`. "
         "Section 06c calls `analyze` and reads JSON from the local process.",
    "H": "Configurations, repeated measurements and plots belong to the experiment workflow. "
         "Section 06c runs only the analyzer.",
    "I": "The tests exercise boundary cases. `tiny.pgm` is too narrow for RS. "
         "`analysis.pgm` is the example you can select in 06c.",
    "J": "CMake links available backends into the executable. The image workflow builds "
         "only `steganocuda`. Sections 07–13 use the verification scripts.",
}


def source_cells(sources):
    remaining = dict(sources)
    groups = dict(READING_ORDER)
    selected = {name for names in groups.values() for name in names}
    for title, prefix in (("F · Interfaces", "include/"), ("G · Application and CLI", "src/"),
                          ("H · Benchmark", "benchmarks/"), ("I · Tests and fixtures", "tests/"),
                          ("J · Build", ("scripts/", "CMakeLists.txt"))):
        groups[title] = sorted(n for n in sources if n.startswith(prefix) and n not in selected)
    for index, (title, names) in enumerate(groups.items()):
        yield cell(f"group-{index}", f"### {title}\n\n{GUIDE[title[0]]}", "markdown")
        for name in names:
            yield file_cell(name, remaining.pop(name))
    if remaining:
        raise ValueError(f"Ungrouped files: {list(remaining)}")


INTRODUCTION = """# SteganoCUDA · Standalone edition

Open this notebook in Colab and run the cells in order. All project sources are included, so you can run without a GitHub account or a separate source upload. Use a Linux runtime with Python, Pillow for image input, Bash, CMake, CTest and a C++17 compiler. GPU tests also need CUDA and a compatible GPU.

Section **05** contains the readable source files. Groups **B**, **C** and **D** pair each CUDA kernel with its launch code. Section **06** verifies the contents and writes them to a new temporary directory. Subsequent cells build and run those files."""

CHECKOUT = """## 05 · Embedded sources

Each cell adds a file to `source_files`. You can read the text files directly. The two PGM fixtures appear as byte sequences. Use the table of contents to browse the groups. Execute every file cell before section 06. If you rerun initialization, rerun the file cells as well."""

INITIALIZE = """import hashlib
import io
import zipfile

# Reset the file map. Each source cell below restores one path and its bytes.
revision = None
source_files = {}"""

INSTALL = '''revision = None
# Deterministic ordering exposes skipped or modified source cells before compilation.
payload = pack_sources(source_files)
SNAPSHOT_SHA256 = hashlib.sha256(payload).hexdigest()
if SNAPSHOT_SHA256 != EXPECTED_SHA256:
    raise RuntimeError("Missing or modified sources. Run every cell in section 05 again.")

# Write the embedded sources to a fresh directory without contacting a remote repository.
CHECKOUT = Path(tempfile.mkdtemp(prefix="stegano-standalone-", dir="/content"))
for name, data in source_files.items():
    path = CHECKOUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

SOURCE = "snapshot"
SNAPSHOT_DIRTY = True  # This snapshot has no verified Git commit.
revision = SNAPSHOT_SHA256

def source_metadata():
    return dict(commit=None, archive_sha256=SNAPSHOT_SHA256, dirty=SNAPSHOT_DIRTY,
                provenance="embedded notebook sources")

def revision_matches():
    # Check the files on disk again before calling the CLI.
    return revision == EXPECTED_SHA256 and all(
        (CHECKOUT / name).read_bytes() == data for name, data in source_files.items())

print("Verified files", len(source_files), "in", CHECKOUT)
print("Source SHA-256", revision)'''


def generate():
    notebook = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    sources = read_inputs()
    digest = hashlib.sha256(pack_sources(sources)).hexdigest()
    sync = (inspect.getsource(pack_sources) + f'\nEXPECTED_SHA256 = "{digest}"\n' + INSTALL)
    replacements = {
        "introduction": [cell("introduction", INTRODUCTION, "markdown")],
        "source-settings": [],
        "checkout": [cell("checkout", CHECKOUT, "markdown")],
        "initialize": [cell("initialize", INITIALIZE), *source_cells(sources)],
        "synchronize": [cell("synchronize", "## 06 · Verify and write the sources", "markdown")],
        "sync": [cell("sync", sync)],
    }
    cells = []
    for original in notebook["cells"]:
        if original["cell_type"] == "code":
            original.update(outputs=[], execution_count=None)
        cells.extend(replacements.pop(original["id"], [original]))
    if replacements:
        raise ValueError(f"Template sections missing: {list(replacements)}")
    if len({c["id"] for c in cells}) != len(cells):
        raise ValueError("Duplicate notebook cell identifiers")
    for item in cells:
        if item["cell_type"] == "code":
            compile("".join(item["source"]), item["id"], "exec")
    notebook["cells"] = cells
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the standalone notebook is stale")
    parser.add_argument("--package", action="store_true", help="Bundle both notebooks in build/SteganoCUDA-Submission.zip")
    args = parser.parse_args()
    expected = generate()
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != expected:
            parser.error("Standalone notebook out of date. Run python scripts/make_standalone.py")
        print("Verified", OUTPUT.name)
    else:
        with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(expected)
        print("Generated", OUTPUT.name)
    if args.package:
        # A local test session may contain machine paths or personal data in
        # its outputs. Only deliver the original, unexecuted notebook pair.
        original = json.loads(TEMPLATE.read_text(encoding="utf-8"))
        if any(c.get("outputs") or c.get("execution_count") is not None for c in original["cells"]):
            parser.error("Clear the outputs of the GitHub notebook before packaging")
        DELIVERY.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(DELIVERY, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for notebook in (TEMPLATE, OUTPUT):
                archive.write(notebook, arcname=notebook.name)
        print("Packaged", DELIVERY)


if __name__ == "__main__":
    main()
