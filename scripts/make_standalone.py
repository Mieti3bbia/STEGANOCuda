"""Build the self-contained Colab notebook from the GitHub version and build inputs."""

import argparse
import ast
import hashlib
import inspect
import io
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
TEMPLATE = NOTEBOOKS / "SteganoCUDA_Colab.ipynb"
OUTPUT = NOTEBOOKS / "SteganoCUDA_Standalone.ipynb"
DELIVERY = ROOT / "build" / "SteganoCUDA-Consegna.zip"

# Include only the runtime inputs. In particular, never bundle the checkout,
# build products, user datasets, course material or previously captured results.
INPUTS = {
    "include": {".hpp"},
    "src": {".cpp", ".cu", ".cuh", ".hpp"},
    "scripts": {".sh"},
    "benchmarks": {".py"},
    "benchmarks/configs": {".json"},
    "tests": {".cpp", ".cu", ".hpp", ".cmake", ".py"},
    "tests/fixtures": {".pgm"},
}


def read_inputs():
    files = [ROOT / "CMakeLists.txt"]
    for folder, extensions in INPUTS.items():
        files.extend(p for p in (ROOT / folder).rglob("*")
                     if p.is_file() and p.suffix in extensions)
    sources = {}
    for path in sorted(files):
        if path.is_symlink() or ROOT not in path.resolve().parents:
            raise ValueError(f"Unexpected source location: {path}")
        data = path.read_bytes()
        if path.suffix != ".pgm":
            data = data.replace(b"\r\n", b"\n")
        sources[path.relative_to(ROOT).as_posix()] = data
    return sources


def pack_sources(sources):
    # Nomi ordinati, data ZIP fissa e nessuna compressione. Lo stesso contenuto
    # produce lo stesso identificativo su Windows e Linux.
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in sorted(sources.items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    return buffer.getvalue()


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
    "A · Dal backend ai thread": [
        "src/compute/cuda/cuda_backend.cu", "src/compute/cuda/launch_plan.cuh",
        "src/execution/launch.cpp", "include/stegano/execution/traversal.hpp",
        "src/compute/cuda/kernels/pixel_ops.cuh",
    ],
    "B · CUDA naive": [
        "src/compute/cuda/kernels/naive.cuh", "src/compute/cuda/naive_pipeline.cuh",
    ],
    "C · CUDA ottimizzata": [
        "src/compute/cuda/kernels/optimized.cuh", "src/compute/cuda/optimized_pipeline.cuh",
        "src/compute/cuda/workspace.cuh",
    ],
    "D · Scheduling delle tile sulla GPU": [
        "src/compute/cuda/kernels/scheduled.cuh", "src/compute/cuda/tile_pipeline.cuh",
        "src/execution/tile_schedule.cpp",
    ],
    "E · CPU seriale e multithread": [
        "src/compute/cpu/cpu_serial_backend.cpp", "src/compute/cpu/cpu_threaded_backend.cpp",
        "src/compute/cpu/operations.hpp", "src/execution/cpu_schedule.cpp",
    ],
}


def source_cells(sources):
    remaining = dict(sources)
    groups = dict(READING_ORDER)
    selected = {name for names in groups.values() for name in names}
    for title, prefix in (("F · Interfacce", "include/"), ("G · Applicazione e CLI", "src/"),
                          ("H · Benchmark", "benchmarks/"), ("I · Test e immagini", "tests/"),
                          ("J · Compilazione", ("scripts/", "CMakeLists.txt"))):
        groups[title] = sorted(n for n in sources if n.startswith(prefix) and n not in selected)
    for index, (title, names) in enumerate(groups.items()):
        yield cell(f"group-{index}", "### " + title, "markdown")
        for name in names:
            yield file_cell(name, remaining.pop(name))
    if remaining:
        raise ValueError(f"Ungrouped files: {list(remaining)}")


INTRODUCTION = """# 01 · SteganoCUDA con sorgenti inclusi

Questa versione contiene il progetto eseguibile. Apri **solo questo notebook** su Colab ed esegui le celle in ordine. Non occorrono un account GitHub, un archivio da caricare o un secondo notebook. Servono un ambiente Linux con Python, Bash, CMake, CTest e un compilatore C++17. Per i test GPU servono anche CUDA e una GPU compatibile.

Nell'indice, la sezione **05** contiene i file originali in chiaro. Le sezioni **B**, **C** e **D** affiancano ogni kernel alla funzione che lo lancia. La sezione **06** verifica e scrive i file in una nuova cartella temporanea. Le sezioni successive compilano ed eseguono quei file."""

CHECKOUT = """## 05 · Sorgenti incorporati

Ogni cella aggiunge un file a `source_files`. I file di testo sono leggibili direttamente, le due immagini PGM sono sequenze di byte. Puoi usare l'indice per consultare i gruppi, ma eseguili tutti prima della sezione 06. Se ripeti l'inizializzazione devi rieseguire anche le celle dei file."""

INITIALIZE = """import hashlib
import io
import zipfile

revision = None
source_files = {}"""

INSTALL = '''revision = None
payload = pack_sources(source_files)
SNAPSHOT_SHA256 = hashlib.sha256(payload).hexdigest()
if SNAPSHOT_SHA256 != EXPECTED_SHA256:
    raise RuntimeError("Sorgenti mancanti o modificati. Riesegui tutte le celle della sezione 05.")

# Ogni prova parte da una cartella vuota. Nessun accesso al repository remoto.
CHECKOUT = Path(tempfile.mkdtemp(prefix="stegano-standalone-", dir="/content"))
for name, data in source_files.items():
    path = CHECKOUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

SOURCE = "snapshot"
SNAPSHOT_DIRTY = True  # Nessun commit Git certificato per questa copia.
revision = SNAPSHOT_SHA256

def source_metadata():
    return dict(commit=None, archive_sha256=SNAPSHOT_SHA256, dirty=SNAPSHOT_DIRTY,
                provenance="embedded notebook sources")

def revision_matches():
    return revision == EXPECTED_SHA256 and all(
        (CHECKOUT / name).read_bytes() == data for name, data in source_files.items())

print("File verificati", len(source_files), "in", CHECKOUT)
print("SHA-256 dei sorgenti", revision)'''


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
        "synchronize": [cell("synchronize", "## 06 · Verifica e scrivi i sorgenti", "markdown")],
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
    parser.add_argument("--package", action="store_true", help="Bundle both notebooks in build/SteganoCUDA-Consegna.zip")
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
