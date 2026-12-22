"""Freeze the build inputs and check M09 Colab evidence without extracting the ZIP."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import runpy
import statistics
import zipfile
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]

# Include only the runtime inputs. In particular, never bundle the checkout,
# build products, user datasets, course material or previously captured results.
INPUTS = {
    "include": {".hpp"},
    "src": {".cpp", ".cu", ".cuh", ".hpp"},
    "scripts": {".sh"},
    "benchmarks": {".py"},
    "benchmarks/configs": {".json"},
    "tests": {".cpp", ".cu", ".hpp", ".cmake", ".py"},
}


def read_inputs():
    files = [ROOT / "CMakeLists.txt", ROOT / "scripts/evidence.py",
             ROOT / "tests/fixtures/tiny.pgm", ROOT / "tests/fixtures/analysis.pgm"]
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
    # Sort filenames, fix the ZIP timestamp and disable compression so identical
    # source files produce the same identifier on Windows and Linux.
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in sorted(sources.items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    return buffer.getvalue()


CPU_TESTS = set("""
build.cpu domain.image io.pgm cli.pgm analysis.histogram analysis.pair_score
analysis.rs cli.analyze experiment.fixture experiment.fidelity io.fixture cli.fixture
execution.launch execution.matrix execution.optimization execution.performance
cli.execution execution.batch cli.batch execution.cpu_threaded execution.tile_schedule
cli.benchmark cli.cpu_threaded cli.comparison cli.scheduling cli.integration
""".split())
CUDA_TESTS = {"build.cuda", "cuda.agreement", "cuda.optimized", "cuda.batch",
              "cuda.tile_schedule", "cuda.multi_gpu"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def test_results(data, target):
    tests = ElementTree.fromstring(data).findall("testcase")
    expected = CPU_TESTS if target == "cpu" else CUDA_TESTS
    check(len(tests) == len(expected) and {t.get("name") for t in tests} == expected,
          f"Missing, unknown or duplicate {target} tests")
    skipped = []
    for case in tests:
        name = case.get("name")
        check(case.find("failure") is None and case.find("error") is None, f"Failed test {name}")
        if case.find("skipped") is not None or case.get("status") != "run":
            skipped.append(name)
    return {"passed": len(tests) - len(skipped), "skipped": sorted(skipped)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inspect_campaign(read, folder, metadata):
    """Match the original request, Jupyter run, native report and CSV samples."""
    def file(name):
        return read(folder + "/" + name)

    raw = file("report.json")
    report = json.loads(raw)
    # Use the installed parser, never Python code from a diagnostics archive.
    restore = runpy.run_path(str(ROOT / "benchmarks/sweep.py"))["restore_config"]
    restore(report, file("config.json"))
    identity = report["environment"]["source"]
    if metadata["source"] == "git":
        check(identity["commit"] == metadata["revision"] and identity["dirty"] is False,
              f"{folder}: different checkout")
    elif metadata.get("archive_sha256"):
        check(identity["archive_sha256"] == metadata["archive_sha256"], f"{folder}: different snapshot")
    run = report["run_id"]
    rows = report["cases"]
    totals = report["totals"]
    check(totals.get("passed") and "failed" not in totals and "mismatch" not in totals,
          f"{folder}: incomplete or failed cases")
    for figure in report["figures"]:
        check(file(figure), f"{folder}: empty figure")

    def records(name):
        for item in csv.DictReader(io.StringIO(file(name).decode("utf-8"), newline="")):
            check(item["run_id"] == run, f"{folder}: wrong run in {name}")
            yield item

    cases = [(r["id"], r["status"], json.loads(r["requested"])) for r in records("cases.csv")]
    check(cases == [(r["id"], r["status"], r["requested"]) for r in rows], f"{folder}: inconsistent case index")
    passed = {r["id"] for r in rows if r["status"] == "passed"}
    check(all(r["id"] in passed for r in records("kernels.csv")), f"{folder}: kernel without a measured case")
    samples = records("samples.csv")
    gaps, scaling, speedup = [], Counter(), Counter()
    count = 0
    for row in rows:
        key = row["id"]
        if row["status"] != "passed":
            check(row["summary"] is None and "measurement" not in row and row["reason"],
                  f"{folder}/{key}: unexplained case or invalid measurements")
            gaps.append({"id": key, "status": row["status"], "reason": row["reason"]})
            continue
        summary = row["summary"]
        speedup[summary["speedup_status"]] += 1
        scaling[summary["scaling_status"]] += 1
        series = row["measurement"]["samples"]
        check(len(series) == int(row["requested"]["repetitions"]), f"{folder}/{key}: missing repetitions")
        for i, sample in enumerate(series, 1):
            saved = next(samples, None)
            check(saved and saved["id"] == key and int(saved["repetition"]) == sample["repetition"] == i,
                  f"{folder}/{key}: missing or reordered sample")
            for field, value in sample.items():
                if field.endswith("_ms"):
                    check((value is None and saved[field] == "") or
                          (value is not None and math.isfinite(value) and value >= 0 and float(saved[field]) == value),
                          f"{folder}/{key}: inconsistent {field}")
            count += 1
        wall = [s["wall_ms"] for s in series]
        q1, _, q3 = statistics.quantiles(wall, method="inclusive")
        t = statistics.median(wall)
        check(t == summary["wall_ms"]["median"] and q3 - q1 == summary["wall_ms"]["iqr"],
              f"{folder}/{key}: inconsistent median or IQR")
        if summary["speedup_status"] == "ok":
            check(t and row["comparison"] == "passed" and
                  summary["speedup"] == statistics.median(s["cpu_ms"] for s in series) / t,
                  f"{folder}/{key}: inconsistent speedup")
        else:
            check(summary["speedup"] is None, f"{folder}/{key}: unexpected speedup")
        if summary["scaling_status"] == "ok":
            p = summary.get("cpu_threads") or summary["gpu_count"]
            baseline = "one_worker_ms" if summary.get("cpu_threads") else "one_gpu_ms"
            speed = statistics.median(s[baseline] for s in series) / t
            check(p and speed == summary["strong_scaling_speedup"] and speed / p == summary["parallel_efficiency"],
                  f"{folder}/{key}: inconsistent parallel efficiency")
        else:
            check(summary["parallel_efficiency"] is summary["strong_scaling_speedup"] is None,
                  f"{folder}/{key}: scaling without a baseline")
    check(next(samples, None) is None, f"{folder}: extra samples")
    return {"run_id": run, "report_sha256": digest(raw), "binary_sha256": identity["binary_sha256"],
            "config_sha256": report["config_sha256"], "replay_of": report.get("replay_of"),
            "totals": totals, "omitted": report["omitted"], "samples": count,
            "speedup_status": dict(speedup), "scaling_status": dict(scaling), "exceptions": gaps}


def review(read, summary):
    """Select only the validated invocations, even after repeating a notebook cell."""
    meta = json.loads(read("metadata.json"))
    check(meta["run_id"] == summary["run_id"] and meta["revision"] == summary["revision"],
          "Mixed run or revision")
    source_hash = digest(read("sources.zip"))
    check(meta["sources_sha256"] == source_hash, "Different source tree")
    if meta.get("provenance") == "embedded notebook sources":
        check(source_hash == meta["revision"], "Standalone source mismatch")
    commands = [json.loads(line) for line in read("commands.jsonl").splitlines()]
    check(commands and all(c["run_id"] == meta["run_id"] for c in commands), "Invalid command log")
    suites = {}
    for target in (["cpu", "cuda"] if meta["build_cuda"] else ["cpu"]):
        suites[target] = test_results(read(f"tests-{target}.xml"), target)
        check(set(suites[target]["skipped"]) <= {"cuda.multi_gpu"}, "Missing required device or CPU test")
    if meta["build_cuda"]:
        multi = "unavailable" if suites["cuda"]["skipped"] else "passed"
        check(summary["multi_gpu_validation"] == multi and summary["batch_validation"] == "passed",
              "CUDA batch and test results disagree")
    # Bind the selected reports to the actual subprocesses in this session.
    # Two sessions can use the same source, inputs and even the same binary.
    reports = {c["log"]: c["report_sha256"] for c in commands if "report_sha256" in c and c["returncode"] == 0}
    runs = {}
    for key in ("benchmark", "cpu_threaded", "comparison", "scheduling", "scaling", "replay", "extra"):
        folder = summary.get(key + "_folder")
        if folder:
            runs[key] = inspect_campaign(read, folder, meta)
            check(reports.get(folder + ".log") == runs[key]["report_sha256"],
                  f"{folder}: report does not match the recorded command")
    original, replay = runs["benchmark"], runs["replay"]
    check(replay["replay_of"] == {k: original[k] for k in ("run_id", "report_sha256")}
          and replay["run_id"] != original["run_id"] and
          all(original[k] == replay[k] for k in ("binary_sha256", "config_sha256", "totals", "omitted", "samples")),
          "Smoke replay and original disagree")
    check("cpu_threaded" in runs and len({r["run_id"] for r in runs.values()}) == len(runs),
          "Missing or duplicate benchmark")
    matrix = json.loads(read("matrix.json"))
    check(matrix["run_id"] == meta["run_id"], "Matrix from a different run")
    suffixes = {"cpu": ["cpu"], "cpu-threaded": ["cpu", "threaded"],
                "cuda-naive": ["cpu", "gpu"], "cuda-optimized": ["cpu", "gpu", "optimized"]}
    for suffix in suffixes[matrix["backend"]]:
        record = json.loads(read(f"matrix-{suffix}-execution.json"))
        check(record["workload"] == matrix["workload"] and
              (suffix == "cpu" or record["comparison"]["status"] == "passed"), "Matrix workload mismatch")
    return {"tests": suites, "campaigns": runs, "sources_sha256": source_hash,
            "commands": len(commands), "matrix_backend": matrix["backend"]}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def package(directory, summary, required):
    """Keep diagnostics downloadable even if acceptance failed or a cell was skipped."""
    paths = {p.relative_to(directory).as_posix(): p for p in directory.rglob("*")
             if p.is_file() and not p.is_symlink() and directory.resolve() in p.resolve().parents}
    if not summary["missing"]:
        # Drop earlier invocations of repeated cells from a successful delivery.
        try:
            missing = set(required) - paths.keys()
            check(not missing, f"Missing required files: {sorted(missing)}")
            check(digest(pack_sources(read_inputs())) == digest(paths["sources.zip"].read_bytes()),
                  "Build inputs changed after section 07")
            summary["integration"] = review(lambda name: paths[name].read_bytes(), summary)
            paths = {name: paths[name] for name in required}
        except (ValueError, KeyError, TypeError, IndexError, OSError, ArithmeticError, ElementTree.ParseError,
                csv.Error) as error:
            summary["missing"].append(f"M09 verification failed: {error}")
    summary["complete"] = not summary["missing"]
    summary["integration_validation"] = "passed" if summary["complete"] else "unverified"
    paths["export.json"] = directory / "export.json"
    write_json(paths["export.json"], summary)
    paths.pop("manifest.json", None)
    destination = directory.with_name(directory.name + ".zip")
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        manifest = {"schema": "steganocuda.evidence.v1", "run_id": directory.name, "files": {}}
        for name, path in sorted(paths.items()):
            data = path.read_bytes()
            manifest["files"][name] = {"bytes": len(data), "sha256": digest(data)}
            archive.writestr(name, data)
        write_json(directory / "manifest.json", manifest)
        archive.write(directory / "manifest.json", "manifest.json")
    return destination


def verify(path):
    """Check all bytes before interpreting the data. Never execute archived commands."""
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        names = archive.namelist()
        check(manifest["schema"] == "steganocuda.evidence.v1" and len(names) == len(set(names))
              and set(names) == set(manifest["files"]) | {"manifest.json"}, "Invalid file inventory")
        for name, record in manifest["files"].items():
            data = archive.read(name)
            check(record == {"bytes": len(data), "sha256": digest(data)}, f"Modified file: {name}")
        summary = json.loads(archive.read("export.json"))
        check(summary["run_id"] == manifest["run_id"] and summary["complete"] and not summary["missing"]
              and summary["integration_validation"] == "passed", "Incomplete diagnostics: see export.json")
        check(summary["integration"] == review(archive.read, summary), "Different evidence summary")
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="M09 diagnostics ZIP")
    try:
        result = verify(parser.parse_args().archive)
        print("Verified", result["run_id"], result["integration"]["tests"])
        for name, run in result["integration"]["campaigns"].items():
            print(name, run["totals"], "omitted", run["omitted"]["count"], "samples", run["samples"])
    except (ValueError, KeyError, TypeError, IndexError, OSError, ArithmeticError, ElementTree.ParseError,
            csv.Error, zipfile.BadZipFile) as error:
        parser.error(str(error))
