"""M08A CPU command, batch ownership and paired scaling checks."""

import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from xml.etree import ElementTree

CLI = Path(sys.argv[1]).resolve()
ROOT = Path(__file__).resolve().parents[2]
CPU = ["--backend", "cpu-threaded", "--cpu-threads", "3"]
COVER = ROOT / "tests/fixtures/analysis.pgm"


def call(*args, expected=0):
    p = subprocess.run([CLI, *args], cwd=ROOT, capture_output=True, text=True, timeout=180)
    if p.returncode != expected:
        raise AssertionError((p.returncode, args, p.stdout, p.stderr))
    return p.stdout


def exercise(folder):
    for bad in (["--cpu-threads", "0"], ["--schedule", "round-robin"], ["--chunk-size", "0"],
                ["--cpu-threads", "257"], ["--device", "0"], ["--num-blocks", "4"]):
        call("analyze", "--input", COVER, "--backend", "cpu-threaded", *bad, expected=2)
    call("analyze", "--input", COVER, "--backend", "cpu", "--cpu-threads", "2", expected=2)
    call("batch", "--input-dir", COVER.parent, *CPU, "--gpu-count", "1", expected=2)
    for count in (1, 3):
        path = folder / f"{count}.json"
        call("analyze", "--input", COVER, "--backend", "cpu-threaded", "--cpu-threads", str(count),
             "--schedule", "dynamic", "--chunk-size", "4", "--execution-output", path)
        report = json.loads(path.read_bytes())
        assert report["comparison"]["status"] == "passed"
        effective = report["effective"]
        assert effective["device"] is None and not effective["kernels"]
        assert [(a["unit"], a["work_items"], a["chunks"]) for a in effective["stages"]] == [
            ("pixels", 30, 8), ("groups", 6, 2)]
        stats = report["performance"]
        assert stats["gpu_count"] == 0 and stats["cuda_ms"] is None
        med = lambda key: statistics.median(stats[key]["samples"])
        assert stats["speedup"] == med("cpu_ms") / med("threaded_ms")
        assert stats["strong_scaling_speedup"] == med("one_worker_ms") / med("threaded_ms")
        assert stats["parallel_efficiency"] == stats["strong_scaling_speedup"] / count
    tiny = folder / "tiny.json"
    call("analyze", "--input", COVER.parent / "tiny.pgm", *CPU, "--repetitions", "1",
         "--execution-output", tiny)
    record = json.loads(tiny.read_bytes())
    assert record["performance"] is None and record["effective"]["stages"][1]["status"] == "no_work"
    trial, manifest = folder / "trial.pgm", folder / "manifest.json"
    call("generate", "--input", COVER, "--rate", "0.5", "--seed", "42",
         "--manifest", manifest, "--output", trial, *CPU, "--schedule", "dynamic", "--chunk-size", "3")
    result = json.loads(call("verify", "--input", trial, "--cover", COVER, "--manifest", manifest,
                             *CPU, "--format", "json"))
    assert result["backend"] == "cpu-threaded" and result["status"] == "ok"

    # Disparate sizes, a repeated path, a short final chunk, and an invalid file.
    big = folder / "larger.pgm"
    big.write_bytes(b"P5\n257 129\n255\n" + bytes(range(129)) * 257)
    listing = folder / "images.txt"
    valid = [big, COVER, big, trial, COVER.parent / "tiny.pgm"]
    listing.write_text("\n".join(map(str, [*valid[:1], folder / "missing.pgm", *valid[1:]])), encoding="utf-8")
    for policy in ("static", "dynamic"):
        report = json.loads(call("batch", "--input-list", listing, *CPU, "--schedule", policy,
                                 "--batch-size", "1", "--chunk-size", "2", expected=3))
        assert report["status"] == "partial" and report["succeeded"] == 5
        assert report["peak_raster_bytes"] == 257 * 129 and report["peak_reserved_images"] == 1
        assert [j["id"] for j in report["jobs"]] == list(range(6))
        assert report["jobs"][1]["status"] == "input_error" and report["jobs"][-1]["status"] == "ok"
        owners = [j["worker"] for j in report["jobs"]]
        assert owners[::2] == owners[1::2]
        assert sorted(i for w in report["workers"] for i in w["claimed_ids"]) == list(range(6))
        if policy == "static":
            assert owners == [0, 0, 1, 1, 2, 2]
        else:
            assert all(w["planned_ids"] is None for w in report["workers"])
    listing.write_text("\n".join(map(str, valid)), encoding="utf-8")
    return listing, trial, manifest


def benchmark(folder, listing, trial, manifest):
    config = folder / "threaded.json"
    dest = folder / "results"
    config.write_text(json.dumps({
        "schema": "steganocuda.benchmark.v1",
        "defaults": {"backend": "cpu-threaded", "cpu-threads": 2, "chunk-size": 2},
        "cases": [
            {"id": "image", "options": {"input": str(COVER)}, "sweep": {"schedule": ["static", "dynamic"]}},
            {"id": "alias", "options": {"input": str(COVER)}},
            {"id": "generate", "options": {"algorithm": "generate", "input": str(COVER), "seed": 42, "rate": 0.5}},
            {"id": "verify", "options": {"algorithm": "verify", "cover": str(COVER), "input": str(trial),
                                         "manifest": str(manifest)}},
            {"id": "mixed", "options": {"algorithm": "batch", "input-list": str(listing)},
             "sweep": {"schedule": ["static", "dynamic"]}},
        ]}), encoding="utf-8")
    call("benchmark", "--config", config, "--output", dest)
    data = json.loads((dest / "report.json").read_bytes())
    assert data["totals"] == {"passed": 6, "duplicate": 1}, data["totals"]
    assert data["cases"][2]["duplicate_of"] == "image.1.1"
    # Assignment and time may vary. Each input must keep its position and analysis.
    mixed = [[(job["id"], job["raster_id"], job["analysis"]) for job in row["result"]["jobs"]]
             for row in data["cases"] if row["case"] == "mixed"]
    assert len(mixed) == 2 and mixed[0] == mixed[1]
    assert "batch-efficiency-1.svg" in data["figures"]
    for figure in data["figures"]:
        ElementTree.parse(dest / figure)
    with (dest / "samples.csv").open("r", newline="", encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    assert len(samples) == 60
    for row in data["cases"]:
        if row["status"] != "passed":
            continue
        stats = row["summary"]
        assert not stats["gpu_count"] and row["comparison"] == "passed"
        raw = [s for s in samples if s["id"] == row["id"]]
        assert len(raw) == 10 and all(not s["one_gpu_ms"] for s in raw)
        median = lambda k: statistics.median(float(s[k]) for s in raw)
        scale = median("one_worker_ms") / median("wall_ms")
        assert math.isclose(stats["speedup"], median("cpu_ms") / median("wall_ms"))
        assert stats["strong_scaling_speedup"] == scale and stats["parallel_efficiency"] == scale / 2
        if row["case"] == "mixed":
            for sample in raw:
                workers = json.loads(sample["workers"])
                assert sorted(i for w in workers for i in w["claimed_ids"]) == list(range(5))
        else:
            assert all(json.loads(s["cpu_stages"]) for s in raw)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=CLI.parent) as tmp:
        folder = Path(tmp)
        benchmark(folder, *exercise(folder))
