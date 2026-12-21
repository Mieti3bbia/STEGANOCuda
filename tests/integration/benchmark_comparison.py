"""M07B sweep, cross-backend agreement, ratios and real CLI export."""

import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from comparison import Comparison, NAMES, RATIOS, break_even
from curves import comparison_charts
from report import INTERVALS
from sweep import parse_config

CLI = Path(sys.argv[1]).resolve()
CONFIG = ROOT / "benchmarks/configs/comparison.json"


def sweep_checks():
    config = parse_config(CONFIG.read_bytes(), {})
    rows = list(config.candidates())
    assert len(rows) == len({row["id"] for row in rows}) == config.count == 72
    assert config.limits["max-cases"] >= config.count
    assert all(r["requested"]["repetitions"] == "30" for r in rows)
    inputs = set()
    for i in range(0, len(rows), 4):
        group = [r["requested"] for r in rows[i:i+4]]
        assert {r["backend"] for r in group} == NAMES.keys()
        workload, = {(int(r["width"]), int(r["height"]), r["synthetic"], r["seed"]) for r in group}
        assert workload[0] == workload[1]
        inputs.add(workload)
    assert inputs == {(side, side, dist, "42") for side in (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
                      for dist in ("uniform", "skewed")}
    raw = config.raw
    for change in ({"sides": [32, 32]}, {"sides": [32, 16]}, {"sides": [0, 1]},
                   {"distributions": ["uniform", "uniform"]}, {"seed": -1},
                   {"distributions": ["missing"]}):
        invalid = dict(raw, comparison={**raw["comparison"], **change})
        reject(invalid)
    reject(dict(raw, cases=raw["cases"][:-1]))
    reject(dict(raw, cases=[dict(raw["cases"][0], repeat=2), *raw["cases"][1:]]))
    reject(raw, {"backend": "cpu"})
    reject(raw, {"width": "123"})
    reject(raw, {"algorithm": "batch"})


def reject(data, overrides=None):
    try:
        parse_config(json.dumps(data), overrides or {})
    except ValueError:
        return
    raise AssertionError("invalid comparison accepted")


def crossings():
    def result(*values):
        return break_even([dict(distribution="test", side=32 << i, speed=s)
                           for i, s in enumerate(values)], "speed")

    assert result(None, None)["status"] == "unavailable"
    assert result(.8, 1)["status"] == "no_win"
    assert result(2, 1.01)["status"] == "always_faster"
    assert result(2, .5)["status"] == "lost_lead"
    assert result(.5, 1.2)["sustained_from_side"] is None
    gap = result(.4, None, 2, 3)
    assert gap["status"] == "incomplete" and not gap["transitions"] and gap["first_faster_side"] is None
    curve = result(.5, 1, 1.2, .9, 1.1, 1.4)
    assert curve["first_faster_side"] == 128 and curve["sustained_from_side"] == 512
    assert curve["status"] == "multiple_crossings" and curve["ties"] == [64]
    assert [(t["lower_side"], t["upper_side"], t["direction"]) for t in curve["transitions"]] == [
        (64, 128, "gain"), (128, 256, "loss"), (256, 512, "gain")]


def arithmetic():
    # Fixed unit values only. No timing data from this test is archived.
    study = Comparison({"sides": [16, 32], "distributions": ["uniform"], "seed": 42}, INTERVALS)
    for side in (16, 32):
        for backend, elapsed, paired in zip(NAMES, (50, 8, 4, 2), (50, 24, 16, 10)):
            req = dict(backend=backend, synthetic="uniform", width=str(side))
            src = dict(width=side, height=side, seed=42, distribution="uniform", generator="matrix.v1")
            plan = dict(scope="compute_wall", backend=backend, inputs=[src], uuid="A")
            data = dict(plan=plan, measurement={"raster_id": "id"},
                        result=dict(backend=backend, width=side, height=side, histogram=[1]))
            assert study.matches(req, data)
            assert not study.matches(req, dict(data, measurement={"raster_id": "other"}))
            assert not study.matches(req, dict(data, result=dict(data["result"], histogram=[2])))
            if backend.startswith("cuda"):
                assert not study.matches(req, dict(data, plan=dict(plan, uuid="B")))
            metrics = {k: {"median": 0.125} for k in INTERVALS}
            metrics["kernel_ms"]["median"] = 1.5 if backend == "cuda-naive" else .5
            metrics["cpu_ms"] = {"median": paired}
            metrics["wall_ms"] = dict(median=elapsed, q1=elapsed-.5, q3=elapsed+.5, iqr=1)
            study.record(dict(requested=req, id=backend, status="passed", summary=metrics))
    summary = study.summary()
    assert summary["status"] == "passed"
    point = summary["points"][0]
    assert point["optimized_vs_serial"] == 5 and point["naive_vs_serial"] == 4
    assert point["optimized_vs_threaded"] == 4 and point["threaded_vs_serial"] == 3
    assert point["optimization_speedup"] == 2 and point["kernel_optimization_speedup"] == 3
    charts = dict(comparison_charts("uniform", summary["points"]))
    assert len(charts) == 6
    for chart in charts.values():
        ElementTree.fromstring(chart)
    point["optimized_ms"] = point["optimized_kernel_ms"] = 0
    assert study.summary()["status"] == "incomplete"
    assert point["optimization_speedup"] is None and point["kernel_optimization_speedup"] is None


def integration(folder):
    config = json.loads(CONFIG.read_bytes())
    config["comparison"].update(sides=[32, 65], distributions=["uniform", "gradient"])
    path = folder / "test.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    output = folder / "results"
    args = [CLI, "benchmark", "--config", path, "--repetitions", "10", "--warmup", "1", "--output"]
    subprocess.run([*args, output], cwd=ROOT, check=True, timeout=180)
    report = json.loads((output / "report.json").read_bytes())
    data = report["comparison"]
    assert data["status"] in ("cpu_only", "passed")
    gpu = data["status"] == "passed"
    assert report["totals"] == ({"passed": 16} if gpu else {"passed": 8, "unavailable": 8})
    assert len(report["figures"]) == (12 if gpu else 4)
    for figure in report["figures"]:
        ElementTree.parse(output / figure)
    with (output / "comparison.csv").open(newline="", encoding="utf-8") as f:
        points = list(csv.DictReader(f))
    with (output / "break-even.csv").open(newline="", encoding="utf-8") as f:
        brackets = list(csv.DictReader(f))
    assert len(points) == len(data["points"]) == 4 and len(brackets) == len(RATIOS) * 2
    for point in points:
        assert point["run_id"] == report["run_id"]
        assert bool(point["seed"]) == (point["distribution"] == "uniform")
        for backend, prefix in NAMES.items():
            case, = [r for r in report["cases"] if r["id"] == point[prefix + "_id"]]
            assert case["requested"]["backend"] == backend
            if case["status"] == "unavailable":
                assert not point[prefix + "_ms"] and not point["optimization_speedup"]
                continue
            assert case["measurement"]["raster_id"] == point["raster_id"]
            times = case["measurement"]["samples"]
            wall = statistics.median(s["wall_ms"] for s in times)
            assert float(point[prefix + "_ms"]) == wall
            if prefix != "serial":
                serial = statistics.median(s["cpu_ms"] for s in times)
                assert math.isclose(float(point[prefix + "_vs_serial"]), serial / wall)
    # A truncated study can keep raw measurements but cannot certify a crossover.
    subprocess.run([*args, folder/"short", "--max-cases", "2"], cwd=ROOT, check=True)
    partial = json.loads((folder/"short/report.json").read_bytes())
    assert partial["omitted"]["count"] == 14 and partial["comparison"]["status"] == "incomplete"
    assert all(r["status"] in ("incomplete", "unavailable") for r in partial["comparison"]["break_even"])


if __name__ == "__main__":
    sweep_checks()
    crossings()
    arithmetic()
    with tempfile.TemporaryDirectory(dir=CLI.parent) as tmp:
        integration(Path(tmp))
