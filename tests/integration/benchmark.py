"""M07 end-to-end CLI and sweep invariants, no CUDA device required."""

import csv
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import uuid
from unittest.mock import patch
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
import run
from sweep import SCHEMA, parse_config

CLI = Path(sys.argv[1]).resolve()
IMAGE = {"synthetic": "uniform", "width": 37, "height": 11, "seed": 42}


def config(*cases):
    return json.dumps({"schema": SCHEMA, "cases": list(cases)})


def call(*args, expected=0):
    p = subprocess.run([str(CLI), *args], cwd=ROOT, capture_output=True, text=True)
    if p.returncode != expected:
        raise AssertionError((p.returncode, p.stdout, p.stderr))
    return p


def sweep_rules():
    params = config({"id": "test", "options": {"rs-block-dim": "4,4", "merge-block-dim": 128},
                     "sweep": {"threads-per-block": [32, 64], "warps-per-block": [1],
                               "num-blocks": [2, 4], "grid-dim": ["4,2"]}})
    parsed = parse_config(params, {"block-dim": "8,4", "rs-block-dim": "8,2"})
    rows = list(parsed.candidates())
    assert len(rows) == parsed.count == 9
    for row in rows:
        opts = row["requested"]
        assert opts["block-dim"] == "8,4" and opts["rs-block-dim"] == "8,2" and opts["merge-block-dim"] == "128"
        assert not {"threads-per-block", "warps-per-block"} & opts.keys()
        assert row["sources"]["block-dim"] == "cli"
    assert "rs-block-dim" not in next(parse_config(params, {"block-dim": "16,8"}).candidates())["requested"]
    for bad in ('{"schema":1,"schema":2}', config({"id": "a", "sweep": {"width": []}}),
                config({"id": "a", "repeat": 2**63, "sweep": {"width": [1, 2]}}),
                config({"id": "a", "options": {"threads-per-block": 32, "warps-per-block": 1}}),
                config({"id": "a", "options": {"output": "never"}})):
        try:
            parse_config(bad, {})
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    # Equivalent effective blocks collapse even if the request used warps.
    def key(row, shape, uuid="GPU-a"):
        return run.fingerprint(row, {"block_dim": shape, "uuid": uuid, "free_bytes_before_allocation": 123})
    assert key(rows[0], [128, 1]) == key(rows[-1], [128, 1])
    assert key(rows[0], [16, 8]) != key(rows[0], [32, 4])
    assert key(rows[0], [16, 8]) != key(rows[0], [16, 8], "GPU-b")


def end_to_end(folder):
    inp, dest = folder / "test config.json", folder / "run one"
    cover = "tests/fixtures/tiny.pgm"
    trial, manifest = folder / "test.pgm", folder / "trial.json"
    call("generate", "--input", cover, "--output", trial, "--manifest", manifest, "--rate", "0.5", "--seed", "42")
    cases = config(
        {"id": "analysis", "options": IMAGE, "repeat": 2, "sweep": {"backend": ["cpu", "cpu-serial"]}},
        {"id": "batch", "options": {**IMAGE, "algorithm": "batch", "matrix-count": 3, "batch-size": 2}},
        {"id": "trial", "options": {"algorithm": "generate", "input": cover, "rate": "0.5", "seed": 42}},
        {"id": "fidelity", "options": {"algorithm": "verify", "cover": cover, "input": str(trial),
                                       "manifest": str(manifest)}},
        {"id": "cpu_threads", "options": {**IMAGE, "cpu-threads": 2}},
        {"id": "invalid", "options": {**IMAGE, "threads-per-block": 8}},
        {"id": "missing", "options": {"input": "missing-input-benchmark.pgm"}},
        {"id": "huge", "options": {**IMAGE, "width": 1000000}},
        {"id": "changed", "options": {**IMAGE, "seed": 43}},
        {"id": "bounded", "repeat": 10**10, "options": IMAGE})
    inp.write_text(cases, encoding="utf-8")
    args = ("benchmark", "--config", inp, "--output", dest, "--max-cases", "12", "--max-bytes", "1048576")
    call(*args, expected=3)  # missing file, then continue with the remaining cases
    report = json.loads((dest / "report.json").read_bytes())
    rows = report["cases"]
    assert report["environment"]["source"]["build"]["compiler"]
    assert report["omitted"] == {"reason": "max-cases", "count": 10**10}
    assert [r["status"] for r in rows] == (["passed"] * 2 + ["duplicate"] * 2 + ["passed"] * 3 +
                                           ["unsupported"] * 2 + ["failed", "skipped", "passed"]), rows
    assert rows[2]["duplicate_of"] == rows[0]["id"] and rows[3]["duplicate_of"] == rows[1]["id"]
    assert rows[0]["plan_id"] != rows[-1]["plan_id"]
    assert rows[4]["result"]["jobs"][2]["id"] == 2 and rows[4]["summary"]["pixels"] == 37 * 11 * 3
    assert rows[5]["result"]["experiment_id"] == rows[6]["result"]["experiment_id"]
    with (dest / "samples.csv").open(encoding="utf-8", newline="") as f:
        samples = list(csv.DictReader(f))
    assert len(samples) == 60 and len(report["figures"]) == 4
    for figure in report["figures"]:
        ElementTree.parse(dest / figure)
        assert "speedup" not in figure
    for row in rows:
        series = [float(s["wall_ms"]) for s in samples if s["id"] == row["id"]]
        if row["status"] != "passed":
            assert not series and row["summary"] is None
            continue
        assert len(series) == 10 and row["summary"]["speedup"] is None
        q1, median, q3 = statistics.quantiles(series, method="inclusive")
        assert row["summary"]["wall_ms"]["median"] == statistics.median(series)
        assert row["summary"]["wall_ms"]["iqr"] == q3 - q1
    call(*args, expected=2)
    assert json.loads((dest / "report.json").read_bytes()) == report
    call("benchmark", "--config", inp, "--output", folder / "limited", "--max-seconds", "1e-12", expected=3)
    timeout = json.loads((folder / "limited/report.json").read_bytes())
    assert timeout["omitted"]["reason"] == "max-seconds" and not timeout["cases"]


def reject_mismatch(folder):
    parsed = parse_config(config({"id": "corrupt", "options": IMAGE}), {})
    original = run.invoke

    def corrupt(*args):
        data = original(*args)
        if args[2] == "measure":
            data["result"]["histogram"][0] += 1
        return data

    with patch.object(run, "invoke", corrupt), run.Archive(folder, {}) as archive:
        assert run.execute(parsed, CLI, archive) == 3
    data = json.loads((folder / "report.json").read_bytes())
    assert data["totals"] == {"mismatch": 1} and not data["figures"]
    assert "measurement" not in data["cases"][0]
    assert len((folder / "samples.csv").read_text().splitlines()) == 1
    assert run.classify(2, "CUDA unavailable in this CPU-only build") == "unavailable"


def ratio_checks():
    # Test the summary formulas with fixed numbers. These records are never
    # emitted as experimental evidence and do not require a physical device.
    for n in (1, 2):
        req = {"algorithm": "batch", "backend": "cuda-optimized", "warmup": "1", "repetitions": "10"}
        owners, workers, jobs = [], [], []
        for i in range(n):
            device = {"uuid": f"test-{i}", "pci_bus_id": str(i)}
            shape = {"width": 4, "height": 1, "effective": {"kernels": []}}
            owners.append({**device, "ids": [i], "shapes": [shape]})
            transfer = {"image_ids": [i], "effective": {"device": device, "kernels": []}}
            workers.append({**device, "planned_ids": [i], "completed_ids": [i],
                            "transfers": [transfer], "error": None})
            jobs.append({"id": i, "worker": i, "raster_id": "test", "status": "ok",
                         "comparison": "passed", "analysis": {"backend": req["backend"]}})
        plan = {"inputs": [{"width": 4, "height": 1}] * n, "workers": owners}
        row = {"requested": req, "plan": plan, "repeat": 1}
        row["plan_id"] = run.fingerprint(row, plan)
        result = {"backend": req["backend"], "status": "ok", "gpu_count": n, "participating_gpu_count": n,
                  "succeeded": n, "workers": workers, "jobs": jobs}
        times = {"wall_ms": 8, **dict.fromkeys(run.INTERVALS, 1)}
        samples = [dict(wall_ms=10, cpu_ms=5, dispatch_ms=9, workers=[times] * n,
                        one_gpu_ms=16 if n == 2 else None) for _ in range(10)]
        payload = dict(plan=plan, result=result, measurement={"samples": samples}, setup_ms=1, preparation_ms=2)
        run.summarize(row, payload)
        stats = row["summary"]
        assert stats["speedup"] == 0.5 and stats["kernel_ms"]["median"] == n
        assert stats["parallel_efficiency"] == (0.8 if n == 2 else None)
        result["participating_gpu_count"] = 1
        run.summarize(row, payload)
        assert row["summary"]["parallel_efficiency"] is None


if __name__ == "__main__":
    sweep_rules()
    ratio_checks()
    # Create files next to the executable so Python and native subprocesses
    # share the same directory even with a virtualized Windows temp folder.
    work = CLI.parent / ("benchmark-" + uuid.uuid4().hex)
    work.mkdir()
    try:
        end_to_end(work)
        reject_mismatch(work / "corrupted")
    finally:
        if work.resolve().parent == CLI.parent:
            shutil.rmtree(work)
