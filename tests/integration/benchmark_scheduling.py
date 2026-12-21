"""M08B. Exercise real CLI availability and test the exporter with deterministic records."""

import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from report import Archive, INTERVALS
from run import fingerprint, summarize
from scheduling import Scheduling, check_schedule
from sweep import parse_config

CLI = Path(sys.argv[1]).resolve()
CONFIG = ROOT / "benchmarks/configs/scheduling.json"


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("invalid input accepted")


def small_config():
    raw = json.loads(CONFIG.read_bytes())
    config = parse_config(CONFIG.read_bytes(), {})
    rows = list(config.candidates())
    assert len(rows) == len({r["id"] for r in rows}) == config.count == 36
    assert {r["requested"]["repetitions"] for r in rows} == {"30"}
    reject(parse_config, CONFIG.read_bytes(), {"backend": "cpu"})
    for change in ({"chunks": [1, 1]}, {"blocks": 0}, {"tiles": [[1, -3]]}):
        reject(parse_config, json.dumps(dict(raw, scheduling={**raw["scheduling"], **change})), {})
    raw["cases"][1]["options"]["seed"] = 0
    reject(parse_config, json.dumps(raw), {})
    raw["cases"] = raw["cases"][:1]
    raw["scheduling"] = dict(tiles=[[3, 2]], chunks=[1, 4], blocks=3)
    raw["defaults"].update(width=7, height=3, warmup=1, repetitions=10)
    return parse_config(json.dumps(raw), {})


def fixture(row):
    # Hand-sized tiles include two clipped edges. One block wins all
    # dynamic claims. This is a valid, deliberately unbalanced assignment.
    req = row["requested"]
    mode = req["tile-schedule"]
    chunk = int(req["tiles-per-claim"]) if mode == "dynamic" else None
    wall = {"contiguous": 6, "cyclic": 3, "per-tile": 4, "dynamic": 2}[mode]
    kernels, traces = [], []
    for kernel, counts in [("histogram", [6, 6, 2, 3, 3, 1]), ("rs", [2, 1])]:
        n = len(counts)
        blocks = n if mode == "per-tile" else 3
        owners = {"per-tile": list(range(n)), "cyclic": [i % blocks for i in range(n)],
                  "dynamic": [1]*n, "contiguous": [0, 0, 1, 1, 2, 2] if n == 6 else [0, 1]}[mode]
        work = [sum(w for w, b in zip(counts, owners) if b == i) for i in range(blocks)]
        mean = sum(work)/blocks
        wins = (n+chunk-1)//chunk if chunk else 0
        attempts = [1, wins+1, 1] if chunk else [0]*blocks
        traces.append(dict(kernel=kernel, unit="pixels" if n == 6 else "groups", scope="separate_diagnostic",
                           owners=owners, tiles_per_block=[owners.count(i) for i in range(blocks)],
                           items_per_block=work, attempts_per_block=attempts, idle_blocks=work.count(0),
                           successful_claims=wins, exhausted_claims=blocks if chunk else 0,
                           queue_atomics=sum(attempts), shared_bin_atomics=21 if n == 6 else 0,
                           load_balance_efficiency=mean/max(work), imbalance=max(work)/mean-1,
                           coefficient_of_variation=statistics.pstdev(work)/mean, control_ms=[wall/10]*10))
        kernels.append(dict(kernel=kernel, tile_schedule=mode, tile_width=3, tile_height=2, blocks=blocks,
                            tile_count=n, work_items=sum(work), trace_assignments=True, tiles_per_claim=chunk,
                            aggregation="block", reduction="shuffle", block_dim=[32, 8, 1], grid_dim=[blocks, 1, 1],
                            status="completed"))
    gpu = dict(backend="cuda-optimized", device=dict(uuid="test", sm_count=2), kernels=kernels,
               assignment_traces=traces, cuda_naive_check="passed")
    plan = dict(scope="compute_wall", uuid="test", inputs=[dict(width=7, height=3)],
                shapes=[dict(effective=dict(kernels=[dict(k, status="planned") for k in kernels]))])
    row.update(plan=plan, reason=None, plan_id=fingerprint(row, plan))
    samples = [dict(cpu_ms=4, wall_ms=wall, histogram_ms=0.07, rs_ms=0.03,
                    **dict.fromkeys(INTERVALS, 0.1)) for _ in range(10)]
    return dict(plan=plan, reference=dict(backend="cpu-serial"), result=dict(backend="cuda-optimized"),
                measurement=dict(effective=gpu, samples=samples, raster_id="id"), setup_ms=0, preparation_ms=0)


def exporter(config, folder):
    study = Scheduling(config)
    with Archive(folder, dict(config=config.raw, run_id="fixture")) as archive:
        for row in config.candidates():
            payload = fixture(row)
            summarize(row, payload, study)
            study.record(row)
            archive.record(row)
            assert not study.matches(row["requested"], dict(payload, measurement=dict(payload["measurement"],
                                                                                     raster_id="different")))
        archive.finish({}, study)
    report = json.loads((folder/"report.json").read_bytes())
    for fig in report["figures"]:
        ElementTree.parse(folder/fig)
    assert len(report["figures"]) == 3 and report["scheduling"]["status"] == "passed"
    for filename, rows in [("blocks", 32), ("controls", 100), ("scheduling", 5), ("samples", 50)]:
        with (folder/(filename+".csv")).open(encoding="utf-8", newline="") as stream:
            assert len(list(csv.DictReader(stream))) == rows
    point = report["scheduling"]["points"][-1]
    assert point["chunk"] == 4 and point["speedup_vs_contiguous"] == 3 and point["speedup_vs_cyclic"] == 1.5
    assert point["wall_delta_vs_contiguous_ms"] == -4 and point["rs_control_delta_vs_cyclic_ms"] < 0
    assert point["histogram_queue_atomics"] == 5 and point["rs_idle_blocks"] == 2
    study.observed.pop("constant.2.1")
    partial = study.summary()
    assert partial["status"] == "incomplete" and partial["points"][-1]["speedup_vs_contiguous"] is None
    last = report["cases"][-1]
    gpu = last["measurement"]["effective"]
    t = gpu["assignment_traces"][0]
    for key, bad in (("owners", [1, 2, 1, 1, 1, 1]), ("owners", []), ("idle_blocks", 0), ("queue_atomics", 1),
                     ("control_ms", []), ("items_per_block", [0, 0, 1]), ("imbalance", 0)):
        old = t[key]
        t[key] = bad
        reject(check_schedule, last["requested"], gpu, 7, 3)
        t[key] = old


def integration(config, folder):
    path = folder / "tiny.json"
    path.write_text(json.dumps(config.raw), encoding="utf-8")
    proc = subprocess.run([CLI, "benchmark", "--config", path, "--output", folder/"results"], cwd=ROOT, timeout=180)
    report = json.loads((folder/"results/report.json").read_bytes())
    assert report["omitted"]["count"] == 0
    if proc.returncode == 3:
        assert report["totals"] == {"unavailable": 5} and report["scheduling"]["status"] == "unavailable"
        assert not report["figures"] and all(r["summary"] is None for r in report["cases"])
    else:
        assert proc.returncode == 0 and report["totals"] == {"passed": 5}
        assert report["scheduling"]["status"] == "passed" and len(report["figures"]) == 3


if __name__ == "__main__":
    config = small_config()
    with tempfile.TemporaryDirectory(dir=CLI.parent) as tmp:
        exporter(config, Path(tmp)/"fixtures")
        integration(config, Path(tmp))
