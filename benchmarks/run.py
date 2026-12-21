"""M07 sweep driver. The native executable is the sole planner and timer."""

import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

from sweep import parse_config, restore_config, unique
from report import Archive, INTERVALS
from comparison import Comparison
from scheduling import Scheduling, check_schedule

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"analyze": "steganocuda.analysis.v1", "batch": "steganocuda.batch.v1",
           "generate": "mt19937_64-subset-v1", "verify": "steganocuda.fidelity.v1"}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def probe(*args):
    try:
        p = subprocess.run(args, cwd=ROOT, capture_output=True, timeout=5, check=True)
        return p.stdout.decode("utf8", errors="replace").strip()
    except (OSError, subprocess.SubprocessError):
        return None


def provenance(binary, digest, dirty):
    if digest and not re.fullmatch("[0-9a-fA-F]{64}", digest):
        raise ValueError("--source-sha256 requires the source archive digest")
    if dirty is not None and (not digest or dirty not in ("true", "false")):
        raise ValueError("--source-dirty requires --source-sha256 and true or false")
    source = {"archive_sha256": digest, "commit": None, "dirty": None, "origin": "unavailable"}
    if digest:
        source.update(origin="operator", dirty=None if dirty is None else dirty == "true")
    elif (ROOT / ".git").exists():
        status = probe("git", "status", "--porcelain", "--untracked-files=normal")
        source.update(origin="git", commit=probe("git", "rev-parse", "HEAD"),
                      dirty=None if status is None else bool(status))
    # A checkout can differ from its binary. Preserve both identities.
    source["binary_sha256"] = sha(binary.read_bytes())
    build = binary.with_name("stegano-build.txt")
    source["build"] = (dict(line.split("=", 1) for line in build.read_text(encoding="utf-8").splitlines()
                            if "=" in line) if build.exists() else None)
    source["driver_sha256"] = sha(b"".join((ROOT / "benchmarks" / f).read_bytes()
                                           for f in ("run.py", "report.py", "sweep.py",
                                                     "comparison.py", "curves.py", "scheduling.py")))
    model = platform.processor()
    if Path("/proc/cpuinfo").exists():
        model = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                      if s.startswith("model name")), model)
    topology = probe("lscpu", "-p=SOCKET,CORE")
    cores = {s for s in (topology or "").splitlines() if re.fullmatch(r"\d+,\d+", s)}
    return {"source": source, "os": platform.platform(), "host": platform.node(), "cpu": model,
            "physical_cores": len(cores) or None, "logical_cpus": os.cpu_count(), "python": platform.python_version(),
            "available_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "driver_inventory": probe("nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total",
                                      "--format=csv,noheader")}


class CaseError(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


def classify(code, diagnostic):
    text = diagnostic.lower()
    if "cpu comparison failed" in text:
        return "mismatch"
    if any(token in text for token in ("unavailable", "cpu-only build", "visible count", "no cuda-capable",
                                       "driver version is insufficient", "cuda driver", "ambiguous physical")):
        return "unavailable"
    if "exceeds --max-bytes" in text or "exceeds benchmark job budget" in text:
        return "skipped"
    if code == 2:
        return "unsupported"
    return "failed"


def invoke(binary, req, phase, limit, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise CaseError("skipped", "max-seconds exhausted")
    args = [str(binary), "__point", "--phase", phase, "--max-bytes", str(limit)]
    for key, value in req.items():
        args.extend(("--" + key, value))
    try:
        process = subprocess.run(args, capture_output=True, timeout=remaining)
    except subprocess.TimeoutExpired as exc:
        raise CaseError("skipped", "max-seconds exhausted during " + phase) from exc
    if process.returncode:
        reason = process.stderr.decode("utf8", errors="replace").replace("\r", "").strip().split("\n\nUsage:")[0]
        raise CaseError(classify(process.returncode, reason), reason or f"exit {process.returncode}")
    return json.loads(process.stdout)


# Effective choices only. Never include a changing free-memory observation,
# automatic/manual provenance or the spelling of an equivalent shape.
IGNORE = {"free_bytes_before_allocation", "automatic_block", "limited_grid", "block_reduced_for_limits",
          "grid_mode", "timing_ms", "max_dynamic_shared_bytes", "source", "chunk_rows_limit"}


def normalized(value):
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items() if k not in IGNORE}
    if isinstance(value, list):
        return [normalized(v) for v in value]
    return value


def fingerprint(row, plan):
    req = row["requested"]
    identity = [req["algorithm"], int(req["warmup"]), int(req["repetitions"]),
                row["repeat"], normalized(plan)]
    return sha(json.dumps(identity, sort_keys=True, allow_nan=False).encode())


def require(valid, reason):
    if not valid:
        raise CaseError("mismatch", reason)


def check_cpu_stages(plan, measured, algorithm):
    source = plan["inputs"][0]
    pixels = source["width"] * source["height"]
    groups = source["width"] // 4 * source["height"]
    domains = {"analyze": [("histogram", "pixels", pixels), ("rs", "groups", groups)],
               "generate": [("fixture", "pixels", pixels)], "verify": [("fidelity", "pixels", pixels)]}
    stages = measured["effective"]["stages"]
    expected = domains[algorithm]
    require(len(stages) == len(expected), "missing CPU stage")
    for stage, (name, unit, items) in zip(stages, expected):
        require((stage["stage"], stage["unit"], stage["work_items"]) == (name, unit, items)
                and stage["status"] == ("completed" if items else "no_work"), "wrong CPU domain")
        check_cpu_workers(plan, stage, items)
        owners = stage["chunk_owners"]
        require(len(owners) == min(stage["chunks"], 4096)
                and stage["trace_truncated"] == (len(owners) < stage["chunks"])
                and all(0 <= w < plan["cpu_threads"] for w in owners), "invalid CPU assignment trace")
        if not stage["trace_truncated"]:
            require([owners.count(w["worker"]) for w in stage["workers"]] ==
                    [w["chunks"] for w in stage["workers"]], "CPU trace and counts differ")
    for sample in measured["samples"]:
        require(len(sample["cpu_stages"]) == len(expected), "missing CPU stage sample")
        for stage, (name, _, items) in zip(sample["cpu_stages"], expected):
            require(stage["stage"] == name, "wrong CPU stage")
            check_cpu_workers(plan, stage, items)


def check_cpu_workers(plan, stage, items):
    workers = stage["workers"]
    p, size = plan["cpu_threads"], plan["chunk_size"]
    chunks = (items + size - 1) // size
    require([w["worker"] for w in workers] == list(range(p if items else 0))
            and sum(w["work_items"] for w in workers) == items
            and sum(w["chunks"] for w in workers) == chunks
            and stage.get("chunks", chunks) == chunks, "incomplete CPU assignment")
    for i, worker in enumerate(workers):
        require(all(math.isfinite(worker[k]) and worker[k] >= 0 for k in ("wall_ms", "finish_gap_ms")),
                "invalid CPU worker time")
        if plan["schedule"] == "static":
            first = (chunks // p) * i + min(i, chunks % p)
            count = chunks // p + (i < chunks % p)
            require(worker["chunks"] == count and worker["work_items"] ==
                    min((first + count) * size, items) - min(first * size, items), "static range changed")


def check_cpu_batch(plan, workers):
    count = len(plan["inputs"])
    owner = [None] * count
    require(len(workers) == plan["cpu_threads"], "wrong number of batch workers")
    for i, worker in enumerate(workers):
        ids = worker["claimed_ids"]
        assigned = plan["workers"][i]["ids"]
        require(assigned is None if plan["schedule"] == "dynamic" else assigned == ids,
                "CPU batch assignment changed")
        for job in ids:
            require(0 <= job < count and owner[job] is None, "invalid or duplicate batch job")
            owner[job] = i
        pixels = sum(plan["inputs"][j]["width"] * plan["inputs"][j]["height"] for j in ids)
        require(worker["pixels"] == pixels and 0 <= worker["capacity_wait_ms"] <= worker["wall_ms"],
                "invalid worker load or wait")
    require(None not in owner and all(i % plan["chunk_size"] == 0 or w == owner[i-1]
                                     for i, w in enumerate(owner)), "missing job or split batch chunk")


def validate_result(req, plan, payload):
    """Check execution records before publishing samples or ratios."""
    result = payload["result"]
    batch = req["algorithm"] == "batch"
    cpu = req["backend"] in ("cpu", "cpu-serial")
    threaded = req["backend"] == "cpu-threaded"
    gpu = not (cpu or threaded)
    backend = "cpu-serial" if cpu else req["backend"]
    if threaded:
        effective = result if batch else payload["measurement"]["effective"]
        require(all(effective[k] == plan[k] for k in ("cpu_threads", "chunk_size", "schedule")),
                "CPU policy changed")
    if not batch:
        expected = dict(payload["reference"])
        actual = dict(result)
        if req["algorithm"] != "generate":
            require(expected.pop("backend") == "cpu-serial" and actual.pop("backend") == backend,
                    "unexpected reference or target backend")
        require(expected == actual, "scientific result differs from the CPU reference")
        measured = payload["measurement"]
        effective = measured["effective"]
        require(effective["backend"] == backend, "effective backend changed")
        source = plan["inputs"][0]
        require(source.get("raster_id", measured["raster_id"]) == measured["raster_id"], "raster changed")
        if threaded:
            require(effective["device"] is None and not effective["kernels"], "unexpected CUDA activity")
            check_cpu_stages(plan, measured, req["algorithm"])
        if gpu:
            require(effective["device"]["uuid"] == plan["uuid"], "device identity changed")
            check_kernels(plan["shapes"][0]["effective"]["kernels"], effective["kernels"])
            if "tile-schedule" in req:
                check_schedule(req, effective, source["width"], source["height"])
        return int(gpu)

    workers = result["workers"]
    count = len(plan["inputs"])
    n = len(workers) if gpu else 0
    require(workers and result["backend"] == backend and result["status"] == "ok" and result["succeeded"] == count
            and len(result["jobs"]) == count and len(workers) == len(plan["workers"])
            and result["gpu_count"] == n, "incomplete batch")
    if threaded:
        check_cpu_batch(plan, workers)
        check_cpu_workers(plan, result["cpu_stage"], count)
        for sample in payload["measurement"]["samples"]:
            check_cpu_batch(plan, sample["workers"])
    if gpu:
        for field in ("uuid", "pci_bus_id"):
            require(len({w[field] for w in workers if w[field]}) == n, "ambiguous physical device identity")
    seen = []
    for index, (worker, desc) in enumerate(zip(workers, plan["workers"])):
        actual = worker["claimed_ids"] if threaded else desc["ids"]
        require(worker["planned_ids"] == desc["ids"] and worker["completed_ids"] == actual
                and all(result["jobs"][i]["worker"] == index for i in actual)
                and not worker["error"], "batch ownership changed")
        seen.extend(worker["completed_ids"])
        if not gpu:
            continue
        require(worker["uuid"] == desc["uuid"] and worker["pci_bus_id"] == desc["pci_bus_id"],
                "batch device identity changed")
        require([i for t in worker["transfers"] for i in t["image_ids"]] == desc["ids"],
                "missing or duplicated transfer")
        shapes = {(s["width"], s["height"]): s["effective"]["kernels"] for s in desc["shapes"]}
        for t in worker["transfers"]:
            require(t["effective"]["device"]["uuid"] == worker["uuid"], "unexpected transfer device")
            plans = [k for i in t["image_ids"] for k in shapes[(plan["inputs"][i]["width"],
                                                               plan["inputs"][i]["height"])]]
            check_kernels(plans, t["effective"]["kernels"])
    require(sorted(seen) == list(range(count)), "batch coverage mismatch")
    for i, job in enumerate(result["jobs"]):
        source = plan["inputs"][i]
        require(job["id"] == i and job["status"] == "ok" and job["comparison"] ==
                ("reference" if cpu else "passed") and job["raster_id"] == source.get("raster_id", job["raster_id"])
                and job["analysis"]["backend"] == backend, "batch comparison failed")
    return n


def check_kernels(planned, actual):
    # Diagnostic plans have 'planned' where executed launches have 'completed'.
    def signatures(kernels):
        return [{k: v for k, v in normalized(item).items() if k != "status"} for item in kernels]
    require(signatures(planned) == signatures(actual), "kernel plan changed after validation")
    require(all(k["status"] == ("completed" if k["work_items"] else "no_work") for k in actual),
            "kernel completion status inconsistent with workload")


def series(samples, key):
    times = [s[key] for s in samples]
    if not all(type(t) in (float, int) and math.isfinite(t) and t >= 0 for t in times):
        raise CaseError("failed", f"invalid {key} timing")
    q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
    return {"median": statistics.median(times), "q1": q1, "q3": q3, "iqr": q3 - q1}


def summarize(row, payload, study=None):
    req, plan = row["requested"], row["plan"]
    require(fingerprint(row, payload["plan"]) == row["plan_id"], "plan or input changed after preflight")
    n = validate_result(req, plan, payload)
    samples = payload["measurement"]["samples"]
    if len(samples) != int(req["repetitions"]):
        raise CaseError("failed", "incomplete timing series")
    batch = req["algorithm"] == "batch"
    for i, sample in enumerate(samples, 1):
        sample["repetition"] = i
        if batch:
            if len(sample["workers"]) != len(plan["workers"]):
                raise CaseError("failed", "incomplete worker sample")
            for field in ("wall_ms", *INTERVALS) if n else ("wall_ms",):
                values = [w[field] for w in sample["workers"]]
                if not all(math.isfinite(x) and x >= 0 for x in values):
                    raise CaseError("failed", "invalid worker timing")
                if field != "wall_ms":
                    sample[field] = sum(values)
    metrics = {k: series(samples, k) for k in ("cpu_ms", "wall_ms")}
    if batch:
        metrics["dispatch_ms"] = series(samples, "dispatch_ms")
    if n:
        metrics.update({k: series(samples, k) for k in INTERVALS})
    if "tile-schedule" in req:
        metrics["histogram_ms"] = series(samples, "histogram_ms")
        if plan["inputs"][0]["width"] >= 4:
            metrics["rs_ms"] = series(samples, "rs_ms")
        else:
            require(all(s["rs_ms"] is None for s in samples), "unexpected timing for empty RS")
    wall, cpu = metrics["wall_ms"]["median"], metrics["cpu_ms"]["median"]
    images = len(plan["inputs"])
    pixels = sum(x["width"] * x["height"] for x in plan["inputs"])
    threaded = req["backend"] == "cpu-threaded"
    verified_ratio = bool((n or threaded) and wall and cpu)
    metrics.update(gpu_count=n, images=images, pixels=pixels,
                   speedup=cpu / wall if verified_ratio else None,
                   speedup_status="ok" if verified_ratio else "timer_resolution" if n or threaded else "reference",
                   images_per_s=images * 1000 / wall if wall else None,
                   pixels_per_s=pixels * 1000 / wall if wall else None,
                   throughput_status="ok" if wall else "timer_resolution",
                   strong_scaling_speedup=None, parallel_efficiency=None,
                   scaling_status="cpu_reference" if not n else "single_gpu" if n == 1 else "no_matched_baseline")
    if threaded:
        p = plan["cpu_threads"]
        one = metrics["one_worker_ms"] = series(samples, "one_worker_ms")
        metrics.update(cpu_threads=p, schedule=plan["schedule"], chunk_size=plan["chunk_size"],
                       scaling_status="timer_resolution")
        if wall and one["median"]:
            speed = one["median"] / wall
            metrics.update(strong_scaling_speedup=speed, parallel_efficiency=speed / p, scaling_status="ok")
        if batch:
            metrics["peak_raster_bytes"] = max(s["peak_raster_bytes"] for s in samples)
        else:
            metrics["peak_work_bytes"] = payload["measurement"]["effective"]["peak_work_bytes"]
    if n > 1 and payload["result"]["participating_gpu_count"] == n and all(
            s.get("one_gpu_ms") is not None for s in samples):
        one = metrics["one_gpu_ms"] = series(samples, "one_gpu_ms")
        if wall and one["median"]:
            speed = one["median"] / wall
            metrics.update(strong_scaling_speedup=speed, parallel_efficiency=speed / n, scaling_status="ok")
    if study is not None:
        require(study.matches(req, payload), "comparison input, result or GPU identity changed")
    # Keep raw numerical outputs and effective records only after all checks.
    row.update(status="passed", comparison="passed" if n or threaded else "reference", summary=metrics,
               setup_ms=payload["setup_ms"], preparation_ms=payload["preparation_ms"],
               measurement=payload["measurement"], result=payload["result"])



def raster_ids(row):
    """Compare the actual pixels, including the input order for a batch."""
    if row["requested"]["algorithm"] == "batch":
        return [job["raster_id"] for job in row["result"]["jobs"]]
    return [row["measurement"]["raster_id"]]


def execute(config, binary, archive, previous=()):
    study = Comparison(config.raw["comparison"], INTERVALS) if "comparison" in config.raw else None
    if "scheduling" in config.raw:
        study = Scheduling(config)
    started = time.monotonic()
    deadline = started + config.limits["max-seconds"]
    resolved = {}
    count = 0
    reason = "max-cases"
    for row in itertools.islice(config.candidates(), config.limits["max-cases"]):
        if time.monotonic() >= deadline:
            reason = "max-seconds"
            break
        count += 1
        saved = previous[count - 1] if count <= len(previous) else {}
        req = row["requested"]
        row.update(started_utc=now(), comparison="unverified", summary=None,
                   method=METHODS.get(req["algorithm"]), reason=None)
        try:
            row["plan"] = invoke(binary, req, "plan", config.limits["max-bytes"], deadline)
            # Device limits, free memory and UUIDs may change between hosts.
            # Compare the workload independently of those new launch choices.
            if "plan" in saved:
                for field in ("inputs", "experiment_id", "rate", "seed"):
                    require(normalized(saved["plan"].get(field)) == normalized(row["plan"].get(field)),
                            "replay input or experiment changed")
            key = row["plan_id"] = fingerprint(row, row["plan"])
            if key in resolved:
                row.update(status="duplicate", duplicate_of=resolved[key], reason="same effective plan")
            else:
                payload = invoke(binary, req, "measure", config.limits["max-bytes"], deadline)
                if saved.get("status") == "passed":
                    require(raster_ids(saved) == raster_ids(dict(payload, requested=req)),
                            "replay raster identity changed")
                summarize(row, payload, study)
                resolved[key] = row["id"]
        except CaseError as error:
            row.update(status=error.status, reason=str(error))
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
            row.update(status="failed", reason=f"invalid execution record or process failure ({error})")
        row["finished_utc"] = now()
        if study is not None:
            study.record(row)
        archive.record(row)
        print(row["id"], row["status"], row["reason"] or "", flush=True)

    omitted = config.count - count
    archive.finish({"omitted": {"count": omitted, "reason": reason if omitted else None},
                    "finished_utc": now(), "elapsed_seconds": time.monotonic() - started}, study)
    return 0 if archive.totals["passed"] and not (archive.totals["failed"] or archive.totals["mismatch"]) else 3


def main(args):
    binary = Path(shutil.which(args[0]) or args[0]).resolve(strict=True)
    flags = {}
    if len(args) % 2 != 1:
        raise ValueError("use benchmark (--config FILE | --replay REPORT) --output NEW_DIR")
    for name, value in zip(args[1::2], args[2::2]):
        if not name.startswith("--") or name[2:] in flags or not value or value.startswith("--"):
            raise ValueError(f"duplicate or invalid argument {name}")
        flags[name[2:]] = value
    if "output" not in flags or ("config" in flags) == ("replay" in flags):
        raise ValueError("benchmark requires --output NEW_DIR and either --config FILE or --replay REPORT")
    output = Path(flags.pop("output"))
    digest, dirty = flags.pop("source-sha256", None), flags.pop("source-dirty", None)
    replay = flags.pop("replay", None)
    if replay and flags:
        raise ValueError("replay uses the saved overrides and budgets. Use --config to change them")
    path = Path(replay).with_name("config.json") if replay else Path(flags.pop("config"))
    with path.open("rb") as stream:
        raw = stream.read(1024**2 + 1)
    if len(raw) > 1024**2:
        raise ValueError("configuration exceeds 1 MiB")
    if replay:
        original = Path(replay).read_bytes()
        saved = json.loads(original, object_pairs_hook=unique)
        config = restore_config(saved, raw)
        flags = saved["overrides"]
        replay_of = {"run_id": saved["run_id"], "report_sha256": sha(original)}
        del original
    else:
        config = parse_config(raw, flags)
    header = {"schema": "steganocuda.benchmark-report.v1", "run_id": uuid4().hex, "started_utc": now(),
              "environment": provenance(binary, digest, dirty), "config": config.raw,
              "config_sha256": sha(raw), "overrides": flags, "limits": config.limits,
              "candidate_count": config.count, "working_directory": str(Path.cwd())}
    if replay:
        header["replay_of"] = replay_of
    with Archive(output, header) as archive:
        # Keep the byte-exact input, including whitespace and sweep axis order.
        with (output / "config.json").open("xb") as snapshot:
            snapshot.write(raw)
        code = execute(config, binary, archive, saved["cases"] if replay else ())
        print(output / "report.json", dict(archive.totals))
        return code


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (ValueError, OSError, RecursionError, OverflowError) as error:
        print(f"benchmark: {error}", file=sys.stderr)
        sys.exit(2)
