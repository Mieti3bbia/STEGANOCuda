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

from sweep import parse_config
from report import Archive, INTERVALS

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
                                           for f in ("run.py", "report.py", "sweep.py")))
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


def validate_result(req, plan, payload):
    """Check execution records before publishing samples or ratios."""
    result = payload["result"]
    batch = req["algorithm"] == "batch"
    cpu = req["backend"] in ("cpu", "cpu-serial")
    backend = "cpu-serial" if cpu else req["backend"]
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
        if not cpu:
            require(effective["device"]["uuid"] == plan["uuid"], "device identity changed")
            check_kernels(plan["shapes"][0]["effective"]["kernels"], effective["kernels"])
        return 0 if cpu else 1

    workers = result["workers"]
    count = len(plan["inputs"])
    n = 0 if cpu else len(workers)
    require(workers and result["backend"] == backend and result["status"] == "ok" and result["succeeded"] == count
            and len(result["jobs"]) == count and len(workers) == len(plan["workers"])
            and result["gpu_count"] == n, "incomplete batch")
    if not cpu:
        for field in ("uuid", "pci_bus_id"):
            require(len({w[field] for w in workers if w[field]}) == n, "ambiguous physical device identity")
    seen = []
    for index, (worker, desc) in enumerate(zip(workers, plan["workers"])):
        require(worker["completed_ids"] == worker["planned_ids"] == desc["ids"]
                and all(result["jobs"][i]["worker"] == index for i in desc["ids"])
                and not worker["error"], "batch ownership changed")
        seen.extend(worker["completed_ids"])
        if cpu:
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


def summarize(row, payload):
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
    wall, cpu = metrics["wall_ms"]["median"], metrics["cpu_ms"]["median"]
    images = len(plan["inputs"])
    pixels = sum(x["width"] * x["height"] for x in plan["inputs"])
    verified_ratio = bool(n and wall and cpu)
    metrics.update(gpu_count=n, images=images, pixels=pixels,
                   speedup=cpu / wall if verified_ratio else None,
                   speedup_status="ok" if verified_ratio else "reference" if not n else "timer_resolution",
                   images_per_s=images * 1000 / wall if wall else None,
                   pixels_per_s=pixels * 1000 / wall if wall else None,
                   throughput_status="ok" if wall else "timer_resolution",
                   strong_scaling_speedup=None, parallel_efficiency=None,
                   scaling_status="cpu_reference" if not n else "single_gpu" if n == 1 else "no_matched_baseline")
    if n > 1 and payload["result"]["participating_gpu_count"] == n and all(
            s.get("one_gpu_ms") is not None for s in samples):
        one = metrics["one_gpu_ms"] = series(samples, "one_gpu_ms")
        if wall and one["median"]:
            speed = one["median"] / wall
            metrics.update(strong_scaling_speedup=speed, parallel_efficiency=speed / n, scaling_status="ok")
    # Keep raw numerical outputs and effective records only after all checks.
    row.update(status="passed", comparison="passed" if n else "reference", summary=metrics,
               setup_ms=payload["setup_ms"], preparation_ms=payload["preparation_ms"],
               measurement=payload["measurement"], result=payload["result"])



def execute(config, binary, archive):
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
        req = row["requested"]
        row.update(started_utc=now(), comparison="unverified", summary=None,
                   method=METHODS.get(req["algorithm"]), reason=None)
        try:
            # There is no substitute for an unimplemented policy. In particular
            # never run the serial baseline under a threaded or dynamic label.
            future = set(req) & {"cpu-threads", "chunk-size", "tile-schedule", "tiles-per-claim", "trace-assignments"}
            if future or req["backend"] == "cpu-threaded" or req.get("schedule") == "dynamic":
                option = sorted(future)[0] if future else req.get("schedule", req["backend"])
                raise CaseError("unsupported", f"{option} requires M08 scheduling support")
            row["plan"] = invoke(binary, req, "plan", config.limits["max-bytes"], deadline)
            key = row["plan_id"] = fingerprint(row, row["plan"])
            if key in resolved:
                row.update(status="duplicate", duplicate_of=resolved[key], reason="same effective plan")
            else:
                resolved[key] = row["id"]
                summarize(row, invoke(binary, req, "measure", config.limits["max-bytes"], deadline))
        except CaseError as error:
            row.update(status=error.status, reason=str(error))
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
            row.update(status="failed", reason=f"invalid execution record or process failure ({error})")
        row["finished_utc"] = now()
        archive.record(row)
        print(row["id"], row["status"], row["reason"] or "", flush=True)

    omitted = config.count - count
    archive.finish({"omitted": {"count": omitted, "reason": reason if omitted else None},
                    "finished_utc": now(), "elapsed_seconds": time.monotonic() - started})
    return 0 if archive.totals["passed"] and not (archive.totals["failed"] or archive.totals["mismatch"]) else 3


def main(args):
    binary = Path(shutil.which(args[0]) or args[0]).resolve(strict=True)
    flags = {}
    if len(args) % 2 != 1:
        raise ValueError("use benchmark --config FILE --output NEW_DIR [--key value ...]")
    for name, value in zip(args[1::2], args[2::2]):
        if not name.startswith("--") or name[2:] in flags or not value or value.startswith("--"):
            raise ValueError(f"duplicate or invalid argument {name}")
        flags[name[2:]] = value
    if not {"output", "config"} <= flags.keys():
        raise ValueError("benchmark requires --config FILE --output NEW_DIR")
    output = Path(flags.pop("output"))
    path = Path(flags.pop("config"))
    with path.open("rb") as stream:
        raw = stream.read(1024**2 + 1)
    if len(raw) > 1024**2:
        raise ValueError("configuration exceeds 1 MiB")
    digest, dirty = flags.pop("source-sha256", None), flags.pop("source-dirty", None)
    config = parse_config(raw, flags)
    header = {"schema": "steganocuda.benchmark-report.v1", "run_id": uuid4().hex, "started_utc": now(),
              "environment": provenance(binary, digest, dirty), "config": config.raw,
              "config_sha256": sha(raw), "overrides": flags, "limits": config.limits,
              "candidate_count": config.count, "working_directory": str(Path.cwd())}
    with Archive(output, header) as archive:
        code = execute(config, binary, archive)
        print(output / "report.json", dict(archive.totals))
        return code


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (ValueError, OSError, RecursionError, OverflowError) as error:
        print(f"benchmark: {error}", file=sys.stderr)
        sys.exit(2)
