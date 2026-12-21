"""M07B compares verified single-image measurements from one bounded sweep."""

import hashlib
import json
import math

from sweep import COMPARISON_BACKENDS, SEEDED

NAMES = dict(zip(COMPARISON_BACKENDS, ("serial", "threaded", "naive", "optimized")))
GPUS = ("naive", "optimized")
RATIOS = ("threaded_vs_serial", "naive_vs_serial", "optimized_vs_serial",
          "naive_vs_threaded", "optimized_vs_threaded", "optimization_speedup")


def ratio(reference, target):
    if reference and target and math.isfinite(reference / target):
        return reference / target
    return None


def break_even(points, metric):
    """Report observed brackets, including reversals. Never bridge a missing point."""
    changes, ties, wins = [], [], []
    previous = None
    for point in points:
        side, value = point["side"], point[metric]
        if value is None:
            previous = None
            continue
        if value == 1:
            ties.append(side)
        if value > 1:
            wins.append(side)
        if previous is not None and (previous[metric] > 1) != (value > 1):
            changes.append({"lower_side": previous["side"], "upper_side": side,
                            "direction": "gain" if value > 1 else "loss",
                            "lower_ratio": previous[metric], "upper_ratio": value})
        previous = point

    observed = sum(p[metric] is not None for p in points)
    complete = observed == len(points)
    if not observed:
        status = "unavailable"
    elif not complete:
        status = "incomplete"
    elif not wins:
        status = "no_win"
    elif len(wins) == len(points):
        status = "always_faster"
    elif len(changes) > 1:
        status = "multiple_crossings"
    else:
        status = "crossed" if changes[0]["direction"] == "gain" else "lost_lead"

    # A single win at the largest size is insufficient evidence of a sustained lead.
    streak = []
    if complete:
        for point in reversed(points):
            if point[metric] <= 1:
                break
            streak.append(point["side"])
    return {"distribution": points[0]["distribution"], "metric": metric, "status": status,
            "observed": observed, "first_faster_side": wins[0] if complete and wins else None,
            "sustained_from_side": streak[-1] if len(streak) >= 2 else None,
            "ties": ties, "transitions": changes}


def empty_point(dist, side, seed, intervals):
    point = {"distribution": dist, "side": side, "pixels": side * side,
             "seed": seed if dist in SEEDED else None, "raster_id": None}
    for name in NAMES.values():
        point[name + "_id"] = None
        point[name + "_status"] = "omitted"
        for key in ("ms", "q1_ms", "q3_ms", "iqr_ms"):
            point[f"{name}_{key}"] = None
        if name != "serial":
            point[name + "_paired_cpu_ms"] = None
        if name in GPUS:
            for field in intervals:
                point[f"{name}_{field}"] = None
    return point


def add_ratios(point):
    # Each non-serial backend measured its own interleaved serial baseline.
    # Other ratios use same-run, same-raster medians from different cases.
    for name in ("threaded", *GPUS):
        point[name + "_vs_serial"] = ratio(point[name + "_paired_cpu_ms"], point[name + "_ms"])
    for gpu in GPUS:
        point[gpu + "_vs_threaded"] = ratio(point["threaded_ms"], point[gpu + "_ms"])
    point["optimization_speedup"] = ratio(point["naive_ms"], point["optimized_ms"])
    point["kernel_optimization_speedup"] = ratio(point["naive_kernel_ms"], point["optimized_kernel_ms"])


class Comparison:
    """Hold only curve data and result fingerprints, never raw sample arrays."""

    def __init__(self, spec, intervals):
        self.intervals = intervals
        self.curves = {d: {n: empty_point(d, n, spec["seed"], intervals) for n in spec["sides"]}
                       for d in spec["distributions"]}
        self.device = None
        self.results = {}

    def point(self, req):
        return self.curves[req["synthetic"]][int(req["width"])]

    def matches(self, req, payload):
        """Guard cross-process ratios in addition to the native paired checks."""
        point = self.point(req)
        plan = payload["plan"]
        dist, side = point["distribution"], point["side"]
        source, = plan["inputs"]
        result = dict(payload["result"])
        backend = result.pop("backend")
        raster = payload["measurement"]["raster_id"]
        key = dist, side
        signature = hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).digest()
        if (plan["scope"] != "compute_wall" or plan["backend"] != backend or
                source["generator"] != "matrix.v1" or source["distribution"] != dist or
                source.get("seed") != point["seed"] or not raster or
                (source["width"], source["height"]) != (side, side) or
                (result["width"], result["height"]) != (side, side) or
                point["raster_id"] not in (None, raster) or self.results.get(key, signature) != signature):
            return False
        if NAMES[req["backend"]] in GPUS:
            if not plan["uuid"] or self.device not in (None, plan["uuid"]):
                return False
            self.device = plan["uuid"]
        self.results[key] = signature
        point["raster_id"] = raster
        return True

    def record(self, row):
        point = self.point(row["requested"])
        name = NAMES[row["requested"]["backend"]]
        point[name + "_id"] = row["id"]
        point[name + "_status"] = row["status"]
        if row["status"] != "passed":
            return
        stats = row["summary"]
        for field in ("median", "q1", "q3", "iqr"):
            suffix = "ms" if field == "median" else field + "_ms"
            point[f"{name}_{suffix}"] = stats["wall_ms"][field]
        if name != "serial":
            point[name + "_paired_cpu_ms"] = stats["cpu_ms"]["median"]
        if name in GPUS:
            for field in self.intervals:
                point[f"{name}_{field}"] = stats[field]["median"]

    def summary(self):
        points, crossings = [], []
        for by_side in self.curves.values():
            curve = list(by_side.values())
            for point in curve:
                add_ratios(point)
            points.extend(curve)
            crossings.extend(break_even(curve, metric) for metric in RATIOS)
        def ready(names):
            return all(p[n + "_status"] == "passed" and p[n + "_ms"] and
                       (n == "serial" or p[n + "_paired_cpu_ms"]) for p in points for n in names)
        status = "incomplete"
        if ready(("serial", "threaded")):
            if ready(GPUS):
                status = "passed"
            elif all(p[n + "_status"] == "unavailable" for p in points for n in GPUS):
                status = "cpu_only"
        return {"status": status, "scope": "compute_wall", "device_uuid": self.device,
                "points": points, "break_even": crossings}
