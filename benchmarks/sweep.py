"""Versioned input and bounded, lazy expansion of SteganoCUDA benchmark cases."""

from collections import Counter
import hashlib
import itertools
import json
import math
import re
from dataclasses import dataclass

SCHEMA = "steganocuda.benchmark.v1"
LIMITS = {"max-cases": 64, "max-seconds": 120, "max-bytes": 512 * 1024**2}
DEFAULTS = {"algorithm": "analyze", "backend": "cpu", "warmup": "1", "repetitions": "10"}
MAX_COUNT = 2**64 - 1
COMPARISON_BACKENDS = ("cpu", "cpu-threaded", "cuda-naive", "cuda-optimized")
SEEDED = {"uniform", "binary", "skewed", "mixed"}
BLOCK = {"threads-per-block", "warps-per-block", "block-dim"}
GRID = {"num-blocks", "grid-dim", "grid-limit"}
RESERVED = {"config", "replay", "output", "execution-output", "format", "phase", "source-sha256", "source-dirty", *LIMITS}


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key}")
        result[key] = value
    return result


def text(value):
    if (type(value) not in (int, float, str) or not str(value) or str(value).startswith("--")
            or "\0" in str(value) or isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"expected a nonempty CLI value, got {value!r}")
    return str(value)


def integer(value, key, upper):
    if not re.fullmatch(r"[0-9]+", str(value)) or not 1 <= int(value) <= upper:
        raise ValueError(f"{key} must be an integer in 1..{upper}")
    return int(value)


def scope(key):
    """Treat aliases as a single field within an exact device/kernel scope."""
    match = re.fullmatch(r"(?:device-(\d+)-)?(?:(histogram|rs|merge|fixture|fidelity)-)?(.+)", key)
    device, kernel, field = match.groups()
    if field in BLOCK:
        field = "block"
    if field in GRID:
        field = "grid"
    return device, kernel, field


def options(mapping, *, sweep=False):
    if not isinstance(mapping, dict):
        raise ValueError("case options and sweep must be objects")
    result, fields = {}, set()
    for key, value in mapping.items():
        if not re.fullmatch(r"[a-z][a-z0-9-]*", key) or key in RESERVED:
            raise ValueError(f"invalid case option {key}")
        field = scope(key)
        if not sweep and field in fields:
            raise ValueError(f"conflicting aliases at {key}")
        fields.add(field)
        if sweep:
            if not isinstance(value, list) or not value:
                raise ValueError(f"sweep {key} needs a nonempty array")
            result.setdefault(field, []).extend((key, text(v)) for v in value)
        else:
            result[key] = text(value)
    return result


def replaces(lower, upper):
    """A higher source replaces whole choices, including inherited local shapes."""
    ld, lk, lf = scope(lower)
    ud, uk, uf = scope(upper)
    if lf == "grid-mode":
        lf = "grid"
    if uf == "grid-mode":
        uf = "grid"
    if lf != uf or (ud is not None and ld != ud):
        return False
    if uk is None and lk == "merge":
        return False  # The independent merge never inherits common shapes.
    return uk is None or uk == lk


def merge(layers):
    values, sources = {}, {}
    for source, layer in layers:
        for old in list(values):
            if any(replaces(old, new) for new in layer):
                del values[old], sources[old]
        values.update(layer)
        sources.update(dict.fromkeys(layer, source))
    return values, sources


@dataclass
class Config:
    raw: dict
    limits: dict
    overrides: dict
    groups: list
    count: int

    def candidates(self):
        if "scheduling" in self.raw:
            yield from self.scheduling_candidates()
            return
        if "comparison" in self.raw:
            yield from self.comparison_candidates()
            return
        for name, fixed, axes, repeats in self.groups:
            for index, selection in enumerate(itertools.product(*axes), 1):
                varied = dict(selection)
                values, sources = merge([("default", DEFAULTS), ("file", self.raw.get("defaults", {})),
                                         ("case", fixed), ("sweep", varied), ("cli", self.overrides)])
                values = {k: text(v) for k, v in values.items()}
                for repeat in range(1, repeats + 1):
                    yield {"id": f"{name}.{index}.{repeat}", "case": name, "repeat": repeat,
                           "varied": varied, "requested": values, "sources": sources}

    def scheduling_candidates(self):
        study = self.raw["scheduling"]
        common = {"backend": "cuda-optimized", "traversal": "tiled", "trace-assignments": "on",
                  "aggregation-strategy": "block", "reduction-strategy": "shuffle", "buffer-reuse": "on"}
        # A static assignment has no claim size. Measure it once per shape
        # and reference it from every dynamic variant in that group.
        variants = [("per-tile", None), ("contiguous", None), ("cyclic", None)]
        variants.extend(("dynamic", k) for k in study["chunks"])
        for i, (name, fixed, _, _) in enumerate(self.groups):
            for j, (width, height) in enumerate(study["tiles"]):
                shift = (i * len(study["tiles"]) + j) % len(variants)
                for pos, (mode, chunk) in enumerate(variants[shift:] + variants[:shift], 1):
                    varied = {"tile-width": str(width), "tile-height": str(height), "tile-schedule": mode}
                    if mode != "per-tile":
                        varied["num-blocks"] = str(study["blocks"])
                    if chunk:
                        varied["tiles-per-claim"] = str(chunk)
                    params, sources = merge([("default", DEFAULTS), ("file", self.raw["defaults"]),
                                             ("case", fixed), ("scheduling", {**common, **varied}),
                                             ("cli", self.overrides)])
                    yield {"id": f"{name}.{j * len(variants) + pos}.1", "case": name, "repeat": 1,
                           "varied": varied, "requested": {k: text(v) for k, v in params.items()},
                           "sources": sources}

    def comparison_candidates(self):
        # A square is one axis, not the Cartesian product of width and height.
        # Keep the four measurements adjacent and rotate their order so that
        # the same backend is not always last as the runtime warms up.
        study = self.raw["comparison"]
        for i, side in enumerate(study["sides"]):
            for j, dist in enumerate(study["distributions"]):
                varied = {"width": str(side), "height": str(side), "synthetic": dist}
                if dist in SEEDED:
                    varied["seed"] = str(study["seed"])
                index = i * len(study["distributions"]) + j + 1
                shift = (i + j) % len(self.groups)
                for name, fixed, _, _ in self.groups[shift:] + self.groups[:shift]:
                    params, sources = merge([("default", DEFAULTS), ("file", self.raw.get("defaults", {})),
                                              ("case", fixed), ("comparison", varied), ("cli", self.overrides)])
                    yield {"id": f"{name}.{index}.1", "case": name, "repeat": 1, "varied": varied,
                           "requested": {k: text(v) for k, v in params.items()}, "sources": sources}


def comparison_count(raw, groups, overrides):
    """Keep policy fixed along a curve and guarantee exactly one row per backend."""
    spec = raw["comparison"]
    if not isinstance(spec, dict) or set(spec) != {"sides", "distributions", "seed"}:
        raise ValueError("comparison needs sides, distributions and seed")
    sides, distributions = spec["sides"], spec["distributions"]
    if (not isinstance(sides, list) or len(sides) < 2 or
            any(type(n) is not int or n <= 0 for n in sides) or sides != sorted(set(sides))):
        raise ValueError("provide at least two strictly increasing positive integer sides")
    if (not isinstance(distributions, list) or not distributions or
            any(not isinstance(d, str) or d not in SEEDED | {"gradient", "constant", "checkerboard"}
                for d in distributions) or len(distributions) != len(set(distributions))):
        raise ValueError("use distinct synthetic distributions")
    if type(spec["seed"]) is not int or not 0 <= spec["seed"] <= MAX_COUNT:
        raise ValueError("comparison seed must be uint64")
    if (set(raw.get("defaults", {})) | set(overrides)) - {"warmup", "repetitions"}:
        raise ValueError("only warmup and repetitions can override comparison settings")
    if sorted(g[1].get("backend", "") for g in groups) != sorted(COMPARISON_BACKENDS):
        raise ValueError("comparison needs one fixed case per backend: " + ", ".join(COMPARISON_BACKENDS))
    reserved = {"algorithm", "warmup", "repetitions", "input", "width", "height", "seed", "synthetic", "intensity"}
    for _, fixed, axes, repeats in groups:
        if axes or repeats != 1 or reserved.intersection(fixed):
            raise ValueError("comparison cases can only set a fixed backend and its execution options")
    count = len(sides) * len(distributions) * len(groups)
    if count > 10000:
        raise ValueError("comparison exceeds 10000 candidates")
    return count


def scheduling_count(raw, groups, overrides):
    spec, defaults = raw["scheduling"], raw.get("defaults", {})
    if not isinstance(spec, dict) or set(spec) != {"tiles", "chunks", "blocks"}:
        raise ValueError("scheduling needs tiles, chunks and blocks")
    tiles, chunks = spec["tiles"], spec["chunks"]
    if (not isinstance(tiles, list) or not tiles or
            any(not isinstance(t, list) or len(t) != 2 or any(type(n) != int or n <= 0 for n in t)
                for t in tiles) or len(set(map(tuple, tiles))) != len(tiles)):
        raise ValueError("use distinct positive [width, height] tile shapes")
    if (not isinstance(chunks, list) or not chunks or any(type(n) != int or n <= 0 for n in chunks)
            or chunks != sorted(set(chunks))):
        raise ValueError("use strictly increasing positive integer chunks")
    integer(spec["blocks"], "blocks", 2**20)
    required = {"width", "height", "block-dim"}
    if (not required <= defaults.keys() or set(defaults) - required - {"warmup", "repetitions", "device"}
            or set(overrides) - {"warmup", "repetitions", "device"}):
        raise ValueError("fix width, height and block-dim for the entire scheduling study")
    distributions = set()
    seeds = set()
    for _, fixed, axes, repeats in groups:
        dist = fixed.get("synthetic")
        allowed = {"synthetic", "intensity" if dist == "constant" else "seed"}
        if (axes or repeats != 1 or dist not in {"constant", "uniform", "mixed"} or dist in distributions
                or set(fixed) - allowed or (dist != "constant" and "seed" not in fixed)):
            raise ValueError("scheduling cases must be distinct fixed constant, uniform or mixed inputs")
        distributions.add(dist)
        if "seed" in fixed:
            seeds.add(fixed["seed"])
    if len(seeds) > 1:
        raise ValueError("uniform and mixed must use the same seed")
    return integer(len(groups) * len(tiles) * (3 + len(chunks)), "scheduling candidates", 10000)


def parse_config(payload, flags):
    raw = json.loads(payload, object_pairs_hook=unique)
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA}")
    if "comparison" in raw and "scheduling" in raw:
        raise ValueError("choose comparison or scheduling")
    if set(raw) - {"schema", "defaults", "limits", "cases", "comparison", "scheduling"}:
        raise ValueError("unknown configuration field")
    limits = raw.get("limits", {})
    if not isinstance(limits, dict) or set(limits) - LIMITS.keys():
        raise ValueError("unknown budget")
    limits = {**LIMITS, **limits, **{k: v for k, v in flags.items() if k in LIMITS}}
    limits["max-cases"] = integer(limits["max-cases"], "max-cases", 10000)
    limits["max-bytes"] = integer(limits["max-bytes"], "max-bytes", MAX_COUNT)
    seconds = float(text(limits["max-seconds"]))
    if not math.isfinite(seconds) or not 0 < seconds <= 86400:
        raise ValueError("max-seconds must be positive and at most 86400")
    limits["max-seconds"] = seconds
    overrides = options({k: v for k, v in flags.items() if k not in LIMITS})
    options(raw.get("defaults", {}))
    if not isinstance(raw.get("cases"), list) or not raw["cases"]:
        raise ValueError("supply at least one case")
    groups, names, count = [], set(), 0
    for case in raw["cases"]:
        if not isinstance(case, dict) or set(case) - {"id", "options", "sweep", "repeat"}:
            raise ValueError("invalid case fields")
        name = case.get("id")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", name) or name in names:
            raise ValueError("case ids must be unique short names")
        names.add(name)
        fixed = options(case.get("options", {}))
        axes = list(options(case.get("sweep", {}), sweep=True).values())
        repeats = integer(case.get("repeat", 1), "repeat", MAX_COUNT)
        size = repeats
        for axis in axes:
            if size > MAX_COUNT // len(axis):
                raise ValueError("Cartesian product overflows uint64")
            size *= len(axis)
        if count > MAX_COUNT - size:
            raise ValueError("total candidate count overflows uint64")
        count += size
        groups.append((name, fixed, axes, repeats))
    if "comparison" in raw:
        count = comparison_count(raw, groups, overrides)
    if "scheduling" in raw:
        count = scheduling_count(raw, groups, overrides)
    return Config(raw, limits, overrides, groups, count)


def restore_config(report, payload):
    """Re-expand the saved request. Never take executable paths or commands from a report."""
    if not isinstance(report, dict) or report.get("schema") != "steganocuda.benchmark-report.v1":
        raise ValueError("expected a SteganoCUDA benchmark report")
    if hashlib.sha256(payload).hexdigest() != report.get("config_sha256"):
        raise ValueError("config.json differs from the original configuration")
    overrides = report.get("overrides")
    if not isinstance(overrides, dict) or any(not isinstance(v, str) for v in overrides.values()):
        raise ValueError("invalid saved overrides")
    config = parse_config(payload, overrides)
    if (config.raw != report.get("config") or config.limits != report.get("limits")
            or config.count != report.get("candidate_count")):
        raise ValueError("inconsistent configuration or budgets")
    cases, omitted = report.get("cases"), report.get("omitted")
    if (not isinstance(cases, list) or not isinstance(omitted, dict)
            or len(cases) > min(config.count, config.limits["max-cases"])
            or omitted.get("count") != config.count - len(cases)
            or not isinstance(report.get("run_id"), str) or not re.fullmatch("[0-9a-f]{32}", report["run_id"])):
        raise ValueError("incomplete or inconsistent benchmark report")
    # A time-limited run can have an unmeasured tail. Replay retries it under
    # the original budgets, without treating omitted points as known results.
    totals = Counter()
    for saved, candidate in zip(cases, config.candidates()):
        if not isinstance(saved, dict) or any(saved.get(k) != v for k, v in candidate.items()):
            raise ValueError(f"saved request differs at {candidate['id']}")
        status = saved.get("status")
        if status not in ("passed", "duplicate", "skipped", "unsupported", "unavailable", "mismatch", "failed"):
            raise ValueError(f"invalid saved status at {candidate['id']}")
        if "plan" in saved and not isinstance(saved["plan"], dict):
            raise ValueError(f"invalid saved plan at {candidate['id']}")
        if status == "passed" and any(not isinstance(saved.get(k), dict) for k in ("plan", "measurement", "result")):
            raise ValueError(f"missing result at {candidate['id']}")
        totals[status] += 1
    if report.get("totals") != dict(totals):
        raise ValueError("inconsistent benchmark totals")
    return config
