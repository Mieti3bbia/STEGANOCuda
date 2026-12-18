"""Versioned input and bounded, lazy expansion of SteganoCUDA benchmark cases."""

import itertools
import json
import math
import re
from dataclasses import dataclass

SCHEMA = "steganocuda.benchmark.v1"
LIMITS = {"max-cases": 64, "max-seconds": 120, "max-bytes": 512 * 1024**2}
DEFAULTS = {"algorithm": "analyze", "backend": "cpu", "warmup": "1", "repetitions": "10"}
MAX_COUNT = 2**64 - 1
BLOCK = {"threads-per-block", "warps-per-block", "block-dim"}
GRID = {"num-blocks", "grid-dim", "grid-limit"}
RESERVED = {"config", "output", "execution-output", "format", "phase", "source-sha256", "source-dirty", *LIMITS}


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
        for name, fixed, axes, repeats in self.groups:
            for index, selection in enumerate(itertools.product(*axes), 1):
                varied = dict(selection)
                values, sources = merge([("default", DEFAULTS), ("file", self.raw.get("defaults", {})),
                                         ("case", fixed), ("sweep", varied), ("cli", self.overrides)])
                values = {k: text(v) for k, v in values.items()}
                for repeat in range(1, repeats + 1):
                    yield {"id": f"{name}.{index}.{repeat}", "case": name, "repeat": repeat,
                           "varied": varied, "requested": values, "sources": sources}


def parse_config(payload, flags):
    raw = json.loads(payload, object_pairs_hook=unique)
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA}")
    if set(raw) - {"schema", "defaults", "limits", "cases"}:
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
    return Config(raw, limits, overrides, groups, count)
