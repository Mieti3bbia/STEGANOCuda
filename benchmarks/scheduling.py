"""M08B. Validate independent diagnostic launches and pair like-for-like timings."""

import math
import statistics

from curves import chart

STATIC = ("contiguous", "cyclic")
KERNELS = ("histogram", "rs")
TRACE_STATS = ("idle_blocks", "successful_claims", "exhausted_claims", "queue_atomics",
               "shared_bin_atomics", "load_balance_efficiency", "imbalance", "coefficient_of_variation")


def check_schedule(req, effective, width, height):
    """Reconstruct clipped work from owners independently of the C++ planner."""
    traced = req.get("trace-assignments") == "on"
    kernels, traces = effective["kernels"], effective["assignment_traces"]
    if (effective["cuda_naive_check"] != "passed" or len(traces) != (2 if traced else 0)
            or tuple(k["kernel"] for k in kernels) != KERNELS):
        raise ValueError("missing CUDA reference or assignment diagnostics")
    mode = req["tile-schedule"]
    chunk = int(req.get("tiles-per-claim", 1)) if mode == "dynamic" else None
    for index, plan in enumerate(kernels):
        name = plan["kernel"]
        columns = width if name == "histogram" else width // 4
        tw, th, blocks = plan["tile_width"], plan["tile_height"], plan["blocks"]
        nx = (columns + tw - 1) // tw
        n = nx * ((height + th - 1) // th)
        if (plan["tile_schedule"] != mode or plan["tiles_per_claim"] != chunk
                or plan["trace_assignments"] is not traced or plan["tile_count"] != n
                or plan["work_items"] != columns * height or bool(blocks) != bool(n)
                or mode == "per-tile" and blocks != n):
            raise ValueError("inconsistent tile plan")
        if not traced:
            continue
        t = traces[index]
        if (t["kernel"] != name or t["scope"] != "separate_diagnostic" or len(t["owners"]) != n
                or t["unit"] != ("pixels" if index == 0 else "groups")):
            raise ValueError("incorrect diagnostic scope or incomplete tile trace")
        tiles, work, attempts = [0] * blocks, [0] * blocks, [int(bool(chunk))] * blocks
        for tile, b in enumerate(t["owners"]):
            if type(b) is not int or not 0 <= b < blocks:
                raise ValueError("invalid tile owner")
            if chunk:
                if tile % chunk == 0:
                    attempts[b] += 1
                elif b != t["owners"][tile-1]:
                    raise ValueError("a dynamic claim was split across blocks")
            elif mode == "contiguous":
                length, extra = divmod(n, blocks)
                if tile != b * length + min(b, extra) + tiles[b] or tiles[b] >= length + (b < extra):
                    raise ValueError("invalid contiguous range")
            elif b != tile % blocks:
                raise ValueError("invalid cyclic or per-tile assignment")
            tiles[b] += 1
            y, x = divmod(tile, nx)
            work[b] += min(tw, columns - x*tw) * min(th, height - y*th)
        actual = (tiles, work, attempts, work.count(0), sum(attempts), (n+chunk-1)//chunk if chunk else 0,
                  blocks if chunk else 0, width * height if index == 0 else 0)
        if actual != tuple(t[k] for k in ("tiles_per_block", "items_per_block", "attempts_per_block",
                                          "idle_blocks", "queue_atomics", "successful_claims", "exhausted_claims",
                                          "shared_bin_atomics")):
            raise ValueError("invalid tile work or queue counts")
        expected = (None, None, None)
        if n:
            mean = sum(work) / blocks
            expected = (mean / max(work), max(work) / mean - 1, statistics.pstdev(work) / mean)
        for key, value in zip(("load_balance_efficiency", "imbalance", "coefficient_of_variation"), expected):
            if (t[key] is not None if value is None else not math.isclose(t[key], value, abs_tol=1e-12)):
                raise ValueError("invalid block workload statistic")
        if (len(t["control_ms"]) != (int(req["repetitions"]) if n else 0) or
                any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in t["control_ms"])):
            raise ValueError("invalid scheduling control samples")


def group(req):
    return req["synthetic"], int(req["tile-width"]), int(req["tile-height"])


class Scheduling:
    def __init__(self, config):
        self.config = config
        self.inputs = {}
        self.uuid = self.histogram = None
        self.observed = {}
        self.work = {}

    def matches(self, req, payload):
        measured = payload["measurement"]
        gpu = measured["effective"]
        dist, tw, th = group(req)
        raster = measured["raster_id"]
        result = payload["result"]
        uuid = gpu["device"]["uuid"]
        if (not uuid or not raster or self.uuid not in (None, uuid)
                or (dist in self.inputs and self.inputs[dist] != (raster, result))
                or payload["plan"]["scope"] != "compute_wall"):
            return False
        for k in gpu["kernels"]:
            shape = [int(x) for x in req["block-dim"].split(",")]
            if (k["block_dim"] != shape + [1]*(3-len(shape)) or (k["tile_width"], k["tile_height"]) != (tw, th)
                    or k["kernel"] == "histogram" and k["aggregation"] != "block"
                    or k["kernel"] == "rs" and k["reduction"] != "shuffle"
                    or k["work_items"] and "num-blocks" in req and k["blocks"] != int(req["num-blocks"])):
                return False
        # The two layouts use the same multiset, but RS is order-sensitive.
        if dist in ("mixed", "uniform"):
            if self.histogram is not None and self.histogram != result["histogram"]:
                return False
            self.histogram = result["histogram"]
        self.inputs[dist] = (raster, result)
        self.uuid = uuid
        return True

    def record(self, row):
        point = {"status": row["status"], "reason": row["reason"]}
        self.observed[row["id"]] = point
        if row["status"] != "passed":
            return
        req, summary, measurement = row["requested"], row["summary"], row["measurement"]
        point.update(raster_id=measurement["raster_id"], pixels_per_s=summary["pixels_per_s"])
        for field in ("wall_ms", "kernel_ms", "histogram_ms", "rs_ms"):
            point.update({field + "_" + stat: value for stat, value in summary.get(field, {}).items()})
        for trace in measurement["effective"]["assignment_traces"]:
            name = trace["kernel"]
            point[name + "_blocks"] = len(trace["items_per_block"])
            point[name + "_tiles"] = len(trace["owners"])
            point.update({name + "_" + key: trace[key] for key in TRACE_STATS})
            if trace["control_ms"]:
                values = trace["control_ms"]
                q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
                point[name + "_control_ms"] = statistics.median(values)
                point[name + "_control_iqr_ms"] = q3 - q1
            # Keep full assignments in the streamed JSON/CSV. The overview
            # compares persistent grids only and bounds the SVG size.
            if req["tile-schedule"] != "per-tile" and len(trace["items_per_block"]) <= 512:
                self.work.setdefault(row["id"], {})[name] = trace["items_per_block"]

    def summary(self):
        points, baselines = [], {}
        for case in self.config.candidates():
            req, key = case["requested"], case["id"]
            mode = req["tile-schedule"]
            dist, tw, th = group(req)
            point = dict(id=key, distribution=dist, tile_width=tw, tile_height=th, policy=mode,
                         chunk=int(req["tiles-per-claim"]) if mode == "dynamic" else None)
            point.update(self.observed.get(key, {"status": "omitted", "reason": "budget"}))
            points.append(point)
            if mode in STATIC and point["status"] == "passed":
                baselines[(dist, tw, th, mode)] = point
        for p in points:
            if p["policy"] != "dynamic" or p["status"] != "passed":
                continue
            for mode in STATIC:
                ref = baselines.get((p["distribution"], p["tile_width"], p["tile_height"], mode))
                wall = p["wall_ms_median"]
                base = ref["wall_ms_median"] if ref else None
                p["speedup_vs_" + mode] = base / wall if base and wall else None
                p["wall_delta_vs_" + mode + "_ms"] = wall - base if base and wall else None
                for kernel in KERNELS:
                    # Control kernel timings are a proxy for coordination
                    # cost. They never enter compute_wall or its speedup.
                    field = kernel + "_control_ms"
                    a, b = p.get(field), ref and ref.get(field)
                    p[kernel + "_control_delta_vs_" + mode + "_ms"] = a - b if a and b else None
        ok = sum(p["status"] == "passed" for p in points)
        status = "passed" if ok == len(points) else "unavailable" if all(
            p["status"] == "unavailable" for p in points) else "incomplete"
        return {"status": status, "uuid": self.uuid, "scope": "compute_wall",
                "control_scope": "separate_kernel_events", "points": points}

    def charts(self, points):
        groups = {}
        for p in points:
            groups.setdefault((p["distribution"], p["tile_width"], p["tile_height"]), []).append(p)
        for (dist, tw, th), rows in groups.items():
            tag = f"scheduling-{dist}-{tw}x{th}"
            caption = f"{dist}   /   tile {tw} × {th}"
            dynamic = sorted((p for p in rows if p["chunk"]), key=lambda p: p["chunk"])
            data = [dict(chunk=p["chunk"], wall_ms=p.get("wall_ms_median"), wall_q1_ms=p.get("wall_ms_q1"),
                         wall_q3_ms=p.get("wall_ms_q3"), **{m: p.get("speedup_vs_" + m) for m in STATIC})
                    for p in dynamic]
            if any(d["wall_ms"] for d in data):
                yield tag + "-time.svg", chart(data, "Tempo di analisi con coda dinamica",
                      caption + "   /   mediana in memoria e intervallo Q1–Q3",
                      [("wall_ms", "Dinamica", 3)], False, True, axis="chunk")
            series = [(m, label, i) for i, (m, label) in enumerate(zip(STATIC, ("Contigua", "Ciclica")))
                      if any(d[m] for d in data)]
            if series:
                yield tag + "-speedup.svg", chart(data, "Speedup della coda dinamica",
                      caption + "   /   mediana statica divisa per mediana dinamica", series, True, False, axis="chunk")
            ordered = [p for p in rows if p["policy"] in STATIC] + dynamic
            shown = [(p["policy"] + (f' K={p["chunk"]}' if p["chunk"] else ""), self.work[p["id"]])
                     for p in ordered if p["id"] in self.work]
            if shown:
                yield tag + "-work.svg", work_chart(caption, shown)


def work_chart(caption, rows):
    """Linear bars with a common scale per kernel. Red ticks identify idle blocks."""
    height = 145 + 104 * len(rows)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}" '
           'font-family="Arial, sans-serif" font-size="15" fill="#142d44" role="img">',
           f'<title>Assegnazione per blocco · {caption}</title><rect width="100%" height="100%" fill="white"/>',
           f'<text x="24" y="35" font-size="23" font-weight="bold">Lavoro per blocco · {caption}</text>',
           '<text x="24" y="65">Un lancio diagnostico separato per kernel. Blocchi in ordine di ID da 0. '
           'I segni rossi indicano blocchi inattivi.</text>']
    for col, kernel in enumerate(KERNELS):
        left = 177 + col * 410
        peak = max((max(work[kernel], default=0) for _, work in rows), default=0)
        heading = "Istogramma · pixel" if not col else "RS · gruppi"
        svg.append(f'<text x="{left}" y="104" font-weight="bold">{heading} · scala 0–{peak}</text>')
        for i, (name, work) in enumerate(rows):
            y = 198 + i * 104
            if not col:
                svg.append(f'<text x="24" y="{y-33}">{name}</text>')
            values = work[kernel]
            if not values:
                svg.append(f'<text x="{left}" y="{y-33}">Nessun lavoro</text>')
                continue
            step = 382 / len(values)
            svg.append(f'<path d="M{left} {y}h382" stroke="#aab8c7"/>')
            for b, value in enumerate(values):
                h = 78 * value / peak if peak and value else 3
                color = ("#00776c" if not col else "#365695") if value else "#b73922"
                svg.append(f'<rect x="{left + b * step:.2f}" y="{y-h:.2f}" width="{step*.88:.2f}" '
                           f'height="{h:.2f}" fill="{color}"><title>Blocco {b} · {value}</title></rect>')
    return "\n".join(svg + ["</svg>"])
