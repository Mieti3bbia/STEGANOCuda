"""Write large results one case at a time. Only verified observations enter plots."""

import csv
import json
from collections import Counter
from contextlib import ExitStack
from html import escape
from curves import comparison_charts

INTERVALS = ("allocation_ms", "h2d_ms", "kernel_ms", "d2h_ms", "compute_path_ms")
TIMINGS = ("wall_ms", "cpu_ms", "one_gpu_ms", "one_worker_ms", "dispatch_ms", *INTERVALS,
           "histogram_ms", "rs_ms")
IDENTITY = ("run_id", "id", "algorithm", "backend", "scope")
METRICS = ("images", "pixels", "gpu_count", "speedup", "speedup_status", "images_per_s", "pixels_per_s",
           "throughput_status", "strong_scaling_speedup", "parallel_efficiency", "scaling_status",
           "cpu_threads", "chunk_size", "peak_work_bytes", "peak_raster_bytes")
LAUNCH = ("kernel", "status", "instances", "geometry", "block_dim", "grid_dim", "blocks", "threads_per_block",
          "launched_threads", "work_items", "threads_with_work", "thread_efficiency",
          "load_balance_efficiency", "theoretical_occupancy", "traversal", "elements_per_thread",
          "tile_width", "tile_height", "aggregation", "reduction", "memory_strategy",
          "tile_schedule", "tile_count", "tiles_per_claim", "trace_assignments")


def encoded(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class Archive(ExitStack):
    def __init__(self, path, header):
        super().__init__()
        self.path, self.header = path, header
        self.totals = Counter()
        self.plots = {}

    def table(self, name, columns):
        stream = self.enter_context((self.path / name).open("x", encoding="utf-8", newline=""))
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        return writer

    def __enter__(self):
        self.path.mkdir(parents=True, exist_ok=False)
        try:
            self.report = self.enter_context((self.path / "report.json").open("x", encoding="utf-8"))
            self.report.write(encoded(self.header)[:-1] + ("," if self.header else "") + '"cases":[\n')
            self.cases = self.table("cases.csv", [
                *IDENTITY, "status", "reason", "comparison", "duplicate_of", "plan_id", "requested",
                "synthetic", "width", "height", "seed", "batch-size", "schedule", "streams",
                "warmup", "repetitions", "preparation_ms", "setup_ms", *METRICS,
                *(f"{t}_{s}" for t in TIMINGS for s in ("median", "q1", "q3", "iqr"))])
            self.samples = self.table("samples.csv", [*IDENTITY, "repetition", *TIMINGS, "workers",
                                                      "cpu_stages", "peak_raster_bytes"])
            self.kernels = self.table("kernels.csv", [*IDENTITY, "image_ids", "uuid", "sm_count", *LAUNCH])
            if "scheduling" in self.header.get("config", {}):
                self.blocks = self.table("blocks.csv", ["run_id", "id", "kernel", "unit", "block", "tiles",
                                                       "items", "attempts"])
                self.controls = self.table("controls.csv", ["run_id", "id", "kernel", "repetition", "control_ms"])
            return self
        except Exception:
            self.close()
            raise

    def record(self, row):
        if self.totals:
            self.report.write(",\n")
        self.report.write(encoded(row))
        self.report.flush()
        self.totals[row["status"]] += 1
        req, summary = row["requested"], row["summary"] or {}
        basic = dict(run_id=self.header.get("run_id"), id=row["id"], backend=req["backend"], algorithm=req["algorithm"],
                     scope=row.get("plan", {}).get("scope"))
        times = {f"{t}_{k}": value for t in TIMINGS for k, value in summary.get(t, {}).items()}
        parameters = {k: req.get(k) for k in ("synthetic", "width", "height", "seed", "batch-size", "schedule",
                                               "streams", "warmup", "repetitions")}
        self.cases.writerow({**row, **basic, "requested": encoded(req), **parameters, **summary, **times})
        if row["status"] != "passed":
            return
        measurement = row["measurement"]
        for sample in measurement["samples"]:
            self.samples.writerow({**basic, **sample, "workers": encoded(sample.get("workers", [])),
                                   "cpu_stages": encoded(sample.get("cpu_stages", []))})
        if "effective" in measurement:
            self.launches(basic, measurement["effective"], [0])
        else:
            for worker in row["result"]["workers"]:
                for transfer in worker["transfers"]:
                    self.launches(basic, transfer["effective"], transfer["image_ids"])
        label = f'{basic["id"]}  ·  {basic["backend"]}'
        if basic["backend"] == "cpu-threaded":
            label = (f'{basic["id"]}  ·  {summary["schedule"]}  ·  '
                     f'p={summary["cpu_threads"]}  ·  chunk={summary["chunk_size"]}')
        key = basic["scope"], basic["algorithm"]
        if not {"comparison", "scheduling"}.intersection(self.header.get("config", {})):
            self.plots.setdefault(key, []).append((label, summary["wall_ms"], summary["speedup"],
                                                  summary["strong_scaling_speedup"], summary["parallel_efficiency"]))

    def launches(self, basic, effective, ids):
        device = effective["device"]
        if "scheduling" in self.header.get("config", {}):
            for trace in effective["assignment_traces"]:
                info = dict(basic, kernel=trace["kernel"], unit=trace["unit"])
                for b, items in enumerate(trace["items_per_block"]):
                    self.blocks.writerow(dict(info, block=b, items=items, tiles=trace["tiles_per_block"][b],
                                              attempts=trace["attempts_per_block"][b]))
                for i, ms in enumerate(trace["control_ms"], 1):
                    self.controls.writerow(dict(info, repetition=i, control_ms=ms))
        for k in effective["kernels"]:
            self.kernels.writerow({**basic, "image_ids": encoded(ids), "uuid": device["uuid"],
                                   "sm_count": device["sm_count"], **k,
                                   "block_dim": encoded(k["block_dim"]), "grid_dim": encoded(k["grid_dim"])})

    def finish(self, footer, study=None):
        figures = []
        if "scheduling" in self.header.get("config", {}):
            data = footer["scheduling"] = study.summary()
            points = data["points"]
            columns = dict.fromkeys(k for p in points for k in p)
            table = self.table("scheduling.csv", ["run_id", *columns])
            for point in points:
                table.writerow(dict(run_id=self.header.get("run_id"), **point))
            for filename, svg in study.charts(points):
                (self.path / filename).write_text(svg, encoding="utf-8")
                figures.append(filename)
        elif study is not None:
            data = footer["comparison"] = study.summary()
            for name, rows in (("comparison", data["points"]), ("break-even", data["break_even"])):
                table = self.table(name + ".csv", ["run_id", *rows[0]])
                for row in rows:
                    table.writerow(dict(run_id=self.header.get("run_id"),
                                        **{k: encoded(v) if isinstance(v, list) else v for k, v in row.items()}))
            for dist, curve in study.curves.items():
                for filename, svg in comparison_charts(dist, list(curve.values())):
                    (self.path / filename).write_text(svg, encoding="utf-8")
                    figures.append(filename)
        for (scope, method), points in self.plots.items():
            for index, kind in enumerate(("time", "speedup", "scaling", "efficiency"), 1):
                data = [(p[0], p[1], p[index] if index > 1 else p[2]) for p in points if p[index] is not None]
                for offset in range(0, len(data), 24):
                    filename = f"{method}-{kind}-{1 + offset // 24}.svg"
                    chart = plot(scope, method, kind, data[offset:offset + 24])
                    (self.path / filename).write_text(chart, encoding="utf-8")
                    figures.append(filename)
        end = dict(footer, totals=dict(self.totals), figures=figures)
        self.report.write("\n]," + encoded(end)[1:] + "\n")


def plot(scope, method, kind, points):
    """Horizontal dot plot, one timing boundary and operation per page."""
    timing = kind == "time"
    title, guide = {
        "time": ("Tempo mediano (ms)", "Punto = mediana     Linea = intervallo Q1–Q3"),
        "speedup": ("Speedup rispetto alla CPU seriale (×)", "Mediana seriale / mediana variante"),
        "scaling": ("Speedup S(p) (×)", "T(1) / T(p) a carico fisso"),
        "efficiency": ("Efficienza parallela E(p)", "S(p) / p     Linea tratteggiata a 1 = 100%"),
    }[kind]
    boundary = "calcolo su dati in memoria" if scope == "compute_wall" else "pipeline batch"
    start = max(270, 36 + max(len(p[0]) for p in points) * 8)
    width, height = start + 620, 136 + 34 * len(points)
    high = max([p[1]["q3"] for p in points] + [1e-9]) if timing else max([1.0] + [p[2] for p in points])
    scale = 492 / high
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="Arial,sans-serif" fill="#192d43" font-size="13">',
           f'<title>{title} · {method} · {boundary}</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="20" y="34" font-size="21" font-weight="bold">{title} · {method}</text>',
           f'<text x="20" y="59" fill="#435b74">{boundary.capitalize()}   |   {guide}</text>']
    for i in range(5):
        x = start + 123 * i
        svg.append(f'<path d="M{x} 84 V{height-32}" stroke="#dbe4ed"/>')
        svg.append(f'<text x="{x}" y="{height-12}" text-anchor="middle">{high*i/4:.3g}</text>')
    if not timing:
        svg.append(f'<path d="M{start+scale} 84 V{height-32}" stroke="#944c16" stroke-dasharray="4 3"/>')
    for index, (label, values, speed) in enumerate(points):
        y = 100 + 34 * index
        value = values["median"] if timing else speed
        x = start + value * scale
        color = "#275fa5" if speed is None else "#007865"
        svg.append(f'<text x="20" y="{y+5}">{escape(label)}</text>')
        if timing:
            a, b = start + values["q1"] * scale, start + values["q3"] * scale
            svg.append(f'<path d="M{a} {y} H{b}" stroke="{color}" stroke-width="4"/>')
        svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
        svg.append(f'<text x="{width-18}" y="{y+5}" text-anchor="end">{value:.5g}</text>')
    return "\n".join(svg + ["</svg>"])
