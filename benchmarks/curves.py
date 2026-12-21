"""Print-ready SVG curves for M07B. The driver needs only the Python standard library."""

import math
from html import escape

from comparison import GPUS

LABELS = {"serial": "CPU seriale", "threaded": "CPU multithread", "naive": "CUDA naive",
          "optimized": "CUDA ottimizzata"}
COLORS = ("#304560", "#6f45b0", "#c25510", "#00776c", "#2967bc")


def comparison_charts(dist, points):
    def series(names, suffix):
        return [(n + suffix, LABELS[n], i) for i, n in enumerate(LABELS) if n in names]

    def render(tag, title, caption, keys, ratios=False, quartiles=False):
        visible = [item for item in keys if any(p[item[0]] for p in points)]
        if visible:
            yield f"comparison-{dist}-{tag}.svg", chart(
                points, title, f"{dist}   /   {caption}", visible, ratios, quartiles)

    yield from render("time", "Tempo di analisi", "Mediana in memoria · segmenti da Q1 a Q3",
                      series(LABELS, "_ms"), quartiles=True)
    yield from render("speedup", "Speedup rispetto alla CPU seriale",
                      "Mediana CPU abbinata / mediana variante",
                      series(("threaded", *GPUS), "_vs_serial"), ratios=True)
    yield from render("threaded", "Speedup rispetto alla CPU multithread",
                      "Mediana CPU multithread / mediana GPU",
                      series(GPUS, "_vs_threaded"), ratios=True)
    yield from render("optimization", "Guadagno delle ottimizzazioni CUDA",
                      "Mediana naive / mediana ottimizzata",
                      [("optimization_speedup", "Tempo complessivo", 3),
                       ("kernel_optimization_speedup", "Soli kernel", 1)], ratios=True)
    for gpu in GPUS:
        fields = [("ms", "Totale"), ("allocation_ms", "Allocazione"), ("h2d_ms", "H2D"),
                  ("kernel_ms", "Kernel"), ("d2h_ms", "D2H")]
        yield from render(gpu, "Tempi per fase · " + LABELS[gpu],
                          "Mediane misurate separatamente · le durate possono sovrapporsi",
                          [(gpu + "_" + key, label, i) for i, (key, label) in enumerate(fields)])


def marker(x, y, color, index, tip=""):
    shape = ('<circle r="4.3"/>', '<rect x="-4" y="-4" width="8" height="8"/>',
             '<path d="M0 -5.8 L5.8 0 0 5.8 -5.8 0Z"/>', '<path d="M0 -5.7 L5.5 4 -5.5 4Z"/>',
             '<path d="M0 5.7 L5.5 -4 -5.5 -4Z"/>')[index]
    return (f'<g transform="translate({x:.2f} {y:.2f})" fill="{color}" stroke="white" stroke-width="1">'
            f'<title>{escape(tip)}</title>{shape}</g>')


def chart(points, title, caption, series, ratios, quartiles, *, axis="pixels"):
    """Both axes are logarithmic. A missing or unresolved timer breaks a line."""
    left, right, top, bottom = 105, 925, 156, 520
    grid, muted = "#dde4ec", "#475c72"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="600" viewBox="0 0 960 600" '
           'font-family="Arial, sans-serif" font-size="15" fill="#142d44" role="img">',
           f'<title>{escape(title)} · {escape(caption)}</title>', '<rect width="960" height="600" fill="white"/>']

    def label(x, y, value, anchor="start", attrs=""):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" {attrs}>{escape(value)}</text>')

    def line(x1, y1, x2, y2, color, attrs=""):
        svg.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" {attrs}/>')

    label(32, 38, title, attrs='font-weight="bold" font-size="25"')
    label(32, 67, caption + (" · parità a 1×" if ratios else ""), attrs=f'fill="{muted}"')
    for i, (_, name, index) in enumerate(series):
        x = 48 + i * min(232, 900 // len(series))
        line(x-14, 104, x+14, 104, COLORS[index], 'stroke-width="2.5"')
        svg.append(marker(x, 104, COLORS[index], index))
        label(x+22, 109, name)

    def interval(point, key):
        if quartiles:
            return [point[key[:-3] + suffix] for suffix in ("_q1_ms", "_q3_ms")]
        return []

    values = [v for point in points for key, _, _ in series
              for v in [point[key], *interval(point, key)] if v]
    if ratios:
        values.append(1)
    # Choose round tick steps on base-10 axes and include parity explicitly.
    lo, hi = math.log10(min(values)), math.log10(max(values))
    tick_step = max(1, math.ceil((hi - lo) / 6))
    factors = (1, 2, 5) if hi - lo < 2 else (1,)
    ticks = sorted(m * 10.0**e for e in range(math.floor(lo / tick_step) * tick_step - tick_step,
                                               math.ceil(hi / tick_step) * tick_step + 1, tick_step)
                   for m in factors)
    low = max(t for t in ticks if t <= min(values))
    high = min(t for t in ticks if t >= max(values))
    if low == high:
        low, high = low / 2, high * 2
        ticks = [low, high / 2, high]

    def y_of(v):
        return bottom - (bottom - top) * math.log(v / low) / math.log(high / low)

    start, end = points[0][axis], points[-1][axis]
    xs = [(left+right)/2 if start == end else
          left + (right-left) * math.log(p[axis] / start) / math.log(end / start) for p in points]
    last_label = -100
    for i, (point, x) in enumerate(zip(points, xs)):
        if i != len(xs)-1 and (x-last_label < 70 or right-x < 70):
            continue
        last_label = x
        line(x, top, x, bottom, grid)
        label(x, bottom+27, f'{point["side"]}²' if axis == "pixels" else str(point[axis]), "middle")
    for tick in ticks:
        if low <= tick <= high:
            y = y_of(tick)
            if ratios and tick == 1:
                line(left, y, right, y, muted, 'stroke-width="1.7" stroke-dasharray="6 5"')
            else:
                line(left, y, right, y, grid)
            label(left-12, y+5, f"{tick:.5g}" + ("×" if ratios else ""), "end")
    label(left-12, top-22, "Rapporto" if ratios else "ms", "end", 'font-weight="bold"')
    x_label = "Pixel per immagine" if axis == "pixels" else "Tile per richiesta dinamica (K)"
    label((left+right)/2, 582, x_label + " · scale logaritmiche", "middle", f'fill="{muted}"')

    for key, name, index in series:
        color, previous = COLORS[index], None
        for point, x in zip(points, xs):
            value = point[key]
            if not value:
                previous = None
                continue
            y = y_of(value)
            if previous:
                line(*previous, x, y, color, 'stroke-width="2.4"')
            if quartiles:
                q1, q3 = interval(point, key)
                if q1 and q3:
                    line(x, y_of(q1), x, y_of(q3), color, 'stroke-width="4" opacity="0.55"')
            unit = "×" if ratios else " ms"
            x_value = f'{point["pixels"]} px' if axis == "pixels" else f'K={point[axis]}'
            svg.append(marker(x, y, color, index, f'{name} · {x_value} · {value:.6g}{unit}'))
            previous = (x, y)
    return "\n".join(svg + ["</svg>"])
