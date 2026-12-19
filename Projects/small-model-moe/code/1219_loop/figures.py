"""Render the 1219 execution panels as standalone, embeddable SVGs."""

import argparse
import csv
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np

from summarize import EVAL_STEPS, OFFSETS, POLICIES, SEEDS, load_seeds, select_axis, stack_field


WIDTH = 940
INK = "#213248"
MUTED = "#4c6076"
BLUE = "#3657b5"
TEAL = "#00796f"
GRID = "#e1e7ef"
ZERO = "#8797ab"
ARMS = ("v6", "latest", "full")
SOURCES = (0, 1, 2, 4, 6)
ALLOCATIONS = (
    ("down", "Early", (256, 128, 64, 32, 16, 8)),
    ("up", "Late", (8, 16, 32, 64, 128, 256)),
    ("flat", "Uniform", (84,) * 6),
    ("mid", "Middle", (24, 68, 160, 160, 68, 24)),
)
STYLES = ((BLUE, "circle", None), (TEAL, "square", "8 5"), (MUTED, "diamond", "3 4"))


def number(value, places=2):
    return f"{value:.{places}f}".replace("-", "−")


def scale(value, domain, pixels):
    low, high = domain
    start, stop = pixels
    return start + (value - low) * (stop - start) / (high - low)


def tick_range(values, *, zero=True, padding=0.05):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite figure values")
    low, high = float(values.min()), float(values.max())
    if zero:
        low, high = min(low, 0), max(high, 0)
    if low == high:
        return np.linspace(low - 0.5, high + 0.5, 5)
    pad = (high - low) * padding
    low = low - pad if low != 0 or not zero else low
    high = high + pad if high != 0 or not zero else high
    rough = (high - low) / 4
    power = 10 ** math.floor(math.log10(rough))
    step = next(unit * power for unit in (1, 2, 2.5, 5, 10) if unit * power >= rough)
    return step * np.arange(math.floor(low / step), math.ceil(high / step) + 1)


def fmt_tick(value, step):
    exponent = math.floor(math.log10(abs(step)))
    places = max(0, -exponent)
    if not math.isclose(step, round(step, places), abs_tol=step * 1e-8):
        places += 1
    return number(value, places)


class SVG:
    def __init__(self, name, height, title, description):
        self.name = name
        self.height = height
        self.items = [f'<title id="{name}-title">{escape(title)}</title>',
                      f'<desc id="{name}-desc">{escape(description)}</desc>']
        self.rect(0, 0, WIDTH, height, "#ffffff")
        self.text(36, 48, title, size=30, weight=700)

    def tag(self, name, text=None, **attributes):
        attrs = " ".join(f"{key.replace('_', '-')}={quoteattr(str(value))}"
                         for key, value in attributes.items() if value is not None)
        if text is None:
            self.items.append(f"<{name} {attrs}/>")
        else:
            self.items.append(f"<{name} {attrs}>{escape(str(text))}</{name}>")

    def text(self, x, y, label, *, anchor="start", size=18, weight=400, fill=INK):
        self.tag("text", label, x=x, y=y, text_anchor=anchor, font_size=size, font_weight=weight, fill=fill)

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dash=None):
        self.tag("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width, stroke_dasharray=dash)

    def rect(self, x, y, width, height, fill, *, stroke=None, radius=0):
        self.tag("rect", x=x, y=y, width=width, height=height, fill=fill, stroke=stroke, rx=radius)

    def polyline(self, points, color, *, width=2.5, dash=None, arrow=False):
        coordinates = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
        self.tag("polyline", points=coordinates, fill="none", stroke=color, stroke_width=width,
                 stroke_linejoin="round", stroke_linecap="round", stroke_dasharray=dash,
                 marker_end=f"url(#{self.name}-arrow)" if arrow else None)

    def marker(self, x, y, color, shape="circle", size=5, *, outline=None):
        if shape == "circle":
            self.tag("circle", cx=x, cy=y, r=size, fill=color, stroke=outline, stroke_width=1.5)
        elif shape == "square":
            self.rect(x - size, y - size, 2 * size, 2 * size, color, stroke=outline)
        elif shape == "diamond":
            points = f"{x},{y-size} {x+size},{y} {x},{y+size} {x-size},{y}"
            self.tag("polygon", points=points, fill=color, stroke=outline, stroke_width=1.5)
        else:
            raise ValueError(shape)

    def render(self):
        opening = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {self.height}" '
                   f'width="{WIDTH}" height="{self.height}" role="img" '
                   f'aria-labelledby="{self.name}-title {self.name}-desc" '
                   'font-family="Arial, sans-serif" font-size="18">')
        return "\n".join([opening, *self.items, "</svg>", ""])


def horizontal_axis(svg, ticks, left, right, top, bottom):
    x = lambda value: scale(value, (ticks[0], ticks[-1]), (left, right))
    for tick in ticks:
        svg.line(x(tick), top, x(tick), bottom, ZERO if tick == 0 else GRID)
        svg.text(x(tick), bottom + 25, fmt_tick(tick, ticks[1] - ticks[0]), anchor="middle", fill=MUTED)
    svg.line(left, bottom, right, bottom, ZERO)
    return x


def vertical_axis(svg, ticks, left, right, top, bottom):
    y = lambda value: scale(value, (ticks[0], ticks[-1]), (bottom, top))
    for tick in ticks:
        svg.line(left, y(tick), right, y(tick), ZERO if tick == 0 else GRID, 1.6 if tick == 0 else 1)
        svg.text(left - 12, y(tick) + 6, fmt_tick(tick, ticks[1] - ticks[0]), anchor="end", fill=MUTED)
    return y


def series(svg, x, y, values, style):
    color, marker, dash = style
    points = list(zip(x, [y(value) for value in values], strict=True))
    svg.polyline(points, color, dash=dash)
    for px, py in points:
        svg.marker(px, py, color, marker, outline="#ffffff")


def legend(svg, x, y, label, style):
    color, marker, dash = style
    svg.line(x, y - 6, x + 29, y - 6, color, 2.5, dash)
    svg.marker(x + 14.5, y - 6, color, marker, outline="#ffffff")
    svg.text(x + 38, y, label)


def policy_data(rows):
    rows = list(rows)
    result = []
    for arm, label, slots in ALLOCATIONS:
        row, = [row for row in rows if (row["panel"], row["arm"], row["reference"], row["window"], row["metric"])
                == ("hold", arm, "full", "all", "NLL")]
        mean, low, high = (float(row[key]) for key in ("mean", "low", "high"))
        if not (0 <= low <= high <= 0.14 and 0 <= mean <= 0.14):
            raise ValueError(f"{arm} estimate or interval does not fit the requested 0–0.14 axis")
        result.append((label, slots, mean, low, high))
    return result


def policy_figure(data):
    svg = SVG("policy", 416, "KV allocation and prediction loss",
              "Four allocations on held-out XSum. Points show mean extra loss against full KV. Bars show 95% intervals.")
    svg.text(36, 90, "Slots by round", weight=700)
    svg.text(486, 90, "Extra loss on held-out XSum", weight=700)
    svg.text(899, 126, "Mean", anchor="end", fill=MUTED)
    for loop in range(6):
        svg.text(147 + 53 * loop, 126, str(loop + 1), anchor="middle", fill=MUTED)
    ticks = np.arange(8) * 0.02
    x = horizontal_axis(svg, ticks, 487, 790, 143, 342)
    svg.text(638, 400, "nats per token", anchor="middle", fill=MUTED)
    for index, (label, slots, mean, low, high) in enumerate(data):
        y = 165 + 50 * index
        highlight = label == "Middle"
        color = BLUE if highlight else MUTED
        svg.text(36, y + 6, label, weight=700 if highlight else 400, fill=color)
        for i, count in enumerate(slots):
            cell_x = 124 + 53 * i
            svg.rect(cell_x, y - 17, 46, 34, "#edf1f7", radius=4)
            svg.tag("rect", x=cell_x, y=y - 17, width=46, height=34, rx=4,
                    fill=color, opacity=0.61 * count / 256)
            svg.text(cell_x + 23, y + 6, str(count), anchor="middle", weight=700,
                     fill="#ffffff" if count >= 220 else INK)
        svg.items.append(f"<g><title>{label} mean {number(mean, 4)} and interval {number(low, 4)} to {number(high, 4)}</title>")
        svg.line(x(low), y, x(high), y, color, 2.5)
        for endpoint in (low, high):
            svg.line(x(endpoint), y - 6, x(endpoint), y + 6, color, 2)
        svg.marker(x(mean), y, color, size=6, outline="#ffffff")
        svg.items.append("</g>")
        svg.text(899, y + 6, number(mean, 4), anchor="end", weight=700, fill=color)
    return svg


def boundary_data(root):
    keys = ("doc_ids", "target_ids", "tasks", "policies", "metric_names", "boundary_offsets",
            *(f"target_positions{offset}" for offset in OFFSETS))
    archives = load_seeds([root / "boundary" / f"hrj_{seed}.npz" for seed in SEEDS], keys)
    meta = archives[0]
    np.testing.assert_array_equal(meta["boundary_offsets"], OFFSETS)
    down, up = (select_axis(meta["policies"], name) for name in POLICIES)
    nll = select_axis(meta["metric_names"], "nll")
    curves = {}
    for offset in OFFSETS:
        positions = meta[f"target_positions{offset}"]
        np.testing.assert_array_equal(positions, np.arange(257 + offset, 273))
        data = stack_field(archives, f"s{offset}")[..., nll]
        delta = data[:, :, :, down, :] - data[:, :, :, up, :]
        curves[offset] = dict(zip((positions - 256).tolist(), delta.mean(axis=(0, 1, 2)), strict=True))
    native = np.array(list(curves[0].values()))
    pairs = [(word, curves[0][word], curves[word - 1][word]) for word in (2, 5)]
    return native, pairs


def boundary_figure(native, pairs):
    svg = SVG("boundary", 797, "Moving the compression boundary",
              "Positive loss differences favor late priority. Paired points compare identical target positions.")
    svg.text(36, 88, "Loss with early priority − loss with late priority (nats per token)", weight=700)
    svg.text(36, 126, "Original boundary", weight=700)
    ticks = tick_range(native, padding=0.18)
    y = vertical_axis(svg, ticks, 107, 887, 149, 367)
    grid_midpoints = (ticks[:-1] + ticks[1:]) / 2
    xs = np.linspace(132, 862, len(native))
    for i, (px, value) in enumerate(zip(xs, native, strict=True)):
        color = TEAL if value < 0 else BLUE
        svg.rect(px - 12, min(y(0), y(value)), 24, abs(y(value) - y(0)), color)
        if i == 0:
            label_level = grid_midpoints[np.abs(grid_midpoints - value).argmin()]
            svg.text(px + 18, y(label_level), number(value, 3), anchor="start", weight=700, fill=color)
        elif i == 1:
            svg.text(px + 3, y(value) + (24 if value < 0 else -10),
                     number(value, 3), anchor="start", weight=700, fill=color)
        svg.text(px, 398, str(i + 1), anchor="middle", fill=MUTED)
    svg.text(497, 432, "Target position", anchor="middle", fill=MUTED)
    svg.text(36, 487, "Same target after the boundary moves", weight=700)
    legend(svg, 440, 523, "Original", STYLES[0])
    legend(svg, 620, 523, "First after move", STYLES[1])
    x = horizontal_axis(svg, tick_range([value for _, old, new in pairs for value in (old, new)], padding=0.14),
                        165, 874, 550, 713)
    for i, (word, old, new) in enumerate(pairs):
        py = 589 + 77 * i
        svg.text(36, py + 6, f"Target {word}", weight=700)
        svg.line(x(old), py, x(new), py, ZERO, 2)
        svg.marker(x(old), py, BLUE, size=6)
        svg.marker(x(new), py, TEAL, "square", 5)
        svg.text(x(old), py - 12, number(old, 3), anchor="middle", fill=BLUE, weight=700)
        svg.text(x(new), py + 26, number(new, 3), anchor="middle", fill=TEAL, weight=700)
    svg.text(520, 775, "Loss difference (nats per token)", anchor="middle", fill=MUTED)
    return svg


def layer_data(root):
    archives = load_seeds([root / "replay" / f"hrj_{seed}.npz" for seed in SEEDS],
                          ("doc_ids", "target_ids", "tasks", "methods", "metric_names", "geometry_tensors", "geometry_metrics"))
    meta = archives[0]
    nll = stack_field(archives, "s")[..., select_axis(meta["metric_names"], "nll")]
    full = nll[:, :, :, select_axis(meta["methods"], "full"), :]
    effects = []
    for suffix in ("", "_v"):
        selected = [select_axis(meta["methods"], f"one{loop}{suffix}") for loop in range(1, 7)]
        losses = nll[:, :, :, selected, :] - full[:, :, :, None, :]
        effects.append(losses.mean(axis=(0, 1, 2, 4)))
    geometry = stack_field(archives, "geometry")
    v = geometry[:, :, :, :, select_axis(meta["geometry_tensors"], "V"), :]
    cosines = [v[..., select_axis(meta["geometry_metrics"], name)].mean(axis=(0, 1, 2))
               for name in ("adjacent_cos", "offset128_cos")]
    return np.asarray(effects), np.asarray(cosines)


def layers_figure(effects, cosines):
    svg = SVG("layers", 682, "Single-round compression and V similarity",
              "Each loss point compresses one round to 84 slots. Cosines compare V within the same prefix.")
    svg.text(36, 91, "Extra loss (nats per token)", weight=700)
    legend(svg, 485, 91, "Merged K and V", STYLES[0])
    legend(svg, 705, 91, "V only", STYLES[1])
    xs = np.linspace(136, 859, 6)
    y = vertical_axis(svg, tick_range(effects), 103, 885, 116, 306)
    for values, style in zip(effects, STYLES[:2], strict=True):
        series(svg, xs, y, values, style)
    svg.text(36, 365, "V cosine similarity", weight=700)
    legend(svg, 485, 365, "Adjacent", STYLES[0])
    legend(svg, 705, 365, "128 apart", STYLES[1])
    y = vertical_axis(svg, tick_range(cosines), 103, 885, 391, 592)
    for values, style in zip(cosines, STYLES[:2], strict=True):
        series(svg, xs, y, values, style)
    for loop, px in enumerate(xs, start=1):
        svg.text(px, 620, str(loop), anchor="middle", fill=MUTED)
    svg.text(499, 655, "Round", anchor="middle", fill=MUTED)
    return svg


def loss_data(root):
    curves = []
    expected = np.asarray(EVAL_STEPS) * (32 * 511)
    for arm in ARMS:
        seeds = []
        for seed in SEEDS:
            path = root / "train" / f"{arm}_{seed}" / "metrics.jsonl"
            with path.open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            evaluations = [row for row in rows if row["event"] == "eval"]
            np.testing.assert_array_equal([row["step"] for row in evaluations], EVAL_STEPS, err_msg=str(path))
            np.testing.assert_array_equal([row["tokens_seen"] for row in evaluations], expected, err_msg=str(path))
            np.testing.assert_array_equal([row["eval_targets"] for row in evaluations], [130816] * len(EVAL_STEPS),
                                          err_msg=str(path))
            seeds.append([row["loss"] for row in evaluations])
        curves.append(np.mean(seeds, axis=0, dtype=np.float64))
    return expected / 1_000_000, np.asarray(curves)


def loss_figure(tokens, losses):
    svg = SVG("loss", 479, "Validation loss at matched token counts",
              "Each series averages three seeds. The right panel shows the last three evaluations relative to Refresh.")
    for x, label, style in zip((299, 490, 669), ("Fusion", "Latest", "Refresh"), STYLES, strict=True):
        legend(svg, x, 89, label, style)
    svg.text(36, 134, "Validation NLL (nats per token)", weight=700)
    svg.text(505, 134, "NLL minus Refresh (nats per token)", weight=700)
    difference = losses[:2, -3:] - losses[2, -3:]
    for xs, values, styles, left, right in ((tokens, losses, STYLES, 93, 445),
                                           (tokens[-3:], difference, STYLES[:2], 585, 895)):
        y = vertical_axis(svg, tick_range(values, zero=left == 585), left, right, 156, 391)
        pxs = scale(xs, (xs[0], xs[-1]), (left + 9, right - 9))
        for data, style in zip(values, styles, strict=True):
            series(svg, pxs, y, data, style)
        for px, token in zip(pxs, xs, strict=True):
            svg.text(px, 417, number(token, 1), anchor="middle", fill=MUTED)
        svg.text((left + right) / 2, 451, "Training targets (millions)", anchor="middle", fill=MUTED)
    return svg


def source_data(root):
    archives = load_seeds([root / "probe" / f"v6_{seed}.d.npz" for seed in SEEDS],
                          ("doc_ids", "target_ids", "methods", "metric_names", "source_loops"))
    meta = archives[0]
    sources = [select_axis(meta["source_loops"], loop) for loop in SOURCES]
    gates = 100 * stack_field(archives, "l6_gate_mean")[:, :, sources].mean(axis=1)
    nll = stack_field(archives, "s")[..., select_axis(meta["metric_names"], "nll")]
    dropped = [select_axis(meta["methods"], f"drop_v{loop}") for loop in SOURCES]
    base = select_axis(meta["methods"], "base")
    differences = nll[:, :, dropped, :] - nll[:, :, base:base + 1, :]
    return gates, differences.mean(axis=(1, 3))


def sources_figure(gates, differences):
    svg = SVG("sources", 502, "Value sources at the L6 write",
              "Small dots show individual seeds. Diamonds show the equal-weight means. Removal renormalizes the remaining sources.")
    svg.marker(42, 89, "#a6b2c2", size=4)
    svg.text(55, 95, "Individual seed")
    svg.marker(237, 89, INK, "diamond", 6)
    svg.text(251, 95, "Three-seed mean")
    svg.text(125, 140, "Gate weight (%)", weight=700)
    svg.text(480, 140, "Extra loss after removal", weight=700)
    svg.text(903, 140, "Mean", anchor="end", fill=MUTED)
    gx = horizontal_axis(svg, tick_range(gates), 126, 380, 160, 422)
    lx = horizontal_axis(svg, tick_range(differences), 483, 791, 160, 422)
    for i, loop in enumerate(SOURCES):
        y = 181 + 52 * i
        svg.text(36, y + 6, f"V{loop}", weight=700)
        for data, x, color in ((gates, gx, TEAL), (differences, lx, BLUE)):
            values = data[:, i]
            for py, value in zip((y - 11, y, y + 11), values, strict=True):
                svg.marker(x(value), py, "#a6b2c2", size=4)
            svg.marker(x(values.mean()), y, color, "diamond", 6, outline="#ffffff")
        svg.text(903, y + 6, number(differences[:, i].mean(), 4), anchor="end", fill=BLUE, weight=700)
    svg.text(638, 484, "nats per token", anchor="middle", fill=MUTED)
    return svg


def architecture_figure():
    svg = SVG("architecture", 861, "From the L6 write to the L9 read",
              "Five raw values fuse per source position. L9 uses one set of key weights for raw and mixed values before gating and MoE.")
    svg.items.append('<defs><marker id="architecture-arrow" viewBox="0 0 10 10" refX="9" refY="5" '
                     'markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0 L10 5 L0 10 Z" '
                     'fill="context-stroke"/></marker></defs>')

    def box(x, y, width, height, label, fill="#f3f6fa", stroke=GRID, text=INK):
        svg.rect(x, y, width, height, fill, stroke=stroke, radius=7)
        svg.text(x + width / 2, y + height / 2 + 6, label, anchor="middle", weight=700, fill=text)

    def arrow(points, color=MUTED):
        svg.polyline(points, color, width=2, arrow=True)

    svg.text(36, 91, "KV refresh schedule", weight=700)
    reused = {3: 2, 5: 4, 7: 6, 8: 6, 9: 6}
    for loop in range(10):
        px = 36 + 89 * loop
        if loop in SOURCES:
            box(px, 108, 66, 42, f"L{loop}", BLUE, BLUE, "#ffffff")
            svg.text(px + 33, 176, "Write", anchor="middle", fill=BLUE)
        else:
            box(px, 108, 66, 42, f"L{loop}", "#ffffff", TEAL if loop == 9 else GRID)
            svg.text(px + 33, 176, f"Use L{reused[loop]}", anchor="middle", fill=MUTED)
    svg.line(36, 203, 904, 203)
    svg.text(36, 240, "L6 writes at source position j", weight=700)
    svg.text(524, 240, "L9 scores the current query i", weight=700)
    for i, source in enumerate(SOURCES):
        x = 54 + 82 * i
        box(x, 262, 68, 43, f"V{source}(j)")
        svg.line(x + 34, 305, x + 34, 326, BLUE, 2)
    svg.line(88, 326, 416, 326, BLUE, 2)
    arrow([(252, 326), (252, 352)], BLUE)
    box(174, 353, 156, 42, "Slot gate", "#eef2fc", BLUE)
    arrow([(252, 395), (252, 421)], BLUE)
    box(156, 422, 192, 42, "Mixed V(j)", "#eef2fc", BLUE)

    box(545, 262, 116, 43, "Q(i)", "#e7f3f0", TEAL)
    box(740, 262, 116, 43, "K6(j)", "#e7f3f0", TEAL)
    arrow([(603, 305), (603, 341), (649, 341), (649, 360)], TEAL)
    arrow([(798, 305), (798, 360)], TEAL)
    box(558, 361, 306, 50, "Shared weights across j", "#e7f3f0", TEAL)

    svg.rect(51, 512, 850, 112, "#ffffff", stroke=GRID, radius=9)
    svg.text(650, 545, "Same weights for both reads", anchor="middle", fill=TEAL, weight=700)
    arrow([(711, 411), (711, 512)], TEAL)
    arrow([(54, 284), (29, 284), (29, 575), (72, 575)], MUTED)
    arrow([(252, 464), (252, 487), (458, 487), (458, 554)], BLUE)
    box(73, 554, 222, 42, "Weighted raw V0", "#f3f6fa", ZERO)
    box(350, 554, 216, 42, "Weighted mixed V", "#eef2fc", BLUE)
    arrow([(184, 596), (184, 647), (263, 647), (263, 666)])
    arrow([(458, 596), (458, 647), (382, 647), (382, 666)], BLUE)
    box(232, 667, 180, 42, "Gated merge", "#f3f6fa", ZERO)
    arrow([(322, 709), (322, 731)])
    box(207, 732, 230, 42, "Update current state", "#f3f6fa", ZERO)
    arrow([(322, 774), (322, 800)])
    box(259, 801, 126, 42, "MoE", "#f3f6fa", ZERO)
    return svg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with (args.root / "policies.csv").open(encoding="utf-8", newline="") as stream:
        policies = policy_data(csv.DictReader(stream))
    figures = (policy_figure(policies), boundary_figure(*boundary_data(args.root)),
               layers_figure(*layer_data(args.root)), loss_figure(*loss_data(args.root)),
               sources_figure(*source_data(args.root)), architecture_figure())
    args.out.mkdir()
    for figure in figures:
        with (args.out / f"{figure.name}.svg").open("x", encoding="utf-8") as stream:
            stream.write(figure.render())


if __name__ == "__main__":
    main()
