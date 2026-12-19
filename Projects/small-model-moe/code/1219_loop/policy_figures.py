"""Draw the round-4 replication and matched-seed V6 contrasts from CSV."""

import argparse
import csv
import math
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring


WIDTH, HEIGHT = 860, 350
INK, BLUE, TEAL = "#14283f", "#3657b5", "#00796f"
GRID, ZERO = "#e1e7ef", "#8294a8"
SEEDS = (1213, 1214, 1215)
ARMS = ("v6", "latest", "full")
EVAL_TARGETS = 130816


def read_boundary(path, panel):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if (row["round"], row["head"], row["seed"], row["window"], row["metric"])
                == ("4", "all", "pooled", "later", "L")]
    result = []
    for task in ("continuation", "summary"):
        row, = [row for row in rows if row["task"] == task]
        mean, low, high = (1e6 * float(row[key]) for key in ("mean", "ci95_low", "ci95_high"))
        if int(row["n_docs"]) != 512 or not all(map(math.isfinite, (mean, low, high))) or low > high:
            raise ValueError(f"{path}: expected 512 documents and a finite ordered interval for {task}")
        result.append((panel, task.capitalize(), mean, low, high))
    return result


def read_training(path):
    selected, coordinates = {}, set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        for arm, seed, step, tokens_seen, eval_targets, nll in reader:
            if arm not in ARMS or int(step) != 1024 or int(seed) not in SEEDS:
                continue
            key = arm, int(seed)
            loss = float(nll)
            if key in selected or int(eval_targets) != EVAL_TARGETS or not math.isfinite(loss):
                raise ValueError(f"{path}: invalid or duplicate final evaluation for {key}")
            selected[key] = loss
            coordinates.add(int(tokens_seen))
    if len(coordinates) != 1:
        raise ValueError(f"{path}: final evaluations must share a training-target count")
    return [(seed, selected["latest", seed] - selected["v6", seed],
             selected["full", seed] - selected["v6", seed]) for seed in SEEDS]


def add(parent, name, **attributes):
    return SubElement(parent, name, {key.replace("_", "-"): str(value) for key, value in attributes.items()})


def label(parent, x, y, value, *, anchor="start", size=17, weight=400, color=INK):
    add(parent, "text", x=x, y=y, text_anchor=anchor, font_size=size,
        font_weight=weight, fill=color).text = str(value)


def line(parent, x1, y1, x2, y2, stroke=GRID, width=1):
    add(parent, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=stroke, stroke_width=width)


def point(parent, x, y, color):
    add(parent, "circle", cx=x, cy=y, r=5.5, fill=color, stroke="#ffffff", stroke_width=1)


def canvas(name, title, description):
    svg = Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "width": str(WIDTH), "height": str(HEIGHT),
                          "viewBox": f"0 0 {WIDTH} {HEIGHT}", "role": "img",
                          "aria-labelledby": f"{name}-title {name}-desc", "font-family": "Arial, sans-serif",
                          "font-size": "17"})
    add(svg, "title", id=f"{name}-title").text = title
    add(svg, "desc", id=f"{name}-desc").text = description
    add(svg, "rect", width=WIDTH, height=HEIGHT, fill="#ffffff")
    label(svg, 32, 39, title, size=20, weight=700)
    return svg


def signed(value, places):
    return f"{value:+.{places}f}".replace("-", "−") if value != 0 else f"{0:.{places}f}"


def axis_ticks(values, minimum_step):
    low, high = min(0, min(values)), max(0, max(values))
    padding = (high - low or minimum_step) * 0.07
    low, high = low - padding, high + padding
    rough = max(minimum_step, (high - low) / 3)
    unit = 10 ** math.floor(math.log10(rough))
    step = next(factor * unit for factor in (1, 2, 2.5, 5, 10) if factor * unit >= rough)
    ticks = [i * step for i in range(math.floor(low / step), math.ceil(high / step) + 1)]
    decimals = max(0, -math.floor(math.log10(step)))
    if not math.isclose(round(step, decimals), step, rel_tol=1e-8):
        decimals += 1
    return ticks, decimals


def axis(svg, values, left, right, top, bottom, minimum_step):
    ticks, places = axis_ticks(values, minimum_step)
    low, high = ticks[0], ticks[-1]

    def x(value):
        return left + (value - low) * (right - left) / (high - low)

    for tick in ticks:
        line(svg, x(tick), top, x(tick), bottom, ZERO if tick == 0 else GRID, 1.6 if tick == 0 else 1)
        label(svg, x(tick), bottom + 26, signed(tick, places), anchor="middle")
    line(svg, left, bottom, right, bottom, ZERO)
    return x


def flip_figure(rows):
    svg = canvas("flip", "R4, all heads, targets 2–16",
                 "C minus B on original and replication XSum panels. Each horizontal line is a paired 95% interval.")
    label(svg, 32, 67, "C − B (10⁻⁶ nats/token)")
    label(svg, 828, 94, "Mean", anchor="end", weight=700)
    add(svg, "rect", x=24, y=185, width=812, height=80, rx=5, fill="#f4f7fb")
    x = axis(svg, [value for _, _, *values in rows for value in values], 276, 718, 103, 267, 1)
    for index, (panel, task, mean, low, high) in enumerate(rows):
        y = 122 + 40 * index
        color = BLUE if panel == "Original" else TEAL
        label(svg, 32, y + 6, f"{panel} · {task}")
        line(svg, x(low), y, x(high), y, color, 2)
        for endpoint in (low, high):
            line(svg, x(endpoint), y - 5, x(endpoint), y + 5, color, 1.7)
        point(svg, x(mean), y, color)
        label(svg, 828, y + 6, signed(mean, 0), anchor="end", weight=700, color=color)
    label(svg, 32, 329, "95% paired intervals · 512 documents per panel")
    label(svg, 828, 329, "Positive favors continuous blocks", anchor="end")
    return svg


def writes_figure(rows):
    svg = canvas("writes", "V6 fusion and KV refresh",
                 "Final validation loss differences from V6 at the same seed, shown for five and ten KV writes.")
    label(svg, 32, 67, "D160 · Step 1024 · 130,816 validation targets per seed")
    values = [value for _, latest, full in rows for value in (latest, full)]
    for center, heading, detail in ((295, "Same number of writes", "Latest − V6 · 5 vs 5"),
                                    (671, "Different number of writes", "Full − V6 · 10 vs 5")):
        label(svg, center, 99, heading, anchor="middle", weight=700)
        label(svg, center, 125, detail, anchor="middle")
    left = axis(svg, values, 145, 445, 138, 259, 0.0001)
    right = axis(svg, values, 521, 821, 138, 259, 0.0001)
    for index, (seed, latest, full) in enumerate(rows):
        y = 156 + 41 * index
        label(svg, 32, y + 6, str(seed), weight=700)
        for contrast, value, x, color in (("Latest minus V6", latest, left, BLUE),
                                          ("Full minus V6", full, right, TEAL)):
            mark = add(svg, "g")
            add(mark, "title").text = f"Seed {seed} · {contrast} · {signed(value, 6)} nats per token"
            line(mark, x(0), y, x(value), y, color, 2)
            point(mark, x(value), y, color)
    label(svg, 32, 314, "V6 fuses values · Latest and Full do not")
    label(svg, 828, 314, "Positive favors V6", anchor="end")
    label(svg, 479, 338, "Difference (nats per token)", anchor="middle")
    return svg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("old", "new", "train", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    panels = read_boundary(args.old, "Original") + read_boundary(args.new, "Replication")
    figures = (("flip.svg", flip_figure(panels)), ("writes.svg", writes_figure(read_training(args.train))))
    for name, svg in figures:
        with (args.out / name).open("x", encoding="utf-8") as stream:
            stream.write(tostring(svg, encoding="unicode") + "\n")


if __name__ == "__main__":
    main()
