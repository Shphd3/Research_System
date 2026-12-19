"""Validate the d64 training panel and export paired evaluation results."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean
from xml.etree.ElementTree import Element, SubElement, tostring


ARMS = ("v6", "ends", "latest")
SEEDS = (1213, 1214, 1215)
PAIRS = (("ends", "v6"), ("latest", "v6"), ("latest", "ends"))
STEPS = 128
EVAL_STEPS = tuple(range(0, STEPS + 1, 32))
TOKENS_PER_STEP = 16 * 511
EVAL_TARGETS = 128 * 511
WIDTH, HEIGHT = 940, 478
INK, GRID, ZERO = "#213248", "#e1e7ef", "#7b899b"
STYLES = {
    "v6": ("V6", "#3657b5", "circle", None),
    "ends": ("Ends", "#00796f", "square", "9 5"),
    "latest": ("Latest", "#99542b", "diamond", "3 4"),
}


def read_run(directory, arm, seed):
    info = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    config = info["config"]
    expected = {"arm": arm, "seed": seed, "steps": STEPS, "batch": 16,
                "targets_per_row": 511, "eval_every": 32, "eval_rows": 128}
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"{directory}: expected config {key}={value}, got {config[key]}")

    with (directory / "metrics.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    schedule = [("eval", 0)]
    for step in range(1, STEPS + 1):
        schedule.append(("train", step))
        if step in EVAL_STEPS:
            schedule.append(("eval", step))
    if [(row["event"], row["step"]) for row in records] != schedule:
        raise ValueError(f"{directory}: incomplete or misordered training and evaluation schedule")

    evaluation = {}
    for row in records:
        step, event = row["step"], row["event"]
        count_key, count = (("effective_tokens", TOKENS_PER_STEP) if event == "train"
                            else ("eval_targets", EVAL_TARGETS))
        if row[count_key] != count or row["tokens_seen"] != step * TOKENS_PER_STEP:
            raise ValueError(f"{directory}: unexpected target count for {event} at step {step}")
        if not math.isfinite(row["loss"]):
            raise ValueError(f"{directory}: non-finite {event} loss at step {step}")
        if event == "eval":
            evaluation[step] = row
    return evaluation, config, info["initial"]["model_sha256"]


def load_panel(root):
    panel = {}
    common_config = None
    for seed in SEEDS:
        same_seed_configs, hashes = [], set()
        for arm in ARMS:
            directory = root / "train" / f"{arm}_{seed}"
            evaluations, config, digest = read_run(directory, arm, seed)
            panel[arm, seed] = evaluations
            same_seed_configs.append({key: value for key, value in config.items() if key != "arm"})
            hashes.add(digest)
        if len(hashes) != 1:
            raise ValueError(f"Seed {seed}: initial model_sha256 differs across arms")
        first, *others = same_seed_configs
        if any(config != first for config in others):
            raise ValueError(f"Seed {seed}: training configurations differ across arms")
        seed_free = {key: value for key, value in first.items() if key != "seed"}
        if common_config is None:
            common_config = seed_free
        elif seed_free != common_config:
            raise ValueError(f"Seed {seed}: training configuration differs across seeds")
    return panel


def result_rows(panel):
    evaluations, contrasts = [], []
    for step in EVAL_STEPS:
        native = panel["v6", SEEDS[0]][step]
        coordinates = {"step": step, "tokens_seen": native["tokens_seen"], "eval_targets": native["eval_targets"]}
        for arm in ARMS:
            losses = [panel[arm, seed][step]["loss"] for seed in SEEDS]
            for seed, loss in zip((*SEEDS, "all"), (*losses, fmean(losses)), strict=True):
                evaluations.append({"arm": arm, "seed": seed, **coordinates, "nll": loss})
        for arm, reference in PAIRS:
            deltas = [panel[arm, seed][step]["loss"] - panel[reference, seed][step]["loss"] for seed in SEEDS]
            for seed, delta in zip((*SEEDS, "all"), (*deltas, fmean(deltas)), strict=True):
                contrasts.append({"arm": arm, "reference": reference, "seed": seed, **coordinates, "delta_nll": delta})
    return evaluations, contrasts


def node(parent, tag, **attrs):
    return SubElement(parent, tag, {key.replace("_", "-"): str(value) for key, value in attrs.items()
                                    if value is not None})


def text(parent, x, y, label, *, anchor="start", size=18, weight=400):
    node(parent, "text", x=x, y=y, text_anchor=anchor, font_size=size, font_weight=weight).text = label


def line(parent, x1, y1, x2, y2, color, width=1, dash=None):
    node(parent, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width, stroke_dasharray=dash)


def mark(parent, x, y, color, shape):
    if shape == "circle":
        node(parent, "circle", cx=x, cy=y, r=5, fill=color)
    elif shape == "square":
        node(parent, "rect", x=x - 5, y=y - 5, width=10, height=10, fill=color)
    else:
        points = f"{x},{y-6} {x+6},{y} {x},{y+6} {x-6},{y}"
        node(parent, "polygon", points=points, fill=color)


def format_number(value, decimals):
    return f"{value:.{decimals}f}".replace("-", "−")


def axis_ticks(values, include_zero):
    low, high = min(values), max(values)
    if include_zero:
        low, high = min(0, low), max(0, high)
    if high == low:
        low, high = low - 0.5, high + 0.5
    pad = (high - low) * 0.06
    low, high = low - pad, high + pad
    rough = (high - low) / 4
    power = math.floor(math.log10(rough))
    unit = 10 ** power
    increment = next(factor * unit for factor in (1, 2, 2.5, 5, 10) if factor * unit >= rough)
    ticks = [i * increment for i in range(math.floor(low / increment), math.ceil(high / increment) + 1)]
    decimals = max(0, -power)
    if not math.isclose(round(increment, decimals), increment, rel_tol=1e-8, abs_tol=0):
        decimals += 1
    return ticks, decimals


def draw_panel(parent, left, right, tokens, series, include_zero):
    top, bottom = 164, 385
    ticks, decimals = axis_ticks([value for _, values in series for value in values], include_zero)
    low, high = ticks[0], ticks[-1]

    def y(value):
        return bottom - (value - low) * (bottom - top) / (high - low)

    xs = [left + 8 + (token - tokens[0]) * (right - left - 16) / (tokens[-1] - tokens[0]) for token in tokens]
    for tick in ticks:
        py = y(tick)
        line(parent, left, py, right, py, ZERO if tick == 0 else GRID, 1.8 if tick == 0 else 1)
        text(parent, left - 12, py + 6, format_number(tick, decimals), anchor="end")
    line(parent, left, bottom, right, bottom, ZERO)
    for x, token in zip(xs, tokens, strict=True):
        text(parent, x, 416, format_number(token / 1_000_000, 3), anchor="middle")
    text(parent, (left + right) / 2, 454, "Training targets (millions)", anchor="middle")

    for arm, values in series:
        _, color, shape, dash = STYLES[arm]
        group = node(parent, "g", aria_label=STYLES[arm][0])
        points = [(x, y(value)) for x, value in zip(xs, values, strict=True)]
        node(group, "polyline", points=" ".join(f"{x:.3f},{py:.3f}" for x, py in points),
             fill="none", stroke=color, stroke_width=2.7, stroke_dasharray=dash)
        for x, py in points:
            mark(group, x, py, color, shape)


def validation_svg(evaluations, contrasts):
    svg = Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 {WIDTH} {HEIGHT}",
                  width=str(WIDTH), height=str(HEIGHT), role="img",
                  attrib={"aria-labelledby": "micro-title micro-desc", "font-family": "Arial, sans-serif", "fill": INK})
    node(svg, "title", id="micro-title").text = "Validation loss at matched training targets"
    node(svg, "desc", id="micro-desc").text = (
        "Left panel shows mean loss for three seeds. Right panel shows paired Ends minus V6 and Latest minus V6. "
        "Positive values mean higher loss than V6.")
    node(svg, "rect", width=WIDTH, height=HEIGHT, fill="#ffffff")
    text(svg, 36, 48, "Validation loss at matched training targets", size=30, weight=700)
    for arm, x in zip(ARMS, (279, 445, 611), strict=True):
        label, color, shape, dash = STYLES[arm]
        line(svg, x, 85, x + 30, 85, color, 2.7, dash)
        mark(svg, x + 15, 85, color, shape)
        text(svg, x + 41, 91, label)

    pooled = [row for row in evaluations if row["seed"] == "all"]
    differences = [row for row in contrasts if row["seed"] == "all" and row["reference"] == "v6"]
    tokens = [row["tokens_seen"] for row in pooled if row["arm"] == "v6"]
    absolute = [(arm, [row["nll"] for row in pooled if row["arm"] == arm]) for arm in ARMS]
    relative = [(arm, [row["delta_nll"] for row in differences if row["arm"] == arm]) for arm in ARMS[1:]]
    text(svg, 36, 135, "Validation NLL (nats per token)", weight=700)
    text(svg, 500, 135, "NLL minus V6 (nats per token)", weight=700)
    draw_panel(node(svg, "g", id="micro-absolute"), 98, 435, tokens, absolute, False)
    draw_panel(node(svg, "g", id="micro-relative"), 585, 897, tokens, relative, True)
    return tostring(svg, encoding="unicode") + "\n"


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluations, contrasts = result_rows(load_panel(args.root))
    svg = validation_svg(evaluations, contrasts)
    args.out.mkdir()
    write_csv(args.out / "eval.csv", evaluations)
    write_csv(args.out / "paired.csv", contrasts)
    with (args.out / "validation.svg").open("x", encoding="utf-8") as stream:
        stream.write(svg)


if __name__ == "__main__":
    main()
