"""One-axis comparison of the paired public template diagnostic."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(root, out):
    out.mkdir(parents=True, exist_ok=True)
    datasets = [
        ("Frozen Qwen representation", "public_template_cross.json", "#ad3153", "o", .07),
        ("Orthogonal features", "public_template_cross_orthogonal.json", "#21678d", "s", -.07),
    ]
    labels = [(q,r) for r in ("train","dev") for q in ("train","dev")]
    plt.rcParams.update({"font.family":"DejaVu Sans", "axes.spines.top":False, "axes.spines.right":False,
                         "svg.fonttype":"none", "pdf.fonttype":42})
    fig, ax = plt.subplots(figsize=(7.15, 3.48), layout="constrained")
    for name, filename, color, symbol, shift in datasets:
        raw = json.loads((root/filename).read_text())
        assert raw["paired_examples"] == 4096
        values = {(r["query_templates"],r["record_templates"]):100*r["public"]["top1"] for r in raw["results"]}
        y = [values[k] for k in labels]
        x = np.arange(len(labels)) + shift
        ax.scatter(x, y, label=name, color=color, marker=symbol, s=39, zorder=3)
        if symbol == "o":
            for xp, yp in zip(x,y):
                ax.annotate(f"{yp:.1f}%", (xp,yp), xytext=(0,7), textcoords="offset points",
                            fontsize=9, color=color, ha="center")
    ax.axhline(99, color="#657276", ls=(0,(3,2)), lw=.9, label="99% public gate")
    ax.set(ylim=(0,108), ylabel="Public evidence Top-1 (%)", xlim=(-.36,3.37),
           xticks=np.arange(4), xticklabels=[f"{q.title()} query\n{r.title()} record" for q,r in labels],
           yticks=[0,25,50,75,100])
    ax.grid(axis="y", color="#e1e6ea", lw=.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0,1.012), ncols=3, fontsize=8.5)
    for suffix in ("svg","pdf","png"):
        fig.savefig(out/f"public_template_cross.{suffix}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    draw(args.run, args.figures)
