"""Plot the verified frozen EVAL from the Cosine22 comparison."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

ARTIFACTS = Path("/data/250010109/MoE_Router/experiments/1130_cosine22_distill/cosine22_review")
COS = "Cosine22+KD"
COLORS = {
    COS: "#007A60",
    "A0": "#456985",
    "HD4-Oracle": "#BC4829",
    "Narrow896": "#7651AB",
    "SD-MoE B": "#A36A00",
    "HD4-T": "#566978",
    "ShuffledLeaf": "#AF3A7B",
}
MARKERS = ("o", "s", "^", "D", "v", "P", "X")
X = [.5, 1, 3]


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def trace(axis, rows, color, marker, label, relative=False):
    key = "reference_tokens" if relative else "tokens"
    rows = sorted(rows, key=lambda r: int(r[key]))
    tokens = [int(row[key])/1e9 for row in rows]
    sign = -1 if relative else 1
    values = [sign*float(row["point"]) for row in rows]
    low, high = ("ci_hi", "ci_lo") if relative else ("ci_lo", "ci_hi")
    errors = ([v-sign*float(r[low]) for v,r in zip(values,rows)],
              [sign*float(r[high])-v for v,r in zip(values,rows)])
    axis.errorbar(tokens, values, yerr=errors, color=color, marker=marker,
                  label=label, linewidth=2.6 if label==COS else 1.15,
                  markersize=5, capsize=2, alpha=1 if label==COS else .88,
                  zorder=4 if label==COS else 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ARTIFACTS)
    out = p.parse_args().out
    loss = read(out/"eval_frequency_nll.csv")
    pairs = read(out/"cosine22_paired_gaps.csv")
    plt.rcParams.update({"font.size":10, "pdf.fonttype":42, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.labelcolor":"#27394A"})
    fig = plt.figure(figsize=(13.3,6.35))
    grid = fig.add_gridspec(2,3,width_ratios=(1.65,1,1),
                           left=.075,right=.98,top=.81,bottom=.165,wspace=.37,hspace=.49)
    overall = fig.add_subplot(grid[:,0])
    panels = [fig.add_subplot(grid[i,j]) for i in range(2) for j in (1,2)]
    for (model,color),mark in zip(COLORS.items(),MARKERS):
        trace(overall, [r for r in loss if r["stratum"]=="overall" and r["model"]==model],
              color, mark, model)
        if model==COS:
            continue
        for axis, group in zip(panels,("overall","low","middle","high")):
            trace(axis,[r for r in pairs if r["stratum"]==group and r["reference"]==model],
                  color,mark,model,relative=True)

    for axis in (overall,*panels):
        axis.set_xscale("log")
        axis.set_xlim(.46,3.24)
        axis.set_xticks(X,["500M","1B","3B"])
        axis.xaxis.set_minor_locator(NullLocator())
        axis.grid(axis="y",color="#DDE5EC",lw=.7)
        axis.set_axisbelow(True)
    overall.set_title("Overall held-out loss",loc="left",fontweight="bold")
    overall.set_ylabel("Next-token NLL (nat)")
    overall.set_xlabel("Effective training tokens")
    for axis,title in zip(panels,("Overall gap","Low frequency","Mid frequency","High frequency")):
        axis.set_title(title,loc="left",fontweight="bold")
        axis.axhline(0,color=COLORS[COS],lw=1,ls=":")
        axis.set_ylim(-.074,.082)
        axis.set_yticks([-.06,-.03,0,.03,.06])
    for axis in panels[::2]:
        axis.set_ylabel("Reference − COS (nat)")
    for axis in panels[2:]:
        axis.set_xlabel("Effective training tokens")
    handles,labels=overall.get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.51,.9),frameon=False,ncol=7)
    fig.text(.075,.95,"Cosine22+KD and the in-house MoE baselines",
             color="#27394A",fontweight="bold",fontsize=19)
    fig.text(.075,.066,"Frozen DCLM EVAL · Positive gaps favor COS · Error bars show 95% intervals, paired in the gap panels.",fontsize=9)
    fig.text(.075,.038,"Points are plotted at measured token budgets. ShuffledLeaf ended at 500M. Handoff has only a cutover test.",fontsize=9)
    for ext in ("png","pdf"):
        fig.savefig(out/f"cosine22_loss_comparison.{ext}",dpi=300,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
