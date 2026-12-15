"""Plot expert loads, held-out role readout, and frozen attention perturbations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAYERS=("2","3","4","5")


def heatmap(ax,values,title,palette):
    ax.imshow(values,aspect="auto",vmin=0,vmax=50,cmap=palette)
    ax.set_title(title,loc="left")
    ax.set(xticks=range(4),xticklabels=[f"E{i}" for i in range(4)],
           yticks=range(4),yticklabels=[f"L{i}" for i in LAYERS])
    for (i,j),v in np.ndenumerate(values):
        ax.text(j,i,f"{v:.1f}%",ha="center",va="center",color="white" if v>34 else "#202733")
    ax.set_xticks(np.arange(-.5,4,1),minor=True)
    ax.set_yticks(np.arange(-.5,4,1),minor=True)
    ax.grid(which="minor",color="white",linewidth=1.2)
    ax.tick_params(which="both",length=0)


def plot(directory,path):
    docs={n:json.loads((directory/f"{n}.json").read_text()) for n in ("features","roles","attention_bias")}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titleweight":"bold",
                         "axes.titlesize":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(12.3,7.7),layout="constrained")
    fig.suptitle("5B checkpoint | SAE routing and the two attention maps",x=.015,ha="left",fontsize=16,fontweight="bold")
    rows=docs["features"]["expert_rows"]
    heatmap(axes[0,0],np.array([v["percent"] for v in rows]).reshape(4,4),"a   Expert load across all tokens","Blues")
    heatmap(axes[0,1],np.array([v["tail_percent"] for v in rows]).reshape(4,4),"b   Share of reference-SAE tail activations","Oranges")
    which=np.arange(4)
    ax=axes[1,0]
    ax.set_title("c   Four-way role readout, held-out wording",loc="left")
    for j,(k,label,color) in enumerate(zip(("q_residual","sae","expert"),("Residual Q","SAE feature vector","Expert ID"),
        ("#28547c","#db873e","#745a9d"))):
        y=np.array([docs["roles"]["layers"][l]["role_classification"][k]["mean"] for l in LAYERS])*100
        ax.bar(which+(.24*(j-1)),y,width=.22,label=label,color=color)
    ax.axhline(25,ls="--",lw=1,color="#515865")
    ax.text(3.49,25.8,"25% chance",ha="right",fontsize=8.5)
    ax.set(xticks=which,xticklabels=[f"L{i}" for i in LAYERS],ylim=(0,69),ylabel="Accuracy (%)")
    ax.legend(loc="upper right",frameon=False,fontsize=8.6,ncol=2,columnspacing=.8)
    ax=axes[1,1]
    ax.set_title("d   Lowest-frequency loss after a frozen intervention",loc="left")
    for offset,arm,label,color in ((-.12,"shuffle_mean","Shuffle expert assignments","#28547c"),
        (.12,"joint_entropy","One Softmax, entropy matched","#db873e")):
        chosen=[next(r for r in docs["attention_bias"]["rows"]
            if r["layer"]==int(l) and r["scope"]=="SAE_D01" and r["arm"]==arm) for l in LAYERS]
        point=np.array([v["delta"] for v in chosen])*1000
        interval=np.array([[v["ci_low"],v["ci_high"]] for v in chosen]).T*1000
        ax.errorbar(which+offset,point,yerr=[point-interval[0],interval[1]-point],
                     fmt="o",ms=5,capsize=3,color=color,label=label)
    ax.axhline(0,ls="--",lw=1,color="#515865")
    ax.set(xticks=which,xticklabels=[f"L{i}" for i in LAYERS],ylabel="Change in NLL (×10⁻³ nat)")
    ax.legend(loc="best",frameon=False,fontsize=8.6)
    ax.grid(axis="y",alpha=.18)
    fig.savefig(path,dpi=300,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    plot(args.directory,args.out)
