"""Render the nine-term evidence with paired document confidence intervals."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from cluster_config import RUN, FIGURES

labels = ("Common", "Clusters", "Residue")
raw_path = RUN / "attention/qk_factorial_raw.npz"
with np.load(raw_path) as data:
    raw = {key: data[key].astype(np.float64) for key in data.files}
native = raw["native_energy"]
weights = np.random.default_rng(120431).poisson(1, (600,len(native))).astype(np.float64)
rows = []


def estimate(kind, term, numer, denom=native, transform=lambda x:x):
    value = float(transform(numer.sum()/denom.sum()))
    lo, hi = np.quantile(transform((weights @ numer) / (weights @ denom)), [.025,.975])
    rows.append(dict(kind=kind, term=term, estimate=value, ci_low=float(lo), ci_high=float(hi)))
    return value


signed, rms = (np.zeros((3,3)) for _ in range(2))
for i,q in enumerate(labels):
    for j,k in enumerate(labels):
        term=f"Q {q} × K {k}"
        signed[i,j]=estimate("signed_share",term,raw["inner"][i,j])
        rms[i,j]=estimate("relative_rms",term,raw["energy"][i,j],transform=np.sqrt)
for axis, side in enumerate(("Q","K")):
    marginals=raw["inner"].sum(axis=1-axis)
    for j,label in enumerate(labels):
        term=f"{side} {label}"
        estimate("signed_share_marginal",term,marginals[j])
        estimate("relative_rms_marginal",term,raw["marginal_energy"][axis,j],transform=np.sqrt)
estimate("signed_share_contrast","K Common minus Q Common",raw["inner"][1:,0].sum(0)-raw["inner"][0,1:].sum(0))
estimate("signed_share_check","Either side Common",raw["inner"][0].sum(0)+raw["inner"][1:,0].sum(0))
for i,condition in enumerate(("Native","Delete Q Common","Delete K Common","Delete both")):
    estimate("correct_source_attention",condition,raw["ablation"][i],raw["rare_count"])
estimate("correct_source_attention_difference","Delete K minus delete Q",raw["ablation"][2]-raw["ablation"][1],raw["rare_count"])
assert abs(signed.sum()-1)<1e-6
assert abs(rows[-5]["estimate"]-.3374720550286227)<1e-5
assert abs(rows[-2]["estimate"]-.14840201416851373)<1e-5

stem=FIGURES/"qk_common_cluster_residue"
with stem.with_suffix(".csv").open("w") as f:
    table=csv.DictWriter(f,fieldnames=list(rows[0]))
    table.writeheader()
    table.writerows(rows)

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titleweight":"bold","text.color":"#152b35"})
fig, axes=plt.subplots(1,2,figsize=(9.6,4.8))
fig.subplots_adjust(left=.10,right=.95,bottom=.19,top=.74,wspace=.47)
for ax, values, title, cmap, norm in [
    (axes[0], signed,"Signed share of native scores","RdBu",TwoSlopeNorm(vmin=-max(.07,-signed.min()),vcenter=0,vmax=max(.05,signed.max()))),
    (axes[1], rms,"RMS relative to native scores","YlGnBu",None),
]:
    im=ax.imshow(values,cmap=cmap,norm=norm,aspect="equal")
    ax.set_xticks(range(3),labels)
    ax.set_yticks(range(3),labels)
    ax.set_xlabel("Key component")
    ax.set_ylabel("Query component")
    ax.set_title(title,pad=12)
    ax.tick_params(length=0)
    for spine in ax.spines.values(): spine.set_visible(False)
    for i in range(3):
        for j in range(3):
            red,green,blue,_=im.cmap(im.norm(values[i,j]))
            color="white" if .2126*red+.7152*green+.0722*blue<.47 else "#142c36"
            ax.text(j,i,f"{values[i,j]:+.1%}" if ax==axes[0] else f"{values[i,j]:.1%}",
                    ha="center",va="center",color=color,weight="bold",fontsize=13)
fig.text(.09,.94,"Where the attention score comes from",fontsize=20,weight="bold")
fig.text(.09,.865,"Qwen3.5-2B · L15 attention · 16,384 held-out DCLM documents",fontsize=10,color="#405966")
fig.text(.09,.065,"Signed shares add to 100%. RMS ratios show magnitude and are not additive.",fontsize=9,color="#405966")
for ext in ("png","pdf"): fig.savefig(stem.with_suffix(f".{ext}"),dpi=300,facecolor="white")
print(json.dumps(dict(documents=len(native),max_replay_error=float(raw["error"].max()),statistics=rows),indent=2))
