"""Compare Q/K/V spectrum interventions and checkpoint geometry at matched steps."""

import argparse
import csv
import json
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import torch

from migrate_checkpoint import sha
from pairwise_geometry import spectrum, overlap
from plot_kv_loop_review import INK, MUTED, header, style, table
from replay_pairwise_checkpoints import FORKS
from score_feature_frequency_bands import confidence
from score_qkv_parameter_spectrum import Evaluation, GROUPS, SPECTRAL_BANDS, make_panel

MATRICES = ("Q", "V", "K")
RANKS = (8, 16, 32, 64, 128, 342)
HEAD_RANK = 32
LOG_MILLI = 1000
COLORS = ("#1d577d", "#207d70", "#b85e32")
SYMBOLS = ("o", "s", "D")
ZERO = "#8292a3"
RANK_LABELS = ("1–342", "343–683", "684–1,024")
STAGES = {r: step for r, _, step, *_ in FORKS}


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def simultaneous_cutoff(n):
    return NormalDist().inv_cdf(1 - .05 / (2 * n))


def paired_interventions(source):
    raw = csv_rows(source / "matched_pass_added_vs_fixed.csv")
    arms = csv_rows(source / "qkv_parameter_band_nll.csv")
    keyed = {(int(x["stage"]), x["arm"], int(x["loop_pass"]), x["matrix"], x["band"], x["group"]): x
             for x in arms}
    records = []
    cutoff = simultaneous_cutoff(sum(x["group"] in GROUPS for x in raw))
    for x in raw:
        step, stage, iteration = (int(x[k]) for k in ("end_step", "stage", "loop_pass"))
        matrix, band, group = (x[k] for k in ("matrix", "band", "group"))
        assert step == STAGES[stage] and 1 <= iteration <= stage
        value = float(x["added_minus_fixed"])
        se = (float(x["added_minus_fixed_hi"]) - float(x["added_minus_fixed_lo"])) / (2 * 1.96)
        terms = {}
        if group in GROUPS:
            for arm in ("fixed", "added"):
                key = (stage, arm, iteration, matrix, band, group)
                y = keyed[key]
                assert int(y["end_step"]) == step and int(y["loops"]) == stage + (arm == "added")
                for metric in ("adjusted_excess", "adjusted_penalty", "penalty", "native_nll"):
                    terms[f"{arm}_{metric}"] = float(y[metric])
            np.testing.assert_allclose(terms["added_adjusted_excess"] - terms["fixed_adjusted_excess"], value, atol=1e-12)
        records.append(dict(stage=stage, step=step, fixed_loops=stage, added_loops=stage+1,
                            loop_pass=iteration, matrix=matrix, band=band, group=group,
                            effect=value, se=se, ci95_low=float(x["added_minus_fixed_lo"]),
                            ci95_high=float(x["added_minus_fixed_hi"]),
                            simultaneous95_low=value-cutoff*se, simultaneous95_high=value+cutoff*se,
                            target_centered_no_random=float(x["spectral_added_minus_fixed"]), **terms))
    assert len(records) == 216
    return records


def cross_fork_trends(run, source, paired):
    labels = run / "artifacts/pairwise_review_20261207/teacher_frequency_annotations.npz"
    with np.load(labels, allow_pickle=False) as archive:
        indices, positions = make_panel(archive["aligned"])
    evaluation = Evaluation(run, indices, positions)
    first_pass = {(x["stage"], x["matrix"], x["band"]): x for x in paired
                  if x["loop_pass"] == 1 and x["group"] == "low_minus_high"}
    points, shifts, influence = [], [], {}
    cutoff = simultaneous_cutoff(len(first_pass))
    for stage, _, step, *_ in FORKS:
        arms = {}
        for arm, loops in (("fixed", stage), ("added", stage+1)):
            tag = f"{step}_r{loops}_{arm}"
            receipt = json.loads((source / f"{tag}.json").read_text())
            conditions = receipt["conditions"][:18]
            with np.load(source / f"{tag}.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["sequence_indices"], indices)
                np.testing.assert_array_equal(archive["sequence_positions"], positions)
                losses = archive["loss"][:19]
            penalties, parts = evaluation.estimate(losses[1:]-losses[:1], center=True)
            arms[arm] = {}
            for i, (iteration, matrix, band, mode) in enumerate(conditions[::2]):
                assert iteration == 1 and mode == "spectral"
                assert conditions[2*i+1] == [iteration, matrix, band, "random"]
                effect = penalties[2*i] - penalties[2*i+1]
                per_sequence = parts[2*i] - parts[2*i+1]
                arms[arm][matrix, band] = (effect[2]-effect[0], per_sequence[:, 2]-per_sequence[:, 0])
        for matrix in MATRICES:
            for band in SPECTRAL_BANDS:
                a, ai = arms["added"][matrix, band]
                b, bi = arms["fixed"][matrix, band]
                value, terms = float(a-b), ai-bi
                se = float(confidence(terms))
                reference = first_pass[stage, matrix, band]
                np.testing.assert_allclose((value, se), (reference["effect"], reference["se"]), atol=1e-12)
                row = dict(stage=stage, step=step, matrix=matrix, band=band, fixed_low_minus_high=float(b),
                           added_low_minus_high=float(a), effect=value, se=se,
                           simultaneous95_low=value-cutoff*se, simultaneous95_high=value+cutoff*se)
                points.append(row)
                influence[stage, matrix, band] = (row, terms)
    shift_cutoff = simultaneous_cutoff(len(MATRICES)*len(SPECTRAL_BANDS)*(len(FORKS)-1))
    for stage in (2, 3):
        for matrix in MATRICES:
            for band in SPECTRAL_BANDS:
                a, ai = influence[stage, matrix, band]
                b, bi = influence[stage-1, matrix, band]
                value, se = a["effect"]-b["effect"], float(confidence(ai-bi))
                shifts.append(dict(from_step=b["step"], to_step=a["step"], matrix=matrix, band=band,
                                   shift=value, se=se, simultaneous95_low=value-shift_cutoff*se,
                                   simultaneous95_high=value+shift_cutoff*se))
    return points, shifts


def load_geometry(run, step, loops, relative_path):
    replay = run / "artifacts/pairwise_review_20261207/replay" / f"{step}_r{loops}_eval{loops}"
    model_path = run / relative_path
    expected = json.loads((replay / "receipt.json").read_text())["checkpoint_sha256"]
    assert sha(model_path) == expected
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False, mmap=True)
    assert (checkpoint["state"]["step"], checkpoint["state"]["loops"]) == (step, loops)
    weights = {letter: checkpoint["model"][f"layer.w_{letter.lower()}.weight"].numpy().astype(np.float64)
               for letter in (*MATRICES, "O")}
    svds = {key: np.linalg.svd(weights[key], full_matrices=False) for key in MATRICES}
    return weights, svds, expected


def paired_geometry(run, source):
    original = {(int(x["fixed_depth"]), x["matrix"][1:], x["subspace"]): x for x in
                csv_rows(run / "artifacts/pairwise_review_20261207/parameter_anisotropy_pairs.csv")}
    overlaps, ranks, maps, hashes = [], [], [], []
    for stage, start, step, fixed_path, added_path in FORKS:
        fixed, sv_fixed, fixed_sha = load_geometry(run, step, stage, f"{fixed_path}/final.pt")
        added, sv_added, added_sha = load_geometry(run, step, stage+1, added_path)
        hashes.append(dict(stage=stage, step=step, fixed_sha256=fixed_sha, added_sha256=added_sha))
        pair = dict(stage=stage, fork_step=start, step=step, fixed_loops=stage, added_loops=stage+1)
        for matrix in MATRICES:
            uf, sf, vf = sv_fixed[matrix]
            ua, sa, va = sv_added[matrix]
            f, a = (spectrum(s ** 2) for s in (sf, sa))
            u, v = (overlap(k, j, HEAD_RANK) for k, j in ((uf.T, ua.T), (vf, va)))
            legacy = original[stage, matrix, "input"]
            np.testing.assert_allclose([f["effective_rank"], a["effective_rank"], v, u],
                                       [float(legacy[k]) for k in ("effective_rank_fixed", "effective_rank_added",
                                                                  "between_arms")] +
                                       [float(original[stage, matrix, "output"]["between_arms"])],
                                       atol=2e-4, rtol=1e-6)
            for head in RANKS:
                overlaps.append(dict(**pair, matrix=matrix, rank=head, random_expectation=head/len(sf),
                                     input_overlap=overlap(vf, va, head),
                                     output_overlap=overlap(uf.T, ua.T, head)))
            for arm, loops, sing in (("fixed", stage, sf), ("added", stage+1, sa)):
                with np.load(source / f"{step}_r{loops}_{arm}.npz", allow_pickle=False) as archive:
                    np.testing.assert_allclose(sing, archive[f"s_{matrix}"], rtol=1e-6, atol=1e-8)
            ranks.append(dict(**pair, matrix=matrix, fixed_effective_rank=f["effective_rank"],
                              added_effective_rank=a["effective_rank"],
                              effective_rank_change=a["effective_rank"]-f["effective_rank"],
                              fixed_top32_energy=f["top32"], added_top32_energy=a["top32"],
                              fixed_head32_gap=(sf[31]-sf[32])/sf[31], added_head32_gap=(sa[31]-sa[32])/sa[31]))
        for name, f, a in (("QK", fixed["Q"].T @ fixed["K"], added["Q"].T @ added["K"]),
                           ("OV", fixed["O"] @ fixed["V"], added["O"] @ added["V"])):
            maps.append(dict(**pair, operator=name, frobenius_cosine=float(np.vdot(f, a)/(np.linalg.norm(f)*np.linalg.norm(a)))))
        print(f"{step}: paired parameter SVDs verified", flush=True)
    return overlaps, ranks, maps, hashes


def save(fig, output, name):
    for ext in ("pdf", "png"):
        fig.savefig(output/f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def interval_mark(ax, x, y, lower, upper, color, marker):
    ax.errorbar(x, y, yerr=[[y-lower], [upper-y]], fmt="none", ecolor=color,
                elinewidth=.85, capsize=2.2, alpha=.72, zorder=2)
    ax.plot(x, y, marker=marker, mec=color, mfc=color if lower > 0 or upper < 0 else "white",
            mew=1.05, color=color, ms=5, lw=0, zorder=3)


def endpoint_labels():
    return [f"{end//1000}k\nR{r} → R{r+1}" for r, _, end, *_ in FORKS]


def plot_matrix(matrix, rows, output):
    indexed = {(x["stage"], x["loop_pass"], x["matrix"], x["band"], x["group"]): x for x in rows}
    fig, axes = plt.subplots(3, 3, figsize=(11.7, 8.0))
    fig.subplots_adjust(left=.106, right=.976, bottom=.143, top=.805, hspace=.49, wspace=.20)
    header(fig, f"{matrix} spectrum · change in prediction sensitivity",
           "Added-loop arm minus fixed-loop arm, at the same training step and pass")
    fig.legend(handles=[Line2D([0], [0], color=c, marker=m, label=f"Pass {i+1}", ms=4.8, lw=1.1)
                        for i, (c,m) in enumerate(zip(COLORS,SYMBOLS))],
               loc="upper left", bbox_to_anchor=(.011,.88), frameon=False, ncol=3, fontsize=9.5)
    for i, (band, ranks) in enumerate(zip(SPECTRAL_BANDS, RANK_LABELS)):
        extent = max(abs(row[k])*LOG_MILLI for row in rows if row["band"]==band
                     for k in ("simultaneous95_low","simultaneous95_high"))
        for j, (stage, _, step, *_) in enumerate(FORKS):
            ax = axes[i,j]
            style(ax)
            ax.axhline(0, color=ZERO, linewidth=.75, zorder=1)
            ax.set_ylim(-1.07*extent, 1.07*extent)
            ax.set_xlim(-.38, 2.38)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            if i == 0:
                ax.set_title(f"{step//1000}k   R{stage} → R{stage+1}", fontsize=11.2, weight="bold", color=INK)
            if j == 0:
                ax.set_ylabel(f"{band.capitalize()} · {ranks}\n(10⁻³ nats/token)", fontsize=9.2)
            else:
                ax.tick_params(labelleft=False)
            ax.set_xticks(range(3), [g.capitalize() for g in GROUPS])
            if i < 2:
                ax.tick_params(labelbottom=False)
            for pass_id in range(1, stage+1):
                c, m = COLORS[pass_id-1], SYMBOLS[pass_id-1]
                points = [indexed[stage, pass_id, matrix, band, group] for group in GROUPS]
                xx = np.arange(3) + .11*(pass_id-(stage+1)/2)
                ax.plot(xx, [x["effect"]*LOG_MILLI for x in points], color=c, alpha=.60, lw=1)
                for x, point in zip(xx, points):
                    interval_mark(ax, x, *[point[k]*LOG_MILLI for k in
                                           ("effect","simultaneous95_low","simultaneous95_high")], c, m)
    fig.text(.5, .081, "Teacher SAE feature activation frequency", ha="center", fontsize=10, color=INK)
    fig.text(.018, .037, "Positive = stronger dependence after adding a loop. Same-target and equal-amplitude random corrections.",
             fontsize=8.6, color=MUTED)
    fig.text(.018, .014, "Bars are 95% simultaneous intervals across 162 effects. Filled markers exclude zero.",
             fontsize=8.6, color=MUTED)
    save(fig, output, f"{matrix.lower()}_same_step")


def plot_trend(rows, output):
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.55), sharey=True)
    fig.subplots_adjust(left=.10, right=.976, top=.715, bottom=.265, wspace=.23)
    header(fig, "First-pass low-frequency dependence across forks",
           "Low minus high feature-frequency contrast in the paired NLL sensitivity change")
    fig.legend(handles=[Line2D([0],[0], color=c, marker=m, label=b.capitalize(), ms=5,lw=1.1)
                        for b,c,m in zip(SPECTRAL_BANDS,COLORS,SYMBOLS)],
               loc="upper left", bbox_to_anchor=(.012,.82), ncol=3, frameon=False, fontsize=9.5)
    extent = max(abs(row[k])*LOG_MILLI for row in rows
                 for k in ("simultaneous95_low","simultaneous95_high"))
    for ax,matrix in zip(axes,MATRICES):
        style(ax)
        ax.set_yscale("symlog", linthresh=.7, linscale=.85)
        ax.set_ylim(-extent*1.13, extent*1.13)
        ticks = [-50,-10,-2,0,2,10,50]
        ticks = [t for t in ticks if abs(t) <= extent*1.13]
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_title(matrix, weight="bold", color=INK, fontsize=12)
        ax.axhline(0, color=ZERO, lw=.75)
        ax.set_xticks(range(3), endpoint_labels())
        ax.set_xlim(-.31,2.31)
        for i,band in enumerate(SPECTRAL_BANDS):
            c,m = COLORS[i],SYMBOLS[i]
            selected = [row for row in rows if row["matrix"]==matrix and row["band"]==band]
            xx = np.arange(3)+(i-1)*.068
            ax.plot(xx, [x["effect"]*LOG_MILLI for x in selected], color=c, lw=1.35)
            for x, row in zip(xx,selected):
                interval_mark(ax, x, *[row[k]*LOG_MILLI for k in
                                      ("effect","simultaneous95_low","simultaneous95_high")], c, m)
    axes[0].set_ylabel("Low − high change\n(10⁻³ nats/token)", fontsize=9.5)
    fig.text(.018,.092,"Each point is a same-step comparison at pass 1. Lines connect fork comparisons. The vertical scale is symmetric log.",
             fontsize=8.6,color=MUTED)
    fig.text(.018,.045,"Positive = dependence shifts toward low-frequency contexts after adding a loop. Bars are simultaneous 95% intervals.",
             fontsize=8.6,color=MUTED)
    save(fig,output,"first_pass_across_forks")


def plot_overlap(rows, output):
    fig, axes = plt.subplots(1,3,figsize=(11.7,4.48), sharey=True)
    fig.subplots_adjust(left=.097,right=.974,top=.712,bottom=.234,wspace=.23)
    header(fig,"Weight-spectrum head overlap between training arms",
           "Fixed-loop vs added-loop weights at the same step · top 32 singular directions")
    entries = (("input_overlap","Input · right singular space", COLORS[0], "o", "-"),
               ("output_overlap","Output · left singular space", COLORS[2], "s", "--"))
    fig.legend(handles=[Line2D([0],[0],color=c,ls=ls,marker=m,label=l,lw=1.5,ms=4.8)
                        for _,l,c,m,ls in entries],
               loc="upper left", bbox_to_anchor=(.012,.827), ncol=2, frameon=False, fontsize=9.5)
    for ax,matrix in zip(axes,MATRICES):
        style(ax)
        ax.set_title(matrix, fontsize=12, weight="bold", color=INK)
        ax.set_ylim(0,1.02)
        ax.set_xlim(-.25,2.25)
        ax.set_yticks(np.linspace(0,1,6))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks(range(3), endpoint_labels())
        ax.axhline(HEAD_RANK/1024,color=ZERO,lw=.8,ls=":")
        v = [x for x in rows if x["matrix"]==matrix and x["rank"]==HEAD_RANK]
        for key,_,c,m,ls in entries:
            ax.plot(range(3),[x[key] for x in v],c=c,marker=m,ms=5,ls=ls,lw=1.55)
    axes[0].set_ylabel("Subspace overlap", fontsize=9.5)
    fig.text(.018,.076,"Overlap is the mean squared cosine of the principal angles. Dotted reference is 32/1,024 for independent isotropic subspaces.",
             fontsize=8.6,color=MUTED)
    save(fig,output,"weight_head_overlap")


def plot_rank(rows, output):
    fig,axes = plt.subplots(2,3,figsize=(11.7,5.9),gridspec_kw={"height_ratios":(1.12,1)})
    fig.subplots_adjust(left=.10,right=.97,top=.748,bottom=.185,wspace=.24,hspace=.43)
    header(fig,"Effective rank of Q, V and K weights",
           "Effective rank uses the entropy of normalized squared singular values")
    entries=(("fixed_effective_rank","Fixed loops",COLORS[0],"o","-"),
             ("added_effective_rank","One more loop",COLORS[2],"s","--"))
    fig.legend(handles=[Line2D([0],[0],color=c,marker=m,ls=ls,label=l,lw=1.5,ms=4.8)
                        for _,l,c,m,ls in entries],
               loc="upper left",bbox_to_anchor=(.012,.85),ncol=2,frameon=False,fontsize=9.5)
    raw = [x[k] for x in rows for k,*_ in entries]
    changes = [x["effective_rank_change"] for x in rows]
    bottom, top = min(changes)-9, max(changes)+10
    for j,matrix in enumerate(MATRICES):
        values = [x for x in rows if x["matrix"]==matrix]
        ax,delta = axes[:,j]
        for sub in (ax,delta):
            style(sub)
            sub.set_xlim(-.32,2.32)
        ax.set_ylim(min(raw)-22,max(raw)+24)
        ax.set_title(matrix,fontsize=12,weight="bold",color=INK)
        ax.set_xticks(range(3),[])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        for k,_,c,m,ls in entries:
            ax.plot(range(3),[x[k] for x in values],color=c,marker=m,ls=ls,ms=4.8,lw=1.5)
        delta.set_ylim(bottom,top)
        delta.axhline(0,color=ZERO,lw=.75)
        delta.yaxis.set_major_locator(MaxNLocator(4))
        delta.set_xticks(range(3),endpoint_labels())
        for i,row in enumerate(values):
            v=row["effective_rank_change"]
            delta.bar(i,v,width=.38,color=COLORS[1] if v>0 else COLORS[2],alpha=.85,zorder=2)
            delta.annotate(f"{v:+.1f}",(i,v),xytext=(0,2.5 if v>0 else -2.5),textcoords="offset points",
                           fontsize=8,ha="center",va="bottom" if v>0 else "top",color=INK)
        if j:
            ax.tick_params(labelleft=False)
            delta.tick_params(labelleft=False)
    axes[0,0].set_ylabel("Effective rank",fontsize=9.5)
    axes[1,0].set_ylabel("Added − fixed",fontsize=9.5)
    fig.text(.018,.042,"Upper plots show the two endpoints. Lower bars show their same-step difference. Matrix width is 1,024.",
             fontsize=8.6,color=MUTED)
    save(fig,output,"weight_effective_rank")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.titlepad":8})
    all_pairs=paired_interventions(args.source)
    frequency=[row for row in all_pairs if row["group"] in GROUPS]
    trend, trends_delta=cross_fork_trends(args.run,args.source,all_pairs)
    overlaps,ranks,maps,hashes=paired_geometry(args.run,args.source)
    for filename,rows in (
        ("same_step_feature_effects",frequency),
        ("first_pass_across_forks",trend),
        ("first_pass_cross_fork_differences",trends_delta),
        ("weight_head_overlap",overlaps),
        ("weight_effective_rank",ranks),
        ("composed_operator_alignment",maps),
    ):
        table(args.output/f"{filename}.csv",rows)
    (args.output/"geometry_receipts.json").write_text(json.dumps(hashes,indent=2)+"\n")
    for m in MATRICES:
        plot_matrix(m,frequency,args.output)
    plot_trend(trend,args.output)
    plot_overlap(overlaps,args.output)
    plot_rank(ranks,args.output)


if __name__=="__main__":
    main()
