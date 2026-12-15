"""Publication figures for the 1202 group meeting. Reads archived results, without running models."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parents[3] / "daily_research_reports/1202/meeting_report/long_range_retrieval/figures"
RUNS = Path("/data/250010109/MoE_Router/experiments")
LONG = RUNS / "1130_long_range_reasoning"
R2 = LONG / "round2_causal_circuit"
R3 = LONG / "round3_nonlexical_mlp_trace"
E02 = RUNS / "1202_twohop_sae_routing"
E04 = RUNS / "1203_e04_efficiency/results"
MICRO = E04 / "micro_pilot/analysis"
WIDTH = 180/25.4                 # Double-column width, in inches.
INK, GRAY, RULE = "#1f3037", "#55666e", "#ced8da"
TEAL, BLUE, WARM = "#006a70", "#376c9d", "#aa522d"
ORACLE, SHARED, GATE = "oracle", "shared", "gate"
ARMS = [ORACLE, SHARED, GATE, "random_oracle", "random_gate", "readout"]
ARM_LABELS = ["Oracle Q/O", "Shared Q/O", "Learned Q/O", "Random (oracle)", "Random (learned)", "Oracle readout"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.2,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRAY, "axes.linewidth": .65,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.labelsize": 7.1, "ytick.labelsize": 7.1, "xtick.color": GRAY, "ytick.color": GRAY,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": .65,"ytick.major.width": .65, "xtick.major.pad": 3, "ytick.major.pad": 3,
    "legend.frameon": False,"legend.fontsize": 7.1,"legend.handlelength": 1.3,
    "figure.facecolor": "white", "savefig.facecolor": "white", "svg.fonttype": "none",
    "svg.hashsalt": "research-system-1202", "axes.unicode_minus": True,
})
DIVERGING = LinearSegmentedColormap.from_list("signed", [(0, "#a74323"), (.24,"#e4a885"),(.5,"#f7f8f5"),
                                                          (.76,"#89c0bf"),(1,"#005861")],257)


def panel(fig, x, y, letter, title):
    fig.text(x, y, letter, ha="left", va="center", weight="bold", fontsize=10.2)
    fig.text(x+.027, y, title, ha="left", va="center", weight="semibold", fontsize=9.2)


def export(fig, stem, description):
    OUT.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT/(stem+".png"), dpi=600, metadata={"Title":description})
    fig.savefig(OUT/(stem+".svg"), metadata={"Title":description,"Date":None})
    plt.close(fig)


def interval_x(ax, y, point, lo, hi, color, marker="o", hollow=False):
    ax.errorbar(point, y, xerr=[[point-lo],[hi-point]], fmt=marker, ms=5.4, lw=1.05,
                markerfacecolor="white" if hollow else color, markeredgecolor=color, mew=.9,
                ecolor=color, capsize=2.3, zorder=3)


def head_figure():
    data = json.loads((R3/"gate_qwen06.json").read_text())
    fig=plt.figure(figsize=(WIDTH,4.35))
    inputs=[(R2,"old",36,"a","Lexical overlap allowed",.928,.596),
            (R3,"new",27,"b","Zero lexical overlap",.516,.184)]
    for source, key, n, letter, title, yhead, ybottom in inputs:
        h=pd.read_csv(source/"head_patches.csv")
        h=h[h.model.eq("qwen06") & h.recovery.notna()]
        assert h.id.nunique()==n and h.groupby(["head","layer"]).size().eq(n).all()
        z=h.groupby(["head","layer"]).recovery.mean().unstack()*100
        assert z.shape==(16,28) and z.abs().to_numpy().max()<50
        if key=="new":
            assert {(l,k) for k,l in z.stack().nlargest(8).index} == set(map(tuple,data[key]))
            assert np.isclose(z.loc[6,13],46.1419753)
        ax=fig.add_axes([.087,ybottom,.447,.277])
        im=ax.pcolormesh(np.arange(29)-.5,np.arange(17)-.5,z,shading="flat",
                         cmap=DIVERGING,norm=Normalize(-50,50),antialiased=False)
        ax.set_xlim(-.5,27.5);ax.set_ylim(15.5,-.5)
        for l,k in data[key]:
            ax.add_patch(Rectangle((l-.45,k-.45),.90,.90,edgecolor="#1b2730",facecolor="none",lw=.8))
        for l in (11.5,17.5):
            ax.axvline(l,color=GRAY,ls=(0,(2,2)),lw=.65)
        ax.set_xticks([0,4,8,12,17,21,25,27]);ax.set_yticks([0,3,6,9,12,15]);ax.set_ylabel("Head")
        if key=="new":ax.set_xlabel("Layer",labelpad=2)
        for spine in ax.spines.values():spine.set_visible(False)
        panel(fig,.032,yhead,letter,title)
        fig.text(.534,yhead,f"n = {n} pairs",ha="right",va="center",fontsize=7,color=GRAY)
    cb=fig.colorbar(im,cax=fig.add_axes([.103,.077,.415,.018]),orientation="horizontal",ticks=[-50,-25,0,25,50])
    cb.solids.set_rasterized(False);cb.outline.set_visible(False);cb.ax.tick_params(labelsize=6.9,length=2,pad=2)
    cb.set_label("Single-head recovery (% of full edit effect)",size=7.5,labelpad=1.7)

    panel(fig,.574,.928,"c","Held-out premise transfer")
    fig.text(.602,.864,"Zero-overlap errors · 14 pairs, 12 families",fontsize=7.3,color=GRAY)
    ax=fig.add_axes([.686,.300,.281,.468])
    b=pd.read_csv(R3/"bootstrap_metrics.csv")
    b=b[b.model.eq("qwen06") & b.corpus.eq("proof") & b.group.eq("wrong") & b["head"].isna()].set_index("metric")
    ax.axhline(0,lw=.9,ls=(0,(3,2)),color=GRAY);ax.grid(axis="y",color=RULE,lw=.45)
    for x,tag in enumerate(["old","new"]):
        for j,(suffix,col,mk) in enumerate([("",TEAL,"o"),("rand",WARM,"s")]):
            row=b.loc[tag+suffix]
            assert row.n==14 and row.families==12
            y,lo,hi=100*row[["estimate","ci_low","ci_high"]].astype(float)
            xpos=x+(-.18 if j==0 else .18)
            ax.errorbar(xpos,y,yerr=[[y-lo],[hi-y]],fmt=mk,ms=5.6,color=col,
                        markerfacecolor=col if j==0 else "white",lw=1.05,capsize=2.4,mew=1.0)
            ax.text(xpos,hi+4,f"{y:.1f}".replace("-","−"),ha="center",va="bottom",fontsize=7.3,color=col)
    ax.set_xlim(-.55,1.56);ax.set_ylim(-70,103);ax.set_xticks([0,1],["Earlier\nheads","Reselected\nheads"])
    ax.set_yticks([-50,0,50,100]);ax.set_ylabel("Joint recovery (%)")
    leg=[Line2D([0],[0],marker="o",color=TEAL,ls="none",ms=5),Line2D([0],[0],marker="s",mfc="white",mec=WARM,ls="none",ms=5)]
    ax.legend(leg,["Selected heads","Layer-matched random"],loc="upper left",bbox_to_anchor=(-.18,-.245),
              labelspacing=.55,handletextpad=.3,borderpad=0)
    assert round(100*b.loc["new_vs_random","estimate"],1)==84.2
    export(fig,"Fig1_head_patching","Head-wise transfer of remote premise edits in Qwen3-0.6B")


def task_figure():
    fig=plt.figure(figsize=(WIDTH,5.55))
    panel(fig,.027,.957,"a","Where should the rule enter?")
    panel(fig,.515,.957,"b","Rare exposures to 75% pair accuracy")
    ax=fig.add_axes([.171,.648,.285,.221])
    e2=pd.read_csv(E02/"A/fp32_sensitivity_paired.csv")
    old=e2.query("arm=='oracle_minus_vocab_readout' and frequency=='rare' and measure=='dense_four_batch128'").iloc[0]
    e4=pd.read_csv(E04/"qwen_endpoint_paired.csv")
    new=e4.query("view=='key_edit' and scope=='four' and frequency==1 and distance==0 and arm=='oracle' and minus=='readout'").iloc[0]
    ax.axvline(0,color=GRAY,lw=.8,ls=(0,(3,2)))
    for y,point,lo,hi,c in [(1,old.estimate,old.ci_low,old.ci_high,WARM),(0,new.value,new.lo95,new.hi95,TEAL)]:
        interval_x(ax,y,100*point,100*lo,100*hi,c)
        ax.annotate(f"{point*100:+.2f}".replace("-","−"),(point*100,y),xytext=(0,7),
                    textcoords="offset points",ha="center",color=c,fontsize=7.5)
    ax.set_ylim(-.47,1.58);ax.set_yticks([1,0],["E02 · shared lookup\nQ/V · single item","E04 · rule-specific\nQ/O · paired edits"])
    ax.set_xlim(-81,101);ax.set_xticks([-75,-50,-25,0,25,50,75,100]);ax.tick_params(axis="x",labelsize=6.6)
    ax.set_xlabel("Middle attention − final readout (pp)",fontsize=7.6);ax.spines["left"].set_visible(False);ax.tick_params(axis="y",length=0)
    ax.set_title("Within-task difference",loc="left",size=7.4,color=GRAY,pad=5)

    ax=fig.add_axes([.682,.648,.278,.221]);ax.set_xscale("log",base=2);ax.axvline(1,color=GRAY,ls=(0,(3,2)),lw=.8)
    g=pd.read_csv(E04/"qwen_efficiency_ratios.csv");g=g[g["mode"].eq("behavior")&g.unit.eq("rare_exposures")].set_index(["control","proposed"])
    for y,(ref,cand) in zip([3,2,1,0],[(SHARED,ORACLE),("random_oracle",ORACLE),(SHARED,GATE),("random_gate",GATE)]):
        r=g.loc[(ref,cand)];c=TEAL if cand==ORACLE else BLUE
        interval_x(ax,y,r.point_lower,r.ci_lower,r.ci_upper,c,marker="o" if cand==ORACLE else "s",hollow=cand==GATE)
        ax.annotate(f"{r.point_lower:.2f}",(r.point_lower,y),xytext=(0,5),textcoords="offset points",ha="center",va="bottom",fontsize=7.0,color=c)
    ax.set_xlim(.43,9.3);ax.set_ylim(-.49,3.72);ax.set_yticks([3,2,1,0],["Shared / oracle","Random / oracle","Shared / learned","Random / learned"])
    ax.set_xticks([.5,1,2,4,8],["0.5","1","2","4","8"]);ax.xaxis.set_minor_locator(NullLocator());ax.spines["left"].set_visible(False);ax.tick_params(axis="y",length=0)
    ax.set_xlabel("Control / candidate exposure (×)",fontsize=7.6)
    ax.set_title("Q/O routing · task threshold only",loc="left",size=7.4,color=GRAY,pad=5)

    panel(fig,.027,.507,"c","Deployed router assignments")
    panel(fig,.515,.507,"d","Language retention")
    count=pd.read_csv(E04/"qwen/routing_counts.csv").query("split=='test' and seed==17 and arm=='gate' and distance==0 and step==600")
    mat=count.pivot_table(index="family",columns="leaf",values="count",aggfunc="sum")
    assert mat.sum(axis=1).eq(1024).all() and mat.values.sum()==4096
    ax=fig.add_axes([.139,.119,.295,.287]);z=100*mat.div(mat.sum(axis=1),axis=0)
    ax.pcolormesh(np.arange(5)-.5,np.arange(5)-.5,z,vmin=0,vmax=50,shading="flat",antialiased=False,
                  cmap=LinearSegmentedColormap.from_list("leaves",["#f4f6f3","#b6d8d4",TEAL]))
    ax.set_xlim(-.5,3.5);ax.set_ylim(3.5,-.5)
    for i in range(4):
        for j in range(4):
            a=z.iat[i,j];ax.text(j,i,f"{a:.1f}",ha="center",va="center",color="white" if a>36 else INK,fontsize=8)
    ax.set_xticks(range(4),["0","1","2","3"]);ax.set_yticks(range(4),["F0","F1","F2","F3"])
    ax.set_xticks(np.arange(-.5,4),minor=True);ax.set_yticks(np.arange(-.5,4),minor=True)
    ax.grid(which="minor",color="white",lw=.85);ax.tick_params(which="both",length=0)
    ax.set_ylabel("Retrieval rule");ax.set_xlabel("Selected expert");ax.set_title("Within-rule share (%) · seed 17",loc="left",size=7.4,color=GRAY,pad=6)
    for sp in ax.spines.values():sp.set_visible(False)

    w=pd.read_csv(E04/"qwen/wiki_by_domain.csv")
    w=w[(w.split=="test")&w.arm.isin(ARMS)].groupby(["arm","seed","step"])[["delta_nll_sum","n"]].sum()
    w["delta"]=w.delta_nll_sum/w.n
    assert len(w)==180 and w.n.eq(13824).all() and w.delta.gt(.05).sum()==15
    worst=w.groupby("arm").delta.max()
    b=pd.read_csv(E04/"qwen_wiki_paired.csv").query("minus=='frozen_native'").set_index("arm")
    ax=fig.add_axes([.692,.119,.269,.287]);ax.axvspan(.05,.073,color="#f9eee8");ax.axvline(.05,c=WARM,ls=(0,(3,2)),lw=.9)
    for i,k in enumerate(ARMS):
        row=b.loc[k]
        interval_x(ax,i,row.value,row.lo95,row.hi95,TEAL)
        ax.scatter(worst[k],i,marker="^",facecolors="white",edgecolors=INK,s=21,linewidth=.75,zorder=4)
    ax.set_xlim(.017,.073);ax.set_ylim(5.5,-.65);ax.spines["left"].set_visible(False)
    ax.set_yticks(range(6),ARM_LABELS);ax.tick_params(axis="y",length=0,labelsize=7)
    ax.set_xticks([.02,.03,.04,.05,.06,.07]);ax.tick_params(axis="x",labelsize=6.8)
    ax.set_xlabel("Wikipedia ΔNLL (nat/token)",fontsize=7.6)
    ax.set_title("Budget +0.05 · 13,824 held-out tokens",loc="left",size=7.2,color=GRAY,pad=6)
    handles=[Line2D([0],[0],marker="o",color=TEAL,lw=1,ms=4),Line2D([0],[0],marker="^",mfc="white",mec=INK,ls="none",ms=4.4)]
    fig.legend(handles,["Final mean (95% CI)","Maximum observed"],loc="center",bbox_to_anchor=(.75,.030),
               ncol=2,fontsize=6.9,columnspacing=1,handletextpad=.3)
    export(fig,"Fig2_rule_routing","Expert placement, long-tail sample efficiency, routing and language retention")


def micro_figure():
    fig=plt.figure(figsize=(WIDTH,2.7))
    panel(fig,.029,.928,"a","Retrieval after binding supervision")
    panel(fig,.522,.928,"b","Query-position intervention at L4.H2")
    d=pd.read_csv(MICRO/"gates_across_curricula.csv")
    bind=d.condition.eq("binding course")
    hist=[(int(d.loc[s,"gate"].sum()),int(s.sum())) for s in (~bind,bind)]
    assert hist==[(0,24),(21,21)]
    ax=fig.add_axes([.107,.242,.321,.51])
    v=[100*k/n for k,n in hist];ax.bar([0,1],v,.45,color=[GRAY,TEAL]);ax.plot(0,0,marker="o",color=GRAY,ms=4)
    for i,((k,n),x) in enumerate(zip(hist,v)):ax.text(i,x+5,f"{k}/{n}",ha="center",fontsize=8.4,color=INK)
    ax.set_ylim(-3,118);ax.set_xlim(-.55,1.55);ax.set_yticks([0,25,50,75,100]);ax.set_ylabel("Runs meeting criterion (%)")
    ax.set_xticks([0,1],["Initial\ncurriculum","Binding\ncurriculum"]);ax.tick_params(axis="x",length=0)
    ax.grid(axis="y",lw=.45,color=RULE)
    ax.set_title("Criterion: ≥80% high-frequency retrieval",loc="left",size=7.3,color=GRAY)
    ax=fig.add_axes([.614,.242,.345,.51])
    raw=pd.read_csv(MICRO/"long_distance_reader_by_seed.csv").query("extra_distance==256")
    for seed,mark,color,shift in [(17,"o",BLUE,-.035),(29,"s",WARM,0),(43,"^",TEAL,.035)]:
        z=raw[raw.seed==seed].set_index("query_position_shift").loc[[0,256,-256]]
        assert z.n.eq(128).all()
        ax.plot(np.arange(3)+shift,100*z.key_dual_correct/z.n,c=color,marker=mark,ms=4.1,lw=.9,label=f"Seed {seed}" if seed==17 else str(seed))
    ax.set_xlim(-.27,2.29);ax.set_ylim(0,108);ax.set_yticks([0,25,50,75,100]);ax.set_ylabel("Pair correct (%)")
    ax.set_xticks([0,1,2],["Native\n(0)","Reverse\n(+256)","Compensated\n(−256)"]);ax.grid(axis="y",color=RULE,lw=.45)
    ax.set_title("+256 tokens · same 128 pairs per seed",loc="left",size=7.3,color=GRAY)
    ax.legend(loc="lower right",ncol=3,handlelength=.9,columnspacing=.8,handletextpad=.28,fontsize=6.8)
    export(fig,"FigS1_binding_position","Binding curriculum and a frozen query-position intervention in the 10-layer model")


def zero_overlap_map():
    records = pd.read_csv(R3 / "head_patches.csv")
    cases = records[records.model.eq("qwen06") & records.recovery.notna()]
    scores = cases.groupby(["head", "layer"]).recovery.mean().unstack() * 100
    selected = json.loads((R3 / "gate_qwen06.json").read_text())["new"]
    assert scores.shape == (16, 28) and cases.id.nunique() == 27
    assert {(l, h) for h, l in scores.stack().nlargest(8).index} == set(map(tuple, selected))
    assert sum(12 <= layer <= 17 for layer, _ in selected) == 7

    fig = plt.figure(figsize=(6.4, 3.35))
    fig.text(.105, .943, "Remote-premise transfer without answer-word overlap", weight="bold", fontsize=11)
    fig.text(.105, .875, "Qwen3-0.6B  ·  ProofWriter  ·  27 eligible pairs", color=GRAY, fontsize=8)
    ax = fig.add_axes([.105, .315, .84, .45])
    im = ax.pcolormesh(np.arange(29) - .5, np.arange(17) - .5, scores,
                       cmap=DIVERGING, norm=Normalize(-50,50), shading="flat")
    ax.set_xlim(-.5, 27.5)
    ax.set_ylim(15.5, -.5)
    for layer, head in selected:
        ax.add_patch(Rectangle((layer-.45, head-.45), .9, .9, ec=INK, fc="none", lw=1.15))
    for layer in (11.5,17.5):
        ax.axvline(layer, color=GRAY, ls=(0,(2,2)), lw=.8)
    trans = ax.get_xaxis_transform()
    ax.plot([11.5,11.5,17.5,17.5], [1.009,1.045,1.045,1.009],
            color=TEAL, lw=1.05, transform=trans, clip_on=False)
    ax.text(14.5, 1.067, "L12–L17", ha="center", color=TEAL, weight="bold", transform=trans)
    ax.set_xlabel("Model layer"); ax.set_ylabel("Attention head")
    ax.set_xticks([0,4,8,12,17,21,25,27]); ax.set_yticks([0,3,6,9,12,15])
    for spine in ax.spines.values(): spine.set_visible(False)
    cb = fig.colorbar(im,cax=fig.add_axes([.105,.124,.40,.021]),orientation="horizontal",
                      ticks=[-50,-25,0,25,50])
    cb.set_label("Premise-edit effect recovered (%)",fontsize=8,labelpad=1.8)
    cb.outline.set_visible(False); cb.solids.set_rasterized(False)
    cb.ax.tick_params(length=2,labelsize=7)
    fig.text(.574,.116,"□",fontsize=12,color=INK)
    fig.text(.602,.124,"Top 8 heads by mean recovery",fontsize=8,va="center")
    export(fig,"Talk1_midlayer_heads","Head-wise recovery of the remote premise edit on the zero-overlap panel")


def rare_exposure_comparison():
    costs = pd.read_csv(E04 / "qwen_threshold_costs.csv")
    qualified = costs[(costs["mode"] == "behavior") & (costs.unit == "rare_exposures")].set_index("arm")
    shared, grouped = qualified.loc[[SHARED, ORACLE], "observed_cost_or_censor"]
    ratios = pd.read_csv(E04 / "qwen_efficiency_ratios.csv")
    ratio = ratios.query("control=='shared' and proposed=='oracle' and mode=='behavior' and unit=='rare_exposures'").iloc[0]
    assert qualified.loc[[ORACLE, SHARED],"observed"].all() and np.isclose(shared/grouped,ratio.point_lower)
    fig = plt.figure(figsize=(6.4, 2.78))
    fig.text(.05,.936,"Rare examples needed for 75% paired accuracy",weight="bold",fontsize=11)
    fig.text(.05,.851,"Qwen3-0.6B  ·  synthetic two-hop retrieval  ·  three paired seeds",fontsize=8,color=GRAY)
    ax=fig.add_axes([.259,.303,.686,.408])
    for row, value, color, fmt in [(1,shared,GRAY,".0f"),(0,grouped,TEAL,".1f")]:
        ax.barh(row,value,height=.44,color=color)
        ax.text(value+7,row,format(value,fmt),ha="left",va="center",weight="bold",fontsize=9,color=color)
    ax.set_yticks([1,0],["All rules share Q/O","Q/O grouped by\nknown retrieval rule"])
    ax.set_ylim(-.63,1.63); ax.set_xlim(0,425); ax.set_xticks([0,100,200,300,400])
    ax.set_xlabel("Cumulative rare training exposures (mean)")
    ax.tick_params(axis="y",length=0,pad=7,labelsize=8)
    ax.spines["left"].set_visible(False); ax.grid(axis="x",lw=.5,color=RULE)
    fig.text(.259,.054,f"Shared / grouped  =  {ratio.point_lower:.2f}×     (paired 95% CI  {ratio.ci_lower:.2f}–{ratio.ci_upper:.2f})",fontsize=8.6,color=TEAL,weight="semibold")
    export(fig,"Talk2_rare_exposures","Rare exposures to reach the paired-accuracy threshold at the prespecified checkpoints")


if __name__=="__main__":
    head_figure()
    task_figure()
    micro_figure()
    zero_overlap_map()
    rare_exposure_comparison()
