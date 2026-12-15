"""Render the meeting figures from the original measured tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap

out = Path(__file__).resolve().parent
exp = Path("/data/250010109/MoE_Router/experiments")
clusters = exp / "1126_sae_feature_clusters"
night = clusters / "night_overlap"
run = exp / "1127_hier_teacher_50b"
hd = exp / "1113_hd4/analysis/1113_hd4_t_vs_a0"
blue, orange, red, green, gray = "#2B5B84", "#D95F02", "#C44E52", "#1B9E77", "#7F7F7F"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":11,
    "axes.titleweight":"bold","axes.labelsize":10,"xtick.labelsize":9,"ytick.labelsize":9,
    "legend.fontsize":9,"legend.frameon":False,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#505761","axes.axisbelow":True,"pdf.fonttype":42,"axes.titlepad":10})
def canvas(width):
    fig, axes = plt.subplots(1,2,figsize=(width,4.2))
    fig.subplots_adjust(left=.073,right=.985,top=.865,bottom=.24,wspace=.32)
    for ax in axes:
        ax.grid(axis="y",linestyle="--",alpha=.25)
        ax.tick_params(length=3)
    return fig,*axes
def save(fig,name,caption):
    fig.text(.073,.03,caption,fontsize=8.5,va="bottom",linespacing=1.35,color="#39434c")
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for txt in fig.findobj(mpl.text.Text):
        if txt.get_visible() and txt.get_text() and txt.get_in_layout():
            b=txt.get_window_extent(renderer)
            if b.width and b.height and (b.x0 < -1 or b.y0 < -1 or b.x1>fig.bbox.width+1 or b.y1>fig.bbox.height+1):
                raise ValueError(f"Clipped: {txt.get_text()}")
    for ext in ("pdf","png"):
        fig.savefig(out/f"{name}.{ext}",dpi=300)
    plt.close(fig)

fig,a,b=canvas(10)
routes=pd.read_csv(night/"table3_routing.csv").query("task=='hidden_lowfreq'").set_index(["group","policy"])
shuffle=pd.read_csv(clusters/"fresh_tail_clean.csv").query("name=='full'").sort_values("top")
rows=[routes.loc[key,["top1","top2"]].to_numpy(float) for key in [("flat","free"),("hier","free"),("hier","one_parent")]]
values=100*np.vstack(rows+[shuffle.permuted_new_ids.to_numpy()])
assert routes.docs.eq(1009).all() and shuffle.docs.eq(1008).all()
for i,(v,c) in enumerate(zip(values,[blue,orange,red,gray])):
    for j in range(2):
        x=i+(j-.5)*.37
        a.bar(x,v[j],.34,color=c if j else "white",edgecolor=c,linewidth=1.25)
        a.text(x,v[j]+.9,f"{v[j]:.1f}",fontsize=8.5,ha="center")
a.annotate("",xy=(2.19,values[2,1]+4),xytext=(1.22,values[1,1]+4),arrowprops=dict(arrowstyle="->",color=red,lw=1.5))
a.text(1.73,50.3,f"−{values[1,1]-values[2,1]:.1f} pp",ha="center",fontsize=8.5,color=red)
a.set(ylim=(0,61),ylabel="Hidden tail energy covered (%)",xticks=range(4),xticklabels=["Flat\n7 clusters","Tree\ncross-parent","Tree\nsingle parent","Frequency\nshuffle*"])
a.legend(handles=[Patch(facecolor="white",edgecolor=gray,label="Top-1"),Patch(facecolor=gray,label="Top-2")],loc="upper left",ncol=2)
a.set_title("(a)  Routing to hidden long-tail features",loc="left")
def panels(filename):
    return pd.concat([pd.read_csv(night/filename),pd.read_csv(night/"url_target"/filename)],ignore_index=True)
o=panels("table1_domain_overlap.csv").query("level=='tree_leaf'").copy()
o["energy"]=(o.energy_A+o.energy_B)/2
r=panels("table2_reliability.csv")
t=panels("table2_target_agreement.csv").query("category=='aligned'")
assert t.n.sum()==r.eligible.sum()
groups=["se","arxiv","dclm_url"]; x=np.arange(3)
energy=o.groupby("panel").energy.mean().loc[groups]*100
b.bar(x-.21,energy,.38,color=blue,label="Shared leaf-feature energy")
for i,v in enumerate(energy): b.text(i-.21,v+2,f"{v:.1f}%",ha="center",fontsize=8.5)
detail=r.query("role=='specific'").groupby("panel").sum(numeric_only=True).loc[groups]
pct=100*detail.stable_strong/detail.eligible
b.bar(x+.21,pct,.38,color=orange,label="Stable, aligned non-root pairs")
for i,(n,d) in enumerate(zip(detail.stable_strong,detail.eligible)):
    b.text(i+.21,pct.iloc[i]+2,f"{n}/{d:,}",ha="center",fontsize=8.5)
b.set(ylabel="Share (%)",ylim=(0,115),xticks=x,xticklabels=["Stack Exchange","arXiv","DCLM"])
b.set_title("(b)  Feature reuse and prediction gradients",loc="left")
b.legend(loc="upper center",bbox_to_anchor=(.52,1.01),fontsize=9)
save(fig,"fig1_representation_mechanism","* Frequency-matched shuffle of new assignments: 1,008 eligible documents; other routing estimates: 1,009.\n(b) Blue: energy on leaf features present in both domains. Orange: stable, aligned gradient pairs among eligible non-root pairs.")

fig,a,b=canvas(10.5)
tr=pd.read_csv(run/"a0_comparison/with_hd4.csv")
assert list(tr.end_tokens)==list(range(10000000,370000001,10000000))
for key,c,ls,label in [("HD4-T",green,"-","HD4-T"),("A0",blue,"--","A0"),("Learn",red,"-.","8L Hier-Learn"),("Oracle",orange,":","8L Hier-Oracle")]:
    a.plot(tr.end_tokens/1e6,tr[key],color=c,ls=ls,lw=1.7,label=label)
a.set(xlim=(0,370),ylim=(3.8,12.1),xlabel="Effective training tokens (millions)",ylabel="Training NLL (nats/token)")
a.legend(loc="center right",bbox_to_anchor=(1,.39),fontsize=9,ncol=2,columnspacing=.8,handlelength=1.7)
a.set_title("(a)  Training and held-out prediction loss",loc="left")
ins=a.inset_axes([.46,.56,.51,.37]); ins.set_facecolor("white")
for i,(name,c) in enumerate([("Flat-Std",blue),("Hier-Learn",red),("Hier-Oracle",orange)]):
    m=name+"-50B"; f=pd.read_csv(run/"runs/formal"/m/"paired_250000000.csv")
    val=f.loc[(f.model==m)&(f.status=="measured"),"nll"].item()
    ins.plot(val,i,"o",color=c,ms=4);ins.text(val+.005,i,f"{val:.3f}",va="center",fontsize=8.5)
ins.set(xlim=(4.67,4.805),ylim=(2.6,-.6),yticks=range(3),yticklabels=["Flat-Std","8L Learn","8L Oracle"],xticks=[])
ins.set_title("Held-out NLL at 250M",fontsize=9,pad=4)
f=pd.read_csv(hd/"matched_frequency16.csv").query("step==2000")
m=pd.read_csv(hd/"matched_eval.csv").query("step==2000").iloc[0]
assert f.bin.tolist()==list(range(1,17)) and (f.gain>0).all()
cmap=LinearSegmentedColormap.from_list("frequency",[green,"#a8b5b1",gray])
b.bar(f.bin,f.gain,color=cmap(np.linspace(0,1,16)),width=.77)
b.axhspan(m.ci_low,m.ci_high,color=blue,alpha=.15)
b.axhline(m.gain,ls="--",color=blue,lw=1.4)
for i in [0,15]:
    v=f.iloc[i];b.text(v.bin,v.gain+.002,f"+{v.gain:.4f}",ha="center",fontsize=8.5,bbox=dict(facecolor="white",edgecolor="none",alpha=.86,pad=.4))
b.text(8,.09,f"Overall +{m.gain:.4f}\n95% CI [{m.ci_low:.4f}, {m.ci_high:.4f}]",fontsize=8.5,color=blue,va="top")
b.set(xlim=(0,17.2),ylim=(0,.097),xticks=[1,4,8,12,16],xlabel="Teacher-feature frequency bin (rare → frequent)",ylabel="A0 − HD4-T NLL (nats/token)")
b.set_title("(b)  HD4-T advantage at 524M tokens",loc="left")
save(fig,"fig2_training_longtail_comparison","(a) Lines are means in measured 10M-token windows; inset uses the same held-out targets at exactly 250M.\n(b) Bins use frozen teacher-feature frequency. Dashed line and shading show the overall per-token gain and its 95% CI.")

fig,a,b=canvas(10.5)
inter=pd.read_csv(hd/"component_interventions.csv").query("arm=='HD4-T'").set_index(["step","case"])
for ax,mode,lv,title in [(a,"drop",range(5),"(a)  Zero the selected component"),(b,"sibling",range(1,5),"(b)  Swap for a same-parent sibling")]:
    x=np.array(list(lv)); df=inter.loc[[(5000,f"{mode}_d{k}") for k in x]]
    for field,c,shift,mark,label in [("rare",green,-.055,"o","Rare (bottom 3 deciles)"),("common",gray,.055,"s","Common (top 3 deciles)")]:
        y=df[field].to_numpy();lo=df[field+"_ci_low"].to_numpy();hi=df[field+"_ci_high"].to_numpy()
        ax.errorbar(x+shift,y,yerr=[y-lo,hi-y],color=c,marker=mark,ms=4.5,lw=1.8,capsize=3,label=label)
        for j,k in enumerate(x):
            if k in ([0,4] if mode=="drop" else [3,4]):
                dy= 6 if (field=="rare" and k>0) or (field=="common" and k==0) else -12
                ax.annotate(f"+{y[j]:.3f}",(k+shift,hi[j] if dy>0 else lo[j]),xytext=(0,dy),textcoords="offset points",ha="center",fontsize=8.5,color=c)
    ax.set(xticks=x,xticklabels=["Root" if k==0 else f"Level {k}" for k in x],xlim=(min(x)-.38,max(x)+.4),ylim=(-.025,.66),xlabel="Expert level",ylabel="Increase in NLL (nats/token)")
    ax.set_title(title,loc="left")
a.legend(loc="upper left")
save(fig,"fig3_causal_level_specialization","HD4-T, step 5,000. Error bars: 95% document-bootstrap CIs. Rare/common refer to teacher-feature frequency.\nAt step 2,000, root removal also hurt common positions more; level 3–4 interventions hurt rare positions more.")
