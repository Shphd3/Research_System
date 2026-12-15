"""Paper figures 02–03, generated from their saved CSVs."""
import ast
import csv
import importlib.util
import sys

import numpy as np

from cluster_config import FIGURES, TEMPLATE

sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('paper_style',TEMPLATE)
paper=importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper)
paper.OUT=FIGURES
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FixedLocator, NullFormatter, PercentFormatter

plt=paper.plt
BLUE,ORANGE,GREEN,INK,GREY=paper.BLUE,paper.ORANGE,paper.GREEN,paper.INK,paper.GREY


def read(name):
    with (FIGURES/name).open(newline='') as f:
        return [r for r in csv.DictReader(f) if r.get('definition','energy10')=='energy10']


def caption(ax,title,subtitle):
    ax.set_title(title,loc='left',weight='semibold',pad=22)
    ax.text(0,1.023,subtitle,transform=ax.transAxes,fontsize=7.8,color=GREY,va='bottom')


def independence():
    pairs=read('02_cluster_independence.csv')
    tiers=read('02_lift_by_frequency_tier.csv')
    stat={int(r['groups']):r for r in read('02_cluster_counts.csv')}
    f,(a,b)=plt.subplots(1,2,figsize=(10.5,4.3),layout='constrained')
    title='SAE cluster co-activation at 10% of specialized energy'
    f.suptitle(title,weight='semibold')
    first=stat[8]
    cap=f"k₈₀ mean {float(first['mean_k80']):.2f}  ·  mean hits {float(first['mean_hits']):.2f}  ·  median |φ| {float(first['median_abs_phi']):.3f}"
    caption(a,'A  Lift across 8 clusters',cap)
    mat=np.full((8,8),np.nan)
    for r in pairs:
        if int(r['groups'])!=8: continue
        x,y=(int(r[f'rank_{v}'])-1 for v in ('a','b'))
        mat[x,y]=mat[y,x]=float(r['lift'])
    finite=mat[np.isfinite(mat)]
    limit=max(1.,float(np.max(np.abs(np.log2(finite.clip(1e-8))))))*1.001
    low,high=2**(-limit),2**limit
    cmap=LinearSegmentedColormap.from_list('lift',[BLUE,'#f8f8f8',ORANGE])
    cmap.set_bad('#eeeef0')
    z=np.log2(mat.clip(low))
    im=a.pcolormesh(np.arange(9)+.5,np.arange(9)+.5,np.ma.masked_invalid(z),
                    cmap=cmap,norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),shading='flat',
                    edgecolors='white',linewidth=.5,rasterized=False)
    for i,j in np.argwhere(np.isfinite(mat)):
        text='white' if abs(z[i,j])>.52*limit else INK
        a.text(j+1,i+1,f'{mat[i,j]:.2f}',color=text,ha='center',va='center',fontsize=7.6)
    a.set(xlim=(.5,8.5),ylim=(8.5,.5),xticks=range(1,9),yticks=range(1,9),aspect='equal',
          xlabel='Cluster rank in discovery data',ylabel='Cluster rank')
    for spine in a.spines.values(): spine.set_visible(False)
    color=f.colorbar(im,ax=a,pad=.025,shrink=.81,aspect=24)
    labels=[v for v in (.0625,.125,.25,.5,1,2,4,8,16,32) if low<=v<=high]
    color.set_ticks(np.log2(labels),labels=[f'{v:g}×' for v in labels])
    color.solids.set_rasterized(False)
    color.set_label('Lift')

    caption(b,'B  Frequency tiers across 32 clusters',f"k₈₀ mean {float(stat[32]['mean_k80']):.2f}  ·  boxes show middle 50% of pairs")
    series={r['tier']:r for r in tiers if int(r['groups'])==32}
    top=1.0
    for x,(tier,color) in enumerate(zip(('high_high','low_low','high_low'),(BLUE,GREEN,ORANGE))):
        r=series[tier]
        y,lo,hi=[float(r[k]) for k in ('median_lift','lift_p25','lift_p75')]
        b.bar(x,hi-lo,bottom=lo,width=.42,color=color,alpha=.18,zorder=2)
        b.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt='o',color=color,capsize=7,
                   capthick=1.5,elinewidth=1.55,ms=5,zorder=4)
        top=max(top,hi)
        b.annotate(f'{y:.2f}×',(x,hi),xytext=(0,6),textcoords='offset points',ha='center',color=color,fontsize=8.3)
    b.axhline(1,color=GREY,lw=1,ls='--',zorder=1)
    b.text(2.44,1.025,'Independent (1×)',ha='right',va='bottom',fontsize=7.3,color=GREY)
    b.set(xlim=(-.48,2.48),ylim=(0,top*1.25),ylabel='Observed / independent joint rate')
    b.set_xticks(range(3),labels=['High–high','Low–low','High–low'])
    b.set_xlabel('Highest and lowest discovery-frequency quartiles')
    b.grid(axis='y',alpha=.19)
    paper.save(f,'02_cluster_independence',title)


def distribution():
    data=read('03_cluster_frequency_distribution.csv')
    fit={int(r['groups']):r for r in read('03_frequency_fits.csv')}
    shared=next(r for r in read('03_common_shares.csv') if r['groups']=='8' and r['split']=='fresh')
    f,axes=plt.subplots(1,2,figsize=(10.5,4.3),layout='constrained')
    title='Cluster hit probabilities at 10% of specialized energy'
    f.suptitle(title,weight='semibold')
    subtitle=f"Common  {float(shared['common_event_share']):.1%} of events  ·  {float(shared['common_energy_share']):.1%} of energy"
    for ax,k,letter in zip(axes,(8,32),'AB'):
        caption(ax,f'{letter}  {k} clusters',subtitle)
        rows=sorted((x for x in data if int(x['groups'])==k),key=lambda r:int(r['rank']))
        x=np.arange(1,k+1)
        obs,lo,hi,zipf,expo=(np.array([float(r[v]) for r in rows]) for v in (
            'heldout_rate','heldout_low','heldout_high','zipf_p','exp_p'))
        ax.plot(x,zipf,color=ORANGE,lw=1.45,ls='--',label='Zipf fit')
        ax.plot(x,expo,color=GREEN,lw=1.4,ls='-.',label='Exponential fit')
        ax.errorbar(x,obs,yerr=np.maximum(0,np.stack([obs-lo,hi-obs])),fmt='o',color=BLUE,
                    ms=3.4,capsize=1.3,elinewidth=.85,label='Held out, 95% CI',zorder=4)
        bottom=min(lo.min(),zipf.min(),expo.min())*.49
        top=max(hi.max(),zipf.max(),expo.max())*1.15
        ax.set(xscale='log',yscale='log',ylim=(bottom,top),xlim=(.93,k*1.09),
               xlabel='Cluster rank in discovery data',ylabel='Held-out token hit probability')
        xt=[1,2,4,8] if k==8 else [1,2,4,8,16,32]
        ax.set_xticks(xt,labels=list(map(str,xt)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        yt=[v for v in (.002,.005,.01,.02,.05,.1,.2,.4,.6,.8,1) if bottom<=v<=top]
        ax.yaxis.set_major_locator(FixedLocator(yt))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=.19)
        r=fit[k]
        ax.text(.04,.05,f"Zipf α {float(r['alpha']):.3f}  ·  ΔNLL {float(r['delta_nll']):+.5f}\n"
                f"Max/min hit rate {float(r['max_min_ratio']):.2f}×",
                transform=ax.transAxes,fontsize=8.2,ha='left',va='bottom',linespacing=1.5)
    h,l=axes[0].get_legend_handles_labels()
    f.legend(h,l,loc='outside lower center',ncol=3,frameon=False,fontsize=8.4)
    paper.save(f,'03_cluster_frequency_distribution',title)


if __name__=='__main__':
    kwargs=next(n.args[0] for n in ast.walk(ast.parse(TEMPLATE.read_text()))
                if isinstance(n,ast.Call) and ast.unparse(n.func)=='plt.rcParams.update')
    plt.rcParams.update({ast.literal_eval(k):getattr(paper,v.id) if isinstance(v,ast.Name) else ast.literal_eval(v)
                         for k,v in zip(kwargs.keys,kwargs.values)})
    independence()
    distribution()
