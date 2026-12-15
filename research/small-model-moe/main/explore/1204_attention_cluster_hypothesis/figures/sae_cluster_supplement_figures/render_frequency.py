"""Render the dominant-energy frequency comparison in the original paper style."""
import ast
import importlib.util
import sys
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent
TEMPLATE=OUT.parent/'sae_cluster_paper_figures'/'render.py'
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('paper_figures',TEMPLATE)
paper=importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper)
paper.OUT=OUT
from matplotlib.ticker import FixedLocator, NullFormatter, PercentFormatter

plt=paper.plt
BLUE,ORANGE,GREEN,INK,GREY=paper.BLUE,paper.ORANGE,paper.GREEN,paper.INK,paper.GREY


def render():
    style=next(n.args[0] for n in ast.walk(ast.parse(TEMPLATE.read_text()))
               if isinstance(n,ast.Call) and ast.unparse(n.func)=='plt.rcParams.update')
    plt.rcParams.update({ast.literal_eval(k): getattr(paper,v.id) if isinstance(v,ast.Name) else ast.literal_eval(v)
                         for k,v in zip(style.keys,style.values)})
    points=paper.read('04_frequency_by_cluster.csv')
    fits={(r['model'],int(r['group_count']),r['definition']):r
          for r in paper.read('04_frequency_fit.csv')}
    common={(r['model'],int(r['group_count'])):r
            for r in paper.read('04_common_reference.csv') if r['split']=='fresh'}
    title='Cluster frequencies under dominant-energy criteria'
    fig=plt.figure(figsize=(10,6.5),layout='constrained')
    fig.suptitle(title,weight='semibold')
    grid=fig.add_gridspec(2,2,wspace=.08,hspace=.15)
    handles=[]
    low=min(float(r['heldout_rate']) for r in points if float(r['heldout_rate'])>0)
    for i,g in enumerate((8,32)):
        for j,(m,(name,_)) in enumerate(paper.MODELS.items()):
            inner=grid[i,j].subgridspec(2,2,width_ratios=(1.5,5.8),height_ratios=(6,.77),wspace=.035,hspace=.02)
            left=fig.add_subplot(inner[0,0])
            ax=fig.add_subplot(inner[0,1],sharey=left)
            footer=fig.add_subplot(inner[1,:]); footer.set_axis_off()
            ax.set_title(f'{name} · {g} clusters',loc='left',weight='semibold')
            r=common[m,g]
            left.set(yscale='log',ylim=(.77*low,1.29),xlim=(-.5,.5))
            left.set_xticks([0],labels=['0'])
            left.set_facecolor('#f6fafb')
            left.grid(axis='y',alpha=.19)
            left.plot([0],[float(r['common_hit_rate'])],marker='D',ls='none',ms=4.1,color=INK)
            left.text(.5,.82,'Common\n'+f"{float(r['common_event_share']):.1%} events\n"
                      +f"{float(r['common_pooled_energy_share']):.1%} energy",
                      transform=left.transAxes,ha='center',va='top',fontsize=7.2,linespacing=1.3,color=INK)
            left.yaxis.set_major_locator(FixedLocator([v for v in (.005,.01,.02,.05,.1,.2,.5,1.) if v>=.75*low]))
            left.yaxis.set_major_formatter(PercentFormatter(1))
            left.yaxis.set_minor_formatter(NullFormatter())
            if j==0: left.set_ylabel('Held-out token hit probability')
            else: left.tick_params(axis='y',labelleft=False)
            for definition, ls, color, fill, label in [
                ('or','--',GREY,'white','OR union'),
                ('energy10','none',BLUE,BLUE,'Energy ≥10%'),
                ('top1','none',GREEN,GREEN,'Top-1 energy cluster')]:
                rows=sorted((r for r in points if r['model']==m and int(r['group_count'])==g
                             and r['definition']==definition),key=lambda r:int(r['build_rank']))
                x=np.array([int(r['build_rank']) for r in rows])
                y=np.array([float(r['heldout_rate']) for r in rows])
                h=ax.plot(x,np.where(y>0,y,np.nan),color=color,markerfacecolor=fill,
                          lw=.95,alpha=.75 if definition=='or' else 1.,ms=3.65,
                          marker='o',ls=ls,zorder=4 if definition!='or' else 2,label=label)[0]
                if i==j==0: handles.append(h)
                if definition=='energy10':
                    for key,color,ls,label in [
                        ('zipf_probability',ORANGE,'--','Zipf fit'),
                        ('exponential_probability',GREEN,'-.','Exponential fit')]:
                        line=ax.plot(x,[float(r[key]) for r in rows],color=color,lw=1.30,ls=ls,label=label)[0]
                        if i==j==0: handles.append(line)
            ticks=[1,2,4,8] if g==8 else [1,2,4,8,16,32]
            ax.set(xscale='log',xlim=(.92,g*1.09))
            ax.set_xticks(ticks,labels=[str(v) for v in ticks])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(labelleft=False)
            ax.grid(alpha=.19)
            f=fits[m,g,'energy10']
            gap=float(f['delta_nll'])
            footer.text(.0,.70,rf"Energy ≥10%: Zipf $\alpha$ = {float(f['zipf_alpha']):.3f}"
                         f" · {f['preferred']} lower · ΔNLL {gap:+.5f}",
                         fontsize=8.0,color=INK,va='center')
            footer.text(.0,.22,f"Max/min hit rate {float(f['max_min_ratio']):.2f}×"
                         f" · Median within-cluster P90/P10 {float(f['within_cluster_p90_p10_median']):.2f}×",
                         fontsize=7.8,color=GREY,va='center')
    handles=[handles[i] for i in (0,1,4,2,3)]
    fig.legend(handles=handles,loc='outside lower center',ncol=5,frameon=False,fontsize=8.3,
               title='Discovery-set cluster rank, ranked separately for each criterion',title_fontsize=8.5)
    paper.save(fig,'04_energy_dominant_frequency',title)


if __name__=='__main__':
    render()
