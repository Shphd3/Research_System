"""Render publication figures and a self-contained trajectory browser."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from inputs import OUT

COLORS={'A0':'#176796','HD4-Oracle':'#C84F2F','Narrow896':'#218171',
        'HD4-T':'#7959A1','Cosine22+KD':'#A37C24'}
MILESTONES=[.06,.25,.5,1,3]
TICKS=['60M','250M','500M','1B','3B']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
    'axes.spines.right':False,'axes.labelcolor':'#253450','xtick.color':'#253450',
    'ytick.color':'#253450','axes.edgecolor':'#B2BECF','pdf.fonttype':42,
    'legend.frameon':False,'figure.dpi':150})


def read(path):
    if not path.is_file():
        return []
    raw=list(csv.DictReader(path.open()))
    for row in raw:
        for k in ('point','ci_lo','ci_hi','tokens','layer','step','support','sequences'):
            if k in row:
                row[k]=float(row[k]) if row[k] else None
    return raw


def select(rows,**attributes):
    return [r for r in rows if all(r.get(k)==v for k,v in attributes.items()) and
            r['point'] is not None]


def series(ax,rows,color,label=None,style='-',width=1.7, nearby=False):
    points=sorted(rows,key=lambda r:r['tokens'])
    if not points:
        return
    exact=[r for r in points if not nearby or r.get('alignment')!='nearby budget']
    near=[r for r in points if r not in exact]
    def fields(group, k):
        return np.array([np.nan if r[k] is None else r[k] for r in group])
    if exact:
        x=fields(exact,'tokens')/1e9
        v=fields(exact,'point')
        ax.plot(x,v,style,color=color,marker='o',ms=3.7,lw=width,label=label)
        ax.fill_between(x,fields(exact,'ci_lo'),fields(exact,'ci_hi'),color=color,alpha=.12,lw=0)
    if near:
        x=fields(near,'tokens')/1e9
        v=fields(near,'point')
        ax.scatter(x,v,s=28,facecolors='white',edgecolors=color,zorder=4)
        for xx,lo,hi in zip(x,fields(near,'ci_lo'),fields(near,'ci_hi')):
            ax.vlines(xx,lo,hi,color=color,lw=.8,zorder=3)


def axes(ax,ylabel,zero=False):
    ax.set_xscale('log')
    ax.set_xlim(.052,3.45)
    ax.set_xticks(MILESTONES,labels=TICKS)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.tick_params(axis='both',length=0)
    ax.set(xlabel='Training tokens',ylabel=ylabel)
    ax.grid(axis='y',color='#D7E0EB',lw=.6,alpha=.8)
    ax.set_axisbelow(True)
    if zero:ax.axhline(0,color='#68768A',lw=.8,zorder=0)


def save(fig,out,name,title,note):
    fig.suptitle(title,x=.085,y=.96,ha='left',fontsize=14,fontweight='bold',color='#1D2A42')
    fig.text(.085,.025,note,fontsize=7.7,color='#4B5A70')
    fig.subplots_adjust(left=.085,right=.98,top=.79,bottom=.25,wspace=.40)
    for suffix in ('png','pdf'):
        fig.savefig(out/f'{name}.{suffix}',dpi=300,facecolor='white')
    plt.close(fig)


def figures(out,lifecycle,internal,sae):
    fig, (a,b)=plt.subplots(1,2,figsize=(9.6,3.65))
    pool=select(lifecycle,metric='delta_vs_A0',model='HD4-Oracle',panel='full EVAL')
    for k,label,color in [('SAE_low','Low','#176796'),('SAE_middle','Middle','#8457A3'),
                          ('SAE_high','High','#C84F2F')]:
        series(a,select(pool,slice=k),color,label,nearby=True)
    for k,label,color in [('tree_high_cover','High coverage','#218171'),
                          ('tree_low_cover','Low coverage','#C84F2F'),
                          ('tree_contains_unseen','Any unseen','#7959A1')]:
        series(b,select(pool,slice=k),color,label,nearby=True)
    for ax in (a,b):
        axes(ax,'HD4-Oracle − A0 NLL (nat)',True)
        ax.legend(loc='lower right',fontsize=8)
    a.set_title('a  E16 reference frequency',loc='left',fontweight='bold')
    b.set_title('b  Oracle construction coverage',loc='left',fontweight='bold')
    save(fig,out,'fig1_hd4_advantage_decay_by_freq','Where the Oracle advantage narrows',
        '95% paired sequence bootstrap. Open marker: 250M Oracle vs 262M A0. At 62.7M, only training loss was retained.')
    fig,(a,b)=plt.subplots(1,2,figsize=(9.6,3.65))
    for m in ('A0','HD4-Oracle','Narrow896'):
        for ax,metric in [(a,'cancellation_ratio'),(b,'cos_rc')]:
            series(ax,select(internal,model=m,layer=7,metric=metric,comparison=''),COLORS[m],m)
    axes(a,'Energy ratio')
    a.axhline(1,color='#68768A',lw=.8,ls=':')
    axes(b,'Rare/common gradient cosine',True)
    a.set_title('a  L7 expert contributions',loc='left',fontweight='bold')
    b.set_title('b  L7 W-down gradient probe',loc='left',fontweight='bold')
    a.legend(loc='best',fontsize=8)
    save(fig,out,'fig2_cancellation_and_conflict_traj','Cancellation and rare/common gradient alignment',
        '95% sequence bootstrap. Cancellation uses 96 sequences; gradient cosine uses 32 and samples 64 down-projection columns per expert.')
    fig,(a,b)=plt.subplots(1,2,figsize=(9.6,3.65))
    for m in ('A0','HD4-Oracle','Narrow896'):
        for ax,metric in [(a,'L_f'),(b,'weighted_jaccard')]:
            for arm,style in [('native','-'),('same_load_shuffle','--')]:
                series(ax,select(sae,model=m,layer=7,metric=metric,arm=arm,comparison=''),COLORS[m],
                       m if arm=='native' else None,style,width=1.45 if arm=='native' else 1.)
    axes(a,'Median feature enrichment')
    axes(b,'Mean pairwise weighted Jaccard')
    a.set_title('a  SAE feature enrichment',loc='left',fontweight='bold')
    b.set_title('b  SAE expert profile overlap',loc='left',fontweight='bold')
    handles, labels=a.get_legend_handles_labels()
    a.legend(handles+[Line2D([0],[0],color='#526278',ls='--')],labels+['Same-load shuffle'],
             loc='best',fontsize=8)
    save(fig,out,'fig3_sae_microscope_emergence','How expert specialization evolves',
        'Fixed 192-feature E16 panel, L7. Features occur in ≥20 EVAL documents. Shuffles preserve each sequence’s expert loads.')


def dashboard(out,lifecycle,internal,sae):
    data=json.dumps({'nll':lifecycle,'internal':internal,'sae':sae},ensure_ascii=False, separators=(',',':'))
    page=Path(__file__).with_name('dashboard.html').read_text()
    (out/'hd4_oracle_dashboard.html').write_text(page.replace('__TRAJECTORY_DATA__',data)
        .replace('__COLORS__',json.dumps(COLORS)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    out=args.out
    parts=[read(out/f) for f in ('lifecycle_nll_slices.csv','internal_pathologies_traj.csv','sae_microscope_traj.csv')]
    figures(out,*parts)
    dashboard(out,*parts)


if __name__=='__main__':
    main()
