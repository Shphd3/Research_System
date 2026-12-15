"""Publication-sized single figures from the persisted held-out tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, PercentFormatter
import numpy as np

from panel import OUT


MODELS = {'qwen3': 'Qwen3-0.6B', 'qwen35': 'Qwen3.5-2B'}
FIT = 'token_ppmi'
BLUE, ORANGE, GREY, GREEN = '#235789', '#bd5c22', '#717580', '#22785f'
DEST = OUT / 'figures'


def read(file):
    with Path(file).open(newline='') as stream:
        return list(csv.DictReader(stream))


def prioritize(rows, by):
    return sorted(rows, key=lambda x: int(x[by]))


def save(fig, name):
    fig.savefig(DEST / f'{name}.pdf', bbox_inches='tight', pad_inches=.10)
    fig.savefig(DEST / f'{name}.png', dpi=240, bbox_inches='tight', pad_inches=.10)
    plt.close(fig)


def overlap():
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.1), layout='constrained')
    for (arm, name), ax in zip(MODELS.items(), axes):
        root = OUT/'frequency'/'groups8'
        freqs = [r for r in read(root/f'{arm}_rank_frequency.csv') if r['method']==FIT]
        order = {int(r['group']): int(r['build_rank'])-1 for r in freqs}
        pairs = [r for r in read(root/f'{arm}_pairs.csv') if r['method']==FIT]
        matrix = np.full((8, 8), np.nan)
        for pair in pairs:
            a,b = (order[int(pair[key])] for key in ('a','b'))
            matrix[a,b] = matrix[b,a] = float(pair['phi'])
        im = ax.imshow(matrix, cmap='RdBu_r', vmin=-.43, vmax=.43)
        for y, x in np.argwhere(np.isfinite(matrix)):
            value = matrix[y,x]
            display = value if abs(value) >= .005 else 0.
            ax.text(x,y,f'{display:.2f}',ha='center',va='center',fontsize=6,
                    color='white' if abs(value)>.23 else '#232425')
        ax.set(title=name, xlabel='Group rank by discovery frequency', xticks=range(8), yticks=range(8),
               xticklabels=range(1,9), yticklabels=range(1,9))
    axes[0].set_ylabel('Group rank')
    fig.colorbar(im, ax=axes, fraction=.044, label='Activation correlation (φ)')
    save(fig, '01_activation_overlap')


def frequency():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5), sharey=True, layout='constrained')
    for col,(model,name) in enumerate(MODELS.items()):
        for row,count in enumerate((8,32)):
            ax=axes[row,col]
            data=prioritize([r for r in read(OUT/'frequency'/f'groups{count}'/f'{model}_rank_frequency.csv')
                             if r['method']==FIT], 'build_rank')
            x=np.array([int(r['build_rank']) for r in data])
            y=np.array([float(r['heldout_rate']) for r in data])
            lo=np.array([float(r['heldout_low']) for r in data])
            hi=np.array([float(r['heldout_high']) for r in data])
            ax.plot(x,[float(r['zipf_p']) for r in data],color=ORANGE,ls='--',lw=1.4,label='Zipf')
            ax.plot(x,[float(r['exponential_p']) for r in data],color=GREEN,ls='-.',lw=1.4,label='Exponential')
            ax.plot(x,[float(r['empirical_p']) for r in data],color=GREY,lw=1.15,label='Discovery marginals')
            ax.errorbar(x,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],fmt='o',ms=3,color=BLUE,
                        capsize=1.2,label='Held-out marginal')
            ax.set(title=f'{name}, {count} groups', xscale='log',
                   xticks=[1,2,4,8] if count==8 else [1,2,4,8,16,32],
                   xticklabels=[1,2,4,8] if count==8 else [1,2,4,8,16,32])
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(alpha=.16)
    for ax in axes[:,0]:
        ax.set_ylabel('Token positions hit')
    for ax in axes[-1]:
        ax.set_xlabel('Group rank on discovery documents')
    axes[0,0].legend(loc='best',fontsize=6.9)
    save(fig, '02_heldout_frequency')


def rank():
    fig, axes = plt.subplots(1,2,figsize=(7.1,3.05),sharey=True,layout='constrained')
    controls={'observed':('Found groups',BLUE,'-'), 'matched_random':('Matched random groups',ORANGE,'--'),
              'global':('One global basis',GREY,'-.')}
    for ax,(arm,name) in zip(axes,MODELS.items()):
        file=OUT/'rank'/'groups8'/f'{arm}_{FIT}_h_full_curves.csv'
        data=read(file)
        for key,(label,color,ls) in controls.items():
            series=prioritize([r for r in data if r['partition']==key], 'rank')
            xx=np.array([int(r['rank']) for r in series]); yy=np.array([float(r['retained']) for r in series])
            ax.plot(xx,yy,lw=1.5,ls=ls,color=color,label=label)
            mark=np.flatnonzero(yy>=.9)
            if len(mark):
                ax.scatter(xx[mark[0]],.9,facecolors='white',edgecolors=color,s=18,zorder=4)
        ax.axhline(.9,color='#a9aaac',lw=.8)
        ax.set(xscale='log',xlim=(8,1024),ylim=(.07,1.025),xticks=[8,32,128,512,1024],
               xticklabels=[8,32,128,512,1024],xlabel='Width of projection',title=name)
        ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid(alpha=.17)
    axes[0].set_ylabel('Held-out conditional energy retained')
    axes[0].legend(loc='lower right', fontsize=7)
    save(fig,'03_conditional_rank')


def capacity():
    fig,axes=plt.subplots(1,2,figsize=(7,2.93),sharey=True,layout='constrained')
    for ax,(arm,name) in zip(axes,MODELS.items()):
        for count,color,shift in ((8,BLUE,-.16),(32,ORANGE,.16)):
            ratios=[]
            for space in ('h','q','k'):
                table=read(OUT/'rank'/f'groups{count}'/f'{arm}_{FIT}_{space}_summary.csv')
                main=next(r for r in table if r['partition']=='observed')
                ratios.append(int(main['effective_rank90'])/int(main['space_dimension']))
            ax.bar(np.arange(3)+shift,ratios,width=.30,color=color,label=f'{count} groups')
        ax.set(title=name,xticks=range(3),xticklabels=['Pre-QKV input', 'Raw Q', 'Raw K'])
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Fraction of ambient width for 90% energy')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(loc='upper right',fontsize=7)
    save(fig,'04_projected_rank')


def coverage():
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.95),sharey=True,layout='constrained')
    for ax,(arm,name) in zip(axes,MODELS.items()):
        for count,color in ((8,BLUE),(32,ORANGE)):
            table=read(OUT/'routing'/f'groups{count}'/f'{arm}_coverage.csv')
            for control,fmt,label in (('hidden','o-',f'{count} groups'),('full_group_random','x--',f'{count}, shuffled'),
                                      ('oracle','+-.',f'{count}, oracle')):
                series=prioritize([r for r in table if r['tail_set']=='refit' and r['method']==FIT and
                                   r['metric']=='events' and r['control']==control],'k')
                y=np.array([float(r['score']) for r in series]); x=[int(r['k']) for r in series]
                lo=np.array([float(r['ci_low']) for r in series]); hi=np.array([float(r['ci_high']) for r in series])
                ax.errorbar(x,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],fmt=fmt,capsize=2,ms=4,lw=1.25,
                            color=color,alpha=1. if control=='hidden' else .75,label=label)
        ax.set(title=name,xlabel='Maximum groups called per token',xticks=[1,2,4],ylim=(0,1.03))
        ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid(alpha=.17)
    axes[0].set_ylabel('Held-out tail activation coverage')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', fontsize=7, ncol=3)
    save(fig,'05_tail_coverage')


def attention():
    fig,axes=plt.subplots(1,2,figsize=(7.7,3.2),layout='constrained')
    names=(('common_remove_fixednorm__native_tv','Remove common'),('normmatched_remove__native_tv','Norm-matched deletion'))
    effects=(('fitted_separate_minus_fitted_one__repeat_rare20__prob_sum','Separate vs one softmax'),
             ('fitted_separate_minus_random_separate__repeat_rare20__prob_sum','Found vs shuffled groups'),
             ('fitted_separate_minus_native__repeat_rare20__prob_sum','Separate vs native'))
    offsets=(-.12,.12)
    for i,((model, label),color) in enumerate(zip(MODELS.items(),(BLUE,ORANGE))):
        table={r['metric']:r for r in read(OUT/'attention'/f'{model}_score_results.csv')}
        for ax,keys in zip(axes,(names,effects)):
            for j,(key,text) in enumerate(keys):
                center,lo,hi=(100*float(table[key][k]) for k in ('estimate','lo','hi'))
                ax.errorbar(center,j+offsets[i],xerr=[[center-lo],[hi-center]],marker='o',ms=4,lw=1.2,capsize=2,
                            color=color,label=label if j==0 else None)
                if ax is axes[1]:
                    ax.annotate(f'{center:+.2f}', (center, j+offsets[i]), xytext=(-6, 0) if center >= 0 else (7, 0),
                                textcoords='offset points', ha='right' if center >= 0 else 'left',
                                va='center', fontsize=6.5, color=color)
            ax.set_yticks(range(len(keys)),[p[1] for p in keys])
            if i == 0:
                ax.invert_yaxis()
            ax.grid(axis='x',alpha=.18)
    axes[0].set_xlabel('Total variation from native attention (%)')
    axes[1].set_xlabel('Change in rare-key probability (pp)')
    axes[1].axvline(0,ls='--',lw=.8,color=GREY)
    axes[0].legend(loc='lower right',fontsize=7)
    save(fig,'06_attention_probe')


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,
                         'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
    overlap()
    frequency()
    rank()
    capacity()
    coverage()
    attention()
