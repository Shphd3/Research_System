"""Render one publication figure per question from the audited CSV tables."""
import csv
import os
import tempfile
from pathlib import Path

import numpy as np

matplotlib_cache = tempfile.TemporaryDirectory(prefix='sae_cluster_figures_mpl_')
os.environ['MPLCONFIGDIR'] = matplotlib_cache.name
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter, PercentFormatter

OUT = Path(__file__).resolve().parent
MODELS = {'qwen3': ('Qwen3-0.6B', 1024), 'qwen35': ('Qwen3.5-2B', 2048)}
BLUE, ORANGE, GREEN, INK, GREY = '#236091', '#ad5523', '#258067', '#20242b', '#707784'
SIZE = (7.65, 5.20)


def read(filename):
    with (OUT / filename).open(newline='') as f:
        return list(csv.DictReader(f))


def save(fig, name, title):
    fig.savefig(OUT/f'{name}.pdf', metadata={'Title': title, 'Subject': 'Qwen SAE clusters on held-out DCLM'})
    fig.savefig(OUT/f'{name}.png', dpi=350, facecolor='white')
    plt.close(fig)


def dimensions():
    title = 'Within-cluster 90% energy dimension (held-out PCA)'
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout='constrained')
    fig.suptitle(title, weight='semibold')
    ranks = {
        (row['model'], int(row['group_count']), row['conditions']): row
        for row in read('effective_dimensions.csv')
        if row['metric'] == 'within_cluster_pca'
    }
    styles = {
        'global': ('Shared global basis', dict(facecolor='#d7dbe0')),
        'matched_random': ('Matched random groups',
                           dict(facecolor='#e6ebf0', edgecolor=BLUE, linewidth=.7, hatch='///')),
        'observed': ('Found SAE clusters', dict(facecolor=BLUE)),
    }
    centers = (0, 1.48)
    for ax, panel, (model, (name, d)) in zip(axes, 'AB', MODELS.items()):
        ax.set_title(f'{panel}  {name} | hidden width {d:,}', loc='left', weight='semibold')
        for groups, center in zip((8, 32), centers):
            random_rank = int(ranks[model, groups, 'matched_random']['r90'])
            for y, (condition, (_, style)) in zip(center + np.array([-.37, 0, .37]), styles.items()):
                row = ranks[model, groups, condition]
                width = float(row['r90_over_hidden'])
                rank = int(row['r90'])
                comparison = f', {rank / random_rank - 1:+.0%} vs random' if condition == 'observed' else ''
                ax.barh(y, width, height=.29, zorder=3, **style)
                ax.annotate(f'{rank} ({width:.1%}{comparison})', (width, y),
                            textcoords='offset points', xytext=(4, 0), va='center', fontsize=8)
        ax.set(xlim=(0, .56), ylim=(2.11, -.63), yticks=centers,
               xticks=[0, .10, .20, .30, .40, .50, .56],
               yticklabels=('8 clusters', '32 clusters'),
               xlabel='Within-cluster 90% energy width / hidden width (%)')
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis='x', alpha=.22)
    handles = [Patch(label=label, **style) for label, style in styles.values()]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False, fontsize=8.1)
    save(fig, '01_effective_dimension', title)


def overlap():
    title = 'Pairwise co-activation of SAE clusters'
    fig, axes = plt.subplots(2,2,figsize=(7.15,6.40),layout='constrained')
    fig.suptitle(title,weight='semibold')
    rows = read('overlap_pairs.csv')
    vmax = np.ceil(10*max(float(r['jaccard']) for r in rows))/10
    colors = LinearSegmentedColormap.from_list('overlap', ['#f6fafb','#a7cfda','#3385a0','#173e66'])
    colors.set_bad('#ededef')
    for i,k in enumerate((8,32)):
        for j,(model,(name,_)) in enumerate(MODELS.items()):
            ax=axes[i,j]
            data = [r for r in rows if r['model']==model and int(r['groups'])==k]
            values = np.full((k,k),np.nan)
            for r in data:
                a,b=(int(r[v])-1 for v in ('rank_a','rank_b'))
                values[a,b] = values[b,a] = float(r['jaccard'])
            x = np.arange(k+1)+.5
            heat=ax.pcolormesh(x,x,np.ma.masked_invalid(values),shading='flat',cmap=colors,
                               vmin=0,vmax=vmax,linewidth=0,antialiased=False,edgecolors='none')
            if k==8:
                for a,b in np.argwhere(np.isfinite(values)):
                    value = values[a,b]
                    ax.text(b+1,a+1,f'{100*value:.0f}',ha='center',va='center',
                            color='white' if value>.55*vmax else INK,fontsize=6.8)
            ticks=list(range(1,9)) if k==8 else [1,8,16,24,32]
            ax.set(title=f'{name} · {k} clusters',xticks=ticks,yticks=ticks,
                   xlim=(.5,k+.5),ylim=(k+.5,.5),aspect='equal')
            ax.tick_params(length=2.5)
            if i==1:
                ax.set_xlabel('Cluster rank by discovery hit rate')
            if j==0:
                ax.set_ylabel('Cluster rank')
            for spine in ax.spines.values():
                spine.set_visible(False)
    cbar=fig.colorbar(heat,ax=axes.ravel().tolist(),shrink=.78,pad=.035,aspect=25)
    cbar.set_label('Jaccard co-activation (%)')
    cbar.solids.set_rasterized(False)
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1))
    summary = {(r['model'], int(r['group_count'])): r for r in read('overlap_summary.csv')}
    # Freeze the original panel and colorbar positions before adding the title lines.
    fig.set_dpi(350)
    fig.canvas.draw()
    fig.set_layout_engine('none')
    for i, groups in enumerate((8, 32)):
        for j, model in enumerate(MODELS):
            ax = axes[i, j]
            row = summary[model, groups]
            subtitle = (
                f"mean {float(row['mean_groups']):.2f} / tok · "
                f"≥2 clusters: {float(row['fraction_multi_group']):.1%} · "
                f"med. Jaccard {float(row['median_jaccard']):.1%}"
            )
            ax.set_title(ax.get_title(), y=1, pad=10.5)
            ax.annotate(subtitle, (.5, 1), xycoords='axes fraction',
                        xytext=(0, 1.2), textcoords='offset points',
                        ha='center', va='bottom', fontsize=6.4, color=GREY)
    save(fig,'02_cluster_overlap',title)


def frequency():
    title = 'Cluster hit probabilities and Zipf fits'
    fig, axes = plt.subplots(2,2,figsize=SIZE,sharey=True,layout='constrained')
    fig.suptitle(title,weight='semibold')
    rows, fits = read('cluster_frequency.csv'),read('frequency_fit_summary.csv')
    for i,k in enumerate((8,32)):
        for j,(model,(name,_)) in enumerate(MODELS.items()):
            ax=axes[i,j]
            seq = sorted((r for r in rows if r['model']==model and int(r['group_count'])==k),
                         key=lambda r:int(r['build_rank']))
            f=next(r for r in fits if r['model']==model and int(r['group_count'])==k)
            x=np.array([int(r['build_rank']) for r in seq])
            y,z,e,lo,hi = (np.array([float(r[field]) for r in seq]) for field in (
                'heldout_rate','zipf_p','exponential_p','heldout_low','heldout_high'))
            ax.plot(x,z,color=ORANGE,lw=1.45,ls='--',label='Zipf fit')
            ax.plot(x,e,color=GREEN,lw=1.4,ls='-.',label='Exponential fit')
            ax.errorbar(x,y,yerr=np.maximum(0,np.row_stack([y-lo,hi-y])),marker='o',ls='none',color=BLUE,
                        markersize=3.1,capsize=1.4,elinewidth=.85,label='Held out, 95% CI')
            ax.set(xscale='log',yscale='log',title=f'{name} · {k} clusters',ylim=(.054,.80))
            x_ticks=[1,2,4,8] if k==8 else [1,2,4,8,16,32]
            ax.set_xticks(x_ticks,labels=[str(v) for v in x_ticks])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_locator(FixedLocator([.06,.10,.20,.40,.70]))
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(alpha=.19)
            zipf_position = (.97, .09 if k == 8 else .90)
            ax.text(*zipf_position, rf'Zipf $\alpha={float(f["zipf_alpha"]):.3f}$',
                    transform=ax.transAxes,fontsize=8,color=ORANGE,ha='right')
            gap = float(f['zipf_minus_exponential'])
            if gap > 0:
                fit_comparison = 'Exp fits better'
            elif gap < 0:
                fit_comparison = 'Zipf fits better'
            else:
                fit_comparison = 'Equal held-out NLL'
            hit_ratio = y.max() / y.min()
            comparison = ax.annotate(
                f'{fit_comparison} (ΔNLL = {gap:+.5f}) · max / min hit rate = {hit_ratio:.1f}×',
                zipf_position, xycoords='axes fraction',
                xytext=(0, -8.5), textcoords='offset points',
                ha='right', va='baseline', fontsize=6.7, color=INK,
            )
            comparison.set_in_layout(False)
            if i==1:
                ax.set_xlabel('Cluster rank by discovery hit rate')
            if j==0:
                ax.set_ylabel('Held-out token hit probability')
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc='outside lower center',ncol=3,frameon=False)
    save(fig,'03_cluster_frequency_zipf',title)


if __name__=='__main__':
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9,'axes.labelsize':9,
                         'figure.titlesize':13,'axes.spines.top':False,'axes.spines.right':False,
                         'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    dimensions()
    overlap()
    frequency()
