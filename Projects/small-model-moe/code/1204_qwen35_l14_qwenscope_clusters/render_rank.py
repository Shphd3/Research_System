"""Render one paper-style 1-by-2 figure for conditional SAE ranks."""
import ast
import importlib.util
import sys

import numpy as np

from cluster_config import FIGURES, TEMPLATE


def main():
    source = TEMPLATE
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('paper_style', source)
    style = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(style)
    style.OUT = FIGURES
    plt = style.plt
    settings = next(node.args[0] for node in ast.walk(ast.parse(source.read_text()))
                    if isinstance(node, ast.Call) and ast.unparse(node.func) == 'plt.rcParams.update')
    plt.rcParams.update({ast.literal_eval(key): getattr(style, val.id) if isinstance(val, ast.Name)
                         else ast.literal_eval(val) for key, val in zip(settings.keys,settings.values)})
    title = 'Within-cluster dimensions at 90% held-out energy'
    fig, axes = plt.subplots(1, 2, figsize=(10.5,4.3), layout='constrained', gridspec_kw={'wspace':.13})
    fig.suptitle(title, weight='semibold')
    rows = style.read('01_within_cluster_low_rank.csv')
    ranks = {(r['space'],int(r['groups']),r['condition']):r for r in rows}
    styles = {
        'global': ('Shared global basis',dict(facecolor='#d7dbe0')),
        'matched_random': ('Matched random groups',dict(facecolor='#e6ebf0',edgecolor=style.BLUE,
                                                      linewidth=.7,hatch='///')),
        'observed': ('Found SAE clusters',dict(facecolor=style.BLUE)),
    }
    for ax, title_text, conds, positions in [
        (axes[0], 'A  L14 residual (2,048 dims)', list(styles),
         [(8,'h'),(32,'h')]),
        (axes[1], 'B  L15 attention projections', ['matched_random','observed'],
         [(8,'q'),(8,'k'),(32,'q'),(32,'k')]),
    ]:
        ax.set_title(title_text, loc='left', weight='semibold')
        centers = np.arange(len(positions),dtype=float)*1.13
        offsets = np.linspace(-.29,.29,3) if len(conds)==3 else [-.145,.145]
        maximum = max(float(ranks[s,g,k]['rank90_fraction']) for g,s in positions for k in conds)
        limit = max(.21, maximum*1.38+.055)
        ticklabels = []
        for center,(g,s) in zip(centers,positions):
            if s=='h':
                ticklabels.append(f'{g} clusters')
            else:
                d=int(ranks[s,g,'observed']['ambient_width'])
                ticklabels.append(f'{g} · {s.upper()} ({d:,})')
            for offset,key in zip(offsets,conds):
                row = ranks[s,g,key]
                ratio=float(row['rank90_fraction'])
                ax.barh(center+offset,ratio,height=.245,zorder=3,**styles[key][1])
                label=f"{row['rank90']} ({ratio:.1%})"
                if s=='h' and key=='observed':
                    difference=float(row['observed_rank_reduction_vs_matched'])
                    label+=f' · {-difference:+.0%} vs rand.'
                ax.annotate(label,(ratio,center+offset),xytext=(4,0),textcoords='offset points',
                            fontsize=8,va='center',color=style.INK)
        ax.set(xlim=(0,limit), ylim=(centers[-1]+.52,-.52),yticks=centers,
               yticklabels=ticklabels,xlabel='90% energy dimension / ambient width')
        ax.xaxis.set_major_formatter(style.PercentFormatter(1,decimals=0))
        ax.grid(axis='x',alpha=.22)
    handles = [style.Patch(label=label,**options) for label,options in styles.values()]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False, fontsize=8.1)
    style.save(fig,'01_within_cluster_low_rank',title)


if __name__ == '__main__':
    main()
