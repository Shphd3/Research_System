"""Render the one-page reading figure from the project-local supplement tables."""
import ast
import csv
import importlib.util
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4] / 'research/small-model-moe/main/explore/1204_attention_cluster_hypothesis/figures'
DATA = ROOT / 'sae_cluster_supplement_figures'
TEMPLATE = ROOT / 'sae_cluster_paper_figures' / 'render.py'
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('paper_style', TEMPLATE)
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)
style.OUT = ROOT
plt = style.plt

SPEC = [
    ('A  Cluster frequency spread', '04_frequency_fit.csv', 'definition',
     ('or', 'energy10', 'top1'), ('OR', 'Energy ≥10%', 'Top-1'), 'max_min_ratio',
     'Most frequent / least frequent', '32 clusters', '×'),
    ('B  Which clusters co-occur?', '05_overlap_pair_summary.csv', 'pair_tier',
     ('high_high', 'low_low', 'high_low'), ('High–high', 'Low–low', 'High–low'), 'median_lift',
     'Median Lift', '32 clusters · Energy ≥10%', '×'),
    ('C  Does Common help retrieval?', '06_attention_common_dominance.csv', 'metric',
     ('native__repeat_rare20__prob_sum', 'common_remove_fixednorm__repeat_rare20__prob_sum',
      'normmatched_remove__repeat_rare20__prob_sum'),
     ('Native', 'Remove\nCommon', 'Matched\nrandom delete'), 'estimate',
     'Attention on correct source', '8 clusters · Frozen score intervention', '%'),
]


def rows(file):
    with (DATA / file).open(newline='') as f:
        return list(csv.DictReader(f))


def main():
    settings = next(node.args[0] for node in ast.walk(ast.parse(TEMPLATE.read_text()))
                    if isinstance(node, ast.Call) and ast.unparse(node.func) == 'plt.rcParams.update')
    plt.rcParams.update({ast.literal_eval(key): getattr(style, val.id) if isinstance(val, ast.Name)
                         else ast.literal_eval(val) for key, val in zip(settings.keys,settings.values)})
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.98), layout='constrained')
    title = 'SAE clusters in Qwen attention'
    figure.suptitle(title, weight='semibold')
    raw = []
    models = tuple(style.MODELS)
    for index, (ax, (heading, file, key, ids, labels, field, ylabel, caption, unit)) in enumerate(zip(axes,SPEC)):
        source = rows(file)
        cluster_count = 8 if index==2 else 32
        ax.set_title(heading, loc='left', weight='semibold', pad=19)
        ax.text(0, 1.017, caption, transform=ax.transAxes, color=style.GREY, fontsize=7.6, va='bottom')
        pct = unit=='%'
        for midx, (model, color) in enumerate(zip(models,(style.BLUE,style.ORANGE))):
            active = []
            for condition in ids:
                r = next(r for r in source if r['model']==model and r[key]==condition and
                         int(r.get('group_count', r.get('groups',r.get('groups_total'))))==cluster_count)
                active.append(r)
            scale=100 if pct else 1
            x=np.arange(len(labels))+(-.19 if midx==0 else .19)
            y=np.array([float(r[field])*scale for r in active])
            lo=np.array([float(r['lo'])*scale for r in active]) if pct else y
            hi=np.array([float(r['hi'])*scale for r in active]) if pct else y
            ax.bar(x,y,width=.33,color=color,zorder=3,label=style.MODELS[model][0],
                   yerr=[y-lo,hi-y] if pct else None,capsize=2 if pct else 0,
                   error_kw=dict(elinewidth=.85,ecolor=style.INK))
            for i,(xv,val,h) in enumerate(zip(x,y,hi)):
                text=f'{val:.2f}{unit}'
                height = 1.055 if index==1 and .90<=h<1 else h
                ax.annotate(text,(xv,height),xytext=(0,3.2),textcoords='offset points',
                            fontsize=7.4,ha='center',zorder=5)
                raw.append(dict(panel='ABC'[index],model=model,groups=cluster_count,
                                condition=ids[i],value=val,unit=unit,figure_label=text,
                                lo=lo[i] if pct else '',hi=h if pct else '',source=file))
        if index==1:
            ax.axhline(1,color=style.GREY,ls='--',lw=1.05,zorder=2)
            ax.text(2.46,1.06,'Independent (1×)',ha='right',color=style.GREY,fontsize=7.1)
        ax.grid(axis='y',alpha=.19)
        ax.set(ylabel=ylabel,xlim=(-.52,2.52),ylim=(0,(6.7,2.44,40)[index]))
        ax.set_xticks(np.arange(len(labels)),labels=labels)
        ax.tick_params(axis='x',labelsize=8.1)
        if pct:
            from matplotlib.ticker import PercentFormatter
            ax.yaxis.set_major_formatter(PercentFormatter(100))
    h,l=axes[0].get_legend_handles_labels()
    figure.legend(h,l,loc='outside lower center',ncol=2,frameon=False,fontsize=8.5)
    with (ROOT/'sae_cluster_readout.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0])); w.writeheader(); w.writerows(raw)
    style.save(figure,'sae_cluster_readout',title)


if __name__ == '__main__':
    main()
