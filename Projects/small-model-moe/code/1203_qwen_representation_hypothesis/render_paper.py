"""Render individual paper figures from the held-out Qwen feature-group tables."""
import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA = Path('/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis')
OUT = Path(__file__).resolve().parents[4] / 'research/small-model-moe/main/explore/1203_qwen_representation_hypothesis/figures'
ARMS = ('qwen3', 'qwen35')
LABEL = {'qwen3': 'Qwen3-0.6B', 'qwen35': 'Qwen3.5-2B'}
COLORS = {'qwen3': '#17687d', 'qwen35': '#b24f28'}
GRAY = '#69727c'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': .7, 'figure.dpi': 145,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.titleweight': 'bold'})


def figure(title, ylabel, xlabel=None):
    fig, ax = plt.subplots(figsize=(5.25, 3.35), layout='constrained')
    ax.set_title(title, loc='left', pad=10, fontsize=11)
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(axis='y', color='#dce2e6', linewidth=.6)
    ax.set_axisbelow(True)
    return fig, ax


def write(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{stem}.pdf')
    fig.savefig(OUT / f'{stem}.png', dpi=260)
    plt.close(fig)


def pct(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))


def frequency(scale, method):
    folder = DATA / 'frequency' / scale
    if not (folder / 'rank_frequency.csv').exists():
        return
    points = pd.read_csv(folder / 'rank_frequency.csv')
    points = points[(points.method == method) & (points.label_fit_round == scale)].dropna(subset=['build_rank'])
    if set(points.model) != set(ARMS):
        return
    fig, ax = figure('Marginal group frequency on held-out text',
                     'Fraction of token positions with a group hit',
                     'Group rank fixed on discovery documents')
    for arm in ARMS:
        r = points[points.model == arm].sort_values('build_rank')
        x = r.build_rank.to_numpy()
        color = COLORS[arm]
        ax.errorbar(x, r.heldout_rate, yerr=np.maximum(0,
                    np.vstack([r.heldout_rate-r.heldout_low, r.heldout_high-r.heldout_rate])),
                    fmt='o-', capsize=2, lw=1.35, ms=4, color=color, label=LABEL[arm])
        ax.plot(x, r.zipf_p, '--', color=color, linewidth=1.2)
        ax.plot(x, r.exponential_p, ':', color=color, linewidth=1.15)
    pct(ax)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    from matplotlib.lines import Line2D
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles+[Line2D([0],[0], color=GRAY, linestyle=s) for s in ('--',':')],
              labels+['Zipf fit', 'Exponential fit'], frameon=False, fontsize=8, ncol=2)
    write(fig, 'fig04_group_frequency')

    calls = pd.read_csv(folder / 'simultaneous_hits.csv')
    fig, ax = figure('How many groups are active at one position?', 'Fraction of held-out token positions',
                     'Simultaneously active feature groups')
    calls = calls[(calls.method == method) & (calls.label_fit_round == scale)]
    for i, arm in enumerate(ARMS):
        d = calls[calls.model == arm]
        ax.bar(d.simultaneous_groups + (-.18 if i == 0 else .18), d.fraction,
               width=.34, color=COLORS[arm], label=LABEL[arm])
    pct(ax)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(frameon=False)
    write(fig, 'fig03_simultaneous_groups')


def sort_scale(s):
    match = re.search(r'([0-9]+)$', s)
    return int(match[1]) if match else 0


def coverage_table(scale):
    files = [DATA / 'routing' / scale / f'{arm}_coverage.csv' for arm in ARMS]
    if not all(f.is_file() for f in files):
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def coverage_plot(scale, method):
    table = coverage_table(scale)
    if table.empty:
        return
    panel = table[(table.method == method) & (table.metric == 'energy') & (table.tail_set == 'refit')]
    styles = [
        ('all_groups', 'All groups available', '#7d878f', ':', None),
        ('oracle', 'Tail visible', '#323942', '--', 's'),
        ('hidden', 'Tail hidden', '#17687d', '-', 'o'),
        ('membership_random', 'Matched random groups', '#b24f28', '--', '^'),
        ('load_random', 'Load-matched shuffle', '#716398', ':', 'd'),
    ]
    for arm in ARMS:
        fig, ax = figure(f'Coverage of hidden tail features in {LABEL[arm]}',
                         'Fraction of held-out tail activation energy', 'Groups selected per token')
        for key, label, color, line, marker in styles:
            r = panel[(panel.model == arm) & (panel.control == key)].sort_values('k')
            if r.empty:
                continue
            ax.plot(r.k, r.score, line, marker=marker, color=color, ms=4, lw=1.45, label=label)
            if key in ('hidden', 'membership_random'):
                ax.fill_between(r.k.to_numpy(), r.ci_low.to_numpy(), r.ci_high.to_numpy(), color=color, alpha=.13, lw=0)
        ax.set(xticks=[1, 2, 4], ylim=(0, 1.035))
        pct(ax)
        ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.16), ncol=3, fontsize=7.6)
        write(fig, f'fig05_{arm}_hidden_tail_coverage')

    values = panel[panel.k == 2].pivot(index='model', columns='control', values='score').reindex(ARMS)
    fig, ax = figure('What limits tail coverage with two group calls?', 'Fraction of held-out tail activation energy')
    if not values.empty:
        measures = [('Covered', values.hidden, '#17687d'),
                    ('Selection gap', values.oracle-values.hidden, '#c28f56'),
                    ('Two-group budget gap', values.all_groups-values.oracle, '#765b91'),
                    ('Unassigned', 1-values.all_groups, '#c5c9cf')]
        bottom = np.zeros(len(values))
        for label, vals, color in measures:
            ax.bar([LABEL[v] for v in values.index], vals, bottom=bottom, width=.55, color=color, label=label)
            bottom += vals
        ax.set_ylim(0, 1.05)
        pct(ax)
        ax.legend(frameon=False, bbox_to_anchor=(0, -.135), loc='upper left', ncol=2, fontsize=8)
        write(fig, 'fig06_tail_coverage_gaps')
    else:
        plt.close(fig)


def stability_plot(scale):
    paths = [DATA / 'routing' / scale / f'{a}_stability.csv' for a in ARMS]
    if not all(f.is_file() for f in paths):
        return
    table = pd.concat([pd.read_csv(f).assign(model=a) for a,f in zip(ARMS, paths)])
    methods = {'token_ppmi': 'Same-token coactivation', 'window_ppmi': 'Window coactivation',
               'doc_ppmi': 'Document coactivation', 'audience': 'Audience similarity',
               'geometry': 'Decoder directions', 'hybrid': 'Coactivation and geometry',
               'frequency': 'Frequency strata', 'hierarchical': 'Parent–leaf partition',
               'hifer': 'HIFER'}
    fig, ax = figure('Can feature groups be rediscovered?', '',
                     'Aligned agreement on features supported in both builds')
    for i, arm in enumerate(ARMS):
        p = table[table.model == arm].set_index('method').reindex(methods)
        y = np.arange(len(p)) + (-.13 if i == 0 else .13)
        ax.hlines(y, p.matched_random_mean, p.aligned_agreement, color=COLORS[arm], alpha=.35, lw=1)
        ax.scatter(p.matched_random_mean, y, facecolors='white', edgecolors=COLORS[arm], s=16, zorder=3)
        ax.scatter(p.aligned_agreement, y, color=COLORS[arm], label=LABEL[arm], s=16, zorder=3)
    ax.set(yticks=np.arange(len(methods)), yticklabels=methods.values(), xlim=(-.025, 1.02))
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    from matplotlib.lines import Line2D
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0],[0], marker='o', markerfacecolor='white', color=GRAY, linestyle='none'))
    ax.legend(handles, labels+['Matched shuffle'], frameon=False, fontsize=7.5,
              loc='upper center', bbox_to_anchor=(.5,-.16), ncol=3)
    write(fig, 'fig01_group_rediscovery')


def audience_plot(scale):
    paths = [DATA / 'structure' / scale / f'{a}_audience_128.csv' for a in ARMS]
    if not all(f.is_file() for f in paths):
        return
    rows = pd.concat([pd.read_csv(f) for f in paths])
    rows = rows[rows.norm == 'context_rate']
    stats = rows.groupby(['model', 'coverage'])[['crossing', 'null_crossing']].mean().reset_index()
    fig, ax = figure('Feature audiences overlap on held-out text',
                     'Fraction of partially overlapping feature pairs',
                     'Required fraction of feature activation covered')
    for arm in ARMS:
        r = stats[stats.model == arm].sort_values('coverage')
        ax.plot(r.coverage, r.crossing, 'o-', color=COLORS[arm], lw=1.45, ms=4, label=LABEL[arm])
        ax.plot(r.coverage, r.null_crossing, '--', color=COLORS[arm], lw=1.35)
    ax.set(xticks=[.50, .80, .95], ylim=(0, 1.02))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    pct(ax)
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([0],[0],color=GRAY,linestyle='--'))
    ax.legend(h,l+['Random audiences of equal size'], frameon=False, fontsize=8)
    write(fig, 'fig03b_audience_crossing')


def pca_plot(scale, method):
    paths = [DATA / 'structure' / scale / f'{a}_pca_{method}.csv' for a in ARMS]
    if not all(f.is_file() for f in paths):
        return
    frame = pd.concat([pd.read_csv(p) for p in paths])
    for arm in ARMS:
        fig, ax = figure(f'Reconstruction geometry in {LABEL[arm]}',
                         'Fraction of held-out centered energy', 'Dimensions per group')
        for name, label, color, line in [
            ('observed','Feature-group PCA',COLORS[arm],'-'),
            ('random','PCA of matched random groups','#b78559','--'),
            ('global','Shared global PCA basis',GRAY,':')]:
            r = frame[(frame.model==arm)&(frame.scheme==name)].sort_values('rank')
            x = r['rank'].to_numpy()
            ax.plot(x, r.retained.to_numpy(), ls=line, marker='o', ms=3, lw=1.4, color=color, label=label)
            ax.fill_between(x, r.lo.to_numpy(), r.hi.to_numpy(), color=color, alpha=.12, linewidth=0)
        ax.axhline(.9, color='#9aa3aa', linewidth=.8)
        ax.text(.03,.845,'90% retained',transform=ax.transAxes,fontsize=7.5,color=GRAY)
        ax.set_xscale('log', base=2)
        ax.set_xticks([8,16,32,64,128,256,512,768], labels=[8,16,32,64,128,256,512,768])
        ax.set_ylim(0, 1.07)
        pct(ax)
        ax.legend(frameon=False,loc='lower right',fontsize=8)
        write(fig,f'fig02_{arm}_conditional_rank')


def cross_moment_plot(scale, method):
    path = DATA / 'structure' / scale / 'block_cross_moments.csv'
    if not path.is_file():
        return
    table = pd.read_csv(path)
    table = table[table.method == method]
    fig, ax = figure('Cross-group second moments on held-out activations',
                     'Normalized off-block Frobenius norm')
    for i, arm in enumerate(ARMS):
        rows = table[table.model == arm]
        jitter = np.linspace(-.075,.075,len(rows))
        y, z = rows.position_shuffle_mean.to_numpy(), rows.relative_cross_moment.to_numpy()
        ax.plot([2*i+jitter,2*i+1+jitter],[y,z],color=COLORS[arm],alpha=.18,lw=.65)
        ax.scatter(2*i+jitter,y,edgecolors=COLORS[arm],facecolors='white',s=13)
        ax.scatter(2*i+1+jitter,z,color=COLORS[arm],s=13)
        ax.plot([2*i,2*i+1],[np.median(y),np.median(z)],color=COLORS[arm],lw=2)
    ax.set_xticks(range(4),labels=['Shuffled','Observed']*2)
    ax.text(.21,-.19,LABEL['qwen3'],transform=ax.transAxes,ha='center',color=COLORS['qwen3'])
    ax.text(.79,-.19,LABEL['qwen35'],transform=ax.transAxes,ha='center',color=COLORS['qwen35'])
    write(fig,'fig08_cross_group_second_moments')


def scaling_plot(scales, method):
    columns = []
    for scale in scales:
        scores = coverage_table(scale)
        if scores.empty:
            continue
        config = DATA / 'routing' / scale / 'qwen3_fit.json'
        if not config.is_file():
            continue
        import json
        n = json.loads(config.read_text())['build_documents']
        mask = ((scores.method == method) & (scores.k == 2) & (scores.metric == 'energy')
                & (scores.control == 'hidden_minus_membership'))
        matched = scores[mask].assign(build_documents=n)
        if scale == 'pilot' and not matched.tail_set.eq('frozen').any():
            matched = pd.concat([matched, matched[matched.tail_set.eq('refit')].assign(tail_set='frozen')])
        columns.append(matched)
    if len(columns) < 2:
        return
    scores = pd.concat(columns, ignore_index=True)
    fig, ax = figure('Tail coverage gain as the discovery set grows',
                     'Gain vs matched shuffle (pp)',
                     'Discovery documents')
    for arm in ARMS:
        for tail_set, line, marker, caption in [('refit','-','o','updated tail'), ('frozen','--','s','fixed tail')]:
            r = scores[(scores.model == arm) & (scores.tail_set == tail_set)].sort_values('build_documents')
            if r.empty:
                continue
            ax.errorbar(r.build_documents, 100*r.score,
                        yerr=np.maximum(0,100*np.vstack([r.score-r.ci_low,r.ci_high-r.score])),
                        marker=marker, color=COLORS[arm], ls=line, capsize=2, lw=1.2, ms=4,
                        label=f'{LABEL[arm]}, {caption}')
    ax.set_xscale('log')
    counts = np.unique(scores.build_documents)
    ax.set_xticks(counts, labels=[f'{n:,}' for n in counts])
    ax.axhline(0,color=GRAY,lw=.8)
    ax.legend(frameon=False,fontsize=7.5,ncol=2)
    write(fig, 'fig07_document_scale_robustness')


def rarity_plot():
    paths = [DATA / 'routing' / 'scale_8192' / 'fresh_independent' / f'{a}_rarity_refit.csv'
             for a in ARMS]
    if not all(p.is_file() for p in paths):
        return
    rows = pd.concat([pd.read_csv(p) for p in paths])
    rows = rows[(rows.k==2)&(rows.discovery_hit_rate_quartile==1)&
                (rows.control=='hidden_minus_membership')&rows.method.isin(['token_ppmi','token_ppmi_doc'])]
    if len(rows) != 4:
        return
    fig, ax = figure('Coverage gain for the least frequent groups',
                     'Gain vs matched shuffle (pp)')
    for i, arm in enumerate(ARMS):
        r = rows[rows.model == arm].set_index('method').loc[['token_ppmi','token_ppmi_doc']]
        x = np.arange(len(r)) + (-.14 if i == 0 else .14)
        center = r.coverage.to_numpy()
        ax.errorbar(x,100*center,yerr=np.maximum(0,100*np.vstack([center-r.ci_low,r.ci_high-center])),
                    fmt='o',color=COLORS[arm],lw=1.4,capsize=3,label=LABEL[arm])
    ax.set_xticks([0,1],['Same-token attachment','Document attachment'])
    ax.axhline(0,color=GRAY,lw=.8)
    ax.legend(frameon=False,fontsize=8)
    write(fig,'fig09_rarest_quartile')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scale')
    parser.add_argument('--method', default='token_ppmi_doc')
    args = parser.parse_args()
    available = sorted((s.name for s in (DATA / 'frequency').glob('*')
                        if (s / 'rank_frequency.csv').is_file()), key=sort_scale)
    scale = args.scale or (available[-1] if available else None)
    if scale:
        frequency(scale, args.method)
        coverage_plot(scale, args.method)
        stability_plot(scale)
        audience_plot(scale)
        pca_plot(scale, args.method)
        cross_moment_plot(scale, args.method)
    grouped = sorted((p.name for p in (DATA / 'routing').glob('*')
                      if (p.name == 'pilot' or re.fullmatch(r'scale_[0-9]+',p.name))
                      and (p/'qwen3_coverage.csv').is_file()),
                     key=sort_scale)
    scaling_plot(grouped, args.method)
    rarity_plot()


if __name__ == '__main__':
    main()
