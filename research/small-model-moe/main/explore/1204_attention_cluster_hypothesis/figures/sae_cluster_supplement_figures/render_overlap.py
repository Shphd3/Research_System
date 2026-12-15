"""Summarize energy-dominant overlap on CPU and render the audited CSV records."""
import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
DOC_WIDTH = 64
CASES = ('qwen3', 'qwen35')
COUNTS = (8, 32)
TIERS = ('high_high', 'low_low', 'high_low')
MEASURES = ('or', 'energy_ge10', 'cover80')
RAW_PAIR = '05_overlap_pairs.csv'
TIER_SUMMARY = '05_overlap_pair_summary.csv'
COUNTS_SUMMARY = '05_overlap_summary.csv'


def read_csv(name):
    with (OUT / name).open(newline='') as source:
        return list(csv.DictReader(source))


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def activation_summary(prefix, active, dominant, minimum, eligible):
    active_count = active.sum(axis=1)
    dominant_count = dominant.sum(axis=1)
    assert active.shape == dominant.shape and len(active) == len(minimum) == len(eligible)
    assert not np.any((~active) & dominant)
    assert np.array_equal(minimum == 0, ~eligible)
    assert not np.any((minimum != 255) & (minimum > active.shape[1]))
    rows = []
    for measure, values in zip(MEASURES, (active_count, dominant_count, minimum)):
        feasible = values != 255
        available = values[feasible]
        eligible_and_feasible = eligible & feasible
        rows.append(dict(**prefix, measure=measure, positions=len(values),
                         eligible_nonempty_positions=int(eligible.sum()),
                         feasible_positions=len(available), infeasible_positions=int((~feasible).sum()),
                         zero_positions=int((available == 0).sum()), total_clusters=int(available.sum()),
                         positions_ge2=int((available >= 2).sum()),
                         mean_clusters=float(available.mean()),
                         fraction_ge2=float((available >= 2).mean()),
                         eligible_mean_clusters=float(values[eligible_and_feasible].mean()),
                         eligible_fraction_ge2=float((values[eligible_and_feasible] >= 2).mean())))
    return rows


def classify(first, second, groups):
    q = groups // 4
    if max(first, second) <= q:
        return 'high_high'
    if min(first, second) > groups - q:
        return 'low_low'
    if min(first, second) <= q and max(first, second) > groups - q:
        return 'high_low'
    return 'other'


def overlap(prefix, hit, rank):
    n_positions, k = hit.shape
    assert n_positions % DOC_WIDTH == 0 and sorted(rank.tolist()) == list(range(1, k+1))
    n_docs = n_positions // DOC_WIDTH
    doc_hits = hit.reshape(n_docs, DOC_WIDTH, k).astype(np.float32)
    marginal_docs = doc_hits.sum(axis=1)
    joint_docs = doc_hits.transpose(0, 2, 1) @ doc_hits
    masses = marginal_docs.sum(0, dtype=np.int64)
    joints = joint_docs.sum(0, dtype=np.int64)
    assert np.array_equal(joints.diagonal(), masses)
    rows = []
    for a in range(k):
        for b in range(a+1,k):
            pa, pb = float(masses[a] / n_positions), float(masses[b] / n_positions)
            joint = float(joints[a,b] / n_positions)
            expected = pa * pb
            lift = joint / expected if expected > 0 else None
            dev = np.sqrt(pa * (1. - pa) * pb * (1. - pb))
            phi = float((joint-expected) / dev) if dev > 0 else None
            lo = hi = None
            # A delta-method interval for log-Lift with documents as sampling units.
            if lift is not None and lift > 0:
                influence = (joint_docs[:, a, b].astype(np.float64) / (joint * DOC_WIDTH)
                             - marginal_docs[:, a] / (pa * DOC_WIDTH)
                             - marginal_docs[:, b] / (pb * DOC_WIDTH) + 1.)
                se = float(influence.std(ddof=1) / np.sqrt(n_docs))
                lo, hi = float(lift * np.exp(-1.96 * se)), float(lift * np.exp(1.96 * se))
            rows.append(dict(**prefix, rank_a=int(rank[a]), rank_b=int(rank[b]),
                             group_a=a, group_b=b, pair_tier=classify(rank[a], rank[b], k),
                             positions=n_positions, documents=n_docs,
                             hits_a=int(masses[a]), hits_b=int(masses[b]),
                             hits_joint=int(joints[a,b]), p_a=pa, p_b=pb, p_joint=joint,
                             p_independent=expected, lift=lift, phi=phi,
                             lift_log_delta95_low=lo, lift_log_delta95_high=hi))
    return rows


def stratify(prefix, rows):
    results = []
    for tier in TIERS:
        selected = [r for r in rows if r['pair_tier'] == tier]
        valid = [r for r in selected if r['lift'] is not None]
        defined_phi = [r['phi'] for r in selected if r['phi'] is not None]
        lifts = [r['lift'] for r in valid]
        lo, med, hi = np.quantile(lifts, [.25, .5, .75]) if valid else (None, None, None)
        results.append(dict(**prefix, pair_tier=tier, pairs=len(selected), valid_lifts=len(lifts),
                            median_lift=med, lift_p25=lo, lift_p75=hi,
                            min_lift=min(lifts,default=None), max_lift=max(lifts,default=None),
                            median_phi=float(np.median(defined_phi)) if defined_phi else None,
                            pairs_lift_lt_0p7=sum(r['lift'] < .7 for r in valid),
                            pairs_lift_ge2=sum(r['lift'] >= 2 for r in valid),
                            pairs_lo_above_one=sum(r['lift_log_delta95_low'] is not None
                                                   and r['lift_log_delta95_low'] > 1 for r in valid),
                            pairs_hi_below_one=sum(r['lift_log_delta95_high'] is not None
                                                   and r['lift_log_delta95_high'] < 1 for r in valid)))
    return results


def measure(cache):
    summary, pairs, tiers = [], [], []
    for model in CASES:
        for groups in COUNTS:
            prefix = dict(model=model, groups=groups)
            with np.load(cache / f'{model}_groups{groups}_fresh.npz') as panel:
                active = panel['or_hit']
                dominant = panel['energy_hit']
                eligible = panel['eligible_nonempty']
                minimum = panel['min80']
                rank = panel['frequency_rank']
            assert active.shape == (16384*64, groups)
            summary.extend(activation_summary(prefix, active, dominant, minimum, eligible))
            panel_pairs = overlap(prefix, dominant, rank)
            pairs.extend(panel_pairs)
            tiers.extend(stratify(prefix, panel_pairs))
    write_csv(COUNTS_SUMMARY, summary)
    write_csv(RAW_PAIR, pairs)
    write_csv(TIER_SUMMARY, tiers)


def style_module():
    filename = OUT.parent / 'sae_cluster_paper_figures' / 'render.py'
    spec = importlib.util.spec_from_file_location('paper_style', filename)
    style = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(style)
    style.OUT = OUT
    style.plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9,'axes.labelsize':9,
                               'figure.titlesize':13,'axes.spines.top':False,'axes.spines.right':False,
                               'text.color':style.INK,'axes.labelcolor':style.INK,'xtick.color':style.INK,
                               'ytick.color':style.INK,'pdf.fonttype':42,'ps.fonttype':42,
                               'svg.fonttype':'none'})
    return style


def render():
    style = style_module()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter
    plt = style.plt
    title = 'Energy-dominant overlap of SAE clusters'
    fig, axes = plt.subplots(2, 2, figsize=(9.65, 6.25), layout='constrained')
    fig.suptitle(title, weight='semibold')

    groups_at = np.array([0., 1.52])
    offsets = np.array([-.335, 0., .335])
    top = {(row['model'], int(row['groups']), row['measure']): row for row in read_csv(COUNTS_SUMMARY)}
    means = [float(r['mean_clusters']) for r in top.values()]
    pairs = read_csv(RAW_PAIR)
    summaries = {(r['model'], int(r['groups']), r['pair_tier']): r for r in read_csv(TIER_SUMMARY)}
    lift_values = [float(r['lift']) for r in pairs if r['pair_tier'] in TIERS and r['lift']]
    # Positive Lift can use log spacing, with exact zero on a linear axis.
    use_log = min(lift_values) > 0 and max(lift_values) / min(lift_values) > 2
    bottom_colors = (style.BLUE, style.GREEN, style.ORANGE)
    axis_floor = max(0., min(lift_values)*.82) if use_log else 0.
    axis_ceiling = max(1.06, max(lift_values)*1.29)
    rng = np.random.default_rng(120406)

    top_styles = [
        ('Any feature (OR)', dict(facecolor='#d7dbe0')),
        ('Energy share ≥ 10%', dict(facecolor=style.BLUE)),
        ('Minimum to cover 80%', dict(facecolor=style.GREEN)),
    ]
    bottom_labels = ['High–high', 'Low–low', 'High–low']
    for j, model in enumerate(CASES):
        ax = axes[0,j]
        bm = axes[1,j]
        model_label = style.MODELS[model][0]
        ax.set_title(f'{chr(65+j)}  {model_label} | clusters per token', loc='left', weight='semibold')
        bm.set_title(f'{chr(67+j)}  {model_label} | pairwise Lift', loc='left', weight='semibold')
        for i, count in enumerate(COUNTS):
            at = groups_at[i] + offsets
            for x, measure_name, (_, bar_style) in zip(at, MEASURES, top_styles):
                row = top[model,count,measure_name]
                mean = float(row['mean_clusters'])
                ax.bar(x,mean,width=.255,zorder=3,**bar_style)
                ax.annotate(f'{mean:.2f}',(x,mean),xytext=(0,3),textcoords='offset points',
                            ha='center',va='bottom',fontsize=8)
            for x, tier, color in zip(at, TIERS, bottom_colors):
                row = summaries[model,count,tier]
                values = np.array([float(r['lift']) for r in pairs
                                   if (r['model'],int(r['groups']),r['pair_tier'])==(model,count,tier)
                                   and r['lift']])
                if not len(values):
                    continue
                median, q1, q3 = (float(row[key]) for key in ('median_lift','lift_p25','lift_p75'))
                if len(values) > 1:
                    bm.scatter(x+rng.uniform(-.091,.091,len(values)),values,s=8,color=color,alpha=.25,
                               edgecolors='none',zorder=3)
                bm.vlines(x,q1,q3,color=color,lw=1.25,zorder=4)
                bm.scatter(x,median,s=22,color=color,edgecolors='white',linewidths=.5,zorder=5)
        for a in (ax,bm):
            a.set_xticks(groups_at,['8 clusters','32 clusters'])
            a.set_xlim(-.68,2.2)
            a.grid(axis='y',alpha=.22)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(0,max(means)*1.20)
        if use_log:
            bm.set_yscale('log')
            ticks = [.03,.05,.10,.20,.50,.70,1,2,4,6,8,12,16]
            bm.yaxis.set_major_locator(FixedLocator([v for v in ticks if axis_floor <= v <= axis_ceiling]))
            bm.yaxis.set_minor_formatter(NullFormatter())
        bm.set_ylim(axis_floor,axis_ceiling)
        bm.yaxis.set_major_formatter(FuncFormatter(lambda value,_: f'{value:g}×'))
        bm.axhline(1.,color=style.GREY,ls='--',lw=.9,zorder=2)

    axes[0,0].set_ylabel('Mean clusters per held-out token')
    axes[1,0].set_ylabel('Joint hit / independent expectation')
    axes[0,1].legend(handles=[Patch(label=label,**details) for label,details in top_styles],
                     frameon=False,fontsize=7.6,loc='upper left')
    handles = [Line2D([0],[0],marker='o',ls='None',markersize=5,color=color,label=label)
               for color,label in zip(bottom_colors,bottom_labels)]
    handles += [Line2D([0],[0],color=style.GREY,ls='--',lw=.9,label='Independent (1×)'),
                Line2D([0],[0],color=style.GREY,marker='o',markersize=4,lw=1.25,label='Median and IQR')]
    fig.legend(handles=handles,loc='outside lower center',ncol=5,frameon=False,fontsize=8.1)
    style.save(fig,'05_energy_dominant_overlap',title)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache',type=Path,default=OUT/'.working')
    cli.add_argument('--render-only',action='store_true')
    args = cli.parse_args()
    if not args.render_only:
        measure(args.cache)
    render()
