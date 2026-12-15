#!/usr/bin/env python3
"""Render the English, publication-resolution figures for the representation evidence."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


COLORS = {'blue': '#006FA6', 'orange': '#BA5015', 'gray': '#657583', 'green': '#15816D'}
FIVE_CONDITIONS = ('raw', 'centered', 'minus_pc1', 'minus_top_16', 'minus_rand_16')
CONDITION_NAMES = ('Raw', 'Centered', '−PC1', '−Top 16', '−Rand 16')


def load_series(specification):
    folder, layer = specification.rsplit(':', 1)
    layer = int(layer.removeprefix('L'))
    source = Path(folder) / 'representation_metrics.csv'
    with source.open() as stream:
        rows = [row for row in csv.DictReader(stream) if int(row['layer']) == layer]
    if not rows:
        raise ValueError(f'{source} has no rows for L{layer}')
    return rows


def rows_for(rows, metric, **qualifiers):
    return [row for row in rows if row['metric'] == metric and all(row.get(key, '') == str(value)
                                                                   for key, value in qualifiers.items())]


def first_row(rows, metric, **qualifiers):
    return next(iter(rows_for(rows, metric, **qualifiers)), None)


def format_panel(rows):
    first = rows[0]
    panel_names = {'proofwriter': 'ProofWriter', 'openthoughts': 'OpenThoughts', 'openthoughts114k': 'OpenThoughts'}
    dataset = panel_names.get(first['dataset'].lower().replace('-', ''), first['dataset'])
    return f"{dataset} · {first['model']} · L{int(first['layer'])}"


def value(row, key='estimate'):
    try:
        return float(row[key])
    except (TypeError, ValueError, KeyError):
        return np.nan


def add_series(ax, positions, rows, color, marker, linestyle='-', fill=True):
    estimates = [value(row) for row in rows]
    ax.plot(positions, estimates, color=color, marker=marker, markersize=4.2,
            markerfacecolor=color if fill else 'white', linewidth=1.2, linestyle=linestyle, zorder=3)
    for x, row in zip(positions, rows):
        low, high = value(row, 'ci_low'), value(row, 'ci_high')
        if np.isfinite(low) and np.isfinite(high):
            ax.vlines(x, low, high, color=color, alpha=0.75, linewidth=0.9, zorder=2)


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='both', length=3, width=0.6, color='#536371')
    ax.grid(axis='y', alpha=0.18, linewidth=0.6)
    ax.set_axisbelow(True)


def centered_note(ax, message):
    ax.text(0.5, 0.48, message, color=COLORS['gray'], ha='center', va='center', transform=ax.transAxes)


def readout_figure(series):
    fig, axes = plt.subplots(len(series), 3, figsize=(11.2, 2.45 * len(series) + 1.45),
                             squeeze=False, width_ratios=(1, 1, 0.43), layout='constrained')
    mod = dict(aggregation='mean', carrier='native', evaluation_domain='')
    conditions = np.arange(len(FIVE_CONDITIONS))
    for i, (rows, row_axes) in enumerate(zip(series, axes)):
        state, relation, error = row_axes
        state.set_ylabel(format_panel(rows), labelpad=11, fontsize=9)
        for ax, task in ((state, 'state'), (relation, 'relation')):
            match = {}
            if task == 'relation':
                match = {'match': 'exact'}
                if not rows_for(rows, 'relation_linear_bacc', **mod, **match):
                    match = {'match': 'caliper'}
                ax.axhline(.5, color='#87929A', linestyle=':', linewidth=0.9)
                coverage = first_row(rows, 'edge_match_coverage', **match)
                if coverage is not None:
                    label = 'exact' if match['match'] == 'exact' else 'near-distance sensitivity'
                    ax.text(0.03, 0.045, f"{label} · {coverage['n_eligible']}/{coverage['n_candidates']} true edges matched",
                            transform=ax.transAxes, fontsize=7.2, color=COLORS['gray'])
            linear = [first_row(rows, f'{task}_linear_bacc', **mod, **match, condition=name) for name in FIVE_CONDITIONS]
            purity = [first_row(rows, f'{task}_cluster_purity', **mod, **match, condition=name) for name in FIVE_CONDITIONS]
            if any(linear):
                add_series(ax, conditions - 0.07, linear, COLORS['blue'], 'o')
                add_series(ax, conditions + 0.07, purity, COLORS['orange'], 'D', linestyle='--', fill=False)
            else:
                centered_note(ax, 'Insufficient held-out support')
            ax.set_ylim(0, 1.04)
            ax.set_xticks(conditions, CONDITION_NAMES, fontsize=8)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_yticks((0, 0.25, 0.5, 0.75, 1))
            clean(ax)
        energy = first_row(rows, 'dictionary_error_fraction')
        if energy is not None and np.isfinite(value(energy)):
            estimate = value(energy)
            low, high = value(energy, 'ci_low'), value(energy, 'ci_high')
            error.barh(0, estimate, color=COLORS['green'], height=.46, alpha=.87)
            if np.isfinite(low) and np.isfinite(high):
                error.hlines(0, low, high, color='#21323F', linewidth=1.3)
            error.set_xlim(0, max(1, estimate, high if np.isfinite(high) else 0) * 1.04)
            dictionary = 'A22 CrossCoder' if energy['carrier'] == 'a22' else 'Qwen-Scope SAE'
            error.text(0.06, 0.79, f'{dictionary} · {estimate:.1%}', transform=error.transAxes, color='#21323F', fontsize=8.5)
            error.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            error.set_yticks([])
            clean(error)
        else:
            error.set_axis_off()
            centered_note(error, 'No matched dictionary')
        if i == 0:
            state.set_title('Local state operation', color='#21323F', fontsize=11, weight='semibold')
            relation.set_title('Dependency versus matched nonedge', color='#21323F', fontsize=11, weight='semibold')
            error.set_title('Dictionary residual', color='#21323F', fontsize=10, weight='semibold')
    fig.legend(handles=(Line2D([0], [0], marker='o', color=COLORS['blue'], label='Balanced linear accuracy'),
                        Line2D([0], [0], marker='D', markerfacecolor='white', color=COLORS['orange'], linestyle='--', label='Frozen cluster label accuracy')),
               loc='outside lower center', ncols=2, frameon=False, fontsize=9, title='95% task-family bootstrap intervals')
    fig.suptitle('Held-out readout after discovery-set PCA', fontsize=15, weight='semibold', color='#182B39')
    return fig


def main_h1(rows):
    options = rows_for(rows, 'effective_rank', aggregation='mean', carrier='native',
                       condition='minus_top_16', comparison='same_operation', evaluation_domain='')
    if not options:
        return None
    # Select by sample support only. Rank differences play no role in the figure choice.
    return max(options, key=lambda row: (int(row['n_domains']) >= 2, row['lexical_match'] == 'True',
                                         int(row['n_families']), row['operation']))


def reuse_figure(series):
    fig, axes = plt.subplots(len(series), 2, figsize=(11.2, 2.6 * len(series) + 1.65),
                             squeeze=False, width_ratios=(1, 1.2), layout='constrained')
    mod = dict(aggregation='mean', carrier='native', condition='minus_top_16', evaluation_domain='')
    positions = np.arange(4)
    for i, (rows, row_axes) in enumerate(zip(series, axes)):
        rank, reuse = row_axes
        rank.set_ylabel(format_panel(rows), labelpad=10, fontsize=9)
        core = main_h1(rows)
        if core is None:
            rank.set_yticks([])
            centered_note(rank, 'Fewer than six matched task families per operation')
        else:
            relations = ('same_operation', 'length_matched', 'lexical_matched')
            rank_rows = [first_row(rows, 'effective_rank', **mod, comparison=condition, operation=core['operation'])
                         for condition in relations]
            for pos, row, color in zip(positions, rank_rows, (COLORS['blue'], COLORS['gray'], COLORS['orange'])):
                add_series(rank, [pos], [row], color, 'o', linestyle='none')
            operation = core['operation'].replace('infer_', '').replace('_', ' ')
            match_label = '' if core['lexical_match'] == 'True' else ' · lexical tolerance missed'
            rank.text(0.035, 0.05, f"{operation} · {core['n_families']} families · {core['n_domains']} domains{match_label}",
                      transform=rank.transAxes, fontsize=7.3, color=COLORS['gray'])
            rank.set_ylim(bottom=0)
        rank.set_xticks(positions[:3], ('Same operation', 'Length control', 'Lexical control'), fontsize=8)
        rank.set_xlim(-.38, 2.38)
        state = first_row(rows, 'state_reuse', **mod)
        edge = first_row(rows, 'edge_reuse', **mod)
        two, three = [first_row(rows, 'path_novelty', **mod, hops=hop) for hop in (2, 3)]
        two_baseline, three_baseline = [first_row(rows, 'shuffle_novelty', **mod, hops=hop) for hop in (2, 3)]
        add_series(reuse, positions[:2], [state, edge], COLORS['blue'], 'o')
        add_series(reuse, positions[2:] - 0.07, [two, three], COLORS['orange'], 'D')
        add_series(reuse, positions[2:] + 0.07, [two_baseline, three_baseline], COLORS['gray'], 's', linestyle='--', fill=False)
        reuse.axvline(1.5, color='#A5AFB7', linestyle=':', linewidth=0.8)
        coverage = [first_row(rows, 'path_coverage', **mod, hops=hop) for hop in (2, 3)]
        for position, support in zip(positions[2:], coverage):
            if support is not None and support['distinct_discovery'] == '0':
                reuse.text(position, 0.48, 'No discovery\npaths', ha='center', va='center', fontsize=7,
                           color=COLORS['gray'])
        if any(coverage):
            eligibility = ' · '.join(f"{index}-hop {r['n_eligible']}/{r['n_candidates']}" for index, r in zip((2, 3), coverage) if r is not None)
            reuse.text(0.033, 0.045, f'Paths with supported edges · {eligibility}', transform=reuse.transAxes,
                       fontsize=7.1, color=COLORS['gray'])
        reuse.set_xticks(positions, ('1-node\nreuse', '1-edge\nreuse', '2-hop\nnovelty', '3-hop\nnovelty'), fontsize=8)
        reuse.set_xlim(-.33, 3.35)
        reuse.set_ylim(0, 1.06)
        reuse.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        reuse.set_yticks((0, 0.25, 0.5, 0.75, 1))
        clean(rank)
        clean(reuse)
        if i == 0:
            rank.set_title('Covariance effective rank', fontsize=11, weight='semibold', color='#21323F')
            reuse.set_title('Cross-family reuse and unseen ordered paths', fontsize=11, weight='semibold', color='#21323F')
    fig.legend(handles=(Line2D([0], [0], marker='o', color=COLORS['blue'], label='Discovery-cluster reuse'),
                        Line2D([0], [0], marker='D', color=COLORS['orange'], label='Unseen on discovery'),
                        Line2D([0], [0], marker='s', markerfacecolor='white', color=COLORS['gray'], linestyle='--', label='Distance-stratified shuffle')),
               loc='outside lower center', ncols=3, frameon=False, fontsize=9, title='95% task-family bootstrap intervals')
    fig.suptitle('Local rank and composition on held-out task families', fontsize=15, weight='semibold', color='#182B39')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--series', action='append', required=True, help='ANALYSIS_DIR:LAYER. Repeat in desired row order.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = [load_series(item) for item in args.series]
    args.output.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                         'savefig.facecolor': 'white', 'axes.spines.top': False})
    for stem, figure in (('fig1_pca_sae_relation_readout', readout_figure(source)),
                         ('fig2_h1_h2_reuse_vs_novelty', reuse_figure(source))):
        for extension in ('png', 'pdf'):
            filename = args.output / f'{stem}.{extension}'
            figure.savefig(filename, dpi=300)
        plt.close(figure)


if __name__ == '__main__':
    main()
