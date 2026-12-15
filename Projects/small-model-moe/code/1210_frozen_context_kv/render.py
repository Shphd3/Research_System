"""Render standalone figures from the frozen run's measured CSVs."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


INK = '#17263a'
GRAY = '#64748b'
TEAL = '#007b76'
BLUE = '#295dcc'
ORANGE = '#af5629'


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def finish(fig, target):
    fig.savefig(target.with_suffix('.svg'), bbox_inches='tight', pad_inches=.12)
    fig.savefig(target.with_suffix('.png'), dpi=300, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)


def plot_readouts(run, out):
    natural = read(run / 'natural/readouts.csv')
    proof = read(run / 'proofwriter/proofwriter_by_layer.csv')
    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout='constrained')
    for task, label, color, style in (
        ('lexical', 'Current token identity (12 labels)', TEAL, '-'),
        ('category_fixed_the', 'Source category at a fixed "the" (8 labels)', BLUE, '-'),
    ):
        points = [row for row in natural if row['task'] == task and row['state'] != 'bag']
        ax.plot([int(row['state']) for row in points], [100 * float(row['balanced_accuracy']) for row in points],
                linestyle=style, color=color, label=label, lw=2.2)
    x = [int(row['state']) for row in proof]
    mean, lo, hi = ([100 * float(row[c]) for row in proof] for c in ('edge_bacc', 'edge_lo', 'edge_hi'))
    ax.fill_between(x, lo, hi, color=ORANGE, alpha=.12)
    ax.plot(x, mean, lw=2, color=ORANGE, label='Premise edge vs. distance-matched non-edge')
    ax.set(xlabel='Completed Transformer blocks (0 = embedding)', ylabel='Balanced accuracy (%)',
           xlim=(0, 28), ylim=(0, 104), xticks=np.arange(0, 29, 4),
           title='Information that can be read at each depth')
    ax.legend(loc='lower right', frameon=False, fontsize=8.5)
    finish(fig, out / 'layer_readouts')


def plot_pooling(run, out):
    rows = [r for r in read(run / 'natural/frozen_nll.csv') if r['block_width'] == '4']
    layers = sorted({int(r['layer']) for r in rows})
    fig, ax = plt.subplots(figsize=(7.5, 3.2), layout='constrained')
    ax.axhline(0, color=GRAY, lw=1, ls='--')
    for offset, mode, color, marker in ((-.19, 'K', TEAL, 'o'), (0, 'V', BLUE, 's'), (.19, 'KV', ORANGE, '^')):
        by_mode = [r for r in rows if r['mode'] == mode]
        est, lo, hi = (np.array([float(r[key]) for r in by_mode])
                       for key in ('delta_vs_replay', 'replay_lo', 'replay_hi'))
        x = np.array([layers.index(int(r['layer'])) for r in by_mode]) + offset
        ax.errorbar(x, est, yerr=[est - lo, hi - est], fmt=marker, ms=6, color=color,
                    capsize=3, lw=1.4, label=f'{mode} pooling')
    ax.set(xticks=np.arange(len(layers)), xticklabels=[f'L{layer}' for layer in layers],
           xlabel='Single perturbed layer (0-based)', ylabel='Change in NLL (nats/token)',
           xlim=(-.45, len(layers) - .55), title='Pooling four past tokens affects different layers differently')
    ax.legend(loc='upper right', frameon=False, ncol=3, fontsize=8.5)
    finish(fig, out / 'kv_pooling_nll')


def plot_retrieval(run, out):
    rows = {r['method']: r for source in ('retrieval/retrieval.csv', 'key_alignment/readout.csv')
            for r in read(run / source)}
    methods = (
        ('deep_Q_middle_L13_K', 'L13 Key, direct', GRAY),
        ('L13_position_shuffle', 'L13 Key, position-matched shuffle', GRAY),
        ('L13_aligned', 'L13 Key, coordinate mapping', TEAL),
        ('semantic_then_native_fine', 'Semantic group + shallow read', ORANGE),
        ('best_fixed_then_native_fine', 'Position group + shallow read', GRAY),
        ('predicted_region_then_deep_fine', 'Semantic group + deep read', ORANGE),
        ('native_best_flat', 'Native deep read, four candidates', BLUE),
        ('gold_region_then_deep_fine', 'Gold region + deep read', TEAL),
    )
    fig, ax = plt.subplots(figsize=(7.6, 4.3), layout='constrained')
    ax.axvline(25, color=GRAY, lw=.9, ls='--')
    for i, (key, _, color) in enumerate(methods):
        row = rows[key]
        est, lo, hi = (100 * float(row[k]) for k in ('accuracy', 'lo', 'hi'))
        ax.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt='o', ms=6, color=color, capsize=3, lw=1.6)
    ax.set(yticks=range(len(methods)), yticklabels=[label for _, label, _ in methods],
           xlabel='Exact source retrieval (%)', xlim=(15, 102),
           title='Correct context helps when the fine read can find the evidence')
    ax.invert_yaxis()
    finish(fig, out / 'context_retrieval')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': INK,
                         'axes.titlecolor': INK, 'axes.titleweight': 'bold', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'axes.axisbelow': True, 'grid.color': '#e4ebf2', 'grid.linewidth': .75,
                         'svg.fonttype': 'none'})
    plot_readouts(args.run, args.output)
    plot_pooling(args.run, args.output)
    plot_retrieval(args.run, args.output)
