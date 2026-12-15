"""Render the raw SVD spectrum and the layer-by-layer leading energy share."""

import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from render import BLUE, GREY, INK, OUT, PANEL


SOURCE = PANEL / 'uncentered_svd'
OUTPUT = OUT / 'uncentered_svd'


def finish(fig, ax, title, caption, name):
    fig.suptitle(title, fontsize=15, weight='semibold', color=INK)
    ax.spines[['right', 'top']].set_visible(False)
    ax.grid(alpha=.22, color=GREY)
    fig.supxlabel(caption, fontsize=8.5, color=GREY)
    target = OUTPUT / name
    fig.savefig(target.with_suffix('.pdf'), metadata={'Title': title})
    fig.savefig(target.with_suffix('.png'), dpi=350, facecolor='white')
    plt.close(fig)


def plot_spectrum(raw, summary):
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout='constrained')
    for layer, color, style in [(3, '#ad5523', '-.'), (11, '#217761', '--'), (23, BLUE, '-')]:
        data = raw[raw.layer == layer].sort_values('rank')
        normalized = data.sigma.to_numpy() / np.linalg.norm(data.sigma)
        fraction = summary.loc[layer, 'raw_top1_energy']
        np.testing.assert_allclose(normalized[0]**2, fraction, rtol=1e-10)
        ax.loglog(data['rank'], normalized, style, color=color, linewidth=2,
                  label=f'L{layer}  ·  {fraction:.1%} energy in rank 1')
        ax.scatter(1, normalized[0], color=color, s=24, zorder=4)
    ax.set(xlabel='Singular value rank', ylabel=r'Singular value / $\|X\|_F$')
    ax.legend(frameon=False, fontsize=9, loc='upper right')
    finish(fig, ax, 'Uncentered SVD of attention outputs',
           'Qwen3.5-2B-Base · 1,310,720 tokens · three full-attention layers', 'attention_output_raw_svd')


def plot_layers(summary):
    fig, ax = plt.subplots(figsize=(8, 4.3), layout='constrained')
    summary = summary.sort_index()
    rank1 = summary.raw_top1_energy.to_numpy()
    centered = summary.centered_top1_energy.to_numpy()
    layer = summary.index.to_numpy()
    full = summary.layer_type == 'full_attention'
    ax.plot(layer, rank1, 'o-', ms=3, lw=2, color=BLUE, label='Uncentered SVD · share of energy')
    ax.scatter(layer[full], rank1[full], s=45, edgecolor=BLUE, linewidth=1.4,
               facecolor='white', label='Full-attention layers', zorder=4)
    ax.plot(layer, centered, 's--', ms=3, lw=1.5, color='#ad5523', label='Centered SVD · share of variance')
    ymax = max(rank1.max(), centered.max())
    ax.set(xticks=[*range(0, 24, 2), 23], xlim=(-.45, 23.45), ylim=(0, min(1.03, ymax+.18)),
           xlabel='Layer index (zero based)', ylabel='Share captured by the first direction')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, ncol=2, fontsize=8.3, loc='upper center')
    finish(fig, ax, 'How dominant is the first direction by layer?',
           'Qwen3.5-2B-Base · 24 attention / mixer outputs · pre-residual branch outputs', 'attention_output_top1_by_layer')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    data = pd.read_csv(SOURCE/'spectrum.csv')
    summary = pd.read_csv(SOURCE/'layer_summary.csv', index_col='layer')
    assert len(summary) == 72 and summary.groupby('site').size().eq(24).all()
    attention = summary[summary.site == 'attention_out']
    raw = data[(data.site == 'attention_out') & (data['mode'] == 'uncentered')]
    plot_spectrum(raw, attention)
    plot_layers(attention)
    shutil.copy2(SOURCE/'layer_summary.csv', OUTPUT/'layer_summary.csv')


if __name__ == '__main__':
    main()
