"""Plot the relative hit rates of discovery-ranked SAE clusters."""

import argparse
import csv
from pathlib import Path
import textwrap

import numpy as np

from cluster_config import FIGURES, RECORD
from render_decoder_rank import paper_style


def read_affinity(path):
    with path.open(newline='') as stream:
        return [row for row in csv.DictReader(stream) if row['tier'] in ('high', 'low')]


def affinity_matrix(rows, groups):
    rows = [row for row in rows if int(row['groups']) == groups]
    ranks = sorted({int(row['rank']) for row in rows})
    assert len(ranks) == groups // 2
    categories = list(dict.fromkeys(row['category'] for row in rows))
    index = {(row['category'], int(row['rank'])): row for row in rows}
    assert len(index) == len(rows) == len(categories) * len(ranks)
    matrix = np.full((len(categories), len(ranks)), np.nan)
    for i, category in enumerate(categories):
        for j, rank in enumerate(ranks):
            row = index[category, rank]
            if int(row['tokens']) and row['lift'] and int(row['documents']) >= 100:
                matrix[i, j] = float(row['lift'])
    return ranks, categories, matrix


def render(input_dir, output_dir):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.ticker import FuncFormatter

    style = paper_style()
    panels = []
    for name in ('domain', 'surface'):
        rows = read_affinity(input_dir / f'{name}_affinity.csv')
        panels.extend(affinity_matrix(rows, groups) for groups in (8, 32))
        assert panels[-2][1] == panels[-1][1]
    row_sizes = [len(panels[i][1]) for i in (0, 2)]
    figure, axes = style.plt.subplots(
        2, 2, figsize=(11.3, max(5.2, 2.3 + .33 * sum(row_sizes))), layout='constrained',
        gridspec_kw={'width_ratios': [1, 2.2], 'height_ratios': row_sizes},
    )
    title = 'Where high- and low-frequency SAE clusters activate'
    figure.suptitle(title + '\nQwen3.5-2B-Base · L14 SAE · gray = fewer than 100 documents',
                    weight='semibold', linespacing=1.4)
    cmap = LinearSegmentedColormap.from_list('enrichment', [style.ORANGE, '#fbfbfc', style.BLUE])
    cmap.set_bad('#e6ebf0')
    valid_logs = np.concatenate([np.log2(matrix[np.isfinite(matrix) & (matrix > 0)])
                                 for _, _, matrix in panels])
    cap = int(np.clip(np.ceil(np.quantile(np.abs(valid_logs), .95)), 2, 4))
    norm = Normalize(-cap, cap, clip=True)
    for i, (axis, (ranks, categories, matrix)) in enumerate(zip(axes.flat, panels)):
        x, y = np.arange(len(ranks) + 1), np.arange(len(categories) + 1)
        colors = np.log2(np.maximum(matrix, 2. ** -cap))
        mesh = axis.pcolormesh(x, y, np.ma.masked_invalid(colors), cmap=cmap, norm=norm,
                               edgecolors='white', linewidth=.35, antialiased=True)
        axis.axvline(len(ranks) / 2, color=style.GREY, linewidth=1)
        for row, col in np.ndindex(matrix.shape):
            lift = matrix[row, col]
            if np.isfinite(lift):
                label = '<0.1' if 0 < lift < .1 else f'{lift:.1f}'
                color = 'white' if abs(colors[row, col]) >= .78 * cap else style.INK
                axis.text(col + .5, row + .5, label, ha='center', va='center', fontsize=6.6, color=color)
        axis.set(xlim=(0, len(ranks)), ylim=(len(categories), 0),
                 xticks=x[:-1] + .5, xticklabels=ranks, yticks=y[:-1] + .5)
        labels = [textwrap.fill(category.replace('_', ' '), width=24) for category in categories]
        axis.set_yticklabels(labels if i % 2 == 0 else [], fontsize=7.4)
        axis.tick_params(length=0, labelsize=7.4)
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_title(f'{"ABCD"[i]}  {8 if i % 2 == 0 else 32} clusters · '
                       f'{"text domain" if i < 2 else "token type"}', loc='left', weight='semibold')
        axis.set_xlabel('High-frequency ranks    |    Low-frequency ranks', fontsize=7.8)
    cbar = figure.colorbar(mesh, ax=axes, location='bottom', shrink=.49, pad=.065, aspect=28,
                          extend='both', ticks=np.arange(-cap, cap + 1))
    cbar.solids.set_rasterized(False)
    cbar.ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{2. ** value:g}×'))
    cbar.set_label('Category hit rate / corpus hit rate (same cluster)', fontsize=8.8)
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ('pdf', 'png'):
        figure.savefig(output_dir / f'06_token_domain_affinity.{suffix}', dpi=350, facecolor='white',
                       metadata={'Title': title})
    style.plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=RECORD / 'token_domain')
    parser.add_argument('--output', type=Path, default=FIGURES)
    args = parser.parse_args()
    render(args.input, args.output)


if __name__ == '__main__':
    main()
