"""Render the frozen decoder-direction spectra for both grouping scales."""

import ast
import csv
import importlib.util
import sys

import numpy as np

from cluster_config import FIGURES, RECORD, TEMPLATE


def paper_style():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('paper_style', TEMPLATE)
    style = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(style)
    settings = next(node.args[0] for node in ast.walk(ast.parse(TEMPLATE.read_text()))
                    if isinstance(node, ast.Call) and ast.unparse(node.func) == 'plt.rcParams.update')
    style.plt.rcParams.update({ast.literal_eval(key): getattr(style, value.id) if isinstance(value, ast.Name)
                               else ast.literal_eval(value) for key, value in zip(settings.keys, settings.values)})
    return style


def main():
    style = paper_style()
    plt = style.plt
    with (RECORD / 'decoder_rank' / 'decoder_rank_by_group.csv').open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['method'] == 'uncentered_svd']

    title = 'Within-cluster decoder dimensions at 90% energy'
    figure, axes = plt.subplots(2, 2, figsize=(11.4, 8.6), layout='constrained',
                               gridspec_kw={'height_ratios': [4.7, 16], 'wspace': .09})
    figure.suptitle(title + '\nQwen3.5-2B-Base · L14 SAE · rank ceiling = min(features, 2,048)',
                    weight='semibold', linespacing=1.45)
    observed_style = dict(facecolor=style.BLUE)
    matched_style = dict(facecolor='#e6ebf0', edgecolor=style.BLUE, linewidth=.55, hatch='///')

    for pair, count in zip(axes, (8, 32)):
        data = sorted((row for row in rows if int(row['groups']) == count),
                      key=lambda row: int(row['group_id']))
        assert len(data) == count
        half = count // 2
        for ax, panel, chunk in zip(pair, ('A', 'B') if count == 8 else ('C', 'D'),
                                    (data[:half], data[half:])):
            ceiling = np.array([int(row['rank_ceiling']) for row in chunk])
            assert np.array_equal(ceiling, [min(int(row['features']), 2048) for row in chunk])
            observed = np.array([int(row['observed_r90']) for row in chunk])
            matched = np.array([float(row['matched_median_r90']) for row in chunk])
            assert np.all(observed <= ceiling) and np.all(matched <= ceiling)
            y = np.arange(half)
            ax.set_title(f"{panel}  {count} clusters · IDs {chunk[0]['group_id']}–{chunk[-1]['group_id']}",
                         loc='left', weight='semibold', pad=8)
            ax.set_axisbelow(True)
            for dims, offset, appearance in (
                (observed, -.18, observed_style),
                (matched, .18, matched_style),
            ):
                fractions = dims / ceiling
                ax.barh(y + offset, fractions, height=.29, **appearance)
                for center, fraction, value in zip(y, fractions, dims):
                    ax.text(fraction + .018, center + offset, f'{value:,.1f}'.removesuffix('.0') + f'  ({fraction:.1%})',
                            fontsize=7.3, va='center', color=style.INK)
            ax.set(xlim=(0, 1.03), ylim=(half - .48, -.52), yticks=y,
                   yticklabels=[f"ID {int(row['group_id']):02d} · {limit:,}" for row, limit in zip(chunk, ceiling)],
                   xticks=np.linspace(0, 1, 6))
            ax.tick_params(axis='y', length=0, pad=6)
            ax.xaxis.set_major_formatter(style.PercentFormatter(1, decimals=0))
            ax.grid(axis='x', color=style.GREY, alpha=.19)
            if count == 32:
                ax.set_xlabel('Share of the cluster rank ceiling')
    handles = [style.Patch(label=label, **appearance) for label, appearance in (
        ('SAE cluster', observed_style),
        ('Matched random groups (median of 8)', matched_style),
    )]
    figure.legend(handles=handles, loc='outside lower center', ncol=2, frameon=False, fontsize=9)
    name = FIGURES / '05_decoder_direction_rank'
    figure.savefig(name.with_suffix('.pdf'), metadata={'Title': title, 'Subject': 'Uncentered decoder SVD'})
    figure.savefig(name.with_suffix('.png'), dpi=350, facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    main()
