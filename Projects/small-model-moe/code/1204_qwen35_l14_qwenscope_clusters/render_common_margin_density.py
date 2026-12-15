"""Show the held-out Common-induced margin as a histogram with the saved fit."""

import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import t

from fit_common_pair_margins import DESTINATION, SOURCE, design


def main():
    pairs = pd.read_csv(SOURCE / 'pairs.csv')
    split = pd.read_csv(DESTINATION / 'document_split.csv')
    test = pairs[pairs.policy == 'strong'].merge(split, on='doc', validate='many_to_one')
    test = test[test.split == 'heldout']
    values = test.delta.to_numpy()
    rows = json.loads((DESTINATION / 'parameters.json').read_text())
    fit = next(row['parameters'] for row in rows if row['policy'] == 'strong' and row['model'] == 'conditional_t')
    x, head = design(test, np.array(fit['center']), np.array(fit['scale']), True)
    location = x @ fit['location_coefficients']
    scale = np.exp(head @ fit['log_scale_coefficients'])
    width = .4
    edges = np.arange(-12, 36) * width
    left, right = edges[:-1], edges[1:]
    counts, _ = np.histogram(values, edges)
    model_cdf = np.array([t.cdf(z, fit['df'], loc=location, scale=scale).mean() for z in edges])
    forecast = np.diff(model_cdf)
    observed = counts / len(values)
    median = np.median(values)
    negative = np.mean(values < 0)
    positive = np.mean(values > 0)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout='constrained')
    fig.suptitle('How Common shifts the attention score margin', fontsize=15, weight='semibold')
    ax.set_title(f'Qwen3.5-2B · L15 · {len(values):,} held-out query–head pairs',
                 loc='left', fontsize=9.5, color='#606872', pad=8)
    ax.bar(left, observed, width=np.diff(edges), align='edge',
           color=np.where(left < 0, '#d6946e', '#5d8db1'), edgecolor='white', linewidth=.6, zorder=2)
    ax.plot((left + right) / 2, forecast, color='#173a5b', lw=2, label='Conditional Student t fit', zorder=3)
    ax.axvline(0, color='#606872', linestyle='--', alpha=.8, linewidth=1)
    ax.axvline(median, color='#173a5b', ymin=0, ymax=.89, linestyle=':', linewidth=1, zorder=4)
    ymax = max(observed.max(), forecast.max()) * 1.22
    ax.text(-.25, ymax*.93, f'{negative:.1%} weaker', ha='right', color='#8a431d', weight='semibold')
    ax.text(.25, ymax*.93, f'{positive:.1%} stronger', color='#173a5b', weight='semibold')
    ax.annotate(f'Median {median:+.2f}', xy=(median, observed.max() * .72),
                xytext=(5.6, ymax*.65), color='#173a5b', fontsize=9,
                arrowprops={'arrowstyle': '-', 'color': '#173a5b', 'lw': .8})
    ax.set(xlim=(edges[0], edges[-1]), ylim=(0, ymax),
           xlabel='Change in evidence minus competitor score (logits)', ylabel='Share per 0.4-logit bin')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y', color='#707784', alpha=.20)
    ax.spines[['right', 'top']].set_visible(False)
    ax.legend(loc='upper right', frameon=False, fontsize=8.5)
    outside = len(values) - counts.sum()
    fig.supxlabel(f'Bars: held-out data · strongest competitor without Common · {outside} pairs outside the display',
                  fontsize=8, color='#606872')
    target = DESTINATION / 'common_margin_density'
    fig.savefig(target.with_suffix('.png'), dpi=350, facecolor='white')
    fig.savefig(target.with_suffix('.pdf'), metadata={'Title': 'Common shifts the attention score margin'})
    plt.close(fig)
    pd.DataFrame(dict(left=left, right=right, count=counts, observed_share=observed,
                      fitted_share=forecast, total=len(values))).to_csv(target.with_suffix('.csv'), index=False)


if __name__ == '__main__':
    main()
