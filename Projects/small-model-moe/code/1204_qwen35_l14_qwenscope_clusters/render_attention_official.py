"""Write the two-panel paper plot and its exact plotting data."""
import ast
import csv
import importlib.util
import json

import numpy as np

from cluster_config import FIGURES as OUT, RUN, TEMPLATE

SOURCE = RUN / 'attention'
STEM = '04_attention_score_comparison'
spec = importlib.util.spec_from_file_location('previous_paper_style', TEMPLATE)
style = importlib.util.module_from_spec(spec)
exec(compile(TEMPLATE.read_bytes(), str(TEMPLATE), 'exec'), style.__dict__)

from matplotlib.ticker import PercentFormatter


PARTS = [('Common-involved', 'common_involved'), ('Within-cluster', 'within_cluster'),
         ('Cross-cluster', 'cross_cluster'), ('Residual-involved', 'residual_involved')]
CONDITIONS = [('Native', 'native', style.BLUE), ('Split\nsoftmax', 'split_softmax', style.GREEN),
              ('Remove\nCommon', 'remove_common', style.ORANGE),
              ('Norm-matched\nrandom delete', 'norm_matched_delete', style.GREY)]


def load():
    path = SOURCE / 'qwen35_score_results.csv'
    meta = json.loads((SOURCE / 'qwen35_details.json').read_text())
    assert meta['scored_documents'] == 16384 and meta['context_tokens'] == 64 and meta['groups_total'] == 8
    with path.open(newline='') as source:
        data = {r['metric']: r for r in csv.DictReader(source)}
    rows = []
    for name, prefix in PARTS:
        for key, unit in [('rms_relative', 'fraction'), ('signed_projection', 'signed_coefficient')]:
            row = data[f'{prefix}_{key}']
            v = float(row['estimate'])
            display = f'{v:.1%}' if key == 'rms_relative' else f'{v:+.3f}'
            rows.append(dict(panel='A', label=name, unit=unit, figure_label=display, **row))
    for name, key, _ in CONDITIONS:
        row = data[f'{key}_correct_attention']
        rows.append(dict(panel='B', label=name.replace('\n', ' '), unit='fraction',
                         figure_label=f"{float(row['estimate']):.2%}", **row))
    file = OUT / f'{STEM}.csv'
    with file.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=(*rows[0].keys(), 'scored_docs', 'groups_total', 'source'))
        w.writeheader()
        for row in rows:
            assert float(row['lo']) <= float(row['estimate']) <= float(row['hi']), row
            w.writerow(dict(**row, scored_docs=meta['scored_documents'], groups_total=meta['groups_total'], source=str(path)))
    return {r['metric']: r for r in rows}, meta


def render(rows, meta):
    rc = next(n.args[0] for n in ast.walk(ast.parse(TEMPLATE.read_text()))
              if isinstance(n, ast.Call) and ast.unparse(n.func) == 'plt.rcParams.update')
    style.plt.rcParams.update({ast.literal_eval(k): getattr(style, v.id) if isinstance(v, ast.Name) else ast.literal_eval(v)
                               for k, v in zip(rc.keys, rc.values)})
    style.OUT = OUT
    title = 'Qwen3.5-2B-Base · L15 full attention with L14 Qwen-Scope SAE (32K)'
    fig, (left, right) = style.plt.subplots(1, 2, figsize=(10.5, 4.3), layout='constrained')
    fig.suptitle(title, weight='semibold')
    left.set_title('A  Native QK score decomposition', loc='left', weight='semibold')
    values = [float(rows[f'{key}_rms_relative']['estimate']) for _, key in PARTS]
    end = max(1., max(values) * 1.06)
    for y, (_, key) in enumerate(PARTS):
        row = rows[f'{key}_rms_relative']
        v, lo, hi = (float(row[k]) for k in ('estimate', 'lo', 'hi'))
        left.barh(y, v, color=style.BLUE, height=.48, zorder=3)
        left.errorbar(v, y, xerr=[[v-lo], [hi-v]], fmt='none', color=style.INK,
                      elinewidth=.75, capsize=1.5, zorder=4)
        left.annotate(row['figure_label'], (hi, y), xytext=(4, 0), textcoords='offset points',
                      va='center', fontsize=8)
        left.text(1.24*end, y, rows[f'{key}_signed_projection']['figure_label'], ha='center', va='center', fontsize=8.4)
    left.text(1.24*end, -.60, 'Signed\nprojection', ha='center', va='center', fontsize=7.5, color=style.GREY)
    stride = .25 if end <= 1.15 else .5
    left.set(xlim=(0, 1.44*end), ylim=(3.53, -.89), yticks=range(4), yticklabels=[x[0] for x in PARTS],
             xticks=np.arange(0, end+1e-6, stride), xlabel='Centered logit RMS / native RMS (%)')
    left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.tick_params(axis='y', length=0)
    left.grid(axis='x', alpha=.20)

    right.set_title('B  Rare repeated-context retrieval', loc='left', weight='semibold')
    heights = []
    for x, (_, key, color) in enumerate(CONDITIONS):
        row = rows[f'{key}_correct_attention']
        v, lo, hi = (float(row[k]) for k in ('estimate', 'lo', 'hi'))
        heights.append(hi)
        right.bar(x, v, color=color, width=.59, zorder=3)
        right.errorbar(x, v, yerr=[[v-lo], [hi-v]], fmt='none', color=style.INK,
                       elinewidth=.82, capsize=2.3, zorder=4)
        right.annotate(row['figure_label'], (x, hi), xytext=(0, 5), textcoords='offset points',
                       ha='center', va='bottom', fontsize=8.4)
    right.set(xlim=(-.55, 3.55), ylim=(0, min(1., 1.26*max(heights))),
              xticks=range(4), xticklabels=[x[0] for x in CONDITIONS],
              ylabel='Attention mass on correct earlier positions (%)',
              xlabel=f"{meta['rare_queries']:,} rare queries · 95% document intervals")
    right.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.grid(axis='y', alpha=.20)
    style.save(fig, STEM, title)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    render(*load())
