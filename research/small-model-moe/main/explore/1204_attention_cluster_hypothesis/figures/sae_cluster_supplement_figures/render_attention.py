"""Render the frozen Attention probe from its recorded estimates and intervals."""
import csv
import importlib.util
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
TEMPLATE = OUT.parent / 'sae_cluster_paper_figures' / 'render.py'
SOURCE = Path('/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/attention')
STEM = '06_attention_common_dominance'
spec = importlib.util.spec_from_file_location('sae_cluster_paper_style', TEMPLATE)
style = importlib.util.module_from_spec(spec)
exec(compile(TEMPLATE.read_bytes(), str(TEMPLATE), 'exec'), style.__dict__)

from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

# The plotting modules and the production style share the original constants and saver.
style.OUT = OUT
ROWS = {
    'A': [
        ('Common logit\nprojection', 'common_centered_logit_signed_projection', 'projection'),
        ('TV: remove\nCommon', 'common_remove_fixednorm__native_tv', 'fraction'),
        ('TV: matched\nrandom deletion', 'normmatched_remove__native_tv', 'fraction'),
        ('Specialized cross-\ncluster logit RMS', 'noncommon_cross_cluster_logit_rms_relative', 'fraction'),
    ],
    'B': [
        ('Native single\nsoftmax', 'native__repeat_rare20__prob_sum', 'probability'),
        ('Split softmax\n(frozen)', 'fitted_separate__repeat_rare20__prob_sum', 'probability'),
        ('Random-group\nsplit', 'random_separate__repeat_rare20__prob_sum', 'probability'),
        ('Remove Common', 'common_remove_fixednorm__repeat_rare20__prob_sum', 'probability'),
        ('Norm-matched\nrandom deletion', 'normmatched_remove__repeat_rare20__prob_sum', 'probability'),
    ],
    'support': [
        ('Common residual norm ratio', 'common_residual_norm_ratio', 'fraction'),
        ('Common centered logit RMS', 'common_centered_logit_rms_relative', 'fraction'),
        ('Common removal TV minus matched random TV', 'common_tv_minus_normmatched', 'paired_fraction_difference'),
        ('Common removal minus native retrieval', 'common_remove_fixednorm_minus_native__repeat_rare20__prob_sum',
         'paired_probability_difference'),
        ('Common removal minus matched deletion retrieval',
         'common_remove_fixednorm_minus_normmatched_remove__repeat_rare20__prob_sum', 'paired_probability_difference'),
        ('Split minus same scores with one softmax', 'fitted_separate_minus_fitted_one__repeat_rare20__prob_sum',
         'paired_probability_difference'),
        ('Split minus random-group split', 'fitted_separate_minus_random_separate__repeat_rare20__prob_sum',
         'paired_probability_difference'),
        ('Split minus native retrieval', 'fitted_separate_minus_native__repeat_rare20__prob_sum',
         'paired_probability_difference'),
    ],
}


def values():
    records = []
    for model, (name, _) in style.MODELS.items():
        score_file = SOURCE / f'{model}_score_results.csv'
        detail_file = SOURCE / f'{model}_details.json'
        with score_file.open(newline='') as stream:
            scored = {record['metric']: record for record in csv.DictReader(stream)}
        details = json.loads(detail_file.read_text())
        assert details['scored_documents'] == 16_384
        assert details['context_tokens'] == 64 and details['groups_total'] == 8
        for panel, conditions in ROWS.items():
            for label, metric, unit in conditions:
                row = scored[metric]
                assert row['model'] == model and float(row['lo']) <= float(row['estimate']) <= float(row['hi'])
                estimate = float(row['estimate'])
                display = {'fraction': f'{estimate:.1%}', 'projection': f'{estimate:.3f}',
                           'probability': f'{estimate:.2%}'}.get(unit, '')
                records.append(dict(panel=panel, model_display=name, label=label.replace('\n', ' '), unit=unit,
                                    figure_value=display, **row, input_file=str(score_file),
                                    details_file=str(detail_file), scored_documents=details['scored_documents'],
                                    context_tokens=details['context_tokens'], groups_total=details['groups_total'],
                                    max_selected_groups=details['groups_selected_at_most'],
                                    common_members=details['common_members']))
    with (OUT / f'{STEM}.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    return {(r['model'], r['metric']): r for r in records}


def render(records):
    style.plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9,'axes.labelsize':9,
                               'figure.titlesize':13,'axes.spines.top':False,'axes.spines.right':False,
                               'text.color':style.INK,'axes.labelcolor':style.INK,
                               'xtick.color':style.INK,'ytick.color':style.INK,
                               'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    title = 'Common-related attention scores and rare-context retrieval'
    fig, axes = style.plt.subplots(1, 2, figsize=(10.5, 4.3), layout='constrained')
    fig.suptitle(title, weight='semibold')
    colors = (style.BLUE, style.ORANGE)
    for ax, panel, title_suffix, centers in zip(
        axes, 'AB', ('Score and attention-weight diagnostics', 'Rare repeated-context retrieval'),
        ((0., 1.05, 1.73, 2.78), (0., 1., 2., 3., 4.))
    ):
        ax.set_title(f'{panel}  {title_suffix}', loc='left', weight='semibold')
        for center, (label, metric, _) in zip(centers, ROWS[panel]):
            for model, color, offset in zip(style.MODELS, colors, (-.16, .16)):
                row = records[model, metric]
                value, lo, hi = (float(row[key]) for key in ('estimate', 'lo', 'hi'))
                y = center + offset
                ax.barh(y, value, height=.265, color=color, zorder=3)
                ax.errorbar(value, y, xerr=((value-lo,), (hi-value,)), color=style.INK,
                            linewidth=.8, capsize=1.9, capthick=.75, fmt='none', zorder=4)
                ax.annotate(row['figure_value'], (hi, y), xytext=(4, 0), textcoords='offset points',
                            va='center', fontsize=8)
        ax.set_yticks(centers, [item[0] for item in ROWS[panel]])
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(centers[-1]+.54, -.54)
        ax.grid(axis='x', alpha=.22)
        if panel == 'A':
            ax.set(xlim=(0, 1.08), xticks=(0, .25, .50, .75, 1.), xlabel='Metric value (fraction)')
        else:
            ax.set(xlim=(0, .405), xticks=(0, .10, .20, .30, .40),
                   xlabel='Attention mass on matching earlier positions')
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    handles = [Patch(label=name, facecolor=color)
               for (name, _), color in zip(style.MODELS.values(), colors)]
    fig.legend(handles=handles, loc='outside lower center', ncol=2, frameon=False, fontsize=8.1)
    style.save(fig, STEM, title)


if __name__ == '__main__':
    render(values())
