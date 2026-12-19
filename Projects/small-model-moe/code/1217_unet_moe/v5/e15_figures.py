"""Render E14d and E15 figures and recount loss-matched milestones."""
import argparse
import json
from pathlib import Path
import shutil

import meeting_figures as mf
import e6_figures as e6
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LM = '2841_base_01_rg_native'
MODES = dict(zip(e6.ARCHITECTURES, ('st', 'co', 'sp'), strict=True))
RATES = {'e14d1': 4e-5, 'e14d2': 1.6e-4, 'e14d3': 6.4e-4}
OBJECTIVES = {'e15a': 'Within tail', 'e15t': 'First targets', 'e15u': 'Unseen choice'}
BASE = 'e14d1'
MATCHED = (BASE, *OBJECTIVES)
SHORTLIST = (768, 896, 1024)
MIX_END = SHORTLIST[-1]
REVIEW = (1040, 1056, 1088)
COMMON_MARGIN = .005
THRESHOLDS = (.005, .01, .02, .04, .05)
CREDIT_BUCKETS = ('tail_first', 'common', 'tail_seen')
MILESTONE_BUCKETS = ('common', 'tail_first', 'tail_seen', 'all')
COMPONENTS = ('group_nll', 'status_nll', 'choice_nll')
NOVELTY_METRICS = ('nll', *COMPONENTS)
DEV_SOURCE = 'analysis/e14dsel/learning.csv'
COST_SOURCES = ('analysis/e14dcost/phases.csv', 'analysis/e15cost/phases.csv')
NOVELTY_SOURCES = ('analysis/e14dret/novelty.csv', 'analysis/e15ret/novelty.csv')


def run_modes(prefixes):
    return {prefix + suffix: mode for prefix in prefixes for mode, suffix in MODES.items()}


def learning_panel(frame, prefixes, *, expected_steps=None):
    """Bind each run to the same measured steps and evaluation support."""
    identities = run_modes(prefixes)
    rows = frame.loc[frame['run'].ne('pooled')]
    assert set(rows['run']) == set(identities)
    assert rows['lm'].eq(LM).all() and rows['n_models'].eq(1).all()
    assert rows['mode'].eq(rows['run'].map(identities)).all()
    steps = sorted(rows['step'].unique())
    assert steps[0] == 0 and tuple(step for step in steps if step > MIX_END) == REVIEW
    assert set(SHORTLIST) <= set(steps)
    if expected_steps is not None:
        assert len(steps) == expected_steps
    keys = pd.MultiIndex.from_product([identities, steps, e6.BUCKETS], names=['run', 'step', 'bucket'])
    indexed = rows.set_index(keys.names, verify_integrity=True)
    assert len(indexed) == len(keys)
    panel = indexed.loc[keys]
    starts = panel.xs(0, level='step')
    reference = starts.xs(next(iter(identities)), level='run')
    buckets = panel.index.get_level_values('bucket')
    np.testing.assert_array_equal(panel['n'], reference.loc[buckets, 'n'])
    np.testing.assert_array_equal(starts['nll'], reference.loc[starts.index.get_level_values('bucket'), 'nll'])
    mix = panel.index.get_level_values('step') <= MIX_END
    np.testing.assert_array_equal(panel.loc[mix, 'answers'], 4096 * panel.index.get_level_values('step')[mix])
    return panel


def last_three(panel):
    measured = panel.loc[panel.index.get_level_values('step').isin(SHORTLIST)]
    return measured['nll'].groupby(level=['run', 'bucket'], sort=False).mean().unstack('bucket')


def select_rates(panel):
    means = last_three(panel)
    rows = []
    for prefix, lr in RATES.items():
        for run, mode in run_modes((prefix,)).items():
            start = panel.at[(run, 0, 'common'), 'nll']
            common = means.at[run, 'common']
            rows.append(dict(run=run, mode=mode, rate_id=prefix, learning_rate=lr,
                             start_common_nll=start, common_nll_limit=start + COMMON_MARGIN,
                             mean_common_nll=common, mean_tail_first_nll=means.at[run, 'tail_first'],
                             eligible=common <= start + COMMON_MARGIN,
                             mean_steps='768,896,1024'))
    summary = pd.DataFrame(rows)
    eligible = summary.loc[summary['eligible']].sort_values(
        ['mean_tail_first_nll', 'mean_common_nll', 'learning_rate'])
    winners = eligible.drop_duplicates('mode')
    summary['selected'] = summary.index.isin(winners.index)
    return summary


def long_values(panel, selection):
    winners = selection.loc[selection['selected']].set_index('mode')['run']
    standard = winners['standard']
    rows = panel.reset_index()
    shown = rows['step'].le(MIX_END) & rows['bucket'].isin(('common', 'tail_first'))
    rows = rows.loc[shown, ['run', 'lm', 'mode', 'step', 'bucket', 'n', 'answers', 'nll']]
    rates = selection.set_index('run')['learning_rate']
    rows = rows.assign(learning_rate=rows['run'].map(rates), labels_million=rows['answers'] / 1e6,
                       source=DEV_SOURCE)
    raw = rows.loc[rows['mode'].eq('standard')]
    reference = raw.loc[raw['run'].eq(standard)].set_index(['step', 'bucket'])['nll']
    contrasts = rows.loc[rows['run'].isin(winners)].set_index(['step', 'bucket'])
    return raw, contrasts.assign(reference_run=standard, reference_nll=reference.reindex(contrasts.index),
                                 delta_mnat=1000 * (contrasts['nll'] - reference.reindex(contrasts.index))).reset_index()


def long_figure(panel, out):
    selection = select_rates(panel)
    assert set(selection.loc[selection['selected'], 'run']) == set(run_modes((BASE,)))
    raw, contrasts = long_values(panel, selection)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.5), sharex=True)
    fig.subplots_adjust(left=.105, right=.965, bottom=.105, top=.735, wspace=.32, hspace=.59)
    mf.heading(fig, 'Learning rate and key routing during mixed training',
               'Development set · Each marker is a measured checkpoint')
    rate_styles = dict(zip(RATES.values(), ((mf.SLATE, '-', 'o'), (mf.TEAL, '--', 's'),
                                          (mf.ORANGE, '-.', '^')), strict=True))
    rate_labels = ('4 × 10⁻⁵', '1.6 × 10⁻⁴', '6.4 × 10⁻⁴')
    handles = [Line2D([], [], color=color, ls=line, marker=marker, label=label)
               for (color, line, marker), label in zip(rate_styles.values(), rate_labels, strict=True)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.535, .834), ncol=3,
               frameon=False, title='Standard learning rate')
    for ax, bucket in zip(axes[0], ('common', 'tail_first'), strict=True):
        ax.set_title(e6.REVIEW_BUCKETS[bucket], fontsize=16, weight='bold', pad=12)
        ax.set_ylabel('Standard NLL (nat)')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=mf.GRID)
        selected = raw.loc[raw['bucket'].eq(bucket)]
        for lr, (color, line, marker) in rate_styles.items():
            rows = selected.loc[selected['learning_rate'].eq(lr)]
            ax.plot(rows['labels_million'], rows['nll'], color=color, ls=line, marker=marker, ms=4, lw=2)
    handles = [Line2D([], [], color=color, ls=line, marker=marker, label=label)
               for label, color, line, marker in e6.ARCHITECTURES.values()]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.535, .445), ncol=3, frameon=False)
    for ax, bucket in zip(axes[1], ('common', 'tail_first'), strict=True):
        ax.set(xlabel='Supervised training labels (millions)', ylabel='NLL vs. Standard (mnat)')
        e6.axis(ax)
        selected = contrasts.loc[contrasts['bucket'].eq(bucket)]
        for mode, (_, color, line, marker) in e6.ARCHITECTURES.items():
            rows = selected.loc[selected['mode'].eq(mode)]
            ax.plot(rows['labels_million'], rows['delta_mnat'], color=color, ls=line, marker=marker, ms=4, lw=2)
    mf.export(fig, out, '09_long', curves=raw, contrasts=contrasts,
              selection=selection.assign(source=DEV_SOURCE))


def matched_differences(values):
    """Subtract the original run of the same architecture in every column."""
    rows = []
    for prefix, objective in OBJECTIVES.items():
        for mode, suffix in MODES.items():
            run, reference = prefix + suffix, BASE + suffix
            actual, original = values.loc[run], values.loc[reference]
            for metric, difference in (actual - original).items():
                rows.append(dict(run=run, reference_run=reference, mode=mode, objective=objective,
                                 metric=metric, nll=actual[metric], reference_nll=original[metric],
                                 delta_mnat=1000 * difference))
    return pd.DataFrame(rows)


def novelty_values(frame, panel):
    identities = run_modes(MATCHED)
    keep = (frame['run'].isin(identities) & frame['stage'].eq('mix') & frame['step'].eq(MIX_END)
            & frame['bucket'].eq('tail_first'))
    indexed = frame.loc[keep].set_index('run', verify_integrity=True)
    assert set(indexed.index) == set(identities)
    indexed = indexed.loc[list(identities)]
    assert indexed['mode'].tolist() == list(identities.values()) and indexed['lm'].eq(LM).all()
    endpoint = panel.xs((MIX_END, 'tail_first'), level=('step', 'bucket')).loc[indexed.index]
    np.testing.assert_array_equal(indexed['n'], endpoint['n'])
    values = indexed[list(NOVELTY_METRICS)]
    np.testing.assert_allclose(values['nll'], endpoint['nll'], atol=2e-5, rtol=2e-6)
    np.testing.assert_allclose(values[list(COMPONENTS)].sum(axis=1), values['nll'], atol=2e-5, rtol=2e-6)
    differences = matched_differences(values)
    return differences.assign(n=differences['run'].map(indexed['n']), step=MIX_END, bucket='tail_first',
                              source=differences['run'].map(indexed['source']),
                              reference_source=differences['reference_run'].map(indexed['source']))


def heatmap(ax, table, columns, norm, colors, *, show_rows):
    order = pd.MultiIndex.from_product([OBJECTIVES.values(), MODES], names=['objective', 'mode'])
    values = table.pivot(index=['objective', 'mode'], columns='metric', values='delta_mnat').loc[order, list(columns)]
    image = ax.imshow(values.to_numpy(), cmap=colors, norm=norm, aspect='auto')
    ax.set_xticks(range(len(columns)), labels=list(columns.values()))
    ax.set_yticks(range(len(order)), labels=[f'{objective}  ·  {e6.ARCHITECTURES[mode][0]}'
                                              for objective, mode in order] if show_rows else [])
    ax.tick_params(axis='both', length=0, pad=8)
    for tick, (_, mode) in zip(ax.get_yticklabels(), order):
        tick.set_color(e6.ARCHITECTURES[mode][1])
    for boundary in (2.5, 5.5):
        ax.axhline(boundary, color='white', lw=3)
    for (row, column), value in np.ndenumerate(values.to_numpy()):
        color = 'white' if abs(norm(value) - .5) > .33 else mf.DARK
        ax.text(column, row, f'{value:+.2f}', ha='center', va='center', color=color, fontsize=13)
    return image


def credit_figure(panel, novelty, out):
    means = matched_differences(last_three(panel)[list(CREDIT_BUCKETS)])
    sources = panel.xs((0, 'all'), level=('step', 'bucket'))['source']
    means = means.assign(source=means['run'].map(sources), reference_source=means['reference_run'].map(sources),
                         mean_steps='768,896,1024')
    limit = max(float(means['delta_mnat'].abs().max()), float(novelty['delta_mnat'].abs().max()))
    norm = Normalize(-limit, limit)
    colors = LinearSegmentedColormap.from_list('nll_delta', [mf.TEAL, 'white', mf.ORANGE])
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.5, 8), gridspec_kw={'width_ratios': (3, 4)})
    fig.subplots_adjust(left=.245, right=.965, bottom=.20, top=.74, wspace=.13)
    mf.heading(fig, 'Effects of extra tail supervision', 'Each row compares with the original run of the same architecture')
    left.set_title('Mean of steps 768, 896 and 1,024', fontsize=15, weight='bold', pad=16)
    right.set_title('First mentions at step 1,024', fontsize=15, weight='bold', pad=16)
    image = heatmap(left, means, {'tail_first': 'Tail first\nmention', 'common': 'Common', 'tail_seen': 'Tail\nrepeated'},
                    norm, colors, show_rows=True)
    heatmap(right, novelty, {'nll': 'Total NLL', 'group_nll': 'Frequency\ngroup', 'status_nll': 'Seen\nstatus',
                             'choice_nll': 'Word choice\nwithin status'}, norm, colors, show_rows=False)
    bar = fig.colorbar(image, cax=fig.add_axes([.33, .081, .52, .019]), orientation='horizontal')
    bar.set_label('NLL difference (mnat) · Negative means lower loss')
    mf.export(fig, out, '10_credit', means=means, endpoint=novelty)


def confirmations(steps, nll, common, threshold):
    """Find the first passing pair and the first pair that holds through mix."""
    passes = (nll <= nll[0] - threshold) & (common <= common[0] + COMMON_MARGIN)
    mixed = (0 < steps) & (steps <= MIX_END)
    positive = np.flatnonzero(mixed)
    pairs = positive[1:][passes[positive[:-1]] & passes[positive[1:]]]
    sustained = [index for index in pairs if passes[index:positive[-1] + 1].all()]
    return [(int(steps[indices[0]]), bool(passes[indices[0]:].all())) if len(indices) else (None, None)
            for indices in (pairs, sustained)]


def milestone_values(panel, costs):
    mix_cost = costs.loc[costs['phase'].eq('mix')].set_index('run', verify_integrity=True)
    rows = []
    step_fields = ('step', 'answers', 'update_wall_seconds', 'inputs', 'estimated_matrix_attention_flops',
                   'held_through_review')
    for run, mode in run_modes(MATCHED).items():
        block = panel.xs(run, level='run')
        common = block.xs('common', level='bucket')['nll']
        cost = mix_cost.loc[run]
        assert cost['inputs'] == block.at[(MIX_END, 'all'), 'inputs']
        for bucket in MILESTONE_BUCKETS:
            points = block.xs(bucket, level='bucket')
            for threshold in THRESHOLDS:
                result = dict(run=run, lm=LM, mode=mode, bucket=bucket, reduction_nat=threshold,
                              common_margin_nat=COMMON_MARGIN, n=points.at[0, 'n'],
                              start_nll=points.at[0, 'nll'], start_common_nll=common.at[0],
                              learning_source=points.at[0, 'source'], cost_source=cost['source'],
                              mix_flops_per_input=cost['flops_per_input'])
                hits = confirmations(points.index.to_numpy(), points['nll'].to_numpy(), common.to_numpy(), threshold)
                for name, (step, held) in zip(('first', 'sustained'), hits, strict=True):
                    fields = (None,) * len(step_fields)
                    if step is not None:
                        point = points.loc[step]
                        inputs = int(point['inputs'])
                        fields = (step, int(point['answers']), point['update_wall_seconds'], inputs,
                                  float(cost['flops_per_input']) * inputs, held)
                    result.update({f'{name}_{key}': value for key, value in zip(step_fields, fields, strict=True)})
                rows.append(result)
    result = pd.DataFrame(rows)
    for name in ('first', 'sustained'):
        for field in ('step', 'answers', 'inputs'):
            key = f'{name}_{field}'
            result[key] = result[key].astype('Int64')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    root, out = args.root.resolve(), args.out.resolve()
    if out.is_relative_to(root / 'analysis'):
        parser.error('--out must be outside the sealed analysis tree')
    sources = e6.Sources(root)
    dev = learning_panel(sources.csv(DEV_SOURCE), RATES, expected_steps=22)
    matched = pd.concat([sources.csv(path).assign(source=path) for path in
                         (f'analysis/{prefix}out/learning.csv' for prefix in MATCHED)], ignore_index=True)
    panel = learning_panel(matched, MATCHED)
    novelty = novelty_values(pd.concat([sources.csv(path).assign(source=path) for path in NOVELTY_SOURCES],
                                      ignore_index=True), panel)
    costs = pd.concat([sources.csv(path).assign(source=path) for path in COST_SOURCES], ignore_index=True)
    milestones = milestone_values(panel, costs)
    out.mkdir(parents=True, exist_ok=False)
    with plt.rc_context({'axes.labelsize': 13, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 13}):
        long_figure(dev, out)
        credit_figure(panel, novelty, out)
    milestones.to_csv(out / 'milestones.csv', index=False)
    for script in (Path(__file__), Path(e6.__file__), Path(mf.__file__)):
        shutil.copyfile(script, out / script.name)
    (out / 'source_hashes.json').write_text(json.dumps(sources.index, indent=2, sort_keys=True) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
