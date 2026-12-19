"""Draw paired stability, task recognition, and the single-read mechanism."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import meeting_figures as mf
from e6_figures import Sources
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


PREFIXES = ('04_synthetic', '05_task', '06_architecture')
Q72 = 'analysis/q72cert'
TRACE = 'analysis/e9asp/trace.csv'
ARMS = {
    'oldknear/live': ('Four predictions', mf.BLUE, 'D'),
    'single20/slow': ('One read', mf.TEAL, 'o'),
}
WORLD_COUNT = 160
CAP = 384
LAST_STEP = 128
TASK_DEPTH = 3
TASK_NAMES = ('Common', 'First', 'Same pair', 'New pair')
TASK_COUNTS = (419125, 85008, 10326, 9829)
STANDARD = 'e1d5st'
CURVES = {
    'e83sp': ('e8sel', 'No labels', mf.SLATE, '--', 'o'),
    'e9asp': ('e9aout', 'Aligned', mf.BLUE, '-', 'D'),
    'e9zsp': ('e9zout', 'Shuffled', mf.ORANGE, '-.', 's'),
}


def heading(fig, title, subtitle):
    mf.heading(fig, title, subtitle)
    fig.texts[-2].set_fontsize(22)
    fig.texts[-1].set_fontsize(14)


def synthetic_values(world, arms, pairs):
    fields = ('restricted_k', 'terminal_review_k', 'stable_first', 'terminal_review')
    columns = ('restricted_k_mean', 'terminal_review_k_mean', 'stable_first_count', 'terminal_review_count')
    four, one = ARMS
    data = world.loc[world['arm'].isin(ARMS), ['arm', 'world', *fields]]
    data = data.set_index(['arm', 'world'], verify_integrity=True).sort_index()
    left, right = (data.xs(arm, level='arm') for arm in ARMS)
    assert len(left) == len(right) == len(left.index.intersection(right.index)) == WORLD_COUNT
    assert data.loc[~data['terminal_review'], 'terminal_review_k'].eq(CAP).all()
    grouped = data.groupby(level='arm')
    summary = grouped.agg(restricted_k_mean=('restricted_k', 'mean'),
                          terminal_review_k_mean=('terminal_review_k', 'mean'),
                          stable_first_count=('stable_first', 'sum'),
                          terminal_review_count=('terminal_review', 'sum')).loc[list(ARMS)]
    archived = arms.loc[arms['arm'].isin(ARMS)].set_index('arm', verify_integrity=True)
    np.testing.assert_allclose(summary[list(columns)], archived.loc[list(ARMS), list(columns)], atol=1e-10, rtol=0.)
    np.testing.assert_allclose(summary[list(columns)],
                               [[102.675, 138.675, 132, 151], [145.8, 165.825, 140, 149]], atol=1e-10, rtol=0.)

    keep = (pairs['a'].eq(four) & pairs['b'].eq(one) & pairs['metric'].eq('terminal_review_k')
            & pairs['statistic'].eq('delta'))
    interval = pairs.loc[keep, ['a', 'b', 'metric', 'statistic', 'estimate',
                                'lower_bonferroni3', 'upper_bonferroni3']].copy()
    contrast, = interval.itertuples(index=False)
    delta = left['terminal_review_k'] - right['terminal_review_k']
    np.testing.assert_allclose([contrast.estimate, contrast.lower_bonferroni3, contrast.upper_bonferroni3],
                               [-27.15, -48.475625, -5.10], atol=1e-10, rtol=0.)
    np.testing.assert_allclose(delta.mean(), contrast.estimate, atol=1e-10, rtol=0.)
    summary = summary.assign(worlds=WORLD_COUNT, miss_cap=CAP, source=f'{Q72}/arms.csv')
    return (data.reset_index().assign(source=f'{Q72}/world.csv'), summary.reset_index(),
            interval.assign(worlds=WORLD_COUNT, source=f'{Q72}/pairs.csv'),
            delta.rename('terminal_review_k_delta').reset_index())


def synthetic(sources, out):
    worlds, summary, interval, differences = synthetic_values(
        *(sources.csv(f'{Q72}/{name}.csv') for name in ('world', 'arms', 'pairs')))
    fig = plt.figure(figsize=(16, 9))
    heading(fig, 'When does confirmed learning hold?', 'The same 160 synthetic worlds are paired across both arms')
    handles = [mpl.lines.Line2D([], [], label=label, color=color, marker=marker, ls='none', ms=9)
               for label, color, marker in ARMS.values()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, .834), ncol=2, frameon=False)
    left = fig.add_axes([.185, .465, .30, .254])
    right = fig.add_axes([.682, .465, .278, .254])
    panels = (
        (left, 'Updates to confirmation', 'Mixed updates', (0, 205), (0, 50, 100, 150, 200),
         ('First confirmation', 'Final sustained\nconfirmation'), ('restricted_k_mean', 'terminal_review_k_mean')),
        (right, 'Worlds that pass', 'Passing worlds out of 160', (0, 186), (0, 40, 80, 120, 160),
         ('Holds from\nfirst window', 'Holds at end\nafter any dips'), ('stable_first_count', 'terminal_review_count')),
    )
    rows = summary.set_index('arm')
    for ax, title, unit, limits, ticks, labels, metrics in panels:
        ax.set_title(title, loc='left', fontsize=16, weight='bold', pad=12)
        ax.set(xlim=limits, xticks=ticks, xlabel=unit, yticks=(1, 0), yticklabels=labels, ylim=(-.48, 1.48))
        mf.style_axis(ax)
        for y, metric in zip((1, 0), metrics, strict=True):
            for (arm, (_, color, marker)), offset in zip(ARMS.items(), (.18, -.18), strict=True):
                value = rows.at[arm, metric]
                text = f'{value:.3f}'.rstrip('0').rstrip('.') if ax is left else f'{value:d}/160'
                ax.plot(value, y + offset, marker=marker, color=color, ms=9, ls='none')
                ax.annotate(text, (value, y + offset), xytext=(8, 0), textcoords='offset points',
                            color=color, va='center')

    ax = fig.add_axes([.29, .151, .49, .135])
    point, = interval.itertuples(index=False)
    ax.set_title('Final sustained confirmation', fontsize=16, weight='bold', pad=9)
    ax.set(xlim=(-56, 9), xticks=(-50, -40, -30, -20, -10, 0), ylim=(-.25, .75), yticks=[],
           xlabel='Four predictions minus One read (mixed updates)')
    mf.style_axis(ax)
    ax.axvline(0, color=mf.SLATE, lw=1)
    mf.whisker(ax, .12, point.estimate, point.lower_bonferroni3, point.upper_bonferroni3, mf.BLUE, 'D')
    ax.text(point.estimate, .39, f'{point.estimate:.2f}  [{point.lower_bonferroni3:.2f}, {point.upper_bonferroni3:.2f}]',
            ha='center', color=mf.BLUE)
    fig.text(.06, .038, 'Misses count as 384 mixed updates. The paired interval uses Bonferroni adjustment for three comparisons.',
             color=mf.SLATE)
    mf.export(fig, out, PREFIXES[0], worlds=worlds, summary=summary, interval=interval, differences=differences)


def recognition_values(trace):
    mix = trace.loc[trace['phase'].eq('mix')]
    assert mix['task_depth'].eq(TASK_DEPTH).all()
    rows = []
    for i, label in enumerate(TASK_NAMES):
        count, hits, null_hits = mix[[f'task_count_{i}', f'task_hit_{i}', f'task_null_hit_{i}']].sum()
        denominator = count * TASK_DEPTH
        rows.append(dict(task_class=i, label=label, target_count=count, depth=TASK_DEPTH,
                         denominator=denominator, hits=hits, null_hits=null_hits,
                         hit_rate=hits / denominator, null_hit_rate=null_hits / denominator, source=TRACE))
    return pd.DataFrame(rows)


def learning_values(sources):
    def checkpoints(frame, run, source):
        keep = frame['run'].eq(run) & frame['bucket'].eq('tail_first') & frame['step'].between(0, LAST_STEP)
        rows = frame.loc[keep, ['run', 'step', 'bucket', 'n', 'nll', 'answers']]
        rows = rows.set_index('step', verify_integrity=True).sort_index()
        assert rows.index[0] == 0 and rows.index[-1] == LAST_STEP
        return rows.assign(source=source)

    path = 'analysis/e8sel/learning.csv'
    selected = sources.csv(path)
    baseline = checkpoints(selected, STANDARD, path)
    tables = []
    for run, (report, label, _, _, _) in CURVES.items():
        source = f'analysis/{report}/learning.csv'
        frame = selected if source == path else sources.csv(source)
        rows = checkpoints(frame, run, source)
        reference = baseline.loc[rows.index]
        np.testing.assert_array_equal(rows[['n', 'answers']], reference[['n', 'answers']])
        np.testing.assert_allclose(rows.at[0, 'nll'], reference.at[0, 'nll'], atol=1e-10, rtol=0.)
        tables.append(rows.assign(condition=label, reference_run=STANDARD, reference_source=path,
                                  reference_nll=reference['nll'], answers_thousands=rows['answers'] / 1000,
                                  vs_standard_mnat=1000 * (rows['nll'] - reference['nll'])).reset_index())
    return pd.concat(tables, ignore_index=True)


def task(sources, out):
    recognition = recognition_values(sources.csv(TRACE))
    np.testing.assert_array_equal(recognition['target_count'], TASK_COUNTS)
    macro = recognition[['hit_rate', 'null_hit_rate']].mean()
    np.testing.assert_allclose(macro, [.4089, .2519], atol=.00005, rtol=0.)
    curves = learning_values(sources)

    fig, (left, right) = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw={'width_ratios': (1, 1.2)})
    fig.subplots_adjust(left=.11, right=.96, bottom=.16, top=.69, wspace=.36)
    heading(fig, 'What does the task gate recognize?', 'Top-1 gate hits during training and first-mention loss on held-out text')
    left.set_title('Training stream before each update', fontsize=16, weight='bold', pad=13)
    positions = np.arange(len(recognition))
    for column, label, color, offset in (('hit_rate', 'Actual label', mf.BLUE, -.19),
                                         ('null_hit_rate', 'Same-position mismatch', mf.SLATE, .19)):
        left.bar(positions + offset, recognition[column], width=.34, color=color, label=label)
    left.set(xticks=positions, xticklabels=TASK_NAMES, ylabel='Gate hit rate', ylim=(0, 1))
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set_axisbelow(True)
    left.grid(axis='y', color=mf.GRID)
    left.legend(loc='lower center', bbox_to_anchor=(.5, 1.10), ncol=2, frameon=False,
                columnspacing=1., handletextpad=.45)
    fig.text(.11, .05, f"Equal class weight gives {macro['hit_rate']:.2%} actual and {macro['null_hit_rate']:.2%} mismatched.",
             color=mf.SLATE)

    right.set_title('Development set of 512 documents', fontsize=16, weight='bold', pad=13)
    right.set(xlabel='Training answers (thousands)', ylabel='First-mention NLL vs Standard (mnat)')
    right.set_axisbelow(True)
    right.grid(axis='y', color=mf.GRID)
    right.axhline(0, color=mf.SLATE, lw=1)
    for run, (_, label, color, line, marker) in CURVES.items():
        rows = curves.loc[curves['run'].eq(run)]
        right.plot(rows['answers_thousands'], rows['vs_standard_mnat'], label=label,
                   color=color, ls=line, marker=marker, lw=2, ms=6)
    right.legend(loc='lower center', bbox_to_anchor=(.5, 1.10), ncol=3, frameon=False,
                 columnspacing=1., handletextpad=.45)
    mf.export(fig, out, PREFIXES[1], recognition=recognition, macro=macro.to_frame().T, curves=curves)


def architecture(out):
    fig = plt.figure(figsize=(16, 9))
    heading(fig, 'One read with a routed query correction', 'E8 and E11 hard routing in one layer at one token position')
    ax = fig.add_axes([.055, .07, .90, .77], xlim=(-1, 120), ylim=(-5, 66), frameon=False)
    ax.set_axis_off()

    def node(x, y, w, h, text, *, accent=mf.GRID, fill=mf.PALE):
        mf.box(ax, x, y, w, h, text, edge=accent, fill=fill, size=14)

    def link(*points, color=mf.SLATE, dashed=False):
        line = '--' if dashed else '-'
        if len(points) > 2:
            x, y = zip(*points[:-1], strict=True)
            ax.plot(x, y, ls=line, color=color, lw=1.6)
        ax.add_patch(FancyArrowPatch(*points[-2:], arrowstyle='-|>', mutation_scale=14, lw=1.6,
                                     color=color, linestyle=line, shrinkA=0, shrinkB=0))

    node(0, 33, 25, 13, 'Previous layer\nTop-2 FFN')
    chips = [('A', True), ('B', True), ('C', False), ('D', False)]
    for i, (expert, active) in enumerate(chips):
        node(1 + 6 * i, 22, 5, 5, expert, accent=mf.TEAL if active else mf.GRID,
             fill='#E1F2EB' if active else 'white')
    ax.text(6.5, 19, 'Active', ha='center', color=mf.TEAL)
    ax.text(18.5, 19, 'Inactive', ha='center', color=mf.SLATE)
    link((12.5, 33), (12.5, 30), (3.5, 30), (3.5, 27), color=mf.TEAL)
    link((12.5, 30), (9.5, 30), (9.5, 27), color=mf.TEAL)
    node(1, 8, 11, 6, 'Pair AB', accent=mf.TEAL, fill='#E1F2EB')
    link((6.5, 17), (6.5, 14), color=mf.TEAL)
    link((1, 11), (-.6, 11), (-.6, 57), (52, 57), color=mf.TEAL, dashed=True)
    ax.text(25, 59, 'E11 only', ha='center', color=mf.TEAL, weight='bold')

    node(30, 36, 16, 7, 'Current\nprefix state')
    link((25, 39.5), (30, 39.5))
    node(52, 53, 18, 8, 'Prefix gate', accent=mf.BLUE, fill='#E7EEF9')
    link((38, 43), (38, 49), (61, 49), (61, 53))
    node(75, 47, 22, 17, '')
    ax.text(86, 61, 'Pick one route', ha='center', va='center', weight='bold')
    for x, text in zip((76, 81, 86, 91), ('0', '1', '2', '3'), strict=True):
        node(x, 53.5, 4.5, 4, text, accent=mf.BLUE, fill='white')
    ax.text(86, 49.6, 'Zero or rank-four ΔQ', ha='center', va='center')
    link((70, 57), (75, 57), color=mf.BLUE)

    node(52, 36, 17, 7, 'Common Q')
    node(52, 26, 17, 7, 'Common K')
    node(52, 12, 17, 7, 'Common V')
    link((46, 39.5), (52, 39.5))
    link((38, 36), (38, 29.5), (52, 29.5))
    link((38, 29.5), (38, 15.5), (52, 15.5))
    ax.add_patch(Circle((86, 39.5), 1.9, facecolor='white', edgecolor=mf.BLUE, lw=1.6))
    ax.text(86, 39.5, '+', ha='center', va='center', color=mf.BLUE, fontsize=18)
    link((69, 39.5), (84.1, 39.5))
    link((86, 47), (86, 41.4), color=mf.BLUE)

    node(94, 36, 24, 7, 'Causal QK match')
    node(94, 23, 24, 7, 'One Softmax')
    node(94, 12, 24, 7, 'One V read', accent=mf.BLUE, fill='#E7EEF9')
    node(94, 0, 24, 7, 'Native Top-2 FFN')
    link((87.9, 39.5), (94, 39.5), color=mf.BLUE)
    link((69, 29.5), (80, 29.5), (80, 33.5), (98, 33.5), (98, 36))
    link((69, 15.5), (94, 15.5))
    for start, end in ((36, 30), (23, 19), (12, 7)):
        link((106, start), (106, end))
    ax.text(0, 0, 'E6 places the single correction on K. E8 and E11 place it on Q.', color=mf.SLATE)
    mf.export(fig, out, PREFIXES[2], previous_experts=pd.DataFrame(chips, columns=['expert', 'active']),
              routes=pd.DataFrame(dict(route=[0, 1, 2, 3], correction=['zero', 'delta_q_1', 'delta_q_2', 'delta_q_3'],
                                       rank=[0, 4, 4, 4])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    root, out = args.root.resolve(), args.out.resolve()
    if not out.is_dir() or out.is_relative_to(root / 'analysis'):
        parser.error('--out must be an existing directory outside the sealed analysis tree')
    receipt, code_dir = 'e9_source_hashes.json', 'e9_figure_sources'
    for entry in out.iterdir():
        if entry.name.startswith(PREFIXES) or entry.name in (receipt, code_dir):
            parser.error(f'output already exists at {entry}')

    sources = Sources(root)
    with TemporaryDirectory(dir=out) as staging, mpl.rc_context({
        'font.size': 14, 'axes.labelsize': 14, 'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 14,
    }):
        stage = Path(staging)
        synthetic(sources, stage)
        task(sources, stage)
        architecture(stage)
        (stage / receipt).write_text(json.dumps(sources.index, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        (out / code_dir).mkdir()
        for script in (Path(__file__), Path(mf.__file__), Path(Sources.read.__code__.co_filename)):
            shutil.copyfile(script, out / code_dir / script.name)
        for entry in sorted(stage.iterdir()):
            (out / entry.name).hardlink_to(entry)


if __name__ == '__main__':
    main()
