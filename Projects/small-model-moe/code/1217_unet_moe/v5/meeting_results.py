"""Render Q20 and V07h holdout comparisons from archived experiment records."""
import argparse
from pathlib import Path

from meeting_figures import (BLUE, DARK, GRID, ORANGE, PALE, SLATE, TEAL, Line2D,
                             MaxNLocator, caption, export, heading, np, pd, plt,
                             style_axis, whisker)


WORLDS = np.arange(173401, 173441)
WARMUP, MIX_END, REVIEW_END, BATCH = 384, 768, 896, 64
ROTATION_CAP = 384
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 121820, 20_000
Q20_METRICS = ['step', 'tokens', 'panel', 'e', 'n', 'accuracy', 'attn_acc', 'attn_mass', 'nll', 'risk']
Q20_ARMS = {
    'shared': ('Shared QK', SLATE, '--', 'o'),
    'safe': ('QK protected', DARK, '-.', 's'),
    'ideal03': ('Oracle routing', ORANGE, ':', '^'),
    'qonly': ('Q only protected', BLUE, '-', 'D'),
    'kinit': ('K only protected', TEAL, '-', 'v'),
}
REAL_ARMS = {
    'jfb7': ('Forecast + four-way gate', BLUE, '-', 'D'),
    'jlb4': ('Forecast + linear', TEAL, '--', 's'),
    'r2': ('Two-way gate', ORANGE, '-.', '^'),
    's4': ('Shared QK', SLATE, ':', 'o'),
}
TASKS = {'dir': 'Ordered', 'sym': 'Symmetric', 'rnd': 'Reassigned'}


def line_legend(fig, arms):
    handles = [Line2D([], [], color=color, linestyle=style, marker=marker, lw=2,
                      label=label) for label, color, style, marker in arms.values()]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.055, .826),
               ncol=len(handles), frameon=False, fontsize=11)


def curve_axis(ax, title, review_start, end):
    ax.axvspan(review_start, end, color=PALE, ec='none', zorder=0)
    ax.set_title(title, loc='left', fontsize=15, weight='bold', pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, linewidth=.9)
    ax.tick_params(axis='both', labelsize=11)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlim(0, end)


def q20_rows(root):
    parts = []
    for arm in ('shared', 'safe', 'ideal03'):
        for world in WORLDS:
            path = f'v5/q20a/train/w{world}_{arm}/metrics.csv'
            frame = pd.read_csv(root / path, usecols=Q20_METRICS)
            parts.append(frame.assign(world=world, arm=arm, source=path))
    path = 'analysis/q20aboth/curves.csv'
    frame = pd.read_csv(root / path, usecols=[*Q20_METRICS, 'world', 'arm', 'inference'])
    keep = frame['arm'].isin(('qonly', 'kinit')) & frame['inference'].eq('hard')
    new = frame.loc[keep, [*Q20_METRICS, 'world', 'arm']]
    parts.append(new.assign(source=path))
    data = pd.concat(parts, ignore_index=True)
    data = data.loc[data['panel'].eq('old_seen') & data['step'].between(WARMUP, REVIEW_END)].copy()
    assert set(data['arm']) == set(Q20_ARMS)
    assert np.isfinite(data[['step', 'n', 'risk']].to_numpy()).all() and data['n'].gt(0).all()
    assert data['step'].mod(1).eq(0).all()
    for arm, block in data.groupby('arm', sort=False):
        steps = sorted(block['step'].unique())
        assert {WARMUP, MIX_END, REVIEW_END} <= set(steps), arm
        keys = pd.MultiIndex.from_product([WORLDS, steps, range(4)], names=['world', 'step', 'e'])
        index = block.set_index(['world', 'step', 'e'], verify_integrity=True).index
        assert index.sort_values().equals(keys), arm
    assert data.groupby(['world', 'e'])['n'].nunique().eq(1).all()
    return data.sort_values(['arm', 'world', 'step', 'e']).assign(
        examples_k=lambda frame: (frame['step'] - WARMUP) * BATCH / 1000)


def q20(root, out):
    rows = q20_rows(root)
    per_world = (rows.assign(rule_set=np.where(rows['e'].eq(0), 'public', 'rare'))
                 .groupby(['arm', 'world', 'step', 'examples_k', 'rule_set'], as_index=False)
                 .agg(risk=('risk', 'mean'), n_rules=('e', 'size'), n_eval=('n', 'sum')))
    means = (per_world.groupby(['arm', 'step', 'examples_k', 'rule_set'], as_index=False)
             .agg(mean_risk=('risk', 'mean'), n_worlds=('world', 'size'), n_rules=('n_rules', 'first'),
                  n_eval=('n_eval', 'sum')))
    assert means.loc[means['rule_set'].eq('rare'), 'mean_risk'].gt(0).all(), 'Rare mean risk must be positive on the log axis'

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 7.5))
    fig.subplots_adjust(left=.095, right=.965, bottom=.235, top=.70, wspace=.30)
    heading(fig, 'Protected single-sided updates on 40 new worlds',
            'All methods share the public warmup. The oracle starts with the correct route and a lower rare-rule loss.')
    line_legend(fig, Q20_ARMS)
    for ax, rule_set, title in zip(axes, ('rare', 'public'), ('Rare rules', 'Public rule'), strict=True):
        curve_axis(ax, title, (MIX_END - WARMUP) * BATCH / 1000, (REVIEW_END - WARMUP) * BATCH / 1000)
        for arm, (_, color, style, marker) in Q20_ARMS.items():
            line = means.loc[means['arm'].eq(arm) & means['rule_set'].eq(rule_set)].sort_values('step')
            highlight = arm in ('qonly', 'kinit')
            ax.plot(line['examples_k'], line['mean_risk'], color=color, ls=style, marker=marker,
                    lw=2.6 if highlight else 1.6, ms=4.5 if highlight else 3.3,
                    zorder=4 if highlight else 3)
        ax.set_ylabel('Excess NLL (nats)')
    axes[0].set_yscale('log')
    axes[0].axhline(.10, color=SLATE, ls='--', lw=1)
    axes[0].annotate('0.10 reference', xy=(.98, .10), xycoords=('axes fraction', 'data'),
                     xytext=(-3, 5), textcoords='offset points', ha='right', fontsize=11, color=SLATE)
    fig.supxlabel('Examples after warmup (thousands)', y=.148, fontsize=13)
    caption(fig, 'Means weight 40 worlds equally. Rare loss also weights the three rare rules equally within each world.\n'
                 'The mean crossing 0.10 does not establish consecutive passes for every rule. Shading marks public-only review.\n'
                 f'The initial public warmup used an additional {WARMUP * BATCH:,} examples.')
    export(fig, out, '05_q20', worlds=rows, world_means=per_world, means=means)


def direction_rows(root):
    parts = []
    columns = ['world', 'arm', 'primary', 'inference', 'restricted_k', 'tail_held_joint_accuracy', 'strict']
    for task in TASKS:
        for rotation in ('sync', 'right'):
            path = f'analysis/q20{task}{rotation}/runs.csv'
            frame = pd.read_csv(root / path, usecols=columns)
            keep = frame['arm'].eq('qonly') & frame['primary'].eq(True) & frame['inference'].eq('hard')
            rows = frame.loc[keep].sort_values('world')
            np.testing.assert_array_equal(rows['world'], WORLDS, err_msg=path)
            steps = rows['restricted_k']
            assert steps.between(0, ROTATION_CAP).all() and steps.mod(1).eq(0).all(), path
            assert rows['tail_held_joint_accuracy'].between(0, 1).all(), path
            assert rows['strict'].isin([True, False]).all(), path
            parts.append(rows.assign(task=task, rotation=rotation, source=path))
    return pd.concat(parts, ignore_index=True)


def direction(root, out):
    rows = direction_rows(root)
    pairs = rows.pivot(index='world', columns=['task', 'rotation'], values='restricted_k').loc[WORLDS]
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(WORLDS), size=(BOOTSTRAP_DRAWS, len(WORLDS)))

    def estimate(task, contrast, values):
        lower, upper = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
        return dict(task=task, contrast=contrast, mean_updates=values.mean(), lower=lower, upper=upper,
                    n_worlds=len(WORLDS), bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS)

    levels, differences, contrasts = [], {}, []
    for task in TASKS:
        sync, right = (pairs[task, rotation].to_numpy() for rotation in ('sync', 'right'))
        levels.extend([estimate(task, 'sync', sync), estimate(task, 'right', right)])
        differences[task] = right - sync
        contrasts.append(estimate(task, 'right_minus_sync', differences[task]))
    interaction = differences['dir'] - differences['sym']
    contrasts.append(estimate('dir_minus_sym', 'difference_in_differences', interaction))

    fig, (left, right) = plt.subplots(1, 2, figsize=(14.5, 7.4))
    fig.subplots_adjust(left=.15, right=.965, bottom=.24, top=.70, wspace=.55)
    heading(fig, 'Does rotating one cue change learning speed?',
            'Matched rotation comparisons across three rule families and 40 independent worlds')
    handles = [Line2D([], [], color=color, marker=marker, ls='none', label=label, ms=8)
               for color, marker, label in ((BLUE, 'o', 'Shared rotation (RA, RB)'),
                                            (ORANGE, 'D', 'Right only (A, RB)'))]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.055, .826), ncol=2, frameon=False)
    left.set_title('Mean capped confirmation step', loc='left', fontsize=15, weight='bold', pad=12)
    right.set_title('Paired differences and 95% intervals', loc='left', fontsize=15, weight='bold', pad=12)
    for i, (shared, one_side) in enumerate(zip(levels[::2], levels[1::2], strict=True)):
        a, b = shared['mean_updates'], one_side['mean_updates']
        left.hlines(i, min(a, b), max(a, b), color=SLATE, lw=1.8)
        left.plot(a, i, 'o', color=BLUE, ms=9, mfc='white', mew=1.8, zorder=3)
        left.plot(b, i, 'D', color=ORANGE, ms=6, zorder=4)
    left.set(yticks=range(3), yticklabels=list(TASKS.values()), xlim=(-12, ROTATION_CAP + 12),
             xticks=[0, 96, 192, 288, ROTATION_CAP], xlabel='Mixed-phase updates')
    right.axvline(0, color=SLATE, lw=1.1)
    for i, row in enumerate(contrasts):
        whisker(right, i, row['mean_updates'], row['lower'], row['upper'],
                TEAL if i == 3 else DARK, 'D' if i == 3 else 'o')
    right.set(yticks=range(4), yticklabels=[*TASKS.values(), 'Ordered −\nSymmetric'],
              xlabel='Right only − shared (updates)')
    right.xaxis.set_major_locator(MaxNLocator(5))
    for ax in (left, right):
        style_axis(ax)
        ax.set_ylim(3.5, -.6)
    caption(fig, 'Both cues continue to learn. At initialization we rotate either both tables together or the right table alone.\n'
                 'Unconfirmed worlds are assigned 384 updates. Intervals resample matched worlds across all conditions.\n'
                 'The final contrast subtracts the symmetric rotation difference from the ordered rotation difference.')
    paired = pd.DataFrame({'world': WORLDS, **{f'{task}_right_minus_sync': values for task, values in differences.items()},
                           'ordered_minus_symmetric': interaction})
    export(fig, out, '06_direction', worlds=rows, summary=pd.DataFrame([*levels, *contrasts]), paired_worlds=paired)


def real_rows(root):
    path = 'analysis/v07allrep/curves.csv'
    columns = ['arm', 'step', 'bucket', 'n', 'documents', 'n_models', 'native_nll', 'nll', 'delta',
               'inputs', 'answers', 'tails', 'optimizer_seconds']
    data = pd.read_csv(root / path, usecols=columns)
    buckets = ('all', 'common', 'tail')
    rows = data.loc[data['arm'].isin(REAL_ARMS) & data['bucket'].isin(buckets)].copy()
    steps = sorted(rows['step'].unique())
    assert steps[0] == 0 and 128 in steps and steps[-1] > 128
    index = pd.MultiIndex.from_product([REAL_ARMS, steps, buckets], names=['arm', 'step', 'bucket'])
    ordered = rows.set_index(['arm', 'step', 'bucket'], verify_integrity=True)
    assert ordered.index.sort_values().equals(index.sort_values())
    rows = ordered.loc[index].reset_index()
    assert np.isfinite(rows[columns[1:2] + columns[3:]].to_numpy()).all()
    assert rows['n_models'].eq(4).all() and rows.loc[rows['bucket'].eq('all'), 'documents'].eq(2048).all()
    assert rows['n'].gt(0).all()
    assert rows.groupby('bucket')[['n', 'documents', 'native_nll']].nunique().eq(1).all().all()
    assert rows.groupby('step')[['inputs', 'answers', 'tails']].nunique().eq(1).all().all()
    inputs = rows.groupby('step')['inputs'].first().to_numpy()
    assert inputs[0] == 0 and (np.diff(inputs) > 0).all()
    np.testing.assert_allclose(rows['delta'], rows['nll'] - rows['native_nll'], atol=1e-12, rtol=0)
    return rows.assign(source=path, inputs_k=rows['inputs'] / 1000, delta_millinats=rows['delta'] * 1000)


def v07h(root, out):
    rows = real_rows(root)
    review_start, = rows.loc[rows['step'].eq(128), 'inputs_k'].unique()
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 7.4))
    fig.subplots_adjust(left=.075, right=.976, bottom=.225, top=.70, wspace=.37)
    heading(fig, 'Next-token loss through mixed training and review',
            'Four pretrained backbones adapted on the same stream and scored on 2,048 held-out documents')
    line_legend(fig, REAL_ARMS)
    for ax, (bucket, title) in zip(axes, (('all', 'All tokens'), ('common', 'Common tokens'), ('tail', 'Tail tokens')), strict=True):
        frame = rows.loc[rows['bucket'].eq(bucket)]
        curve_axis(ax, title, review_start, rows['inputs_k'].max())
        ax.axhline(0, color=SLATE, lw=1)
        for arm, (_, color, style, marker) in REAL_ARMS.items():
            line = frame.loc[frame['arm'].eq(arm)].sort_values('step')
            ax.plot(line['inputs_k'], line['delta_millinats'], color=color, ls=style,
                    marker=marker, lw=2.2, ms=4.5)
    axes[0].set_ylabel('NLL change from native (millinats)')
    fig.supxlabel('Training input tokens (thousands)', y=.141, fontsize=13)
    caption(fig, 'Lower values indicate lower loss. Each marker is an observed evaluation. Panels use separate vertical scales.\n'
                 'Shading marks common-token review after step 128. Input counts include positions without supervised targets.')
    export(fig, out, '07_v07h', curves=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if out.is_relative_to(root):
        parser.error('--out must be outside the experiment root')
    out.mkdir(parents=True, exist_ok=True)
    for render in (q20, direction, v07h):
        render(root, out)


if __name__ == '__main__':
    main()
