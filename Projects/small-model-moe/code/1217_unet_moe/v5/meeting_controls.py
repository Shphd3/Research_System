"""Plot sealed evidence for native retrieval, FFN swaps and protected review."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from meeting_evidence import BUCKETS, SPAN, SealedInputs, close
import meeting_figures as mf
from qk_report import EVAL_ROWS


NATIVE_RUN, FFN_RUN, REVIEW_RUN = 'q73dev', 'f15held', 'v18u15'
STEMS = dict(native='62_native', ffn='63_ffn', review='64_review', architecture='65_split')
NATIVE_NAMES = {
    'role_control': 'Role\ncontrol', 'public_attention': 'Public\nattention', 'cooccurrence': 'Co-\noccurrence',
    'echo_one': 'Echo\n+ one', 'frequency_echo': 'Frequency\n+ echo', 'head_dot': 'Native\nQK',
    'row_roll': 'Row\nroll', 'token_shuffle': 'Token\nshuffle', 'random': 'Random',
}
BUCKET_NAMES = dict(zip(BUCKETS, ('Overall', 'Common', 'Tail', 'Tail · first', 'Tail · seen',
                                  'Tail · linked', 'Tail · separate'), strict=True))
PRIMARY, SAME, DIFFERENT = 'H_top16_sim', 'H_top16_sameonly', 'H_top16_differentonly'
FFN_POLICIES = ('native', PRIMARY, SAME, DIFFERENT)
REVIEW_ARMS = ('rps7', 'vds7')
RATES = (0., .03125, .0625, .125, .25, .375, .5, .625, .75, .875, 1.)
SPECIAL = {
    'hold_theta': ('Hold θ', mf.TEAL, '^'),
    'fit_lr': ('Matched rate replay', mf.ORANGE, 'D'),
    'deploy_restore_theta': ('Restore θ at deployment', mf.DARK, 'P'),
}
ARCH_SOURCES = ('qk_tournament.py', 'qk_aggregate.py', 'qk_gain.py', 'qk_latent.py')


def native_tables(frame, manifest):
    settings = manifest['settings']
    worlds = settings['options']['worlds']
    assert len(worlds) == len(set(worlds)) == 3 and set(frame['world']) == set(worlds)
    records = [record['world'] for record in manifest['records']]
    assert sorted(records) == sorted(worlds)
    assert set(NATIVE_NAMES) <= set(settings['tables']) | set(settings['baselines'])
    assert {12, 48} <= set(settings['fit_prefixes'])
    assert settings['dispatch']['true'] == [0, 1, 2, 3]
    assert settings['dispatch']['private_cycle'] == [0, 2, 3, 1]
    reads = ((12, 'true'), (48, 'true'), (48, 'private_cycle'))
    keys = ['method', 'k', 'test', 'world', 'e']
    wanted = pd.MultiIndex.from_tuples([(method, k, test, world, e) for method in NATIVE_NAMES
                                        for k, test in reads for world in worlds
                                        for e in ('1', '2', '3', 'rare_macro', 'rare_min')], names=keys)
    block = frame.loc[frame['panel'].eq('tail_held')].assign(e=lambda rows: rows['e'].astype(str))
    rows = block.set_index(keys, verify_integrity=True).loc[wanted].reset_index()
    parts = rows.loc[rows['e'].isin(('1', '2', '3'))].copy()
    macro = rows.loc[rows['e'].eq('rare_macro')].set_index(keys[:-1])
    worst = rows.loc[rows['e'].eq('rare_min')].set_index(keys[:-1])
    assert parts['n'].eq(EVAL_ROWS).all() and worst['n'].eq(EVAL_ROWS).all()
    assert macro['n'].eq(3 * EVAL_ROWS).all()
    assert parts['correct'].between(0, EVAL_ROWS).all() and parts['correct'].mod(1).eq(0).all()
    close(parts['accuracy'], parts['correct'] / parts['n'], name='Per-function row accuracy')
    groups = parts.groupby(keys[:-1], sort=False)
    for aggregate, counts in ((macro, groups['correct'].sum()), (worst, groups['correct'].min())):
        np.testing.assert_array_equal(aggregate['correct'], counts.loc[aggregate.index])
        close(aggregate['accuracy'], aggregate['correct'] / aggregate['n'], name='Archived rare summary')
    rows['source'] = f'analysis/{NATIVE_RUN}/accuracy.csv'
    parts['accuracy'] = parts['correct'] / parts['n']
    grouped = parts.groupby(keys[:3], sort=False)['accuracy']
    points = grouped.agg(mean='mean', worst='min', n_cells='size').reset_index()
    points = points.assign(mean_percent=100 * points['mean'], worst_percent=100 * points['worst'],
                           n_worlds=len(worlds), n_per_function_world=EVAL_ROWS, source=rows['source'].iloc[0])
    return dict(points=points, world_scores=rows)


def plot_native(points):
    fig, axes = mf.plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.subplots_adjust(left=.085, right=.975, top=.76, bottom=.12, hspace=.32)
    mf.heading(fig, 'Row retrieval with two evidence factors', 'Held-out tail rows · 3 worlds × 3 rare functions')
    data = points.set_index(['k', 'test', 'method'], verify_integrity=True)
    x = np.arange(len(NATIVE_NAMES))
    series = (
        ((12, 'true', 'mean_percent', '12 batches', mf.SLATE), (48, 'true', 'mean_percent', '48 batches', mf.BLUE)),
        ((48, 'true', 'worst_percent', 'Oracle · worst function/world', mf.TEAL),
         (48, 'private_cycle', 'mean_percent', 'Expert swap · mean', mf.ORANGE)),
    )
    for ax, title, group in zip(axes, ('Oracle dispatch', '48 batches · worst case and expert swap'), series, strict=True):
        for offset, (k, test, metric, label, color) in zip((-.19, .19), group, strict=True):
            values = data.loc[(k, test), metric].loc[list(NATIVE_NAMES)]
            ax.bar(x + offset, values, width=.35, color=color, label=label)
        ax.set_title(title, loc='left', weight='bold')
        ax.set(ylim=(0, 110), yticks=(0, 25, 50, 75, 100), ylabel='Row accuracy (%)')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=mf.GRID)
        ax.legend(loc='lower right', bbox_to_anchor=(1., 1.01), frameon=False, ncol=2, fontsize=10)
    axes[-1].set_xticks(x, list(NATIVE_NAMES.values()), fontsize=11)
    return fig


def check_counts(counts, full):
    assert counts['all'] == full
    assert counts.gt(0).all() and counts.mod(1).eq(0).all()
    for whole, a, b in (('all', 'common', 'tail'), ('tail', 'tail_first', 'tail_seen'),
                        ('tail_seen', 'tail_linked', 'tail_separate')):
        assert counts[whole] == counts[a] + counts[b], whole


def ffn_tables(paired, pooled, manifest):
    settings = manifest['settings']
    lo, hi = settings['rows']
    assert hi - lo == 2048
    runs = settings['runs']
    assert len(runs) == len(set(runs)) == 4 and set(runs) == set(manifest['sources'])
    assert set(FFN_POLICIES) <= set(settings['policies']) and set(BUCKETS) <= set(settings['buckets'])
    keys = ['policy', 'bucket']
    grid = pd.MultiIndex.from_product((FFN_POLICIES, BUCKETS), names=keys)
    means = pooled.set_index(keys, verify_integrity=True).loc[grid].copy()
    assert means['run'].eq('pooled').all() and means['n_models'].eq(4).all()
    counts = means.loc['native', 'n']
    check_counts(counts, 4 * 2048 * SPAN)
    for policy in FFN_POLICIES:
        np.testing.assert_array_equal(means.loc[policy, 'n'], counts)
    assert means.xs('all', level='bucket')['documents'].eq(2048).all()
    close(means['nll'], means['nll_sum'] / means['n'], name='Pooled FFN NLL')
    placement = means[['switched', 'same_input_switched', 'different_input_switched']]
    assert placement.ge(0).all().all() and placement.mod(1).eq(0).all().all()
    assert placement['switched'].le(means['n']).all()
    np.testing.assert_array_equal(placement['switched'], placement['same_input_switched'] + placement['different_input_switched'])
    np.testing.assert_array_equal(placement.loc[SAME, 'switched'], placement.loc[PRIMARY, 'same_input_switched'])
    np.testing.assert_array_equal(placement.loc[DIFFERENT, 'switched'], placement.loc[PRIMARY, 'different_input_switched'])
    assert placement.loc[SAME, 'different_input_switched'].eq(0).all()
    assert placement.loc[DIFFERENT, 'same_input_switched'].eq(0).all()
    assert placement.loc['native', 'switched'].eq(0).all()
    indexed = paired.loc[paired['metric'].eq('nll')].set_index(['policy', 'reference', 'bucket'], verify_integrity=True)

    def contrast(policy, reference, bucket):
        row = indexed.loc[policy, reference, bucket]
        assert row['n'] == counts[bucket] and row['n_models'] == 4
        assert row['draws'] == settings['bootstrap']['draws'] and 0 < row['valid_draws'] <= row['draws']
        assert np.isfinite(row[['point', 'lower_975', 'upper_975']].to_numpy(dtype=float)).all()
        assert row['lower_975'] <= row['upper_975']
        close(row['point'], means.loc[(policy, bucket), 'nll'] - means.loc[(reference, bucket), 'nll'],
              name='Paired FFN NLL')
        return row.to_dict()

    estimates = []

    def add(panel, display_policy, policy, reference, bucket, row):
        estimates.append(dict(panel=panel, display_policy=display_policy, policy=policy, reference=reference,
                              bucket=bucket, **row, source=f'analysis/{FFN_RUN}/paired.csv'))

    for bucket in ('all', 'tail'):
        primary = contrast(PRIMARY, 'native', bucket)
        add('split', PRIMARY, PRIMARY, 'native', bucket, primary)
        for policy, complement in ((SAME, DIFFERENT), (DIFFERENT, SAME)):
            lookup = contrast(PRIMARY, complement, bucket)
            part = (policy, 'native', bucket)
            expected = means.loc[(policy, bucket), 'nll'] - means.loc[('native', bucket), 'nll']
            close(lookup['point'], expected, name='Disjoint FFN swap decomposition')
            if part in indexed.index:
                row = contrast(*part)
                for key in ('point', 'lower_975', 'upper_975'):
                    close(row[key], lookup[key], name='Equivalent paired FFN contrasts')
            else:
                part, row = (PRIMARY, complement, bucket), lookup
            add('split', policy, *part, row)
    for bucket in BUCKETS:
        add('buckets', PRIMARY, PRIMARY, 'native', bucket, contrast(PRIMARY, 'native', bucket))
    points = pd.DataFrame(estimates)
    for column in ('point', 'lower_975', 'upper_975'):
        points[f'{column}_millinats'] = 1000 * points[column]
    return dict(points=points, placement=means.reset_index().assign(source=f'analysis/{FFN_RUN}/pooled.csv'))


def plot_ffn(points, placement):
    counts = placement.set_index(['policy', 'bucket']).loc[PRIMARY, 'all']
    fig, axes = mf.plt.subplots(1, 2, figsize=(14, 8))
    fig.subplots_adjust(left=.15, right=.85, top=.73, bottom=.18, wspace=1.12)
    mf.heading(fig, 'Which FFN swaps change prediction loss?', '4 fixed models · 2,048 documents · Paired 97.5% intervals')
    fig.text(.06, .815, f"{counts['switched']:,} swaps  ·  {counts['different_input_switched']:,} different-input swaps",
             fontsize=12, color=mf.SLATE)
    names = {PRIMARY: 'All swaps', SAME: 'Same input', DIFFERENT: 'Different input'}
    for ax, panel, title in zip(axes, ('split', 'buckets'), ('A  Swap subsets', 'B  All swaps by bucket'), strict=True):
        rows = points.loc[points['panel'].eq(panel)]
        labels = []
        for y, row in enumerate(rows.itertuples(index=False)):
            label = BUCKET_NAMES[row.bucket]
            if panel == 'split':
                label = f'{label} · {names[row.display_policy]}'
            labels.append(label)
            if y % 2 == 0:
                ax.axhspan(y - .47, y + .47, color=mf.PALE, zorder=0)
            color = mf.BLUE if row.display_policy == PRIMARY else mf.TEAL
            ax.hlines(y, row.lower_975_millinats, row.upper_975_millinats, lw=1.1, color=color, zorder=3)
            ax.plot(row.point_millinats, y, 'o', color=color, ms=5, zorder=4)
            ax.text(1.035, y, f'{row.point_millinats:+.4f}\nn = {row.n:,}', transform=ax.get_yaxis_transform(),
                    fontsize=9.5, va='center', color=color)
        ax.set_title(title, loc='left', weight='bold', pad=12)
        ax.set(yticks=range(len(labels)), yticklabels=labels, ylim=(len(labels) - .5, -.5),
               xlabel='Δ NLL vs. native (millinats)')
        mf.axis_range(ax, rows.rename(columns={'lower_975_millinats': 'lower_millinats',
                                               'upper_975_millinats': 'upper_millinats'}), ticks=4)
        ax.tick_params(labelsize=10)
    return fig


def review_tables(pooled, manifest):
    settings = manifest['settings']
    assert len(manifest['runs']) == 4 and tuple(settings['arms']) == REVIEW_ARMS
    lo, hi = settings['test_rows']
    assert hi - lo == 1536
    fitted = settings['fitted_rates']
    assert set(fitted) == {'rps7'}
    rate_policies = settings['rate_policies']
    assert tuple(sorted(rate_policies.values())) == RATES
    assert rate_policies['frozen'] == 0. and rate_policies['ordinary'] == 1.
    assert all(policy.startswith('rate_') for policy in rate_policies.keys() - {'frozen', 'ordinary'})
    ordered = sorted(rate_policies, key=rate_policies.__getitem__)
    support = {(arm, policy) for arm in REVIEW_ARMS for policy in ordered}
    support |= {('rps7', policy) for policy in (*settings['holds'], 'deploy_restore_theta', 'fit_lr')}
    keys = ['arm', 'policy', 'bucket']
    rows = pooled.loc[pooled['split'].eq('test')].set_index(keys, verify_integrity=True)
    assert set(rows.index) == {(arm, policy, bucket) for arm, policy in support for bucket in BUCKETS}
    assert rows[['model', 'lm']].eq('pooled').all().all() and rows['n_models'].eq(4).all()
    counts = rows.loc[('rps7', 'frozen'), 'n']
    check_counts(counts, 1536 * SPAN)
    bucket_index = rows.index.get_level_values('bucket')
    np.testing.assert_array_equal(rows['n'], counts.loc[bucket_index])
    assert np.isfinite(rows['nll_sum']).all() and rows['nll_sum'].ge(0).all()
    close(rows['nll'], rows['nll_sum'] / rows['n'], name='Pooled review NLL')
    for (arm, policy), group in rows.groupby(level=['arm', 'policy'], sort=False):
        values = group.droplevel(['arm', 'policy'])
        close(values['delta_vs_frozen'], values['nll'] - rows.loc[(arm, 'frozen'), 'nll'].loc[values.index],
              name='Archived within-arm drift')
        rate = fitted[arm] if policy == 'fit_lr' else rate_policies[policy] if policy in rate_policies else 1.
        assert values['rate'].eq(rate).all(), (arm, policy)
    points = []
    origin = rows.loc[('rps7', 'frozen'), 'nll']
    for arm in REVIEW_ARMS:
        policies = [*ordered, *SPECIAL] if arm == 'rps7' else ordered
        for policy in policies:
            common, rare = (rows.loc[(arm, policy, bucket)] for bucket in ('common', 'tail'))
            points.append(dict(arm=arm, policy=policy, rate=common['rate'], on_path=policy in rate_policies,
                               common_nll=common['nll'], rare_nll=rare['nll'], common_n=common['n'], rare_n=rare['n'],
                               reference_arm='rps7', reference_policy='frozen', common_reference=origin['common'],
                               rare_reference=origin['tail'], common_gain=1000 * (origin['common'] - common['nll']),
                               rare_damage=1000 * (rare['nll'] - origin['tail']), n_models=4, documents=1536,
                               source=f'analysis/{REVIEW_RUN}/pooled.csv'))
    return dict(points=pd.DataFrame(points))


def plot_review(points):
    fig, axes = mf.plt.subplots(1, 2, figsize=(14, 7.4))
    fig.subplots_adjust(left=.085, right=.97, top=.72, bottom=.14, wspace=.27)
    mf.heading(fig, 'Common gain and rare damage during review', '4 fixed models · 1,536 test documents · Reference: frozen rps7')
    styles = {'rps7': (mf.BLUE, '-'), 'vds7': (mf.SLATE, '--')}
    handles = [mf.Line2D([], [], color=color, ls=line, marker='o', label=arm)
               for arm, (color, line) in styles.items()]
    handles.extend(mf.Line2D([], [], color=color, marker=marker, ls='none', label=label)
                   for label, color, marker in SPECIAL.values())
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.054, .838), ncol=5, frameon=False, fontsize=11)
    full, zoom = axes
    for ax, title in ((full, 'Full measured paths'), (zoom, 'Review outcomes at similar common gains')):
        ax.axhline(0, color=mf.GRID)
        ax.axvline(0, color=mf.GRID)
        for arm, (color, line) in styles.items():
            path = points.loc[points['arm'].eq(arm) & points['on_path']].sort_values('rate')
            ax.plot(path['common_gain'], path['rare_damage'], color=color, ls=line, marker='o', ms=4, lw=1.4)
            ends = path.loc[path['policy'].isin(('frozen', 'ordinary'))]
            ax.scatter(ends['common_gain'], ends['rare_damage'], color=color, s=26, zorder=3)
        for policy, (_, color, marker) in SPECIAL.items():
            point, = points.loc[points['policy'].eq(policy)].itertuples(index=False)
            size = 96 if ax is zoom and policy in ('hold_theta', 'fit_lr') else 68
            ax.scatter(point.common_gain, point.rare_damage, marker=marker, color=color, s=size,
                       edgecolor='white', linewidth=.75, zorder=4)
        ax.set_title(title, loc='left', weight='bold', pad=12)
        ax.set(xlabel='Common gain (millinats)', ylabel='Rare damage (millinats)')
        ax.set_axisbelow(True)
        ax.grid(color=mf.GRID, lw=.65)
    zoom.set(xlim=(10.4, 11.3), ylim=(70, 82))
    indexed = points.set_index(['arm', 'policy'])
    callouts = (
        ('vds7', 'ordinary', 'vds7 ordinary', mf.SLATE, (16, -13), 'left'),
        ('rps7', 'hold_theta', 'rps7 hold θ', mf.TEAL, (-17, 13), 'right'),
        ('rps7', 'fit_lr', 'rps7 matched rate', mf.ORANGE, (16, -13), 'left'),
    )
    ordinary = indexed.loc[('vds7', 'ordinary')]
    zoom.scatter(ordinary['common_gain'], ordinary['rare_damage'], color=mf.SLATE, s=56,
                 edgecolor='white', linewidth=.75, zorder=4)
    for arm, policy, label, color, offset, align in callouts:
        point = indexed.loc[(arm, policy)]
        x, y = point['common_gain'], point['rare_damage']
        zoom.annotate(f'{label}\n({x:.3f}, {y:.3f})', xy=(x, y), xytext=offset, textcoords='offset points',
                      ha=align, va='center', fontsize=9.5, color=color, zorder=5,
                      bbox=dict(facecolor='white', edgecolor='none', pad=1.5),
                      arrowprops=dict(arrowstyle='-', color=color, lw=.8, shrinkB=5))
    return fig


def plot_architecture():
    fig = mf.plt.figure(figsize=(14, 8))
    mf.heading(fig, 'Four K-only answer experts', 'Training uses four answer distributions · Deployment executes one')
    ax = fig.add_axes([.055, .055, .89, .78], xlim=(0, 144), ylim=(0, 83), frameon=False)
    ax.set_axis_off()

    def box(x, y, w, h, label, *, fill=mf.PALE, edge=mf.GRID, size=11):
        mf.box(ax, x, y, w, h, label, fill=fill, edge=edge, size=size)

    def arrow(x0, y0, x1, y1, color=mf.SLATE):
        mf.arrow(ax, (x0, y0), (x1, y1), color=color)

    def segment(xs, ys, color=mf.SLATE, **style):
        ax.plot(xs, ys, color=color, lw=1.25, **style)

    ax.text(0, 80, 'Training', weight='bold', fontsize=15)
    box(18, 72, 23, 9, 'Visible prefix cues')
    box(47, 72, 24, 9, 'Prefix router', fill='#E7EEF9', edge=mf.BLUE)
    box(77, 72, 22, 9, r'Prior $\pi_0,\ldots,\pi_3$', fill='#E7EEF9', edge=mf.BLUE)
    box(107, 72, 36, 9, r'Observed answer $y$', fill='#FAEFE5', edge=mf.ORANGE)
    arrow(41.5, 76.5, 46.5, 76.5)
    arrow(71.5, 76.5, 76.5, 76.5, mf.BLUE)

    ax.text(0, 63, 'Query and table', weight='bold', fontsize=12)
    ax.text(0, 56.5, r'$q$ · place and item', fontsize=11)
    ax.text(0, 50, r'Frozen $W=Q_0K_0^\top/\sqrt{d}$', fontsize=11)
    ax.text(1, 44, 'Key', fontsize=10, weight='bold')
    ax.text(12, 44, 'Color', fontsize=10, weight='bold')
    for r, color in enumerate(('Blue', 'Green', 'Gold', 'Red'), 1):
        ax.text(1, 44 - 4.3 * r, rf'$k_{r}$', fontsize=10)
        ax.text(12, 44 - 4.3 * r, color, fontsize=10)
    ax.text(0, 22, 'Illustrative rows', fontsize=9, color=mf.SLATE)
    ax.text(33, 66, 'Key gain', weight='bold', fontsize=11)
    ax.text(55, 66, 'Score each row', weight='bold', fontsize=11)
    ax.text(83, 66, 'Read and predict', weight='bold', fontsize=11)
    centers = (59, 48, 37, 26)
    segment([28, 28], [26, 59])
    segment([22, 28], [45, 45])
    for e, y in enumerate(centers):
        gain = r'Public $g_0=\mathbf{1}$' if e == 0 else rf'Private signed $g_{e}$'
        box(32, y - 4, 19, 8, gain, size=10)
        box(55, y - 4, 23, 8, r'$s_{er}=(qW)\cdot(k_r\odot g_e)$', size=10)
        box(82, y - 4, 23, 8, 'Row softmax · shared $V$\n' + rf'Color softmax → $p_{e}(y)$', size=9.5)
        arrow(28, y, 31.6, y)
        arrow(51.4, y, 54.6, y)
        arrow(78.4, y, 81.6, y)
        segment([105.4, 109], [y, y])
    segment([109, 109], [26, 59])
    box(113, 39, 30, 20, 'Answer posterior\n' + r'$r_e=\frac{\pi_e p_e(y)}{\sum_h\pi_h p_h(y)}$',
        fill='#FAEFE5', edge=mf.ORANGE, size=12)
    arrow(109, 49, 112.6, 49)
    arrow(125, 71.6, 125, 59.4, mf.ORANGE)
    segment([91, 91, 115, 115], [71.6, 69.5, 69.5, 62], color=mf.BLUE)
    arrow(115, 62, 115, 59.4, mf.BLUE)
    for x, label in ((25, 'Router'), (43, 'Private gains'), (61, 'Shared V')):
        box(x, 12, 16, 6.5, label, fill='#FAEFE5', edge=mf.ORANGE, size=9.5)
        arrow(x + 8, 20.5, x + 8, 18.9, mf.ORANGE)
    segment([33, 128, 128], [20.5, 20.5, 38.6], color=mf.ORANGE, ls='--')
    ax.text(80, 16.5, r'If $\pi_0\geq .95$: hold router and private gains', fontsize=10, color=mf.ORANGE)
    ax.text(80, 12, 'Shared V still learns', fontsize=10, color=mf.ORANGE)
    ax.plot([0, 143], [9.5, 9.5], color=mf.GRID, lw=1)
    ax.text(0, 4.5, 'Deployment', weight='bold', fontsize=14, va='center')
    box(23, 1, 25, 7, 'Visible prefix router')
    box(54, 1, 24, 7, r'Top-1 $e^*=\arg\max_e\pi_e$', fill='#E7EEF9', edge=mf.BLUE, size=10)
    box(84, 1, 26, 7, 'One row read · shared V')
    box(116, 1, 27, 7, 'Color prediction')
    for left, right in ((48, 54), (78, 84), (110, 116)):
        arrow(left + .4, 4.5, right - .4, 4.5, mf.BLUE)
    return fig


def build(inputs, only):
    if only == 'native':
        manifest = inputs.manifest(NATIVE_RUN, 'v5_qk_align_probe')
        tables = native_tables(inputs.csv(NATIVE_RUN, manifest, 'accuracy.csv'), manifest)
        return plot_native(tables['points']), tables
    if only == 'ffn':
        manifest = inputs.manifest(FFN_RUN, 'v5_ffn_validate')
        tables = ffn_tables(inputs.csv(FFN_RUN, manifest, 'paired.csv'),
                            inputs.csv(FFN_RUN, manifest, 'pooled.csv'), manifest)
        return plot_ffn(**tables), tables
    if only == 'review':
        manifest = inputs.manifest(REVIEW_RUN, 'v5_v18_protect')
        tables = review_tables(inputs.csv(REVIEW_RUN, manifest, 'pooled.csv'), manifest)
        return plot_review(**tables), tables
    for name in ARCH_SOURCES:
        inputs.read(Path(__file__).resolve().with_name(name), 'architecture_source')
    return plot_architecture(), {}


def render(root, out, only):
    stem = STEMS[only]
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the execution root'
    inputs = SealedInputs(root)
    source = inputs.read(Path(__file__).resolve(), 'plot_source')
    inputs.read(Path(mf.__file__).resolve(), 'plot_source')
    inputs.read(Path(__file__).resolve().with_name('meeting_evidence.py'), 'plot_source')
    if only == 'native':
        inputs.read(Path(__file__).resolve().with_name('qk_report.py'), 'plot_source')
    fig, tables = build(inputs, only)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        mf.export(fig, stage, stem, **tables, hashes=pd.DataFrame(inputs.hashes))
        (stage / f'{stem}_source.py').write_bytes(source)
        files = sorted(stage.iterdir())
        for path in files:
            target = out / path.name
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
        for path in files:
            (out / path.name).hardlink_to(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', choices=STEMS, required=True)
    args = parser.parse_args(argv)
    render(args.root, args.out, args.only)


if __name__ == '__main__':
    main()
