"""Render meeting figures for exception retention and DCLM validation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import meeting_core as mc
from meeting_figures import (BLUE, DARK, GRID, ORANGE, PALE, SLATE, TEAL, Line2D,
                             MaxNLocator, caption, export, heading, np, pd, plt,
                             style_axis, whisker)
from meeting_transfer import MARKS, RULES


KEEP_WORLDS = tuple(range(173701, 173741))
KEEP = {
    'likelihood': ('Likelihood only', SLATE, 'o', '--'),
    'same_anchor': ('Same-pair anchor', ORANGE, 's', '-.'),
    'wrong_anchor': ('Wrong targets', '#793F82', 'v', ':'),
    'local_anchor': ('Recombined, tables only', TEAL, '^', '--'),
    'anchor': ('Recombined pairs', BLUE, 'D', '-'),
}
PANELS = {
    'new_rare': 'New exceptions', 'held_common': 'Other ordinary pairs',
    'old_rare': 'Prior exceptions', 'old_common': 'Known ordinary pairs',
}
PAST_ARMS = {
    'past': ('Recombined past pairs', BLUE, 'D'),
    'replay': ('Sampled past pairs', TEAL, 's'),
    'local_past': ('Recombined past pairs, tables only', BLUE, '^'),
    'local_replay': ('Sampled past pairs, tables only', TEAL, '^'),
    'soft_past': ('Interpolated past features', '#793F82', 'D'),
    'past_wrong': ('Recombined past pairs, wrong targets', BLUE, 'x'),
    'replay_wrong': ('Sampled past pairs, wrong targets', TEAL, 'x'),
    'soft_wrong': ('Interpolated past features, wrong targets', '#793F82', 'x'),
}
METHODS = {
    'freeze': ('Frozen', SLATE, 'o'), 'likelihood': ('Likelihood only', DARK, 'o'),
    'anchor': ('Recombined pairs, may include held pairs', ORANGE, 's'), **PAST_ARMS,
}
PAST_METRICS = {
    'early_new': ('New exceptions\nMean at 8, 16, 32', 'new_rare', (8, 16, 32)),
    'final_new': ('New exceptions\nAt 128', 'new_rare', (128,)),
    'final_held': ('Other ordinary pairs\nAt 128', 'held_common', (128,)),
    'final_old': ('Prior exceptions\nAt 128', 'old_rare', (128,)),
}
REAL_ARMS = {
    'vr0s7': ('Separate Q/K', BLUE, 'o', '-'),
    'vr1s7': ('Alternate heads', TEAL, 's', '--'),
    'vr2s7': ('Swapped roles', '#793F82', '^', '-.'),
    'jfs7': ('Single gate', ORANGE, 'v', '--'),
    'jls6': ('Linear', SLATE, 'D', ':'),
}
BUCKETS = {
    'all': 'All tokens', 'common': 'Common tokens', 'tail': 'Tail tokens',
    'tail_first': 'First tail mention', 'tail_linked': 'Repeated tail, same pair',
    'tail_separate': 'Repeated tail, new pair',
}
REAL_FIELDS = ['top1_minus_native_nll', 'top1_nll']
DCLM = 'analysis/v09heldrep'


def channel_rows(inputs, tag, worlds, arms):
    bundle = 'analysis/' + tag
    frame = inputs.read(bundle, 'curves.csv')
    manifest = inputs.manifest(bundle)
    assert manifest['kind'] == 'v5_qk_new_pairs'
    settings = manifest['settings']
    assert sorted(settings['worlds']) == list(worlds) and tuple(settings['updates']) == MARKS
    assert set(arms) <= set(settings['arms'])
    keys = ['world', 'arm', 'update', 'panel', 'rule']
    use = frame['inference'].eq('channels') & frame['arm'].isin(arms)
    rows = frame.loc[use].set_index(keys, verify_integrity=True).sort_index()
    wanted = pd.MultiIndex.from_tuples(
        [(world, arm, step, panel, rule) for world in worlds for arm in arms for step in MARKS
         for panel, rules in RULES.items() for rule in rules], names=keys).sort_values()
    assert rows.index.equals(wanted), tag
    assert rows['n'].eq(384).all() and rows['accuracy'].between(0, 1).all()
    initial = rows.xs(0, level='update')['accuracy'].unstack('arm').to_numpy()
    np.testing.assert_array_equal(initial, np.broadcast_to(initial[:, :1], initial.shape))
    if 'freeze' in arms:
        frozen = rows.xs('freeze', level='arm')['accuracy'].unstack('update').to_numpy()
        np.testing.assert_array_equal(frozen, np.broadcast_to(frozen[:, :1], frozen.shape))
    return rows.reset_index().assign(input_run=tag)


def world_accuracy(rows):
    keys = ['world', 'arm', 'panel', 'update', 'input_run']
    return (rows.groupby(keys, as_index=False)['accuracy'].mean()
            .assign(accuracy_percent=lambda data: 100 * data['accuracy']))


def estimates(rows, keys, worlds, seed):
    estimate = mc.intervals(seed, worlds)
    result = []
    for key, group in rows.groupby(keys, sort=False):
        group = group.sort_values('world')
        np.testing.assert_array_equal(group['world'], worlds)
        result.append(dict(zip(keys, key, strict=True), **estimate(group['accuracy_percent'])))
    return pd.DataFrame(result)


def line_legend(fig, methods, columns):
    fig.legend(handles=[Line2D([], [], color=color, marker=marker, ls=style, label=name)
                        for name, color, marker, style in methods.values()],
               loc='upper left', bbox_to_anchor=(.055, .85), ncol=columns, frameon=False)


def line_axis(ax, name):
    ax.set_title(name, loc='left', weight='bold', pad=10)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)


def keep(inputs):
    rules = channel_rows(inputs, 'q33a', KEEP_WORLDS, KEEP)
    worlds = world_accuracy(rules)
    points = estimates(worlds, ['panel', 'arm', 'update'], KEEP_WORLDS, 121833)
    points['examples_per_new_pair'] = points['update']
    worlds['examples_per_new_pair'] = worlds['update']
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    fig.subplots_adjust(left=.09, right=.96, bottom=.17, top=.75, wspace=.26, hspace=.48)
    heading(fig, '18   Learning and retention with routing anchors',
            'Q33 confirmation · 40 worlds · blended-key inference')
    line_legend(fig, KEEP, 5)
    for ax, (panel, label) in zip(axes.flat, PANELS.items(), strict=True):
        block = points.loc[points['panel'].eq(panel)]
        line_axis(ax, label)
        for i, (arm, (_, color, marker, style)) in enumerate(KEEP.items()):
            rows = block.loc[block['arm'].eq(arm)].sort_values('update')
            x = np.arange(len(MARKS)) + (i - 2) * .045
            ax.vlines(x, rows['lower'], rows['upper'], color=color, lw=.85, alpha=.55)
            ax.plot(x, rows['point'], color=color, ls=style, marker=marker, ms=5,
                    markerfacecolor='white', lw=1.65, zorder=3 + i)
        ax.set(xticks=range(len(MARKS)), xticklabels=MARKS, ylabel='Accuracy (%)')
        ax.margins(y=.10)
    fig.supxlabel('Examples per new pair', y=.115)
    caption(fig, 'Other ordinary pairs were probed without labels.\n'
                 'Means weight rules equally within each world. Bars show 95% world bootstrap intervals. Panels use separate accuracy scales.')
    return fig, dict(rules=rules, worlds=worlds, estimates=points)


def exposure_counts(probes, mappings, worlds, arms):
    """Count eligible endpoint occurrences with multiplicity, even within one chord."""
    assert mappings['pair'].isin(range(144)).all() and mappings['rule'].isin(range(4)).all()
    mappings.set_index(['world', 'pair'], verify_integrity=True)
    mapped = mappings.groupby(['world', 'rule']).size().unstack('rule')
    np.testing.assert_array_equal(mapped.index, worlds)
    np.testing.assert_array_equal(mapped.columns, range(4))
    np.testing.assert_array_equal(mapped.to_numpy(), np.tile([6, 2, 2, 2], (len(worlds), 1)))
    held = {world: dict(zip(group['pair'], group['rule'], strict=True)) for world, group in mappings.groupby('world')}
    probes = mc.grid(probes, world=worlds, arm=arms, update=range(1, 129))
    pairs = []
    for row in probes.itertuples(index=False):
        first, second = json.loads(row.pair_ids), json.loads(row.second_pair_ids)
        assert len(first) == row.probe_count <= 64
        soft = row.arm in ('soft_past', 'soft_wrong')
        assert len(second) == (len(first) if soft else 0)
        endpoints = first + second
        assert all(pair in range(144) for pair in endpoints)
        mapping = held[row.world]
        common = sum(pair in mapping and mapping[pair] == 0 for pair in endpoints)
        new = sum(pair in mapping and mapping[pair] != 0 for pair in endpoints)
        assert common == new == 0, (row.world, row.arm, row.update, common, new)
        pairs.append(dict(world=row.world, arm=row.arm, probe_count=row.probe_count,
                          second_partner_count=len(second), endpoint_count=len(endpoints),
                          held_common_count=common, new_rare_count=new,
                          probes_csv=row.input_csv))
    counts = (pd.DataFrame(pairs).groupby(['world', 'arm', 'probes_csv'], as_index=False).sum())
    sources = mappings[['world', 'input_csv']].drop_duplicates().rename(columns={'input_csv': 'mappings_csv'})
    return counts.merge(sources, on='world', validate='many_to_one')


def past_tables(inputs):
    parts, audits = [], []
    for suffix, worlds in (('a', mc.DEV[:1]), ('b', mc.DEV[1:])):
        for prefix, arms in (('q31', ('freeze', 'likelihood')), ('q32', ('anchor',)), ('q34', tuple(PAST_ARMS))):
            tag = prefix + suffix
            parts.append(channel_rows(inputs, tag, worlds, arms))
        bundle = 'analysis/q34' + suffix
        settings = inputs.manifest(bundle)['settings']
        assert settings['study'] == 'past'
        audits.append(exposure_counts(inputs.read(bundle, 'probes.csv'), inputs.read(bundle, 'mappings.csv'),
                                      worlds, tuple(settings['arms'])))
    rules = pd.concat(parts, ignore_index=True)
    initial = rules.loc[rules['update'].eq(0)].pivot(index=['world', 'panel', 'rule'], columns='arm', values='accuracy').to_numpy()
    np.testing.assert_array_equal(initial, np.broadcast_to(initial[:, :1], initial.shape))
    curves = world_accuracy(rules)
    cells = []
    for metric, (_, panel, steps) in PAST_METRICS.items():
        selected = curves.loc[curves['panel'].eq(panel) & curves['update'].isin(steps)]
        cells.append(selected.groupby(['world', 'arm', 'input_run'], as_index=False)['accuracy_percent'].mean()
                     .assign(metric=metric, panel=panel, updates=' '.join(map(str, steps))))
    worlds = pd.concat(cells, ignore_index=True)
    points = estimates(worlds, ['metric', 'arm'], mc.DEV, 121834)
    return dict(rules=rules, worlds=worlds, estimates=points, probe_audit=pd.concat(audits, ignore_index=True))


def past(inputs):
    tables = past_tables(inputs)
    points = tables['estimates'].set_index(['metric', 'arm'], verify_integrity=True)
    fig, axes = plt.subplots(1, 4, figsize=(18.0, 8.5), sharey=True)
    fig.subplots_adjust(left=.275, right=.97, bottom=.20, top=.77, wspace=.32)
    heading(fig, '19   Can past inputs alone protect routing?',
            'Q31–Q34 development worlds · 40 matched worlds · blended-key inference')
    for i, (ax, (metric, (title, _, _))) in enumerate(zip(axes, PAST_METRICS.items(), strict=True)):
        ax.set_title(title, loc='left', weight='bold', fontsize=13, pad=12)
        for y, (arm, (_, color, marker)) in enumerate(METHODS.items()):
            row = points.loc[metric, arm]
            whisker(ax, y, row['point'], row['lower'], row['upper'], color, marker)
        ax.set(yticks=range(len(METHODS)), ylim=(len(METHODS) - .5, -.5))
        style_axis(ax)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(axis='x', style='plain', useOffset=False)
        if i == 0:
            ax.set_yticklabels([label for label, *_ in METHODS.values()])
        else:
            ax.tick_params(labelleft=False)
    fig.supxlabel('Accuracy (%)', x=.62, y=.125)
    caption(fig, 'The recombined anchor may probe held pairs without labels. The past-only probe audit covers both endpoints of each interpolation.\n'
                 'Means weight rules and worlds equally. Whiskers show 95% world bootstrap intervals. Frozen predictions are constant across updates.')
    return fig, tables


def real_tables(frame):
    selected = frame.loc[frame['arm'].isin(REAL_ARMS) & frame['bucket'].isin(BUCKETS)]
    pooled = selected.loc[selected['model'].eq('pooled')]
    steps = sorted(pooled['step'].unique())
    assert steps[0] == 0 and steps[-1] == 192 and 128 in steps
    assert all(step % 1 == 0 for step in steps)
    pooled = mc.grid(pooled, arm=REAL_ARMS, bucket=BUCKETS, step=steps)
    models = selected.loc[selected['model'].ne('pooled')]
    model_ids = sorted(models['model'].unique())
    assert len(model_ids) == 4
    models = mc.grid(models, arm=REAL_ARMS, bucket=BUCKETS, step=steps, model=model_ids)
    assert np.isfinite(selected[REAL_FIELDS].to_numpy()).all()
    assert selected['top1_nll'].ge(0).all()
    means = models.groupby(['arm', 'bucket', 'step'], as_index=False)[REAL_FIELDS].mean()
    checked = pooled.merge(means, on=['arm', 'bucket', 'step'], suffixes=('', '_model_mean'), validate='one_to_one')
    for field in REAL_FIELDS:
        np.testing.assert_allclose(checked[field], checked[field + '_model_mean'], rtol=0, atol=1e-10)
    return dict(source=selected, curves=checked.assign(input_tokens=checked['step'] * 4096,
                     top1_minus_native_millinats=1000 * checked['top1_minus_native_nll']))


def real(inputs):
    pooled = inputs.read(DCLM, 'curves.csv')
    models = inputs.read(DCLM, 'model_summary.csv')
    tables = real_tables(pd.concat([pooled, models], ignore_index=True))
    points = tables['curves']
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 10.4), sharex=True)
    fig.subplots_adjust(left=.095, right=.965, bottom=.17, top=.75, wspace=.30, hspace=.43)
    heading(fig, '20   Top-1 loss on held-out DCLM documents',
            'V09 · 2,048 evaluation documents · mean across four models')
    line_legend(fig, REAL_ARMS, 5)
    boundary, end = 128 * 4096, 192 * 4096
    ticks = (0, 64 * 4096, boundary, end)
    for ax, (bucket, title) in zip(axes.flat, BUCKETS.items(), strict=True):
        line_axis(ax, title)
        ax.axvspan(boundary, end, facecolor=PALE, zorder=0)
        ax.axvline(boundary, color=SLATE, lw=.9, zorder=1)
        ax.axhline(0, color=SLATE, lw=.9, zorder=1)
        for arm, (_, color, marker, style) in REAL_ARMS.items():
            rows = points.loc[points['bucket'].eq(bucket) & points['arm'].eq(arm)].sort_values('step')
            ax.plot(rows['input_tokens'], rows['top1_minus_native_millinats'], color=color, ls=style,
                    marker=marker, ms=5, lw=1.65, markevery=[-1])
        ax.set(xlim=(0, end * 1.025), xticks=ticks, xticklabels=[f'{tick:,}' for tick in ticks])
        ax.tick_params(axis='x', labelsize=10)
    fig.supxlabel('Input tokens since continuation began', y=.118)
    fig.supylabel('Top-1 minus native NLL (millinats)', x=.025, y=.45)
    caption(fig, 'Lower is better. Shading marks common-only review, which starts after 524,288 input tokens.')
    return fig, tables


FIGURES = {'18_keep': keep, '19_past': past, '20_real': real}


def render(root, out):
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the experiment root'
    out.mkdir(parents=True, exist_ok=True)
    for path in out.iterdir():
        if any(path.name.startswith((stem + '.', stem + '_')) for stem in FIGURES):
            raise FileExistsError(path)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for stem, build in FIGURES.items():
            inputs = mc.SealedCSVs(root)
            fig, tables = build(inputs)
            hashes = inputs.provenance().to_dict('records')
            for source in (Path(__file__).resolve(), Path(__file__).with_name('meeting_transfer.py').resolve()):
                hashes.append(dict(kind='plot_source', file=str(source), sha256=sha256(source.read_bytes()).hexdigest()))
            for bundle, (_, raw, _) in inputs.manifests.items():
                name = f'{stem}_{Path(bundle).name}_input_manifest.json'
                (stage / name).write_bytes(raw)
                hashes.append(dict(kind='manifest_copy', file=bundle + '/manifest.json',
                                   sha256=sha256(raw).hexdigest(), exported_file=name))
            export(fig, stage, stem, hashes=pd.DataFrame(hashes), **tables)
            members = sorted(stage.glob(stem + '.*')) + sorted(stage.glob(stem + '_*'))
            files = {path.name: sha256(path.read_bytes()).hexdigest() for path in members}
            manifest = stage / f'{stem}_manifest.json'
            manifest.write_text(json.dumps(dict(figure=stem, files=files), indent=2) + '\n', encoding='utf-8')
            checked = json.loads(manifest.read_text(encoding='utf-8'))['files']
            assert all(sha256((stage / name).read_bytes()).hexdigest() == digest for name, digest in checked.items())
        for path in sorted(stage.iterdir()):
            (out / path.name).hardlink_to(path)


LEARNING_METHODS = {
    'shared': ('Shared weights', DARK, 'o', '--'),
    'tiedEqual': ('Shared weights, separate Adam', SLATE, 's', ':'),
    'safe': ('Protected four reads', TEAL, '^', '-.'),
    'single': ('Single K read', BLUE, 'D', '--'),
    'feedback': ('Single K read with feedback', ORANGE, 'v', '-'),
}
LEARNING_FIELDS = ['step', 'tokens', 'panel', 'e', 'n', 'accuracy', 'risk']
REVIEW_METHODS = {'vps7': ('History', BLUE, 'o'), 'vds7': ('Contrast', ORANGE, 'D')}
REVIEW_COMPARISONS = {
    'mix_no_D': ('After mixed training\nRemove token term', 'Mixed checkpoint', 'Removed token term'),
    'final_no_D': ('After common review\nRemove token term', 'Review checkpoint', 'Removed token term'),
    'mix_wrong_word': ('After mixed training\nReplace token ID', 'Mixed checkpoint', 'Replaced token ID'),
    'final_wrong_word': ('After common review\nReplace token ID', 'Review checkpoint', 'Replaced token ID'),
}
REVIEW_COMPONENTS = {'shapley_content': 'Token term', 'shapley_gain': 'QK gains',
                     'shapley_gate': 'Router', 'shapley_context': 'Context'}


def load_learning(inputs, prefix, feedback):
    from io import BytesIO

    blocks = []
    for policy, tag in (('single', prefix + 'base'), ('feedback', prefix + feedback)):
        manifest = inputs.manifest(tag, 'v5_qk_aggregate')
        curves = inputs.csv(tag, manifest, 'curves.csv')
        selected = curves.loc[curves['inference'].eq('channels') & curves['panel'].eq('old_seen'),
                              ['world', *LEARNING_FIELDS]]
        blocks.append(selected.assign(policy=policy, source=f'analysis/{tag}/curves.csv'))
    worlds = sorted(blocks[0]['world'].unique())
    first = int(min(worlds))
    assert worlds == list(range(first, first + 40)), 'Expected 40 consecutive worlds'
    run = Path('v5') / (prefix + 'a')
    manifest = json.loads(inputs.read(run / 'manifest.json', 'manifest'))
    assert manifest['kind'] == 'v5_qk_run'
    for policy in ('shared', 'tiedEqual', 'safe'):
        for world in worlds:
            member = f'train/w{world}_{policy}/metrics.csv'
            path = run / member
            raw = inputs.read(path, 'member', manifest['files'][member])
            rows = pd.read_csv(BytesIO(raw), usecols=LEARNING_FIELDS, float_precision='round_trip')
            blocks.append(rows.loc[rows['panel'].eq('old_seen')].assign(world=world, policy=policy,
                                                                     source=path.as_posix()))
    return learning_tables(pd.concat(blocks, ignore_index=True))


def world_thresholds(points):
    import qk_report as qr

    flags = qr.thresholds(points)
    tail_joint_ok = all(points[qr.JOINT, 'old_seen', e]['accuracy'] >= qr.TAIL_ACC
                        and points[qr.JOINT, 'old_seen', e]['risk'] <= qr.TAIL_R for e in (1, 2, 3))
    strict = tail_joint_ok and all(flags[key] for key in ('warm_ok', 'hit', 'gate_mix', 'gate_post', 'tail_post_ok'))
    return dict(**flags, tail_joint_ok=tail_joint_ok, strict=strict)


def learning_tables(frame):
    import qk_report as qr

    rows = frame.loc[frame['panel'].eq('old_seen')]
    worlds = sorted(rows['world'].unique())
    first = int(min(worlds))
    assert worlds == list(range(first, first + 40)), 'Expected 40 consecutive worlds'
    steps = sorted(rows['step'].unique())
    required = {qr.WARM, qr.JOINT, qr.END, *qr.REVIEW_GRID, *(qr.WARM + k for k in qr.MIX_GRID)}
    assert required <= set(steps) and set(steps) <= set(qr.OLD_STEPS), 'Old-seen evaluation grid'
    keys = ['policy', 'world', 'step', 'e']
    grid = pd.MultiIndex.from_product((LEARNING_METHODS, worlds, steps, range(4)), names=keys)
    indexed = rows.set_index(keys, verify_integrity=True)
    assert indexed.sort_index().index.equals(grid.sort_values()), 'Incomplete or misaligned old-seen grid'
    rows = indexed.loc[grid].reset_index()
    assert rows['n'].eq(384).all() and rows['tokens'].eq(rows['step'] * qr.BATCH).all()
    assert rows['accuracy'].between(0, 1).all() and np.isfinite(rows['risk']).all()
    warm = rows.loc[rows['step'].eq(qr.WARM)].pivot(index=['world', 'e'], columns='policy', values='risk')
    common_start = warm.xs(0, level='e')
    rare_start = warm.loc[warm.index.get_level_values('e') != 0].groupby(level='world').mean()
    for start in (common_start, rare_start):
        assert (start.max(axis=1) - start.min(axis=1)).le(2e-6).all(), 'Unmatched warm risks'

    records = []
    for (policy, world), block in rows.groupby(['policy', 'world'], sort=False):
        metrics = {(r.step, r.panel, r.e): dict(accuracy=r.accuracy, risk=r.risk)
                   for r in block.itertuples(index=False)}
        records.append(dict(policy=policy, world=world, **world_thresholds(metrics)))
    outcomes = pd.DataFrame(records)
    rows = rows.loc[rows['step'].ge(qr.WARM)]
    group = ['policy', 'world', 'step', 'tokens']
    common = rows.loc[rows['e'].eq(0)].set_index(group)['risk'].rename('common_risk')
    rare = rows.loc[rows['e'].ne(0)].groupby(group, sort=False).agg(
        rare_risk=('risk', 'mean'), rare_accuracy=('accuracy', 'mean'))
    world_steps = rare.join(common, validate='one_to_one').reset_index()
    world_steps['updates'] = world_steps['step'] - qr.WARM
    world_steps['rare_accuracy_pct'] = 100 * world_steps.pop('rare_accuracy')
    world_steps = world_steps.merge(outcomes, on=['policy', 'world'], validate='many_to_one')
    points = world_steps.groupby(['policy', 'step', 'tokens', 'updates'], sort=False, as_index=False).agg(
        common_risk=('common_risk', 'mean'), rare_risk=('rare_risk', 'mean'),
        rare_accuracy_pct=('rare_accuracy_pct', 'mean'), worlds=('world', 'size'))
    confirmed = []
    for policy, block in outcomes.groupby('policy', sort=False):
        for k in qr.MIX_GRID:
            count = int((block['hit'] & block['confirm_k'].le(k)).sum())
            confirmed.append(dict(policy=policy, updates=k, step=qr.WARM + k, worlds=len(block),
                                  confirmed=count, confirmed_pct=100 * count / len(block)))
    return dict(source=rows, world_steps=world_steps, outcomes=outcomes, points=points,
                confirmed=pd.DataFrame(confirmed))


def plot_learning_validation(points, confirmed, prefix, figure_id):
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.3))
    fig.subplots_adjust(left=.105, right=.965, bottom=.175, top=.695, wspace=.28, hspace=.47)
    fig.text(.06, .955, f'{figure_id}   Learning rare functions from a matched start', fontsize=22, weight='bold', va='top')
    fig.text(.06, .903, f'{prefix.upper()}  /  40 paired synthetic worlds  /  Old-seen evaluation', fontsize=16, va='top')
    handles = [Line2D([], [], color=color, marker=marker, ls=style, lw=2.4, label=label)
               for label, color, marker, style in LEARNING_METHODS.values()]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.052, .867), ncol=3, frameon=False,
               fontsize=16, columnspacing=1.25)
    panels = (('rare_risk', 'Rare excess NLL (nats)'), ('common_risk', 'Common excess NLL (nats)'),
              ('rare_accuracy_pct', 'Rare accuracy'), ('confirmed_pct', 'Worlds with confirmed learning'))
    for ax, (field, title) in zip(axes.flat, panels, strict=True):
        confirmation = field == 'confirmed_pct'
        data = confirmed if confirmation else points
        ax.set_title(title, loc='left', fontsize=18, weight='bold', pad=9)
        ax.axvspan(384, 512, color='#ECEEF1', lw=0, zorder=0)
        ax.axvline(384, color=SLATE, lw=.9, alpha=.65)
        for i, (policy, (_, color, marker, style)) in enumerate(LEARNING_METHODS.items()):
            line = data.loc[data['policy'].eq(policy)].sort_values('updates')
            ax.plot(line['updates'], line[field], color=color, ls=style, lw=2.6 if i == 4 else 2.1,
                    marker=marker, markersize=6, markerfacecolor='white', zorder=3 + i,
                    drawstyle='steps-post' if confirmation else 'default',
                    markevery=[0, 3 + i, -1] if confirmation else [0, -1])
        ax.set(xlim=(-12, 524), xticks=(0, 96, 192, 288, 384, 512))
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID)
        ax.tick_params(labelsize=16, length=0, pad=6)
        ax.margins(y=.12)
        if field == 'rare_risk':
            assert points[field].gt(0).all(), 'Rare excess NLL must be positive on the logarithmic scale'
            ax.set_yscale('log')
        elif field.endswith('_pct'):
            ax.set_ylim(-4, 104)
            ax.set_yticks((0, 25, 50, 75, 100))
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        else:
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    fig.supxlabel('Batch updates since warm-up', y=.105, fontsize=17)
    fig.text(.06, .035, 'Excess NLL is relative to label-noise entropy. Gray marks common-only review.\n'
                       'Confirmation requires three consecutive rare passes with common protection through confirmation.',
             fontsize=16, color=SLATE, va='bottom')
    return fig


def review_estimates(frame):
    import meeting_figures as mf

    comparisons = (*REVIEW_COMPARISONS, *REVIEW_COMPONENTS, 'final_minus_mix')
    keys = ['arm', 'contrast']
    wanted = pd.MultiIndex.from_product((REVIEW_METHODS, comparisons), names=keys)
    keep = frame['bucket'].eq('tail') & frame['arm'].isin(REVIEW_METHODS) & frame['contrast'].isin(comparisons)
    rows = frame.loc[keep].set_index(keys, verify_integrity=True).loc[wanted].reset_index()
    assert np.isfinite(rows[['point', 'lower', 'upper']].to_numpy()).all()
    assert rows['lower'].le(rows['upper']).all()
    assert rows['n'].gt(0).all() and rows['n'].nunique() == 1
    points = rows.pivot(index='arm', columns='contrast', values='point')
    np.testing.assert_allclose(points[list(REVIEW_COMPONENTS)].sum(axis=1), points['final_minus_mix'],
                               atol=1e-10, rtol=0, err_msg='Shapley closure')
    labels = {key: f'{stage}: {change}' for key, (_, stage, change) in REVIEW_COMPARISONS.items()}
    labels.update(REVIEW_COMPONENTS, final_minus_mix='Total review change')
    return mf.intervals_in_millinats(rows.assign(
        method=rows['arm'].map({arm: style[0] for arm, style in REVIEW_METHODS.items()}),
        label=rows['contrast'].map(labels), plotted=rows['contrast'].ne('final_minus_mix')))


def plot_review_validation(estimates):
    fig = plt.figure(figsize=(15.5, 8.3))
    fig.text(.06, .955, '44   Low-frequency loss after common-only review', fontsize=22, weight='bold', va='top')
    fig.text(.06, .903, 'DCLM  /  Last-layer adaptation  /  Four models on the same held-out documents',
             fontsize=16, va='top')
    handles = [Line2D([], [], color=color, marker=marker, ls='none', ms=9, label=label)
               for label, color, marker in REVIEW_METHODS.values()]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.052, .853), ncol=2, frameon=False, fontsize=16)
    panels = (([.25, .22, .30, .49], 'Token-term controls', {key: label for key, (label, *_) in REVIEW_COMPARISONS.items()}),
              ([.685, .22, .28, .49], 'Components of review loss', REVIEW_COMPONENTS))
    for rect, title, labels in panels:
        ax = fig.add_axes(rect)
        selected = estimates.loc[estimates['contrast'].isin(labels)].set_index(['contrast', 'arm'])
        for y, contrast in enumerate(labels):
            if y % 2 == 0:
                ax.axhspan(y - .5, y + .5, color=PALE, zorder=0)
            for (arm, (_, color, marker)), offset in zip(REVIEW_METHODS.items(), (-.17, .17), strict=True):
                point = selected.loc[contrast, arm]
                whisker(ax, y + offset, point['point_millinats'], point['lower_millinats'],
                        point['upper_millinats'], color, marker)
        ax.axvline(0, color=SLATE, lw=1.15, zorder=2)
        ax.margins(x=.12)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set(yticks=range(len(labels)), yticklabels=list(labels.values()), ylim=(len(labels) - .5, -.5))
        ax.set_title(title, loc='left', fontsize=18, weight='bold', pad=12)
        style_axis(ax)
        ax.tick_params(labelsize=16)
    fig.supxlabel('Low-frequency NLL difference (millinats)', y=.134, fontsize=17)
    fig.text(.06, .034, 'Positive values indicate higher loss. Whiskers show paired 95% document bootstrap intervals.\n'
                       'Left: modified minus intact checkpoint. Right: Shapley contributions to review minus mixed training.',
             fontsize=16, color=SLATE, va='bottom')
    return fig


def render_validation(root, out, only, prefix, feedback, figure_id):
    from meeting_evidence import SealedInputs
    from meeting_feedback import export_one

    root, out = root.resolve(), out.resolve()
    assert out.is_dir() and not out.is_relative_to(root), '--out must be an existing directory outside the execution root'
    assert prefix.isidentifier() and feedback.isidentifier()
    inputs = SealedInputs(root)
    inputs.read(Path(__file__).resolve(), 'plot_source')
    if only == 'learning':
        import qk_report as qr

        inputs.read(Path(qr.__file__).resolve(), 'plot_source')
        tables = load_learning(inputs, prefix, feedback)
        fig = plot_learning_validation(tables['points'], tables['confirmed'], prefix, figure_id)
        stem = f'{figure_id}_validation'
    else:
        manifest = inputs.manifest('v15u9', 'v5_v15_exchange')
        estimates = review_estimates(inputs.csv('v15u9', manifest, 'paired.csv'))
        tables = dict(estimates=estimates)
        fig = plot_review_validation(estimates)
        stem = '44_review'
    export_one(inputs, out, stem, fig, tables)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', choices=('learning', 'review'))
    parser.add_argument('--prefix', default='q54')
    parser.add_argument('--feedback', default='rescue')
    parser.add_argument('--id', type=int, default=43)
    args = parser.parse_args(argv)
    if args.only is None:
        render(args.root, args.out)
    else:
        render_validation(args.root, args.out, args.only, args.prefix, args.feedback, args.id)


if __name__ == '__main__':
    main()
