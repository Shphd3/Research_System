"""Audit sealed matcher controls and render two publication figures."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from meeting_figures import (BLUE, ORANGE, SLATE, TEAL, Line2D, MaxNLocator,
                             caption, export, heading, np, pd, plt, style_axis, whisker)


WORLDS = tuple(range(173401, 173441))
WARM, JOINT, END = 384, 768, 896
CAP = JOINT - WARM
ATOL = 1e-6
SEED, DRAWS = 121823, 20_000
SIDES = ('qonly', 'kinit')
PANELS = ('old_seen', 'old_held', 'tail_seen', 'tail_held')
READS = ('hard', 'hard_cycle', 'pick0')
BOUNDARIES = (WARM, JOINT, END)
OLD_STEPS = (WARM, *(WARM + k for k in (1, 2, 4, 8)), *range(WARM + 12, JOINT + 1, 12),
             *(JOINT + k for k in (1, 4, 12, 32, 64, END - JOINT)))
MATCHERS = {'wbase': 'Aligned', 'wsign': 'Sign flip', 'wperm': 'Scrambled',
            'wtop4': 'Top four', 'wtop4perm': 'Scrambled top four', 'wdrop4': 'Drop top four'}
FREE_MATCHERS = ('wbase', 'wperm', 'wblank')
FAMILIES = {'q22': (0., tuple(MATCHERS), 'Gain only'),
            'q23a': (.08, FREE_MATCHERS, 'Main 0.08'),
            'q23b': (.025, FREE_MATCHERS, 'Exploratory 0.025'),
            'q23c': (.24, FREE_MATCHERS, 'Exploratory 0.24')}
FLAGS = ('warm_ok', 'hit', 'gate_mix', 'gate_post', 'tail_post_ok')
IDENTITY = ('stream_sha256', 'warm_sha256', 'data_sha256', 'prior_sha256', 'w_seed')
MEANS = ('restricted_k', 'e0_joint_risk', 'e0_post_risk', 'tail_joint_risk', 'tail_post_risk',
         'tail_held_joint_accuracy', 'stored_params', 'trainable_params', 'trainable_qk_params',
         'forward_mac', 'train_forward_mac_per_example', 'mix_seconds', 'review_seconds',
         'logical_seconds_with_prior')
SUMS = ('hit', 'strict', 'tail_review_correct_to_wrong', 'tail_review_before_correct',
        'tail_review_wrong_to_correct')
METRICS = (*MEANS, *SUMS)
PLOT_METRICS = ('restricted_k', 'tail_held_joint_accuracy')
CURVE_METRICS = ('accuracy', 'risk', 'attn_mass')
CURVE_KEYS = ['world', 'arm', 'inference', 'panel', 'step', 'e']
TABLES = ('worlds', 'summary', 'paired', 'paired_worlds', 'estimates', 'hashes')
STEMS = ('08_match', '09_free')


def read_tables(folder, name, init, free_lr, worlds, arms):
    path = folder / 'manifest.json'
    original = path.read_bytes()
    manifest = json.loads(original)
    config = manifest['config']
    required = dict(name=name, source='q20a', label='afree', operation='train', write='both', init=init, lr=.08)
    assert {key: config[key] for key in required} == required, name
    assert sorted(config['worlds']) == list(worlds) and sorted(config['arms']) == sorted(arms), name
    if free_lr:
        assert config['free_lr'] == free_lr, name
    else:
        assert 'free_lr' not in config or config['free_lr'] == 0, name
    tables, hashes = [], []
    for file in ('runs.csv', 'curves.csv'):
        raw = (folder / file).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == manifest['files'][file], (name, file)
        tables.append(pd.read_csv(BytesIO(raw), float_precision='round_trip'))
        hashes.append(dict(source_run=name, file=f'analysis/{name}/{file}', sha256=digest,
                           manifest_sha256=hashlib.sha256(original).hexdigest()))
    assert path.read_bytes() == original, name
    return *tables, hashes


def validate_tables(runs, curves, worlds, arms, init):
    assert runs['primary'].isin((True, False)).all()
    assert runs['primary'].eq(runs['inference'].eq('hard')).all()
    rows = runs.loc[runs['primary'].eq(True)].set_index(['world', 'arm'], verify_integrity=True).sort_index()
    expected = pd.MultiIndex.from_product((worlds, arms), names=['world', 'arm']).sort_values()
    assert rows.index.equals(expected), ('primary arm/world mismatch', init)
    for key in (*FLAGS, 'strict', 'joint_ok', 'w_initial_routes_verified'):
        assert rows[key].isin((True, False)).all(), key
    assert rows['w_initial_routes_verified'].eq(True).all()
    assert rows[list(IDENTITY)].notna().all().all()
    numeric = [*MEANS, *SUMS[2:], 'w_seed', 'w_public_norm', 'w_private_norm',
               'tail_joint_worst_risk', 'tail_joint_worst_accuracy']
    assert np.isfinite(rows[numeric].to_numpy(dtype=float)).all(), init
    steps = rows['restricted_k']
    assert steps.between(0, CAP).all() and steps.mod(1).eq(0).all()
    assert steps[~rows['hit'].eq(True)].eq(CAP).all()
    assert rows['tail_held_joint_accuracy'].between(0, 1).all()
    joint = rows['tail_joint_worst_risk'].le(.10) & rows['tail_joint_worst_accuracy'].ge(.95)
    assert rows['joint_ok'].eq(joint).all()
    assert rows['strict'].eq(joint & rows[list(FLAGS)].eq(True).all(axis=1)).all()
    if init == 'wblank':
        assert rows['w_private_norm'].eq(0).all()
    else:
        np.testing.assert_allclose(rows['w_private_norm'], rows['w_public_norm'], atol=0, rtol=ATOL)

    assert np.isfinite(curves[['world', 'step', 'e', 'n', *CURVE_METRICS]].to_numpy(dtype=float)).all()
    assert curves['n'].gt(0).all()
    curves = curves.set_index(CURVE_KEYS, verify_integrity=True).sort_index()
    panel_steps = [(panel, step) for panel in PANELS for step in (OLD_STEPS if panel == 'old_seen' else BOUNDARIES)]
    wanted = pd.MultiIndex.from_tuples(
        [(world, arm, read, panel, step, e) for world in worlds for arm in arms for read in READS
         for panel, step in panel_steps for e in range(4)], names=CURVE_KEYS).sort_values()
    assert curves.index.equals(wanted), ('curve grid mismatch', init)
    endpoint = curves.xs(('hard', 'old_seen'), level=('inference', 'panel'))
    for step, field in ((JOINT, 'tail_joint_risk'), (END, 'tail_post_risk')):
        risk = endpoint.xs(step, level='step')['risk'].unstack('e').loc[rows.index, [1, 2, 3]].mean(axis=1)
        np.testing.assert_allclose(rows[field], risk, atol=ATOL, rtol=0, err_msg=f'{init} {field}')
    return rows, curves


def check_curves(actual, expected):
    assert actual.index.equals(expected.index), 'Unpaired curves'
    np.testing.assert_array_equal(actual['n'], expected['n'])
    np.testing.assert_allclose(actual[list(CURVE_METRICS)], expected[list(CURVE_METRICS)], atol=ATOL, rtol=0)


def audit(root):
    parts, hashes = [], []
    for family, (rate, inits, rate_label) in FAMILIES.items():
        for init in inits:
            name = family + init
            arms = ('qonly',) if init == 'wblank' else SIDES
            runs, curves, digests = read_tables(root / 'analysis' / name, name, init, rate, WORLDS, arms)
            rows, curves = validate_tables(runs, curves, WORLDS, arms, init)
            warm = curves.xs(WARM, level='step')
            if name == 'q22wbase':
                reference, reference_warm, sign_reference = rows, warm, curves
                identity = reference.reset_index().set_index('world')[list(IDENTITY)]
                assert identity.groupby(level='world').nunique().eq(1).all().all()
                identity = identity.groupby(level='world').first()
            else:
                check_curves(warm, reference_warm.loc[warm.index])
                expected = identity.loc[rows.index.get_level_values('world')]
                np.testing.assert_array_equal(rows[list(IDENTITY)].to_numpy(), expected.to_numpy())
                if name == 'q22wsign':
                    check_curves(curves, sign_reference)
                    np.testing.assert_allclose(rows[['restricted_k', 'tail_held_joint_accuracy']],
                                               reference[['restricted_k', 'tail_held_joint_accuracy']],
                                               atol=ATOL, rtol=0)
                    np.testing.assert_array_equal(rows[['hit', 'strict']], reference[['hit', 'strict']])
            parts.append(rows.reset_index().assign(source_run=name, family=family, init=init,
                                                   free_lr=rate, rate_label=rate_label))
            hashes.extend(dict(item, family=family) for item in digests)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(hashes)


def estimate(values, draws):
    values = np.asarray(values, dtype=float)
    assert np.isfinite(values).all()
    low, high = np.percentile(values[draws].mean(axis=1), (2.5, 97.5))
    return dict(point=values.mean(), lower=low, upper=high, n_worlds=len(values),
                bootstrap_seed=SEED, bootstrap_draws=len(draws))


def paired_values(treated, base, metrics=METRICS):
    left = treated.set_index('world', verify_integrity=True).sort_index()
    right = base.set_index('world', verify_integrity=True).sort_index()
    assert len(left) and left.index.equals(right.index), 'Incomplete world pairs'
    delta = left[list(metrics)].astype(float) - right[list(metrics)].astype(float)
    assert np.isfinite(delta.to_numpy()).all()
    return delta.reset_index()


def summarize(rows, draws):
    blocks, summary, levels, differences, paired_worlds = {}, [], [], [], []
    for (family, init, arm), group in rows.groupby(['family', 'init', 'arm'], sort=False):
        group = group.sort_values('world')
        np.testing.assert_array_equal(group['world'], WORLDS)
        first = group.iloc[0]
        blocks[family, init, arm] = group
        info = dict(family=family, init=init, arm=arm, source_run=first['source_run'],
                    free_lr=first['free_lr'], rate_label=first['rate_label'])
        summary.append(dict(**info, n_worlds=len(group), **{f'{key}_mean': group[key].mean() for key in MEANS},
                            **{f'{key}_sum': int(group[key].sum()) for key in SUMS}))
        if family == 'q22':
            levels.extend(dict(**info, metric=metric, **estimate(group[metric], draws)) for metric in PLOT_METRICS)
    for (family, init, arm), group in blocks.items():
        if init == 'wbase':
            continue
        references = ('wbase', 'wtop4') if init == 'wtop4perm' else ('wbase',)
        first = group.iloc[0]
        for base in references:
            reference = blocks[family, base, arm]
            delta = paired_values(group, reference)
            info = dict(family=family, init=init, base_init=base, arm=arm, free_lr=first['free_lr'],
                        rate_label=first['rate_label'], source_run=first['source_run'],
                        base_run=reference.iloc[0]['source_run'])
            paired_worlds.append(delta.assign(**info))
            differences.extend(dict(**info, metric=metric, **estimate(delta[metric], draws)) for metric in METRICS)
    return (pd.DataFrame(summary), pd.DataFrame(levels), pd.DataFrame(differences),
            pd.concat(paired_worlds, ignore_index=True))


def figure(title, subtitle, labels, axis_labels):
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 8.1), sharey=True)
    fig.subplots_adjust(left=.20, right=.955, bottom=.205, top=.745, wspace=.19)
    heading(fig, title, subtitle)
    for ax, label in zip(axes, axis_labels, strict=True):
        ax.set(xlabel=label, yticks=range(len(labels)), yticklabels=labels, ylim=(len(labels) - .5, -.5))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        style_axis(ax)
    axes[1].tick_params(labelleft=False)
    return fig, axes


def legend(fig, entries):
    handles = [Line2D([], [], color=color, marker=marker, ls='none', label=label, ms=8)
               for label, color, marker in entries]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.055, .826), ncol=len(handles), frameon=False)


def plot_match(estimates):
    fig, axes = figure('Aligned matching in a gain-only reader',
                       'Six private matchers on the same 40 exploratory worlds', list(MATCHERS.values()),
                       ('Mean capped mix steps', 'Held rare-rule accuracy (%)'))
    styles = (('Query gains', BLUE, 'o'), ('Key gains', TEAL, 'D'))
    legend(fig, styles)
    levels = estimates.set_index(['metric', 'init', 'arm'], verify_integrity=True)
    for ax, metric, scale in zip(axes, PLOT_METRICS, (1, 100), strict=True):
        for y, init in enumerate(MATCHERS):
            for arm, offset, (_, color, marker) in zip(SIDES, (-.17, .17), styles, strict=True):
                row = levels.loc[metric, init, arm]
                whisker(ax, y + offset, *(scale * row[key] for key in ('point', 'lower', 'upper')), color, marker)
    caption(fig, f'Lower step counts are better. Unconfirmed worlds count as {CAP} mix steps.\n'
                 'Accuracy is measured after mixed training on held tail pairs. Whiskers show 95% world intervals.')
    return fig


def plot_free(paired):
    contrasts = (('wperm', 'qonly', 'Scrambled Q'), ('wperm', 'kinit', 'Scrambled K'),
                 ('wblank', 'qonly', 'D-only Q'))
    families = ('q23a', 'q23b', 'q23c')
    fig, axes = figure('Does alignment help with unrestricted private matching?',
                       'Three correction rates on the same 40 exploratory worlds', [row[2] for row in contrasts],
                       ('Control minus aligned (capped mix steps)', 'Control minus aligned (percentage points)'))
    styles = tuple((FAMILIES[family][2], color, marker) for family, color, marker in
                   zip(families, (BLUE, TEAL, ORANGE), ('D', 'o', 's'), strict=True))
    legend(fig, styles)
    levels = paired.loc[paired['base_init'].eq('wbase')].set_index(
        ['family', 'metric', 'init', 'arm'], verify_integrity=True)
    for ax, metric, scale in zip(axes, PLOT_METRICS, (1, 100), strict=True):
        ax.axvline(0, color=SLATE, lw=1.1)
        for y, (init, arm, _) in enumerate(contrasts):
            for family, offset, (_, color, marker) in zip(families, (-.23, 0., .23), styles, strict=True):
                row = levels.loc[family, metric, init, arm]
                whisker(ax, y + offset, *(scale * row[key] for key in ('point', 'lower', 'upper')), color, marker)
    caption(fig, 'Positive steps favor alignment. Negative accuracy differences favor alignment.\n'
                 'Accuracy is measured after mixed training on held tail pairs. Whiskers show paired 95% world intervals.')
    return fig


def output_names():
    return tuple(f'{stem}{suffix}' for stem in STEMS for suffix in
                 ('.svg', '.pdf', '.png', *(f'_{table}.csv' for table in TABLES)))


def render(root, out):
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the experiment root'
    names = output_names()
    for name in names:
        path = out / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    rows, hashes = audit(root)
    draws = np.random.default_rng(SEED).integers(len(WORLDS), size=(DRAWS, len(WORLDS)))
    summary, match, paired, paired_worlds = summarize(rows, draws)
    free = paired.loc[paired['family'].ne('q22') & paired['metric'].isin(PLOT_METRICS)]
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for stem, fig, estimates, gain_only in ((STEMS[0], plot_match(match), match, True),
                                                  (STEMS[1], plot_free(free), free, False)):
            tables = {'worlds': rows, 'summary': summary, 'paired': paired,
                      'paired_worlds': paired_worlds, 'hashes': hashes}
            export(fig, stage, stem, estimates=estimates,
                   **{key: table.loc[table['family'].eq('q22').eq(gain_only)] for key, table in tables.items()})
        for name in names:
            (out / name).hardlink_to(stage / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.root.resolve()):
        parser.error('--out must be outside the experiment root')
    render(args.root, args.out)


if __name__ == '__main__':
    main()
