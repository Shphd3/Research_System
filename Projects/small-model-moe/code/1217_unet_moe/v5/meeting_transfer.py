"""Render meeting figures for transfer, routing credit and real-text interventions."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import meeting_core as mc
from meeting_figures import (BLUE, DARK, GRID, ORANGE, PALE, SLATE, TEAL, Line2D,
                             axis_range, caption, export, heading, intervals_in_millinats,
                             np, pd, plt, style_axis, whisker)


GROUPS = {'qk': 'Query and key', 'v': 'Value', 'ffn': 'Feed-forward', 'router': 'Router'}
KINDS = ('A First', 'B New pair', 'C Same pair')
CELLS = [f'g{i}{j}' for i, j in np.ndindex(3, 3)]
COHORTS = {'t6real': ('T6 Reused text', BLUE, 'o'), 't7real': ('T7 New text', TEAL, 'D')}
SUBSETS = ('all', 'matched_positions')
CONTRASTS = {('P', 'constant'): 'Prefix vs. constant', ('PHDSA', 'PHDS'): 'SAE vs. strong baseline',
             ('PHDSA', 'PHDSR'): 'SAE vs. random features'}
METHODS = {
    'guard': ('Guard', TEAL, '^', '--'),
    'gate_ce': ('Direct gate CE', ORANGE, 's', '-.'),
    'likelihood': ('Likelihood teacher', BLUE, 'o', '-'),
    'winner': ('Winner teacher', '#793F82', 'D', '--'),
    'all': ('Unrestricted', DARK, 'v', ':'),
    'freeze': ('Frozen', SLATE, 'P', ':'),
    'shuffled': ('Shuffled teacher', '#776527', 'X', '-.'),
}
MAIN_ARMS = ('guard', 'gate_ce', 'likelihood', 'winner', 'all')
MARKS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
WINDOWS = {'start': (0,), 'early_mean': (8, 16, 32), 'at_16': (16,), 'final': (128,)}
RULES = {'new_rare': (1, 2, 3), 'held_common': (0,), 'old_rare': (1, 2, 3), 'old_common': (0,)}
Q31_KEYS = ['world', 'arm', 'update', 'inference', 'panel', 'rule']
SEED = 121831


def transfer_tables(inputs):
    bundle = 'analysis/t3res'
    effects = inputs.read(bundle, 'effects.csv')
    assert inputs.manifest(bundle)['kind'] == 'v5_lexical_triple_report'
    keep = effects['tag'].eq('pooled') & effects['eta'].eq(.03) & effects['scope'].eq('different')
    effects = mc.grid(effects.loc[keep], group=GROUPS, subset=SUBSETS)
    shown = effects['subset'].eq('all')
    assert effects['models'].eq(4).all() and effects.loc[shown, 'support'].eq('ok').all()
    assert np.isfinite(effects.loc[shown, CELLS].to_numpy()).all()
    effects = effects.assign(**{f'{key}_millinats': 1_000 * effects[key] for key in CELLS})

    parts = []
    for tag, (name, _, _) in COHORTS.items():
        bundle = 'analysis/' + tag
        frame = inputs.read(bundle, 'paired.csv')
        keep = frame['group'].eq('qk') & frame['eta'].eq(.03)
        keys = ['subset', 'policy', 'base_policy']
        wanted = pd.MultiIndex.from_tuples([(subset, *pair) for subset in SUBSETS for pair in CONTRASTS], names=keys)
        relevant = pd.MultiIndex.from_frame(frame[keys]).isin(wanted)
        rows = frame.loc[keep & relevant].set_index(keys, verify_integrity=True).loc[wanted].reset_index()
        manifest = inputs.manifest(bundle)
        if tag == 't6real':
            assert manifest['kind'] == 'v5_lexical_policy'
            _, raw, _ = inputs.manifests[bundle]
            t6_sha = sha256(raw).hexdigest()
        else:
            assert manifest['kind'] == 'v5_lexical_policy_recheck'
            assert manifest['inputs']['t6']['sha256'] == t6_sha
        main = rows.loc[rows['subset'].eq('all')]
        assert main['n'].eq(864).all()
        assert np.isfinite(main[['gain_difference', 'lower', 'upper']].to_numpy()).all()
        assert main['positive_models'].isin(range(5)).all() and main['lower'].le(main['upper']).all()
        parts.append(intervals_in_millinats(rows.assign(point=rows['gain_difference'], cohort=tag, cohort_label=name)))
    return dict(effects=effects, paired=pd.concat(parts, ignore_index=True))


def plot_transfer(tables):
    effects = tables['effects'].loc[lambda x: x['subset'].eq('all')].set_index('group')
    paired = tables['paired'].loc[lambda x: x['subset'].eq('all')]
    fig = plt.figure(figsize=(15.5, 10))
    heading(fig, '15   Where updates transfer and what selects them',
            'Real text across four frozen models · update norm 0.03')
    top = fig.add_gridspec(1, 3, left=.135, right=.946, bottom=.625, top=.798, wspace=.32)
    columns = [f'{key}_millinats' for key in CELLS]
    groups = ('qk', 'v', 'ffn')
    limit = max(12., float(np.abs(effects.loc[list(groups), columns].to_numpy()).max()))
    for i, group in enumerate(groups):
        ax = fig.add_subplot(top[i])
        values = effects.loc[group, columns].to_numpy(dtype=float).reshape(3, 3)
        mesh = ax.pcolormesh(values, cmap='RdBu', vmin=-limit, vmax=limit, edgecolors='white', linewidth=.8)
        ax.invert_yaxis()
        centers = np.arange(3) + .5
        ax.set(xticks=centers, xticklabels=KINDS, yticks=centers, yticklabels=KINDS if i == 0 else [],
               xlabel='Target kind')
        ax.tick_params(length=0, labelsize=11)
        if i == 0:
            ax.set_ylabel('Update source kind')
        ax.set_title(GROUPS[group], loc='left', weight='bold', pad=9)
        for (row, col), value in np.ndenumerate(values):
            rgb = mesh.cmap(mesh.norm(value))[:3]
            color = 'white' if np.dot(rgb, (.2126, .7152, .0722)) < .5 else DARK
            ax.text(col + .5, row + .5, f'{value:+.2f}', ha='center', va='center', color=color, weight='bold')
    bar = fig.add_axes([.37, .524, .34, .015])
    fig.colorbar(mesh, cax=bar, orientation='horizontal', label=r'NLL reduction ($10^{-3}$ nats)')

    fig.legend(handles=[Line2D([], [], ls='none', marker=marker, color=color, label=name)
                        for name, color, marker in COHORTS.values()],
               loc='upper left', bbox_to_anchor=(.131, .471), frameon=False, ncol=2, fontsize=11)
    layout = fig.add_gridspec(1, 2, left=.17, right=.952, bottom=.158, top=.365, wspace=.69)
    for i, (title, pairs) in enumerate((('Prefix information', tuple(CONTRASTS)[:1]),
                                       ('Increment from SAE features', tuple(CONTRASTS)[1:]))):
        ax = fig.add_subplot(layout[i])
        lookup = paired.set_index(['policy', 'base_policy', 'cohort'], verify_integrity=True)
        selection = []
        for y, (policy, base) in enumerate(pairs):
            for offset, (tag, (_, color, marker)) in zip((-.17, .17), COHORTS.items(), strict=True):
                row = lookup.loc[policy, base, tag]
                selection.append(row)
                whisker(ax, y + offset, *(row[f'{key}_millinats'] for key in ('point', 'lower', 'upper')), color, marker)
        axis_range(ax, pd.DataFrame(selection), ticks=4)
        ax.set(yticks=range(len(pairs)), yticklabels=[CONTRASTS[pair] for pair in pairs],
               ylim=(len(pairs) - .48, -.52), xlabel=r'Additional NLL reduction ($10^{-3}$ nats)')
        ax.tick_params(axis='y', labelsize=10)
        ax.set_title(title, loc='left', weight='bold', pad=9)
    caption(fig, 'Heatmaps show transfer across distinct lexical blocks. Positive values indicate lower loss.\n'
                 'Policy contrasts use 864 target positions per cohort. Whiskers show paired 95% block intervals within each cohort.')
    return fig


def validate_credit(frame, worlds):
    frame.set_index(Q31_KEYS, verify_integrity=True)
    rows = frame.loc[frame['inference'].eq('channels')].set_index(Q31_KEYS).sort_index()
    expected = pd.MultiIndex.from_tuples(
        [(world, arm, step, 'channels', panel, rule) for world in worlds for arm in METHODS
         for step in MARKS for panel, rules in RULES.items() for rule in rules], names=Q31_KEYS).sort_values()
    assert rows.index.equals(expected), 'Incomplete Q31 channel grid'
    assert rows['n'].eq(384).all()
    for metric in ('accuracy', 'any_expert_accuracy'):
        assert rows[metric].between(0, 1).all(), metric
    baseline = rows.xs(0, level='update')[['accuracy', 'any_expert_accuracy']].unstack('arm')
    for metric in ('accuracy', 'any_expert_accuracy'):
        values = baseline[metric].to_numpy()
        np.testing.assert_array_equal(values, np.broadcast_to(values[:, :1], values.shape))
    return rows.reset_index()


def read_credit(inputs):
    parts = []
    for tag, worlds in (('q31a', mc.DEV[:1]), ('q31b', mc.DEV[1:])):
        bundle = 'analysis/' + tag
        frame = inputs.read(bundle, 'curves.csv')
        manifest = inputs.manifest(bundle)
        assert manifest['kind'] == 'v5_qk_new_pairs'
        settings = manifest['settings']
        assert sorted(settings['worlds']) == list(worlds)
        assert set(settings['arms']) == set(METHODS) and tuple(settings['updates']) == MARKS
        parts.append(validate_credit(frame, worlds).assign(input_run=tag))
    return pd.concat(parts, ignore_index=True)


def credit_tables(rows, worlds):
    metrics = ['accuracy', 'any_expert_accuracy']
    keys = ['world', 'arm', 'update', 'panel']
    curves = rows.groupby(keys, as_index=False, sort=True)[metrics].mean()
    means = curves.groupby(keys[1:], as_index=False)[metrics].mean()
    means['examples_per_new_pair'] = means['update']
    means['plot_x'] = np.log2(1 + means['examples_per_new_pair'])
    oracle = curves.loc[curves['arm'].eq('freeze') & curves['update'].eq(0) & curves['panel'].eq('new_rare'),
                        ['world', 'any_expert_accuracy']].sort_values('world')
    np.testing.assert_array_equal(oracle['world'], worlds)
    estimate = mc.intervals(SEED, worlds)
    oracle_estimate = pd.DataFrame([estimate(oracle['any_expert_accuracy'])])
    accuracy = curves.pivot(index='world', columns=['panel', 'arm', 'update'], values='accuracy').loc[list(worlds)]
    estimates, paired, by_world = [], [], []
    for panel in RULES:
        for window, steps in WINDOWS.items():
            cell = accuracy[panel].loc[:, (slice(None), list(steps))].T.groupby(level='arm').mean().T
            info = dict(panel=panel, window=window, updates=' '.join(map(str, steps)))
            estimates.extend(dict(**info, arm=arm, **estimate(cell[arm])) for arm in METHODS)
            for base, arm in combinations(('freeze', *MAIN_ARMS, 'shuffled'), 2):
                delta = cell[arm] - cell[base]
                paired.append(dict(**info, arm=arm, base_arm=base, **estimate(delta)))
                by_world.append(pd.DataFrame(dict(**info, arm=arm, base_arm=base, world=delta.index, delta=delta.to_numpy())))
    return dict(curve_rules=rows, curve_worlds=curves, curve_means=means, estimates=pd.DataFrame(estimates),
                paired=pd.DataFrame(paired), paired_worlds=pd.concat(by_world, ignore_index=True),
                oracle_worlds=oracle, oracle=oracle_estimate)


def plot_credit(tables):
    fig = plt.figure(figsize=(15.5, 10.5))
    heading(fig, '17   Can routing credit learn new exceptions and preserve old rules?',
            'Q31 · 40 matched worlds · blended-key inference · one example per new pair in each update')
    handles = [Line2D([], [], color=color, marker=marker, ls=ls, lw=1.8, label=name)
               for arm in MAIN_ARMS for name, color, marker, ls in (METHODS[arm],)]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.055, .848), ncol=5, frameon=False, fontsize=11)
    upper = fig.add_gridspec(1, 2, left=.09, right=.958, bottom=.507, top=.762, wspace=.20)
    means = tables['curve_means'].set_index(['panel', 'arm', 'update'])
    x = np.log2(1 + np.asarray(MARKS))
    for i, (panel, title) in enumerate((('new_rare', 'A   New exceptions'), ('held_common', 'B   Other held ordinary pairs'))):
        ax = fig.add_subplot(upper[i])
        ax.axvline(np.log2(17), color=SLATE, lw=1, alpha=.7, zorder=1)
        if i == 0:
            oracle = 100 * tables['oracle']['point'].iloc[0]
            ax.axhline(oracle, color=SLATE, ls='--', lw=1.3, zorder=2)
        for j, arm in enumerate(MAIN_ARMS):
            _, color, marker, ls = METHODS[arm]
            rows = means.loc[(panel, arm), :].loc[list(MARKS)]
            ax.plot(rows['plot_x'], 100 * rows['accuracy'], color=color, marker=marker, ls=ls,
                    lw=2, ms=6, markerfacecolor='white', markevery=(j % 3, 3), zorder=3)
        ax.set(ylim=(-2, 104), yticks=(0, 25, 50, 75, 100), ylabel='Accuracy (%)',
               xticks=x, xticklabels=MARKS, xlabel='Examples per new pair')
        ax.set_title(title, loc='left', weight='bold', pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID)

    lower = fig.add_gridspec(1, 2, left=.185, right=.958, bottom=.136, top=.376, wspace=.22)
    endpoints = tables['estimates'].set_index(['panel', 'window', 'arm'])
    for i, (panel, title) in enumerate((('old_rare', 'C   Old rare rules'), ('old_common', 'D   Old ordinary rule'))):
        ax = fig.add_subplot(lower[i])
        rows = endpoints.loc[(panel, 'final'), :]
        low = 100 * rows['lower'].min()
        for y, (arm, (_, color, marker, _)) in enumerate(METHODS.items()):
            row = rows.loc[arm]
            if y % 2 == 0:
                ax.axhspan(y - .5, y + .5, color=PALE, zorder=0)
            whisker(ax, y, *(100 * row[key] for key in ('point', 'lower', 'upper')), color, marker)
        ax.set(xlim=(min(98., low - .3), 100.5), yticks=range(len(METHODS)),
               yticklabels=[name for name, *_ in METHODS.values()] if i == 0 else [],
               ylim=(len(METHODS) - .5, -.5), xlabel='Accuracy after 128 examples per new pair (%)')
        ax.set_title(title, loc='left', weight='bold', pad=10)
        style_axis(ax)
        if panel == 'old_common':
            left, right = ax.get_xlim()
            ticks = ax.get_xticks()
            ax.set_xticks(ticks[(left <= ticks) & (ticks <= right)])
            padding = .03 * (right - left)
            ax.set_xlim(left - padding, right + padding)
    caption(fig, f'Dashed line in A marks initial any-expert accuracy ({oracle:.2f}%). '
                 'Vertical lines mark 16 examples per pair. Upper axes use base-2 log spacing of 1 + count.\n'
                 'Endpoint whiskers show 95% world bootstrap intervals. Accuracy gives equal weight to rules within each panel and to worlds.')
    return fig


def transfer(inputs):
    tables = transfer_tables(inputs)
    return plot_transfer(tables), tables


def credit(inputs):
    tables = credit_tables(read_credit(inputs), mc.DEV)
    return plot_credit(tables), tables


FIGURES = {'15_transfer': transfer, '17_credit': credit}
REAL_STEPS = (0, 16, 32, 64, 96, 128, 144, 160, 192)
INPUTS_PER_STEP = 4096
MIX_END = 128 * INPUTS_PER_STEP
REAL_BUCKETS = ('all', 'common', 'tail', 'tail_first', 'tail_seen', 'tail_linked', 'tail_separate')
REAL_PANELS = {'all': 'Overall', 'common': 'Common', 'tail': 'Low frequency',
               'tail_first': 'First occurrence', 'tail_linked': 'Repeated pair', 'tail_separate': 'New pairing'}
REAL_COLUMNS = ['model', 'lm', 'arm', 'step', 'inputs', 'answers', 'bucket', 'n', 'documents',
                'top1_nll', 'top1_step0_nll', 'native_nll']
REAL_KEYS = ['arm', 'step', 'bucket']
REAL_FIGURES = {
    '26_context': dict(run='v10heldrep', title='26   Context matching helps repeated pairs',
                       counts=(524288, 419132, 105156, 85319, 19837, 10063, 9774),
                       pairs=(('lx0s7', 'jfs7', 'Context − original gate'),
                              ('lx0s7', 'jls6', 'Context − linear'),
                              ('lx7s7', 'jlb4', 'With base prediction − linear'))),
    '27_ffn': dict(run='f02heldrep', title='27   Changing the FFN gate or its experts',
                   counts=(319488, 256010, 63478, 51472, 12006, 6173, 5833),
                   pairs=(('fc0r6', 'fn0r0', 'Credit − original'),
                          ('fc5r1', 'fc4r1', 'Private − shared gain'),
                          ('fc6r1', 'fn0r0', 'Gain + gate − original'))),
}
REAL_SUFFIXES = ('svg', 'png', 'pdf', 'curves.csv', 'pairs.csv', 'hashes.csv')


def real_targets(stem):
    return [stem + ('_' if suffix.endswith('.csv') else '.') + suffix for suffix in REAL_SUFFIXES]


def read_real_curves(root, run):
    bundle = Path('analysis') / run
    manifest_path = bundle / 'manifest.json'
    curves_path = bundle / 'curves.csv'
    manifest_bytes = (root / manifest_path).read_bytes()
    manifest = json.loads(manifest_bytes)
    assert manifest['kind'] == 'v5_v06_report', run
    content = (root / curves_path).read_bytes()
    digest = sha256(content).hexdigest()
    assert digest == manifest['files']['curves.csv'], curves_path
    source = Path(__file__).resolve()
    hashes = pd.DataFrame([
        dict(kind='manifest', file=manifest_path.as_posix(), sha256=sha256(manifest_bytes).hexdigest()),
        dict(kind='input_csv', file=curves_path.as_posix(), sha256=digest),
        dict(kind='plot_source', file=source.name, sha256=sha256(source.read_bytes()).hexdigest()),
    ])
    return pd.read_csv(BytesIO(content), usecols=REAL_COLUMNS, float_precision='round_trip'), hashes


def real_tables(frame, spec):
    arms = tuple(dict.fromkeys(arm for a, b, _ in spec['pairs'] for arm in (a, b)))
    selected = frame.loc[frame['arm'].isin(arms), REAL_COLUMNS]
    indexed = selected.set_index(REAL_KEYS, verify_integrity=True)
    expected = pd.MultiIndex.from_product((arms, REAL_STEPS, REAL_BUCKETS), names=REAL_KEYS)
    assert set(indexed.index) == set(expected), 'Incomplete or unexpected arm, step and bucket grid'
    rows = indexed.loc[expected].reset_index()
    assert rows[['model', 'lm']].eq('pooled').all().all()
    numeric = ['inputs', 'answers', 'n', 'documents', 'top1_nll', 'top1_step0_nll', 'native_nll']
    assert np.isfinite(rows[numeric].to_numpy(dtype=float)).all()
    assert rows['inputs'].eq(INPUTS_PER_STEP * rows['step']).all()
    assert rows['n'].eq(rows['bucket'].map(dict(zip(REAL_BUCKETS, spec['counts'], strict=True)))).all(), 'Bucket denominator mismatch'

    starts = indexed.xs(0, level='step')['top1_nll']
    bounds = starts.groupby(level='bucket').agg(['min', 'max'])
    assert (bounds['max'] - bounds['min']).le(1e-6).all(), 'Arms differ at step zero'
    rows['measured_start_nll'] = starts.reindex(pd.MultiIndex.from_frame(rows[['arm', 'bucket']])).to_numpy()
    np.testing.assert_allclose(rows['top1_step0_nll'], rows['measured_start_nll'], rtol=0, atol=1e-6)
    rows['change_from_start_millinats'] = 1000 * (rows['top1_nll'] - rows['measured_start_nll'])
    rows.insert(0, 'run', spec['run'])

    by_arm = rows.set_index(REAL_KEYS)
    pairs = []
    for arm_a, arm_b, label in spec['pairs']:
        a, b = by_arm.loc[arm_a], by_arm.loc[arm_b]
        pairs.append(pd.DataFrame(dict(
            run=spec['run'], arm_a=arm_a, arm_b=arm_b, comparison=label, inputs=a['inputs'], n=a['n'],
            answers_a=a['answers'], answers_b=b['answers'], documents_a=a['documents'], documents_b=b['documents'],
            top1_nll_a=a['top1_nll'], top1_nll_b=b['top1_nll'], start_nll_a=a['measured_start_nll'],
            start_nll_b=b['measured_start_nll'], native_nll_a=a['native_nll'], native_nll_b=b['native_nll'],
            change_a_millinats=a['change_from_start_millinats'], change_b_millinats=b['change_from_start_millinats'],
            difference_millinats=1000 * (a['top1_nll'] - b['top1_nll']),
        )).reset_index())
    return rows, pd.concat(pairs, ignore_index=True)


def plot_real(pairs, spec):
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.6))
    fig.subplots_adjust(left=.075, right=.97, bottom=.16, top=.745, wspace=.29, hspace=.38)
    heading(fig, spec['title'], f"Four frozen models   /   {spec['counts'][0]:,} held-out predictions   /   "
            'Loss difference (millinats), lower is better')
    styles = tuple(zip((BLUE, ORANGE, TEAL), ('o', 's', '^'), ('-', '--', '-.'), strict=True))
    labels = [label for _, _, label in spec['pairs']]
    handles = [Line2D([], [], label=label, color=color, marker=marker, ls=line, lw=2, ms=5)
               for label, (color, marker, line) in zip(labels, styles, strict=True)]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.055, .842), ncol=3, frameon=False,
               fontsize=12, columnspacing=2.4)
    end = REAL_STEPS[-1] * INPUTS_PER_STEP
    pad = end * .025
    ticks = np.arange(4) * (64 * INPUTS_PER_STEP)
    for i, (ax, (bucket, title)) in enumerate(zip(axes.flat, REAL_PANELS.items(), strict=True)):
        panel = pairs.loc[pairs['bucket'].eq(bucket)]
        ax.axvspan(MIX_END, end + pad, color=PALE, lw=0, zorder=0)
        ax.axhline(0, color=SLATE, lw=.85, zorder=2)
        for label, (color, marker, line) in zip(labels, styles, strict=True):
            points = panel.loc[panel['comparison'].eq(label)].sort_values('step')
            ax.plot(points['inputs'], points['difference_millinats'], color=color, marker=marker, ls=line,
                    lw=1.8, ms=4.5, zorder=3)
        ax.set_title(title, loc='left', fontsize=15, weight='bold', pad=9, color=DARK)
        ax.set(xticks=ticks, xticklabels=['0', '262', '524', '786'], xlim=(-pad, end + pad))
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID, lw=.8)
        ax.spines['left'].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.margins(y=.12)
        ax.tick_params(length=0, pad=7, labelsize=11)
        if i >= 3:
            for x, phase in ((MIX_END / 2, 'Mix'), ((MIX_END + end) / 2, 'Review')):
                ax.text(x, -.24, phase, transform=ax.get_xaxis_transform(), ha='center', va='top',
                        color=SLATE, fontsize=11)
    fig.supxlabel('Training input positions (thousands)', y=.045, fontsize=13, color=DARK)
    return fig


def render(root, out, only=tuple(FIGURES)):
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the experiment root'
    legacy = tuple(stem for stem in only if stem in FIGURES)
    for stem in only:
        if stem in REAL_FIGURES:
            for name in real_targets(stem):
                path = out / name
                if path.exists() or path.is_symlink():
                    raise FileExistsError(path)
    for path in out.glob('*'):
        if any(path.name.startswith((stem + '.', stem + '_')) for stem in legacy):
            raise FileExistsError(path)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for stem in only:
            if stem in REAL_FIGURES:
                spec = REAL_FIGURES[stem]
                frame, hashes = read_real_curves(root, spec['run'])
                curves, pairs = real_tables(frame, spec)
                export(plot_real(pairs, spec), stage, stem, curves=curves, pairs=pairs, hashes=hashes)
                continue
            inputs = mc.SealedCSVs(root)
            fig, tables = FIGURES[stem](inputs)
            path = Path(__file__).resolve()
            source = pd.DataFrame([dict(kind='plot_source', file=str(path), sha256=sha256(path.read_bytes()).hexdigest())])
            manifests = []
            for bundle, (_, raw, _) in inputs.manifests.items():
                name = f'{stem}_{Path(bundle).name}_manifest.json'
                (stage / name).write_bytes(raw)
                manifests.append(dict(kind='manifest_copy', file=bundle + '/manifest.json',
                                      sha256=sha256(raw).hexdigest(), exported_file=name))
            hashes = pd.concat([inputs.provenance(), source, pd.DataFrame(manifests)], ignore_index=True)
            export(fig, stage, stem, hashes=hashes, **tables)
        for path in sorted(stage.iterdir()):
            (out / path.name).hardlink_to(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', nargs='+', choices=(*REAL_FIGURES, *FIGURES), default=tuple(FIGURES))
    args = parser.parse_args()
    render(args.root, args.out, tuple(dict.fromkeys(args.only)))


if __name__ == '__main__':
    main()
