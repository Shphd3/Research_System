"""Audit the paired cross-group scope intervention and render Figure 25."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


STEM = '25_evidence'
WORLDS = tuple(range(173701, 173741))
MARKS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
DOSES = (0, 1, 4, 16)
N = 384
DRAWS, SEED = 20_000, 121844
MIXED, CONCORDANT = 'q43a', 'q44a'
RUNS = {MIXED: 'mixed', CONCORDANT: 'concordant'}
HIDDEN, IDENTITY = 'hidden__blend', 'identity__blend'
CONDITIONAL, GLOBAL, CONSTANT = 'scope_hidden', 'scope_global', 'scope_hidden_plus_global'
ARMS = (HIDDEN, IDENTITY, 'concat__blend', 'fixed_mean', CONDITIONAL,
        'scope_shuffled_hidden', GLOBAL, 'scope_identity', 'scope_function')
TEST_PANELS = ('broad', 'local')
VIEW = ['world', 'orientation', 'panel', 'group_rule', 'rule']
CELL = ['world', 'run', 'orientation', 'dose', 'update', 'panel', 'group_rule']
PAIR = ['world', 'group_rule', 'panel']
STATS = ['accuracy', 'scope_score', 'hidden_selected_fraction', 'identity_selected_fraction',
         'route_sha256', 'prediction_sha256']
COLUMNS = ['world', 'dose', 'task', 'orientation', 'update', 'arm', 'panel', 'rule', 'group_rule',
           'route_sha256', 'prediction_sha256', 'hidden_selected_fraction', 'identity_selected_fraction',
           'scope_score', 'n', 'accuracy', 'nll', 'risk', 'old_accuracy', 'public_accuracy',
           'any_expert_accuracy', 'target_probability', 'prior_0', 'prior_1', 'prior_2', 'prior_3']
FLAGS = ('hidden_prediction_unchanged', 'identity_prediction_unchanged', 'both_predictions_unchanged',
         'conditional_switches', 'pass_to_fail', 'fail_to_pass')
FORMATS = ('svg', 'png', 'pdf')
TABLES = ('pairs', 'worlds', 'summary', 'hashes', 'paired')


def read_run(root, run):
    folder = root / 'analysis' / run
    raw = (folder / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    assert manifest['kind'] == 'v5_qk_scope', run
    files = {'manifest.json': sha256(raw).hexdigest()}
    contents = {}
    for name in ('world_audit.json', 'curves.csv'):
        data = (folder / name).read_bytes()
        files[name] = sha256(data).hexdigest()
        assert files[name] == manifest['files'][name], (run, name)
        contents[name] = data
    hashes = [dict(run=run, file=f'analysis/{run}/{name}', sha256=digest) for name, digest in files.items()]
    curves = pd.read_csv(BytesIO(contents['curves.csv']), float_precision='round_trip',
                         dtype={'route_sha256': str, 'prediction_sha256': str})
    return curves, json.loads(contents['world_audit.json']), hashes


def audit_views(records, run, worlds):
    inputs, rows = {}, []
    for record in records:
        world = record['world']
        assert world not in inputs
        dose_files = {row['dose']: (row['input_sha256'], row['table_sha256']) for row in record['doses']}
        assert len(record['doses']) == len(DOSES) and dose_files.keys() == set(DOSES)
        review = record['review_tables_sha256']
        assert all(table == review for _, table in dose_files.values())
        inputs[world] = record['joint_file_sha256'], review, dose_files

        first, second = record['evaluation']
        rules = {int(key.split('/')[1]) for key in first if key.startswith('test/')}
        assert len(rules) == 2 and rules <= {1, 2, 3}
        expected = {('stable', 0), *(('old_tail', rule) for rule in (1, 2, 3)),
                    *(('taught', rule) for rule in rules), *(('test', rule) for rule in rules)}
        broad_groups = []
        for orientation, evaluation in enumerate((first, second)):
            assert evaluation.keys() == {f'{name}/{rule}' for name, rule in expected}
            broad = set()
            for view, group in sorted(expected):
                entry = evaluation[f'{view}/{group}']
                panel, rule = entry['panel'], entry['rule']
                assert entry['n'] == N
                if view == 'test':
                    assert (panel, rule) in (('broad', group), ('local', 0))
                    if panel == 'broad':
                        broad.add(group)
                else:
                    assert (panel, rule) == (view, group)
                rows.append(dict(world=world, orientation=orientation, panel=panel, group_rule=group, rule=rule,
                                 view=view, input_sha256=entry['input_sha256'], table_sha256=entry['table_sha256'],
                                 target_sha256=entry['target_sha256']))
            broad_groups.append(broad)
        if run == MIXED:
            assert all(len(group) == 1 for group in broad_groups) and broad_groups[0].isdisjoint(broad_groups[1])
        else:
            assert broad_groups == [rules, set()]
    assert inputs.keys() == set(worlds)
    return inputs, pd.DataFrame(rows)


def validate_curves(curves, views):
    assert set(curves.columns) == set(COLUMNS)
    assert curves['task'].eq('scope').all() and curves['n'].eq(N).all()
    assert curves['accuracy'].between(0, 1).all()
    assert curves[['route_sha256', 'prediction_sha256']].notna().all().all()
    keys = [*VIEW, 'dose', 'update', 'arm']
    assert not curves.duplicated(keys).any()
    assert curves['dose'].isin(DOSES).all() and curves['update'].isin(MARKS).all() and curves['arm'].isin(ARMS).all()
    assert len(curves) == len(views) * len(DOSES) * len(MARKS) * len(ARMS)
    checked = curves.merge(views[VIEW], on=VIEW, how='left', validate='many_to_one', indicator=True)
    assert checked['_merge'].eq('both').all()
    return curves.loc[curves['panel'].isin(TEST_PANELS)].copy()


def load_sources(root, worlds=WORLDS):
    provenance, tests, views = [], [], []
    inputs = {}
    for run in RUNS:
        curves, records, hashes = read_run(root, run)
        inputs[run], audit = audit_views(records, run, worlds)
        tests.append(validate_curves(curves, audit).assign(run=run))
        views.append(audit)
        provenance.extend(hashes)
    assert inputs[MIXED] == inputs[CONCORDANT]
    combined = pd.concat(views, ignore_index=True)
    for fields, hashes in ((['world', 'view', 'group_rule'], ['input_sha256', 'table_sha256']),
                           (['world', 'panel', 'group_rule'], ['target_sha256'])):
        assert combined.groupby(fields)[hashes].nunique(dropna=False).eq(1).all().all()
    source = Path(__file__)
    provenance.append(dict(run='figure', file=source.name, sha256=sha256(source.read_bytes()).hexdigest()))
    return pd.concat(tests, ignore_index=True), pd.DataFrame(provenance)


def diagnose(tests):
    arms = {arm: tests.loc[tests['arm'].eq(arm)].set_index(CELL, verify_integrity=True).sort_index()
            for arm in (HIDDEN, IDENTITY, CONDITIONAL, GLOBAL)}
    conditional, global_gate = arms[CONDITIONAL], arms[GLOBAL]
    assert all(arm.index.equals(conditional.index) for arm in arms.values())
    assert np.isfinite(conditional['scope_score']).all() and np.isfinite(global_gate['scope_score']).all()
    # QK Scope holds both cues fixed across all 384 tables of each held test.
    use_hidden = conditional['scope_score'].gt(0)
    np.testing.assert_array_equal(conditional['hidden_selected_fraction'], use_hidden)
    np.testing.assert_array_equal(conditional['identity_selected_fraction'], ~use_hidden)
    for field in ('accuracy', 'prediction_sha256', 'route_sha256'):
        selected = arms[HIDDEN][field].where(use_hidden, arms[IDENTITY][field])
        np.testing.assert_array_equal(conditional[field], selected)

    score = conditional['scope_score'] + global_gate['scope_score']
    alternative = score.gt(0)
    diagnostic = arms[HIDDEN].where(alternative, arms[IDENTITY]).assign(
        arm=CONSTANT, scope_score=score, hidden_selected_fraction=alternative.astype(float),
        identity_selected_fraction=(~alternative).astype(float))
    raw = {arm: frame[STATS].add_prefix(arm + '_') for arm, frame in (*arms.items(), (CONSTANT, diagnostic))}
    wide = pd.concat(raw.values(), axis=1).assign(conditional_head=np.where(use_hidden, HIDDEN, IDENTITY),
                                                constant_head=np.where(alternative, HIDDEN, IDENTITY)).reset_index()
    accuracies = pd.concat([tests[[*CELL, 'arm', 'accuracy']], diagnostic.reset_index()[[*CELL, 'arm', 'accuracy']]],
                           ignore_index=True)
    return wide, accuracies


def counterfactual_pairs(wide, worlds=WORLDS):
    final = wide.loc[wide['dose'].eq(DOSES[-1]) & wide['update'].eq(MARKS[-1])]
    columns = final.columns.difference(['run', 'dose', 'update', *PAIR], sort=False)
    mixed = final.loc[final['run'].eq(MIXED)].set_index(PAIR, verify_integrity=True)[columns].sort_index()
    same = final.loc[final['run'].eq(CONCORDANT)].set_index(PAIR, verify_integrity=True)[columns].sort_index()
    assert mixed.index.equals(same.index)
    assert set(mixed.index.get_level_values('world')) == set(worlds)
    assert mixed.groupby(level='world').size().eq(4).all()
    pairs = mixed.add_prefix('mixed_').join(same.add_prefix('concordant_'), validate='one_to_one')
    for arm, flag in ((HIDDEN, FLAGS[0]), (IDENTITY, FLAGS[1])):
        field = arm + '_prediction_sha256'
        pairs[flag] = mixed[field].eq(same[field])
    pairs['both_predictions_unchanged'] = pairs[FLAGS[0]] & pairs[FLAGS[1]]
    pairs['conditional_switches'] = mixed['conditional_head'].ne(same['conditional_head'])
    mixed_pass = mixed[CONDITIONAL + '_accuracy'].ge(.95)
    same_pass = same[CONDITIONAL + '_accuracy'].ge(.95)
    pairs['pass_to_fail'] = mixed_pass & ~same_pass
    pairs['fail_to_pass'] = ~mixed_pass & same_pass
    return pairs.assign(dose=DOSES[-1], update=MARKS[-1]).reset_index()


def aggregate(accuracies, pairs):
    data = accuracies.assign(assignment=accuracies['run'].map(RUNS))
    individual = data.assign(assignment=data['assignment'] + '_' + data['orientation'].astype(str))
    blocks = pd.concat([individual, data, data.assign(assignment='all')], ignore_index=True)
    blocks = pd.concat([blocks, blocks.assign(panel='all')], ignore_index=True)
    keys = ['assignment', 'panel', 'arm', 'dose', 'update']
    worlds = blocks.groupby(['world', *keys], as_index=False).agg(accuracy=('accuracy', 'mean'),
                                                                  n_tests=('accuracy', 'size'))
    summary = worlds.groupby(keys, as_index=False).agg(accuracy=('accuracy', 'mean'),
                                                       n_worlds=('world', 'size'), n_tests=('n_tests', 'sum'))
    counts = pd.concat([pairs, pairs.assign(panel='all')], ignore_index=True).groupby('panel')[list(FLAGS)].sum()
    counts = counts.add_prefix('n_').reset_index().assign(assignment='all', arm=CONDITIONAL, dose=DOSES[-1],
                                                          update=MARKS[-1])
    counts['n_pairs'] = counts['panel'].map(pairs['panel'].value_counts().to_dict() | {'all': len(pairs)})
    summary = summary.merge(counts, on=keys, how='left', validate='one_to_one')
    return worlds, summary


def paired_intervals(world_rows, worlds=WORLDS):
    rows = world_rows.loc[world_rows['assignment'].eq('all') & world_rows['panel'].eq('all')
                          & world_rows['dose'].eq(DOSES[-1]) & world_rows['update'].eq(MARKS[-1])]
    points = rows.pivot(index='world', columns='arm', values='accuracy')
    assert set(points.index) == set(worlds) and set(points.columns) == {*ARMS, CONSTANT}
    points = points.loc[list(worlds)]
    assert points.notna().all().all()
    draws = np.random.default_rng(SEED).integers(len(worlds), size=(DRAWS, len(worlds)))
    estimates = []
    for comparator in (*ARMS, CONSTANT):
        if comparator == CONDITIONAL:
            continue
        diff = (points[CONDITIONAL] - points[comparator]).to_numpy()
        low, high = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
        estimates.append(dict(assignment='all', panel='all', dose=DOSES[-1], update=MARKS[-1], arm=CONDITIONAL,
                              comparator=comparator, n_worlds=len(worlds), arm_mean=points[CONDITIONAL].mean(),
                              comparator_mean=points[comparator].mean(), point=diff.mean(), lower=low, upper=high,
                              bootstrap_draws=DRAWS, bootstrap_seed=SEED))
    return pd.DataFrame(estimates)


def plot(summary):
    from meeting_figures import BLUE, DARK, GRID, ORANGE, SLATE, TEAL, heading, plt, style_axis

    styles = {CONDITIONAL: ('Conditional', BLUE, 'o', '-'),
              'concat__blend': ('Concatenated', TEAL, '^', '-.'),
              GLOBAL: ('Global', ORANGE, 's', '--'), IDENTITY: ('Local only', SLATE, 'D', ':')}
    comparisons = (('mixed', 'broad', 'Mixed · transfer'), ('mixed', 'local', 'Mixed · retain'),
                   ('concordant', 'broad', 'Both transfer'), ('concordant', 'local', 'Both retain'))
    fig, (left, right) = plt.subplots(1, 2, figsize=(15.4, 7.2))
    fig.subplots_adjust(left=.090, right=.953, bottom=.215, top=.755, wspace=.51)
    heading(fig, '25  Which exceptions should transfer?',
            '40 frozen models  ·  4 assignments per model  ·  384 new tables per test')
    final = summary.loc[summary['update'].eq(MARKS[-1])].set_index(
        ['assignment', 'panel', 'arm', 'dose'], verify_integrity=True)['accuracy']
    x = np.arange(len(DOSES))
    ticks = (0, 25, 50, 75, 100)
    for arm, (name, color, marker, line) in styles.items():
        accuracy = final.loc[('all', 'all', arm)].loc[list(DOSES)]
        left.plot(x, 100 * accuracy, label=name, color=color, marker=marker, ls=line, lw=2.1, ms=6)
    left.set(xticks=x, xticklabels=DOSES, xlim=(-.20, 3.20), yticks=ticks, ylim=(-2, 102),
             xlabel='Evidence examples per group', ylabel='Held-test accuracy (%)')
    left.set_axisbelow(True)
    left.grid(axis='y', color=GRID)
    left.tick_params(length=0, pad=7)
    left.spines['left'].set_visible(False)
    left.legend(loc='upper center', bbox_to_anchor=(.5, -.22), ncol=2, frameon=False, fontsize=11)
    for row, (assignment, panel, _) in enumerate(comparisons):
        values = [100 * final.loc[assignment, panel, arm, DOSES[-1]] for arm in (CONDITIONAL, GLOBAL)]
        levels = (row - .17, row + .17)
        right.plot(values, levels, color='#93A4B6', lw=1.4, zorder=2)
        for arm, value, level in zip((CONDITIONAL, GLOBAL), values, levels, strict=True):
            name, color, marker, _ = styles[arm]
            right.plot(value, level, marker=marker, ls='none', ms=7, color=color,
                       markeredgecolor='white', markeredgewidth=.7, zorder=3,
                       label=name if row == 0 else None)
            align_left = value <= 82
            right.annotate(f'{value:.1f}%', (value, level), xytext=(8 if align_left else -8, 0),
                           textcoords='offset points', ha='left' if align_left else 'right',
                           va='center', fontsize=11, color=color)
    right.set(yticks=range(len(comparisons)), yticklabels=[label for _, _, label in comparisons],
              ylim=(3.55, -.55), xticks=ticks, xlim=(-3, 103), xlabel='Held-test accuracy (%)')
    style_axis(right)
    right.legend(loc='upper center', bbox_to_anchor=(.5, -.22), ncol=2, frameon=False, fontsize=11)
    left.set_title('A   Accuracy as evidence accumulates', loc='left', color=DARK, fontsize=15, weight='bold', pad=14)
    right.set_title('B   Transfer and retention at 16 examples', loc='left', color=DARK, fontsize=15, weight='bold', pad=14)
    return fig


def render(root, out):
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the experiment root'
    targets = [*(f'{STEM}.{ext}' for ext in FORMATS), *(f'{STEM}_{table}.csv' for table in TABLES)]
    for name in targets:
        path = out / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    tests, hashes = load_sources(root)
    wide, accuracies = diagnose(tests)
    pairs = counterfactual_pairs(wide)
    worlds, summary = aggregate(accuracies, pairs)
    paired = paired_intervals(worlds)

    from meeting_figures import export

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        export(plot(summary), stage, STEM, pairs=pairs, worlds=worlds, summary=summary, hashes=hashes, paired=paired)
        for name in targets:
            (out / name).hardlink_to(stage / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    render(args.root, args.out)


if __name__ == '__main__':
    main()
