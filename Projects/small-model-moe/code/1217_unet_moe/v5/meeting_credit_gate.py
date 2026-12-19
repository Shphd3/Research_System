"""Audit synthetic credit routing and render the Q49 holdout figure."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from meeting_scope import MARKS, N, VIEW


STEM = '28_credit'
EXPERIMENTS = {
    'q47': (range(173701, 173741), (16,)),
    'q48': (range(173401, 173441), (0, 1, 4, 16)),
    'q49': (range(173801, 173841), (16,)),
}
ASSIGNMENTS = {'a': ('different', 'mixed'), 'b': ('different', 'concordant'),
               'c': ('same', 'mixed'), 'd': ('same', 'concordant')}
FILES = ('curves.csv', 'mappings.csv', 'world_audit.json', 'settings.json')
TABLES = ('worlds', 'summary', 'paired', 'hashes', 'example')
TARGETS = (*(f'{STEM}.{ext}' for ext in ('svg', 'pdf', 'png')),
           *(f'{STEM}_{table}.csv' for table in TABLES))
CELL = ['world', 'dose', 'orientation', 'arm', 'update']
CURVE_COLUMNS = [*CELL, 'task', 'panel', 'rule', 'group_rule', 'n', 'accuracy', 'nll']
WORLD_KEYS = ['experiment', 'task', 'dose', 'arm', 'update', 'world']
TEST_PANELS = ('broad', 'local')
PANELS = ('test', 'taught', 'old_tail', 'stable')
METRICS = [f'{panel}_{metric}' for panel in PANELS for metric in ('accuracy', 'nll')]
ASSIGNMENT_METRICS = [*METRICS, 'test_min_accuracy']
DRAWS, SEED = 20_000, 121849
EXAMPLE_WORLD, EXAMPLE_RULE, EXAMPLE_STEP = 173701, 1, 16


def read_bundle(root, run):
    relative = Path('analysis') / run
    manifest_path = relative / 'manifest.json'
    raw = (root / manifest_path).read_bytes()
    manifest = json.loads(raw)
    assert manifest['kind'] == 'v5_qk_credit', run
    hashes = [dict(run=run, file=manifest_path.as_posix(), sha256=sha256(raw).hexdigest())]
    contents = {}
    for name in FILES:
        path = relative / name
        value = (root / path).read_bytes()
        digest = sha256(value).hexdigest()
        assert digest == manifest['files'][name], (run, name)
        hashes.append(dict(run=run, file=path.as_posix(), sha256=digest))
        contents[name] = value
    settings = json.loads(contents['settings.json'])
    assert settings == manifest['settings'], run
    curves = pd.read_csv(BytesIO(contents['curves.csv']), usecols=CURVE_COLUMNS, float_precision='round_trip')
    mappings = pd.read_csv(BytesIO(contents['mappings.csv']))
    return curves, mappings, json.loads(contents['world_audit.json']), settings, hashes


def audit_design(mappings, records, worlds, doses, *, same, concordant):
    audit = {row['world']: row for row in records}
    assert len(audit) == len(records) and audit.keys() == set(worlds)
    indexed = mappings.set_index(['world', 'group'], verify_integrity=True)
    assert set(indexed.index) == {(world, group) for world in worlds for group in (0, 1)}
    inputs, views = {}, []
    for world in worlds:
        mapping = indexed.loc[world].loc[[0, 1]]
        rules = tuple(mapping['rule'])
        actions = tuple(mapping['actual_rule'])
        assert len(set(rules)) == 2 and set(rules) <= {1, 2, 3}
        assert actions == ((rules[0], rules[0]) if same else rules), world
        record = audit[world]
        by_dose = {row['dose']: row['input_sha256'] for row in record['doses']}
        assert len(by_dose) == len(record['doses']) and by_dose.keys() == set(doses), world
        geometry = tuple(mapping[['rule', 'taught_pair', 'witness_pair', 'test_pair']].itertuples(index=False, name=None))
        inputs[world] = (record['joint_file_sha256'], record['review_tables_sha256'], by_dose, geometry)
        first, second = record['evaluation']
        for orientation, evaluation in enumerate((first, second)):
            panels = [('stable', 0, 'stable', 0), *(('old_tail', e, 'old_tail', e) for e in (1, 2, 3))]
            for group, (rule, action) in enumerate(zip(rules, actions, strict=True)):
                broad = orientation == (0 if concordant else group)
                panels.extend((('taught', rule, 'taught', action),
                               ('test', rule, 'broad' if broad else 'local', action if broad else 0)))
            assert evaluation.keys() == {f'{view}/{group_rule}' for view, group_rule, _, _ in panels}
            for view, group_rule, panel, rule in panels:
                entry = evaluation[f'{view}/{group_rule}']
                assert (entry['panel'], entry['rule'], entry['n']) == (panel, rule, N), (world, orientation, view)
                views.append(dict(world=world, orientation=orientation, panel=panel, group_rule=group_rule, rule=rule))
    return inputs, pd.DataFrame(views, columns=VIEW)


def validate_curves(curves, views, doses, arms):
    assert curves['task'].eq('credit').all() and curves['n'].eq(N).all()
    assert curves['accuracy'].between(0, 1).all() and np.isfinite(curves['nll']).all()
    assert len(arms) == len(set(arms)) and arms
    assert len(curves) == len(views) * len(doses) * len(arms) * len(MARKS), 'Incomplete curve grid'
    assert curves['dose'].isin(doses).all() and curves['arm'].isin(arms).all() and curves['update'].isin(MARKS).all()
    assert not curves.duplicated([*VIEW, 'dose', 'arm', 'update']).any(), 'Duplicate curve row'
    membership = pd.MultiIndex.from_frame(curves[VIEW]).isin(pd.MultiIndex.from_frame(views))
    assert membership.all(), 'Curve panel or rule differs from audit'


def assignment_rows(curves):
    """Reduce each assignment before comparing worlds or counting passes."""
    held = curves.loc[curves['panel'].isin(TEST_PANELS)]
    panels = curves['panel'].replace({'broad': 'test', 'local': 'test'})
    means = curves.groupby([*CELL, panels], sort=False)[['accuracy', 'nll']].mean().unstack('panel')
    means.columns = [f'{panel}_{metric}' for metric, panel in means.columns]
    means['test_min_accuracy'] = held.groupby(CELL, sort=False)['accuracy'].min()
    rows = means.reset_index()
    retention = ['old_tail_accuracy', 'stable_accuracy']
    key = CELL[:-1]
    initial = rows.loc[rows['update'].eq(0), [*key, *retention]]
    rows = rows.merge(initial, on=key, suffixes=('', '_step0'), validate='many_to_one')
    rows['pass'] = rows['test_min_accuracy'].ge(.95) & rows['taught_accuracy'].ge(.95)
    for metric in retention:
        rows['pass'] &= rows[metric].ge(rows[metric + '_step0'] - .01)
    rows = rows.sort_values('update', ascending=False)
    rows['retained_pass'] = rows.groupby(key, sort=False)['pass'].cummin()
    # Broad and local have unequal support within individual assignments. Carry the panel counts.
    sides = held.groupby(['world', 'dose', 'arm', 'update', 'panel'], as_index=False, sort=False).agg(
        n_tests=('n', 'size'), accuracy_sum=('accuracy', 'sum'), nll_sum=('nll', 'sum'))
    return rows, sides


def aggregate(assignments, sides):
    groups = assignments.groupby(WORLD_KEYS, sort=True)
    worlds = groups[ASSIGNMENT_METRICS].mean()
    worlds['worst_test_accuracy'] = groups['test_min_accuracy'].min()
    worlds['n_assignments'] = groups.size()
    assert worlds['n_assignments'].eq(4).all()
    flags = assignments.pivot(index=WORLD_KEYS, columns=['design', 'orientation'], values=['pass', 'retained_pass'])
    expected = pd.MultiIndex.from_product((('pass', 'retained_pass'), ('mixed', 'concordant'), (0, 1)))
    flags = flags.loc[worlds.index, expected]
    assert flags.notna().all().all()
    for flag in ('pass', 'retained_pass'):
        worlds[f'n_{flag}_assignments'] = flags[flag].sum(axis=1).astype(int)
        worlds[f'all_{flag}_this_world'] = flags[flag].all(axis=1)
        for design, orientation in flags[flag].columns:
            worlds[f'{design}_{orientation}_{flag}'] = flags[flag][design, orientation]

    by_panel = sides.groupby([*WORLD_KEYS, 'panel'])[['n_tests', 'accuracy_sum', 'nll_sum']].sum()
    assert by_panel['n_tests'].eq(4).all() and len(by_panel) == 2 * len(worlds)
    panel_means = by_panel[['accuracy_sum', 'nll_sum']].div(by_panel['n_tests'], axis=0).unstack('panel')
    panel_means.columns = [f'{panel}_{metric.removesuffix("_sum")}' for metric, panel in panel_means.columns]
    worlds = worlds.join(panel_means, validate='one_to_one').reset_index()
    assert worlds[panel_means.columns].notna().all().all()
    grouped = worlds.groupby(WORLD_KEYS[:-1], sort=True)
    summary = grouped[[*ASSIGNMENT_METRICS, 'worst_test_accuracy', *panel_means.columns]].mean()
    summary['n_worlds'] = grouped.size()
    summary['n_assignments'] = grouped['n_assignments'].sum()
    for flag in ('pass', 'retained_pass'):
        summary[f'n_{flag}_assignments'] = grouped[f'n_{flag}_assignments'].sum()
        summary[f'n_all_{flag}_worlds'] = grouped[f'all_{flag}_this_world'].sum()
    return worlds, summary.reset_index()


def example_rows(run, curves, mappings, *, world=EXAMPLE_WORLD, group_rule=EXAMPLE_RULE):
    keep = (curves['world'].eq(world) & curves['group_rule'].eq(group_rule) & curves['dose'].eq(16)
            & curves['orientation'].eq(0) & curves['update'].eq(EXAMPLE_STEP) & curves['panel'].isin(TEST_PANELS))
    arms = ['capped', 'uncapped']
    rows = curves.loc[keep & curves['arm'].isin(arms)].set_index('arm', verify_integrity=True).loc[arms].reset_index()
    fields = ['actual_rule', 'taught_pair', 'witness_pair', 'test_pair']
    mapped, = mappings.loc[mappings['world'].eq(world) & mappings['rule'].eq(group_rule), fields].to_dict('records')
    rows['correct'] = np.rint(rows['accuracy'] * N).astype(int)
    return rows.assign(run=run, **mapped)


def load_sources(root):
    assignments, sides, hashes, examples = [], [], [], []
    for experiment, (worlds, doses) in EXPERIMENTS.items():
        for suffix, (task, design) in ASSIGNMENTS.items():
            run = experiment + suffix
            curves, mappings, records, settings, provenance = read_bundle(root, run)
            opts = settings['options']
            same, concordant = task == 'same', design == 'concordant'
            assert opts['name'] == run and tuple(sorted(opts['worlds'])) == tuple(worlds)
            assert tuple(sorted(opts['doses'])) == doses and tuple(settings['updates']) == MARKS
            assert (opts['same_action'], opts['concordant']) == (same, concordant)
            arms = tuple(settings['arms'])
            inputs, views = audit_design(mappings, records, worlds, doses, same=same, concordant=concordant)
            if suffix == 'a':
                reference, reference_arms = inputs, set(arms)
            else:
                assert inputs == reference and set(arms) == reference_arms, (run, 'Assignments differ in source or input')
            validate_curves(curves, views, doses, arms)
            if run in ('q47a', 'q47b'):
                examples.append(example_rows(run, curves, mappings))
            rows, panel_sums = assignment_rows(curves)
            assignments.append(rows.assign(experiment=experiment, task=task, design=design))
            sides.append(panel_sums.assign(experiment=experiment, task=task))
            hashes.extend(provenance)
    source = Path(__file__).resolve()
    hashes.append(dict(run='figure', file=source.name, sha256=sha256(source.read_bytes()).hexdigest()))
    return (pd.concat(assignments, ignore_index=True), pd.concat(sides, ignore_index=True),
            pd.DataFrame(hashes), pd.concat(examples, ignore_index=True))


def paired_intervals(worlds, held_worlds=EXPERIMENTS['q49'][0], *, draws=DRAWS):
    final = worlds.loc[worlds['experiment'].eq('q49') & worlds['dose'].eq(16) & worlds['update'].eq(MARKS[-1])]
    indices = np.random.default_rng(SEED).integers(len(held_worlds), size=(draws, len(held_worlds)))
    rows = []
    for task in ('different', 'same'):
        selected = final.loc[final['task'].eq(task)]
        for panel in ('test', 'old_tail'):
            points = selected.pivot(index='world', columns='arm', values=f'{panel}_accuracy')
            assert set(points.index) == set(held_worlds) and points.notna().all().all()
            points = points.loc[list(held_worlds)]
            for arm in points.columns.drop('capped'):
                delta = (points['capped'] - points[arm]).to_numpy()
                low, high = np.percentile(delta[indices].mean(axis=1), (2.5, 97.5))
                rows.append(dict(experiment='q49', task=task, dose=16, update=MARKS[-1], panel=panel,
                                 metric='accuracy', arm='capped', comparator=arm, point=delta.mean(), lower=low, upper=high,
                                 capped_mean=points['capped'].mean(), comparator_mean=points[arm].mean(),
                                 n_worlds=len(delta), bootstrap_draws=draws, bootstrap_seed=SEED))
    return pd.DataFrame(rows)


def plot(summary):
    from meeting_figures import BLUE, DARK, GRID, ORANGE, PALE, SLATE, TEAL, heading, plt, style_axis

    held = summary.loc[summary['experiment'].eq('q49') & summary['task'].eq('different') & summary['dose'].eq(16)]
    points = held.set_index(['arm', 'update'], verify_integrity=True)
    lines = {'capped': ('Capped', BLUE, 'o', '-'), 'shuffled': ('Shuffled cues', SLATE, 'D', ':'),
             'uncapped': ('Full count', ORANGE, 's', '--'), 'nearest2': ('Two neighbors', TEAL, '^', '-.')}
    endpoints = {'capped': 'Capped', 'unit_vote': 'One vote per cue', 'two_vote': 'Two weighted votes',
                 'uncapped': 'Full count', 'no_old_role': 'No role overlap', 'nearest2': 'Two neighbors',
                 'rare_neighbor': 'Rare neighbor'}
    fig, (left, right) = plt.subplots(1, 2, figsize=(15.4, 7.2))
    fig.subplots_adjust(left=.075, right=.95, bottom=.24, top=.735, wspace=.55)
    heading(fig, '28   When repetition should stay local',
            '40 new worlds   /   Four assignments per world   /   Different target operations')
    x = np.arange(len(MARKS))
    ticks = (0, 25, 50, 75, 100)
    evidence = MARKS.index(8) + .5
    left.axvspan(evidence, len(MARKS) - .7, color=PALE, lw=0, zorder=0)
    left.axvline(evidence, color=SLATE, lw=.9, ls=':', zorder=1)
    left.text(evidence + .12, 1.025, 'Evidence begins', transform=left.get_xaxis_transform(),
              va='bottom', color=SLATE, fontsize=10)
    for arm, (label, color, marker, line) in lines.items():
        value = points.loc[arm].loc[list(MARKS), 'test_accuracy']
        hollow_diamond = arm == 'shuffled'
        left.plot(x, 100 * value, color=color, label=label, marker=marker, ls=line,
                  lw=1.9, ms=9 if hollow_diamond else 4.5,
                  markerfacecolor='none' if hollow_diamond else 'white', zorder=3)
    left.set(xticks=x, xticklabels=MARKS, xlim=(-.3, len(MARKS) - .7), yticks=ticks, ylim=(-3, 103),
             xlabel='Training updates', ylabel='Held-test accuracy (%)')
    left.set_axisbelow(True)
    left.grid(axis='y', color=GRID)
    left.spines['left'].set_visible(False)
    left.tick_params(length=0, pad=7, labelsize=11)
    left.legend(loc='upper center', bbox_to_anchor=(.5, -.21), ncol=2, frameon=False, fontsize=11)
    left.set_title('A   Learning an exception', loc='left', color=DARK, fontsize=15, weight='bold', pad=27)

    final = points.xs(MARKS[-1], level='update')
    for y, arm in enumerate(endpoints):
        values = 100 * final.loc[arm, ['test_accuracy', 'old_tail_accuracy']].to_numpy(dtype=float)
        levels = (y - .16, y + .16)
        right.plot(values, levels, color='#93A4B6', lw=1.4, zorder=2)
        for value, level, color, marker, label in zip(values, levels, (BLUE, ORANGE), ('o', 's'),
                                                      ('New prompts', 'Old rare rules'), strict=True):
            right.plot(value, level, marker=marker, ls='none', ms=6.5, color=color, markeredgecolor='white',
                       markeredgewidth=.6, label=label if y == 0 else None, zorder=3)
            align_left = value < 84
            right.annotate(f'{value:.2f}%', (value, level), xytext=(9 if align_left else -9, 0),
                           textcoords='offset points', ha='left' if align_left else 'right', va='center',
                           fontsize=9.5, color=color, zorder=2.5,
                           bbox=dict(boxstyle='square,pad=.10', facecolor='white', edgecolor='none'))
    right.set(yticks=range(len(endpoints)), yticklabels=list(endpoints.values()),
              ylim=(len(endpoints) - .45, -.55), xticks=ticks, xlim=(-2, 102), xlabel='Accuracy (%)')
    style_axis(right)
    right.tick_params(labelsize=11)
    right.legend(loc='upper center', bbox_to_anchor=(.5, -.21), ncol=2, frameon=False, fontsize=11)
    right.set_title('B   New prompts and old knowledge', loc='left', color=DARK,
                    fontsize=15, weight='bold', pad=27)
    return fig


def render(root, out):
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the experiment root'
    for name in TARGETS:
        path = out / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    assignments, sides, hashes, example = load_sources(root)
    worlds, summary = aggregate(assignments, sides)
    paired = paired_intervals(worlds)

    from meeting_figures import export

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        export(plot(summary), stage, STEM, worlds=worlds, summary=summary, paired=paired, hashes=hashes, example=example)
        for name in TARGETS:
            (out / name).hardlink_to(stage / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    render(args.root, args.out)


if __name__ == '__main__':
    main()
