from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

import meeting_credit_gate as gate


ARMS = ('capped', 'uncapped')


def fixture_run(same=False, concordant=False):
    mappings = pd.DataFrame([
        dict(world=world, group=group, rule=1 + group, actual_rule=1 if same else 1 + group,
             taught_pair=group + 10, witness_pair=group + 20, test_pair=group + 30)
        for world in (1, 2) for group in (0, 1)])
    records = []
    for world in (1, 2):
        evaluation = []
        for orientation in (0, 1):
            panels = {'stable/0': dict(panel='stable', rule=0, n=384)}
            panels.update({f'old_tail/{e}': dict(panel='old_tail', rule=e, n=384) for e in (1, 2, 3)})
            for group in (0, 1):
                rule = group + 1
                action = 1 if same else rule
                broad = orientation == (0 if concordant else group)
                panels[f'taught/{rule}'] = dict(panel='taught', rule=action, n=384)
                panels[f'test/{rule}'] = dict(panel='broad' if broad else 'local', rule=action if broad else 0, n=384)
            evaluation.append(panels)
        records.append(dict(world=world, joint_file_sha256=f'joint{world}', review_tables_sha256=f'tables{world}',
                            doses=[dict(dose=16, input_sha256=f'input{world}')], evaluation=evaluation))
    inputs, views = gate.audit_design(mappings, records, (1, 2), (16,), same=same, concordant=concordant)
    curves = pd.DataFrame([dict(**view, dose=16, arm=arm, update=step, task='credit', n=384,
                                accuracy=1., nll=.5 if view['panel'] == 'broad' else 1.)
                           for view in views.to_dict('records') for arm in ARMS for step in gate.MARKS])
    return curves, mappings, records, views, inputs


def test_validation_checks_grid_design_and_pairing_keys():
    curves, mappings, records, views, inputs = fixture_run()
    gate.validate_curves(curves, views, (16,), ARMS)
    with pytest.raises(AssertionError, match='grid'):
        gate.validate_curves(curves.iloc[1:], views, (16,), ARMS)
    duplicate = pd.concat([curves.iloc[1:], curves.iloc[1:2]], ignore_index=True)
    with pytest.raises(AssertionError, match='Duplicate'):
        gate.validate_curves(duplicate, views, (16,), ARMS)
    for changed in (curves.assign(n=383), curves.assign(rule=0)):
        with pytest.raises(AssertionError):
            gate.validate_curves(changed, views, (16,), ARMS)
    with pytest.raises(AssertionError):
        gate.audit_design(mappings, records, (1, 2), (16,), same=True, concordant=False)
    with pytest.raises(AssertionError):
        gate.audit_design(mappings, records, (1, 2), (16,), same=False, concordant=True)
    assert inputs == fixture_run(same=True, concordant=True)[-1]
    records[0]['doses'][0]['input_sha256'] = 'changed'
    changed_inputs, _ = gate.audit_design(mappings, records, (1, 2), (16,), same=False, concordant=False)
    assert changed_inputs != inputs


def test_pass_requires_both_tests_and_sustained_retention():
    assignments, sides = [], []
    for suffix, (task, design) in gate.ASSIGNMENTS.items():
        concordant = design == 'concordant'
        curves, _, _, views, _ = fixture_run(task == 'same', concordant)
        gate.validate_curves(curves, views, (16,), ARMS)
        affected = curves['world'].eq(1) & curves['arm'].eq('capped') & curves['orientation'].eq(0)
        if suffix == 'a':
            bad = affected & curves['panel'].eq('local') & curves['update'].eq(16)
            curves.loc[bad, 'accuracy'] = .94
        if suffix == 'b':
            bad = affected & curves['panel'].eq('stable') & curves['update'].eq(64)
            curves.loc[bad, 'accuracy'] = .98
        rows, panel_sums = gate.assignment_rows(curves)
        assignments.append(rows.assign(experiment='q49', task=task, design=design))
        sides.append(panel_sums.assign(experiment='q49', task=task))
    assigned = pd.concat(assignments, ignore_index=True)
    chosen = assigned.set_index(['design', 'task', *gate.CELL]).loc['mixed', 'different', 1, 16, 0, 'capped']
    assert chosen.loc[16, 'test_accuracy'] == .97 and chosen.loc[16, 'test_min_accuracy'] == .94
    assert chosen.loc[8, 'pass'] and not chosen.loc[8, 'retained_pass']
    assert not chosen.loc[16, 'pass'] and chosen.loc[32, 'retained_pass']
    worlds, summary = gate.aggregate(assigned, pd.concat(sides, ignore_index=True))
    by_world = worlds.set_index(gate.WORLD_KEYS)
    row = by_world.loc['q49', 'different', 16, 'capped', 16, 1]
    assert row['n_pass_assignments'] == 3 and not row['all_pass_this_world']
    assert row['n_retained_pass_assignments'] == 2
    assert row['worst_test_accuracy'] == .94
    np.testing.assert_allclose(row['test_accuracy'], (.97 + 3) / 4)
    group = summary.set_index(gate.WORLD_KEYS[:-1]).loc['q49', 'different', 16, 'capped', 16]
    assert (group['n_pass_assignments'], group['n_assignments'], group['n_all_pass_worlds'], group['n_worlds']) == (7, 8, 1, 2)
    assert (group['broad_nll'], group['local_nll'], group['test_nll']) == (.5, 1., .75)


def test_example_reports_each_assignment_and_method_without_averaging():
    for concordant, suffix in ((False, 'a'), (True, 'b')):
        curves, mappings, _, _, _ = fixture_run(concordant=concordant)
        changed = (curves['world'].eq(1) & curves['group_rule'].eq(2) & curves['orientation'].eq(0)
                   & curves['update'].eq(16) & curves['arm'].eq('uncapped') & curves['panel'].isin(gate.TEST_PANELS))
        curves.loc[changed, 'accuracy'] = 93 / 384
        rows = gate.example_rows('q47' + suffix, curves, mappings, world=1, group_rule=2)
        assert rows['correct'].tolist() == [384, 93]
        assert rows['panel'].tolist() == (['broad'] * 2 if concordant else ['local'] * 2)
        assert rows[['taught_pair', 'witness_pair', 'test_pair']].values.tolist() == [[11, 21, 31]] * 2


def test_paired_interval_resamples_world_differences():
    rows = [dict(experiment='q49', task=task, dose=16, update=128, world=world, arm=arm,
                 test_accuracy=acc, old_tail_accuracy=.9)
            for task in ('different', 'same') for world, values in ((1, (.9, .6)), (2, (.7, .8)))
            for arm, acc in zip(ARMS, values, strict=True)]
    paired = gate.paired_intervals(pd.DataFrame(rows[::-1]), (1, 2), draws=64)
    test = paired.loc[paired['panel'].eq('test'), ['point', 'lower', 'upper']].to_numpy()
    draws = np.random.default_rng(gate.SEED).integers(2, size=(64, 2))
    delta = np.array([.3, -.1])
    expected = [delta.mean(), *np.percentile(delta[draws].mean(1), (2.5, 97.5))]
    np.testing.assert_allclose(test, [expected, expected])
    assert paired.loc[paired['panel'].eq('old_tail'), 'point'].eq(0).all()


def test_read_bundle_checks_each_sealed_member(tmp_path):
    curves, mappings, records, _, _ = fixture_run()
    folder = tmp_path / 'analysis' / 'q47a'
    folder.mkdir(parents=True)
    settings = dict(arms=list(ARMS))
    contents = {'curves.csv': curves.to_csv(index=False).encode(), 'mappings.csv': mappings.to_csv(index=False).encode(),
                'world_audit.json': json.dumps(records).encode(), 'settings.json': json.dumps(settings).encode()}
    for name, data in contents.items():
        (folder / name).write_bytes(data)
    manifest = dict(kind='v5_qk_credit', settings=settings,
                    files={name: sha256(data).hexdigest() for name, data in contents.items()})
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    frame, maps, audit, opts, hashes = gate.read_bundle(tmp_path, 'q47a')
    assert len(frame) == len(curves) and len(maps) == len(mappings) and audit == records and opts == settings
    assert len(hashes) == 5
    for name, data in contents.items():
        path = folder / name
        path.write_bytes(data + b' ')
        with pytest.raises(AssertionError, match=name):
            gate.read_bundle(tmp_path, 'q47a')
        path.write_bytes(data)


def test_plot_preserves_actual_marks_and_both_endpoint_values():
    from meeting_figures import plt

    arms = ('capped', 'shuffled', 'uncapped', 'nearest2', 'unit_vote', 'two_vote', 'no_old_role', 'rare_neighbor')
    summary = pd.DataFrame([dict(experiment='q49', task='different', dose=16, arm=arm, update=step,
                                 test_accuracy=.99969, old_tail_accuracy=.99969)
                            for arm in arms for step in gate.MARKS])
    fig = gate.plot(summary)
    left, right = fig.axes
    assert [label.get_text() for label in left.get_xticklabels()] == list(map(str, gate.MARKS))
    assert [line.get_label() for line in right.lines[1:3]] == ['New prompts', 'Old rare rules']
    np.testing.assert_allclose([line.get_xdata()[0] for line in right.lines[1:3]], [99.969, 99.969])
    assert {label.get_text() for label in right.texts} == {'99.97%'}
    assert right.lines[1].get_ydata()[0] != right.lines[2].get_ydata()[0]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in (left, right):
        box = ax.get_tightbbox(renderer)
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
    plt.close(fig)
