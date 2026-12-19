from itertools import product

import numpy as np
import pandas as pd
import pytest

import meeting_scope as study


WORLDS = (173701, 173702)


def records(run):
    result = []
    for world in WORLDS:
        evaluation = []
        for orientation in (0, 1):
            views = {}
            for view, group in [('stable', 0), *(('old_tail', i) for i in (1, 2, 3)),
                                *(('taught', i) for i in (1, 3)), *(('test', i) for i in (1, 3))]:
                panel, rule = view, group
                if view == 'test':
                    broad = orientation == (0 if run == study.CONCORDANT else (1, 3).index(group))
                    panel, rule = ('broad', group) if broad else ('local', 0)
                key = f'{view}/{group}'
                views[key] = dict(panel=panel, rule=rule, n=384, input_sha256=key, table_sha256=key,
                                  target_sha256=f'{key}/{rule}')
            evaluation.append(views)
        result.append(dict(world=world, joint_file_sha256=f'joint-{world}', review_tables_sha256='tables',
                           doses=[dict(dose=dose, input_sha256=f'input-{dose}', table_sha256='tables')
                                  for dose in study.DOSES], evaluation=evaluation))
    return result


def curves(views, run):
    rows = []
    for view, dose, update, arm in product(views.to_dict('records'), study.DOSES, study.MARKS, study.ARMS):
        row = {key: view[key] for key in study.VIEW}
        positive = run == study.MIXED if row['panel'] == 'broad' else run == study.CONCORDANT
        hidden = arm == study.HIDDEN or (arm == study.CONDITIONAL and positive)
        accuracy = 1. if hidden else {.0: .25, 1.: .50}[float(row['world'] == WORLDS[1])]
        prediction = 'hidden' if hidden else 'identity'
        row.update(dose=dose, task='scope', update=update, arm=arm, n=384, accuracy=accuracy,
                   prediction_sha256=prediction, route_sha256=prediction,
                   hidden_selected_fraction=float(hidden), identity_selected_fraction=float(not hidden),
                   scope_score=(1. if positive else -1.) if arm == study.CONDITIONAL else 1.)
        rows.append(row)
    frame = pd.DataFrame(rows)
    extra_columns = set(study.COLUMNS) - set(frame)
    return frame.assign(**dict.fromkeys(extra_columns, .5))


@pytest.fixture
def tests():
    result = []
    for run in study.RUNS:
        _, views = study.audit_views(records(run), run, WORLDS)
        result.append(study.validate_curves(curves(views, run), views).assign(run=run))
    return pd.concat(result, ignore_index=True).sample(frac=1, random_state=3)


def test_counterfactual_pairs_follow_group_and_kept_target(tests):
    wide, accuracies = study.diagnose(tests)
    pairs = study.counterfactual_pairs(wide, WORLDS)
    assert len(pairs) == 8 and pairs['both_predictions_unchanged'].all()
    assert pairs['conditional_switches'].all()
    broad = pairs['panel'].eq('broad')
    np.testing.assert_array_equal(pairs['pass_to_fail'], broad)
    np.testing.assert_array_equal(pairs['fail_to_pass'], ~broad)
    assert pairs.loc[broad, 'concordant_orientation'].eq(0).all()
    assert pairs.loc[~broad, 'concordant_orientation'].eq(1).all()
    assert pairs.loc[broad & pairs['group_rule'].eq(3), 'mixed_orientation'].eq(1).all()
    # Adding 1 to -1 lands at exactly zero and keeps the identity head.
    assert pairs.loc[broad, 'concordant_constant_head'].eq(study.IDENTITY).all()
    assert pairs.loc[broad, 'mixed_constant_head'].eq(study.HIDDEN).all()
    worlds, summary = study.aggregate(accuracies, pairs)
    selected = worlds.loc[worlds['arm'].eq(study.CONDITIONAL) & worlds['dose'].eq(16) & worlds['update'].eq(128)]
    assert set(selected.loc[selected['assignment'].eq('all') & selected['panel'].eq('all'), 'n_tests']) == {8}
    assert set(selected['assignment']) == {'all', 'mixed', 'concordant', 'mixed_0', 'mixed_1',
                                           'concordant_0', 'concordant_1'}
    end = summary.set_index(['assignment', 'panel', 'arm', 'dose', 'update']).loc[
        ('all', 'all', study.CONDITIONAL, 16, 128), :]
    assert end['n_pairs'] == 8 and end['n_pass_to_fail'] == end['n_fail_to_pass'] == 4


@pytest.mark.parametrize('field,value', [('hidden_selected_fraction', .5), ('accuracy', .125),
                                        ('prediction_sha256', 'wrong')])
def test_reject_mismatched_recorded_gate(tests, field, value):
    row = tests.index[tests['arm'].eq(study.CONDITIONAL)][0]
    tests.loc[row, field] = value
    with pytest.raises(AssertionError):
        study.diagnose(tests)


def test_reject_missing_held_cell():
    _, views = study.audit_views(records(study.MIXED), study.MIXED, WORLDS)
    raw = curves(views, study.MIXED)
    row = raw.index[raw['panel'].eq('broad')][0]
    with pytest.raises(AssertionError):
        study.validate_curves(raw.drop(row), views)


@pytest.mark.parametrize('run', [study.MIXED, study.CONCORDANT])
def test_reject_wrong_group_direction(run):
    audit = records(run)
    first = audit[0]['evaluation'][0]
    first['test/1'].update(panel='local', rule=0)
    with pytest.raises(AssertionError):
        study.audit_views(audit, run, WORLDS)


def test_paired_bootstrap_resamples_worlds(tests):
    wide, accuracies = study.diagnose(tests)
    pairs = study.counterfactual_pairs(wide, WORLDS)
    worlds, _ = study.aggregate(accuracies, pairs)
    intervals = study.paired_intervals(worlds, WORLDS)
    identity = intervals.set_index('comparator').loc[study.IDENTITY]
    assert len(intervals) == len(study.ARMS)
    assert identity['point'] == pytest.approx(.3125)
    assert identity['lower'] == pytest.approx(.25) and identity['upper'] == pytest.approx(.375)
    constant = intervals.set_index('comparator').loc[study.CONSTANT]
    assert constant['point'] == constant['lower'] == constant['upper'] == 0
    pd.testing.assert_frame_equal(intervals, study.paired_intervals(worlds.iloc[::-1], WORLDS))
