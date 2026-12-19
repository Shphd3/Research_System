import pandas as pd
import pytest

import meeting_path as path


def test_credit_mass_and_paired_steps():
    rows = pd.DataFrame([
        dict(world=path.WORLD, orientation=0, dose=16, update=step, batch_input_sha256=f'input-{step}',
             taught_slots='[0, 1]', witness_slots='[2, 3]' if step in (3, 11) else '[]')
        for step in range(1, 17)
    ])
    audit = {'taught_slots': [[0, 1]] * 16}
    dose = {'witness_steps': [3, 11], 'witness_slots': [[2, 3], [2, 3]]}
    left = path.selected_updates(rows, audit, dose)
    right = path.selected_updates(rows.iloc[::-1], audit, dose)
    weights = path.weight_rows(dict(q47a=left, q47b=right))
    assert weights['cue'].tolist() == ['A09 B01', 'A10 B09']
    assert weights['raw_mass'].tolist() == [16, 2]
    assert weights['capped_mass'].tolist() == pytest.approx([16 / 17, 2 / 3])

    changed = right.copy()
    changed.loc[11, 'batch_input_sha256'] = 'different'
    with pytest.raises(AssertionError, match='batch_input_sha256'):
        path.weight_rows(dict(q47a=left, q47b=changed))
    with pytest.raises(KeyError):
        path.selected_updates(rows.iloc[:-1], audit, dose)
    wrong_slots = rows.copy()
    wrong_slots.loc[2, 'witness_slots'] = '[2]'
    with pytest.raises(AssertionError, match='witness_slots'):
        path.selected_updates(wrong_slots, audit, dose)


def test_example_sign_and_correspondence():
    mapping = pd.DataFrame([dict(world=173701, rule=1, actual_rule=1, taught_pair=109, witness_pair=129, test_pair=39)])
    for run, panel, rule, counts, effect in (('q47a', 'local', 0, (0, 384), 384),
                                             ('q47b', 'broad', 1, (383, 383), 0)):
        curves = pd.DataFrame([
            dict(world=173701, group_rule=1, dose=16, orientation=0, update=16, panel=panel,
                 rule=rule, n=384, accuracy=correct / 384, arm=arm)
            for arm, correct in zip(('uncapped', 'capped'), counts, strict=True)
        ])
        evaluation = dict(panel=panel, rule=rule, n=384)
        found = path.checked_example(run, curves.iloc[::-1], mapping, evaluation).set_index('arm')
        assert found.loc['capped', 'correct'] - found.loc['uncapped', 'correct'] == effect
        assert found['test_cue'].eq('A03 B03').all()
        with pytest.raises(AssertionError, match='test_pair'):
            path.checked_example(run, curves, mapping.assign(test_pair=40), evaluation)
        with pytest.raises(AssertionError):
            path.checked_example(run, curves.assign(accuracy=.001), mapping, evaluation)
        with pytest.raises(AssertionError, match="'n'"):
            path.checked_example(run, curves.assign(n=383), mapping, evaluation)
