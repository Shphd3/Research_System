import numpy as np
import pytest

import e90_policy as policy


def test_residual_removes_both_main_effects_within_block():
    interaction = np.array([[1., -1.], [2., -2.], [-3., 3.]])
    expected = np.stack([interaction, -2 * interaction])
    pairs = np.array([[100., -9.], [-4., 7.]])[:, None, :]
    kinds = np.array([[8., 3., 5.], [-1., 6., 4.]])[:, :, None]
    actual = policy.residual((expected + pairs + kinds).reshape(-1, 1), 2)
    np.testing.assert_allclose(actual.reshape(2, 3, 2), expected, rtol=0, atol=1e-13)


def test_single_label_direction_and_intercept():
    kernels = dict(P=(np.eye(2), np.array([[1., 0.], [0., 1.]])),
                   z=(3 * np.eye(2), np.array([[2., 0.], [0., 2.]])))
    actual = policy.predict(kernels, ('P', 'z'), np.array([[1.], [5.]]))
    np.testing.assert_allclose(actual[:, 0], [2., 4.])


def test_held_block_labels_and_constant_utilities_do_not_enter_its_fit():
    blocks = np.repeat([0, 1, 2], 6)
    x = np.arange(18).astype(float).reshape(-1, 1)
    label = (x - 8.).reshape(18, 1, 1)
    util = np.stack((np.zeros_like(label), label), axis=-1)
    held = blocks == 1
    views = dict(P=x, z=np.square(x))
    design = [('P',), ('P', 'z')]
    first, constant = policy.oof(views, design, blocks, label, util)
    changed = label.copy()
    changed[held] += 500.
    changed_util = util.copy()
    changed_util[held, ..., 1] -= 1000.
    second, second_constant = policy.oof(views, design, blocks, changed, changed_util)
    np.testing.assert_array_equal(first[:, held], second[:, held])
    np.testing.assert_array_equal(constant[held], second_constant[held])
    assert np.any(first[:, ~held] != second[:, ~held])


def test_raw_choice_and_triplet_permutation_expectation():
    raw = np.array([8., 9., 8., 0., 8., 0.])
    a = np.array([1., 2., 5., 6., 7., 8.])
    delta = np.array([3., -2., -3., 4., 6., -6.])
    values = policy.decision_values(raw, np.column_stack((a, a + delta)), np.ones(6, dtype=bool), 2)
    np.testing.assert_array_equal(values['action_c'], [True, True, True, False, True, False])
    np.testing.assert_allclose(values['shuffled_net'], a + delta * np.tile([1., 1 / 3], 3))
    np.testing.assert_array_equal(values['chosen_net'], [4., 0., 2., 6., 13., 8.])
    truth = policy.residual(delta, 2)
    scores = policy.score(truth, truth, values, np.ones(6, dtype=bool))
    assert scores['pearson'] == pytest.approx(1.) and scores['sign_agreement'] == 1.
    assert scores['chosen_net'] == pytest.approx(5.5)
    assert scores['chosen_minus_oracle_net'] < 0


def test_effect_dimensions_and_exact_panel_alignment():
    n = 576
    panel = dict(line=np.arange(n), block=np.repeat(np.arange(6), 96),
                 kind=np.tile(np.repeat(np.arange(4), 24), 6), sample=np.tile(np.arange(24), 24),
                 token=np.repeat(np.arange(6), 96), pos=np.zeros(n, dtype=int))
    panel.update(target=panel['sample'] + 128, x=panel['token'][:, None], index=panel['line'],
                 nx=np.ones(n, dtype=int), ny=panel['kind'] > 0, nxy=panel['kind'] == 2)
    target = dict(panel, line=panel['line'] + n)
    panels = dict(source=panel, target=target)
    data = dict(gain=np.zeros((21, 2, 8, n)), zero_gain=np.zeros((8, n)), baseline_nll=np.ones(n),
                groups=policy.effects.GROUPS, source_ids=policy.effects.SOURCES)
    data.update(zip(policy.PLAN, policy.effects.subset_plan(panel), strict=True))
    data.update({f'{side}_{key}': fields[key] for side, fields in panels.items() for key in policy.COLUMNS})
    policy.check_effects(data, panels)
    with pytest.raises(AssertionError):
        policy.check_effects(dict(data, gain=data['gain'][1:]), panels)
    with pytest.raises(AssertionError, match='line'):
        policy.check_effects(dict(data, target_line=data['target_line'][::-1]), panels)
    with pytest.raises(AssertionError, match='token'):
        policy.check_effects(dict(data, target_token=data['target_token'] + 1), panels)


def test_overlap_reports_cross_role_vocabulary():
    index = np.array([(0, 9, 4, 5)], dtype=[(name, 'i8') for name in ('shard', 'line', 'text', 'tokens')])
    left = dict(line=np.array([2]), index=index, token=np.array([8]), target=np.array([9]))
    right = dict(left, line=np.array([3]), token=np.array([9]), target=np.array([10]))
    got = policy.overlap(left, right)
    assert got['line'] == 0 and got['physical'] == got['text'] == got['document_tokens'] == 1
    assert got['joint_vocabulary'] == 1 and got['joint_token_ids'] == [9]
