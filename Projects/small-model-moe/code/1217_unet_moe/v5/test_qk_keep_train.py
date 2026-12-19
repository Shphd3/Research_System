from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
import torch

import qk_keep_train as review
from test_qk_core import batch
from test_qk_tournament import RATES, fork, single_cpu_thread, stream


def digest(*arrays):
    value = sha256()
    for array in arrays:
        value.update(array.tobytes(order='C'))
    return value.hexdigest()


def snapshot(model, adam):
    return dict(model=deepcopy(model.state_dict()), optimizer=deepcopy(adam.state_dict()),
                weights_sha256=review.qr.weights_hash(model))


@pytest.mark.parametrize('branch', ('free', 'K', 'gate', 'both'))
def test_refork_preserves_full_adam_and_only_stops_selected_blocks(fork, single_cpu_thread, branch):
    warm, afree = fork
    model, adam = review.tournament.start(warm, afree, 700073, 'knearfree')
    x, y = batch()
    review.review_update(model, adam, x, y, RATES, 'free')
    saved = snapshot(model, adam)
    expected_hash = review.smooth.tensor_hash(digest, saved['optimizer'])
    restored, state = review.restore(model.eval().requires_grad_(False), saved, digest, expected_hash)
    assert restored.K.data_ptr() != model.K.data_ptr()
    model_hash = review.qr.weights_hash(model)
    loss, admitted, _ = review.review_update(restored, state, x, y, RATES, branch)
    assert np.isfinite(loss) and admitted == len(x)
    review.check_frozen(restored, state, saved, branch)
    assert state.qk_steps.tolist() == [0] + [1 if branch in ('K', 'both') else 2] * 3
    assert int(state.condition_steps) == (1 if branch in ('gate', 'both') else 2)
    assert int(state.value_steps) == 2 and not torch.equal(restored.V, saved['model']['V'])
    assert review.qr.weights_hash(model) == model_hash
    assert review.smooth.tensor_hash(digest, adam.state_dict()) == expected_hash
    with pytest.raises(AssertionError):
        review.restore(model, saved, digest, 'wrong optimizer digest')


@pytest.mark.parametrize(('mode', 'branch'), (('knearfree', 'free'), ('knear', 'guard')))
def test_native_replay_matches_losses_admissions_and_optimizer(fork, single_cpu_thread, mode, branch):
    warm, afree = fork
    native, adam = review.tournament.start(warm, afree, 700073, mode)
    x, y = batch()
    x = x.clone()
    x[:, 42] = 71 + torch.arange(len(x)) % 2
    first = review.report.JOINT + 1
    training = stream(x, y, first + 1)
    review.tournament.update(native, adam, mode, None, training, first - 1, RATES)
    if branch == 'guard':
        review.tournament.direct.compute.force_prior(native, x, 'mixed')
    saved = snapshot(native, adam)
    replay, state = review.restore(native, saved, digest, review.smooth.tensor_hash(digest, saved['optimizer']))
    for step in (first, first + 1):
        row, _ = review.tournament.update(native, adam, mode, None, training, step, RATES)
        loss, admitted, _ = review.review_update(replay, state, x, y, RATES, branch)
        updates = {key: [row[key]] for key in ('loss', 'admitted', 'qk_steps', 'condition_steps', 'value_steps')}
        review.verify_native_step(state, loss, admitted, dict(updates, step=[step]), 0)
        if branch == 'guard' and step == first:
            assert 0 < admitted < len(x)
    endpoint = snapshot(native, adam)
    review.verify_native_final(replay, state, endpoint, digest, review.smooth.tensor_hash(digest, endpoint['optimizer']))
    if branch == 'guard':
        fixed, fixed_adam = review.restore(native, saved, digest, review.smooth.tensor_hash(digest, saved['optimizer']))
        for _ in range(2):
            review.review_update(fixed, fixed_adam, x, y, RATES, 'both')
        assert int(state.condition_steps) > int(fixed_adam.condition_steps)
        assert review.qr.weights_hash(replay) != review.qr.weights_hash(fixed)


def test_origin_modes_and_review_support():
    recipes = {label: dict(label=label, mode=mode, q=.08, a=.036, v=.004)
               for label, mode in dict(review.ORIGINS, oldzsingle='zsingle').items()}
    review.validate_origins(recipes)
    with pytest.raises(AssertionError):
        review.validate_origins(dict(recipes, oldknear=dict(recipes['oldknear'], mode='knearfree')))
    with pytest.raises(KeyError):
        review.validate_origins({label: arm for label, arm in recipes.items() if label != 'oldknear'})
    assert review.branches('oldknearfree') == ('free', 'K', 'gate', 'both')
    assert review.branches('oldknear') == ('free', 'K', 'gate', 'both', 'guard')
    assert (review.REVIEW.start, review.REVIEW.stop, len(review.REVIEW)) == (769, 897, 128)


def test_pooled_tail_uses_example_and_initially_correct_denominators():
    before = np.tile([True, True, False, True], (4, 1))
    after = np.tile([False, False, True, True], (4, 1))
    routes = np.tile([0, 1, 2, 3], (4, 1))
    changed = np.tile([0, 2, 2, 3], (4, 1))
    metrics = [dict(n=4, nll=.6)] * 4
    joint = (metrics, before, routes, None)
    final = ([dict(n=4, nll=.8)] * 4, after, changed, None)
    rows = [row for world in (1, 2) for row in review.endpoint_rows(
        dict(world=world, origin='oldknearfree', branch='K'), 'old_seen', joint, final)]
    pooled, = review.pooled_tail(rows)
    assert pooled['worlds'] == 2 and pooled['n'] == 24 and pooled['native_joint_correct'] == 18
    assert pooled['correct_to_wrong'] == 12 and pooled['wrong_to_correct'] == 6
    assert pooled['lost_same_route_n'] == 6 and pooled['changed_route_n'] == 6
    assert pooled['retained_rate'] == 1 / 3 and pooled['correct_to_wrong_rate'] == .5
    assert pooled['final_accuracy'] == .5 and pooled['review_dr'] == pytest.approx(.2)
    assert [pooled[f'final_route_{i}_n'] for i in range(4)] == [6, 0, 12, 6]
