from types import SimpleNamespace

import numpy as np
import pytest
import torch

from qk_core import Head, fork, step
from qk_run import (BOUNDARIES, EVENT_STEPS, JOINT, OLD_STEPS, learning_rates,
                    score_group, update_batch, weights_hash)


def test_rates_apply_ramp_and_review_at_exact_boundaries():
    warm = dict(q=.05, v=.04)
    arm = dict(q=[.01, .02, .03, .04], v=.006, a=.02, ramp=2., review='freeze_q')
    assert learning_rates(384, warm, arm) == dict(lr_q=.05, lr_v=.04, lr_c=0.)
    for number in (385, 480):
        assert learning_rates(number, warm, arm) == dict(lr_q=(.02, .04, .06, .08), lr_c=.02, lr_v=.006)
    for number in (481, 768):
        assert learning_rates(number, warm, arm) == dict(lr_q=arm['q'], lr_c=.02, lr_v=.006)
    for review, frozen in [('normal', ()), ('freeze_q', ('lr_q',)), ('freeze_c', ('lr_c',)),
                           ('freeze_v', ('lr_v',)), ('freeze_all', ('lr_q', 'lr_c', 'lr_v'))]:
        rates = learning_rates(769, warm, dict(arm, review=review))
        assert {key for key, value in rates.items() if value == 0.} == set(frozen)


def test_evaluation_and_event_schedules():
    assert BOUNDARIES == (384, 768, 896)
    assert OLD_STEPS == (384, 385, 386, 388, 392, *range(396, 769, 12), 769, 772, 780, 800, 832, 896)
    assert EVENT_STEPS == {1, 384, 768, 896, *range(12, 897, 12)}


def test_expected_ce_and_readback_are_scored_from_separate_truth():
    x = torch.zeros(2, 45, dtype=torch.long)
    clean = np.array([1, 0], dtype=np.uint8)
    positions = np.array([2, 1], dtype=np.uint8)
    e, perm = torch.tensor([1, 1]), torch.tensor([2, 3])
    logits = torch.tensor([[0., 2.] + [0.] * 14, [1., 3.] + [0.] * 14], dtype=torch.float64)
    attention = torch.tensor([[.1, .2, .6, .1], [.1, .25, .5, .15]], dtype=torch.float64)
    model = SimpleNamespace(mode='permuted')

    def evaluate_fn(actual, tokens, group):
        assert actual is model and tokens is x and group is perm
        return logits, attention

    result, stored = score_group(model, x, clean, positions, e, perm, evaluate_fn=evaluate_fn)
    truth = torch.full_like(logits, .1 / 16)
    truth[torch.arange(2), torch.as_tensor(clean).long()] += .9
    nll = -(logits.log_softmax(1) * truth).sum(1)
    entropy = -(truth * truth.log()).sum(1).mean()
    np.testing.assert_allclose(stored['nll'], nll.numpy())
    np.testing.assert_array_equal(stored['pred'], [1, 1])
    np.testing.assert_array_equal(stored['attn_pred'], [2, 2])
    np.testing.assert_array_equal(stored['attn_hit'], [1, 0])
    assert stored['pred'].dtype == stored['attn_hit'].dtype == np.uint8
    assert result['n'] == 2 and result['accuracy'] == result['attn_acc'] == .5
    assert result['attn_mass'] == pytest.approx(.425)
    assert result['risk'] == pytest.approx(float(nll.mean() - entropy))
    changed, changed_stored = score_group(model, x, 1 - clean, positions, e, perm, evaluate_fn=evaluate_fn)
    np.testing.assert_array_equal(stored['pred'], changed_stored['pred'])
    assert result['nll'] != changed['nll']


@pytest.mark.parametrize(('mode', 'route'), [('shared', None), ('tied', 'e'), ('oracle', 'e'), ('permuted', 'perm')])
def test_step_adapter_uses_only_observed_labels_and_permitted_group(mode, route):
    model = SimpleNamespace(mode=mode)
    state = object()
    x, observed = torch.zeros(64, 45, dtype=torch.long), torch.arange(64) % 16
    e, perm = torch.arange(64) % 4, (torch.arange(64) + 2) % 4
    rates = dict(lr_q=.02, lr_c=.01, lr_v=.03)
    expected = e if route == 'e' else perm if route == 'perm' else None

    def training(actual, optimizer, tokens, target, group, **kwargs):
        assert actual is model and optimizer is state and tokens is x and target is observed
        assert group is expected and kwargs == rates
        return {'seen': True}

    result, seconds = update_batch(model, state, x, observed, e, perm, rates, step_fn=training)
    assert result == {'seen': True} and seconds >= 0


def test_same_prefix_updates_gradients_and_logical_hashes_match():
    x = torch.zeros(64, 45, dtype=torch.long)
    x[:, 2:32:8] = torch.tensor([15, 16, 15, 16])
    x[:, 4:32:8] = torch.tensor([39, 39, 40, 40])
    x[:, 7:32:8] = torch.tensor([55, 56, 57, 58])
    x[:, 37], x[:, 40], x[:, 42], x[:, 43] = 39, 23, 71, 83
    y = torch.arange(64) % 4
    e = torch.arange(64) % 4
    initial = Head(5, 7, dtype=torch.float32)
    left, first = fork(initial, 'oracle')
    right, second = fork(initial, 'oracle')
    assert weights_hash(initial, canonical=True) == weights_hash(left, canonical=True)
    assert weights_hash(initial) != weights_hash(left)
    rates = dict(lr_q=.02, lr_c=.01, lr_v=.03)
    one, _ = update_batch(left, first, x, y, e, e.roll(1), rates)
    two = step(right, second, x, y, e, **rates)
    torch.testing.assert_close(one, two, rtol=0, atol=0)
    assert weights_hash(left) == weights_hash(right)
    same = weights_hash(left, canonical=True)
    with torch.no_grad():
        right.K[3, 0, 0] += 1.
    assert weights_hash(right, canonical=True) != same
