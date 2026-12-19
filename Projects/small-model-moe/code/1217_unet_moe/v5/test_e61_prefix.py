from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e61_prefix as prefix
from e1_model import E1
from test_e1_model import X, base_model, one_thread


def test_unique_earlier_bigram_uses_visible_successor_and_never_position_zero():
    words = np.array([[3, 3, 3, 3, 8, 3, 3, 9], [1, 2, 5, 1, 2, 6, 7, 9]])
    x = words[:, :-1]
    j, suggestion = prefix.candidates(x)
    assert j[0].tolist() == [-1, -1, 1, -1, -1, -1, -1]
    assert suggestion[0, 2] == x[0, 2]  # An overlapping predecessor has a visible successor.
    assert j[1, 4] == 1 and suggestion[1, 4] == 5 and words[1, 5] == 6
    for t in range(x.shape[1]):
        past = prefix.candidates(x[:, :t + 1])
        np.testing.assert_array_equal(past[0], j[:, :t + 1])
        np.testing.assert_array_equal(past[1], suggestion[:, :t + 1])
    changed = x.copy()
    changed[:, 5:] = 0
    got = prefix.candidates(changed)
    np.testing.assert_array_equal(got[0][:, :5], j[:, :5])
    np.testing.assert_array_equal(got[1][:, :5], suggestion[:, :5])


def test_bucket_masks_use_gold_only_to_score_eligibility_groups():
    words = np.array([[1, 2, 5, 1, 2, 6], [1, 2, 5, 1, 2, 5],
                      [1, 2, 5, 1, 2, 1], [1, 2, 3, 1, 2, 3], [1, 2, 3, 1, 2, 4]])
    vocab_groups = np.array([0, 2, 0, 0, 0, 2, 3])
    j, suggestion = prefix.candidates(words[:, :-1])
    eligible = j >= 0
    hit = eligible & (suggestion == words[:, 1:])
    masks = prefix.groups_for(prefix.data.test_masks(words, vocab_groups), eligible, hit)
    expected = {'tail_first': 0, 'tail_seen_hit': 1, 'tail_seen_miss': 2, 'common_hit': 3, 'common_miss': 4}
    for name, doc in expected.items():
        assert np.argwhere(masks[name]).tolist() == [[doc, 4]]
    assert masks['all_eligible'].sum() == 5 and masks['common'].sum() == 2
    assert masks['all'].sum() == 25 and masks['ineligible_tail_first'].any()
    assert not (masks['ineligible_tail_first'] & eligible).any()


def test_token_scores_leave_unavailable_suggestions_undefined():
    logits = torch.tensor([[[1., 2., 3.], [3., 2., 1.], [2., 1., 3.]]])
    target = torch.tensor([[2, 1, 0]])
    picked = torch.tensor([[-1, 2, 0]])
    loss, gold, suggestion = prefix.token_scores(logits, target, picked)
    torch.testing.assert_close(loss, F.cross_entropy(logits.transpose(1, 2), target, reduction='none'))
    torch.testing.assert_close(gold, -loss)
    assert torch.isnan(suggestion[0, 0])
    torch.testing.assert_close(suggestion[0, 1:], logits.log_softmax(-1)[0, [1, 2], [2, 0]])


def test_paired_directions_and_target_weighted_denominators():
    eligible = np.array([[True, True], [False, True]])
    missing = ~eligible
    native = np.array([[1., 1.], [1., 1.]])
    base = dict(loss=native, suggestion_logp=np.where(eligible, np.log(.25), np.nan))
    scores = {(prefix.NATIVE, 'normal'): base}
    for name, _ in prefix.ARMS[1:]:
        scores[name, 'normal'] = dict(loss=np.array([[4., 4.], [3., 2.]]),
                                      suggestion_logp=np.where(eligible, np.log(.5), np.nan))
        scores[name, 'off'] = dict(loss=native + 1., suggestion_logp=np.where(eligible, np.log(.125), np.nan))
    groups = dict(all=np.ones_like(eligible), all_eligible=eligible, no_suggestion=missing)
    measured = list(prefix.comparisons(scores, groups, eligible, draws=64))
    keys = [(row['run'], row['contrast'], row['bucket']) for row in measured]
    assert keys == [(run, contrast, bucket)
                    for run in ('e58vd', 'e57c', 'e57h')
                    for contrast in ('normal_minus_off', 'normal_minus_native', 'off_minus_native')
                    for bucket in ('all', 'all_eligible', 'no_suggestion')]
    rows = dict(zip(keys, measured, strict=True))
    row = rows['e58vd', 'normal_minus_off', 'all_eligible']
    assert row['n'] == row['n_suggestion'] == 3 and row['n_documents'] == 2
    assert row['run_nll'] == pytest.approx(10 / 3) and row['reference_nll'] == 2.
    assert row['delta_nats'] == pytest.approx(4 / 3)
    assert row['delta_suggestion_probability'] == pytest.approx(.375)
    total = rows['e58vd', 'normal_minus_native', 'all']
    assert (total['n'], total['n_suggestion'], total['delta_nats']) == (4, 3, 2.25)
    off = rows['e58vd', 'off_minus_native', 'no_suggestion']
    assert off['n'] == 1 and off['delta_nats'] == 1.
    assert off['n_suggestion'] == 0 and off['delta_suggestion_probability'] is None
    assert off['suggestion_lower_95'] is None and off['suggestion_zero_denominator_draws'] == 64


@pytest.mark.parametrize('rule', ('soft_detach', 'sep_add', 'rec_match_half'))
@torch.no_grad()
def test_native_wrapper_equals_zero_read_and_preserves_trained_weights(rule):
    trained = base_model()
    active = E1(trained, 'continuous', reuse_gate=rule, ffn_execution='selected').eval()
    with torch.no_grad():
        trained.lm_head.weight.add_(.05)
    off = prefix.disable_read(active)
    assert off.base is trained and not off.training and not active.training
    torch.testing.assert_close(prefix.trainer.predict(off, X), prefix.trainer.predict(active, X), atol=0, rtol=0)
    for gate in active.adapters:
        gate.bias.fill_(.5)
    saved = deepcopy(active.state_dict())
    before = prefix.trainer.predict(off, X)
    active_logits = prefix.trainer.predict(active, X)
    torch.testing.assert_close(prefix.trainer.predict(off, X), before, atol=0, rtol=0)
    if rule != 'rec_match_half':
        assert not torch.equal(active_logits, before)
    prefix.trainer.verify_tree(active.state_dict(), saved)
