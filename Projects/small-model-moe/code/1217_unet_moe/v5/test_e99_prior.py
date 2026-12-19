from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e99_prior as prior
from test_e99_fork import LAYER, TAIL, X, fixture, one_thread


def test_category_mass_mapping_empty_class_and_ce_identity():
    y = X.roll(-1, 1)
    logits = torch.sin(torch.arange(X.numel() * len(TAIL), dtype=torch.float32)).reshape(*X.shape, -1)
    values, log_p, gold = prior.score(logits, y, prior.class_masks(X, TAIL))
    prior.verify_scores(values.numpy(), log_p.numpy(), gold.numpy())
    assert log_p[0, 0, 2].isneginf() and gold[0, 0] == 1
    assert gold[0, 3] == 2
    for d, row in enumerate(X.tolist()):
        for i, current in enumerate(row):
            pairs = {row[j + 1] for j in range(i) if row[j] == current}
            classes = torch.tensor([3 if not tail else 0 if token not in row[:i + 1] else 2 if token in pairs else 1
                                    for token, tail in enumerate(TAIL.tolist())])
            expected = torch.stack([logits[d, i].double().softmax(-1)[classes == g].sum().log() for g in range(4)])
            torch.testing.assert_close(log_p[d, i].double(), expected, atol=5e-7, rtol=1e-6)
            assert gold[d, i] == classes[y[d, i]]


def test_three_offset_fit_is_repeatable_and_held_application_is_frozen():
    target = np.repeat(np.arange(4), [1, 2, 3, 4])
    log_p = np.full((len(target), 4), -np.log(4.))
    ce = -log_p[np.arange(len(target)), target]
    bias, fit = prior.fit_bias(log_p, target, ce)
    second, other = prior.fit_bias(log_p, target, ce)
    np.testing.assert_array_equal(bias, second)
    assert fit == other and fit['gradient_max_abs'] <= 1e-7
    np.testing.assert_allclose(bias, np.log(np.array([.25, .5, .75, 1.])), atol=1e-6)
    held_log_p = np.log(np.array([[.25, .5, 0., .25], [.5, 0., .25, .25]]), where=np.array(
        [[True, True, False, True], [True, False, True, True]]), out=np.full((2, 4), -np.inf))
    gold = np.array([1, 2])
    mass = -held_log_p[np.arange(2), gold]
    raw = prior.compose(mass, np.array([.2, .7]))
    with patch.object(prior, 'fit_bias', side_effect=AssertionError('DEV must never be fitted')):
        got = prior.corrected(raw, held_log_p, gold, bias)
        prior.corrected(raw * 2, held_log_p, gold, bias)
    expected_prob = np.exp(held_log_p + bias)
    expected_prob /= expected_prob.sum(1, keepdims=True)
    np.testing.assert_allclose(got, prior.compose(-np.log(expected_prob[np.arange(2), gold]), raw[:, 2]))
    np.testing.assert_array_equal(bias, second)


def test_remix_matches_fork_rules_and_frequency_edges():
    left = torch.arange(X.numel() * len(TAIL), dtype=torch.float32).reshape(*X.shape, -1)
    right = -left + 1.
    masks = prior.class_masks(X, TAIL)
    perm = prior.fork.make_perm(TAIL)
    for rule in prior.REMIXES[:-1]:
        result = prior.remix(left, right, masks, rule, perm)
        expected = prior.fork.merge_logits(left, right, X, TAIL, rule, perm)
        torch.testing.assert_close(result, expected, atol=0., rtol=0.)
    freq = prior.remix(left, right, masks, 'freq', perm)
    torch.testing.assert_close(freq[..., TAIL], left[..., TAIL], atol=0., rtol=0.)
    torch.testing.assert_close(freq[..., ~TAIL], (left[..., ~TAIL] + right[..., ~TAIL]) / 2., atol=0., rtol=0.)


def test_replay_uses_one_factual_forward_and_matches_archive(tmp_path):
    model, opt = fixture()
    model.eval()
    spec = dict(rule='abc', layer=LAYER)
    prior.fork.attach(model, opt, LAYER)
    with torch.no_grad():
        model.fork_qk['q'].mul_(1.5)
    words = torch.cat((X, X[:, :1]), dim=1).numpy().astype(np.uint16)
    groups = 2 * TAIL.numpy().astype(np.int64)
    perm = prior.fork.make_perm(TAIL)
    with patch.object(prior.fork, 'fork_forward', wraps=prior.fork.fork_forward) as forward:
        traces, log_p, category = prior.replay(model, words, TAIL, spec, perm,
                                               interventions=prior.REMIXES, batch=2, bf16=False)
        assert forward.call_count == 1
    prior.verify_scores(traces['raw'], log_p, category)
    np.testing.assert_array_equal(traces['raw'], traces['abc'])
    archived, _ = prior.train.evaluate(model, words, groups, TAIL, spec, perm, batch=2, bf16=False)
    path = tmp_path / 'dev.npz'
    np.savez(path, step=prior.train.END, **archived)
    masks = prior.train.nat_data.test_masks(words, groups)
    prior.compare_archive(path, traces['raw'], category, masks)
    damaged = traces['raw'].copy()
    damaged[0, 0, 0] += 1e-4
    with pytest.raises(AssertionError):
        prior.compare_archive(path, damaged, category, masks)
    assert np.isfinite(F.cross_entropy(torch.tensor([[1., 2.]]), torch.tensor([0])).item())
