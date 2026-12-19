from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from e1_model import E1, PRECISION_GATES
import e32_sparse as sparse
from e53_intervene import intervene_match, match_statistics, predict_policy, trainer
from e53_match import soft_match
from test_e1_model import X, base_model, one_thread


def test_policy_partitions_original_mass_and_cue_without_renormalization():
    tokens = torch.tensor([[0, 1, 0, 2, 1]])
    embeddings = torch.tensor([[[1., 0.], [.8, .6], [1., 0.], [0., 1.], [.8, .6]]])
    match = soft_match(embeddings, 0, 'soft_bind')
    p, m, cue = match
    same, different, off, winner = (intervene_match(match, embeddings, tokens, policy)
                                    for policy in ('same', 'different', 'off', 'winner'))
    for left, right, original in zip(same, different, match, strict=True):
        torch.testing.assert_close(left + right, original)
    assert same[0].count_nonzero() and different[0].count_nonzero()
    for t in range(tokens.shape[1]):
        for j in range(t):
            has_same_id = tokens[0, t] == tokens[0, j]
            kept = same[0] if has_same_id else different[0]
            removed = different[0] if has_same_id else same[0]
            assert kept[0, t, j] == p[0, t, j] and removed[0, t, j] == 0
    assert not any(part.any() for part in off)
    torch.testing.assert_close(winner[1], m, atol=0, rtol=0)
    at = p.argmax(-1, keepdim=True)
    torch.testing.assert_close(winner[0].gather(-1, at).squeeze(-1), m, atol=0, rtol=0)
    assert winner[0].count_nonzero(-1).tolist() == [[0, 1, 1, 1, 1]]
    for result in (same, different, off, winner):
        assert not result[0].triu().any()
        assert not any(part[:, 0].any() for part in result)
        z = F.normalize(embeddings, dim=-1)
        expected = torch.zeros_like(cue)
        for t in range(1, tokens.shape[1]):
            for j in range(1, t):
                expected[0, t] += result[0][0, t, j] * z[0, t - 1].dot(z[0, j - 1])
        torch.testing.assert_close(result[2], expected)
    stats = match_statistics(match, tokens)
    torch.testing.assert_close(stats[..., 0], m)
    torch.testing.assert_close(stats[..., 1], different[1])
    torch.testing.assert_close(stats[..., 2], p.amax(-1))
    assert stats[..., 3].tolist() == [[0., 1., 0., 1., 0.]]


@pytest.mark.parametrize('policy', ('same', 'different', 'off', 'winner'))
def test_single_token_has_only_the_null_slot(policy):
    tokens = torch.tensor([[2]])
    embeddings = torch.tensor([[[1., 0.]]])
    match = soft_match(embeddings, 0, 'soft_bind')
    for actual, expected in zip(intervene_match(match, embeddings, tokens, policy), match, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize('rule', ('soft_bind', 'soft_detach', *PRECISION_GATES))
@torch.no_grad()
def test_model_policy_forward_exact_strength_and_prefix(rule):
    base = base_model()
    active = E1(base, 'continuous', reuse_gate=rule, ffn_execution='selected')
    native = E1(base, 'standard', ffn_execution='selected').eval()
    for gate in active.adapters:
        gate.bias.fill_(.4)
        gate.weight[:, -1].fill_(.3)
    if rule in PRECISION_GATES:
        active.adapters[0].adjust.bias.copy_(torch.tensor([.1, -.15, .2, -.3]))
    site = 'precision_match' if rule in PRECISION_GATES else 'soft_match'
    changed = X.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % base.vocab
    trained_strength = trainer.predict(active.train(), X)
    normal = trainer.predict(active.eval(), X)
    state = deepcopy(active.state_dict())
    with patch.object(sparse, site, wraps=getattr(sparse, site)) as calls:
        for policy in ('normal', 'same', 'different', 'off', 'winner', 'full'):
            calls.reset_mock()
            actual, stats = predict_policy(active, X, policy)
            calls.assert_called_once()
            assert (stats is not None) == (policy == 'normal')
            if policy == 'normal':
                train_expected = normal
            elif policy == 'full':
                train_expected = trained_strength
            elif policy == 'off':
                train_expected = trainer.predict(native, X)
            else:
                train_expected = None
            if train_expected is not None:
                torch.testing.assert_close(actual, train_expected, atol=0, rtol=0)
            future, _ = predict_policy(active, changed, policy)
            torch.testing.assert_close(actual[:, :3], future[:, :3], atol=2e-6, rtol=2e-5)
    assert not torch.equal(normal, trained_strength)
    assert not active.training
    trainer.verify_tree(active.state_dict(), state)
