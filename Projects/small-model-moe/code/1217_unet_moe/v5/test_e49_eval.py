from unittest.mock import patch

import pytest
import torch

import e1_model as model
import e1_train as train
import e32_sparse as sparse
import e40_recall as recall
import e49_eval as e49
from test_e1_model import base_model, one_thread


@torch.no_grad()
def test_calibration_excludes_invalid_positions_and_mean_uses_native_scale_once():
    active = model.E1(base_model(), 'continuous', reuse_gate='rec_half', ffn_execution='selected').eval()
    tokens = torch.tensor([[4, 7, 4, 4]])
    positions, valid = recall.recall_positions(tokens, 0, 'rec_half')
    assert valid.tolist() == [[False, False, True, True]]
    features = torch.zeros(1, 4, active.base.dim)
    features[0, :, 0] = torch.tensor([1., 1., -1., 1.])
    attention = torch.zeros(1, 2, 4, 1)
    values = torch.ones_like(attention)
    for layer, gate in enumerate(active.adapters, 1):
        gate.weight[:, 0].copy_(torch.tensor([.125, -.25]))
        gate.bias.copy_(torch.tensor([.2, -.1]) * layer)

    def predict(active, batch):
        train.verify_tree(batch, tokens)
        read = sparse.recall_reader(active)
        for gate in active.adapters:
            read(attention, values, features, gate, 'rec_half', positions, valid)

    with patch.object(train, 'predict', side_effect=predict) as predict_call:
        means, stats = e49.calibrate(active, tokens)
    predict_call.assert_called_once()
    assert stats['valid_positions_per_layer'] == [2] * active.base.depth
    read = sparse.recall_reader(active)
    for layer, gate in enumerate(active.adapters):
        alpha = recall.recall_alpha(model.prior_gate_features(features), gate)
        expected = alpha[valid].double().mean(0).float()
        train.verify_tree(means[gate], expected)
        assert stats['mean_alpha'][layer] == expected.tolist()
        assert expected[0] != expected[1]
        assert not torch.equal(expected, alpha.mean((0, 1)))
        with e49.deployment_policy('mean', means):
            actual = read(attention, values, -features, gate, 'rec_half', positions, valid)
        want = .5 * expected.view(1, 2, 1, 1) * valid[:, None, :, None]
        train.verify_tree(actual, want)


@pytest.mark.parametrize('rule, policy', (('rec_half', 'off'), ('rec_bias', 'bias_off')))
@torch.no_grad()
def test_off_applies_only_within_context(rule, policy):
    base = base_model()
    active = model.E1(base, 'continuous', reuse_gate=rule, ffn_execution='selected').eval()
    native = model.E1(base, 'standard', ffn_execution='selected').eval()
    for gate in active.adapters:
        gate.bias.copy_(torch.tensor([.4, -.3]))
    tokens = torch.tensor([[4, 7, 4, 4, 6, 7]])
    alpha = recall.recall_alpha
    before = train.predict(active, tokens)
    with e49.deployment_policy(policy, None):
        disabled = train.predict(active, tokens)
    train.verify_tree(disabled, train.predict(native, tokens))
    assert not torch.equal(disabled, before)
    assert recall.recall_alpha is alpha
    train.verify_tree(train.predict(active, tokens), before)
