import torch
import pytest

import e1_model as model
import e1_train as train
import e32_sparse as sparse
import e43_eval as evaluation
from e40_recall import recall_positions, recall_read
from test_e1_model import base_model, one_thread


TOKENS = torch.tensor([[9, 4, 8, 9, 4, 7, 4, 4], [4, 4, 4, 4, 4, 4, 4, 4]])


def test_left_match_is_strictly_causal_and_handles_adjacent_repeats():
    expected = torch.tensor([[False, False, False, False, True, False, False, False],
                             [False, False, True, True, True, True, True, True]])
    for stop in range(1, TOKENS.shape[1] + 1):
        for past in (0, stop - 1):
            prefix = TOKENS[:, :stop]
            positions, valid = recall_positions(prefix, past, 'rec_head')
            actual = evaluation.left_match(prefix, past, positions, valid)
            train.verify_tree(actual, expected[:, past:stop])


@pytest.mark.parametrize('dtype', (torch.float32, torch.bfloat16))
def test_full_and_half_scale_before_rounding(dtype):
    attention = torch.full((1, 1, 3, 2), 1., dtype=dtype)
    values = torch.full_like(attention, 1.0625)
    normalized = torch.ones(1, 3, 2)
    gate = torch.nn.Linear(2, 1)
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.fill_(torch.atanh(torch.tensor(.30)).item())
    positions, valid = recall_positions(torch.tensor([[4, 7, 4]]), 0, 'rec_head')
    full = evaluation.scaled_read(attention, values, normalized, gate, positions, valid, 1.)
    train.verify_tree(full, recall_read(attention, values, normalized, gate, 'rec_head', positions, valid))
    expected = attention.clone()
    alpha = .5 * gate.bias.tanh()
    expected[:, :, 2] = (attention[:, :, 2].float() + (.5 * alpha) * (values[:, :, 1].float() -
                                                                       attention[:, :, 2].float())).to(dtype)
    half = evaluation.scaled_read(attention, values, normalized, gate, positions, valid, .5)
    train.verify_tree(half, expected)
    if dtype == torch.bfloat16:
        rounded_half = (attention.float() + .5 * (full.float() - attention.float())).to(dtype)
        assert not torch.equal(half, rounded_half)


@pytest.mark.parametrize('policy', ('off', 'half', 'context'))
@torch.no_grad()
def test_policy_uses_one_prefix_and_preserves_weights(policy):
    active = model.E1(base_model(), 'continuous', reuse_gate='rec_head', ffn_execution='selected').eval()
    for gate in active.adapters:
        gate.bias.copy_(torch.tensor([.4, -.3]))
    before = {name: value.clone() for name, value in active.state_dict().items()}
    original = sparse.recall_read
    original_positions = sparse.recall_positions
    with evaluation.deployment_policy(policy):
        full = train.predict(active, TOKENS)
        suffix_changed = TOKENS.clone()
        suffix_changed[:, 5:] = (suffix_changed[:, 5:] + 1) % active.base.vocab
        changed = train.predict(active, suffix_changed)
    train.verify_tree(full[:, :5], changed[:, :5])
    train.verify_tree(dict(active.state_dict()), before)
    assert sparse.recall_read is original and sparse.recall_positions is original_positions
