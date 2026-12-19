import pytest
import torch

import e1_model as model
import e1_train as train
import e32_sparse as sparse
import e46_eval as e46
import e47_eval as e47
from e40_recall import recall_positions
from test_e1_model import base_model, one_thread


@pytest.mark.parametrize('dtype', (torch.float32, torch.bfloat16))
@torch.no_grad()
def test_constant_gate_ignores_features_and_halves_alpha_before_cast(dtype):
    tokens = torch.tensor([[4, 7, 4, 4]])
    positions, valid = recall_positions(tokens, 0, 'rec_bias')
    assert positions.tolist() == [[0, 0, 1, 3]]
    attention = torch.ones(1, 2, 4, 1, dtype=dtype)
    values = torch.tensor([1., 1.0625, 1.25, 1.5], dtype=dtype).view(1, 1, 4, 1).expand_as(attention)
    gate = torch.nn.Linear(2, 2)
    gate.weight.fill_(2.)
    gate.bias.copy_(torch.atanh(torch.tensor([.30, -.30])))
    inputs = torch.ones(1, 4, 2)
    recalled = values.float()[:, :, [0, 0, 1, 3]]
    alpha = .5 * gate.bias.tanh().view(1, 2, 1, 1) * valid[:, None, :, None]
    original = sparse.recall_read

    def read(features):
        return sparse.recall_read(attention, values, features, gate, 'rec_bias', positions, valid)

    full = read(inputs)
    train.verify_tree(full, read(-3. * inputs))
    train.verify_tree(full, (attention.float() + alpha * (recalled - attention.float())).to(dtype))
    with e46.half_read():
        half = read(inputs)
        train.verify_tree(half, read(-3. * inputs))
    expected = (attention.float() + (.5 * alpha) * (recalled - attention.float())).to(dtype)
    train.verify_tree(half, expected)
    assert not torch.equal(full, half)
    if dtype == torch.bfloat16:
        rounded_half = (attention.float() + .5 * (full.float() - attention.float())).to(dtype)
        assert not torch.equal(half, rounded_half)
    assert sparse.recall_read is original


@torch.no_grad()
def test_bias_half_has_no_future_leakage_and_preserves_parameters():
    active = model.E1(base_model(), 'continuous', reuse_gate='rec_bias', ffn_execution='selected').eval()
    for gate in active.adapters:
        gate.bias.copy_(torch.tensor([.4, -.3]))
    before = {name: value.clone() for name, value in active.state_dict().items()}
    x = torch.tensor([[4, 7, 4, 4, 6, 7], [3, 3, 5, 3, 4, 5]])
    changed = x.clone()
    changed[:, 4:] = torch.tensor([[4, 4], [3, 3]])
    for policy in ('bias', 'bias_half'):
        context = e46.half_read() if policy == 'bias_half' else e47.nullcontext()
        with context:
            full = train.predict(active, x)
            future = train.predict(active, changed)
        train.verify_tree(full[:, :4], future[:, :4])
    train.verify_tree(dict(active.state_dict()), before)
    assert not active.training


def test_locked_documents_reuses_only_e47_bounds(monkeypatch):
    def select(u, groups):
        assert (e46.START, e46.STOP) == (597858, 599906)
        return groups

    original = e46.START, e46.STOP
    monkeypatch.setattr(e46, 'locked_documents', select)
    groups = object()
    assert e47.locked_documents(None, groups) is groups
    assert (e46.START, e46.STOP) == original
