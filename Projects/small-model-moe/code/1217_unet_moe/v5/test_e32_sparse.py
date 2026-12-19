from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

import e1_model
from e1_train import BALANCE, masked_ce
from e32_sparse import forward
from test_e1_model import X, base_model, one_thread


def make_model(rule, *, tied=False):
    model = e1_model.E1(base_model(), 'standard' if rule is None else 'continuous', reuse_gate=rule)
    with torch.no_grad():
        if tied:
            for layer in model.base.layers:
                layer.router.weight.zero_()
        for gate in model.adapters:
            gate.weight[0, 0] = .125
            gate.weight[1, 1] = -.2
            gate.bias.copy_(torch.tensor([.15, -.35, .25, .55]))
    return model


@pytest.mark.parametrize('rule', [None, *e1_model.PRIMARY_EXPERT_GATES])
def test_sparse_matches_dense_forward_backward_and_update(rule):
    reference = make_model(rule)
    sparse = deepcopy(reference)
    targets = X.roll(-1, 1)
    keep = torch.ones_like(targets, dtype=torch.bool)
    dense_out, sparse_out = reference(X), forward(sparse, X)
    assert dense_out.keys() == sparse_out.keys()
    torch.testing.assert_close(sparse_out['logits'], dense_out['logits'], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(sparse_out['aux'], dense_out['aux'], atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(sparse_out['loads'], dense_out['loads'], atol=0., rtol=0.)
    for model, out in ((reference, dense_out), (sparse, sparse_out)):
        optimizer = torch.optim.SGD(model.parameters(), lr=.03)
        (masked_ce(out['logits'], targets, keep) + BALANCE * out['aux']).backward()
        optimizer.step()
    for (name, expected), (actual_name, actual) in zip(reference.named_parameters(), sparse.named_parameters(), strict=True):
        assert name == actual_name
        assert actual.grad is not None and expected.grad is not None
        torch.testing.assert_close(actual.grad, expected.grad, atol=3e-6, rtol=5e-5, msg=name)
        torch.testing.assert_close(actual, expected, atol=3e-7, rtol=5e-6, msg=name)


@pytest.mark.parametrize('rule', [None, 'ffn_pair_read', 'ffn_relative_read', 'ffn_relativeweight_read'])
def test_dispatch_counts_actual_expert_matmuls_with_ties_and_empty_groups(rule):
    model = make_model(rule, tied=True)
    tokens = X[:1, :1]
    experts = {bank[expert].data_ptr(): (layer_index, expert, stage)
               for layer_index, layer in enumerate(model.base.layers)
               for stage, bank in enumerate((layer.expert_w1, layer.expert_w2))
               for expert in range(layer.experts)}
    original = torch.Tensor.__matmul__
    calls = []

    def record(left, right):
        calls.append((*experts[right.data_ptr()], left.shape[0]))
        return original(left, right)

    with torch.no_grad(), patch.object(torch.Tensor, '__matmul__', new=record):
        out = forward(model, tokens, trace=True)
    depth, n_experts = model.base.depth, model.base.experts
    counts = out['dispatch_counts']
    assert counts.shape == (depth, 1 if rule is None else 2, n_experts)
    assert out['routes'].shape == out['weights'].shape == (depth, 1, 1, 2)
    torch.testing.assert_close(out['weights'].sum(-1), torch.ones(depth, 1, 1))
    _, primary = e1_model.primary_expert(torch.zeros(n_experts))
    assert out['routes'][..., 0].eq(primary.item()).all()
    assert out['routes'][..., 0].ne(out['routes'][..., 1]).all()
    expected = []
    for layer, dispatches in enumerate(counts.tolist()):
        for wave, group in enumerate(dispatches):
            ids = out['routes'][layer, 0, 0]
            selected = ids if rule is None else ids[wave:wave + 1]
            assert group == selected.bincount(minlength=n_experts).tolist()
            assert sum(group) == (2 if rule is None else 1)
            expected.extend((layer, expert, stage, size) for expert, size in enumerate(group) if size for stage in (0, 1))
    assert calls == expected
    assert len(calls) == 4 * depth
    torch.testing.assert_close(out['loads'], counts.sum(1).float() / 2, atol=0., rtol=0.)
    torch.testing.assert_close(out['logits'], model(tokens)['logits'], atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('rule', [None, 'ffn_pair_read', 'ffn_relative_read', 'ffn_relativeweight_id'])
@pytest.mark.parametrize('bf16', [False, True])
def test_prefill_and_single_token_decode_match_full_sequence(rule, bf16):
    model = make_model(rule, tied=bf16).eval()
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        full = forward(model, X, trace=True)
        dense = model(X)
        prefix = forward(model, X[:, :2], cache=(), trace=True)
        pieces = [prefix]
        for step in range(2, X.shape[1]):
            pieces.append(forward(model, X[:, step:step + 1], cache=pieces[-1]['cache'], trace=True))
    tolerance = dict(atol=.02, rtol=.03) if bf16 else dict(atol=2e-6, rtol=2e-5)
    assert 'cache' not in full and len(prefix['cache']) == model.base.depth
    torch.testing.assert_close(full['logits'], dense['logits'], **tolerance)
    torch.testing.assert_close(full['aux'], dense['aux'], atol=.003 if bf16 else 1e-7, rtol=1e-6)
    torch.testing.assert_close(full['loads'], dense['loads'], atol=0., rtol=0.)
    torch.testing.assert_close(torch.cat([piece['logits'] for piece in pieces], dim=1), full['logits'], **tolerance)
    torch.testing.assert_close(torch.cat([piece['routes'] for piece in pieces], dim=2), full['routes'], atol=0., rtol=0.)
    torch.testing.assert_close(torch.cat([piece['weights'] for piece in pieces], dim=2), full['weights'], **tolerance)
    for (k, v), (initial_k, initial_v) in zip(pieces[-1]['cache'], prefix['cache'], strict=True):
        assert k.shape == v.shape == (X.shape[0], model.base.heads, X.shape[1], model.base.head_dim)
        torch.testing.assert_close(k[..., :2, :], initial_k, atol=0., rtol=0.)
        torch.testing.assert_close(v[..., :2, :], initial_v, atol=0., rtol=0.)


def test_bf16_backward_keeps_primary_expert_and_gate_gradients():
    model = make_model('ffn_relative_read', tied=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = forward(model, X, trace=True)
        loss = masked_ce(out['logits'], X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool))
    loss.backward()
    for layer_index, (layer, gate) in enumerate(zip(model.base.layers, model.adapters, strict=True)):
        counts = out['dispatch_counts'][layer_index]
        primary = counts[0].ne(0)
        unused = counts.sum(0).eq(0)
        assert primary.any() and unused.any()
        for bank in (layer.expert_w1, layer.expert_w2):
            assert bank.grad[primary].count_nonzero() and not bank.grad[unused].any()
        assert gate.weight.grad.count_nonzero() and gate.bias.grad.count_nonzero()
