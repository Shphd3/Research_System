from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_model as model
import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e40_recall import recall_positions, recall_read
from test_e1_model import base_model, one_thread
from test_e20_reuse import recipe
from test_e30_history import SEEN, TOKENS


def config(rule):
    return dict(recipe(rule, None), ffn_execution='selected')


@pytest.mark.parametrize('rule', ('rec_pair', 'rec_wrong'))
def test_indices_for_consecutive_repeats_prefixes_and_decode(rule):
    expected = torch.tensor([[0, 1, 0, 2, 3, 0], [0, 0, 1, 3, 0, 2]])
    if rule == 'rec_wrong':
        expected = torch.where(SEEN, torch.arange(TOKENS.shape[1]).sub(1).clamp_min(0), 0)
    for end in range(1, TOKENS.shape[1] + 1):
        prefix = TOKENS[:, :end]
        train.verify_tree(recall_positions(prefix, 0, rule), (expected[:, :end], SEEN[:, :end]))
        train.verify_tree(recall_positions(prefix, end - 1, rule), (expected[:, end - 1:end], SEEN[:, end - 1:end]))


@pytest.mark.parametrize('rule', model.RECALL_GATES)
@torch.no_grad()
def test_config_and_exact_zero_gate(rule):
    cfg = config(rule)
    train.validate_config(cfg)
    for invalid in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None), dict(gate_signal=None),
                    dict(router_credit='lm', mix_credit='first_tail', mix_extra=.3)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    base = base_model()
    active = train.build_model(base, cfg)
    native = model.E1(base, 'standard', ffn_execution='selected')
    width = base.heads if rule in model.RECALL_READ_GATES else base.experts
    assert active.adapters[0].out_features == width
    assert rule not in (*model.HISTORY_QUERY_GATES, *model.SELECTED_ONLY_FFN_GATES)
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    assert train.parameter_budget(active) == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            train.verify_tree(sparse.forward(active, TOKENS, trace=True), sparse.forward(native, TOKENS, trace=True))


@pytest.mark.parametrize('rule', model.RECALL_READ_GATES)
def test_read_mix_formula_and_live_native_values(rule):
    attention = torch.arange(12, dtype=torch.float32).reshape(1, 2, 3, 2) / 10
    values = (attention + .37).requires_grad_()
    normalized = torch.tensor([[[1., 2.], [1., -2.], [2., 1.]]], requires_grad=True)
    gate = torch.nn.Linear(2, 2)
    with torch.no_grad():
        gate.weight.copy_(torch.tensor([[.3, .2], [0., -.5]]))
        gate.bias.copy_(torch.tensor([.4, -.2]))
    positions, valid = recall_positions(torch.tensor([[1, 2, 1]]), 0, rule)
    assert positions[0, 2] == 1
    if rule == 'rec_bias':
        gate_logits = gate.bias
    else:
        x = normalized[0, 2].detach()
        gate_logits = gate(x / (x.square().mean() + 1e-6).sqrt())
    alpha = .5 * gate_logits.tanh()
    if rule == 'rec_tied':
        alpha = alpha.mean()
    actual = recall_read(attention, values, normalized, gate, rule, positions, valid)
    train.verify_tree(actual[:, :, :2], attention[:, :, :2])
    expected = attention[0, :, 2] + alpha.reshape(-1, 1) * (values[0, :, 1] - attention[0, :, 2])
    torch.testing.assert_close(actual[0, :, 2], expected)
    d_v, d_x, d_w, d_b = torch.autograd.grad(actual.sum(), (values, normalized, gate.weight, gate.bias), allow_unused=True)
    torch.testing.assert_close(d_v[0, :, 1], alpha.reshape(-1, 1).expand(2, 2))
    assert not d_v[:, :, [0, 2]].any() and d_x is None
    assert bool(d_w.count_nonzero()) == (rule != 'rec_bias') and d_b.count_nonzero()


def test_read_bias_gradient_is_zero_when_recalled_value_equals_attention():
    attention = torch.arange(6, dtype=torch.float32).reshape(1, 1, 3, 2)
    values = attention.clone()
    values[:, :, 1] = attention[:, :, 2]
    normalized = torch.ones(1, 3, 2)
    gate = torch.nn.Linear(2, 1)
    with torch.no_grad():
        gate.bias.fill_(.4)
    positions, valid = recall_positions(torch.tensor([[1, 2, 1]]), 0, 'rec_bias')
    assert valid[0, 2] and positions[0, 2] == 1

    actual = recall_read(attention, values, normalized, gate, 'rec_bias', positions, valid)
    train.verify_tree(actual, attention)
    bias_grad, = torch.autograd.grad(actual[:, :, 2].sum(), gate.bias)
    train.verify_tree(bias_grad, torch.zeros_like(gate.bias))


@pytest.mark.parametrize('rule', model.RECALL_FFN_GATES)
def test_ffn_slots_controls_and_native_balance(rule):
    base = base_model()
    layer = base.layers[0]
    gate = torch.nn.Linear(base.dim, base.experts)
    x = torch.ones(1, 2, base.dim)
    recalled = torch.zeros_like(x)
    recalled[..., 0] = 3.
    valid = torch.tensor([[False, True]])
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = torch.tensor([.6, .4, .35, -.9])
        gate.weight.zero_()
        gate.bias.copy_(torch.tensor([0., -1., 1., 0.]))
    r = layer.router(x)
    alpha = .5 * gate.bias.tanh() * valid.unsqueeze(-1)
    scores = r if rule == 'rec_input' else r + alpha * layer.router(recalled)
    expected_routes = (r if rule == 'rec_weight' else scores).topk(2).indices
    expected_active = [2, 0] if rule in ('rec_pair', 'rec_wrong') else [0, 1]
    assert expected_routes.tolist() == [[[0, 1], expected_active]]
    with patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch:
        _, aux, loads, routes, weights, counts = sparse.sparse_ffn(layer, x, gate, rule, recall=(recalled, valid))
    dispatch.assert_called_once()
    assert dispatch.call_args.kwargs == {'per_slot': True}
    train.verify_tree(routes, expected_routes)
    torch.testing.assert_close(weights, scores.gather(-1, routes).softmax(-1))
    expected_input = x.unsqueeze(-2) + alpha.gather(-1, routes).unsqueeze(-1) * recalled.unsqueeze(-2)
    torch.testing.assert_close(dispatch.call_args.args[1], expected_input)
    expected_counts = routes.flatten().bincount(minlength=base.experts)
    assert counts == (expected_counts.tolist(),) and sum(counts[0]) == 2 * x.shape[1]
    torch.testing.assert_close(loads, expected_counts.float() / (2 * x.shape[1]))
    torch.testing.assert_close(aux, base.experts * (loads * r.softmax(-1).mean((0, 1))).sum())


@pytest.mark.parametrize('rule', model.RECALL_GATES)
def test_update_causality_and_cached_decode(rule):
    cfg = config(rule)
    active = train.build_model(base_model(), cfg)
    optimizer = torch.optim.AdamW(active.base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(active, cfg['adapter_lr'])
    clocks = [0] * active.base.depth
    row = train.update(active, optimizer, adapters, TOKENS, TOKENS.roll(-1, 1), torch.ones_like(SEEN),
                       1, cfg, clocks)
    assert row['trial_positions'] == 0 and clocks == [1] * active.base.depth
    train.clock(adapters, active.adapters.parameters(), 1)
    for gate in active.adapters:
        assert gate.bias.grad.isfinite().all() and gate.bias.grad.count_nonzero()
        assert gate.weight.grad.isfinite().all()
        assert bool(gate.weight.grad.count_nonzero()) == (rule != 'rec_bias')

    active.eval()
    with (torch.no_grad(), patch.object(sparse, 'recall_positions', wraps=recall_positions) as indices,
          patch.object(sparse, 'sparse_ffn', wraps=sparse.sparse_ffn) as ffn,
          patch.object(sparse, 'recall_read', wraps=recall_read) as read):
        full = sparse.forward(active, TOKENS, trace=True)
        assert indices.call_count == 1 and ffn.call_count == active.base.depth
        read_recall = rule in model.RECALL_READ_GATES
        assert read.call_count == (active.base.depth if read_recall else 0)
        if read_recall:
            assert all(call.args[2:] == (None, None) for call in ffn.call_args_list)
        else:
            recalled, valid = ffn.call_args_list[0].kwargs['recall']
            positions, _ = recall_positions(TOKENS, 0, rule)
            train.verify_tree(valid, SEEN)
            train.verify_tree(recalled, model.prior_gate_features(active.base.tok_emb(TOKENS.gather(-1, positions))))
            assert all(call.kwargs['recall'][0] is recalled for call in ffn.call_args_list)
        current = sparse.forward(active, TOKENS[:, :1], cache=(), trace=True)
        pieces = [current]
        for pos in range(1, TOKENS.shape[1]):
            current = sparse.forward(active, TOKENS[:, pos:pos + 1], cache=current['cache'], trace=True)
            train.verify_tree(current['cache'].tokens, TOKENS[:, :pos + 1])
            pieces.append(current)
        changed = TOKENS.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % active.base.vocab
        future = sparse.forward(active, changed, trace=True)
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        torch.testing.assert_close(torch.cat([piece[key] for piece in pieces], dim=axis), full[key],
                                   atol=2e-6, rtol=2e-5)
        train.verify_tree(future[key].narrow(axis, 0, 4), full[key].narrow(axis, 0, 4))
