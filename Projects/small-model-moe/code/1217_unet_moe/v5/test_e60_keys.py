import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e1_model import E1, KEY_STEER_GATES, SOFT_MATCH_GATES
from e53_match import soft_match
from e60_keys import steer_query
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


@pytest.mark.parametrize('rule', KEY_STEER_GATES)
@pytest.mark.parametrize('training', (False, True))
def test_query_formula_and_gradient_paths(rule, training):
    key = torch.tensor([[[[.1, -.05], [1., 2.], [.3, -.7]],
                         [[-.05, .1], [-2., 1.], [1.4, .6]]]], requires_grad=True)
    query = (key.detach().flip(-1) + .12).requires_grad_()
    value = key.detach().square().flip(-2)
    normalized = torch.tensor([[[1., -2.], [.3, 1.], [1., .8]]], requires_grad=True)
    p = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [.4, .2, 0.]]])
    cue = torch.tensor([[0., 0., .2]])
    match = p, p.sum(-1), cue
    gate = torch.nn.Linear(3, 2)
    with torch.no_grad():
        gate.weight.copy_(torch.tensor([[.12, .13, .4], [.16, -.1, -.3]]))
        gate.bias.copy_(torch.tensor([.35, -.3]))
    strength = 1. if training else .5
    offset = int(rule != 'pull_prev')
    rows = []
    for t in range(query.shape[-2]):
        x = normalized[:, t].detach()
        features = torch.cat((x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt(),
                              math.sqrt(x.shape[-1]) * cue[:, t:t + 1]), dim=-1)
        if rule == 'pull_const':
            features = torch.zeros_like(features)
        eta = strength * gate(features).tanh().unsqueeze(-1)
        selected = key[:, :, offset:t + offset].detach()
        norm_sq = selected.square().sum(-1, keepdim=True).clamp_min(2 / 64.)
        direction = (selected / norm_sq * p[:, None, t, :t, None]).sum(-2)
        rows.append(query[:, :, t] + eta * math.log(t + 1) * math.sqrt(2) * direction)
    expected = torch.stack(rows, dim=-2)
    with (patch.object(torch, 'bmm', wraps=torch.bmm) as products,
          torch.autocast('cpu', dtype=torch.bfloat16)):
        steered = steer_query(query, key, normalized, gate, rule, match, training=training)
    products.assert_called_once()
    assert all(tensor.dtype == torch.float32 for tensor in products.call_args.args)
    assert steered.shape == query.shape and steered.dtype == query.dtype
    torch.testing.assert_close(steered, expected, atol=3e-7, rtol=2e-6)
    torch.testing.assert_close(steered[:, :, :1], query[:, :, :1], atol=0, rtol=0)
    if offset:
        score_change = ((steered - query)[:, :, 1] * key[:, :, 1]).sum(-1) / math.sqrt(2)
        torch.testing.assert_close(score_change, strength * math.log(2) * gate.bias.tanh()
                                   + (expected - query)[:, :, 1].sum(-1) * 0 if rule == 'pull_const' else
                                   strength * math.log(2) * gate(torch.cat((normalized[:, 1].detach() /
                                       (normalized[:, 1].detach().square().mean(-1, keepdim=True) + 1e-6).sqrt(),
                                       cue[:, 1:2]), dim=-1)).tanh())
    cached_match = p[:, 2:3], match[1][:, 2:3], cue[:, 2:3]
    cached = steer_query(query[:, :, 2:3], key, normalized[:, 2:3], gate, rule, cached_match, training=training)
    torch.testing.assert_close(cached, steered[:, :, 2:3])
    rounded = steer_query(query.detach().bfloat16(), key.detach().bfloat16(), normalized, gate, rule, match,
                          training=training)
    assert rounded.dtype == torch.bfloat16

    output = F.scaled_dot_product_attention(steered, key, value, is_causal=True)
    native = F.scaled_dot_product_attention(steered.detach(), key, value, is_causal=True)
    direct, = torch.autograd.grad(native.square().sum(), key)
    upstream, = torch.autograd.grad(output.square().sum(), steered, retain_graph=True)
    extra, = torch.autograd.grad(steered, key, upstream, allow_unused=True, retain_graph=True)
    total, weight_grad, bias_grad, norm_grad = torch.autograd.grad(
        output.square().sum(), (key, gate.weight, gate.bias, normalized), allow_unused=True)
    assert direct.count_nonzero() and bias_grad.count_nonzero() and norm_grad is None
    assert bool(weight_grad.count_nonzero()) == (rule != 'pull_const')
    if rule == 'pull_live':
        assert extra.count_nonzero() and not extra[:, :, :1].any()
        torch.testing.assert_close(total, direct + extra)
    else:
        assert extra is None
        torch.testing.assert_close(total, direct, atol=0, rtol=0)


@pytest.mark.parametrize('rule', KEY_STEER_GATES)
@torch.no_grad()
def test_zero_start_config_budget_and_reload(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    train.validate_config(cfg)
    assert rule in SOFT_MATCH_GATES
    for invalid in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None),
                    dict(gate_signal='prior_read'), dict(ffn_write='native'), dict(path_grad='ste'),
                    dict(gain_side='value')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    base = base_model()
    model = train.build_model(base, cfg).eval()
    native = E1(base, 'standard', ffn_execution='selected').eval()
    arch = {name: getattr(base, name) for name in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(model)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert budget['adapter_total'] == base.depth * base.heads * (base.dim + 2)
    assert len(train.ffn_execution_settings(cfg)['dispatch']) == 1
    settings = train.reuse_gate_settings(cfg)
    assert settings['match_rule'] == 'soft_detach' and settings['detach_match']
    assert settings['detach_key_direction'] == (rule != 'pull_live')
    assert settings['key_offset'] == int(rule != 'pull_prev')
    assert (settings['train_strength'], settings['eval_strength']) == (1., .5)
    assert 'weighted rotated-key product' in train.selected_ffn_budget(cfg)
    assert all(not param.any() for param in model.adapters.parameters())
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            train.verify_tree(sparse.forward(model, X, trace=True), sparse.forward(native, X, trace=True))
    for gate in model.adapters:
        gate.bias.fill_(.2)
    clone = train.build_model(base_model(), cfg).eval()
    clone.load_state_dict(model.state_dict(), strict=True)
    train.verify_tree(model(X), clone(X))


@pytest.mark.parametrize('rule', KEY_STEER_GATES)
@torch.no_grad()
def test_single_read_causal_prefix_and_original_cache(rule):
    model = E1(base_model(), 'continuous', reuse_gate=rule, ffn_execution='selected').eval()
    for gate in model.adapters:
        gate.weight.fill_(.025)
        gate.weight[:, -1].fill_(.2)
        gate.bias.copy_(torch.tensor([.3, -.25]))
    with (patch.object(sparse, 'soft_match', wraps=soft_match) as matching,
          patch.object(sparse, 'steer_query', wraps=steer_query) as steering,
          patch.object(sparse, 'soft_read') as soft_read,
          patch.object(sparse, 'recall_read') as recall_read,
          patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa,
          patch.object(torch, 'bmm', wraps=torch.bmm) as products):
        full = sparse.forward(model, X, cache=(), trace=True)
    matching.assert_called_once()
    assert matching.call_args.args[1:] == (0, 'soft_detach')
    assert steering.call_count == sdpa.call_count == model.base.depth
    assert products.call_count == 1 + model.base.depth
    soft_read.assert_not_called()
    recall_read.assert_not_called()
    shared = steering.call_args_list[0].args[-1]
    assert not any(item.requires_grad for item in shared)
    for (key, value), call, steer in zip(full['cache'].layers, sdpa.call_args_list,
                                        steering.call_args_list, strict=True):
        assert call.kwargs['is_causal']
        assert call.args[1] is key and call.args[2] is value and steer.args[1] is key
        assert steer.args[-1] is shared
    counts = full['dispatch_counts']
    assert counts.shape == (model.base.depth, 1, model.base.experts)
    assert counts.sum(-1).eq(2 * X.numel()).all()
    changed = X.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % model.base.vocab
    other = sparse.forward(model, changed, trace=True)
    pieces = [sparse.forward(model, X[:, :2], cache=(), trace=True)]
    for t in range(2, X.shape[1]):
        pieces.append(sparse.forward(model, X[:, t:t + 1], cache=pieces[-1]['cache'], trace=True))
        train.verify_tree(pieces[-1]['cache'].tokens, X[:, :t + 1])
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        torch.testing.assert_close(other[key].narrow(axis, 0, 3), full[key].narrow(axis, 0, 3), atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(torch.cat([part[key] for part in pieces], dim=axis), full[key], atol=2e-6, rtol=2e-5)
