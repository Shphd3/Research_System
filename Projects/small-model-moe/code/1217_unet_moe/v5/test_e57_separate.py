import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e1_model import E1, SEPARATE_GATES
from e53_match import soft_match, soft_read
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


SINGLE = ('sep_add', 'sep_scale')
CONF = ('sep_conf', 'sep_conf_full')


@pytest.mark.parametrize('rule', SEPARATE_GATES)
@pytest.mark.parametrize('training', (False, True))
def test_read_equation_and_backward(rule, training):
    embeddings = torch.tensor([[[1., 0.], [0., 1.], [.8, .6], [.6, .8]]], requires_grad=True)
    normalized = torch.tensor([[[1., 2.], [2., -1.], [-1., .5], [.5, 1.]]], requires_grad=True)
    a = torch.linspace(-.6, .9, 16).reshape(1, 2, 4, 2).requires_grad_()
    v = torch.linspace(.9, -.4, 16).reshape_as(a).requires_grad_()
    width = 2 if rule in SINGLE else 4
    gate = torch.nn.Linear(3, width)
    with torch.no_grad():
        gate.weight.copy_(torch.linspace(-.35, .2, width * 3).reshape_as(gate.weight))
        gate.bias.copy_(torch.linspace(.31, -.42, width))
    if rule in CONF:
        gate.relation = torch.nn.Parameter(torch.tensor([.21, -.33, .17, .41]))
    match = soft_match(embeddings, 0, rule)
    train.verify_tree(match, soft_match(embeddings, 0, 'soft_detach'))
    assert not any(value.requires_grad for value in match)
    p, m, cue = match
    cue = cue.requires_grad_()
    with patch.object(torch, 'bmm', wraps=torch.bmm) as products, torch.autocast('cpu', dtype=torch.bfloat16):
        actual = soft_read(a, v, normalized, gate, rule, (p, m, cue), training=training)
    assert products.call_count == (0 if rule == 'sep_scale' else 1)
    if products.called:
        assert all(arg.dtype == torch.float32 for arg in products.call_args.args)
    assert actual.dtype == a.dtype
    strength = .5 if training or rule == 'sep_conf_full' else .25
    rows = []
    for t in range(a.shape[2]):
        read = a[0, :, t]
        recalled = (v[0, :, 1:t + 1] * p[0, t, :t][None, :, None]).sum(1)
        x = normalized[0, t].detach()
        feature = torch.cat((x / (x.square().mean() + 1e-6).sqrt(), cue[0, t:t + 1].detach() * math.sqrt(2)))
        logits = gate(feature)
        if rule in CONF:
            r = F.cosine_similarity(read.detach(), recalled.detach(), dim=-1, eps=1e-6) * math.sqrt(2)
            logits = logits + gate.relation * r.repeat(2)
        weights = (strength * logits.tanh()).unsqueeze(-1)
        if rule == 'sep_add':
            correction = weights * recalled
        elif rule == 'sep_scale':
            correction = -weights * m[0, t] * read
        elif rule == 'sep_tied':
            correction = (weights[:2] + weights[2:]) / 2 * (recalled - m[0, t] * read)
        else:
            correction = weights[:2] * recalled - weights[2:] * m[0, t] * read
        rows.append(read + correction)
    expected = torch.stack(rows, dim=1).unsqueeze(0)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)
    torch.testing.assert_close(actual[:, :, 0], a[:, :, 0], atol=0, rtol=0)
    upstream = torch.linspace(.2, 1.1, a.numel()).reshape_as(a)
    parameters = (a, v, normalized, cue, embeddings, *gate.parameters())
    got = torch.autograd.grad(actual, parameters, upstream, allow_unused=True)
    want = torch.autograd.grad(expected, parameters, upstream, allow_unused=True)
    assert got[2:5] == (None, None, None)
    for left, right in zip(got, want, strict=True):
        if right is None:
            assert left is None
        else:
            torch.testing.assert_close(left, right, atol=3e-7, rtol=3e-6)
    assert all(grad.count_nonzero() for grad in got[5:])
    if rule == 'sep_scale':
        assert got[1] is None
    else:
        assert got[1][:, :, 1:].count_nonzero() and not got[1][:, :, :1].any()
    if rule == 'sep_add':
        torch.testing.assert_close(got[0], upstream, atol=0, rtol=0)


@pytest.mark.parametrize('rule', SEPARATE_GATES)
@torch.no_grad()
def test_zero_start_budget_and_config(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    if rule == 'sep_conf_full':
        with pytest.raises(AssertionError, match='evaluation override'):
            train.validate_config(cfg)
        return
    train.validate_config(cfg)
    for invalid in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None),
                    dict(gate_signal=None), dict(ffn_write='native'), dict(path_grad='ste')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    base = base_model()
    active = train.build_model(base, cfg).eval()
    native = E1(base, 'standard', ffn_execution='selected').eval()
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(active)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    width = base.heads * (1 if rule in SINGLE else 2)
    expected = base.depth * width * (base.dim + 2 + (rule in CONF))
    assert budget['adapter_total'] == expected
    assert budget['nominal_selected_public'] - train.parameter_budget(native)['nominal_selected_public'] == expected
    adapters = train.adapter_optimizer(active, cfg['adapter_lr'])
    for gate, group in zip(active.adapters, adapters.param_groups, strict=True):
        assert gate.weight.shape == (width, base.dim + 1)
        assert all(p.dtype == torch.float32 and not p.any() for p in group['params'])
        assert set(group['params']) == set(gate.parameters())
        if rule in CONF:
            assert gate.relation.shape == (width,)
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            train.verify_tree(sparse.forward(active, X, trace=True), sparse.forward(native, X, trace=True))


@pytest.mark.parametrize('rule', SEPARATE_GATES)
@torch.no_grad()
def test_causal_prefix_and_incremental_decode(rule):
    source_rule = 'sep_conf' if rule == 'sep_conf_full' else rule
    model = E1(base_model(), 'continuous', reuse_gate=source_rule, ffn_execution='selected').eval()
    for gate in model.adapters:
        gate.weight.copy_(torch.linspace(-.04, .05, gate.weight.numel()).reshape_as(gate.weight))
        gate.bias.copy_(torch.linspace(-.3, .4, gate.out_features))
        if source_rule in CONF:
            gate.relation.copy_(torch.linspace(-.2, .2, gate.out_features))
    clone = E1(base_model(), 'continuous', reuse_gate=source_rule, ffn_execution='selected').eval()
    clone.load_state_dict(model.state_dict(), strict=True)
    train.verify_tree(model(X), clone(X))
    model.reuse_gate = rule
    with (patch.object(sparse, 'soft_match', wraps=soft_match) as matching,
          patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa):
        full = sparse.forward(model, X, trace=True)
    matching.assert_called_once()
    assert sdpa.call_count == model.base.depth
    counts = full['dispatch_counts']
    assert counts.shape == (model.base.depth, 1, model.base.experts)
    assert counts.sum(-1).eq(2 * X.numel()).all()
    changed = X.clone()
    changed[:, 3:] = (changed[:, 3:] + 3) % model.base.vocab
    other = sparse.forward(model, changed, trace=True)
    pieces = [sparse.forward(model, X[:, :2], cache=(), trace=True)]
    for t in range(2, X.shape[1]):
        pieces.append(sparse.forward(model, X[:, t:t + 1], cache=pieces[-1]['cache'], trace=True))
        cache = pieces[-1]['cache']
        train.verify_tree(cache.tokens, X[:, :t + 1])
        assert len(cache.layers) == model.base.depth
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        torch.testing.assert_close(other[key].narrow(axis, 0, 3), full[key].narrow(axis, 0, 3), atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(torch.cat([piece[key] for piece in pieces], dim=axis), full[key], atol=2e-6, rtol=2e-5)
    if rule == 'sep_conf_full':
        assert not torch.equal(full['logits'], clone(X)['logits'])
        train.verify_tree(model.train()(X), clone.train()(X))
