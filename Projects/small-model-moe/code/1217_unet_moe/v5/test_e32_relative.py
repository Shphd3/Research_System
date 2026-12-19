import json

import pytest
import torch
from torch import nn

import e1_model as model
import e1_report as report
import e1_train as train
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


@pytest.mark.parametrize('rule', model.RELATIVE_REUSE_GATES)
def test_nonprimary_mass_and_uniform_shift(rule):
    native = torch.tensor([[[.5, .12, .10, -.2]]])
    x = torch.ones(1, 1, 4)
    values = torch.eye(4).reshape(1, 1, 4, 4)
    gate = nn.Linear(4, 4)
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.copy_(torch.tensor([-.4, -.2, 1.2, 0.]))
        scores, top = model.pair_routing(native, x, values, gate, rule)
        native_top, primary = model.primary_expert(native)
        from_primary = model.route_from_primary(native, native_top, primary, x, values[..., 0, :], gate, rule)
        train.verify_tree(from_primary, (scores, top))
        train.verify_tree(scores[..., :1], native[..., :1])
        torch.testing.assert_close(scores[..., 1:].exp().sum(-1), native[..., 1:].exp().sum(-1))
        if rule in model.RELATIVE_WEIGHT_REUSE_GATES:
            train.verify_tree(top, native_top)
        else:
            assert top.sort(-1).values.tolist() == [[[0, 2]]]
        gate.bias.fill_(.7)
        scores, top = model.pair_routing(native, x, values, gate, rule)
        torch.testing.assert_close(scores, native, atol=2e-7, rtol=0.)
        train.verify_tree(top, native_top)


@pytest.mark.parametrize('rule', model.RELATIVE_REUSE_GATES)
def test_mixture_gradient_matches_normalized_shift_and_detached_reference(rule):
    native = torch.tensor([[[.5, .12, .10, -.2]]], requires_grad=True)
    x = torch.ones(1, 1, 4, requires_grad=True)
    values = torch.eye(4).reshape(1, 1, 4, 4).requires_grad_()
    gate = nn.Linear(4, 4)
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.copy_(torch.tensor([-.4, -.2, 1.2, 0.]))
    scores, top = model.pair_routing(native, x, values, gate, rule)
    partner = top[top.ne(0)].item()
    weight = (scores.gather(-1, top).softmax(-1) * top.eq(partner)).sum()
    d_native, d_x, d_values, d_gate, d_bias = torch.autograd.grad(
        weight, (native, x, values, gate.weight, gate.bias), allow_unused=True)
    assert d_x is None and d_values is None
    fixed = native + (scores - native).detach()
    fixed_weight = (fixed.gather(-1, top).softmax(-1) * top.eq(partner)).sum()
    expected_native, = torch.autograd.grad(fixed_weight, native)
    train.verify_tree(d_native, expected_native)
    tanh = gate.bias.detach().tanh()
    probabilities = (native.detach()[0, 0, 1:] + .5 * tanh[1:]).softmax(-1)
    indicator = torch.arange(1, 4).eq(partner).to(probabilities.dtype)
    expected_shift_grad = d_native[0, 0, partner] * (indicator - probabilities)
    torch.testing.assert_close(d_bias[1:], expected_shift_grad * (.5 * (1. - tanh[1:].square())))
    if rule.endswith('_id'):
        features = torch.tensor([2., 0., 0., 0.])
    else:
        raw = values.detach()[0, 0, 0] if rule.endswith('_read') else x.detach()[0, 0]
        features = raw * (raw.square().mean() + 1e-6).rsqrt()
    torch.testing.assert_close(d_gate, d_bias[:, None] * features[None, :])
    assert d_bias[0] == 0 and d_bias[3] != 0 and d_native[..., 3].eq(0).all()


@pytest.mark.parametrize('rule', model.RELATIVE_REUSE_GATES)
def test_zero_start_matches_native_and_nonzero_gate_is_causal(rule):
    cfg = recipe(rule, None)
    train.validate_config(cfg)
    base = base_model()
    wrapped = train.build_model(base, cfg)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        train.verify_tree(wrapped(X), dict(base(X), route_probs=None))
        for layer in base.layers:
            layer.router.weight.zero_()
        train.verify_tree(wrapped(X), dict(base(X), route_probs=None))
        for gate in wrapped.adapters:
            gate.bias.copy_(torch.tensor([.1, -.4, .3, .7]))
        changed = X.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % base.vocab
        train.verify_tree(wrapped(changed)['logits'][:, :4], wrapped(X)['logits'][:, :4])


def test_relative_settings_are_distinct_and_audited(tmp_path):
    assert model.PAIR_REUSE_GATES == ('ffn_pair_read', 'ffn_pair_input', 'ffn_pair_id')
    assert model.WEIGHT_REUSE_GATES == ('ffn_weight_read', 'ffn_weight_input', 'ffn_weight_id')
    for old, relative in zip((*model.PAIR_REUSE_GATES, *model.WEIGHT_REUSE_GATES),
                             model.RELATIVE_REUSE_GATES, strict=True):
        cfg = recipe(relative, None)
        old_settings = train.reuse_gate_settings(recipe(old, None))
        settings = train.reuse_gate_settings(cfg)
        assert settings['signal']['definition'] == old_settings['signal']['definition']
        assert 'logsumexp' in settings['definition'] and 'logsumexp' not in old_settings['definition']
        (tmp_path / 'settings.json').write_text(json.dumps(dict(reuse_gate=old_settings)), encoding='utf-8')
        with pytest.raises(AssertionError):
            report.trace_audit(dict(root=tmp_path, cfg=cfg), {}, None, None)
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, gate_signal='constant'))
