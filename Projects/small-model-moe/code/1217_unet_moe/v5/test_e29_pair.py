import json

import pytest
import torch
from torch import nn

import e1_model as model
import e1_report as report
import e1_train as train
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


@pytest.mark.parametrize('site', ('ffn_pair_read', 'ffn_pair_id', 'ffn_pair_input'))
def test_partner_conditions_and_keeps_primary_below_both_alternatives(site):
    native = torch.tensor([[[.2, 0., -.01, -.5], [.2, 0., -.01, -.5]]])
    x = torch.tensor([[[1., 0., 0., 0.], [1., 0., 0., 0.]]])
    values = torch.zeros(1, 2, 4, 4)
    values[0, :, 0, 0] = torch.tensor([1., -1.])
    gate = nn.Linear(4, 4)
    with torch.no_grad():
        gate.weight.zero_()
        gate.weight[:, 0] = torch.tensor([1., 1., -1., 0.])
        gate.bias.copy_(torch.tensor([1., 3., 3., 0.]))
    scores, top = model.pair_routing(native, x, values, gate, site)
    torch.testing.assert_close(scores[..., 0], native[..., 0], atol=0., rtol=0.)
    assert (scores[..., 1:3] > scores[..., :1]).all()
    partner = 2 if site == 'ffn_pair_read' else 1
    assert top.sort(-1).values.tolist() == [[[0, 1], [0, partner]]]


def test_pair_scores_stop_gradient_at_features_and_keep_router_gradient():
    native = torch.tensor([[[.4, .3, .1, -.2]]], requires_grad=True)
    x = torch.ones(1, 1, 4, requires_grad=True)
    values = torch.eye(4).reshape(1, 1, 4, 4).requires_grad_()
    gate = nn.Linear(4, 4)
    with torch.no_grad():
        gate.weight.fill_(.02)
        gate.bias.zero_()
    scores, top = model.pair_routing(native, x, values, gate, 'ffn_pair_read')
    grads = torch.autograd.grad(scores.sum(), (native, x, values, gate.weight, gate.bias),
                                allow_unused=True, retain_graph=True)
    torch.testing.assert_close(grads[0], torch.ones_like(native))
    assert grads[1:3] == (None, None)
    assert not grads[3][0].any() and not grads[4][0].any()
    assert grads[3][1:].count_nonzero() == 3 and grads[4][1:].count_nonzero() == 3

    weights = torch.zeros_like(scores).scatter(-1, top, scores.gather(-1, top).softmax(-1))
    direction = torch.arange(4.)
    loss = (values * weights[..., None] * direction).sum()
    actual, = torch.autograd.grad(loss, values)
    torch.testing.assert_close(actual, weights[..., None] * direction)


@pytest.mark.parametrize('site', model.PAIR_REUSE_GATES)
@pytest.mark.parametrize('tied', (False, True))
def test_exact_zero_start_budget_and_causality(site, tied):
    base = base_model()
    cfg = recipe(site, None)
    train.validate_config(cfg)
    wrapped = train.build_model(base, cfg)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        if tied:
            for layer in base.layers:
                layer.router.weight.zero_()
        train.verify_tree(wrapped(X), dict(base(X), route_probs=None))
        for gate in wrapped.adapters:
            assert gate.weight.dtype == torch.float32 and gate.weight.shape == (4, base.dim)
            gate.weight[1, 0] = .25
            gate.bias[2] = .4
        changed = X.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % base.vocab
        trained_path = wrapped(X)
        train.verify_tree(wrapped.eval()(X), trained_path)
        torch.testing.assert_close(wrapped(changed)['logits'][:, :4], trained_path['logits'][:, :4],
                                   atol=0., rtol=0.)
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(wrapped)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=site)
    assert budget['adapter_total'] == base.depth * 4 * (base.dim + 1)
    logits = wrapped(X)['logits']
    loss = train.masked_ce(logits, X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool))
    loss.backward()
    assert any(gate.weight.grad.count_nonzero() for gate in wrapped.adapters)
    assert all(layer.router.weight.grad.count_nonzero() for layer in base.layers)
    assert all(layer.expert_w2.grad.count_nonzero() for layer in base.layers)


@pytest.mark.parametrize('site', model.PAIR_REUSE_GATES)
def test_pair_settings_audit_and_no_signal_override(site, tmp_path):
    cfg = recipe(site, None)
    with pytest.raises(AssertionError):
        train.validate_config(dict(cfg, gate_signal='prior_ffn'))
    with pytest.raises(AssertionError):
        train.build_model(base_model(), dict(cfg, gate_signal='constant'))
    pair = train.reuse_gate_settings(cfg)
    assert pair['site'] == pair['signal']['signal'] == site
    assert pair['adapter_lr'] == cfg['adapter_lr'] and 'dense' in pair['definition']
    arm = dict(root=tmp_path, cfg=cfg)
    settings = dict(reuse_gate=dict(pair, signal=train.reuse_gate_settings(recipe('ffn', None))['signal']))
    (tmp_path / 'settings.json').write_text(json.dumps(settings), encoding='utf-8')
    with pytest.raises(AssertionError):
        report.trace_audit(arm, {}, None, None)
