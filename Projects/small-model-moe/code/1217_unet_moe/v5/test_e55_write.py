import math

import pytest
import torch

from e1_model import E1, SOFT_WRITE_GATES
import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e53_match import soft_match, soft_read
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


RULES = ('soft_detach', *SOFT_WRITE_GATES)


@pytest.mark.parametrize('training', (False, True))
def test_nonzero_read_and_analytic_gradients(training):
    embeddings = torch.tensor([[[1., 0.], [0., 1.], [.8, .6], [.6, .8]]], requires_grad=True)
    attention = (torch.arange(8, dtype=torch.float32).reshape(1, 2, 4, 1) / 9).requires_grad_()
    values = (attention.detach() * 1.7 + .37).requires_grad_()
    normalized = torch.tensor([[[1., 2.], [2., -1.], [-1., .5], [.5, 1.]]], requires_grad=True)
    gate = torch.nn.Linear(3, 2)
    upstream = (torch.arange(1, 9, dtype=torch.float32) / 7).reshape_as(attention)
    with torch.no_grad():
        gate.weight.copy_(torch.tensor([[.3, -.1, .4], [.2, .1, -.5]]))
        gate.bias.copy_(torch.tensor([.4, -.2]))
    match = soft_match(embeddings, 0, 'soft_detach')
    p, mass, cue = match
    baseline = soft_read(attention, values, normalized, gate, 'soft_detach', match, training=training)
    strength = .5 if training else .25
    with torch.no_grad():
        features = normalized * (normalized.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        features = torch.cat((features, cue.unsqueeze(-1) * math.sqrt(2)), dim=-1)
        tanh = gate(features).tanh().transpose(1, 2)
        alpha = strength * tanh
        recalled = torch.zeros_like(attention)
        bank_grad = torch.zeros_like(values)
        weighted = alpha.unsqueeze(-1) * upstream
        for t in range(4):
            for j in range(t):
                recalled[:, :, t] += p[:, t, j, None, None] * values[:, :, j + 1]
                bank_grad[:, :, j + 1] += p[:, t, j, None, None] * weighted[:, :, t]
        mass = mass[:, None, :, None]
        correction = recalled - mass * attention
        dz = strength * (1. - tanh.square()) * (correction * upstream).sum(-1)
        weight_grad = torch.einsum('bht,btd->hd', dz, features)
        bias_grad = dz.sum((0, 2))
        assert bank_grad.count_nonzero() and (mass * weighted).count_nonzero()
        assert weight_grad.count_nonzero() and bias_grad.count_nonzero()
    for rule in RULES:
        actual_match = soft_match(embeddings, 0, rule)
        train.verify_tree(actual_match, match)
        assert not any(item.requires_grad for item in actual_match)
        output = soft_read(attention, values, normalized, gate, rule, actual_match, training=training)
        torch.testing.assert_close(output, baseline, atol=0, rtol=0)
        torch.testing.assert_close(output, attention + alpha.unsqueeze(-1) * correction)
        da, dv, dw, db, dx, dz_input = torch.autograd.grad(
            output, (attention, values, gate.weight, gate.bias, normalized, embeddings),
            grad_outputs=upstream, allow_unused=True)
        expected_da = upstream if rule in ('soft_no_scale', 'soft_forward') else upstream - mass * weighted
        torch.testing.assert_close(da, expected_da)
        if rule in ('soft_no_bank', 'soft_forward'):
            assert dv is None
        else:
            torch.testing.assert_close(dv, bank_grad)
        torch.testing.assert_close(dw, weight_grad)
        torch.testing.assert_close(db, bias_grad)
        assert dx is None and dz_input is None


@pytest.mark.parametrize('rule', SOFT_WRITE_GATES)
@torch.no_grad()
def test_config_budget_forward_and_cached_decode(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    train.validate_config(cfg)
    for invalid in (dict(mode='standard'), dict(ffn_execution=None), dict(gate_signal=None), dict(ffn_write='native')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    reference_cfg = dict(cfg, reuse_gate='soft_detach')
    base = base_model()
    reference = train.build_model(base, reference_cfg)
    active = train.build_model(base, cfg)
    native = E1(base, 'standard', ffn_execution='selected').eval()
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(active)
    assert budget == train.parameter_budget(reference) == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert train.selected_ffn_budget(cfg) == train.selected_ffn_budget(reference_cfg)
    assert train.ffn_execution_settings(cfg) == train.ffn_execution_settings(reference_cfg)
    settings = train.reuse_gate_settings(cfg)
    assert settings['detach_match'] and settings['forward_reference'] == 'soft_detach'
    assert settings['detach_value_bank'] == (rule in ('soft_no_bank', 'soft_forward'))
    assert settings['detach_attention_in_correction'] == (rule in ('soft_no_scale', 'soft_forward'))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        train.verify_tree(active.eval()(X), native(X))
    for gate in reference.adapters:
        gate.weight.fill_(.02)
        gate.weight[:, -1].fill_(.31)
        gate.bias.fill_(.4)
    active.load_state_dict(reference.state_dict(), strict=True)
    for training in (True, False):
        active.train(training)
        reference.train(training)
        for bf16 in (False, True):
            with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
                actual = sparse.forward(active, X, trace=True)
                expected = sparse.forward(reference, X, trace=True)
            train.verify_tree(actual, expected)
    assert actual['dispatch_counts'].sum(-1).eq(2 * X.numel()).all()
    full = active(X)['logits']
    changed = X.clone()
    changed[:, 3:] = (changed[:, 3:] + 3) % base.vocab
    torch.testing.assert_close(active(changed)['logits'][:, :3], full[:, :3], atol=2e-6, rtol=2e-5)
    a = sparse.forward(active, X[:, :2], cache=())
    b = sparse.forward(reference, X[:, :2], cache=())
    train.verify_tree(a, b)
    logits = [a['logits']]
    for t in range(2, X.shape[1]):
        a = sparse.forward(active, X[:, t:t + 1], cache=a['cache'])
        b = sparse.forward(reference, X[:, t:t + 1], cache=b['cache'])
        train.verify_tree(a, b)
        logits.append(a['logits'])
    torch.testing.assert_close(torch.cat(logits, dim=1), full, atol=2e-6, rtol=2e-5)
