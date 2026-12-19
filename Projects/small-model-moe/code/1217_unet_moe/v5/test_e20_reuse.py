from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
from test_e1_model import X, base_model, one_thread
from test_e5_objective import config


def recipe(site, signal):
    cfg = dict(config(), mode='continuous', reuse_gate=site)
    if signal is not None:
        cfg['gate_signal'] = signal
    return cfg


@pytest.mark.parametrize('site', ('query', 'key', 'ffn'))
@pytest.mark.parametrize('signal', (None, 'constant', 'prior_read', 'prior_ffn'))
def test_exact_initial_logits_loads_and_budget(site, signal):
    cfg = recipe(site, signal)
    train.validate_config(cfg)
    base = base_model()
    model = train.build_model(base, cfg)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        expected = dict(base(X), route_probs=None)
        train.verify_tree(model(X, trace_choices=True), expected)
    width = base.experts if site == 'ffn' else base.heads
    assert all(gate.weight.shape == (width, base.dim) for gate in model.adapters)
    assert all(not param.any() for gate in model.adapters for param in gate.parameters())
    arch = {name: getattr(base, name) for name in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    counts = train.parameter_budget(model)
    assert counts == report.parameter_counts(arch, 'continuous', reuse_gate=site)
    assert counts['adapter_total'] == base.depth * (base.dim + 1) * width


@pytest.mark.parametrize('site', ('query', 'key', 'ffn'))
def test_constant_gate_changes_only_requested_site_and_learns_bias(site):
    model = train.build_model(base_model(), recipe(site, 'constant'))
    gate = model.adapters[0]
    with torch.no_grad():
        gate.bias.copy_(torch.linspace(-1., 1., gate.out_features))
        gate.weight.fill_(3.)
    shift = .5 * gate.bias.detach().tanh()
    sdpa, topk = F.scaled_dot_product_attention, torch.Tensor.topk

    def observe(call):
        reads, routed = [], []

        def read(q, k, v, **kw):
            reads.append((q.detach(), k.detach(), v.detach()))
            assert kw['is_causal']
            return sdpa(q, k, v, **kw)

        def choose(scores, *args, **kw):
            routed.append(scores.detach())
            return topk(scores, *args, **kw)

        with (patch.object(F, 'scaled_dot_product_attention', side_effect=read),
              patch.object(torch.Tensor, 'topk', choose)):
            out = call(X)
        assert len(reads) == len(routed) == model.base.depth
        return out, reads[0], routed[0]

    # Compare both paths through the same factual layer implementation.
    plain = train.build_model(model.base, dict(config(), mode='continuous'))
    _, native, scores = observe(plain)
    out, actual, routed = observe(model)
    for name, value, original in zip(('query', 'key', 'value'), actual, native, strict=True):
        expected = original * (1. + shift.view(1, -1, 1, 1)) if name == site else original
        torch.testing.assert_close(value, expected, rtol=0., atol=0.)
    if site == 'ffn':
        expected_scores = scores + shift
        torch.testing.assert_close(routed, expected_scores, rtol=0., atol=0.)
        selected = F.one_hot(expected_scores.topk(2, sorted=False).indices, model.base.experts)
        loads = selected.float().mean((0, 1, 2))
        torch.testing.assert_close(out['loads'][0], loads)

    cfg = recipe(site, 'constant')
    base_optimizer = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'])
    optimizer = train.adapter_optimizer(model, cfg['adapter_lr'])
    clocks = [0] * model.base.depth
    train.update(model, base_optimizer, optimizer, X, X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool),
                 1, cfg, clocks)
    assert clocks == [1] * model.base.depth
    assert gate.bias.grad.count_nonzero() and not gate.weight.grad.any()
    assert not torch.equal(gate.bias.detach().tanh() * .5, shift)
    assert model.base.layers[0].router.weight.grad.count_nonzero()


@pytest.mark.parametrize('signal', ('prior_read', 'prior_ffn'))
def test_prior_signal_preserves_prefix_for_nonzero_gates(signal):
    model = train.build_model(base_model(), recipe('key', signal)).eval()
    with torch.no_grad():
        for gate in model.adapters:
            gate.weight[0].fill_(.125)
        changed = X.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % model.base.vocab
        expected = model(X)['logits']
        torch.testing.assert_close(model(changed)['logits'][:, :4], expected[:, :4], rtol=0., atol=0.)
        assert not torch.equal(expected, model.base(X)['logits'])


def test_reuse_configuration_allows_only_independent_controls():
    cfg = recipe('key', 'prior_read')
    train.validate_config(dict(cfg, row_source='output', row_scope='tail', row_scale=2., qk_scale=.5,
                               v_scale=2., mix_credit='first_tail', mix_extra=.5, review_credit='within_common'))
    assert {'reuse_gate', 'gate_signal'} <= report.VARIABLE
    for invalid in (dict(reuse_gate='value'), dict(mode='split'), dict(residual_rank=4), dict(gain_side='key'),
                    dict(ffn_context='pair'), dict(mass_rule='free'), dict(gate_signal=None),
                    dict(exclude_query='major'), dict(task_method='aligned', task_coefficient=.5)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
