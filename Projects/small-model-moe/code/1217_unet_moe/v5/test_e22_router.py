import json

import pytest
import torch
from torch.nn import functional as F

import e1_model as model
import e1_report as report
import e1_train as train
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


def layer_inputs():
    layer = base_model().layers[0]
    generator = torch.Generator().manual_seed(25)
    h = torch.randn(1, 3, layer.dim, generator=generator).requires_grad_()
    attention = torch.randn(1, layer.heads, 3, layer.head_dim, generator=generator).requires_grad_()
    shift = torch.tensor([-.4, .4, -.3, .3]).expand(1, 3, 4).clone().requires_grad_()
    direction = torch.randn(h.shape, generator=generator)
    with torch.no_grad():
        layer.router.weight.mul_(.01)
    return layer, h, attention, shift, direction


def hand_ffn(layer, h, attention):
    read = F.linear(attention.transpose(1, 2).flatten(2), layer.attn.o_proj.weight)
    residual = h + read
    x = layer.norm2(residual)
    values = torch.stack([F.gelu(x @ a) @ b for a, b in zip(layer.expert_w1, layer.expert_w2, strict=True)], dim=-2)
    return residual, F.linear(x, layer.router.weight), values


def test_proxy_changes_only_the_gate_lm_gradient():
    layer, h, attention, shift, direction = layer_inputs()
    plain = model.finish(layer, h, attention, detached=False, router_shift=shift)
    proxy = model.finish(layer, h, attention, detached=False, router_shift=shift, router_rule='ffn_proxy')
    train.verify_tree(proxy, plain)
    residual, native, values = hand_ffn(layer, h, attention)
    scores = native + shift
    picked = scores.topk(2, sorted=False).indices
    weights = torch.zeros_like(scores).scatter(-1, picked, scores.gather(-1, picked).softmax(-1))
    torch.testing.assert_close(proxy[0], residual + (weights[..., None] * values).sum(-2))
    assert torch.equal(proxy[2].ne(0), torch.tensor([False, True, False, True]))

    original_path = (h, attention, layer.norm2.weight, layer.attn.o_proj.weight,
                     layer.router.weight, layer.expert_w1, layer.expert_w2)
    def lm_grad(out):
        return torch.autograd.grad((out[0] * direction).sum(), (*original_path, shift), retain_graph=True)

    original, actual = lm_grad(plain), lm_grad(proxy)
    train.verify_tree(actual[:-1], original[:-1])
    assert all(not grad[[0, 2]].any() for grad in actual[-3:-1])
    assert all(grad[[1, 3]].count_nonzero() for grad in actual[-3:-1])
    assert not original[-1][..., [0, 2]].any()
    dense = (native.detach() + shift).softmax(-1)
    expected, = torch.autograd.grad(((dense[..., None] * values.detach()).sum(-2) * direction).sum(), shift)
    torch.testing.assert_close(actual[-1], expected)
    assert actual[-1][..., [0, 2]].count_nonzero()

    aux_path = (h, attention, layer.router.weight, shift)
    original_aux = torch.autograd.grad(plain[1], aux_path)
    proxy_aux = torch.autograd.grad(proxy[1], aux_path)
    train.verify_tree(proxy_aux, original_aux)
    assert proxy_aux[-1][..., [0, 2]].count_nonzero()


def test_gain_uses_native_choices_and_scales_selected_weights():
    layer, h, attention, shift, direction = layer_inputs()
    native_out = model.finish(layer, h, attention, detached=False)
    out = model.finish(layer, h, attention, detached=False, router_shift=shift, router_rule='ffn_gain')
    train.verify_tree(out[1:], native_out[1:])
    assert torch.autograd.grad(out[1], shift, allow_unused=True, retain_graph=True) == (None,)
    residual, scores, values = hand_ffn(layer, h, attention)
    picked = scores.topk(2, sorted=False).indices
    weights = torch.zeros_like(scores).scatter(-1, picked, scores.gather(-1, picked).softmax(-1))
    expected = residual + (values * (weights * (1. + shift))[..., None]).sum(-2)
    torch.testing.assert_close(out[0], expected)
    grad, = torch.autograd.grad((out[0] * direction).sum(), shift)
    torch.testing.assert_close(grad, weights * (values * direction[..., None, :]).sum(-1))
    assert not grad[weights == 0].any() and grad[weights != 0].count_nonzero()


@pytest.mark.parametrize('site', ('ffn_proxy', 'ffn_gain'))
@pytest.mark.parametrize('signal', (None, 'constant', 'prior_read', 'prior_ffn'))
def test_exact_start_budget_and_causal_factual_forward(site, signal):
    cfg = recipe(site, signal)
    train.validate_config(cfg)
    base = base_model()
    wrapped = train.build_model(base, cfg)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        train.verify_tree(wrapped(X), dict(base(X), route_probs=None))
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(wrapped)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=site)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate='ffn')
    assert train.reuse_gate_settings(cfg)['site'] == site
    with torch.no_grad():
        for gate in wrapped.adapters:
            gate.weight[0, 0] = .25
            gate.bias[0] = .75
        changed = X.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % base.vocab
        torch.testing.assert_close(wrapped(changed)['logits'][:, :4], wrapped(X)['logits'][:, :4], atol=0., rtol=0.)


@pytest.mark.parametrize('site', ('ffn_proxy', 'ffn_gain'))
def test_e22_config_and_report_settings(site, tmp_path):
    cfg = recipe(site, 'prior_ffn')
    for options in (dict(mode='split'), dict(residual_rank=4), dict(gain_side='key'),
                    dict(ffn_context='pair'), dict(mass_rule='free'), dict(gate_signal='invalid')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))
    assert 'reuse_gate' in report.VARIABLE
    arm = dict(root=tmp_path, cfg=cfg)
    settings = dict(reuse_gate=train.reuse_gate_settings(dict(cfg, reuse_gate='ffn')))
    (tmp_path / 'settings.json').write_text(json.dumps(settings), encoding='utf-8')
    with pytest.raises(AssertionError):
        report.trace_audit(arm, {}, None, None)
