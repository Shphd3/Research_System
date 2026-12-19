from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e1_model import ACTIVE_GATES, E1
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


HIDDEN_RULES = ('act_pair', 'act_fixed', 'act_bias')
FIXED_RULES = ('act_fixed', 'act_input_fixed')


@pytest.mark.parametrize('rule', ACTIVE_GATES)
@pytest.mark.parametrize('tied', (False, True))
@torch.no_grad()
def test_zero_start_and_budget(rule, tied):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    train.validate_config(cfg)
    base = base_model()
    if tied:
        for layer in base.layers:
            layer.router.weight.zero_()
    rng = torch.random.get_rng_state()
    model = train.build_model(base, cfg).eval()
    native = E1(base, 'standard', ffn_execution='selected').eval()
    assert torch.equal(rng, torch.random.get_rng_state())
    width = 20 if rule in HIDDEN_RULES else 16
    for gate in model.adapters:
        assert isinstance(gate, torch.nn.Linear) and gate.weight.shape == (16, width)
        assert all(p.dtype == torch.float32 and not p.any() for p in gate.parameters())
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(model)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert budget['adapter_total'] == base.depth * 16 * (width + 1)
    native_budget = train.parameter_budget(native)
    for kind in ('private', 'public'):
        key = f'nominal_selected_{kind}'
        assert budget[key] - native_budget[key] == base.depth * 4 * (width + 1)
    assert len(train.ffn_execution_settings(cfg)['dispatch']) == 2
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            expected = sparse.forward(native, X, trace=True)
            actual = sparse.forward(model, X, trace=True)
        for key in ('routes', 'loads'):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        for key in ('weights', 'aux'):
            torch.testing.assert_close(actual[key], expected[key], atol=0 if bf16 else 5e-7, rtol=0)
        torch.testing.assert_close(actual['logits'], expected['logits'], atol=2e-3 if bf16 else 2e-6,
                                   rtol=2e-3 if bf16 else 2e-5)
        counts = actual['dispatch_counts']
        assert counts.shape == (base.depth, 2, 4) and counts.sum(-1).eq(X.numel()).all()
        torch.testing.assert_close(counts.sum(1), expected['dispatch_counts'].squeeze(1))


@pytest.mark.parametrize('rule', ACTIVE_GATES)
def test_nonzero_grouped_scores_mixture_and_detached_feature_gradients(rule):
    model = E1(base_model(), 'continuous', reuse_gate=rule, ffn_execution='selected')
    layer, gate = model.base.layers[0], model.adapters[0]
    x = torch.linspace(.8, 1.2, 3 * layer.dim).view(1, 3, layer.dim)
    x[:, 1].neg_()
    x.requires_grad_()
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = torch.tensor([.6, .4, .35, -.9])
        gate.weight.copy_(torch.linspace(-.003, .003, gate.weight.numel()).view_as(gate.weight))
        gate.bias.view(4, 4).copy_(torch.tensor([[-2., -.10, .45, -.03], [1., 1., 1., 1.],
                                                 [1., 1., 1., 1.], [-.03, .45, -.10, -2.]]))
    fixed = rule in FIXED_RULES
    primary = (0, 3, 0)
    partners = (1, 2, 1) if fixed else (2, 1, 2)
    native = F.linear(x, layer.router.weight)
    w, bias = gate.weight.view(4, 4, -1), gate.bias.view(4, 4)
    outputs, selected_weights = [], []
    for t, (i, j) in enumerate(zip(primary, partners, strict=True)):
        token = x[0, t]
        f = F.gelu(token @ layer.expert_w1[i])
        first = f @ layer.expert_w2[i]
        second = F.gelu(token @ layer.expert_w1[j]) @ layer.expert_w2[j]
        signals = {'act_input': token, 'act_input_fixed': token, 'act_output': first,
                   'act_pair': f, 'act_fixed': f, 'act_bias': torch.zeros_like(f)}
        signal = signals[rule].detach()
        u = signal / (signal.square().mean() + 1e-6).sqrt()
        correction = .5 * F.linear(u, w[i], bias[i]).tanh()
        p = torch.stack((native[0, t, i], native[0, t, j] + correction[j])).softmax(-1)
        selected_weights.append(p)
        outputs.append(p[0] * first + p[1] * second)
    expected = torch.stack(outputs).unsqueeze(0)
    expected_weights = torch.stack(selected_weights).unsqueeze(0)

    matmul, linear = torch.Tensor.__matmul__, F.linear
    expert_banks = {bank[e].data_ptr(): (e, projection)
                    for projection, bank in enumerate((layer.expert_w1, layer.expert_w2)) for e in range(4)}
    expert_calls, gate_calls = [], []

    def observe_matmul(left, right):
        expert_calls.append((*expert_banks[right.data_ptr()], len(left)))
        return matmul(left, right)

    def observe_linear(value, weight, bias=None):
        if bias is not None:
            gate_calls.append((len(value), value.shape[-1], weight.shape))
            assert value.dtype == weight.dtype == bias.dtype == torch.float32
            assert not value.requires_grad and not torch.is_autocast_cpu_enabled()
        return linear(value, weight, bias)

    with (patch.object(torch.Tensor, '__matmul__', observe_matmul), patch.object(F, 'linear', observe_linear)):
        actual, aux, loads, routes, weights, counts = sparse.sparse_ffn(layer, x, gate, rule)
    expected_routes = torch.tensor(list(zip(primary, partners, strict=True))).unsqueeze(0)
    torch.testing.assert_close(routes, expected_routes)
    expected_counts = tuple(torch.bincount(slot.flatten(), minlength=4).tolist() for slot in routes.unbind(-1))
    assert counts == expected_counts and tuple(map(sum, counts)) == (3, 3)
    assert expert_calls == [(e, projection, n) for wave in expected_counts for e, n in enumerate(wave)
                            if n for projection in (0, 1)]
    assert gate_calls == [(n, gate.in_features, torch.Size([4, gate.in_features])) for n in (2, 1)]
    torch.testing.assert_close(loads, F.one_hot(expected_routes, 4).float().mean((0, 1, 2)))
    torch.testing.assert_close(aux, 4 * (loads * native.softmax(-1).mean((0, 1))).sum())
    torch.testing.assert_close(weights, expected_weights)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    params = (x, layer.router.weight, gate.weight, gate.bias, layer.expert_w1, layer.expert_w2)
    gradients = torch.autograd.grad(actual.square().sum(), params)
    reference = torch.autograd.grad(expected.square().sum(), params)
    for got, want in zip(gradients, reference, strict=True):
        torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)
    weight_grad = gradients[2].view(4, 4, -1)
    bias_grad = gradients[3].view(4, 4)
    assert not weight_grad[1:3].any() and not bias_grad[1:3].any()
    assert not bias_grad.diagonal().any() and bias_grad.count_nonzero() == 2
    assert bool(weight_grad.any()) == (rule != 'act_bias')
    assert all(bank_grad.flatten(1).count_nonzero(1).gt(0).all() for bank_grad in gradients[-2:])


@pytest.mark.parametrize('rule', ACTIVE_GATES)
@torch.no_grad()
def test_native_attention_prefix_and_decode(rule):
    model = E1(base_model(), 'continuous', reuse_gate=rule, ffn_execution='selected').eval()
    for gate in model.adapters:
        gate.weight.copy_(torch.linspace(-.015, .015, gate.weight.numel()).view_as(gate.weight))
        gate.bias.copy_(torch.linspace(-.2, .2, gate.bias.numel()))
    with patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as attention:
        full = sparse.forward(model, X, trace=True)
    assert attention.call_count == model.base.depth
    assert all(call.kwargs['is_causal'] for call in attention.call_args_list)
    changed = X.clone()
    changed[:, 2:] = (changed[:, 2:] + 1) % model.base.vocab
    other = sparse.forward(model, changed, trace=True)
    pieces = [sparse.forward(model, X[:, :2], cache=(), trace=True)]
    for t in range(2, X.shape[1]):
        pieces.append(sparse.forward(model, X[:, t:t + 1], cache=pieces[-1]['cache'], trace=True))
    assert all(type(piece['cache']) is tuple and len(piece['cache']) == model.base.depth for piece in pieces)
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        torch.testing.assert_close(other[key].narrow(axis, 0, 2), full[key].narrow(axis, 0, 2), atol=0, rtol=0)
        cached = torch.cat([piece[key] for piece in pieces], dim=axis)
        torch.testing.assert_close(cached, full[key], atol=2e-6, rtol=2e-5)


def test_config_update_and_strict_reload():
    cfg = dict(recipe('act_pair', None), ffn_execution='selected')
    train.validate_config(dict(cfg, mix_credit='first_tail', mix_extra=.5,
                               row_source='output', row_scope='tail', row_scale=2.))
    for change in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None),
                   dict(gate_signal='prior_read'), dict(ffn_write='native'), dict(router_credit='lm'),
                   dict(reuse_gate='act_pair', path_grad='ste'), dict(ffn_context='pair')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **change))
    model = train.build_model(base_model(), cfg)
    with pytest.raises(AssertionError):
        model(X, probe_layer=0, positions=torch.tensor([0]))
    adapters = train.adapter_optimizer(model, cfg['adapter_lr'])
    optimizer = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'])
    clocks = [0] * model.base.depth
    train.update(model, optimizer, adapters, X, X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool), 1, cfg, clocks)
    assert clocks == [1] * model.base.depth
    for i, group in enumerate(adapters.param_groups):
        assert group['layer'] == i
        assert all(p.grad is not None and p.grad.any() and adapters.state[p]['step'].item() == 1
                   for p in group['params'])
    restored = train.build_model(base_model(), cfg)
    restored.load_state_dict(deepcopy(model.state_dict()), strict=True)
    replay = train.adapter_optimizer(restored, cfg['adapter_lr'])
    replay.load_state_dict(deepcopy(adapters.state_dict()))
    train.verify_tree(replay.state_dict(), adapters.state_dict())
    train.verify_tree(sparse.forward(restored, X, trace=True), sparse.forward(model, X, trace=True))
