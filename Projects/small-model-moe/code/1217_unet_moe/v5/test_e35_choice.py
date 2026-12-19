from unittest.mock import patch

import pytest
import torch

import e1_model as model
import e1_report as report
import e1_train as train
import e32_sparse as sparse
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


@pytest.mark.parametrize('rule', model.CHOICE_GATES)
@torch.no_grad()
def test_choice_config_budget_and_exact_zero_gate_eval(rule):
    plain = recipe(rule, None)
    cfg = dict(plain, ffn_execution='selected')
    train.validate_config(cfg)
    for invalid in (plain, dict(cfg, mode='standard'), dict(cfg, mode='split'),
                    dict(cfg, ffn_execution='dense'), dict(cfg, gate_signal='constant')):
        with pytest.raises(AssertionError):
            train.validate_config(invalid)
        with pytest.raises(AssertionError):
            train.build_model(base_model(), invalid)
    assert rule not in (*model.PRIMARY_EXPERT_GATES, *model.VECTOR_GATES, *model.SUPPLY_GATES)
    base = base_model()
    active = train.build_model(base, cfg).eval()
    native = model.E1(base, 'standard', ffn_execution='selected').eval()
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    assert train.parameter_budget(active) == report.parameter_counts(arch, 'continuous', reuse_gate='supply_read')
    assert '2N' in train.ffn_execution_settings(cfg)['dispatch'][0]
    assert 'scores four experts' in train.selected_ffn_budget(cfg)
    assert train.reuse_gate_settings(cfg)['signal']['signal'] == rule
    for bf16 in (False, True):
        rng = torch.random.get_rng_state()
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            train.verify_tree(active(X), native(X))
            train.verify_tree(sparse.forward(active, X, trace=True), sparse.forward(native, X, trace=True))
        train.verify_tree(torch.random.get_rng_state(), rng)


@torch.no_grad()
def test_eval_swap_eligibility_excluded_expert_and_ties():
    native = torch.tensor([[[.6, .2, .1, -.9], [.8, .4, -.2, -.5],
                            [3., .1, 0., -.9], [.5, .25, .25, -.9]]])
    routes = torch.tensor([[[0, 1], [0, 1], [0, 1], [0, 1]]])
    weights = native.gather(-1, routes).softmax(-1)
    x = torch.ones(1, 4, 3)
    gate = torch.nn.Linear(3, 4).eval()
    gate.weight.zero_()
    gate.bias.copy_(torch.tensor([4., -1., 1., 4.]))
    with patch.object(torch, 'rand', side_effect=AssertionError('eval drew randomness')):
        chosen, actual = sparse.choose_partner(native, routes, weights, x, x, x, gate, 'choose_static')
        assert chosen.tolist() == [[[0, 2], [0, 1], [0, 1], [0, 2]]]
        train.verify_tree(actual, weights)
        gate.bias.zero_()
        tied, _ = sparse.choose_partner(native, routes, weights, x, x, x, gate, 'choose_static')
    train.verify_tree(tied, routes)


@pytest.mark.parametrize('rule', model.CHOICE_GATES)
def test_gate_signal_formula_and_detach(rule):
    x = torch.tensor([[[1., -2., 3.]]], requires_grad=True)
    residual = torch.tensor([[[2., 1., -4.]]], requires_grad=True)
    read = torch.tensor([[[-3., 2., 1.]]], requires_grad=True)
    gate = torch.nn.Linear(3, 4)
    with torch.no_grad():
        gate.weight.copy_(torch.arange(12).reshape(4, 3) / 10.)
        gate.bias.fill_(.2)

    def rms(vector):
        return vector / (vector.square().sum(-1, keepdim=True) / 3 + 1e-6).sqrt()

    features = {'choose_cross': rms(rms(residual) * rms(read)), 'choose_input': rms(x),
                'choose_static': torch.ones_like(x), 'choose_noise': torch.ones_like(x)}[rule]
    expected = .5 * (features @ gate.weight.T + gate.bias).tanh()
    if rule == 'choose_noise':
        expected = expected * 0.
    actual = sparse.choice_scores(x, residual, read, gate, rule)
    torch.testing.assert_close(actual, expected)
    grads = torch.autograd.grad(actual.sum(), (x, residual, read, gate.weight, gate.bias), allow_unused=True)
    assert grads[:3] == (None, None, None)
    assert bool(grads[3].count_nonzero()) == bool(grads[4].count_nonzero()) == (rule != 'choose_noise')


@pytest.mark.parametrize('draw, swapped', ((.1, True), (.9, False)))
def test_training_local_gradient_for_one_observed_action(draw, swapped):
    native = torch.tensor([[[.6, .2, .1, -.9], [3., .1, 0., -.9]]], requires_grad=True)
    routes = torch.tensor([[[0, 1], [0, 1]]])
    weights = native.gather(-1, routes).softmax(-1)
    x = torch.ones(1, 2, 3)
    gate = torch.nn.Linear(3, 4)
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.zero_()
    samples = torch.full((1, 2, 1), draw)
    with patch.object(torch, 'rand', return_value=samples) as rand:
        chosen, actual_weights = sparse.choose_partner(native, routes, weights, x, x, x, gate, 'choose_static')
    rand.assert_called_once_with(samples.shape, dtype=torch.float32, device=native.device)
    assert chosen.tolist() == [[[0, 2 if swapped else 1], [0, 1]]]
    train.verify_tree(actual_weights, weights)

    expert_values = torch.tensor([[1., 2.], [3., 1.], [2., 4.], [9., 9.]])
    upstream = torch.tensor([.5, -1.])
    observed = expert_values[chosen]
    slot_values = observed @ upstream
    loss = (slot_values * actual_weights).sum()
    bias_grad, weight_grad, router_grad = torch.autograd.grad(loss, (gate.bias, gate.weight, native))
    reference_weights = native.gather(-1, routes).softmax(-1)
    native_grad, = torch.autograd.grad((slot_values * reference_weights).sum(), native)
    torch.testing.assert_close(router_grad, native_grad, atol=0., rtol=0.)
    probability = ((native[0, 0, 2] - native[0, 0, 1]).detach() / .30).sigmoid()
    amplitude = weights[0, 0, 1].detach() * (slot_values[0, 0, 1] - slot_values[0, 0, 0])
    coefficient = amplitude * (float(swapped) - probability) * (.5 / .30)
    expected = coefficient * torch.tensor([0., -1., 1., 0.])
    torch.testing.assert_close(bias_grad, expected)
    torch.testing.assert_close(weight_grad, expected[:, None].expand_as(gate.weight))


@torch.no_grad()
def test_swapped_pair_dispatches_only_two_experts_and_balances_actual_load():
    base = base_model()
    active = model.E1(base, 'continuous', reuse_gate='choose_static', ffn_execution='selected').eval()
    layer, gate = base.layers[0], active.adapters[0]
    layer.router.weight.zero_()
    x = layer.norm2(base.tok_emb(X))
    native = sparse.sparse_ffn(layer, x, None, None)
    unused = next(expert for expert in range(base.experts) if expert not in native[3][0, 0].tolist())
    gate.bias[unused] = 1.
    original = torch.Tensor.__matmul__
    banks = {bank[expert].data_ptr(): (expert, projection)
             for projection, bank in enumerate((layer.expert_w1, layer.expert_w2))
             for expert in range(layer.experts)}
    calls = []

    def matmul(left, right):
        calls.append((*banks[right.data_ptr()], left.shape[0]))
        return original(left, right)

    with (patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch,
          patch.object(torch.Tensor, '__matmul__', matmul)):
        _, aux, loads, routes, weights, counts = sparse.sparse_ffn(layer, x, gate, 'choose_static')
    dispatch.assert_called_once()
    assert routes[..., 1].eq(unused).all()
    train.verify_tree(routes[..., 0], native[3][..., 0])
    train.verify_tree(weights, native[4])
    expected_counts = routes.flatten().bincount(minlength=base.experts)
    assert counts == (expected_counts.tolist(),) and sum(counts[0]) == 2 * X.numel()
    assert calls == [(expert, projection, rows) for expert, rows in enumerate(counts[0]) if rows
                     for projection in (0, 1)]
    train.verify_tree(loads, expected_counts.float() / (2 * X.numel()))
    train.verify_tree(aux, (loads * torch.full_like(loads, .25)).sum() * base.experts)


@pytest.mark.parametrize('rule', model.CHOICE_GATES)
def test_update_keeps_base_gradients_and_noise_gate_clock(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    active = train.build_model(base_model(), cfg)
    base = active.base
    for layer in base.layers:
        with torch.no_grad():
            layer.router.weight.zero_()
    optimizer = torch.optim.AdamW(base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(active, cfg['adapter_lr'])
    steps = [0] * base.depth
    with patch.object(torch, 'rand', return_value=torch.zeros(*X.shape, 1)) as draw:
        train.update(active, optimizer, adapters, X, X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool), 1, cfg, steps)
    assert draw.call_count == base.depth and steps == [1] * base.depth
    train.clock(adapters, active.adapters.parameters(), 1)
    for layer, gate in zip(base.layers, active.adapters, strict=True):
        for param in (layer.router.weight, layer.attn.o_proj.weight, layer.expert_w1, layer.expert_w2):
            assert torch.isfinite(param.grad).all() and param.grad.count_nonzero()
        for param in gate.parameters():
            assert torch.isfinite(param.grad).all()
            assert bool(param.grad.count_nonzero()) == (rule != 'choose_noise')
            assert bool(param.count_nonzero()) == (rule != 'choose_noise')


@pytest.mark.parametrize('rule', model.CHOICE_GATES)
@torch.no_grad()
def test_cached_eval_preserves_routes_weights_and_prefix(rule):
    active = model.E1(base_model(), 'continuous', reuse_gate=rule, ffn_execution='selected').eval()
    for layer, gate in zip(active.base.layers, active.adapters, strict=True):
        layer.router.weight.zero_()
        gate.bias.copy_(torch.tensor([.3, -.2, .1, -.4]))
    full = sparse.forward(active, X, trace=True)
    prefix = sparse.forward(active, X[:, :2], cache=(), trace=True)
    parts = [prefix]
    for position in range(2, X.shape[1]):
        parts.append(sparse.forward(active, X[:, position:position + 1], cache=parts[-1]['cache'], trace=True))
    torch.testing.assert_close(torch.cat([part['logits'] for part in parts], dim=1), full['logits'],
                               atol=2e-6, rtol=2e-5)
    for key in ('routes', 'weights'):
        train.verify_tree(torch.cat([part[key] for part in parts], dim=2), full[key])
    for (key, value), (early_key, early_value) in zip(parts[-1]['cache'], prefix['cache'], strict=True):
        assert key.shape[-2] == value.shape[-2] == X.shape[1]
        train.verify_tree((key[..., :2, :], value[..., :2, :]), (early_key, early_value))
