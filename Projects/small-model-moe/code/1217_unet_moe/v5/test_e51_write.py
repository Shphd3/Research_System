from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_train as train
import e51_write as write
from e1_model import E1
from e32_sparse import forward, sparse_ffn
from test_e1_model import X, base_model, one_thread


def model_for(rule):
    model = E1(base_model(), 'standard' if rule is None else 'continuous',
               reuse_gate=rule, ffn_execution='selected')
    with torch.no_grad():
        for gate in model.adapters:
            gate.weight[0, 0] = .125
            gate.weight[1, 1] = -.2
            gate.bias.copy_(torch.tensor([.15, -.35, .25, .55]))
    return model


@pytest.mark.parametrize('rule', (None, 'feat_pair', 'feat_fixed'))
@pytest.mark.parametrize('method', write.METHODS)
@pytest.mark.parametrize('bf16', (False, True))
def test_model_forward_and_preclip_gradients(rule, method, bf16):
    reference = model_for(rule)
    model = deepcopy(reference)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        expected = forward(reference, X, trace=True)
        with write.capture(model, method, 31, 2):
            actual = forward(model, X, trace=True)
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
    assert actual['dispatch_counts'].shape == (model.base.depth, 1, model.base.experts)
    assert actual['dispatch_counts'].sum(-1).eq(2 * X.numel()).all()
    assert train.parameter_budget(model) == train.parameter_budget(reference)
    keep = X.ne(0)
    for out in (expected, actual):
        loss = train.masked_ce(out['logits'], X.roll(-1, 1), keep) + train.BALANCE * out['aux']
        loss.backward()
    changed = []
    for (name, param), (ref_name, ref) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        assert name == ref_name and param.grad is not None and ref.grad is not None
        if method != 'native' and name.endswith('expert_w2'):
            changed.append(not torch.equal(param.grad, ref.grad))
        else:
            torch.testing.assert_close(param.grad, ref.grad, atol=0, rtol=0, msg=name)
    if method != 'native':
        assert any(changed)


@pytest.mark.parametrize('method', ('support', 'repair', 'coin', 'equal'))
@pytest.mark.parametrize('zero_values', (False, True))
def test_grouped_w2_gradient_matches_tokenwise_outer_products(method, zero_values):
    layer = base_model().layers[0].double()
    if zero_values:
        with torch.no_grad():
            layer.expert_w2.zero_()
    rng = torch.Generator().manual_seed(18)
    x = torch.randn(2, 3, layer.dim, dtype=torch.double, generator=rng, requires_grad=True)
    g = torch.randn(x.shape, dtype=x.dtype, generator=rng)
    original, *_ = sparse_ffn(layer, x, None, None)
    actual, _, _, routes, p, _ = sparse_ffn(layer, x, None, None, write_spec=(method, 19))
    torch.testing.assert_close(actual, original, atol=0, rtol=0)
    original_x, original_w1, original_w2 = torch.autograd.grad(
        original, (x, layer.expert_w1, layer.expert_w2), g)
    actual_x, actual_w1, actual_w2 = torch.autograd.grad(
        actual, (x, layer.expert_w1, layer.expert_w2), g)
    torch.testing.assert_close(actual_x, original_x, atol=0, rtol=0)
    torch.testing.assert_close(actual_w1, original_w1, atol=0, rtol=0)
    with torch.no_grad():
        expected = torch.zeros_like(layer.expert_w2)
        slots = torch.randint(2, p.shape[:-1], generator=torch.Generator().manual_seed(19))
        for b in range(x.shape[0]):
            for t in range(x.shape[1]):
                first, second = routes[b, t].tolist()
                h0 = F.gelu(x[b, t] @ layer.expert_w1[first])
                h1 = F.gelu(x[b, t] @ layer.expert_w1[second])
                v0 = h0 @ layer.expert_w2[first]
                v1 = h1 @ layer.expert_w2[second]
                slope = torch.dot(g[b, t], v0 - v1)
                q = p[b, t].clone()
                if method == 'equal':
                    q = .5 * q + .25
                elif method == 'coin' or slope != 0:
                    slot = int(slots[b, t]) if method == 'coin' else int(slope > 0 if method == 'support' else slope < 0)
                    q = .5 * q
                    q[slot] += .5
                expected[first] += torch.outer(h0, g[b, t] * q[0])
                expected[second] += torch.outer(h1, g[b, t] * q[1])
    torch.testing.assert_close(actual_w2, expected, atol=1e-12, rtol=1e-12)
    if zero_values and method in ('support', 'repair'):
        torch.testing.assert_close(actual_w2, original_w2, atol=0, rtol=0)


def test_coin_is_reproducible_and_does_not_touch_global_rng():
    p = torch.full((16, 32, 2), .5)
    model = model_for(None)
    with write.capture(model, 'coin', 31, 2):
        _, seed = write.active(model, None)
    state = torch.random.get_rng_state()
    sampled = write.coin_slots(p, seed)
    assert torch.equal(sampled, write.coin_slots(p, seed))
    assert not torch.equal(sampled, write.coin_slots(p, seed + 1))
    assert set(sampled.unique().tolist()) == {0, 1}
    assert torch.equal(torch.random.get_rng_state(), state)
    with write.capture(model, 'coin', 31, 3):
        assert write.active(model, None) == ('coin', seed + model.base.depth)


def test_capture_ignores_eval_no_grad_other_models_and_cached_calls():
    model = model_for(None)
    other = deepcopy(model)
    with patch.object(write.LayerWrite, 'attach') as attach:
        with write.capture(model, 'support', 31, 1):
            model.eval()(X)
            with torch.no_grad():
                model.train()(X)
            other(X)
            forward(model, X, cache=())
        model(X)
    attach.assert_not_called()


def test_forward_records_survive_context_exit_and_reverse_backward_order():
    model = model_for(None)
    for method in ('support', 'repair'):
        with write.capture(model, method, 31, 1):
            out = model(X)
        if method == 'support':
            first = out['logits'].float().square().mean()
        else:
            second = out['logits'].float().square().mean()
    weights = tuple(layer.expert_w2 for layer in model.base.layers)
    repair = torch.autograd.grad(second, weights)
    support = torch.autograd.grad(first, weights)
    assert all(not torch.equal(a, b) for a, b in zip(support, repair, strict=True))
    for method, expected in (('support', support), ('repair', repair)):
        with write.capture(model, method, 31, 1):
            loss = model(X)['logits'].float().square().mean()
        for actual, ref in zip(torch.autograd.grad(loss, weights), expected, strict=True):
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)


@pytest.mark.parametrize('rule', (None, 'feat_pair', 'feat_fixed'))
def test_update_uses_capture_and_preserves_optimizer_and_budget_contract(rule):
    model = model_for(rule)
    reference = deepcopy(model)
    cfg = dict(seed=31, ffn_write='equal')
    keep = X.ne(0)
    rows = []
    captured = []
    clip = torch.nn.utils.clip_grad_norm_

    def record(params, *args, **kwargs):
        captured.append([p.grad.clone() for p in params])
        return clip(params, *args, **kwargs)

    for arm, config in ((reference, {}), (model, cfg)):
        optimizer = torch.optim.AdamW(arm.base.parameters(), lr=.001)
        adapters = train.adapter_optimizer(arm, .002)
        steps = [] if adapters is None else [0] * arm.base.depth
        with patch.object(torch.nn.utils, 'clip_grad_norm_', side_effect=record):
            rows.append(train.update(arm, optimizer, adapters, X, X.roll(-1, 1), keep, 1, config, steps))
        train.clock(optimizer, arm.base.parameters(), 1)
        assert steps == ([] if adapters is None else [1] * arm.base.depth)
    assert rows[0].keys() == rows[1].keys()
    for key in rows[0].keys() - {'base_grad_norm'}:
        assert rows[0][key] == rows[1][key]
    before, after = captured[0], captured[1 if rule is None else 2]
    changed = False
    for (name, _), a, b in zip(model.base.named_parameters(), before, after, strict=True):
        if name.endswith('expert_w2'):
            changed |= not torch.equal(a, b)
        else:
            torch.testing.assert_close(a, b, atol=0, rtol=0, msg=name)
    assert changed
    if rule is not None:
        for a, b in zip(captured[1], captured[3], strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert train.parameter_budget(model) == train.parameter_budget(reference)


def test_ffn_write_configuration():
    cfg = dict(lm='fixture', corpus='dclm_extra', train_start=train.sae.EXTRA_TRAIN[0],
               test_start=train.sae.EXTRA_DEV[0], test_rows=1, batch=16, mix=1, review=1,
               eval_steps=[0, 1, 2], mode='standard', seed=1, lr=.001, adapter_lr=.001,
               spread=.25, offset=-.25, public=.55, cut=.95, stride=4)
    train.validate_config(cfg)
    selected = dict(cfg, ffn_execution='selected')
    for method in write.METHODS:
        arm = dict(selected, ffn_write=method)
        train.validate_config(arm)
        assert train.ffn_write_settings(arm)['method'] == method
        for rule in write.FEATURE_RULES:
            train.validate_config(dict(arm, mode='continuous', reuse_gate=rule))
    for invalid in (dict(cfg, ffn_write='support'), dict(selected, ffn_write=None),
                    dict(selected, mode='split', ffn_write='native'),
                    dict(selected, mode='continuous', reuse_gate='feat_select', ffn_write='coin'),
                    dict(selected, mode='continuous', reuse_gate='part_split', ffn_write='equal')):
        with pytest.raises(AssertionError):
            train.validate_config(invalid)
