from unittest.mock import patch

import pytest
import torch

import v06_cost as cost
import v06_train as train
import v10
from test_nat_gain import backbone
from test_v08_train import config
from test_v10 import stats
from test_v15 import spec15
from test_v18 import corrections, spec


@pytest.fixture(scope='module')
def base():
    return backbone('gg').eval()


def inputs(model):
    rng = torch.Generator().manual_seed(79)
    words = torch.randint(model.model.vocab, (2, 15), generator=rng)
    features = torch.randn(*words.shape, model.feature_dim, generator=rng)
    return words, features


def test_prefix_rotation_only_permutates_visible_nonzero_columns():
    raw = torch.arange(25.).reshape(1, 1, 5, 5)
    want = torch.tensor([[0., 0., 0., 0., 0.], [0., 6., 0., 0., 0.],
                         [0., 12., 11., 0., 0.], [0., 18., 16., 17., 0.],
                         [0., 24., 21., 22., 23.]])
    torch.testing.assert_close(v10._rotate_prefix_ownership(raw)[0, 0], want, atol=0, rtol=0)
    for length in (1, 2, 4):
        torch.testing.assert_close(v10._rotate_prefix_ownership(raw[..., :length, :length])[0, 0],
                                   want[:length, :length], atol=0, rtol=0)


@pytest.mark.parametrize('route', v10.PAIR_SELECTIONS)
def test_conditionals_mass_and_live_gradients(route):
    x = torch.tensor([.2, -.4, .7, .9], dtype=torch.float64, requires_grad=True)
    z = torch.tensor([.4, .2, -.5, 1.2], dtype=torch.float64, requires_grad=True)
    p, c = x.softmax(-1), z.softmax(-1)
    ownership = torch.tensor([0., .4, 1., .7], dtype=torch.float64)
    parent = p.expand(1, 1, 4, 4)
    child_log = z.log_softmax(-1).expand_as(parent)
    h = ownership.expand_as(parent)
    actual = v10._redistribute_attention(parent, child_log, h, route)[0, 0, -1]
    if route == 'select_wrong':
        ownership = ownership[[0, 3, 1, 2]]
    mass = (p * ownership).sum()
    if route == 'select_all':
        expected = c
    elif route == 'select_flat':
        expected = p * (1 - mass) + c * mass
    else:
        moved = mass * (c * ownership) / (c * ownership).sum()
        expected = p * (1 - ownership) + moved
        torch.testing.assert_close((actual - p * (1 - ownership)).sum(), mass, atol=1e-14, rtol=0)
        torch.testing.assert_close(actual[0], p[0], atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=0)
    torch.testing.assert_close(actual.sum(), p.new_tensor(1.))
    grad = torch.autograd.grad(actual[2], (x, z), allow_unused=True, retain_graph=True)
    reference = torch.autograd.grad(expected[2], (x, z), allow_unused=True)
    torch.testing.assert_close(grad, reference, atol=1e-14, rtol=0)


@pytest.mark.parametrize('weights', [[0., 0.], [0., 1.]])
def test_zero_child_owned_mass_is_exact_parent_with_finite_backward(weights):
    x = torch.tensor([.3, .7], requires_grad=True)
    z = torch.tensor([0., -200.], requires_grad=True)
    p = x.softmax(-1)
    actual = v10._redistribute_attention(p, z.log_softmax(-1), p.new_tensor(weights), 'select')
    torch.testing.assert_close(actual, p, atol=0, rtol=0)
    actual[0].backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(z.grad).all()
    assert not z.grad.any()


@pytest.mark.parametrize('route', v10.PAIR_SELECTIONS)
@torch.no_grad()
def test_config_warm_and_nontrivial_reference_paths(base, route):
    cfg = spec(route)
    train.validate_config(config([cfg]))
    for change in (dict(compatibility='past'), dict(query_power=1), dict(offset=0)):
        with pytest.raises(AssertionError):
            train.validate_config(config([dict(cfg, **change)]))
    calibration = stats(cfg['view'])
    model, optimizer = train.build_arm(base, cfg, calibration, 7)
    old, _ = train.build_arm(base, spec('past'), calibration, 7)
    parent, _ = train.build_arm(base, spec15('relative', 2), calibration, 7)
    assert model.theta.shape == (v10.ROUTES,) and not model.theta.any()
    gain, gate = optimizer.param_groups
    assert gate['name'] == 'gate' and gate['params'][-1] is model.theta
    assert model.state_dict().keys() - parent.state_dict().keys() == {'theta'}
    words, features = inputs(model)
    ctx = model.encode(words)
    torch.testing.assert_close(model.top1(ctx, features), base(words)['logits'], atol=5e-6, rtol=0)
    corrections(model)
    model.delta.mul_(.83)
    model.gate.weight.copy_(torch.linspace(-.2, .3, model.gate.weight.numel()).reshape_as(model.gate.weight))
    parent.load_state_dict({name: value for name, value in model.state_dict().items() if name != 'theta'})
    torch.testing.assert_close(model.predict(ctx, features), parent.predict(ctx, features), atol=5e-6, rtol=0)
    model.theta.copy_(torch.tensor([-.4, .6, -.2, .8]))
    old.load_state_dict(model.state_dict())
    log_gate = model._log_gate(ctx, features)
    pi = log_gate.exp()
    b0, b1, relation = model._selection_biases(ctx, log_gate, pi)
    torch.testing.assert_close(b0, parent._relation_bias(ctx, log_gate, pi), atol=0, rtol=0)
    torch.testing.assert_close(b1, old._relation_bias(ctx, log_gate, pi), atol=0, rtol=0)
    torch.testing.assert_close(relation, old.relation(ctx, pi), atol=0, rtol=0)
    assert not b0[..., 0].any() and not b1[..., 0].any()
    assert (b1 - b0).abs().max() > 1e-5
    if route == 'select_all':
        torch.testing.assert_close(model.predict(ctx, features), old.predict(ctx, features), atol=5e-6, rtol=0)


@pytest.mark.parametrize('route', v10.PAIR_SELECTIONS)
def test_causal_single_output_and_profile_budget(base, route):
    model = v10.V18(base, 6, compatibility='relative', query_power=2, pair_route=route)
    parent = v10.V15(base, 6, compatibility='relative', query_power=2)
    corrections(model)
    with torch.no_grad():
        model.theta.copy_(torch.tensor([.4, -.7, .2, .8]))
        model.gate.weight.copy_(torch.linspace(-.2, .3, model.gate.weight.numel()).reshape_as(model.gate.weight))
    words, features = inputs(model)
    ctx = model.encode(words)
    with patch.object(model, 'relation', wraps=model.relation) as relation, \
         patch.object(model, '_token_energy', wraps=model._token_energy) as energy, \
         patch.object(model, '_value', wraps=model._value) as value, \
         patch.object(model, '_finish', wraps=model._finish) as finish, \
         patch.object(model.model.lm_head, 'forward', wraps=model.model.lm_head.forward) as head:
        pred, profile = cost.profile_call(lambda: model.predict(ctx, features))
    assert relation.call_count == energy.call_count == value.call_count == finish.call_count == head.call_count == 1
    assert not profile['sdpa_calls']
    length, width = words.shape[1], base.head_dim
    for left, right in (((length, width), (width, length)), ((length, length), (length, width))):
        calls = sum(row['calls'] for row in profile['aten_shapes'] if row['operator'] == 'aten.bmm.default'
                    and row['tensor_shapes']['self'][-2:] == left and row['tensor_shapes']['mat2'][-2:] == right)
        assert calls == 1
    log_gate = pred['log_gate']
    _, before = cost.profile_call(lambda: parent._relation_bias(ctx, log_gate, log_gate.exp()))
    _, after = cost.profile_call(lambda: model._selection_biases(ctx, log_gate, log_gate.exp()))
    extra = length**2 * (model.B.numel() + model.D.numel())
    assert after['flops'] - before['flops'] == 2 * len(words) * extra
    budget = train.budget(model, length, None)
    original = train.budget(parent, length, None)
    assert cost.verify_budget(model, length, 'none', {}, budget) == budget
    assert budget['top1_k_cache_elements_per_document'] == original['top1_k_cache_elements_per_document']
    for read in ('all', 'top1'):
        for layout in ('full', 'causal'):
            key = f'{read}_{layout}_mac_per_document'
            assert budget[key] - original[key] == extra
    loss, _ = cost.replay_objective(model, pred, (words + 1) % base.vocab, torch.ones_like(words, dtype=torch.bool), .95)
    loss.backward()
    for param in (model.theta, model.B, model.D, model.gate.weight, model.delta):
        assert param.grad is not None and torch.isfinite(param.grad).all()
    assert all(param.grad is None for param in model.model.parameters())
    with torch.no_grad():
        logits = pred['logits'].squeeze(-2)
        torch.testing.assert_close(model.top1(ctx, features), logits, atol=0, rtol=0)
        for cut in (1, 2, 7, length - 1):
            short = model.top1(model.encode(words[:, :cut]), features[:, :cut])
            torch.testing.assert_close(short, logits[:, :cut], atol=5e-6, rtol=0)
        for start, stop in ((4, 5), (8, length)):
            changed, raw = words.clone(), features.clone()
            changed[:, start:stop] = (changed[:, start:stop] + 1) % base.vocab
            raw[:, start:stop] = -raw[:, start:stop]
            altered = model.top1(model.encode(changed), raw)
            torch.testing.assert_close(altered[:, :start], logits[:, :start], atol=5e-6, rtol=0)
