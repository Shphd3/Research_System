from copy import deepcopy

import pytest
import torch

import v06_train as train
from test_nat_gain import backbone
from test_v08_train import config
from test_v10 import spec, stats
from test_v13 import corrections, tokens
from v10 import BINDINGS, V10, V14, VIEWS


def bound(binding='both', view='prefix+scores'):
    return dict(spec('context', view=view), label='bound', binding=binding)


def test_bound_config_and_labels():
    for view in VIEWS:
        for binding in BINDINGS:
            train.validate_config(config([spec('context', view=view), bound(binding, view)]))
    arm = bound()
    for change in (dict(binding='bad'), dict(link='local'), dict(offset=2), dict(offset=True),
                   dict(coefficient='fixed'), dict(view='prefix+scores+match'), dict(mode='learned'),
                   dict(site='input'), dict(credit='expected'), dict(center=0.), dict(jitter=.07),
                   dict(label='bad-label'), dict(label='linked'), dict(combine='pre')):
        with pytest.raises(AssertionError):
            train.validate_config(config([spec('context'), dict(arm, **change)]))


@pytest.fixture(scope='module')
def base():
    return backbone('gg')


@pytest.mark.parametrize('binding', BINDINGS)
def test_pair_weight_formula_and_missing_sources(base, binding):
    arm = V14(base, 6, binding=binding, p0=.4)
    prior = torch.tensor([.4, .2, .2, .2])
    gate = torch.tensor([[[.1, .5, .2, .2], [.2, .1, .6, .1], [.5, .2, .1, .2]],
                         [[.2, .3, .1, .4], [.4, .1, .3, .2], [.3, .4, .2, .1]]])
    expected = torch.empty(2, 3, 3, 4)
    for b in range(2):
        for i in range(3):
            x = gate[b, i]
            for j in range(3):
                pred = j - {'lag': 2, 'content': 0}.get(binding, 1)
                y = prior if pred < 0 else gate[b, pred]
                product = x * y / prior
                expected[b, i, j] = {'query': x, 'both': product, 'norm': product / product.sum(),
                                     'source': y, 'self': x.square() / prior, 'lag': product,
                                     'content': product, 'sum': (x + y) / 2}[binding]
    log_gate = gate.log()
    actual = arm.pair_weights(log_gate)
    assert actual.shape == (2, 3, 3, 4)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(arm.pair_weights(log_gate[:, :1]), expected[:, :1, :1])
    torch.testing.assert_close(log_gate, gate.log(), atol=0, rtol=0)


@pytest.mark.parametrize('binding', BINDINGS)
@torch.no_grad()
def test_initial_native_and_causality_with_nonzero_corrections(base, binding):
    view = 'prefix+prediction'
    calibration = stats(view)
    model, _ = train.build_arm(base, bound(binding, view), calibration, 7)
    x = tokens()
    ctx, features = train.make_features(model, x, view, None, calibration, {})
    initial = model.predict(ctx, features)
    torch.testing.assert_close(initial['logits'].squeeze(-2), base(x)['logits'], atol=2e-6, rtol=0)
    short = x[:, :1]
    corrections(model)
    before = deepcopy(model.state_dict())
    original = model.predict(ctx, features)
    log_gate = original['log_gate']
    bias = model._relation_bias(ctx, log_gate, log_gate.exp())
    assert not bias[..., 0].any()
    short_ctx, short_features = train.make_features(model, short, view, None, calibration, {})
    torch.testing.assert_close(model.top1(short_ctx, short_features), base(short)['logits'], atol=2e-6, rtol=0)
    changed = x.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % base.vocab
    altered = train.predict(model, changed, view, None, calibration, {})
    for key, value in original.items():
        torch.testing.assert_close(value[:, :3], altered[key][:, :3], atol=2e-6, rtol=0)
    torch.testing.assert_close(model.state_dict(), before, atol=0, rtol=0)


@torch.no_grad()
def test_query_matches_v10_and_budget(base):
    view, length = 'prefix+scores', 5
    calibration = stats(view)
    old, _ = train.build_arm(base, spec('context'), calibration, 7)
    rng = torch.random.get_rng_state()
    query, _ = train.build_arm(base, bound('query'), calibration, 7)
    assert type(query) is V14 and type(old) is V10
    assert torch.equal(rng, torch.random.get_rng_state())
    assert query.state_dict().keys() == old.state_dict().keys()
    corrections(old)
    query.load_state_dict(old.state_dict(), strict=True)
    ctx, raw = train.make_features(query, tokens(), view, None, calibration, {})
    torch.testing.assert_close(query.predict(ctx, raw), old.predict(ctx, raw), atol=2e-6, rtol=0)
    torch.testing.assert_close(query.top1(ctx, raw), query.predict(ctx, raw)['logits'].squeeze(-2), atol=0, rtol=0)
    reference = train.budget(old, length, None, view=view)
    for binding in BINDINGS:
        model, _ = train.build_arm(base, bound(binding), calibration, 7)
        budget = train.budget(model, length, None, view=view)
        assert budget.keys() == reference.keys() and 'V14' in budget['scope']
        for key in ('total', 'trainable', 'nominal_active_all', 'nominal_active_top1_private',
                    'nominal_active_top1_public', 'top1_k_cache_elements_per_document'):
            assert budget[key] == reference[key]
        for path in ('all', 'top1'):
            for convention in ('full', 'causal'):
                key = f'{path}_{convention}_mac_per_'
                assert budget[key + 'document'] - reference[key + 'document'] == (length**2 - length) * model.B.numel()
                assert budget[key + 'query'] == budget[key + 'document'] / length


def test_binding_gradient_and_adam_replay(base):
    cfg = bound('both')
    view = cfg['view']
    calibration = stats(view)
    model, optimizer = train.build_arm(base, cfg, calibration, 7)
    corrections(model)
    x = tokens()
    ctx, features = train.make_features(model, x, view, None, calibration, {})
    log_gate = model._log_gate(ctx, features)
    bias = model._relation_bias(ctx, log_gate, log_gate.exp())
    # The single bias entry (i=2, j=1) depends on query 2 and predecessor 0.
    grad, = torch.autograd.grad(bias[0, :, 2, 1].sum(), log_gate)
    assert torch.isfinite(grad).all()
    assert grad[0, 0].abs().sum() > 0 and grad[0, 2].abs().sum() > 0
    assert not grad[0, 1].any() and not grad[0, 3:].any() and not grad[1].any()
    valid = x.ne(7)

    def step(arm, opt):
        return train.train_step(arm, opt, lambda words: train.predict(arm, words, view, None, calibration, {}),
                                x, x.roll(-1, 1), valid, cfg['cut'])

    update = step(model, optimizer)
    assert update['admitted'] == valid.sum() and not update['skip_gain']
    for param in (model.B, model.delta, model.gate.weight, model.gate.bias):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    assert all(param.grad is None for param in model.model.parameters())
    train.group_clocks(optimizer, dict(gain=1, gate=1))
    saved = deepcopy(train.checkpoint_state(model, optimizer))
    restored, restored_opt = train.build_arm(base, cfg, calibration, 7)
    train.restore_checkpoint(restored, restored_opt, saved)
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), saved)
    torch.testing.assert_close(step(restored, restored_opt), step(model, optimizer), atol=0, rtol=0)
    train.group_clocks(restored_opt, dict(gain=2, gate=2))
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), train.checkpoint_state(model, optimizer))
