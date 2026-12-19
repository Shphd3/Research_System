import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import v06_train as train
from test_nat_gain import backbone
from test_v08_train import config
from test_v10 import spec, stats
from test_v13 import corrections, tokens
from v10 import COMPATIBILITIES, ENERGY_COMPATIBILITIES, V14, V15, VIEWS


def spec15(compatibility='relative', query_power=1, view='prefix+scores'):
    return dict(spec('context', view=view), label='compat', compatibility=compatibility, query_power=query_power)


@pytest.fixture(scope='module')
def base():
    return backbone('gg')


def test_config_accepts_exact_v15_schema():
    for mode in COMPATIBILITIES:
        for view in VIEWS:
            for power in (1, 2):
                train.validate_config(config([spec15(mode, power, view)]))
    cfg = spec15()
    for change in (dict(compatibility='bad'), dict(query_power=True), dict(query_power=2.), dict(query_power=3),
                   dict(link='local'), dict(offset=2), dict(offset=True), dict(coefficient='fixed'),
                   dict(view='prefix+scores+match'), dict(mode='learned'), dict(site='input'),
                   dict(credit='expected'), dict(center=0.), dict(jitter=.07), dict(binding='self')):
        with pytest.raises(AssertionError):
            train.validate_config(config([dict(cfg, **change)]))
    for field in ('query_power', 'compatibility'):
        with pytest.raises(AssertionError):
            train.validate_config(config([{key: value for key, value in cfg.items() if key != field}]))


@pytest.mark.parametrize('mode', COMPATIBILITIES)
@torch.no_grad()
def test_shared_start_optimizer_and_budget(base, mode):
    view, length = 'prefix+scores', 5
    calibration = stats(view)
    old, _ = train.build_arm(base, spec('context'), calibration, 7)
    rng = torch.random.get_rng_state()
    model, optimizer = train.build_arm(base, spec15(mode, 2), calibration, 7)
    assert type(model) is V15 and torch.equal(torch.random.get_rng_state(), rng)
    state = model.state_dict()
    assert state.keys() - old.state_dict().keys() == (set() if mode == 'off' else {'D'})
    for key, value in old.state_dict().items():
        torch.testing.assert_close(state[key], value, atol=0, rtol=0)
    gain, = (group for group in optimizer.param_groups if group['name'] == 'gain')
    expected = [model.delta, model.B]
    if mode != 'off':
        assert model.D.shape == (4, base.heads) and not model.D.any()
        expected.append(model.D)
    assert [id(param) for param in gain['params']] == [id(param) for param in expected]
    ctx, features = train.make_features(model, tokens(), view, None, calibration, {})
    torch.testing.assert_close(model.predict(ctx, features), old.predict(ctx, features), atol=0, rtol=0)
    before, after = (train.budget(arm, length, None, view=view) for arm in (old, model))
    extra_params = 0 if mode == 'off' else 4 * base.heads
    extra_mac = length * extra_params + (base.dim * length**2 if mode in ENERGY_COMPATIBILITIES else 0)
    assert before.keys() == after.keys()
    for key in ('total', 'trainable', 'nominal_active_all', 'nominal_active_top1_private', 'nominal_active_top1_public'):
        assert after[key] - before[key] == extra_params
    assert after['top1_k_cache_elements_per_document'] == before['top1_k_cache_elements_per_document']
    for read in ('all', 'top1'):
        for layout in ('full', 'causal'):
            stem = f'{read}_{layout}_mac_per_'
            assert after[stem + 'document'] - before[stem + 'document'] == extra_mac
            assert after[stem + 'query'] == after[stem + 'document'] / length


@pytest.mark.parametrize('power', (1, 2))
@torch.no_grad()
def test_off_matches_reference_with_learned_coefficients(base, power):
    view = 'prefix+scores'
    calibration = stats(view)
    reference = spec('context') if power == 1 else dict(spec('context'), binding='self')
    old, _ = train.build_arm(base, reference, calibration, 7)
    model, _ = train.build_arm(base, spec15('off', power), calibration, 7)
    assert power == 1 or type(old) is V14
    corrections(old)
    model.load_state_dict(old.state_dict(), strict=True)
    ctx, features = train.make_features(model, tokens(), view, None, calibration, {})
    torch.testing.assert_close(model.predict(ctx, features), old.predict(ctx, features),
                               atol=0 if power == 1 else 3e-6, rtol=0)


@pytest.mark.parametrize('mode', (*ENERGY_COMPATIBILITIES, 'context_square'))
def test_dense_energy_oracle_and_detached_gradient(base, mode):
    model = V15(base, 6, compatibility=mode, query_power=2, p0=.4)
    rng = torch.Generator().manual_seed(18)
    skip = torch.randn((1, 3, base.dim), generator=rng, requires_grad=True)
    g = torch.randn((1, 3, base.dim), generator=rng, requires_grad=True)
    ctx = SimpleNamespace(tokens=torch.tensor([[2, 7, 3]]), skip=skip, G=g)
    log_gate = torch.tensor([[[.4, .3, .2, .1], [.2, .2, .2, .4], [.1, .2, .3, .4]]]).log().requires_grad_()
    with torch.no_grad():
        model.B.copy_(torch.linspace(-.7, .9, model.B.numel()).reshape_as(model.B))
        model.D.copy_(torch.linspace(.4, 1.5, model.D.numel()).reshape_as(model.D))
        q = model.model.final_norm(skip)
        prior = torch.tensor([.4, .2, .2, .2])
        w = log_gate.exp().square() / prior
        expected = torch.zeros((1, base.heads, 3, 3))
        for i in range(3):
            for j in range(1, 3):
                relation = F.cosine_similarity(g[0, i], g[0, j - 1], dim=0, eps=1e-12)
                token = ctx.tokens[0, j - 1 if mode == 'previous' else j]
                if mode == 'permuted':
                    token = (token + base.vocab // 2) % base.vocab
                key = model.model.lm_head.weight[token]
                current = math.sqrt(base.dim) * F.cosine_similarity(q[0, i], key, dim=0, eps=1e-12)
                past = math.sqrt(base.dim) * F.cosine_similarity(q[0, j - 1], key, dim=0, eps=1e-12)
                relation2 = {'current': relation * current, 'past': relation * past, 'separate': current - past,
                             'context_square': relation.square()}
                extra = relation2[mode] if mode in relation2 else relation * (current - past)
                expected[0, :, i, j] = relation * (w[0, i] @ model.B) + extra * (w[0, i] @ model.D)
    actual = model._relation_bias(ctx, log_gate, log_gate.exp())
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)
    assert not actual[..., 0].any()
    short = SimpleNamespace(tokens=ctx.tokens[:, :1], skip=skip[:, :1], G=g[:, :1])
    assert not model._relation_bias(short, log_gate[:, :1], log_gate[:, :1].exp()).any()
    actual[0, :, 2, 1].sum().backward()
    assert skip.grad is None
    for value in (model.B, model.D, log_gate, g):
        assert torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0
    assert all(param.grad is None for param in model.model.parameters())


@pytest.mark.parametrize('mode', COMPATIBILITIES)
@torch.no_grad()
def test_read_count_and_suffix_invariance(base, mode):
    view = 'prefix+scores'
    calibration = stats(view)
    model, _ = train.build_arm(base, spec15(mode, 2), calibration, 7)
    corrections(model)
    if model.D is not None:
        model.D.fill_(.25)
    x = tokens()
    changed = x.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % base.vocab
    ctx, features = train.make_features(model, x, view, None, calibration, {})
    with patch('v10.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as read, \
         patch.object(model.model.lm_head, 'forward', wraps=model.model.lm_head.forward) as head, \
         patch.object(model, '_token_energy', wraps=model._token_energy) as energy:
        original = model.predict(ctx, features)
    assert read.call_count == head.call_count == 1
    assert energy.call_count == int(mode in ENERGY_COMPATIBILITIES)
    altered = train.predict(model, changed, view, None, calibration, {})
    for key in original:
        torch.testing.assert_close(original[key][:, :3], altered[key][:, :3], atol=3e-6, rtol=0)
    torch.testing.assert_close(model.top1(ctx, features), original['logits'].squeeze(-2), atol=0, rtol=0)
