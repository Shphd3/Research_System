import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import v06_train as train
from test_nat_gain import backbone
from test_v08_train import config
from test_v10 import stats
from test_v15 import spec15
from v10 import V15, V17, VIEWS


@pytest.fixture(scope='module')
def base():
    return backbone('gg').eval()


def inputs(model):
    rng = torch.Generator().manual_seed(31)
    x = torch.randint(model.model.vocab, (2, 6), generator=rng)
    features = torch.randn((*x.shape, model.feature_dim), generator=rng)
    return x, features


@torch.no_grad()
def nonzero(model):
    model.delta.copy_(torch.linspace(.5, 1.5, model.delta.numel()).reshape_as(model.delta))
    for parameter, lo, hi in ((model.B, -.5, .8), (model.D, .2, 1.), (model.C, -.3, 1.1)):
        parameter.copy_(torch.linspace(lo, hi, parameter.numel()).reshape_as(parameter))
    model.gate.weight.copy_(torch.linspace(-.4, .6, model.gate.weight.numel()).reshape_as(model.gate.weight))


def test_config_schema(base):
    for contrast in V17.CONTRASTS:
        for view in VIEWS:
            train.validate_config(config([dict(spec15('relative', 2, view), contrast=contrast)]))
    cfg = dict(spec15('relative', 2), contrast='complement')
    for change in (dict(contrast='bad'), dict(contrast=None), dict(compatibility='past'), dict(compatibility='off'),
                   dict(query_power=1), dict(query_power=2.), dict(query_power=True), dict(link='local'),
                   dict(offset=2), dict(coefficient='fixed'), dict(partition='flat'), dict(mode='learned')):
        with pytest.raises(AssertionError):
            train.validate_config(config([dict(cfg, **change)]))
    for field in ('query_power', 'compatibility'):
        with pytest.raises(AssertionError):
            train.validate_config(config([{key: value for key, value in cfg.items() if key != field}]))
    with pytest.raises(AssertionError):
        V17(base, 6, compatibility='relative', query_power=1, contrast='complement')


@pytest.mark.parametrize('contrast', V17.CONTRASTS)
@torch.no_grad()
def test_same_start_zero_contrast_and_budget(base, contrast):
    cfg = spec15('relative', 2)
    view, length = cfg['view'], 6
    rng = torch.random.get_rng_state()
    prior, _ = train.build_arm(base, cfg, stats(view), 7)
    model, optimizer = train.build_arm(base, dict(cfg, contrast=contrast), stats(view), 7)
    assert type(prior) is V15 and type(model) is V17
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert model.C.shape == (4, base.heads) and not model.C.any()
    state = model.state_dict()
    assert state.keys() - prior.state_dict().keys() == {'C'}
    torch.testing.assert_close({key: state[key] for key in prior.state_dict()}, prior.state_dict(), atol=0, rtol=0)
    gain, = (group for group in optimizer.param_groups if group['name'] == 'gain')
    assert list(map(id, gain['params'])) == list(map(id, (model.delta, model.B, model.D, model.C)))
    x, features = inputs(model)
    ctx = model.encode(x)
    torch.testing.assert_close(model.predict(ctx, features), prior.predict(ctx, features), atol=0, rtol=0)
    torch.testing.assert_close(model.top1(ctx, features), base(x)['logits'], atol=3e-6, rtol=0)
    nonzero(model)
    model.C.zero_()
    prior.load_state_dict({key: value for key, value in model.state_dict().items() if key != 'C'}, strict=True)
    torch.testing.assert_close(model.predict(ctx, features), prior.predict(ctx, features), atol=0, rtol=0)
    before, after = (train.budget(arm, length, None, view=view) for arm in (prior, model))
    for key in ('total', 'trainable', 'nominal_active_all', 'nominal_active_top1_private', 'nominal_active_top1_public'):
        assert after[key] - before[key] == model.C.numel()
    assert after['top1_k_cache_elements_per_document'] == before['top1_k_cache_elements_per_document']
    extra = (0 if contrast == 'constant' else length * model.C.numel())
    extra += base.dim * length**2 if contrast == 'wrong' else 0
    for read in ('all', 'top1'):
        for layout in ('full', 'causal'):
            stem = f'{read}_{layout}_mac_per_'
            assert after[stem + 'document'] - before[stem + 'document'] == extra
            assert after[stem + 'query'] == after[stem + 'document'] / length


@pytest.mark.parametrize('contrast', V17.CONTRASTS)
def test_bias_formula_and_gradient_paths(base, contrast):
    model = V17(base, 6, compatibility='relative', query_power=2, contrast=contrast, p0=.4)
    nonzero(model)
    x, features = inputs(model)
    encoded = model.encode(x)
    ctx = SimpleNamespace(tokens=x, G=encoded.G.clone().requires_grad_(), skip=encoded.skip.clone().requires_grad_())
    log_gate = model._log_gate(ctx, features)
    bias = model._relation_bias(ctx, log_gate, log_gate.exp())
    expected = torch.zeros_like(bias)
    with torch.no_grad():
        query = model.model.final_norm(ctx.skip)
        readout = model.model.lm_head.weight
        weights = log_gate.exp().square() / log_gate.new_tensor([.4, .2, .2, .2])
        for i in range(x.shape[1]):
            for j in range(1, x.shape[1]):
                relation = F.cosine_similarity(ctx.G[:, i], ctx.G[:, j - 1], eps=1e-12)

                def energies(ids):
                    return [math.sqrt(base.dim) * F.cosine_similarity(query[:, k], readout[ids], eps=1e-12)
                            for k in (i, j - 1)]

                current, past = energies(x[:, j])
                wrong_current, wrong_past = energies((x[:, j] + base.vocab // 2) % base.vocab)
                delta = current - past
                complement = 1 - relation
                extra = dict(complement=complement * delta, duplicate=relation * delta, curve=complement * relation,
                             current=complement * current, past=complement * past,
                             wrong=complement * (wrong_current - wrong_past), plain=delta,
                             constant=complement * delta)[contrast]
                w = weights[:, i]
                coefficient = model.C.mean(0) if contrast == 'constant' else w @ model.C
                expected[:, :, i, j] = (relation[:, None] * (w @ model.B)
                                        + (relation * delta)[:, None] * (w @ model.D)
                                        + extra[:, None] * coefficient)
    torch.testing.assert_close(bias, expected, atol=3e-6, rtol=0)
    assert not bias[..., 0].any()
    bias[:, :, 1:, 1:].sum().backward()
    assert ctx.skip.grad is None and ctx.G.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model.predict(encoded, features)['logits'].squeeze(-2).transpose(1, 2), x.roll(-1, dims=1))
    loss.backward()
    for group in model.optimizer_groups():
        for parameter in group['params']:
            assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.model.parameters())


@pytest.mark.parametrize('contrast', V17.CONTRASTS)
@torch.no_grad()
def test_one_causal_read_and_short_sequence(base, contrast):
    model = V17(base, 6, compatibility='relative', query_power=2, contrast=contrast)
    nonzero(model)
    x, features = inputs(model)
    ctx = model.encode(x)
    with patch('v10.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as read, \
         patch.object(model, '_token_energy', wraps=model._token_energy) as energy, \
         patch.object(model, '_wrong_energy', wraps=model._wrong_energy) as wrong, \
         patch.object(model, '_value', wraps=model._value) as value:
        prediction = model.predict(ctx, features)
    assert read.call_count == energy.call_count == value.call_count == 1
    assert wrong.call_count == int(contrast == 'wrong')
    mask = read.call_args.kwargs['attn_mask']
    future = torch.ones_like(mask[0, 0], dtype=torch.bool).triu(1)
    assert torch.equal(mask.isneginf(), future.expand_as(mask))
    assert not mask[..., 0].any()
    changed, other_features = x.clone(), features.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % base.vocab
    other_features[:, 3:] = -other_features[:, 3:]
    altered = model.predict(model.encode(changed), other_features)
    for key in prediction:
        torch.testing.assert_close(prediction[key][:, :3], altered[key][:, :3], atol=3e-6, rtol=0)
    short = model.encode(x[:, :1])
    log_gate = model._log_gate(short, features[:, :1])
    assert not model._relation_bias(short, log_gate, log_gate.exp()).any()
    torch.testing.assert_close(model.top1(short, features[:, :1]), prediction['logits'][:, :1, 0], atol=3e-6, rtol=0)
