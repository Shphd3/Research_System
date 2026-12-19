import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import v06_train as train
from test_nat_gain import backbone, tokens
from test_v08_train import config, extended
from v07 import V07
from v10 import COEFFICIENTS, LINKS, OFFSETS, V10, VIEWS


def fused(view='prefix+scores'):
    return extended('fused', view=view, center=1., jitter=0., gate_std=.6,
                    lr={'gain': .01, 'gate': .02})


def spec(link='token', offset=1, coefficient='gate', view='prefix+scores'):
    return dict(fused(view), label='linked', link=link, offset=offset, coefficient=coefficient)


def stats(view):
    width = 10 if view == 'prefix+scores' else 15
    return {view: (torch.zeros(width), torch.ones(width))}


def test_config_and_legacy_model_dispatch():
    legacy = fused()
    arm = spec()
    train.validate_config(config([legacy, arm]))
    train.validate_config(config([spec('learned', 2, 'fixed', 'prefix+prediction')]))
    for fields in (dict(mode='learned'), dict(site='input'), dict(credit='expected'),
                   dict(center=0.), dict(jitter=.07), dict(view='prefix'), dict(link='unknown'),
                   dict(offset=-1), dict(offset=3), dict(offset=True), dict(coefficient='unknown')):
        with pytest.raises(AssertionError):
            train.validate_config(config([dict(arm, **fields)]))
    with pytest.raises(AssertionError):
        train.validate_config(config([{key: value for key, value in arm.items() if key != 'link'}]))
    model, _ = train.build_arm(backbone('gg'), legacy, stats(legacy['view']), 7)
    assert type(model) is V07


@pytest.mark.parametrize('link', LINKS)
@pytest.mark.parametrize('offset', OFFSETS)
@pytest.mark.parametrize('coefficient', COEFFICIENTS)
def test_causal_bias_matches_dense_oracle(link, offset, coefficient):
    arm = V10(backbone('gg'), 6, link=link, offset=offset, coefficient=coefficient)
    x = torch.tensor([[2, 7, 2, 2, 9], [3, 3, 5, 3, 5]])
    raw = torch.randn((*x.shape, 6), generator=torch.Generator().manual_seed(20))
    ctx = arm.encode(x)
    with torch.no_grad():
        arm.delta.copy_(torch.linspace(.3, 1.7, arm.delta.numel()).reshape_as(arm.delta))
        arm.B.copy_(torch.linspace(-.8, 1.2, arm.B.numel()).reshape_as(arm.B))
        arm.gate.weight.copy_(torch.linspace(-.3, .2, arm.gate.weight.numel()).reshape_as(arm.gate.weight))
        pi = arm.gate(raw).log_softmax(-1).exp()
        relation = torch.zeros(len(x), x.shape[1], x.shape[1])
        if link != 'token':
            vectors = {'context': ctx.G, 'local': ctx.F, 'score': ctx.scores - ctx.scores.mean(-1, keepdim=True),
                       'learned': pi}[link]
        for i in range(x.shape[1]):
            for j in range(offset, x.shape[1]):
                anchor = j - offset
                relation[:, i, j] = (x[:, i] == x[:, anchor] if link == 'token' else
                                     F.cosine_similarity(vectors[:, i], vectors[:, anchor], dim=-1, eps=1e-12))
        torch.testing.assert_close(arm.relation(ctx, pi).float(), relation, atol=2e-7, rtol=0)
        beta = sum(pi[..., r:r+1] * arm.B[r] for r in range(4)) if coefficient == 'gate' else arm.B[0]
        q_gain, k_gain = (1 + pi @ (arm._gains() - 1)).chunk(2, dim=-1)
        q = arm._rotary(arm._heads(arm._query(ctx.F, ctx.G) * q_gain))
        k = arm._rotary(arm._heads(arm._key(ctx.G) * k_gain))
        bias = beta.expand(*x.shape, -1).transpose(1, 2).unsqueeze(-1) * relation[:, None]
        future = torch.ones_like(relation[0], dtype=torch.bool).triu(1)
        mask = bias.masked_fill(future, -torch.inf)
        dense = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1]) + mask
        expected = arm._finish(ctx.skip, dense.softmax(-1) @ arm._value(ctx))
        with patch('v10.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as read, \
             patch.object(arm.model.layers[-1].attn.v_proj, 'forward',
                          wraps=arm.model.layers[-1].attn.v_proj.forward) as value:
            pred = arm.predict(ctx, raw)
        assert read.call_count == value.call_count == 1
        torch.testing.assert_close(read.call_args.args[:2], (q, k), atol=0, rtol=0)
        torch.testing.assert_close(read.call_args.kwargs['attn_mask'], mask, atol=2e-7, rtol=0)
        assert set(pred) == {'logits', 'log_gate'}
        torch.testing.assert_close(pred['logits'].squeeze(-2), expected, atol=2e-6, rtol=0)
        torch.testing.assert_close(arm.top1(ctx, raw), pred['logits'].squeeze(-2), atol=0, rtol=0)
        if offset == 2:
            short = arm.encode(x[:, :1])
            assert not arm.relation(short, pi[:, :1]).any()


@pytest.mark.parametrize('view', VIEWS)
def test_zero_coefficient_and_public_features_match_v07(view):
    base, statistics = backbone('fg', 'stack', 'g'), stats(view)
    ref, _ = train.build_arm(base, fused(view), statistics, 7)
    rng = torch.random.get_rng_state()
    arm, _ = train.build_arm(base, spec('context', view=view), statistics, 7)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not arm.B.any()
    x = tokens()[:, :9]
    with torch.no_grad():
        for key, expected in ref.state_dict().items():
            torch.testing.assert_close(arm.state_dict()[key], expected, atol=0, rtol=0)
        ctx, features = train.make_features(arm, x, view, None, statistics, {})
        arm.B.fill_(2.)
        _, biased_features = train.make_features(arm, x, view, None, statistics, {})
        torch.testing.assert_close(features, biased_features, atol=0, rtol=0)
        arm.B.zero_()
        for delta in (torch.ones_like(arm.delta), torch.linspace(.4, 1.6, arm.delta.numel()).reshape_as(arm.delta)):
            arm.delta.copy_(delta)
            ref.delta.copy_(delta)
            actual, expected = arm.predict(ctx, features), ref.predict(ctx, features)
            torch.testing.assert_close(actual['log_gate'], expected['log_gate'], atol=0, rtol=0)
            torch.testing.assert_close(actual['logits'], expected['logits'], atol=2e-6, rtol=0)


@pytest.mark.parametrize('link', LINKS)
def test_suffix_cannot_change_prefix_predictions(link):
    base, view = backbone('gg'), 'prefix+prediction'
    statistics = stats(view)
    arm, _ = train.build_arm(base, spec(link, view=view), statistics, 7)
    x = tokens()[:, :9]
    changed = x.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % base.vocab
    with torch.no_grad():
        arm.delta.mul_(.7)
        arm.B.copy_(torch.linspace(-1., 1., arm.B.numel()).reshape_as(arm.B))
        original, altered = (train.predict(arm, words, view, None, statistics, {}) for words in (x, changed))
    for key in ('logits', 'log_gate'):
        torch.testing.assert_close(original[key][:, :5], altered[key][:, :5], atol=2e-6, rtol=0)


def test_fixed_learned_link_backpropagates_through_both_sequence_views():
    arm = V10(backbone('gg'), 6, link='learned', offset=1, coefficient='fixed')
    ctx = arm.encode(torch.tensor([[2, 7, 2, 2]]))
    raw = torch.zeros((*ctx.tokens.shape, 6))
    with torch.no_grad():
        raw[0, 3, 0] = 1.
        arm.gate.weight[1, 0] = 1.
        arm.B.fill_(.8)
    pred = arm.predict(ctx, raw)
    grad, = torch.autograd.grad(pred['logits'][0, 3, 0, 0], pred['log_gate'])
    # Identity gains and fixed beta isolate the learned relation gradient.
    assert grad[0, 3].abs().sum() > 0 and grad[0, :3].abs().sum() > 0


@pytest.mark.parametrize('link', LINKS)
@pytest.mark.parametrize('coefficient', COEFFICIENTS)
def test_budget_matches_executed_shapes(link, coefficient):
    base, view, length = backbone('gg'), 'prefix+prediction', 9
    statistics = stats(view)
    ref, _ = train.build_arm(base, fused(view), statistics, 7)
    arm, opt = train.build_arm(base, spec(link, coefficient=coefficient, view=view), statistics, 7)
    gain_group, = (group for group in opt.param_groups if group['name'] == 'gain')
    assert gain_group['params'][1] is arm.B and gain_group['lr'] == .01
    old, new = (train.budget(model, length, None, view=view) for model in (ref, arm))
    assert new.keys() == old.keys()
    parameters = base.heads * (4 if coefficient == 'gate' else 1)
    assert arm.B.numel() == parameters
    for key in ('total', 'trainable', 'nominal_active_all', 'nominal_active_top1_private', 'nominal_active_top1_public'):
        assert new[key] - old[key] == parameters
    width = {'token': 0, 'context': base.dim, 'local': base.dim, 'score': base.experts, 'learned': 4}[link]
    extra = length**2 * width + (length * parameters if coefficient == 'gate' else 0)
    causal_extra = extra + base.dim * length * (length - 1)
    for path in ('all', 'top1'):
        for layout, delta in (('full', extra), ('causal', causal_extra)):
            stem = f'{path}_{layout}_mac_per_'
            assert new[stem + 'document'] - old[stem + 'document'] == delta
            assert new[stem + 'query'] == new[stem + 'document'] / length
    assert f'Excluded token equality comparisons per document: {length**2 if link == "token" else 0}.' in new['scope']


def test_adam_step_and_checkpoint_round_trip(tmp_path):
    cfg = spec('token')
    view = cfg['view']
    base, statistics = backbone('gg'), stats(view)
    arm, opt = train.build_arm(base, cfg, statistics, 7)
    x = torch.tensor([[2, 7, 2, 2, 9], [3, 3, 5, 3, 5]])
    y = x.roll(-1, dims=1)
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[:, 1] = False

    def forward(model, words):
        return train.predict(model, words, view, None, statistics, {})

    def advance(model, optimizer):
        return train.train_step(model, optimizer, lambda words: forward(model, words), x, y, valid, cfg['cut'])

    first = advance(arm, opt)
    assert first['admitted'] == valid.sum() and not first['skip_gain']
    assert arm.B.grad.abs().sum() > 0 and arm.B.any()
    assert all(p.grad is None for p in arm.model.parameters())
    train.group_clocks(opt, dict(gain=1, gate=1))
    path = tmp_path / 'mix.pt'
    torch.save(train.checkpoint_state(arm, opt), path)
    saved = torch.load(path, weights_only=True)
    assert saved['weights'].keys() == {'B', 'delta', 'gate.weight', 'gate.bias'}
    restored, restored_opt = train.build_arm(base, cfg, statistics, 7)
    train.restore_checkpoint(restored, restored_opt, saved)
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), saved)
    torch.testing.assert_close(forward(restored, x), forward(arm, x), atol=0, rtol=0)
    torch.testing.assert_close(advance(restored, restored_opt), advance(arm, opt), atol=0, rtol=0)
    train.group_clocks(restored_opt, dict(gain=2, gate=2))
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), train.checkpoint_state(arm, opt))
