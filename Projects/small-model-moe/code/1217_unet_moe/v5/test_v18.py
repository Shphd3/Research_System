import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import v06_train as train
import v10
from test_nat_gain import backbone
from test_v08_train import config
from test_v10 import stats
from test_v15 import spec15
from v06_cost import profile_call
from v06_report import rank_variants


@pytest.fixture(scope='module')
def base():
    return backbone('gg').eval()


def spec(route):
    return dict(spec15('relative', 2), pair_route=route)


def inputs(model):
    words = torch.tensor([[2, 7, 2, 2, 9, 7], [3, 3, 5, 3, 5, 3]])
    generator = torch.Generator().manual_seed(61)
    return words, torch.randn((*words.shape, model.feature_dim), generator=generator)


@torch.no_grad()
def corrections(model):
    for param, lo, hi in ((model.B, -.7, .9), (model.D, .4, 1.5)):
        param.copy_(torch.linspace(lo, hi, param.numel()).reshape_as(param))


def test_schema_and_selection_preserve_pair_route():
    for route in v10.PAIR_ROUTES:
        for view in v10.VIEWS:
            train.validate_config(config([dict(spec(route), view=view)]))
    cfg = spec('match')
    for change in (dict(pair_route='bad'), dict(pair_route=None), dict(compatibility='past'),
                   dict(query_power=1), dict(query_power=2.), dict(offset=True), dict(offset=2),
                   dict(link='token'), dict(coefficient='fixed'), dict(contrast='constant')):
        with pytest.raises(AssertionError):
            train.validate_config(config([dict(cfg, **change)]))
    arms = [dict(cfg, label='match'), dict(cfg, label='admit', pair_route='admit')]
    rows = [dict(arm=arm['label'], model='dev', step=step, bucket=bucket, top1_nll=1. + i, uniform_nll=1. + i)
            for i, arm in enumerate(arms) for step in (96, 128) for bucket in ('all', 'tail')]
    _, selected = rank_variants(arms, rows)
    assert selected == arms[:1] and selected[0]['pair_route'] == 'match'


@pytest.mark.parametrize('route', v10.PAIR_ROUTES)
@torch.no_grad()
def test_initial_public_and_locked_vd_parity(base, route):
    cfg = spec(route)
    calibration = stats(cfg['view'])
    vd, _ = train.build_arm(base, spec15('relative', 2), calibration, 7)
    model, optimizer = train.build_arm(base, cfg, calibration, 7)
    assert type(model) is v10.V18 and model.theta.shape == (v10.ROUTES,) and not model.theta.any()
    assert model.state_dict().keys() - vd.state_dict().keys() == {'theta'}
    gate, = (group for group in optimizer.param_groups if group['name'] == 'gate')
    assert gate['params'][-1] is model.theta
    words, features = inputs(model)
    ctx = model.encode(words)
    start = model.predict(ctx, features)
    torch.testing.assert_close(start, vd.predict(ctx, features), atol=0, rtol=0)
    torch.testing.assert_close(start['logits'].squeeze(-2), base(words)['logits'], atol=3e-6, rtol=0)
    corrections(model)
    model.delta.mul_(.85)
    vd.load_state_dict({key: value for key, value in model.state_dict().items() if key != 'theta'}, strict=True)
    torch.testing.assert_close(model.predict(ctx, features), vd.predict(ctx, features), atol=5e-6, rtol=0)
    for name in ('total', 'trainable', 'nominal_active_all', 'nominal_active_top1_private', 'nominal_active_top1_public'):
        assert train.budget(model, 6, None)[name] - train.budget(vd, 6, None)[name] == v10.ROUTES


@pytest.mark.parametrize('route', v10.PAIR_ROUTES)
def test_manual_pairs_mass_and_gradient(base, route):
    model = v10.V18(base, 6, compatibility='relative', query_power=2, pair_route=route, p0=.4)
    words, features = inputs(model)
    corrections(model)
    with torch.no_grad():
        model.theta.copy_(torch.tensor([.4, -.7, .2, .8]))
        model.gate.weight.copy_(torch.linspace(-.2, .3, model.gate.weight.numel()).reshape_as(model.gate.weight))
    ctx = model.encode(words)
    log_gate = model._log_gate(ctx, features)
    qlog = 2 * log_gate - log_gate.new_tensor([.4, .2, .2, .2]).log()
    actual = model._relation_bias(ctx, log_gate, log_gate.exp())
    with torch.no_grad():
        query = model.model.final_norm(ctx.skip)
        readout = model.model.lm_head.weight
        expected = torch.zeros_like(actual)
        signals = actual.new_zeros(words.shape[0], words.shape[1], words.shape[1])

        def relation(i, j):
            if i < 0 or j < 1:
                return actual.new_zeros(len(words))
            return F.cosine_similarity(ctx.G[:, i], ctx.G[:, j - 1], dim=-1, eps=1e-12)

        for i in range(words.shape[1]):
            for j in range(1, words.shape[1]):
                row = readout[words[:, j]]
                current, past = (math.sqrt(base.dim) * F.cosine_similarity(query[:, k], row, dim=-1, eps=1e-12)
                                 for k in (i, j - 1))
                delta = current - past
                evidence = relation(i, j)
                z = dict(match=4 * evidence, lag=4 * relation(i, j - 1),
                         word=(words[:, i] == words[:, j - 1]).to(evidence), constant=torch.ones_like(evidence),
                         change=delta, past=past, wrong=4 * relation(i - 1, j),
                         admit=4 * evidence, admit_change=delta)[route]
                signals[:, i, j] = z
                weights = qlog[:, i].exp()
                if route in v10.PAIR_ADMISSIONS:
                    scale = 1 + (z * (qlog[:, i].softmax(-1) * model.theta).sum(-1)).tanh()
                    alpha = weights * scale[:, None]
                else:
                    relative = (qlog[:, i] + z[:, None] * model.theta).softmax(-1)
                    alpha = relative * weights.sum(-1, keepdim=True)
                expected[:, :, i, j] = evidence[:, None] * (alpha @ model.B + (alpha @ model.D) * delta[:, None])
        torch.testing.assert_close(actual, expected, atol=5e-6, rtol=0)
        assert not actual[..., 0].any()
        if route not in v10.PAIR_ADMISSIONS:
            alpha = model._pair_coefficients(qlog, signals)
            mass = qlog.exp().sum(-1, keepdim=True).expand_as(alpha[..., 0])
            torch.testing.assert_close(alpha.sum(-1), mass)
    pred = model.predict(ctx, features)
    target = (words + 1) % base.vocab
    loss, _ = model.objective(pred, target, torch.ones_like(words, dtype=torch.bool))
    loss.backward()
    for param in (model.gate.weight, model.gate.bias, model.theta, model.B, model.D):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    assert all(param.grad is None for param in model.model.parameters())


@pytest.mark.parametrize('route', v10.PAIR_ROUTES)
@torch.no_grad()
def test_prefix_mask_single_read_and_dense_mac(base, route):
    model = v10.V18(base, 6, compatibility='relative', query_power=2, pair_route=route).eval()
    vd = v10.V15(base, 6, compatibility='relative', query_power=2).eval()
    corrections(model)
    model.theta.copy_(torch.tensor([-.3, .6, 1., .2]))
    words, features = inputs(model)
    ctx = model.encode(words)
    with patch('v10.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as read, \
         patch.object(model, '_token_energy', wraps=model._token_energy) as energy, \
         patch.object(model, '_value', wraps=model._value) as value, \
         patch.object(model.model.lm_head, 'forward', wraps=model.model.lm_head.forward) as head:
        pred = model.predict(ctx, features)
    assert read.call_count == energy.call_count == value.call_count == head.call_count == 1
    mask = read.call_args.kwargs['attn_mask']
    assert torch.equal(mask.isneginf(), torch.ones_like(mask, dtype=torch.bool).triu(1))
    assert not mask[..., 0].any()
    changed, raw = words.clone(), features.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % base.vocab
    raw[:, 3:] = -raw[:, 3:]
    for x, f in ((changed, raw), (words[:, :3], features[:, :3]), (words[:, :1], features[:, :1])):
        other = model.predict(model.encode(x), f)
        for key in pred:
            torch.testing.assert_close(other[key][:, :3], pred[key][:, :min(x.shape[1], 3)], atol=5e-6, rtol=0)
    torch.testing.assert_close(model.top1(ctx, features), pred['logits'].squeeze(-2), atol=0, rtol=0)
    length = words.shape[1]
    before, after = (train.budget(arm, length, None) for arm in (vd, model))
    extra = (length**2 - length) * (model.B.numel() + model.D.numel())
    if route in v10.PAIR_ADMISSIONS:
        extra += length * v10.ROUTES
    for read in ('all', 'top1'):
        for layout in ('full', 'causal'):
            key = f'{read}_{layout}_mac_per_document'
            assert after[key] - before[key] == extra
    assert before['top1_k_cache_elements_per_document'] == after['top1_k_cache_elements_per_document']
    log_gate = pred['log_gate']
    counts = [profile_call(lambda: arm._relation_bias(ctx, log_gate, log_gate.exp()))[1]['flops']
              for arm in (vd, model)]
    assert counts[1] - counts[0] == 2 * len(words) * extra
