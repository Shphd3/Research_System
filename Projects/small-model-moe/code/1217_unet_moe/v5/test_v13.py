from unittest.mock import patch

import pytest
import torch

import v06_cost as cost
import v06_train as train
from test_nat_gain import backbone
from test_v08_train import config
from test_v10 import spec
from v06_signals import MATCH_NAMES
from v10 import ADMISSIONS, COMBINES, V10, V13, V13_VIEWS


def fallback(view='prefix+scores', combine='pre', admission='head'):
    return dict(spec(view=view), label='fallback', combine=combine, admission=admission)


def statistics(base, view):
    width = 6 + (base.experts if 'scores' in view else 9)
    if 'match' in view:
        width += base.heads * len(MATCH_NAMES)
    return {view: (torch.zeros(width), torch.ones(width))}


def tokens():
    return torch.tensor([[2, 7, 2, 2, 9], [3, 3, 5, 3, 5]])


def corrections(arm):
    with torch.no_grad():
        arm.delta.copy_(torch.linspace(.6, 1.4, arm.delta.numel()).reshape_as(arm.delta))
        arm.B.copy_(torch.linspace(.3, 1.2, arm.B.numel()).reshape_as(arm.B))


def test_config_dispatch_and_legacy_view_contract():
    for view in V13_VIEWS:
        train.validate_config(config([spec(), fallback(view)]))
    arm = fallback()
    for fields in (dict(mode='learned'), dict(site='input'), dict(credit='expected'), dict(center=0.),
                   dict(jitter=.07), dict(view='prefix'), dict(link='unknown'), dict(offset=True),
                   dict(coefficient='unknown'), dict(admission='unknown'), dict(combine='unknown')):
        with pytest.raises(AssertionError):
            train.validate_config(config([dict(arm, **fields)]))
    for field in ('combine', 'admission'):
        with pytest.raises(AssertionError):
            train.validate_config(config([{key: value for key, value in arm.items() if key != field}]))
    with pytest.raises(AssertionError):
        train.validate_config(config([spec(view='prefix+scores+match')]))
    base = backbone('gg')
    stats = statistics(base, arm['view'])
    legacy, _ = train.build_arm(base, spec(), stats, 7)
    rng = torch.random.get_rng_state()
    model, _ = train.build_arm(base, arm, stats, 7)
    assert type(legacy) is V10 and type(model) is V13
    assert torch.equal(rng, torch.random.get_rng_state())
    state = model.state_dict()
    for name, value in legacy.state_dict().items():
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)


@pytest.mark.parametrize('combine', COMBINES)
@torch.no_grad()
def test_admission_endpoints_match_v10_and_public_with_shared_projections(combine):
    base = backbone('fg', 'stack', 'g')
    cfg = fallback(combine=combine, admission='full')
    stats = statistics(base, cfg['view'])
    legacy, _ = train.build_arm(base, spec(), stats, 7)
    model, _ = train.build_arm(base, cfg, stats, 7)
    zero, _ = train.build_arm(base, dict(cfg, admission='global'), stats, 7)
    for arm in (legacy, model, zero):
        corrections(arm)
    zero.admission_logit.fill_(-1000.)
    ctx, features = train.make_features(model, tokens(), cfg['view'], None, stats, {})
    attention = model.model.layers[-1].attn
    with patch.object(attention.q_proj, 'forward', wraps=attention.q_proj.forward) as query, \
         patch.object(attention.k_proj, 'forward', wraps=attention.k_proj.forward) as key, \
         patch.object(attention.v_proj, 'forward', wraps=attention.v_proj.forward) as value, \
         patch.object(attention.o_proj, 'forward', wraps=attention.o_proj.forward) as output:
        actual = model.predict(ctx, features)
    assert query.call_count == key.call_count == value.call_count == output.call_count == 1
    assert actual['logits'].shape == (*ctx.tokens.shape, 1, base.vocab)
    torch.testing.assert_close(actual, legacy.predict(ctx, features), atol=3e-6, rtol=0)
    torch.testing.assert_close(model.top1(ctx, features), actual['logits'].squeeze(-2), atol=0, rtol=0)
    public = zero._read(ctx.F, ctx.G, ctx.skip, zero._value(ctx))
    torch.testing.assert_close(zero.top1(ctx, features), public, atol=3e-6, rtol=0)
    assert (actual['logits'].squeeze(-2) - public).abs().max() > 1e-5


def test_half_dose_convex_attention_and_pre_softmax_are_distinct():
    public = torch.tensor([[[[0., 1.], [0., 3.]]]])
    candidate = torch.tensor([[[[1., -2.], [2., 0.]]]])
    future = torch.ones(2, 2, dtype=torch.bool).triu(1)
    base = backbone('gg')
    opts = dict(link='token', offset=1, coefficient='gate', admission='half')
    pre, post = (V13(base, 6, combine=combine, **opts) for combine in COMBINES)
    a0, a = (x.masked_fill(future, -torch.inf).softmax(-1) for x in (public, candidate))
    for dose in (0., .25, .5, .75, 1.):
        alpha = torch.full((1, 1, 2, 1), dose)
        pre_result = pre._combine_attention(public, candidate, alpha, future)
        post_result = post._combine_attention(public, candidate, alpha, future)
        torch.testing.assert_close(pre_result, ((1 - dose) * public + dose * candidate).masked_fill(future, -torch.inf).softmax(-1))
        torch.testing.assert_close(post_result, (1 - dose) * a0 + dose * a)
        torch.testing.assert_close(post_result.sum(-1), torch.ones_like(post_result[..., 0]))
        assert not pre_result[..., 0, 1].any() and not post_result[..., 0, 1].any()
        if dose == .5:
            assert not torch.allclose(pre_result, post_result)


@pytest.mark.parametrize('combine', COMBINES)
def test_causal_conditional_admission_and_checkpoint(tmp_path, combine):
    base = backbone('gg')
    cfg = fallback('prefix+prediction+match', combine, 'head')
    view = cfg['view']
    stats = statistics(base, view)
    model, opt = train.build_arm(base, cfg, stats, 7)
    gate, = (group for group in opt.param_groups if group['name'] == 'gate')
    assert gate['params'][-2] is model.admission_gate.weight and gate['params'][-1] is model.admission_gate.bias
    assert not model.admission_gate.weight.any() and not model.admission_gate.bias.any()
    corrections(model)
    x = tokens()
    changed = x.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % base.vocab
    valid = x.ne(7)

    def forward(arm, words):
        return train.predict(arm, words, view, None, stats, {})

    def advance(arm, optimizer):
        return train.train_step(arm, optimizer, lambda words: forward(arm, words), x, x.roll(-1, 1), valid, cfg['cut'])

    original, altered = (forward(model, words) for words in (x, changed))
    for key in original:
        torch.testing.assert_close(original[key][:, :3], altered[key][:, :3], atol=3e-6, rtol=0)
    update = advance(model, opt)
    assert update['admitted'] == valid.sum() and not update['skip_gain']
    assert torch.isfinite(update['loss'])
    for param in (model.B, model.delta, model.admission_gate.weight, model.admission_gate.bias):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.model.parameters())
    original, altered = (forward(model, words) for words in (x, changed))
    for key in original:
        torch.testing.assert_close(original[key][:, :3], altered[key][:, :3], atol=3e-6, rtol=0)
    train.group_clocks(opt, dict(gain=1, gate=1))
    path = tmp_path / 'mix.pt'
    torch.save(train.checkpoint_state(model, opt), path)
    saved = torch.load(path, weights_only=True)
    restored, restored_opt = train.build_arm(base, cfg, stats, 7)
    train.restore_checkpoint(restored, restored_opt, saved)
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), saved)
    torch.testing.assert_close(advance(restored, restored_opt), advance(model, opt), atol=0, rtol=0)
    train.group_clocks(restored_opt, dict(gain=2, gate=2))
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), train.checkpoint_state(model, opt))


@pytest.mark.parametrize('admission', ADMISSIONS)
def test_initial_doses_budget_and_two_key_banks(admission):
    base = backbone('gg')
    cfg = fallback(admission=admission)
    view = cfg['view']
    stats = statistics(base, view)
    legacy, _ = train.build_arm(base, spec(), stats, 7)
    model, _ = train.build_arm(base, cfg, stats, 7)
    batch, length = 2, 5
    features = torch.zeros(batch, length, model.feature_dim)
    dose = model.admission_alpha(features)
    torch.testing.assert_close(dose, torch.full((batch, base.heads, length, 1), 1. if admission == 'full' else .5))
    expected_weights = {'query': model.feature_dim, 'head': base.heads * model.feature_dim}
    weights = expected_weights[admission] if admission in expected_weights else 0
    parameters = {'full': 0, 'half': 0, 'global': 1, 'query': weights + 1, 'head': weights + base.heads}[admission]
    old, new = (train.budget(arm, length, None, view=view) for arm in (legacy, model))
    for key in ('total', 'trainable', 'nominal_active_all', 'nominal_active_top1_private', 'nominal_active_top1_public'):
        assert new[key] - old[key] == parameters
    assert new['trainable'] == sum(param.numel() for param in train.nt.trainables(model).values())
    extra = base.dim * length**2 + length * weights
    for read in ('all', 'top1'):
        for convention in ('full', 'causal'):
            stem = f'{read}_{convention}_mac_per_'
            assert new[stem + 'document'] - old[stem + 'document'] == extra
            assert new[stem + 'query'] == new[stem + 'document'] / length
    args = ([batch * length, 0, 0, 0], False, batch, length, base.dim, 4)
    cache = cost.cache_accounting(*args, sealed_budget=new)
    assert cache['full_key_banks'] == cache['selected_key_banks'] == 2
    assert cache['selected_k_cache_bytes'] == 2 * batch * length * base.dim * 4
    assert not cache['selected_public_shortcut']
    with pytest.raises(AssertionError):
        cost.cache_accounting(args[0], True, *args[2:], sealed_budget=new)
