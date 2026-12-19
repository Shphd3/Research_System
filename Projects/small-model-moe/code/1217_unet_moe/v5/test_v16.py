from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import v06_train as train
import v15_nested as reference
from test_nat_gain import backbone
from test_v08_train import config
from test_v10 import stats
from test_v15 import spec15
from v10 import COMPATIBILITIES, PARTITIONS, QUERY_POWERS, V15, V16, VIEWS


def spec16(partition, compatibility='relative', power=2, view='prefix+scores'):
    return dict(spec15(compatibility, power, view), partition=partition)


def attention_inputs(model, seed=14):
    rng = torch.Generator().manual_seed(seed)
    words = torch.randint(model.model.vocab, (2, 6), generator=rng)
    features = torch.randn(2, 6, model.feature_dim, generator=rng)
    return words, features


def test_v16_schema_accepts_partitions_and_retains_v15_constraints():
    for partition in PARTITIONS:
        for compatibility in COMPATIBILITIES:
            for power in QUERY_POWERS:
                for view in VIEWS:
                    train.validate_config(config([spec16(partition, compatibility, power, view)]))
    cfg = spec16('old_soft')
    for change in (dict(partition='hard'), dict(partition=None), dict(query_power=True), dict(compatibility='bad'),
                   dict(link='local'), dict(offset=2), dict(coefficient='fixed'), dict(site='input'),
                   dict(mode='learned'), dict(view='prefix+scores+match'), dict(binding='self')):
        with pytest.raises(AssertionError):
            train.validate_config(config([dict(cfg, **change)]))
    for key in ('compatibility', 'query_power'):
        with pytest.raises(AssertionError):
            train.validate_config(config([{k: v for k, v in cfg.items() if k != key}]))


@pytest.mark.parametrize('partition', PARTITIONS)
def test_init_optimizer_and_forward_budget_match_contract(partition):
    base = backbone('gg')
    view, length = 'prefix+scores', 6
    calibration = stats(view)
    old_cfg = spec15('relative', 2)
    rng = torch.random.get_rng_state()
    prior, prior_opt = train.build_arm(base, old_cfg, calibration, 7)
    model, opt = train.build_arm(base, dict(old_cfg, partition=partition), calibration, 7)
    assert type(prior) is V15 and type(model) is V16 and model.partition == partition
    assert torch.equal(torch.random.get_rng_state(), rng)
    train.assert_checkpoint_equal(train.checkpoint_state(model, opt), train.checkpoint_state(prior, prior_opt))
    torch.testing.assert_close(model.state_dict(), prior.state_dict(), atol=0, rtol=0)
    before, after = (train.budget(arm, length, None, view=view) for arm in (prior, model))
    for key in ('total', 'trainable', 'nominal_active_all', 'nominal_active_top1_private', 'nominal_active_top1_public'):
        assert after[key] == before[key]
    assert after['top1_k_cache_elements_per_document'] == 2 * length * base.dim
    group_mac = 0 if partition == 'flat' else 4 * base.heads * length**2 * base.experts
    for read in ('all', 'top1'):
        for layout in ('full', 'causal'):
            stem = f'{read}_{layout}_mac_per_'
            assert after[stem + 'document'] - before[stem + 'document'] == base.dim * length**2 + group_mac
            assert after[stem + 'query'] == after[stem + 'document'] / length
    words, features = attention_inputs(model)
    ctx = model.encode(words)
    with torch.no_grad():
        torch.testing.assert_close(model.predict(ctx, features), prior.predict(ctx, features), atol=5e-6, rtol=0)


@pytest.mark.parametrize('partition', PARTITIONS)
@torch.no_grad()
def test_causal_paths_and_one_finish_with_nonzero_bias(partition):
    model = V16(backbone('gg'), 6, compatibility='relative', query_power=2, partition=partition).eval()
    prior = V15(model.model, 6, compatibility='relative', query_power=2).eval()
    model.delta.mul_(.7)
    model.B.copy_(torch.linspace(-.3, .4, model.B.numel()).reshape_as(model.B))
    model.D.fill_(.8)
    prior.load_state_dict(model.state_dict(), strict=True)
    words, features = attention_inputs(model)
    ctx = model.encode(words)
    with patch.object(model, '_query', wraps=model._query) as query, \
         patch.object(model, '_key', wraps=model._key) as key, \
         patch.object(model, '_value', wraps=model._value) as value, \
         patch.object(model, '_finish', wraps=model._finish) as finish:
        prediction = model.predict(ctx, features)
    assert query.call_count == key.call_count == value.call_count == finish.call_count == 1
    public, private = model._attention_paths(ctx, prediction['log_gate'])
    want_public, want_private, v, _ = reference.attention_paths(prior, ctx, features)
    torch.testing.assert_close((public, private), (want_public, want_private), atol=0, rtol=0)
    attention = model._partition_attention(ctx, public, private)
    for weights in (public, private, attention):
        assert not weights.triu(1).any()
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
    if partition == 'flat':
        torch.testing.assert_close(prediction, prior.predict(ctx, features), atol=5e-6, rtol=0)
    if partition in ('old', 'old_soft'):
        g = reference.memberships(prior, ctx, prediction['log_gate'], partition, None, None)
        expected = prior._finish(ctx.skip, reference.nested(public, private, g) @ v)
        torch.testing.assert_close(prediction['logits'].squeeze(-2), expected, atol=5e-6, rtol=0)
    suffix, changed_features = attention_inputs(model, seed=28)
    changed = torch.cat((words[:, :3], suffix[:, 3:]), dim=1)
    raw = torch.cat((features[:, :3], changed_features[:, 3:]), dim=1)
    for tokens, inputs in ((changed, raw), (words[:, :3], features[:, :3])):
        other = model.predict(model.encode(tokens), inputs)
        torch.testing.assert_close(prediction['logits'][:, :3], other['logits'][:, :3], atol=5e-6, rtol=0)


def test_shuffle_is_seeded_per_token_and_preserves_soft_membership_entropy():
    base = backbone('gg')
    models = [V16(base, 6, compatibility='off', query_power=1, partition='shuffle', seed=i) for i in (1, 27)]
    first, second = models
    expected = torch.randint(base.experts, (base.vocab,), generator=torch.Generator().manual_seed(121716))
    for model in models:
        torch.testing.assert_close(model.partition_offsets, expected, atol=0, rtol=0)
        assert 'partition_offsets' not in model.state_dict()
    scores = torch.arange(3 * base.experts, dtype=torch.float32).reshape(1, 3, -1).requires_grad_()
    ctx = SimpleNamespace(tokens=torch.tensor([[2, 7, 2]]), scores=scores)
    a, b = (model._memberships(ctx) for model in models)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    soft = scores.detach().softmax(-1)
    wanted = torch.stack([row.roll(int(expected[token])) for row, token in zip(soft[0], ctx.tokens[0], strict=True)])[None]
    torch.testing.assert_close(a, wanted, atol=0, rtol=0)
    for g in (a, b):
        assert not g.requires_grad
        torch.testing.assert_close(-(g * g.log()).sum(-1), -(soft * soft.log()).sum(-1))


@pytest.mark.parametrize('hard', [True, False])
def test_grouped_read_matches_reference_and_gradients(hard):
    p0 = torch.tensor([.54, .30, .16], dtype=torch.float64).reshape(1, 1, 1, 3).requires_grad_()
    p1 = torch.tensor([.13, .32, .55], dtype=torch.float64).reshape_as(p0).requires_grad_()
    g = F.one_hot(torch.tensor([[0, 0, 1]]), 4).double()
    if not hard:
        g = .8 * g + .05
    actual = V16._nested_attention(p0, p1, g)
    expected = reference.nested(p0, p1, g)
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=0)
    if hard:
        torch.testing.assert_close(actual @ g[:, None], p0 @ g[:, None], atol=1e-14, rtol=0)
    a = torch.autograd.grad(actual[..., 0].sum(), (p0, p1))
    b = torch.autograd.grad(expected[..., 0].sum(), (p0, p1))
    torch.testing.assert_close(a, b, atol=1e-13, rtol=0)


def test_underflow_and_empty_groups_have_finite_backward():
    public = torch.tensor([[[[.2, .4, .1, .3]]]], requires_grad=True)
    tiny = torch.finfo(torch.float32).tiny
    private = torch.tensor([[[[tiny / 2, 0., .75, .25]]]], requires_grad=True)
    groups = F.one_hot(torch.tensor([[0, 0, 1, 1]]), 4).float()
    attention = V16._nested_attention(public, private, groups)
    torch.testing.assert_close(attention.flatten(), torch.tensor([.2, .4, .3, .1]))
    attention[..., 2].sum().backward()
    assert all(torch.isfinite(x.grad).all() for x in (public, private))


def test_shrink_matches_feasible_movement_and_only_live_ratio_backpropagates():
    base = backbone('gg')
    stop, live = (V16(base, 6, compatibility='off', query_power=1, partition=method)
                  for method in ('shrink', 'shrink_grad'))
    public = torch.tensor([[[[.5, .3, .2]]]], dtype=torch.float64)
    private = torch.tensor([[[[.15, .25, .6]]]], dtype=torch.float64, requires_grad=True)
    scores = torch.log(torch.tensor([[[.85, .05, .05, .05], [.85, .05, .05, .05], [.05, .85, .05, .05]]],
                                    dtype=torch.float64))
    ctx = SimpleNamespace(scores=scores)
    nested = V16._nested_attention(public, private, scores.softmax(-1))
    target_tv = reference.tv(nested, private)
    assert ((0 < target_tv) & (target_tv < reference.tv(public, private))).all()
    a, b = (model._partition_attention(ctx, public, private) for model in (stop, live))
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(reference.tv(a, private), target_tv)
    frozen = torch.autograd.grad(a[..., 0].sum(), private)[0]
    full = torch.autograd.grad(b[..., 0].sum(), private)[0]
    assert torch.isfinite(full).all() and not torch.allclose(frozen, full)
    near = (public + public.new_tensor([1e-8, -1e-8, 0.])).requires_grad_()
    for model in (stop, live):
        output = model._partition_attention(ctx, public, near)
        torch.testing.assert_close(output, near, atol=0, rtol=0)
        grad, = torch.autograd.grad(output.sum(), near)
        torch.testing.assert_close(grad, torch.ones_like(near))


def test_existing_trainer_updates_v16_parameters():
    cfg = spec16('old_soft')
    model, opt = train.build_arm(backbone('gg'), cfg, stats(cfg['view']), 7)
    words, features = attention_inputs(model)
    ctx = model.encode(words)
    update = train.train_step(model, opt, lambda _: model.predict(ctx, features), words, words.roll(-1, dims=1),
                              torch.ones_like(words, dtype=torch.bool), cfg['cut'])
    assert torch.isfinite(update['loss']) and torch.isfinite(update['norm'])
    assert int(update['admitted']) == words.numel() and not update['skip_gain']
    train.group_clocks(opt, dict(gain=1, gate=1))
