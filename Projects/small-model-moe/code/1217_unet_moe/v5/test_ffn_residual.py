from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import ffn_credit
import ffn_residual as residual
import v06
import v06_train as train
from test_ffn_credit import reference_content_inputs
from test_nat_gain import backbone, tokens
from test_v08_train import config


def spec(adjust='native', gains='none', credit='native'):
    view = residual.FEATURE_VIEW if adjust in residual.FEATURE_ADJUSTMENTS else 'none'
    return dict(label='adapter', mode='ffn', view=view, family='residual', credit=credit, cut=.95,
                adjust=adjust, gains=gains, lr=dict.fromkeys(residual.group_names(adjust, gains), .01))


def statistics(base, x):
    model = ffn_credit.FFNCredit(base)
    raw, _ = train.raw_view(model, model.encode(x), residual.FEATURE_VIEW, None, {})
    return {residual.FEATURE_VIEW: (raw.new_zeros(raw.shape[-1]), raw.new_ones(raw.shape[-1]))}


def test_validation_and_old_dispatch():
    legacy = {key: value for key, value in spec(credit='exact').items() if key not in ('adjust', 'gains')}
    train.validate_config(config([legacy]))
    model, _ = train.build_arm(backbone('gg'), legacy, {}, 6)
    assert type(model) is ffn_credit.FFNCredit
    for adjust, gains in (('fixed', 'private'), ('native', 'none'), ('prefix', 'shared'), ('lag', 'none')):
        train.validate_config(config([spec(adjust, gains)]))
    for arm in (spec('fixed'), spec('prefix', credit='posterior'), spec('native', 'shared', 'winner'),
                dict(spec('lag'), view='none'), dict(spec(), adjust='unknown'), dict(spec(), gains='unknown'),
                dict(spec(), lr={'gate': float('inf')}), dict(spec('native', 'private'), lr={'gate': .01, 'gain': 0.}),
                dict(spec('fixed', 'shared'), lr={'gate': .01}), dict(spec(), family='bad-family'),
                dict(spec(), cut=1.), dict(spec(), extra=True)):
        with pytest.raises(AssertionError):
            train.validate_config(config([arm]))


@pytest.mark.parametrize('adjust,gains', [('fixed', 'shared'), ('native', 'private'),
                                           ('prefix', 'private'), ('lag', 'shared')])
def test_identity_true_top2_and_optimizer_checkpoint(adjust, gains):
    base = backbone('gg')
    snapshots = deepcopy(base.state_dict())
    x = tokens()[:, :8]
    stats = statistics(base, x) if adjust in residual.FEATURE_ADJUSTMENTS else {}
    cfg = spec(adjust, gains)
    rng = torch.random.get_rng_state()
    arm, opt = train.build_arm(base, cfg, stats, 6)
    assert torch.equal(rng, torch.random.get_rng_state())
    ctx, features = train.make_features(arm, x, cfg['view'], None, stats, {})
    with torch.no_grad():
        torch.testing.assert_close(arm.top1(ctx, features), base(x)['logits'], atol=0, rtol=0)
        if adjust in residual.FEATURE_ADJUSTMENTS:
            arm.correction.copy_(torch.linspace(-2., 2., arm.correction.numel()).reshape_as(arm.correction))
        arm.output_gain.copy_(torch.linspace(-.2, .5, arm.output_gain.numel()).reshape_as(arm.output_gain))
        h, values = reference_content_inputs(arm, ctx)
        scores = arm.model.layers[-1].router(arm.model.layers[-1].norm2(h))
        if adjust == 'prefix':
            scores = scores + features @ arm.correction.T
        if adjust == 'lag':
            scores[:, 1:] += features[:, :-1] @ arm.correction.T
        pred = arm.predict(ctx, features)
        torch.testing.assert_close(pred['scores'], scores)
        chosen = scores.topk(2, sorted=False).indices
        torch.testing.assert_close(pred['chosen'], chosen)
        values = values * (1 + arm.output_gain)
        picked = values.gather(-2, chosen[..., None].expand(*chosen.shape, base.dim))
        weights = scores.gather(-1, chosen).softmax(-1)
        expected = arm.model.lm_head(arm.model.final_norm(h + (picked * weights[..., None]).sum(-2)))
        torch.testing.assert_close(pred['logits'].squeeze(-2), expected, atol=2e-6, rtol=1e-6)
    valid = x.remainder(3).ne(0)
    y = x.roll(-1, 1)
    frozen = base.layers[-1].router.weight
    forward = lambda words: train.predict(arm, words, cfg['view'], None, stats, {})
    with torch.no_grad():
        prior = F.linear(arm.model.layers[-1].norm2(h), frozen)
    native = prior.topk(2, sorted=False).indices
    expected_switches = ((chosen.sort(-1).values != native.sort(-1).values).any(-1) & valid).sum()
    update = train.train_step(arm, opt, forward, x, y, valid, .95, frozen_router_weight=frozen)
    torch.testing.assert_close(update['ffn_top2_switches'], expected_switches)
    loads = torch.stack([((chosen == expert) & valid[..., None]).sum() for expert in range(base.experts)])
    torch.testing.assert_close(update['ffn_top2_load'], loads)
    assert list(cfg['lr']) == [group['name'] for group in opt.param_groups]
    assert arm.output_gain.grad.count_nonzero()
    assert all(p.grad is None for p in arm.model.parameters() if not p.requires_grad)
    saved = deepcopy(train.checkpoint_state(arm, opt))
    restored, restored_opt = train.build_arm(base, cfg, stats, 6)
    train.restore_checkpoint(restored, restored_opt, saved)
    train.group_clocks(restored_opt, dict.fromkeys(cfg['lr'], 1))
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), saved)
    torch.testing.assert_close(restored.predict(ctx, features), forward(x), atol=0, rtol=0)
    torch.testing.assert_close(base.state_dict(), snapshots, atol=0, rtol=0)


@pytest.mark.parametrize('adjust', residual.FEATURE_ADJUSTMENTS)
def test_raw_view_and_corrected_router_are_causal(adjust):
    base = backbone('gg')
    x = tokens()[:, :8]
    suffix = x.clone()
    suffix[:, 5:] = (suffix[:, 5:] + 1) % base.vocab
    stats = statistics(base, x)
    cfg = spec(adjust)
    arm, _ = train.build_arm(base, cfg, stats, 6)
    with torch.no_grad():
        arm.correction.copy_(torch.linspace(-1., 1., arm.correction.numel()).reshape_as(arm.correction))
        ctx, feat = train.make_features(arm, x, cfg['view'], None, stats, {})
        actual = arm.predict(ctx, feat)
        other = train.predict(arm, suffix, cfg['view'], None, stats, {})
        for key in ('scores', 'logits'):
            torch.testing.assert_close(actual[key][:, :5], other[key][:, :5], atol=2e-6, rtol=1e-6)
        altered = feat.clone()
        altered[:, 3, 0] += 4
        delta = arm.predict(ctx, altered)['scores'] - actual['scores']
        where = 3 + (adjust == 'lag')
        torch.testing.assert_close(delta[:, where], (4 * arm.correction[:, 0]).expand_as(delta[:, where]))
        assert delta.count_nonzero() == delta[:, where].count_nonzero()


@pytest.mark.parametrize('credit', residual.CREDITS[1:])
def test_teacher_replaces_native_gradient_and_uses_six_training_projections(credit):
    base = backbone('gg')
    arm, _ = train.build_arm(base, spec(credit=credit), {}, 6)
    x = tokens()[:, :8]
    ctx = arm.encode(x)
    y = x.roll(-1, 1)
    valid = x.remainder(3).ne(0)
    head = arm.model.lm_head
    with patch.object(head, 'forward', wraps=head.forward) as call:
        pred = arm.predict(ctx)
        assert call.call_count == 1
        native_loss, native_stats = v06.objective(pred, y, valid, 'shared')
        loss, stats = arm.objective(pred, y, valid)
        assert call.call_count == 7
    torch.testing.assert_close((loss, stats), (native_loss, native_stats), atol=0, rtol=0)
    scores = pred['scores']
    assert not pred['pair_contents'].requires_grad and not pred['residual'].requires_grad
    with torch.no_grad():
        h, values = reference_content_inputs(arm, ctx)
        pairs = torch.tensor(ffn_credit.PAIRS)
        membership = F.one_hot(pairs, base.experts).sum(1).to(scores)
        within = scores[..., pairs].softmax(-1)
        contents = (within[..., None] * values[..., pairs, :]).sum(-2)
        pair_logits = head(arm.model.final_norm(h.unsqueeze(-2) + contents))
        costs = -pair_logits.log_softmax(-1).gather(-1, y[..., None, None].expand(*y.shape, 6, 1)).squeeze(-1)
        pair_scores = scores @ membership.T
        evidence = pair_scores - costs if credit == 'posterior' else -costs
        teacher = evidence.softmax(-1)
        if credit == 'swapped':
            teacher = teacher.roll(1, -1)
        if credit == 'winner':
            teacher = F.one_hot(costs.argmin(-1), len(pairs)).to(scores)
        expected = (((pair_scores.softmax(-1) - teacher) @ membership) * valid[..., None]) / valid.sum()
    actual, logit_gradient = torch.autograd.grad(loss, (scores, pred['logits']), allow_unused=True, retain_graph=True)
    assert logit_gradient is None
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
    assert not actual[~valid].count_nonzero()
    changed = torch.where(valid, y, (y + 1) % base.vocab)
    other, _ = arm.objective(pred, changed, valid)
    changed_gradient, = torch.autograd.grad(other, scores)
    torch.testing.assert_close(changed_gradient, actual, atol=0, rtol=0)
    with patch('ffn_residual.pair_contents') as contents, patch.object(head, 'forward', wraps=head.forward) as call:
        torch.testing.assert_close(arm.top1(ctx), pred['logits'].squeeze(-2), atol=0, rtol=0)
        arm.eval().predict(ctx)
        contents.assert_not_called()
        assert call.call_count == 2


def test_budget_counts_correction_active_private_gains_and_training_only_heads():
    base = backbone('gg')
    length, width = 8, 10
    stats = {residual.FEATURE_VIEW: (torch.zeros(width), torch.ones(width))}
    ordinary, _ = train.build_arm(base, spec(), {}, 6)
    corrected, _ = train.build_arm(base, spec('prefix', 'private'), stats, 6)
    teacher, _ = train.build_arm(base, spec(credit='likelihood'), {}, 6)
    before = train.budget(ordinary, length, None)
    after = train.budget(corrected, length, None, view=residual.FEATURE_VIEW)
    surrogate = train.budget(teacher, length, None)
    correction = width * base.experts
    assert after['trainable'] == correction + base.experts * base.dim
    for key in ('nominal_active_all', 'nominal_active_top1_private', 'nominal_active_top1_public'):
        assert after[key] - before[key] == correction + base.topk * base.dim
    for layout in ('full', 'causal'):
        for path in ('all', 'top1'):
            key = f'{path}_{layout}_mac_per_document'
            assert after[key] - before[key] == length * correction
            assert surrogate[key] - before[key] == (6 * length * base.dim * base.vocab if path == 'all' else 0)
    assert f'Excluded post-w2 channel multiplications per document: {length * base.experts * base.dim}.' in after['scope']
