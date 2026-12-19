from itertools import combinations
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import v06
from ffn_credit import CREDITS, FFNCredit
from test_nat_gain import BACKBONES, backbone, tokens


@pytest.mark.parametrize('match,coupling,condition', BACKBONES)
def test_every_policy_preserves_native_logits_and_causal_context(match, coupling, condition):
    base = backbone(match, coupling, condition)
    x = tokens()[:, :8]
    changed = x.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % base.vocab
    with torch.no_grad():
        native = base(x, trace=True)
    scores = native['scores'][:, :, -1]
    for credit in CREDITS:
        arm = FFNCredit(base, credit).train()
        ctx = arm.encode(x)
        other = arm.encode(changed)
        for name, value in vars(ctx).items():
            assert not value.requires_grad
            torch.testing.assert_close(value[:, :5], getattr(other, name)[:, :5], atol=0, rtol=0)
        pred = arm.predict(ctx)
        assert pred['log_gate'] is None and pred['logits'].dtype == torch.float32
        torch.testing.assert_close(pred['logits'].squeeze(-2), native['logits'], atol=0, rtol=0)
        torch.testing.assert_close(pred['scores'], scores, atol=0, rtol=0)
        assert torch.equal(pred['chosen'], scores.topk(2, sorted=False).indices)
        torch.testing.assert_close(arm.top1(ctx), native['logits'], atol=0, rtol=0)
        torch.testing.assert_close(arm.top1(other)[:, :5], native['logits'][:, :5], atol=0, rtol=0)


def test_only_existing_router_weight_is_trainable_and_deployed():
    base = backbone('fg', 'stack', 'g')
    arm = FFNCredit(base, 'exact').train()
    trainable, = [(name, p) for name, p in arm.named_parameters() if p.requires_grad]
    weight = arm.model.layers[-1].router.weight
    assert trainable[0] == 'model.layers.2.router.weight' and trainable[1] is weight
    group, = arm.optimizer_groups()
    assert group['name'] == 'gate' and len(group['params']) == 1 and group['params'][0] is weight
    assert arm.delta is arm.gate is arm.linear is None
    assert arm.model.state_dict().keys() == base.state_dict().keys()
    x = tokens()[:, :8]
    ctx = arm.encode(x)
    pred = arm.predict(ctx)
    y = x.roll(-1, 1)
    loss, _ = arm.objective(pred, y, torch.ones_like(x, dtype=torch.bool))
    opt = torch.optim.SGD(arm.optimizer_groups(), lr=.2)
    loss.backward()
    assert weight.grad.count_nonzero()
    opt.step()
    with torch.no_grad():
        assert not torch.equal(weight, base.layers[-1].router.weight)
        base.layers[-1].router.weight.copy_(weight)
        torch.testing.assert_close(arm.top1(ctx), base(x)['logits'], atol=0, rtol=0)


def reference_content_inputs(arm, ctx):
    """Capture the attention residual and native expert outputs before mixing."""
    model = arm.model
    layer = model.layers[-1]
    q = arm._rotary(arm._heads(arm._query(ctx.F, ctx.G)))
    k = arm._rotary(arm._heads(arm._key(ctx.G)))
    read = F.scaled_dot_product_attention(q, k, arm._value(ctx), is_causal=True)
    residual = ctx.skip + layer.attn.o_proj(read.transpose(1, 2).reshape_as(ctx.skip))
    normalized = layer.norm2(residual)
    values = torch.stack([F.gelu(normalized @ w1) @ w2
                          for w1, w2 in zip(layer.expert_w1, layer.expert_w2, strict=True)], dim=-2)
    return residual, values


@pytest.mark.parametrize('credit', CREDITS)
def test_closed_form_score_gradients_and_masked_targets(credit):
    base = backbone('gg')
    arm = FFNCredit(base, credit)
    control = FFNCredit(base, 'native')
    x = tokens()[:, :8]
    target = x.roll(-1, 1)
    valid = x.remainder(3) != 0
    ctx = arm.encode(x)
    pred, native = arm.predict(ctx), control.predict(ctx)
    loss, stats = arm.objective(pred, target, valid)
    baseline, native_stats = v06.objective(native, target, valid, 'shared')
    torch.testing.assert_close((loss, stats), (baseline, native_stats), atol=0, rtol=0)
    expected, = torch.autograd.grad(baseline, native['scores'])
    with torch.no_grad():
        residual, values = reference_content_inputs(arm, ctx)
        z = pred['scores'].detach()
        pairs = torch.tensor(list(combinations(range(4), 2)))
        membership = F.one_hot(pairs, 4).sum(1).to(z)
        within = z[..., pairs].softmax(-1)
        pair_prior = (z @ membership.T).softmax(-1)
        if credit == 'wrong':
            pair_values = values[..., (pairs + 1) % 4, :]
        else:
            pair_values = values[..., pairs, :]
        contents = (pair_values * within.unsqueeze(-1)).sum(-2)

    if credit == 'exact':
        with torch.no_grad():
            logits = arm.model.lm_head(arm.model.final_norm(residual.unsqueeze(-2) + contents))
            costs = -logits.log_softmax(-1).gather(-1, target[..., None, None].expand(*target.shape, 6, 1)).squeeze(-1)
            centered = costs - (pair_prior * costs).sum(-1, keepdim=True)
            expected += ((pair_prior * centered) @ membership) * valid.unsqueeze(-1) / valid.sum()
    elif credit != 'native':
        chosen = pred['chosen']
        native_weights = z.gather(-1, chosen).softmax(-1)
        selected = values.gather(-2, chosen.unsqueeze(-1).expand(*chosen.shape, base.dim))
        state = (residual + (selected * native_weights.unsqueeze(-1)).sum(-2)).requires_grad_()
        logits = arm.model.lm_head(arm.model.final_norm(state))
        ce = -logits.log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
        state_grad, = torch.autograd.grad(ce[valid].mean(), state)
        if credit == 'mean':
            expert_prior = z.softmax(-1)
            utility = (state_grad.unsqueeze(-2) * values).sum(-1)
            expected += expert_prior * (utility - (expert_prior * utility).sum(-1, keepdim=True))
        else:
            utility = (state_grad.unsqueeze(-2) * contents).sum(-1)
            centered = utility - (pair_prior * utility).sum(-1, keepdim=True)
            expected += (pair_prior * centered) @ membership
    actual, = torch.autograd.grad(loss, pred['scores'], retain_graph=True)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
    assert not actual[~valid].count_nonzero()
    changed = torch.where(valid, target, (target + 1) % base.vocab)
    other_loss, _ = arm.objective(pred, changed, valid)
    torch.testing.assert_close(other_loss, loss, atol=0, rtol=0)
    other_grad, = torch.autograd.grad(other_loss, pred['scores'])
    torch.testing.assert_close(other_grad, actual, atol=0, rtol=0)


def test_wrong_changes_credit_with_identical_selected_path():
    base = backbone('gg')
    x = tokens()[:, :8]
    gradients = []
    for credit in ('tangent', 'wrong'):
        arm = FFNCredit(base, credit)
        pred = arm(x)
        loss, _ = arm.objective(pred, x.roll(-1, 1), torch.ones_like(x, dtype=torch.bool))
        gradients.append(torch.autograd.grad(loss, pred['scores'])[0])
    assert not torch.allclose(*gradients)


@pytest.mark.parametrize('credit', CREDITS)
def test_vocab_passes_and_training_only_counterfactuals(credit):
    arm = FFNCredit(backbone('gg'), credit).train()
    x = tokens()[:, :8]
    ctx = arm.encode(x)
    head = arm.model.lm_head
    calls = []

    def record_head(_, args):
        calls.append((torch.is_grad_enabled(), args[0].shape))

    native_keys = {'logits', 'log_gate', 'scores', 'chosen'}
    head_input = (*x.shape, arm.model.dim)
    handle = head.register_forward_pre_hook(record_head)
    try:
        pred = arm.predict(ctx)
        assert calls == [(True, head_input)]
        if credit == 'exact':
            assert pred.keys() == native_keys | {'pair_probabilities', 'pair_contents', 'residual'}
            assert pred['pair_contents'].shape == (*x.shape, 6, arm.model.dim)
            assert pred['pair_probabilities'].shape == (*x.shape, 6)
            assert not pred['pair_contents'].requires_grad and not pred['residual'].requires_grad
        else:
            assert pred.keys() == native_keys
        arm.objective(pred, x, torch.ones_like(x, dtype=torch.bool))
        assert calls[1:] == ([(False, head_input)] * 6 if credit == 'exact' else [])
        calls.clear()
        with patch('ffn_credit.pair_contents') as pair_mix, patch('ffn_credit.tangent_credit') as surrogate:
            with torch.no_grad():
                assert arm.predict(ctx).keys() == native_keys
            arm.top1(ctx)
            assert arm.eval().predict(ctx).keys() == native_keys
            pair_mix.assert_not_called()
            surrogate.assert_not_called()
        assert calls == [(False, head_input), (False, head_input), (True, head_input)]
    finally:
        handle.remove()
