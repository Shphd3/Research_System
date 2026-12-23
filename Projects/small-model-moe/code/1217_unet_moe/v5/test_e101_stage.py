from copy import deepcopy
import json

import pytest
import torch
from torch.nn import functional as F

import e101_stage as stage
from test_e99_fork import LAYER, TAIL, X, exact, fixture, objective, one_thread


def attach(model, opt, policy='tied', rule='prior', **kwargs):
    return stage.attach_stage(model, opt, LAYER, TAIL, policy, rule, **kwargs)


def projections(model):
    attn = model.layers[LAYER].attn
    return [(getattr(attn, f'{name}_proj').weight, right) for name, right in model.fork_qk.items()]


def compare_tree(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            compare_tree(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        for a, b in zip(left, right, strict=True):
            compare_tree(a, b)
    elif torch.is_tensor(left):
        exact(left, right)
    else:
        assert left == right


@pytest.mark.parametrize('rule', stage.RULES)
@pytest.mark.parametrize('part', ('qk', 'q', 'k'))
def test_copy_forward_rng_and_eval(rule, part):
    model, opt = fixture()
    objective(model(X)).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    model.eval()
    rng = torch.get_rng_state()
    control = attach(model, opt, rule=rule, part=part)
    other, other_opt = fixture()
    replica = attach(other, other_opt, rule=rule, part=part)
    exact(rng, torch.get_rng_state())
    exact(replica.sample, control.sample)
    compare_tree(replica.gates.state_dict(), control.gates.state_dict())
    exact(replica.tail, control.tail)
    assert control.tail.sum() == TAIL.sum()
    for left, right in projections(model):
        exact(left, right)
        assert left.data_ptr() != right.data_ptr()
        compare_tree(opt.state[left], opt.state[right])
        assert all(opt.state[left][key].data_ptr() != slot.data_ptr() for key, slot in opt.state[right].items())
    assert control.steps.item() == control.window_start.item() == 1
    gate_ids = {id(p) for p in control.gates.values()}
    assert gate_ids <= {id(p) for p in opt.param_groups[0]['params']}
    before = deepcopy(control.state_dict())
    calls = []
    handle = model.register_forward_hook(lambda *_: calls.append(True))
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        actual = stage.stage_forward(model, X)
        assert calls == [True]
        compare_tree(actual, model(X))
    handle.remove()
    compare_tree(control.state_dict(), before)
    assert not any(getattr(model.layers[LAYER].attn, f'{name}_proj')._forward_hooks for name in part)


def test_prior_boundary_and_future_independence():
    query, key = stage.prior_masks(X, TAIL)
    exact(key, TAIL[X])
    for row, tokens in enumerate(X.tolist()):
        for i, token in enumerate(tokens):
            assert query[row, i].item() == any(tokens[j] == token and TAIL[tokens[j + 1]].item() for j in range(i))
    assert query[0, 1] and not query[:, 0].any()
    assert not stage.prior_masks(X[:, :1], TAIL)[0].any()
    changed = X.clone()
    changed[:, 4:] = (changed[:, 4:] + 3) % len(TAIL)
    for mask, alternative in zip((query, key), stage.prior_masks(changed, TAIL), strict=True):
        exact(mask[:, :4], alternative[:, :4])
    for rule in stage.RULES:
        model, opt = fixture()
        attach(model, opt, rule=rule)
        with torch.no_grad():
            model.fork_qk['q'].mul_(-2)
            model.fork_qk['k'].mul_(3)
            logits = stage.stage_forward(model, X)['logits']
            alternate = stage.stage_forward(model, changed)['logits']
        torch.testing.assert_close(logits[:, :4], alternate[:, :4], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('rule', ('learned', 'neutral'))
def test_soft_gate_ce_credit(rule):
    model, opt = fixture()
    control = attach(model, opt, rule=rule)
    y = X.roll(-1, 1).flatten()
    for diverged in (False, True):
        opt.zero_grad(set_to_none=True)
        if diverged:
            with torch.no_grad():
                model.fork_qk['q'].add_(.1)
                model.fork_qk['k'].mul_(-2)
        out = stage.stage_forward(model, X)
        F.cross_entropy(out['logits'].flatten(0, 1), y).backward()
        for left, right in projections(model):
            assert left.grad.count_nonzero() and right.grad.count_nonzero()
        for gate in control.gates.values():
            assert bool(gate.grad.count_nonzero()) == diverged


def test_tied_updates_preserve_identical_parameters_and_slots():
    model, opt = fixture()
    native, native_opt = deepcopy((model, opt))
    attach(model, opt)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        native_opt.zero_grad(set_to_none=True)
        objective(stage.stage_forward(model, X)).backward()
        objective(native(X)).backward()
        actual = stage.stage_clip(model, .05)
        expected = torch.nn.utils.clip_grad_norm_(native.parameters(), .05)
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-6)
        opt.step()
        native_opt.step()
        for left, right in projections(model):
            exact(left.grad, right.grad)
            exact(left, right)
            compare_tree(opt.state[left], opt.state[right])
        native_params = dict(native.named_parameters())
        for name, parameter in model.named_parameters():
            if name in native_params:
                torch.testing.assert_close(parameter, native_params[name], atol=2e-6, rtol=1e-5)


def test_per_head_write_preclip_norm_and_raw_sketch():
    model, opt = fixture()
    control = attach(model, opt, 'replay')
    control.alpha.copy_(torch.tensor([0., 1.]))
    raw, expected = [], []
    for number, (left, right) in enumerate(projections(model), 1):
        left.grad, right.grad = torch.full_like(left, float(number)), torch.full_like(right, 3.)
        raw.append((left.grad.clone(), right.grad.clone()))
        ul, ur = 2 * left.grad, 2 * right.grad
        ul[:4] = ur[:4] = number + 3.
        expected.extend(((left, ul), (right, ur)))
    shared = model.tok_emb.weight
    shared.grad = torch.ones_like(shared)
    norm = (shared.grad.square().sum() + .5 * sum(g.square().sum() for _, g in expected)).sqrt()
    actual = stage.stage_clip(model)
    torch.testing.assert_close(actual, norm)
    factor = 1. / (norm + 1e-6)
    for p, g in [*expected, (shared, torch.ones_like(shared))]:
        torch.testing.assert_close(p.grad, g * factor)
    for side in (0, 1):
        source = torch.cat([pair[side].reshape(2, -1) for pair in raw], dim=1)
        exact(control.gradient_sums[1, side], source.gather(1, control.sample))
    assert not control.gradient_sums[0].count_nonzero()
    exact(control.parity_counts, torch.tensor([0, 1]))


def synthetic_step(model, left_sign, right_sign):
    for left, right in projections(model):
        left.grad = torch.full_like(left, float(left_sign))
        right.grad = torch.full_like(right, float(right_sign))
    stage.stage_clip(model)


@pytest.mark.parametrize('policy, expected', (
    ('tied', [0., 0., 0.]), ('always', [1., 1., 1.]),
    ('fixed', [0., 1., 1.]), ('ramp', [.5, .5, 1.]),
))
def test_schedule_boundaries(policy, expected):
    model, opt = fixture()
    control = attach(model, opt, policy, start=4, block=2)
    for end, wanted in zip((2, 4, 6), expected, strict=True):
        synthetic_step(model, 1, -1)
        synthetic_step(model, 1, -1)
        audit = control.advance(end)
        assert [row['alpha_next'] for row in audit['heads']] == [wanted, wanted]
        assert (audit['even_steps'], audit['odd_steps']) == (1, 1)


def test_adaptive_requires_consecutive_windows_and_never_reties():
    model, opt = fixture()
    control = attach(model, opt, 'adaptive', block=2)
    for end, sign, wanted in ((2, 1, 0.), (4, -1, 0.), (6, 1, 0.), (8, -1, 0.),
                              (10, -1, .5), (12, -1, 1.), (14, 1, 1.)):
        synthetic_step(model, 1, sign)
        synthetic_step(model, 1, sign)
        audit = control.advance(end)
        row = audit['heads'][0]
        assert row['a'] == pytest.approx(1.) and row['b'] == pytest.approx(1.)
        assert row['u'] == pytest.approx(sign) and row['v'] == pytest.approx(sign)
        assert row['proposal'] == (1. if sign < 0 else 0.)
        assert row['alpha_next'] == wanted
        json.dumps(audit, allow_nan=False)
        assert not control.gradient_sums.count_nonzero()
    synthetic_step(model, 1, -1)
    assert control.advance(15)['heads'][0]['proposal'] == 0.


def test_replay_reload_preserves_inflight_window_and_adam():
    model, opt = fixture()
    control = attach(model, opt, 'replay', 'learned', block=2)

    def update(m, o):
        o.zero_grad(set_to_none=True)
        objective(stage.stage_forward(m, X)).backward()
        norm = stage.stage_clip(m)
        o.step()
        return norm

    exact(control.alpha, torch.zeros(2))
    update(model, opt)
    update(model, opt)
    audit = control.advance(2, override=[.25, .75])
    assert audit['routes']['q']['tokens'] == audit['routes']['k']['tokens'] == 2 * X.numel()
    prior, key = stage.prior_masks(X, TAIL)
    for name, mask in (('q', prior), ('k', key)):
        expected = (2 * mask.float() - 1).sigmoid().mean().item()
        assert audit['routes'][name]['right_fraction'] == pytest.approx(expected)
    update(model, opt)
    restored, restored_opt = fixture()
    replica = attach(restored, restored_opt, 'replay', 'learned', block=2, seed=11)
    restored.load_state_dict(deepcopy(model.state_dict()), strict=True)
    restored_opt.load_state_dict(deepcopy(opt.state_dict()))
    compare_tree(model.state_dict(), restored.state_dict())
    compare_tree(opt.state_dict(), restored_opt.state_dict())
    exact(update(model, opt), update(restored, restored_opt))
    assert control.advance(4, override=.5) == replica.advance(4, override=.5)
    compare_tree(model.state_dict(), restored.state_dict())
    compare_tree(opt.state_dict(), restored_opt.state_dict())
