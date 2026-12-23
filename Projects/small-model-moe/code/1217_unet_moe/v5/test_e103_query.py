from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

import e103_query as query
from test_e99_fork import LAYER, TAIL, X, exact, fixture, one_thread
from test_e101_stage import compare_tree


CFG = dict(bf16=True, lb=.01)
LR = torch.tensor(.002)


def attach(model, opt, policy='tied', rule='learned', **kw):
    return query.attach_stage(model, opt, LAYER, TAIL, policy, rule, **kw)


def set_rates(opt):
    for i, group in enumerate(opt.param_groups, 1):
        group.update(lr=torch.tensor(.002), scale=float(i))


def native_step(model, opt, target):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group['lr'].copy_(LR * group['scale'])
    with torch.autocast('cpu', torch.bfloat16):
        out = model(X)
        ce = F.cross_entropy(out['logits'].flatten(0, -2), target.reshape(-1), ignore_index=-100)
        total = ce + CFG['lb'] * out['aux']
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True)
    opt.step()
    model.update_balance(out['loads'])
    return torch.stack([ce.detach(), out['aux'].detach(), norm, total.detach(), *out['loads'].flatten().unbind()])


@pytest.mark.parametrize('rule', query.RULES)
def test_tied_is_native_with_separate_private_clipping(rule):
    model, opt = fixture()
    set_rates(opt)
    native, native_opt = deepcopy((model, opt))
    rng = torch.get_rng_state()
    ctrl = attach(model, opt, rule=rule)
    exact(torch.get_rng_state(), rng)
    assert tuple(opt.param_groups[0]['params'][-len(tuple(ctrl.parameters())):]) == tuple(ctrl.parameters())
    if rule == 'permuted':
        exact(ctrl.tail, TAIL)
        exact(ctrl.route_tail.sum(), TAIL.sum())
    y = X.roll(-1, 1)
    for step in (1, 2):
        with torch.no_grad(), torch.autocast('cpu', torch.bfloat16):
            compare_tree(query.stage_forward(model, X), native(X))
        exact(query.iteration(CFG, model, opt, X, y, LR), native_step(native, native_opt, y))
        for name, p in native.named_parameters():
            q = model.get_parameter(name)
            exact(q, p)
            exact(q.grad, p.grad)
            compare_tree(opt.state[q], native_opt.state[p])
        assert not ctrl.delta.count_nonzero()
        assert all(opt.state[p]['step'].item() == step for p in ctrl.parameters())
        assert ctrl.steps.item() == step


def labels():
    x = torch.zeros((2, 21), dtype=torch.long)
    x[0, 14:17] = torch.tensor([1, 2, 1])
    x[0, 19] = 3
    x[1, 0] = 2
    x[1, 9] = 2
    x[1, 18] = 1
    y = x.roll(-1, 1)
    y[0, 16:18] = torch.tensor([2, 3])
    y[0, 20] = -100
    y[1, 16:18] = torch.tensor([2, 4])
    return x, y


def test_outcomes_follow_strict_prefix_and_sampled_outer_products():
    x, y = labels()
    masks = query.outcome_masks(x, y, TAIL)
    expected = torch.zeros((2, *x.shape), dtype=torch.bool)
    for b, row in enumerate(x.tolist()):
        for i, current in enumerate(row):
            target = y[b, i].item()
            if i < 16 or target == -100 or TAIL[current] or not TAIL[target] or current not in row[:i]:
                continue
            occurrences = [j for j in range(i) if row[j] == target]
            expected[0, b, i] = len(occurrences) == 0
            expected[1, b, i] = len(occurrences) == 1 and occurrences[0] > 0 and row[occurrences[0] - 1] == current
    exact(torch.stack(masks), expected)
    assert masks[0][0, 17] and masks[1][0, 16] and not masks[1][1, 16]

    model, opt = fixture()
    stage = attach(model, opt, 'adaptive', 'constant', block=2)
    z = torch.arange(x.numel() * 8).reshape(*x.shape, 8).float().remainder(5)
    dq = 1. + (z + torch.arange(8)).remainder(3)
    gate = torch.ones((*x.shape, model.heads))
    stage.record(x, y, z, dq, gate)
    stage.record(x, y, z, dq, gate)
    for group, mask in enumerate(expected):
        for head, columns in enumerate(stage.output_indices):
            products = [torch.outer(dq[b, t, columns], z[b, t, stage.input_indices])
                        for b, t in mask.nonzero().tolist()]
            want = torch.stack(products).sum(dim=0).flatten()
            for parity in (0, 1):
                exact(stage.gradient_sums[parity, group, head], want)
    report = stage.advance(2)
    for name, mask in zip(('A', 'C'), expected, strict=True):
        n = int(mask.sum())
        assert report['outcomes'][name] == dict(even=n, odd=n, tokens=2 * n, gate_mean=[1., 1.])
    assert report['outcomes']['all']['tokens'] == 2 * int((y != -100).sum())
    assert not stage.gradient_sums.any() and not stage.sample_counts.any()


def test_hook_labels_change_only_observation_and_prediction_is_causal(monkeypatch):
    model, opt = fixture()
    ctrl = attach(model, opt, 'always', 'learned')
    with torch.no_grad():
        ctrl.delta.copy_(model.layers[LAYER].attn.q_proj.weight * .2)
    other, other_opt = deepcopy((model, opt))
    target = X.roll(-1, 1)
    seen = []
    record = query.Stage.record

    def observe(self, x, y, *rest):
        seen.append(y.clone())
        return record(self, x, y, *rest)

    monkeypatch.setattr(query.Stage, 'record', observe)
    for m, o, labels in ((model, opt, target), (other, other_opt, target.roll(1, 1))):
        out = query.stage_forward(m, X, labels)
        compare_tree(out, query.stage_forward(model, X))
        loss = F.cross_entropy(out['logits'].flatten(0, 1), target.flatten()) + .01 * out['aux']
        loss.backward()
        assert m.stage.delta.grad.count_nonzero() and m.stage.gate_weight.grad.count_nonzero()
    exact(seen[0], target)
    exact(seen[1], target.roll(1, 1))
    for p, q in zip(model.parameters(), other.parameters(), strict=True):
        exact(p.grad, q.grad)
    opt.step()
    other_opt.step()
    compare_tree(opt.state_dict(), other_opt.state_dict())
    changed = X.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % len(TAIL)
    model.eval()
    before = deepcopy(ctrl.state_dict())
    a = query.stage_forward(model, X, target)['logits']
    b = query.stage_forward(model, changed, target)['logits']
    torch.testing.assert_close(a[:, :4], b[:, :4], atol=1e-6, rtol=1e-6)
    a.sum().backward()
    compare_tree(ctrl.state_dict(), before)
    assert len(seen) == 2


def test_replay_switch_and_mid_window_reload():
    model, opt = fixture()
    set_rates(opt)
    ctrl = attach(model, opt, 'replay', 'neutral', block=2)
    y = X.roll(-1, 1)
    for _ in range(2):
        query.iteration(CFG, model, opt, X, y, LR)
    assert not ctrl.delta.count_nonzero()
    result = ctrl.advance(2, override=[1., 0.])
    assert [h['alpha_used'] for h in result['heads']] == [0., 0.]
    assert [h['alpha_next'] for h in result['heads']] == [1., 0.]
    query.iteration(CFG, model, opt, X, y, LR)
    assert ctrl.delta[:4].count_nonzero() and not ctrl.delta[4:].count_nonzero()
    restored, restored_opt = fixture()
    replica = attach(restored, restored_opt, 'replay', 'neutral', block=2, seed=31)
    restored.load_state_dict(deepcopy(model.state_dict()))
    restored_opt.load_state_dict(deepcopy(opt.state_dict()))
    exact(query.iteration(CFG, model, opt, X, y, LR), query.iteration(CFG, restored, restored_opt, X, y, LR))
    assert ctrl.advance(4, override=.5) == replica.advance(4, override=.5)
    compare_tree(model.state_dict(), restored.state_dict())
    compare_tree(opt.state_dict(), restored_opt.state_dict())


def test_warm_attach_keeps_adam_clock_and_zero_private_moments():
    model, opt = fixture()
    set_rates(opt)
    native_step(model, opt, X.roll(-1, 1))
    q = model.layers[LAYER].attn.q_proj.weight
    original = deepcopy(opt.state[q])
    stage = attach(model, opt, 'fixed', 'learned', start=1)
    assert stage.steps.item() == stage.window_start.item() == 1
    exact(stage.alpha, torch.ones_like(stage.alpha))
    compare_tree(original, opt.state[q])
    for p in stage.parameters():
        slot = opt.state[p]
        exact(slot['step'], original['step'])
        assert slot['step'].data_ptr() != opt.state[q]['step'].data_ptr()
        assert all(not slot[key].count_nonzero() for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'))


def test_adaptive_needs_two_windows_and_steps_up_one_half():
    model, opt = fixture()
    stage = attach(model, opt, 'adaptive', block=2)
    x, y = labels()
    a, c = query.outcome_masks(x, y, TAIL)
    z = torch.ones((*x.shape, 8))
    gate = torch.ones((*x.shape, model.heads))
    for end, next_alpha in ((2, 0.), (4, .5), (6, 1.)):
        dq = (a.float() - c.float()).unsqueeze(-1).expand_as(z)
        for _ in range(2):
            stage.record(x, y, z, dq, gate)
        result = stage.advance(end)
        for head in result['heads']:
            assert head['a'] == pytest.approx(1.) and head['b'] == pytest.approx(1.)
            assert head['u'] == pytest.approx(-1.) and head['v'] == pytest.approx(-1.)
            assert head['proposal'] == 1. and head['alpha_next'] == next_alpha
