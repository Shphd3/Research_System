from copy import deepcopy

import pytest
import torch

import e105_write as write
from test_e99_fork import LAYER, TAIL, X, exact, fixture, one_thread
from test_e101_stage import compare_tree


CFG = dict(bf16=False, lb=.01)
LR = torch.tensor(.002)


def rates(opt):
    for i, group in enumerate(opt.param_groups, 1):
        group.update(lr=LR.clone(), scale=float(i))


@pytest.mark.parametrize('mode', write.MODES)
def test_contrast_matches_document_spanning_reference(mode):
    x = torch.tensor([[0, 2, 1], [1, 0, 0]])
    z = torch.tensor([[[1., 1.], [9., 6.], [3., 2.]], [[7., 6.], [4., 3.], [1., 4.]]])
    dq = torch.arange(12).reshape_as(z).float()
    result, covered, repeated = write.contrast_gradient(x, z, dq, 4, mode)
    shuffled = torch.tensor([1, 0, 0, 0, 2, 1])
    exact(write.group_labels(x, 'shuffle'), shuffled)
    exact(shuffled.bincount(), x.flatten().bincount())
    labels = shuffled if mode == 'shuffle' else x.flatten()
    if mode == 'global':
        labels = torch.zeros_like(labels)
    z, dq = z.flatten(0, 1), dq.flatten(0, 1)
    triples = [(z[labels == label].mean(0), z[i], dq[i]) for i, label in enumerate(labels)]
    expected = sum(torch.outer(d, value if mode == 'identity' else mean if mode == 'common' else value - mean)
                   for mean, value, d in triples)
    torch.testing.assert_close(result, expected)
    repeats = 6 if mode == 'global' else 5
    assert repeated.item() == repeats
    assert covered.item() == (6 if mode in ('identity', 'common') else repeats)
    if mode == 'token':
        pairwise = sum(torch.outer(dq[i] - dq[j], z[i] - z[j]) / (labels == labels[i]).sum()
                       for i in range(6) for j in range(i + 1, 6) if labels[i] == labels[j])
        torch.testing.assert_close(result, pairwise)


def test_singletons_have_exact_zero_contrast():
    x = torch.tensor([[0, 1, 2]])
    z = torch.tensor([[[1.], [2.], [3.]]])
    r, covered, repeated = write.contrast_gradient(x, z, z, 3, 'token')
    assert not r.count_nonzero() and covered.item() == repeated.item() == 0


def native_step(model, opt, x, y):
    return write._native_iteration(CFG, model, opt, x, y, LR)


def instrument(model, part):
    seen = {}
    projection = getattr(model.layers[LAYER].attn, f'{part}_proj')

    def record(_module, args, output):
        seen['z'] = args[0].detach()

        def save_grad(grad):
            seen['dq'] = grad.detach()

        output.register_hook(save_grad)

    return projection.weight, projection.register_forward_hook(record), seen


@pytest.mark.parametrize('part', write.PARTS)
def test_inactive_is_exact_and_shadow_uses_native_clip(part):
    model, opt = fixture()
    rates(opt)
    native, native_opt = deepcopy((model, opt))
    control = write.attach(model, opt, LAYER, part, len(TAIL), 'identity')
    assert not list(control.parameters())
    weight, handle, captured = instrument(native, part)
    y = X.roll(-1, dims=1)
    expected_m = torch.zeros_like(weight)
    expected_v = torch.zeros_like(weight)
    for _ in range(2):
        expected_row = native_step(native, native_opt, X, y)
        actual_row = write.iteration(CFG, model, opt, X, y, LR)
        exact(actual_row, expected_row)
        for name, param in native.named_parameters():
            actual = model.get_parameter(name)
            exact(actual, param)
            exact(actual.grad, param.grad)
        compare_tree(opt.state_dict(), native_opt.state_dict())
        z, dq = captured['z'], captured['dq']
        contrast = dq.flatten(0, 1).float().T @ z.flatten(0, 1).float()
        grad = contrast * (1. / (expected_row[2] + 1e-6)).clamp(max=1.)
        expected_m.lerp_(grad, .1)
        expected_v.mul_(.95).addcmul_(grad, grad, value=.05)
        exact(control.exp_avg, expected_m)
        exact(control.exp_avg_sq, expected_v)
    handle.remove()
    report = control.close_window()
    assert report['steps'] == report['completed_steps'] == 2
    assert report['tokens'] == report['covered_tokens'] == 2 * X.numel()
    assert all(head['active_steps'] == 0 and head['write_change_norm'] == 0. for head in report['heads'])
    assert control.steps.item() == 2 and control.window_steps.item() == 0


@pytest.mark.parametrize('adjustment', write.ADJUSTMENTS)
def test_head_write_geometry_and_zero_guards(adjustment):
    before = torch.zeros((6, 2))
    native = before.clone()
    native[0, 0] = native[2, 0] = 3.
    weight = torch.nn.Parameter(native.clone())
    control = write.Writer(weight, 3, 0, 'q', 8, 'token', .5, adjustment)
    control.alpha.fill_(1.)
    contrast = torch.zeros_like(weight)
    contrast[0, 1] = contrast[4, 1] = 2.
    count = torch.tensor(2)
    control.rewrite(weight, before, contrast, contrast, torch.tensor(.5), count, count, 2)
    proposed = torch.tensor([3., -1.5])
    if adjustment == 'rotate':
        want = 3. * proposed / proposed.norm()
    elif adjustment == 'length':
        want = torch.tensor([proposed.norm(), 0.])
    else:
        want = proposed
    torch.testing.assert_close(weight[0], want)
    exact(weight[1:], native[1:])
    exact(control.active_steps, torch.tensor([1, 0, 0]))
    report = control.close_window()
    assert report['heads'][0]['native_step_norm'] == 3.
    assert report['heads'][0]['actual_step_norm'] == pytest.approx(want.norm().item())
    assert report['heads'][2]['actual_native_cos'] is None


def test_active_rotate_changes_only_q_and_reloads_inflight_window():
    model, opt = fixture()
    rates(opt)
    control = write.attach(model, opt, LAYER, 'q', len(TAIL), 'token')
    y = X.roll(-1, dims=1)
    write.iteration(CFG, model, opt, X, y, LR)
    control.alpha.copy_(torch.tensor([1., 0.]))
    native, native_opt = deepcopy((model, opt))
    name = f'layers.{LAYER}.attn.q_proj.weight'
    before = model.get_parameter(name).detach().clone()
    native_step(native, native_opt, X, y)
    write.iteration(CFG, model, opt, X, y, LR)
    expected = native.get_parameter(name)
    actual = model.get_parameter(name)
    assert not torch.equal(actual[:4], expected[:4])
    exact(actual[4:], expected[4:])
    torch.testing.assert_close((actual[:4] - before[:4]).norm(), (expected[:4] - before[:4]).norm(),
                               atol=1e-7, rtol=3e-5)
    for key, param in native.named_parameters():
        if key != name:
            exact(param, model.get_parameter(key))
    compare_tree(opt.state_dict(), native_opt.state_dict())

    restored, restored_opt = fixture()
    copy = write.attach(restored, restored_opt, LAYER, 'q', len(TAIL), 'token')
    restored.load_state_dict(deepcopy(model.state_dict()))
    restored_opt.load_state_dict(deepcopy(opt.state_dict()))
    exact(write.iteration(CFG, restored, restored_opt, X, y, LR), write.iteration(CFG, model, opt, X, y, LR))
    compare_tree(restored.state_dict(), model.state_dict())
    compare_tree(restored_opt.state_dict(), opt.state_dict())
    assert control.close_window() == copy.close_window()


def test_forward_remains_native_and_has_no_cross_document_read():
    model, opt = fixture()
    control = write.attach(model, opt, LAYER, 'q', len(TAIL), 'shuffle')
    control.alpha.fill_(1.)
    changed = X.clone()
    changed[1] = (changed[1] + 2) % len(TAIL)
    changed[0, 4:] = (changed[0, 4:] + 1) % len(TAIL)
    model.eval()
    before = deepcopy(control.state_dict())
    with torch.no_grad():
        a, b = model(X)['logits'], model(changed)['logits']
    torch.testing.assert_close(a[0, :4], b[0, :4], atol=1e-6, rtol=1e-6)
    compare_tree(control.state_dict(), before)
    assert not model.layers[LAYER].attn.q_proj._forward_hooks
