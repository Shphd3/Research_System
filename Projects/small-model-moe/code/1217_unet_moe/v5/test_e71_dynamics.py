from copy import deepcopy
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from per_layer import PerLayer

import e71_dynamics as e71


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        return PerLayer(vocab=17, dim=8, heads=2, span=5, experts=4, hidden=8,
                        depth=6, balance='aux', rotary=True)


def panel(classes, seed):
    kind = torch.arange(3 * classes) % classes
    x = torch.randint(17, (len(kind), 5), generator=torch.Generator().manual_seed(seed))
    pos = 1 + torch.arange(len(kind)) % 4
    hidden = torch.arange(x.shape[1])[None, :] > pos[:, None]
    x = torch.where(hidden, x[:, :1], x)
    return e71.Panel(x, pos, (x[:, 0] + kind + 1) % 17, kind)


def native(model, data):
    row = torch.arange(len(data.x))
    out = model(data.x, trace=True)
    logits = out['logits'][row, data.pos]
    scores = out['scores'][row, data.pos]
    top2 = scores.topk(2, sorted=False).indices.sort(dim=-1).values
    return F.cross_entropy(logits, data.y, reduction='none'), top2


@pytest.mark.parametrize('dtype, grad_atol, grad_rtol', [
    # Full batches and microbatches can use different FP32 CPU kernels.
    pytest.param(torch.float32, 1e-5, 2e-5, id='fp32'),
    pytest.param(torch.float64, 1e-11, 1e-10, id='fp64'),
])
def test_selected_forward_and_unbalanced_last_gradient_batch(model, dtype, grad_atol, grad_rtol):
    model.to(dtype=dtype)
    data = panel(4, 1)
    check = e71.check_native(model, data, batch_size=5)
    assert check['top2_mismatches'] == 0
    result = e71.predict(model, data.x, data.pos)
    assert result.h.shape == (12, 8) and result.top2.shape == (12, 6, 2)
    losses, top2 = native(model, data)
    torch.testing.assert_close(result.top2, top2)
    torch.testing.assert_close(F.cross_entropy(result.logits, data.y, reduction='none'), losses)
    measured = e71.class_gradients(model, data, batch_size=2)
    names, params = zip(*model.named_parameters())
    assert len(measured) == 4
    for kind, actual in enumerate(measured):
        expected = torch.autograd.grad(losses[data.kind == kind].mean(), params, retain_graph=kind < 3)
        for name, grad in zip(names, expected, strict=True):
            torch.testing.assert_close(actual[name], grad, atol=grad_atol, rtol=grad_rtol)
    assert all(param.grad is None for param in params)


def test_normalized_layer_write_and_recovery(model):
    source, target = panel(3, 2), panel(3, 3)
    groups = e71.parameter_groups(model)
    assert len(groups) == 45
    assert groups['l5.qk'] == groups['l5.q'] + groups['l5.k']
    partition = groups['body'] + groups['rest']
    assert len(set(partition)) == len(partition) == len(groups['all'])
    checkpoint = deepcopy(model.state_dict())
    seen = []

    def progress(arm):
        for name, param in model.named_parameters():
            torch.testing.assert_close(param, checkpoint[name], atol=0, rtol=0)
        seen.append(arm['source'])

    arm, = e71.sweep(model, None, source, target, groups=['l5.qk'], actions=['normalized'],
                     sources=[1], batch_size=4, progress=progress)
    assert seen == [1] and not arm['zero_gradient'] and arm['parameter_count'] == 128
    assert arm['update_norm'].item() == pytest.approx(0.03, abs=1e-7)
    assert arm['first_order'].shape == arm['cosine'].shape == (3,)
    grad = e71.class_gradients(model, source, batch_size=4)[1]
    with torch.no_grad():
        for name in groups['l5.qk']:
            model.get_parameter(name).add_(grad[name], alpha=-0.03 / arm['source_grad_norm'].item())
        after, top2 = native(model, target)
        model.load_state_dict(checkpoint)
        before, baseline_top2 = native(model, target)
    torch.testing.assert_close(arm['gain'], before - after, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(arm['switched'], (baseline_top2 != top2).any(dim=-1))
    assert not arm['switched'][:, :5].any()


def test_adamw_steps_match_independent_native_updates(model):
    params = tuple(model.parameters())
    optimizer = torch.optim.AdamW([
        {'params': params[:-1], 'lr': 0.012},
        {'params': params[-1:], 'lr': torch.tensor(0.007)},
    ], betas=(0.9, 0.95), weight_decay=0.21, foreach=False)
    warm = panel(3, 4)
    native(model, warm)[0].mean().backward()
    optimizer.step()
    checkpoint = deepcopy(model.state_dict())
    saved_optimizer = deepcopy(optimizer.state_dict())
    grads = tuple(param.grad for param in params)
    gradients = ({name: torch.full_like(param, 2.0) for name, param in model.named_parameters()},)
    steps = e71.adamw_steps(model, optimizer, gradients)
    assert tuple(steps) == (None, 0)
    for source, step in steps.items():
        control, control_optimizer = deepcopy((model, optimizer))
        gradient_norm = torch.cat([grad.flatten() for grad in gradients[0].values()]).norm()
        clip = min(1.0, 1.0 / (gradient_norm.item() + 1e-6))
        assert clip < 1.0
        for name, param in control.named_parameters():
            param.grad = torch.zeros_like(param) if source is None else gradients[0][name] * clip
        control_optimizer.step()
        for name, param in control.named_parameters():
            torch.testing.assert_close(step.values[name], param, atol=1e-8, rtol=1e-6)
            torch.testing.assert_close(step.delta[name], step.values[name] - checkpoint[name], atol=0, rtol=0)
    head = 'lm_head.weight'
    assert steps[None].delta[head].norm() > 0
    assert not torch.equal(steps[None].delta[head], steps[0].delta[head])
    for (name, param), grad in zip(model.named_parameters(), grads, strict=True):
        torch.testing.assert_close(param, checkpoint[name], atol=0, rtol=0)
        assert param.grad is grad
    restored = optimizer.state_dict()
    assert restored['param_groups'] == saved_optimizer['param_groups']
    for key, slot in saved_optimizer['state'].items():
        for name, tensor in slot.items():
            torch.testing.assert_close(restored['state'][key][name], tensor, atol=0, rtol=0)


def test_zero_normalized_gradient_is_marked(model, monkeypatch):
    data = panel(3, 5)
    zeros = {name: torch.zeros_like(param) for name, param in model.named_parameters()}
    monkeypatch.setattr(e71, 'class_gradients', lambda model, panel, batch_size: (zeros,) * 3)
    arm, = e71.sweep(model, None, data, data, groups=['l0.router'], actions=['normalized'], sources=[0])
    assert arm['zero_gradient'] and arm['update_norm'] == 0
    assert not arm['gain'].any() and not arm['switched'].any()
    assert not arm['first_order'].any() and not arm['cosine'].any()
