from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import s3_route as r
from bridge_forms import BASE_ARM, DIRECT_SCALES, FORMS, build, reflect_write
from compact import Compact, update_
from ss_likelihood import expert, normalise


@pytest.fixture
def batch():
    generator = torch.Generator().manual_seed(701)
    return (torch.randn(20, 96, generator=generator, dtype=torch.float64),
            torch.arange(20), torch.randperm(20, generator=generator) % 16)


def matched(arm):
    torch.manual_seed(91)
    base = Compact(BASE_ARM)
    rng = torch.get_rng_state()
    torch.manual_seed(91)
    model = build(arm)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    return base, model


def nonzero_private(base, model):
    with torch.no_grad():
        base.private.normal_(std=.02)
        model.private.copy_(base.private)


def check_outputs(left, right, *, tol):
    assert left.keys() == right.keys()
    for key in left:
        torch.testing.assert_close(left[key], right[key], atol=tol, rtol=tol, msg=key)


def test_embed_matches_one_hot_but_changes_mixed_predictions():
    base, model = matched('embed_cuv_5')
    base, model = base.double(), model.double()
    torch.testing.assert_close(model.state_dict(), base.state_dict(), rtol=0, atol=0)
    basis = normalise(base.pred.weight.detach())
    raw = base.pred(expert(basis, base.bank.w1[4:], base.bank.w2[4:]))
    matrix = (raw / raw.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1.)).softmax(-1)
    rewrite = model.rewrite()
    torch.testing.assert_close(rewrite(torch.eye(16, dtype=basis.dtype)), matrix, atol=1e-12, rtol=1e-12)
    mixed = torch.full((3, 16), 1 / 16, dtype=basis.dtype, requires_grad=True)
    embedded = rewrite(mixed)
    assert (embedded - mixed[None] @ matrix).abs().max() > 1e-5
    gradient, = torch.autograd.grad(embedded[0, 0, 0], mixed)
    assert gradient[0].norm() > 0
    budget = model.budget()
    assert budget['total'] == 74752
    assert budget['linear_mac_executed'] == budget['cached_soft_mac'] == 82048
    assert budget['linear_mac_if_sparse'] == 32768 and budget['coarse_teacher'] == 73600
    assert budget['metric_mac_per_train_example'] == base.budget()['metric_mac_per_train_example']


@pytest.mark.parametrize('arm', DIRECT_SCALES)
def test_direct_preserves_initial_outputs_and_learns_table(arm, batch):
    base, model = matched(arm)
    nonzero_private(base, model)
    with torch.no_grad():
        base.context.copy_(torch.eye(32) * .1)
        base.evidence.copy_(torch.eye(16) * .2)
        base.examples.fill_(11)
        for key in ('context', 'evidence', 'examples'):
            getattr(model, key).copy_(getattr(base, key))
    prefix, name, target = batch
    base, model = base.double(), model.double()
    base_params = dict(base.named_parameters())
    for key, parameter in model.named_parameters():
        if key in ('bank.w1', 'bank.w2'):
            assert parameter.shape[0] == 4
            torch.testing.assert_close(parameter, base_params[key][:4], rtol=0, atol=0)
        elif key != 'table':
            torch.testing.assert_close(parameter, base_params[key], rtol=0, atol=0)
    assert model.table.shape == (4, 16, 16)
    assert model.scale == DIRECT_SCALES[arm]
    budget = model.budget()
    assert budget['total'] == budget['trainable'] == 47104
    assert budget['activated_hidden'] == 56 and budget['active_train_width'] == 224
    assert budget['linear_mac_executed'] == budget['cached_soft_mac'] == 49280
    assert budget['linear_mac_if_sparse'] == 23808 and budget['coarse_teacher'] == 40832
    assert budget['fast_params'] == 8192
    with torch.no_grad():
        check_outputs(base.eval()(prefix, name), model.eval()(prefix, name), tol=1e-6)
    model.train()
    base.train()
    left, right = base(prefix, name), model(prefix, name)
    check_outputs(left, right, tol=1e-6)
    table = model.table.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    F.cross_entropy(right['coarse'], target).backward()
    assert model.table.grad.norm() > 0
    opt.step()
    assert not torch.equal(model.table, table)


def test_reflection_preserves_read_dot_and_norm_per_nonzero_row():
    read = torch.tensor([[1., 2., 0.], [0., 0., 0.], [2., -1., 3.]], dtype=torch.float64)
    write = torch.tensor([[2., -1., 3.], [2., 3., 4.], [-1., 4., 2.]], dtype=torch.float64)
    reflected = reflect_write(read, write)
    use = torch.tensor([0, 2])
    k, a, actual = read[use], write[use], reflected[use]
    dot = (k * a).sum(1, keepdim=True)
    along = dot / k.square().sum(1, keepdim=True) * k
    torch.testing.assert_close((k * actual).sum(1, keepdim=True), dot)
    torch.testing.assert_close(actual.norm(dim=1), a.norm(dim=1))
    torch.testing.assert_close(actual - along, -(a - along))
    torch.testing.assert_close(reflected[1], torch.zeros_like(reflected[1]), rtol=0, atol=0)


@pytest.mark.parametrize('has_correction', [False, True])
def test_mirror_changes_only_private_write_gradient(has_correction, batch):
    base, model = matched('mirror_cuv_5')
    base, model = base.double(), model.double()
    torch.testing.assert_close(model.state_dict(), base.state_dict(), rtol=0, atol=0)
    if has_correction:
        nonzero_private(base, model)
    prefix, name, target = batch
    a, b = base(prefix, name), model(prefix, name)
    check_outputs(a, b, tol=0)
    for out in (a, b):
        (F.cross_entropy(out['logits'], target) + F.cross_entropy(out['coarse'], target) + .01 * out['aux']).backward()
    for (left_name, left), (right_name, right) in zip(base.named_parameters(), model.named_parameters(), strict=True):
        assert left_name == right_name
        if left_name == 'private':
            assert (left.grad - right.grad).norm() > 1e-8
        else:
            torch.testing.assert_close(left.grad, right.grad, atol=0, rtol=0)
    torch.testing.assert_close(dict(base.named_buffers()), dict(model.named_buffers()), atol=0, rtol=0)
    budget = model.budget()
    assert budget.pop('reflection_dot_macs_per_train_example') == 1024
    assert budget == base.budget()
    with torch.no_grad():
        check_outputs(base.eval()(prefix, name), model.eval()(prefix, name), tol=0)


def eager_update(model, optimizer, batch):
    prefix, names, target = batch
    optimizer.zero_grad(set_to_none=True)
    out = model(prefix, names)
    loss = F.cross_entropy(out['logits'], target) + F.cross_entropy(out['coarse'], target) + .01 * out['aux']
    loss.backward()
    update_(model.private, torch.tensor(1.), model.gain, len(target), model.shrink)
    model.private.grad = None
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True)
    optimizer.step()


@pytest.mark.parametrize('arm', FORMS)
def test_cpu_eager_continuation_and_ss3_eval(arm, batch):
    prefix, names, target = batch
    model = build(arm).double()
    opt = torch.optim.AdamW(model.parameters(), lr=.003, betas=(.9, .95), weight_decay=.01)
    eager_update(model, opt, batch)
    checkpoint = deepcopy((model.state_dict(), opt.state_dict()))
    resumed = build(arm).double()
    resumed.load_state_dict(checkpoint[0], strict=True)
    continued_opt = torch.optim.AdamW(resumed.parameters(), lr=.003, betas=(.9, .95), weight_decay=.01)
    continued_opt.load_state_dict(checkpoint[1])
    next_batch = (prefix.flip(0), names.roll(1), target.roll(1))
    eager_update(model, opt, next_batch)
    eager_update(resumed, continued_opt, next_batch)
    torch.testing.assert_close(model.state_dict(), resumed.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(opt.state_dict(), continued_opt.state_dict(), atol=0, rtol=0)
    content = SimpleNamespace(test=(prefix, names), coarse_truth=target.roll(1).numpy())
    left = r.evaluate(model, content, target.numpy())
    right = r.evaluate(resumed, content, target.numpy())
    assert left.keys() == right.keys()
    assert {'coarse_pred', 'hard_coarse_pred', 'base_pred', 'hard_base_pred', 'hard_pred'} <= left.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key])
    assert model.training and resumed.training
