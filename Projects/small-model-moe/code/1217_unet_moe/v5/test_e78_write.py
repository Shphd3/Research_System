from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e78_write as write
from test_e76_focus import config, one_thread, pair


trainer = write.trainer
SOURCE = torch.tensor([[1, 2, 1, 2, 1, 3, 2], [4, 5, 6, 7, 8, 9, 10]])
TARGET = torch.tensor([[1, 3, 1, 3, 1, 4, 2], [5, 2, 4, 2, 4, 2, 3]])


def fixture(rule):
    cfg = config(rule)
    _, model = pair(cfg)
    focus = model.adapters[4].focus
    weight = focus.projection.weight
    with torch.no_grad():
        weight.copy_(torch.arange(weight.numel()).reshape_as(weight) * .013)
    optimizer = trainer.adapter_optimizer(model, cfg['adapter_lr'])
    group = optimizer.param_groups[4]
    weight.grad = torch.linspace(-.2, .4, weight.numel()).reshape_as(weight)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.train().requires_grad_(False)
    weight.requires_grad_(True)
    return model, focus, optimizer, group


@pytest.mark.parametrize('rule', ('fixed', 'learn'))
def test_factual_autograd_and_policy_conservation(rule):
    model, focus, _, _ = fixture(rule)
    x, y = SOURCE[:, :-1], SOURCE[:, 1:]
    with patch.object(torch.autograd, 'grad', wraps=torch.autograd.grad) as backward:
        gradients, allocation, total, checks = write.source_gradients(model, focus, x, y)
    backward.assert_called_once()
    assert checks['source_n'] == x.numel() and checks['factual_grad_norm'] > 0.
    assert tuple(gradients) == write.POLICIES
    for grad in gradients.values():
        torch.testing.assert_close(grad.sum(0), total, atol=write.GRAD_ATOL, rtol=write.GRAD_RTOL)
    np.testing.assert_allclose(allocation['factual'], allocation['shuffle'], atol=1e-12, rtol=0.)
    assert not torch.equal(gradients['factual'], gradients['shuffle'])
    assert allocation['equal'] == (x.numel() / 2,) * 2
    assert all(param.grad is None for param in model.parameters())


def test_adam_matches_real_optimizer_with_old_moments():
    _, focus, optimizer, group = fixture('fixed')
    weight = focus.projection.weight
    state = optimizer.state[weight]
    before = deepcopy(optimizer.state_dict())
    original = weight.detach().clone()
    assert state['step'].item() == 1 and state['exp_avg'].count_nonzero()
    gradient = torch.full_like(write.q_blocks(original), .05)
    for q_grad in (gradient, torch.zeros_like(gradient)):
        local = write.adam_q(original, q_grad, group, state)
        independent = torch.nn.Parameter(original.clone())
        reference = torch.optim.AdamW([independent], lr=group['lr'], betas=group['betas'],
                                      eps=group['eps'], weight_decay=group['weight_decay'], foreach=False)
        reference.state[independent] = deepcopy(state)
        independent.grad = torch.zeros_like(independent)
        independent.grad[:2] = q_grad[0]
        independent.grad[4:6] = q_grad[1]
        reference.step()
        trainer.verify_tree(local, torch.stack((independent[:2], independent[4:6])).detach())
        assert (local != write.q_blocks(original)).any()
    trainer.verify_tree(optimizer.state_dict(), before)
    trainer.verify_tree(weight.detach(), original)
    trainer.verify_tree(write.norm_q(original, torch.zeros_like(gradient)), write.q_blocks(original))
    torch.testing.assert_close((write.norm_q(original, gradient) - write.q_blocks(original)).norm(),
                               torch.tensor(.03), atol=1e-7, rtol=0.)


def test_target_replacement_writes_only_q_and_restores_output():
    model, focus, _, _ = fixture('fixed')
    weight = focus.projection.weight
    original = weight.detach().clone()
    x, y = TARGET[:, :-1], TARGET[:, 1:]
    masks = write.data.test_masks(TARGET.numpy(), np.arange(13) % 3, batch=2)
    with torch.no_grad():
        logits = model(x)['logits']
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction='none').reshape_as(y)
    observed = []

    def capture(module, args, output):
        observed.append(module.weight.detach().clone())

    with focus.projection.register_forward_hook(capture):
        zero = write.target_sums(model, weight, original, write.q_blocks(original), x, y, masks)
        replacement = write.q_blocks(original) + .2
        moved = write.target_sums(model, weight, original, replacement, x, y, masks)
    np.testing.assert_array_equal(zero, write.nr.document_sums(loss.numpy(), masks))
    assert not np.array_equal(moved, zero)
    trainer.verify_tree(observed[0], original)
    expected = original.clone()
    expected[:2] = replacement[0]
    expected[4:6] = replacement[1]
    trainer.verify_tree(observed[1], expected)
    with torch.no_grad():
        trainer.verify_tree(model(x)['logits'], logits)
    trainer.verify_tree(weight.detach(), original)


def test_block_budget_and_document_denominators():
    model, focus, optimizer, group = fixture('learn')
    before = deepcopy(model.state_dict())
    state = optimizer.state[focus.projection.weight]
    saved = deepcopy(optimizer.state_dict())
    masks = write.data.test_masks(TARGET.numpy(), np.arange(13) % 3, batch=2)
    with patch.object(model, 'forward', wraps=model.forward) as forward:
        sums, rows = write.measure_block(model, focus, group, state, (SOURCE[:, :-1], SOURCE[:, 1:]),
                                         (TARGET[:, :-1], TARGET[:, 1:]), masks)
    assert forward.call_count == 1 + 12
    assert len(rows) == 5 and sums.dtype == np.float64
    counts = write.bucket_counts(masks)
    assert counts[:, 0].tolist() == [6, 6]
    levels = {(row['condition'], row['bucket']): row
              for row in write.level_rows('fixture', sums[None], counts[None])}
    for i, condition in enumerate(write.CONDITIONS):
        for b, bucket in enumerate(write.nr.BUCKETS):
            assert levels[condition, bucket]['n'] == int(counts[:, b].sum())
            assert levels[condition, bucket]['nll_sum'] == sums[i, :, b].sum()
    unwritten, zero, factual, shuffle = sums[:4, :, 0].sum(axis=1)
    row = levels['adam_factual', 'all']
    assert row['gain_vs_reference'] == (zero - factual) / 12
    assert row['gain_vs_unwritten'] == (unwritten - factual) / 12
    assert row['gain_vs_shuffle'] == (shuffle - factual) / 12
    assert levels['norm_factual', 'all']['reference'] == 'unwritten'
    trainer.verify_tree(model.state_dict(), before)
    trainer.verify_tree(optimizer.state_dict(), saved)
    assert all(row['fixed_displacement_norm'] == pytest.approx(.03, abs=1e-7) for row in rows)
