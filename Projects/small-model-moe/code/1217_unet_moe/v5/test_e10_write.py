from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e10_write as write
from e1_model import E1
from nat_data import test_masks as bucket_masks
from test_e4_path import base_model, one_thread


WORDS = torch.tensor([[2, 3, 3, 3, 4, 2, 3, 0], [0, 4, 2, 4, 2, 1, 3, 0]])


def groups():
    return torch.arange(13) <= 1, torch.arange(2), torch.arange(2, 13)


def model_for(mode):
    model = E1(base_model(), mode, residual_rank=4, gain_side='query', public=.25, offset=0., spread=.025)
    with torch.no_grad():
        for adapter in model.adapters:
            adapter.gate.bias[1] = 2.
    return model


def private(model):
    return tuple(adapter.private for adapter in model.adapters)


def forward(model, x):
    options = dict(path_grad='ste') if model.mode == 'split' else {}
    return model(x, **options)


def answer_loss(logits, y, selected):
    return F.cross_entropy(logits[selected][:, 2:].float(), y[selected] - 2, reduction='sum') / y.numel()


@pytest.mark.parametrize('mode', ('continuous', 'split'))
def test_private_gradient_matches_independent_answer_loss_and_preserves_native_gradients(mode):
    model = model_for(mode)
    reference = deepcopy(model)
    x, y = WORDS[:, :-1], WORDS[:, 1:]
    masks = bucket_masks(WORDS.numpy(), np.array([0, 1] + [2] * 11))
    selected = torch.from_numpy(masks['tail_first'])
    out = forward(model, x)
    expected = forward(reference, x)
    loss = answer_loss(expected['logits'], y, selected)
    expected_gradients = torch.autograd.grad(loss, private(reference), retain_graph=True)
    rng = torch.random.get_rng_state()
    replacement, fields = write.write_gradients(model, out['logits'], x, y, groups(), 'first', 3)
    torch.testing.assert_close(torch.random.get_rng_state(), rng, atol=0., rtol=0.)
    assert all(param.grad is None for param in model.parameters())
    assert len(replacement) == 3
    for actual, target in zip(replacement, expected_gradients, strict=True):
        assert not actual.requires_grad and actual.count_nonzero()
        torch.testing.assert_close(actual, target)
    n_first = int(selected.sum())
    assert fields == dict(write_loss=pytest.approx(float(loss.detach())), write_count=n_first, write_first=n_first,
                          write_tail=int(masks['tail'].sum()), write_denominator=y.numel())
    for output in (out, expected):
        (F.cross_entropy(output['logits'].flatten(0, 1), y.flatten()) + .01 * output['aux']).backward()
    for actual, target in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, target.grad, atol=0., rtol=0.)
    original = torch.cat([parameter.grad.flatten() for parameter in private(model)]).double()
    new = torch.cat([gradient.flatten() for gradient in replacement]).double()
    buffers = [parameter.grad for parameter in private(model)]
    diagnostics = write.replace_gradients(model, replacement)
    assert diagnostics == dict(write_cosine=pytest.approx(float(F.cosine_similarity(original, new, dim=0))),
                               write_original_norm=pytest.approx(float(original.norm())),
                               write_new_norm=pytest.approx(float(new.norm())))
    assert set(fields | diagnostics) == set(write.WRITE_FIELDS) and len(write.WRITE_FIELDS) == 8
    private_ids = {id(parameter) for parameter in private(model)}
    for actual, target in zip(model.parameters(), reference.parameters(), strict=True):
        if id(actual) not in private_ids:
            torch.testing.assert_close(actual.grad, target.grad, atol=0., rtol=0.)
    for parameter, buffer, gradient in zip(private(model), buffers, replacement, strict=True):
        assert parameter.grad is buffer
        torch.testing.assert_close(buffer, gradient, atol=0., rtol=0.)


def test_last_answer_reaches_early_query_residual_through_upper_layers():
    model = model_for('split')
    words = torch.tensor([[0, 1, 0, 1, 0, 2]])
    x, y = words[:, :-1], words[:, 1:]
    captured = []
    handle = model.adapters[0].register_forward_hook(lambda module, args, out: captured.append(out[0]))
    try:
        logits = forward(model, x)['logits']
    finally:
        handle.remove()
    selected = torch.zeros_like(y, dtype=torch.bool)
    selected[:, -1] = True
    loss = answer_loss(logits, y, selected)
    residual_gradient, first_private = torch.autograd.grad(loss, (captured[0], private(model)[0]), retain_graph=True)
    assert residual_gradient[:, 1:-1].count_nonzero()
    gradients, fields = write.write_gradients(model, logits, x, y, groups(), 'first', 1)
    assert fields['write_first'] == fields['write_tail'] == fields['write_count'] == 1
    torch.testing.assert_close(gradients[0], first_private)


def test_random_matches_seeded_sampling_without_replacement_in_both_methods():
    model = model_for('continuous')
    x, y = WORDS[:, :-1], WORDS[:, 1:]
    masks = bucket_masks(WORDS.numpy(), np.array([0, 1] + [2] * 11))
    first = torch.from_numpy(masks['tail_first']).flatten()
    tail = torch.from_numpy(masks['tail']).flatten().nonzero(as_tuple=True)[0]
    logits = forward(model, x)['logits']
    rng = torch.random.get_rng_state()
    step = 9
    permutation = torch.randperm(tail.numel(), generator=torch.Generator().manual_seed(121825 + step))
    rows = tail[permutation[:int(first.sum())]]
    selected = torch.zeros(y.numel(), dtype=torch.bool)
    selected[rows] = True
    assert int(selected.sum()) == int(first.sum()) and not torch.equal(first, selected)
    expected = answer_loss(logits, y, selected.reshape_as(y))
    samples = []
    randperm = torch.randperm

    def record(size, *, generator, device):
        result = randperm(size, generator=generator, device=device)
        samples.append(result)
        return result

    with patch.object(torch, 'randperm', side_effect=record):
        _, first_fields = write.write_gradients(model, logits, x, y, groups(), 'first', step)
        actual, fields = write.write_gradients(model, logits, x, y, groups(), 'random', step)
    assert len(samples) == 2
    for sample in samples:
        torch.testing.assert_close(sample, permutation, atol=0., rtol=0.)
    torch.testing.assert_close(torch.random.get_rng_state(), rng, atol=0., rtol=0.)
    assert fields['write_count'] == first_fields['write_count'] == len(rows)
    assert fields['write_first'] == int(first[rows].sum()) and fields['write_tail'] == len(tail)
    assert fields['write_denominator'] == y.numel() and fields['write_loss'] == pytest.approx(float(expected.detach()))
    for gradient, target in zip(actual, torch.autograd.grad(expected, private(model)), strict=True):
        torch.testing.assert_close(gradient, target)


@pytest.mark.parametrize('method', ('first', 'random'))
def test_mix_without_tail_first_fails(method):
    model = model_for('split')
    words = torch.tensor([[2, 2, 2, 2]])
    x, y = words[:, :-1], words[:, 1:]
    with pytest.raises(AssertionError, match='requires a tail-first answer'):
        write.write_gradients(model, forward(model, x)['logits'], x, y, groups(), method, 1)


def test_public_first_step_keeps_zero_private_gradients_and_zero_norms():
    model = model_for('split')
    with torch.no_grad():
        for adapter in model.adapters:
            adapter.gate.bias.zero_()
    x, y = WORDS[:, :-1], WORDS[:, 1:]
    out = forward(model, x)
    gradients, _ = write.write_gradients(model, out['logits'], x, y, groups(), 'first', 1)
    F.cross_entropy(out['logits'].flatten(0, 1), y.flatten()).backward()
    assert write.replace_gradients(model, gradients) == dict.fromkeys(write.WRITE_GRAD_FIELDS, 0.)
    assert all(not p.grad.any() for p in private(model))
    assert write.zero_fields() == dict.fromkeys(write.WRITE_FIELDS, 0)


def test_replacement_checks_all_gradients_before_any_write():
    model = model_for('continuous')
    parameters = private(model)
    replacements = tuple(torch.zeros_like(parameter) for parameter in parameters)
    with pytest.raises(AssertionError, match='native backward'):
        write.replace_gradients(model, replacements)
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    for bad in (replacements[-1][0], replacements[-1].double(), torch.full_like(replacements[-1], torch.nan)):
        with pytest.raises(AssertionError):
            write.replace_gradients(model, (*replacements[:-1], bad))
        assert all(parameter.grad.eq(1).all() for parameter in parameters)
    diagnostics = write.replace_gradients(model, replacements)
    assert diagnostics['write_original_norm'] > 0.
    assert diagnostics['write_new_norm'] == diagnostics['write_cosine'] == 0.
