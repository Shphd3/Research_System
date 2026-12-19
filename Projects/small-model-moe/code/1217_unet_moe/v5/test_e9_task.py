import pytest
import torch
from torch.nn import functional as F

import e9_task as task
import nat_data
from e1_model import E1
from test_e4_path import X, base_model, one_thread


def labels_for(words, groups):
    return task.task_labels(words[:, :-1], words[:, 1:], groups <= 1)


def check_masks(words, groups):
    actual = labels_for(words, groups)
    expected = nat_data.test_masks(words.numpy(), groups.numpy())
    assert actual.dtype == torch.int64 and actual.device == words.device
    for i, name in enumerate(task.TASK_CLASSES):
        torch.testing.assert_close(actual == i, torch.from_numpy(expected[name]))
    return actual


def test_overlapping_pairs_and_short_sequences():
    groups = torch.tensor([0, 1, 2, 2, 2])
    words = torch.tensor([[2, 3, 3, 3, 4, 2, 3, 0]])
    assert check_masks(words, groups).tolist() == [[1, 3, 2, 1, 3, 2, 0]]
    assert check_masks(torch.tensor([[2, 2], [0, 2], [2, 1]]), groups).tolist() == [[3], [1], [0]]
    assert check_masks(torch.tensor([[2, 2, 2]]), groups).tolist() == [[3, 2]]


def test_labels_match_numpy_at_training_shape():
    rng = torch.Generator().manual_seed(41)
    groups = torch.randint(5, (61,), generator=rng)
    words = torch.randint(len(groups), (16, 257), generator=rng)
    actual = check_masks(words, groups)
    assert actual.shape == (16, 256) and set(actual.flatten().tolist()) == {0, 1, 2, 3}


def query_model(mode, *, side='query'):
    return E1(base_model(), mode, gain_side=side, residual_rank=4, spread=.025, offset=0., public=.25)


@pytest.mark.parametrize('mode', ('continuous', 'split'))
@pytest.mark.parametrize('method', ('aligned', 'shuffle'))
def test_balanced_teacher_adds_only_gate_gradients(mode, method):
    model = query_model(mode)
    rng = torch.Generator().manual_seed(72)
    with torch.no_grad():
        for adapter in model.adapters:
            adapter.gate.weight.copy_(.2 * torch.randn(adapter.gate.weight.shape, generator=rng))
            adapter.gate.bias.copy_(.2 * torch.randn(adapter.gate.bias.shape, generator=rng))
    options = dict(path_grad='ste') if mode == 'split' else {}
    with torch.no_grad():
        reference = model(X, **options)['logits']
    activations = []

    def retain(module, args, output):
        output.retain_grad()
        activations.append(output)

    handlers = [layer.norm1.register_forward_hook(retain) for layer in model.base.layers]
    try:
        with task.capture(model) as records:
            result = model(X, **options)
    finally:
        for handle in handlers:
            handle.remove()
    torch.testing.assert_close(result['logits'], reference, atol=0., rtol=0.)
    (F.cross_entropy(result['logits'].flatten(0, 1), X.roll(-1, 1).flatten()) + .01 * result['aux']).backward()
    assert len(records) == len(activations) == 3
    for (h, gate), output, adapter in zip(records, activations, model.adapters, strict=True):
        assert not h.requires_grad and gate is adapter.gate
        torch.testing.assert_close(h, output.detach(), atol=0., rtol=0.)
    inputs = [h.grad.clone() for h in activations]
    ordinary = {p: p.grad.clone() if p.grad is not None else None for p in model.parameters()}
    # Three present classes with unequal counts. Class 3 has no targets.
    labels = torch.tensor([[0, 0, 0, 1, 0, 2], [2, 0, 1, 0, 0, 0]])
    rolled = labels.flip(0)
    scores = [gate(h) for h, gate in records]

    def reference_loss(targets):
        losses = [F.cross_entropy(logits[targets == i], targets[targets == i])
                  for logits in scores for i in (0, 1, 2)]
        return torch.stack(losses).mean()

    aligned, shuffled = reference_loss(labels), reference_loss(rolled)
    assert not torch.isclose(aligned, shuffled)
    expected = aligned if method == 'aligned' else shuffled
    coefficient = .7
    gates = [p for _, gate in records for p in gate.parameters()]
    added = dict(zip(gates, torch.autograd.grad(coefficient * expected, gates), strict=True))
    fields = task.teach(records, labels, method, coefficient)
    assert set(fields) == set(task.TASK_FIELDS) and fields['task_depth'] == 3
    assert all(type(value) in (int, float) for value in fields.values())
    assert fields['task_raw'] == pytest.approx(float(expected.detach()))
    assert fields['task_weighted'] == pytest.approx(coefficient * float(expected.detach()))
    assert fields['task_coefficient'] == coefficient
    picks = torch.stack([logits.detach().argmax(-1) for logits in scores])
    for i in range(4):
        assert fields[f'task_count_{i}'] == int((labels == i).sum())
        assert fields[f'task_hit_{i}'] == int(((picks == i) & (labels == i)).sum())
        assert fields[f'task_null_hit_{i}'] == int(((picks == i) & (rolled == i)).sum())
    for param, before in ordinary.items():
        if param in added:
            torch.testing.assert_close(param.grad, before + added[param])
        elif before is None:
            assert param.grad is None
        else:
            torch.testing.assert_close(param.grad, before, atol=0., rtol=0.)
    for output, before in zip(activations, inputs, strict=True):
        torch.testing.assert_close(output.grad, before, atol=0., rtol=0.)


def test_empty_supervision_has_only_coefficient_and_no_gradients():
    model = query_model('continuous')
    with task.capture(model) as records:
        model(X)
    result = task.teach(records, torch.empty((2, 0), dtype=torch.long), 'aligned', .6)
    assert result == task.zero_fields(.6)
    assert set(result) == set(task.TASK_FIELDS) and result['task_coefficient'] == .6
    assert all(value == 0 for key, value in result.items() if key != 'task_coefficient')
    assert all(p.grad is None for p in model.parameters())


def test_capture_removes_hooks_after_forward_exception(monkeypatch):
    model = query_model('split')

    def fail(*args, **kwargs):
        raise RuntimeError('forward failed')

    with pytest.raises(RuntimeError, match='forward failed'):
        with monkeypatch.context() as patch:
            patch.setattr(model.adapters[1], 'forward', fail)
            with task.capture(model) as records:
                model(X)
    assert len(records) == 2
    model(X)
    assert len(records) == 2
    with task.capture(model) as next_records:
        model(X)
    assert len(next_records) == 3
    with pytest.raises(AssertionError), task.capture(query_model('split', side='key')):
        pytest.fail('capture accepted key residuals')
