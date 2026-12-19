import pytest
import torch
from torch.nn import functional as F

import e1_train as train
import e7_transfer as transfer
from test_e4_path import X, base_model, one_thread


def make_model():
    return train.build_model(base_model(), dict(mode='split', gain_side='key', residual_rank=4,
                                               path_only=True, path_grad='ste', seed=7,
                                               spread=.025, offset=0., public=.25))


def write_bank(optimizer, parameter, gradient):
    optimizer.zero_grad(set_to_none=True)
    before = parameter.detach().clone()
    parameter.grad = gradient
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return before


def test_displacement_matches_adamw_and_direct_position_scores():
    model = make_model()
    private = model.adapters[0].private
    optimizer = train.adapter_optimizer(model, .015)
    rng = torch.Generator().manual_seed(72)
    for _ in range(3):
        before = write_bank(optimizer, private, torch.randn(private.shape, generator=rng))
    now = private.detach()
    delta, clock = transfer.adam_displacement(optimizer.state[private], optimizer.param_groups[0])
    assert clock == 3
    torch.testing.assert_close(delta, now - before, atol=7e-8, rtol=2e-6)
    h = torch.randn(2, 3, model.base.dim, generator=rng)
    g = torch.randn(h.shape, generator=rng)
    current, last = transfer.position_scores(h, g, now, delta)
    for batch in range(h.shape[0]):
        for position in range(h.shape[1]):
            for route in range(3):
                def score(bank):
                    a, b = bank[route]
                    return -(g[batch, position] @ (b.T @ (a @ h[batch, position])))

                torch.testing.assert_close(current[batch, position, route], score(now))
                torch.testing.assert_close(last[batch, position, route], score(now) - score(before),
                                           atol=2e-7, rtol=2e-5)
    assert (last > 0).any() and (last < 0).any()
    empty = torch.zeros_like(last)
    torch.testing.assert_close(transfer.soft_targets(empty), empty.new_full((*empty.shape[:-1], 4), .25),
                               atol=0., rtol=0.)


def test_shuffle_keeps_each_positions_label_load():
    scores = torch.tensor([[[1., 2., 3.], [-4., -5., -6.]], [[3., 1., 2.], [0., 0., 0.]],
                           [[2., 3., 1.], [1., -2., 3.]]])
    labels = transfer.soft_targets(scores)
    rolled = labels.roll(1, dims=0)
    torch.testing.assert_close(rolled[1:], labels[:-1], atol=0., rtol=0.)
    torch.testing.assert_close(rolled[0], labels[-1], atol=0., rtol=0.)
    torch.testing.assert_close(rolled.sum(0), labels.sum(0))
    assert not torch.equal(rolled.argmax(-1), labels.argmax(-1))


@pytest.mark.parametrize('method', ('last', 'current', 'shuffle'))
def test_capture_teacher_changes_only_gate_gradients(method):
    model = make_model()
    adapter = model.adapters[1]
    optimizer = train.adapter_optimizer(model, .015)
    rng = torch.Generator().manual_seed(16)
    write_bank(optimizer, adapter.private, torch.randn(adapter.private.shape, generator=rng))
    with torch.no_grad():
        adapter.gate.bias[1] = .6

    def forward():
        return model(X, path_grad='ste', trace_choices=True)

    expected = forward()
    with transfer.capture(model, 2) as captured:
        out = forward()
        loss = F.cross_entropy(out['logits'][:, -1], X[:, 0]) + .01 * out['aux']
        loss.backward()
    for key in expected:
        torch.testing.assert_close(out[key], expected[key], atol=0., rtol=0.)
    forward()
    assert len(captured.records) == 1 and captured.layer == 1
    (h, residual, probabilities, chosen), = captured.records
    assert not h.requires_grad and residual.grad[:, 0].abs().max() > 0.
    torch.testing.assert_close(chosen, out['route_choices'][1], atol=0., rtol=0.)
    torch.testing.assert_close(probabilities, out['route_probs'][1], atol=0., rtol=0.)
    original = {p: p.grad.clone() if p.grad is not None else None for p in model.parameters()}
    state = optimizer.state[adapter.private]
    snapshot = {key: value.clone() for key, value in state.items()}
    params = tuple(adapter.gate.parameters())
    coefficient = .4
    with torch.no_grad():
        delta, _ = transfer.adam_displacement(state, optimizer.param_groups[1])
        cur, last = transfer.position_scores(h, residual.grad, adapter.private, delta)
        last_labels = transfer.soft_targets(last)
        target = {'last': last_labels, 'current': transfer.soft_targets(cur),
                  'shuffle': last_labels.roll(1, dims=0)}[method]
    raw = -(target * adapter.gate(h).log_softmax(-1)).sum(-1).mean()
    teacher_gradients = dict(zip(params, torch.autograd.grad(raw * coefficient, params), strict=True))
    metrics = transfer.teach(captured, optimizer, method, coefficient, .95)
    assert metrics['transfer_layer'] == metrics['transfer_clock'] == 1
    assert metrics['transfer_supervised'] == metrics['transfer_eligible'] == X.numel()
    assert metrics['transfer_raw'] == pytest.approx(float(raw.detach()))
    assert metrics['transfer_acc'] == pytest.approx(float((chosen == last_labels.argmax(-1)).float().mean()))
    padded = F.pad(last, (1, 0))
    expected_gain = sum(float(padded[b, t, chosen[b, t]] - padded[b, t, chosen[b - 1, t]])
                        for b in range(X.shape[0]) for t in range(X.shape[1]))
    assert metrics['transfer_gain'] == pytest.approx(expected_gain, abs=1e-8)
    assert all(type(value) in (float, int) for value in metrics.values())
    assert any(grad.count_nonzero() for grad in teacher_gradients.values())
    for param, grad in original.items():
        if param in teacher_gradients:
            torch.testing.assert_close(param.grad, grad + teacher_gradients[param])
        elif grad is None:
            assert param.grad is None
        else:
            torch.testing.assert_close(param.grad, grad, atol=0., rtol=0.)
    train.verify_tree(state, snapshot)


@pytest.mark.parametrize('method', ('last', 'current', 'shuffle'))
@pytest.mark.parametrize('protected', (False, True))
def test_no_state_or_no_coverage_does_not_write_gate(method, protected):
    model = make_model()
    adapter = model.adapters[0]
    optimizer = train.adapter_optimizer(model, .015)
    if protected:
        write_bank(optimizer, adapter.private, torch.ones_like(adapter.private))
        with torch.no_grad():
            adapter.gate.bias[0] = 20.
    with transfer.capture(model, 1) as captured:
        # The hard deployment path itself contributes no gate derivatives.
        model(X)['logits'][:, -1].square().mean().backward()
    result = transfer.teach(captured, optimizer, method, .4, .95)
    assert result == dict(transfer_raw=0., transfer_coefficient=.4, transfer_weighted=0.,
                          transfer_layer=0, transfer_eligible=0 if protected else X.numel(),
                          transfer_supervised=0, transfer_clock=int(protected), transfer_acc=0.,
                          transfer_null_acc=0., transfer_gain=0., transfer_cur_gain=0.,
                          transfer_oracle=0., transfer_agree=0.)
    assert all(param.grad is None for param in adapter.gate.parameters())
