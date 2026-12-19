from io import BytesIO

import pytest
import torch
import torch.nn.functional as F

from qk_core import AdamState, Head, evaluate, fork, step


def batch():
    x = torch.zeros(64, 45, dtype=torch.long)
    x[:, 2:32:8] = torch.tensor([15, 15, 16, 16])
    x[:, 4:32:8] = torch.tensor([39, 40, 39, 40])
    x[:, 7:32:8] = torch.tensor([55, 56, 57, 58])
    x[:, 37] = 39 + torch.arange(64) % 2
    x[:, 40] = 23 + torch.arange(64) % 16
    x[:, 42] = 71 + torch.arange(64) % 12
    x[:, 43] = 83 + (torch.arange(64) // 8) % 12
    x[:, 44] = 14
    y = (torch.arange(64) // 3) % 4
    return x, y


def head():
    torch.manual_seed(23)
    return Head(7, 5, dtype=torch.float64)


def test_reordering_records_only_reorders_attention():
    model = head()
    x, _ = batch()
    order = torch.tensor([2, 0, 3, 1])
    reordered = x.clone()
    reordered[:, :32] = x[:, :32].reshape(-1, 4, 8)[:, order].reshape(-1, 32)
    logits, attention = evaluate(model, x)
    changed_logits, changed_attention = evaluate(model, reordered)
    torch.testing.assert_close(changed_logits, logits, rtol=0, atol=1e-14)
    torch.testing.assert_close(changed_attention, attention[:, order], rtol=0, atol=1e-14)


def test_shared_query_can_reverse_its_item_preference():
    model = Head(2, 1, dtype=torch.float64)
    x, _ = batch()
    x = x[:1].repeat(2, 1)
    x[:, 42] = torch.tensor([71, 72])
    with torch.no_grad():
        for param in (model.Q, model.K, model.A, model.U):
            param.zero_()
        model.B.fill_(1.)
        model.A[1, 0] = 1.
        model.U[0, 16] = -2.
        model.Q[0, 0, 0] = model.Q[0, 16, 1] = 4.
        model.K[0, 0, 0], model.K[0, 1, 0] = 1., -1.
        model.K[0, 8, 1], model.K[0, 9, 1] = 1., -1.
    logits, attention = evaluate(model, x)
    assert attention.argmax(1).tolist() == logits.argmax(1).tolist() == [0, 1]


def test_warmup_forks_share_initial_predictions_and_reset_moments():
    model = head()
    x, y = batch()
    warm = AdamState(model)
    initial_condition = {name: getattr(model, name).clone() for name in ('A', 'B', 'U')}
    step(model, warm, x, y, lr_q=.003, lr_c=0., lr_v=.002)
    assert warm.condition_steps.item() == 0
    for name, initial in initial_condition.items():
        torch.testing.assert_close(getattr(model, name), initial, atol=0, rtol=0)
    group = torch.arange(len(x)) % 4
    before = torch.get_rng_state()
    expected = evaluate(model, x)
    for mode in ('shared', 'tied', 'oracle', 'permuted'):
        clone, state = fork(model, mode)
        assert all(not value.count_nonzero() for value in state.buffers())
        proposed = evaluate(clone, x, group if mode in ('oracle', 'permuted') else None)
        torch.testing.assert_close(proposed, expected, rtol=0, atol=0)
        if mode == 'tied':
            torch.testing.assert_close(clone(x, group), expected, rtol=0, atol=0)
            assert clone.budget()['effective_parameters'] == model.budget()['effective_parameters']
            assert clone.budget()['qk_stored'] == 4 * clone.budget()['qk_effective']
        assert clone.budget()['forward_mac_per_example'] == model.budget()['forward_mac_per_example']
    torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)


@pytest.mark.parametrize('mode', ['shared', 'oracle'])
def test_qk_and_shared_blocks_match_independent_torch_adam(mode):
    model, state = fork(head(), mode)
    x, y = batch()
    group = torch.arange(len(x)) % 4 if mode == 'oracle' else torch.zeros(len(x), dtype=torch.long)
    qk_refs, qk_opts = [], []
    for i in range(model.Q.shape[0]):
        parameters = [torch.nn.Parameter(tensor[i].detach().clone()) for tensor in (model.Q, model.K)]
        qk_refs.append(parameters)
        qk_opts.append(torch.optim.Adam(parameters, lr=.001 * (i + 1), betas=(.9, .95), eps=1e-8))
    shared = head()
    shared_opt = torch.optim.Adam([{'params': [shared.A, shared.B, shared.U], 'lr': .002},
                                   {'params': [shared.V], 'lr': .004}], betas=(.9, .95), eps=1e-8)
    for shift in range(3):
        current_y = y.roll(shift)
        current_group = group if shift != 1 else group % 2
        shared_opt.zero_grad(set_to_none=True)
        for i, (weights, optimizer) in enumerate(zip(qk_refs, qk_opts, strict=True)):
            use = current_group == i
            if not use.any():
                continue
            optimizer.zero_grad(set_to_none=True)
            # A one-slot reader computes only this group's examples. Gradients
            # are scaled by the full batch, including for shared A/B/U and V.
            from torch.func import functional_call
            prediction, _ = functional_call(shared, {'Q': weights[0][None], 'K': weights[1][None]}, (x[use],))
            (F.cross_entropy(prediction, current_y[use], reduction='sum') / len(y)).backward()
            optimizer.step()
        shared_opt.step()
        rates = tuple(.001 * (i + 1) for i in range(4)) if mode == 'oracle' else .001
        step(model, state, x, current_y, current_group if mode == 'oracle' else None,
             lr_q=rates, lr_c=.002, lr_v=.004)
        for i, (weights, optimizer) in enumerate(zip(qk_refs, qk_opts, strict=True)):
            for name, reference in zip(('Q', 'K'), weights, strict=True):
                torch.testing.assert_close(getattr(model, name)[i], reference, rtol=0, atol=1e-13)
                reference_state = optimizer.state[reference]
                assert state.qk_steps[i] == reference_state['step']
                for suffix, key in (('_m', 'exp_avg'), ('_v', 'exp_avg_sq')):
                    torch.testing.assert_close(getattr(state, name + suffix)[i], reference_state[key], rtol=0, atol=1e-13)
        for name in ('A', 'B', 'U', 'V'):
            torch.testing.assert_close(getattr(model, name), getattr(shared, name), rtol=0, atol=1e-13)


def test_tied_combines_group_displacements_and_keeps_exact_equality():
    model = head()
    tied, ts = fork(model, 'tied')
    oracle, os = fork(model, 'oracle')
    x, y = batch()
    group = torch.arange(len(x)) % 4
    rates = dict(lr_q=(.002, .003, .004, .005), lr_c=.001, lr_v=.006)
    dt = step(tied, ts, x, y, group, **rates)
    do = step(oracle, os, x, y, group, **rates)
    for name in ('Q', 'K'):
        original = getattr(model, name)
        separate = getattr(oracle, name) - original
        actual = getattr(tied, name)
        torch.testing.assert_close(actual[0] - original[0], separate.sum(0), rtol=0, atol=1e-14)
        assert torch.equal(actual, actual[:1].expand_as(actual))
        torch.testing.assert_close(dt['delta_norm'][name], (actual - original).flatten(1).norm(dim=1))
        torch.testing.assert_close(dt['grad_norm'][name], do['grad_norm'][name], rtol=0, atol=0)
    torch.testing.assert_close(ts.state_dict(), os.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize('mode', ['tied', 'oracle', 'permuted'])
def test_unloaded_group_clocks_and_momentum_do_not_advance(mode):
    model, state = fork(head(), mode)
    x, y = batch()
    step(model, state, x, y, torch.arange(len(x)) % 4, lr_q=.003, lr_c=.002, lr_v=.001)
    weights = {key: value.clone() for key, value in model.state_dict().items()}
    clocks = {key: value.clone() for key, value in state.state_dict().items()}
    report = step(model, state, x, y, torch.zeros(len(x), dtype=torch.long), lr_q=.003, lr_c=0., lr_v=0.)
    assert report['loads'].tolist() == [64, 0, 0, 0]
    assert state.qk_steps.tolist() == [2, 1, 1, 1]
    for name in ('Q', 'K'):
        for suffix in ('_m', '_v'):
            key = name + suffix
            assert torch.equal(getattr(state, key)[1:], clocks[key][1:])
        if mode != 'tied':
            assert torch.equal(getattr(model, name)[1:], weights[name][1:])
        else:
            assert torch.equal(getattr(model, name), getattr(model, name)[:1].expand_as(getattr(model, name)))
    for name in ('A', 'B', 'U', 'V'):
        assert torch.equal(getattr(model, name), weights[name])
        for suffix in ('_m', '_v'):
            assert torch.equal(getattr(state, name + suffix), clocks[name + suffix])
    assert state.condition_steps.item() == state.value_steps.item() == 1
    qk = {name: getattr(model, name).clone() for name in ('Q', 'K')}
    qk_state = {name: value.clone() for name, value in state.state_dict().items() if name.startswith(('Q', 'K', 'qk'))}
    step(model, state, x, y, torch.zeros(len(x), dtype=torch.long), lr_q=0., lr_c=.002, lr_v=.001)
    for name, value in qk.items():
        assert torch.equal(getattr(model, name), value)
    for name, value in qk_state.items():
        assert torch.equal(getattr(state, name), value)


@pytest.mark.parametrize('mode', ['shared', 'tied', 'oracle', 'permuted'])
def test_serialized_state_replays_the_next_step_bitwise(mode):
    model, state = fork(head(), mode)
    x, y = batch()
    group = None if mode == 'shared' else torch.arange(len(x)) % 4
    settings = dict(lr_q=.003, lr_c=.002, lr_v=.001)
    step(model, state, x, y, group, **settings)
    file = BytesIO()
    torch.save((model.state_dict(), state.state_dict()), file)
    file.seek(0)
    loaded_model, loaded_state = torch.load(file, weights_only=True)
    resumed = Head(7, 5, mode=mode, dtype=torch.float64)
    resumed_state = AdamState(resumed)
    resumed.load_state_dict(loaded_model)
    resumed_state.load_state_dict(loaded_state)
    first = step(model, state, x, y.roll(1), group, **settings)
    second = step(resumed, resumed_state, x, y.roll(1), group, **settings)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(model.state_dict(), resumed.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(state.state_dict(), resumed_state.state_dict(), rtol=0, atol=0)
