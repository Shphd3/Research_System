from copy import deepcopy
from itertools import permutations

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e110_pulse as pulse
import e112_residue as residue


class AnswerModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[.2, -.1, .3], [.1, .3, -.2]]))
        self.balance_updates = []

    def forward(self, x, *, last):
        assert last and not torch.backends.cuda.matmul.allow_tf32
        return dict(logits=self.weight[x[:, -1]], aux=self.weight.square().sum(),
                    loads=self.weight.new_tensor([[.25, .75]]))

    def update_balance(self, loads):
        self.balance_updates.append(loads.clone())


def test_marginal_is_permutation_average_and_uses_native_step():
    model = AnswerModel()
    opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(.01))
    opt.param_groups[0]['scale'] = 2.
    model.weight.sum().backward()
    opt.step()
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [0, 1]])
    y = np.array([0, 1, 1, 2, 1])
    logits = model.weight[torch.from_numpy(x[:, -1])]
    position_log_probs = logits.log_softmax(-1)
    targets = torch.tensor(list(permutations(y.tolist())))
    ce = -position_log_probs[torch.arange(len(y)), targets].mean()
    objective = ce + .01 * model.weight.square().sum()
    expected, = torch.autograd.grad(objective, model.weight)
    base = residue.compute_marginal(model, {'x': x, 'y': y}, 'cpu', micro=2)
    assert base['count'] == base['active_count'] == len(y)
    assert base['ce'] == pytest.approx(ce.item(), abs=2e-7)
    assert base['objective'] == pytest.approx(objective.item(), abs=2e-7)
    torch.testing.assert_close(model.weight.grad, expected, rtol=1e-6, atol=1e-7)
    order = [4, 0, 3, 1, 2]
    for inputs, labels, micro in ((x[order], y[order], 3), (x, y[order], 5)):
        result = residue.compute_marginal(model, {'x': inputs, 'y': labels}, 'cpu', micro=micro)
        for key in ('ce', 'aux', 'objective'):
            assert result[key] == pytest.approx(base[key], abs=2e-7)
        torch.testing.assert_close(result['loads'], base['loads'])
        torch.testing.assert_close(model.weight.grad, expected, rtol=1e-6, atol=1e-7)
    before = model.weight.detach().clone()
    receipt = pulse.apply_pulse(model, opt, result)
    assert opt.state[model.weight]['step'].item() == 2
    assert opt.param_groups[0]['lr'].item() == pytest.approx(.0004)
    assert receipt['grad_norm'] == pytest.approx(expected.norm().item())
    assert not torch.equal(model.weight, before)
    torch.testing.assert_close(model.balance_updates[0], receipt['loads'])


class Weights(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.q = torch.nn.Parameter(torch.tensor([.12, -.17], dtype=dtype))
        self.k = torch.nn.Parameter(torch.tensor([-.30, .22], dtype=dtype))
        self.v = torch.nn.Parameter(torch.tensor([.08, .50], dtype=dtype))


def step(pair, gradients):
    model, opt = pair
    for param, values in zip(model.parameters(), gradients, strict=True):
        param.grad = param.new_tensor(values)
    opt.step()


def origin(dtype):
    model = Weights(dtype)
    opt = torch.optim.AdamW([
        dict(params=[model.q, model.k], lr=torch.tensor(.012), betas=(.9, .95), weight_decay=.11),
        dict(params=[model.v], lr=torch.tensor(.003), betas=(.8, .97), weight_decay=0., eps=2e-7),
    ], foreach=False)
    pair = model, opt
    for _ in range(5):
        step(pair, ([.4, -.7], [.7, .4], [-.3, .6]))
    return pair


def pulsed(dtype):
    factual = origin(dtype)
    reference = deepcopy(factual)
    step(factual, ([1.4, -1.2], [.1, .3], [-.8, .2]))
    step(reference, ([.2, -.3], [.6, -.2], [.7, -.1]))
    return factual, reference


def assert_exact(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_exact(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            assert_exact(a, b)
    elif torch.is_tensor(expected):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    else:
        assert actual == expected


@pytest.mark.parametrize('dtype,atol', [(torch.float64, 2e-9), (torch.float32, 8e-7)])
def test_tracker_matches_true_adamw_with_shared_future_gradients(dtype, atol):
    factual, reference = pulsed(dtype)
    model, opt = factual
    params = dict(model.named_parameters())
    reference_params = dict(reference[0].named_parameters())
    before = deepcopy((model.state_dict(), opt.state_dict(), [p.grad for p in params.values()]))
    groups = dict(mix=('q', 'v'), same_group=('q', 'k'), single=('v',))
    tracker = residue.Tracker(factual, reference, groups)
    assert_exact((model.state_dict(), opt.state_dict(), [p.grad for p in params.values()]), before)
    initial = {name: (p.double() - reference_params[name].double()).detach().float() for name, p in params.items()}
    assert_exact(tracker.D0, initial)
    assert_exact(tracker.freeze(), initial)
    for h in range(1, 33):
        gradients = ([.3, -.2], [-.4, .7], [.6, -.1]) if h % 2 else ([-.1, .4], [.7, .2], [-.2, .1])
        for pair in (factual, reference):
            for i, group in enumerate(pair[1].param_groups, 1):
                group['lr'].fill_(.014 / (i + h / 8))
            step(pair, gradients)
        before = deepcopy((model.state_dict(), opt.state_dict(), [p.grad for p in params.values()]))
        tracker.update(*factual)
        if h in (1, 32):
            frozen = tracker.freeze()
            for name, value in frozen.items():
                expected = params[name].detach().double() - reference_params[name].detach().double()
                assert value.dtype == torch.float32 and not value.requires_grad
                torch.testing.assert_close(value.double(), expected, atol=atol, rtol=0)
            metrics = tracker.metrics()
            for label, names in groups.items():
                expected = torch.cat([frozen[name].double() for name in names]).norm().item()
                assert metrics[label]['d_norm'] == pytest.approx(expected)
                assert metrics[label]['parameters'] == 2 * len(names)
        assert_exact((model.state_dict(), opt.state_dict(), [p.grad for p in params.values()]), before)
    assert_exact(tracker.D0, initial)
    frozen['q'].zero_()
    assert tracker.freeze()['q'].count_nonzero()
    for name, isolated in tracker.freeze().items():
        native = params[name].detach().float()
        shared = native - isolated
        merged = shared + isolated
        # Bound reconstruction error by the rounding from the two FP32 operations.
        shared_error = (shared.double() - (native.double() - isolated.double())).abs()
        merge_error = (merged.double() - (shared.double() + isolated.double())).abs()
        error = (merged.double() - native.double()).abs()
        assert (error <= shared_error + merge_error).all()
        assert error.max().item() <= torch.finfo(torch.float32).eps * native.abs().max().item()


@pytest.mark.parametrize('record_latest', [False, True])
def test_freeze_rejects_a_missed_factual_step(record_latest):
    factual, reference = pulsed(torch.float32)
    tracker = residue.Tracker(factual, reference, {'Q': ('q',)})
    gradients = ([.1, .2], [.4, .3], [.7, .6])
    step(factual, gradients)
    if record_latest:
        step(factual, gradients)
        tracker.update(*factual)
    with pytest.raises(AssertionError, match='clock'):
        tracker.freeze()


def test_tracker_rejects_changed_betas_and_group_mapping():
    factual, reference = pulsed(torch.float32)
    tracker = residue.Tracker(factual, reference, {'Q': ('q',)})
    group = factual[1].param_groups[0]
    group['betas'] = (.8, .95)
    with pytest.raises(AssertionError):
        tracker.update(*factual)
    group['betas'] = (.9, .95)
    group['params'].reverse()
    with pytest.raises(AssertionError):
        tracker.update(*factual)


@pytest.mark.parametrize('damaged', [False, True])
def test_reference_variance_distinguishes_roundoff_from_damage(damaged):
    factual = origin(torch.float32)
    reference = deepcopy(factual)
    for model, opt in (factual, reference):
        opt.state[model.q]['exp_avg'].zero_()
        opt.state[model.q]['exp_avg_sq'].zero_()
    zeros = ([0., 0.], [0., 0.], [0., 0.])
    step(factual, ([1., -1.], [0., 0.], [0., 0.]))
    step(reference, zeros)
    tracker = residue.Tracker(factual, reference, {'Q': ('q',)})
    model, opt = factual
    slot = opt.state[model.q]
    ideal = (slot['exp_avg_sq'].double() * .95).float()
    step(factual, zeros)
    value = torch.zeros_like(ideal) if damaged else torch.nextafter(ideal, torch.zeros_like(ideal))
    slot['exp_avg_sq'].copy_(value)
    tracker.update(*factual)
    if damaged:
        with pytest.raises(AssertionError, match='second moment'):
            tracker.freeze()
    else:
        assert tracker.freeze()['q'].isfinite().all()
