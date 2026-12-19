from copy import deepcopy
from itertools import combinations
import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
from e1_model import ffn_pair_features
from per_layer import PerLayer
from test_e4_path import X, one_thread
from test_e6_rank import recipe


def base_model(experts=4):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        return PerLayer(vocab=13, dim=8, heads=2, span=8, experts=experts, hidden=12,
                        depth=3, balance='aux', rotary=True)


def config(mode, context):
    return dict(recipe(mode), gain_side='query', ffn_context=context)


def pair_memberships():
    pairs = torch.tensor(list(combinations(range(4), 2)))
    return torch.zeros(6, 4).scatter_(1, pairs, 1.)


def test_six_pairs_and_orthogonal_interactions():
    membership = pair_memberships().requires_grad_()
    features = ffn_pair_features(membership, 'pair', 2)
    members, interactions = features[:, :4], features[:, 4:]
    half_sqrt_three = math.sqrt(3.) / 2.
    expected = torch.tensor([[1., 0.], [-.5, half_sqrt_three], [-.5, -half_sqrt_three],
                             [-.5, -half_sqrt_three], [-.5, half_sqrt_three], [1., 0.]])
    torch.testing.assert_close(interactions, expected)
    torch.testing.assert_close(members.square().sum(-1), torch.ones(6))
    torch.testing.assert_close(members.T @ interactions, torch.zeros(4, 2), atol=1e-7, rtol=0.)
    torch.testing.assert_close(interactions.sum(0), torch.zeros(2), atol=1e-7, rtol=0.)
    additive = ffn_pair_features(membership, 'members', 8)
    torch.testing.assert_close(additive[:, :4], 2 * members)
    assert not additive[:, 4:].any() and not features.requires_grad


@pytest.mark.parametrize('mode', ('continuous', 'split'))
def test_initial_forward_and_budget_match_e8_and_native(mode):
    base = base_model()
    cfg = config(mode, 'members')
    e8 = train.build_model(deepcopy(base), dict(recipe(mode), gain_side='query'))
    members = train.build_model(deepcopy(base), cfg)
    pair = train.build_model(deepcopy(base), dict(cfg, ffn_context='pair'))
    train.verify_tree(members.adapters.state_dict(), pair.adapters.state_dict())
    train.verify_tree(pair.adapters[0].state_dict(), e8.adapters[0].state_dict())
    for a, b in zip(pair.adapters, e8.adapters, strict=True):
        torch.testing.assert_close(a.private, b.private, atol=0., rtol=0.)
        torch.testing.assert_close(a.gate.weight[:, :base.dim], b.gate.weight, atol=0., rtol=0.)
        torch.testing.assert_close(a.gate.bias, b.gate.bias, atol=0., rtol=0.)
        assert not a.gate.weight.any()
    options = dict(path_grad='ste') if mode == 'split' else {}
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        expected = base(X)
        for model in (e8, members, pair):
            observed = model(X, trace_choices=True, **options)
            for key in ('logits', 'aux', 'loads'):
                torch.testing.assert_close(observed[key], expected[key], atol=0., rtol=0.)
            if mode == 'split':
                assert observed['route_choices'].eq(0).all()
                assert observed['route_probs'].eq(.25).all()
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab')}
    budget = train.parameter_budget(pair)
    assert budget == train.parameter_budget(members)
    for context in ('members', 'pair'):
        assert budget == report.parameter_counts(arch, mode, residual_rank=cfg['residual_rank'], ffn_context=context)
    assert budget['total'] - train.parameter_budget(e8)['total'] == (base.depth - 1) * 6 * 4


def test_next_gate_receives_actual_previous_top2_and_detaches_inputs():
    model = train.build_model(base_model(), config('split', 'pair'))
    linear = F.linear
    picks, inputs, gate_scores = {}, {}, {}
    for adapter in model.adapters:
        with torch.no_grad():
            adapter.gate.bias[1] = 1.
            adapter.gate.weight[1, -1] = .2

    def observe(features, weight, bias=None):
        output = linear(features, weight, bias)
        for i, layer in enumerate(model.base.layers):
            if weight is layer.router.weight:
                top = output.detach().topk(2, sorted=False).indices
                picks[i] = torch.zeros_like(output).scatter_(-1, top, 1.).detach()
            if weight is model.adapters[i].gate.weight:
                inputs[i], gate_scores[i] = features, output
        return output

    with patch.object(F, 'linear', side_effect=observe):
        out = model(X, path_grad='ste')
    assert inputs[0].shape[-1] == model.base.dim
    for i in (1, 2):
        torch.testing.assert_close(inputs[i][..., model.base.dim:],
                                   ffn_pair_features(picks[i - 1], 'pair', model.base.dim))
    assert all(not features.requires_grad for features in inputs.values())
    gate_scores[1][..., 1].sum().backward(retain_graph=True)
    assert model.adapters[1].gate.weight.grad is not None
    assert all(param.grad is None for param in model.base.parameters())
    assert all(adapter.private.grad is None for adapter in model.adapters)
    model.zero_grad(set_to_none=True)
    criterion = F.cross_entropy(out['logits'].flatten(0, 1), X.flatten()) + train.BALANCE * out['aux']
    criterion.backward()
    assert all(layer.router.weight.grad.count_nonzero() for layer in model.base.layers)
    changed = X.clone()
    changed[:, 4:] = (changed[:, 4:] + 5) % model.base.vocab
    torch.testing.assert_close(model(changed)['logits'][:, :4], out['logits'][:, :4], atol=0., rtol=0.)


def test_pair_gate_can_learn_an_interaction_unavailable_to_members():
    memberships = pair_memberships().unsqueeze(0)
    h = torch.zeros(1, 6, 8, requires_grad=True)
    models = [train.build_model(base_model(), config('continuous', mode)) for mode in ('members', 'pair')]
    labels = torch.tensor([1, 0, 0, 0, 0, 1])
    for mode, model in zip(('members', 'pair'), models, strict=True):
        adapter = model.adapters[1]
        features = ffn_pair_features(memberships, mode, model.base.dim)
        observed = []
        linear = F.linear

        def record(x, weight, bias=None):
            output = linear(x, weight, bias)
            if weight is adapter.gate.weight:
                observed.append(output)
            return output

        with patch.object(F, 'linear', side_effect=record):
            adapter(h, ffn_features=features)
        F.cross_entropy(observed[0].flatten(0, 1), labels).backward()
        assert h.grad is None and adapter.private.grad is None
        interaction_gradient = adapter.gate.weight.grad[:, -2:]
        assert bool(interaction_gradient.count_nonzero()) == (mode == 'pair')
        before = adapter.gate.weight.detach().clone()
        with torch.no_grad():
            adapter.gate.weight.sub_(adapter.gate.weight.grad)
            change = F.linear(features, adapter.gate.weight[:, -6:] - before[:, -6:])[0, :, 1]
        if mode == 'pair':
            assert change[0] == change[-1] and change[0] > change[1:5].max()
        else:
            torch.testing.assert_close(change, torch.zeros_like(change), atol=1e-7, rtol=0.)


def test_context_config_rejects_other_architectures_and_objectives():
    cfg = config('split', 'pair')
    train.validate_config(cfg)
    train.validate_config(config('continuous', 'members'))
    for options in (dict(ffn_context='other'), dict(gain_side='key'), dict(residual_rank=None),
                    dict(path_only=False), dict(path_grad='selected'), dict(review_credit='within_common'),
                    dict(transfer_method='last', transfer_coefficient=.4),
                    dict(task_method='aligned', task_coefficient=.4), dict(write_method='first')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))
    with pytest.raises(AssertionError):
        train.build_model(base_model(experts=3), cfg)
