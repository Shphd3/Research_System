from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

import e1_report as report
import e1_train as train
from test_e4_path import X, base_model, one_thread
from test_e5_objective import config


def recipe(mode):
    cfg = dict(config(), mode=mode, residual_rank=2, gain_side='key', public=.25,
               offset=0., cut=.95, spread=.025)
    if mode == 'split':
        cfg.update(path_only=True, path_grad='ste')
    return cfg


@pytest.mark.parametrize('mode', ('continuous', 'split'))
def test_residual_matches_explicit_route_projections(mode):
    adapter = train.build_model(base_model(), recipe(mode)).adapters[0]
    h = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8) / 8
    with torch.no_grad():
        adapter.gate.bias.copy_(torch.tensor([.1, -.5, 1., .2]))
        delta, probabilities, _, chosen = adapter(h)
        a, b = adapter.private.unbind(1)
        scores = adapter.gate(h)
        if mode == 'continuous':
            coefficients = ((scores[..., 1:] - scores[..., :1]) / 4).tanh()
            assert probabilities is chosen is None
        else:
            coefficients = torch.nn.functional.one_hot(chosen, 4)[..., 1:]
            assert chosen.eq(2).all()
            torch.testing.assert_close(probabilities, scores.softmax(-1))
        expected = sum((h @ a[i].T @ b[i]) * coefficients[..., i, None] for i in range(3))
        torch.testing.assert_close(delta, expected)


def test_modes_share_initial_parameters_native_logits_and_budget():
    base = base_model()
    continuous, split = (train.build_model(deepcopy(base), recipe(mode)) for mode in ('continuous', 'split'))
    train.verify_tree(continuous.adapters.state_dict(), split.adapters.state_dict())
    keep = torch.ones_like(X, dtype=torch.bool)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        expected = base(X)['logits']
        nll = train.masked_ce(expected, X, keep)
        for model in (continuous, split):
            options = dict(path_grad='ste') if model.mode == 'split' else {}
            out = model(X, trace_choices=True, **options)
            torch.testing.assert_close(out['logits'], expected, atol=0., rtol=0.)
            torch.testing.assert_close(train.masked_ce(out['logits'], X, keep), nll, atol=0., rtol=0.)
            if model.mode == 'split':
                assert not out['route_choices'].any()
                assert out['route_probs'].eq(.25).all()
            else:
                assert out['route_probs'] is None and 'route_choices' not in out
    arch = {key: getattr(base, key) for key in ('vocab', 'dim', 'hidden', 'experts', 'depth')}
    pair = 2 * 2 * base.dim * base.depth
    gate = (4 * base.dim + 4) * base.depth
    for model in (continuous, split):
        budget = train.parameter_budget(model)
        assert budget == report.parameter_counts(arch, model.mode, residual_rank=2)
        assert budget['adapter_total'] == gate + 3 * pair
        gap = pair if model.mode == 'split' else 0
        assert budget['nominal_selected_private'] - budget['nominal_selected_public'] == gap


@pytest.mark.parametrize('mode', ('continuous', 'split'))
def test_source_perturbation_changes_later_queries_and_preserves_prefix(mode):
    model = train.build_model(base_model(), recipe(mode)).eval()
    adapter = model.adapters[-1]
    with torch.no_grad():
        adapter.gate.bias[1] = 3.
        changed = X.clone()
        changed[:, 4:] = (changed[:, 4:] + 5) % model.base.vocab
        reference = model(X)['logits']
        torch.testing.assert_close(model(changed)['logits'][:, :4], reference[:, :4], atol=0., rtol=0.)
        original = adapter.forward

        def perturb(h, **options):
            residual, *routing = original(h, **options)
            residual[:, 1] += torch.arange(model.base.dim) / 4
            return residual, *routing

        with patch.object(adapter, 'forward', side_effect=perturb):
            actual = model(X)['logits']
        torch.testing.assert_close(actual[:, :1], reference[:, :1], atol=0., rtol=0.)
        assert not torch.equal(actual[:, 2:], reference[:, 2:])


@pytest.mark.parametrize('side', ('key', 'query'))
def test_ste_changes_only_gate_gradient_and_protected_clocks(side):
    cfg = dict(recipe('split'), gain_side=side)
    model = train.build_model(base_model(), cfg)
    with torch.no_grad():
        for adapter in model.adapters:
            adapter.gate.bias[1] = 3.
    adapter = model.adapters[0]
    h = torch.arange(16, dtype=torch.float32).reshape(1, 2, 8).div(8).requires_grad_()
    hard, *_ = adapter(h)
    ste, *_ = adapter(h, ste=True)
    torch.testing.assert_close(ste, hard, atol=0., rtol=0.)
    hard_grads = torch.autograd.grad(hard.sum(), (h, adapter.private))
    ste_grads = torch.autograd.grad(ste.sum(), (h, adapter.private, adapter.gate.bias))
    for actual, expected in zip(ste_grads[:2], hard_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    assert ste_grads[0].count_nonzero() and ste_grads[1][0].count_nonzero()
    assert not ste_grads[1][1:].any() and ste_grads[2].count_nonzero()

    base = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'])
    optimizer = train.adapter_optimizer(model, cfg['adapter_lr'])
    gates, banks = [0] * 3, [0] * 3
    keep = torch.ones_like(X, dtype=torch.bool)
    labels = X.roll(-1, 1)
    first = train.update(model, base, optimizer, X, labels, keep, 1, cfg, gates, banks)
    assert gates == banks == [1, 1, 1] and first['trial_positions'] == 0
    assert all(first[f'factual_l{i}_eligible_private'] == X.numel() for i in range(3))
    assert all(first[f'k_l{i}_route1_top1'] == 1. for i in range(3))
    with torch.no_grad():
        for layer in model.adapters:
            layer.gate.bias[0] = 20.
    weights, moments = deepcopy(model.adapters.state_dict()), deepcopy(optimizer.state_dict())
    second = train.update(model, base, optimizer, X, labels, keep, 2, cfg, gates, banks)
    assert all(second[f'factual_l{i}_eligible'] == 0 for i in range(3))
    assert gates == banks == [1, 1, 1] and second['adapter_grad_norm'] is None
    train.verify_tree(model.adapters.state_dict(), weights)
    train.verify_tree(optimizer.state_dict(), moments)
    for layer in model.adapters:
        train.clock(optimizer, layer.parameters(), 1)


def test_config_and_probe_restrictions():
    continuous, split = recipe('continuous'), recipe('split')
    train.validate_config(continuous)
    train.validate_config(dict(split, review_credit='within_common'))
    for options in (dict(residual_rank=0), dict(residual_rank=17), dict(residual_rank=True),
                    dict(residual_rank=2.), dict(gain_side='value'), dict(mode='standard'),
                    dict(mode='split', gain_side='query'), dict(public=.55), dict(offset=.1), dict(cut=.9)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(continuous, **options))
    for side in ('key', 'query'):
        with pytest.raises(AssertionError, match='disable trials'):
            train.build_model(base_model(), dict(split, gain_side=side))(X, probe_layer=0, positions=torch.tensor([2]))
