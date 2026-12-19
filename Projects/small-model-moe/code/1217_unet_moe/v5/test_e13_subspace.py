from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

import e1_model
import e1_report as report
import e1_train as train
from test_e4_path import X, one_thread
from test_e6_rank import recipe
from test_e11_pair import base_model


METHODS = ('major', 'minor', 'random')


def config(mode, **options):
    return dict(recipe(mode), gain_side='query', residual_rank=4, **options)


@pytest.mark.parametrize('method, row', (('major', 0), ('minor', -1)))
def test_basis_uses_right_singular_directions_and_initial_energy(method, row):
    base = base_model()
    dim = base.dim
    eye = torch.eye(dim)
    right = eye.roll(2, dims=1)
    singular = torch.arange(dim, 0, -1, dtype=torch.float32)
    weight = eye.roll(1, dims=0) @ singular.diag() @ right
    with torch.no_grad():
        for layer in base.layers:
            layer.attn.q_proj.weight.copy_(weight)
    cfg = config('split', exclude_query=method)
    model = train.build_model(base, cfg)
    for i, adapter in enumerate(model.adapters):
        basis = adapter.query_excluded_basis
        torch.testing.assert_close(basis.T @ basis, right[row:row + 1].T @ right[row:row + 1]
                                   if row == 0 else torch.outer(right[row], right[row]), atol=1e-7, rtol=0.)
        assert basis.dtype == torch.float32 and not basis.requires_grad
        assert f'adapters.{i}.query_excluded_basis' in model.state_dict()
        record = model.query_exclusion['layers'][i]
        assert record['energy_fraction'] == pytest.approx(float(singular[row].square() / singular.square().sum()))
        assert record['sha256'] == e1_model.query_basis_sha256(basis)
    settings = dict(query_exclusion=model.query_exclusion)
    arch = dict(dim=base.dim, depth=base.depth)
    report.audit_query_exclusion(cfg, settings, arch)
    bad = deepcopy(settings)
    bad['query_exclusion']['layers'][0]['buffer_elements'] += 1
    with pytest.raises(AssertionError):
        report.audit_query_exclusion(cfg, bad, arch)


@pytest.mark.parametrize('mode', ('continuous', 'split'))
@pytest.mark.parametrize('method', METHODS)
def test_same_initial_parameters_budget_and_logits_as_e8(mode, method):
    base = base_model()
    baseline = train.build_model(deepcopy(base), config(mode))
    rng = torch.random.get_rng_state()
    cfg = config(mode, exclude_query=method)
    train.validate_config(cfg)
    model = train.build_model(base, cfg)
    torch.testing.assert_close(torch.random.get_rng_state(), rng, atol=0, rtol=0)
    train.verify_tree(dict(model.named_parameters()), dict(baseline.named_parameters()))
    assert train.parameter_budget(model) == train.parameter_budget(baseline)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        train.verify_tree(model(X, trace_choices=True), baseline(X, trace_choices=True))
    if method == 'random':
        for i, adapter in enumerate(model.adapters):
            seed = 170021 + cfg['seed'] + i
            rng = torch.Generator(device='cpu').manual_seed(seed)
            expected = torch.linalg.qr(torch.randn(base.dim, 1, dtype=torch.float64, generator=rng),
                                      mode='reduced').Q.T.float()
            torch.testing.assert_close(adapter.query_excluded_basis, expected, atol=0., rtol=0.)


def test_projected_factor_and_gradients_exclude_frozen_directions():
    model = train.build_model(base_model(), config('split', exclude_query='random'))
    adapter = model.adapters[0]
    basis = adapter.query_excluded_basis
    with torch.no_grad():
        adapter.gate.bias[1] = 3.
    a, b = adapter.private.unbind(dim=1)
    a_flat = a.flatten(0, 1)
    effective = a_flat - (a_flat @ basis.T) @ basis
    torch.testing.assert_close(effective @ basis.T, torch.zeros_like(effective @ basis.T), atol=3e-7, rtol=0.)
    residual, _, _, choice = adapter(basis.unsqueeze(0), ste=True)
    assert choice.eq(1).all()
    torch.testing.assert_close(residual, torch.zeros_like(residual), atol=1e-7, rtol=0.)
    h = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8).div(16).requires_grad_()
    actual, *_ = adapter(h, ste=True)
    expected = (h @ effective[:a.shape[1]].T) @ b[0]
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
    actual.square().sum().backward()
    for gradient in (adapter.private.grad[:, 0], h.grad):
        assert gradient.count_nonzero()
        projected = gradient @ basis.T
        torch.testing.assert_close(projected, torch.zeros_like(projected), atol=1e-7, rtol=0.)
    assert adapter.gate.bias.grad.count_nonzero() and basis.grad is None


@pytest.mark.parametrize('mode', ('continuous', 'split'))
def test_real_update_preserves_initial_basis_and_replay_round_trip(mode, tmp_path):
    cfg = config(mode, exclude_query='major')
    base = base_model()
    model = train.build_model(deepcopy(base), cfg)
    with torch.no_grad():
        for adapter in model.adapters:
            adapter.gate.bias[1] = 2.
    optimizer = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'])
    adapters = train.adapter_optimizer(model, cfg['adapter_lr'])
    steps = [0] * base.depth
    banks = steps.copy() if mode == 'split' else None
    row = train.update(model, optimizer, adapters, X, X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool),
                       1, cfg, steps, banks)
    assert steps == [1] * base.depth and row['trial_positions'] == 0
    for original, layer, adapter, record in zip(base.layers, model.base.layers, model.adapters,
                                                model.query_exclusion['layers'], strict=True):
        assert adapter.private.grad[0].count_nonzero() and adapter.gate.bias.grad.count_nonzero()
        assert layer.attn.q_proj.weight.grad.count_nonzero()
        assert not torch.equal(layer.attn.q_proj.weight, original.attn.q_proj.weight)
        assert e1_model.query_basis_sha256(adapter.query_excluded_basis) == record['sha256']
    path = tmp_path / 'model.pt'
    torch.save(model.state_dict(), path)
    loaded = torch.load(path, map_location='cpu', weights_only=True)
    replay = train.build_model(deepcopy(base), cfg)
    replay.load_state_dict(loaded, strict=True)
    train.verify_tree(replay.state_dict(), model.state_dict())
    with torch.no_grad():
        train.verify_tree(replay(X), model(X))
    loaded['adapters.0.query_excluded_basis'].neg_()
    with pytest.raises(AssertionError, match='frozen query basis differs'):
        replay.load_state_dict(loaded, strict=True)


def test_config_rejects_other_routes_objectives_and_ranks():
    cfg = config('split', exclude_query='major')
    for remove in ('residual_rank', 'path_only', 'path_grad'):
        with pytest.raises(AssertionError):
            train.validate_config({key: value for key, value in cfg.items() if key != remove})
    for options in (dict(exclude_query=None), dict(exclude_query='other'), dict(residual_rank=2),
                    dict(gain_side='key'), dict(gain_side='source_content'), dict(path_grad='selected'),
                    dict(mode='standard'), dict(review_credit='within_common'), dict(advantage_scale=.4),
                    dict(transfer_method='last', transfer_coefficient=.4), dict(ffn_context='members'),
                    dict(task_method='aligned', task_coefficient=.4), dict(write_method='first')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))
    report.audit_query_exclusion(config('continuous'), {}, {})
