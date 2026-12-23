import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e150_forks as forks
from test_e147_prior import small_arch, vocabulary


@pytest.mark.parametrize('site', forks.SITES)
def test_real_arch_matched_count_and_layout(site):
    arch = dict(engine='per_layer', vocab=8192, dim=256, hidden=256, heads=4, span=256,
                experts=4, depth=6, balance='aux', rotary=True)
    with torch.device('meta'):
        model = forks.engine.build(arch)
    weights = forks.selected(model, site)
    assert len(weights) == (12 if site in ('qk', 'ffn') else 1 if site in ('emb', 'head') else 6)
    assert all(forks.matrix(weight).shape[-1] == 256 for _, weight in weights)
    assert forks.optimization_size(weights, 'matched', site) == 24576
    if site == 'ffn':
        assert all(weight.shape == (4, 256, 256) for _, weight in weights)
    full = forks.selected(model, 'all')
    assert any('router' in name for name, _ in full) and any('norm' in name for name, _ in full)


def test_projection_is_fixed_prefix_independent_of_weights_and_expert():
    cache = {}
    name = 'layers.0.attn.q_proj.weight'
    p = forks.projection(name, torch.zeros(16, 16, dtype=torch.float64), 16, cache)
    q = forks.projection(name, torch.ones(16, 16, dtype=torch.float64), 8, {})
    assert torch.equal(p[:, :8], q)
    torch.testing.assert_close(p.T @ p, torch.eye(16, dtype=p.dtype), atol=1.e-14, rtol=1.e-14)
    expert = torch.zeros(4, 16, 20, dtype=torch.float64)
    basis = forks.projection('layers.0.expert_w1', expert, 2, cache)
    assert forks.matrix(expert).shape == (4, 20, 16) and basis.shape == (4, 16, 2)
    assert not torch.equal(basis[0], basis[1])
    assert not torch.equal(p, forks.projection(name.replace('q_proj', 'k_proj'), p, 16, cache))


def test_expert_factor_gradient_is_the_materialized_gradient_projection():
    torch.manual_seed(150)
    weight = torch.randn(4, 16, 20, dtype=torch.float64, requires_grad=True)
    p = forks.projection('layers.0.expert_w1', weight, 2, {})
    a = torch.zeros(4, 20, 2, dtype=weight.dtype, requires_grad=True)
    target = torch.randn_like(weight)
    direct = (weight - target).square().sum()
    effective = forks.matrix(weight.detach()) + a @ p.transpose(-1, -2)
    factored = (forks.matrix(effective) - target).square().sum()
    g, = torch.autograd.grad(direct, weight)
    ga, = torch.autograd.grad(factored, a)
    torch.testing.assert_close(ga, forks.matrix(g) @ p, atol=0, rtol=0)


@pytest.mark.parametrize('family', ('full', 'matched'))
def test_cold_independent_start_and_only_selected_weights_change(family):
    torch.manual_seed(1501)
    model = forks.engine.build(small_arch(vocabulary()))
    before = {name: value.clone() for name, value in model.state_dict().items()}
    rng = torch.get_rng_state()
    origin = dict(model=before, rng=(rng, None))
    fingerprint = forks.engine.fingerprint(model)
    x, y = torch.tensor([[1, 2, 3], [3, 1, 2]]), torch.tensor([4, 5])
    expected, cache = None, {}
    for _ in range(2):
        torch.rand(3)
        forks.reset(model, origin, fingerprint)
        assert torch.equal(torch.get_rng_state(), rng)
        arm = forks.DonorUpdate(model, family, 'head', .0016, cache)
        assert not arm.opt.state
        assert [name for name, p in model.named_parameters() if p.requires_grad] == ['lm_head.weight']
        assert arm.delta_l2() == 0.
        if family == 'matched':
            assert len(arm.factors) == 1 and arm.factors[0].count_nonzero() == 0
        ce = F.cross_entropy(model(x, last=True)['logits'], y).detach()
        actual_ce, grad = arm.step(x, y, False)
        torch.testing.assert_close(actual_ce, ce, atol=0, rtol=0)
        assert grad > 0 and arm.delta_l2() > 0
        assert all(slot['step'].item() == 1 for slot in arm.opt.state.values())
        for name, value in model.state_dict().items():
            assert torch.equal(value, before[name]) == (name != 'lm_head.weight')
        after = model.lm_head.weight.detach().clone()
        if expected is not None:
            assert torch.equal(after, expected)
        expected = after
        arm.release()
        assert all(p.requires_grad and p.grad is None for p in model.parameters())
    forks.reset(model, origin, fingerprint)
    forks.e99.exact_tree(model.state_dict(), before)


def test_donor_review_and_all_probe_identity():
    seed = 14701
    data = forks.prior.relations.build(seed, 1)
    pack, lexicon = forks.prior.encode(data, vocabulary(), seed)
    flat = {f'{name}_{axis}': value for name, pair in pack.items()
            for axis, value in zip(('x', 'y'), pair, strict=True)}
    pairs, review, offsets, rows = forks.data_plan(data, flat, lexicon['colors'])
    np.testing.assert_array_equal(np.sort(pairs.ravel()), np.arange(12))
    np.testing.assert_array_equal(data['donor'][pairs, 5], np.repeat(np.arange(6)[:, None], 2, axis=1))
    np.testing.assert_array_equal(review.ravel(), np.random.default_rng(15017).permutation(1024))
    np.testing.assert_array_equal(np.sort(review.ravel()), np.arange(1024))
    for name, start, end in zip(forks.PROBES, offsets[:-1], offsets[1:], strict=True):
        np.testing.assert_array_equal(rows[start:end], np.arange(len(data[name])))
    assert set(forks.PROBES) == {'donor', 'retell', 'bridge', 'mismatch', 'atomic', 'novel', 'old'}
    model = forks.engine.build(small_arch(vocabulary()))
    x, y = (torch.from_numpy(value) for value in pack['donor'])
    dev = torch.tensor([[1, 2, 3], [3, 4, 5]])
    result = forks.measure(model, x, y, dev, lexicon['colors'], bf16=False)
    assert model.training
    with torch.no_grad():
        logits = model(x, last=True)['logits']
        np.testing.assert_array_equal(result['argmax'], logits.argmax(-1))
        np.testing.assert_array_equal(result['nll'], F.cross_entropy(logits, y, reduction='none'))
        colors = [lexicon['colors'][piece] for piece in forks.prior.COLOR_PIECES]
        np.testing.assert_array_equal(result['red_minus_blue'], logits[:, colors[0]] - logits[:, colors[1]])
    assert result['dev_nll'].shape == (2, 2)


def test_arm_budget_and_cli():
    assert len(forks.arms('full', False)) == 36 and len(forks.arms('matched', False)) == 32
    for family, sites in (('full', (*forks.SITES, 'all')), ('matched', forks.SITES)):
        assert forks.arms(family, True) == tuple((site, forks.RATES[family][1]) for site in sites)
    assert forks.DOSES == (1, 2, 4, 8) and 2 * 8 + 128 * 8 == 1040
    assert forks.BUDGET == 200_000_000
    argv = ['demo', '--parent', 'e147a0', '--family', 'matched', '--pilot']
    assert vars(forks.parse_args(argv)) == dict(tag='demo', parent='e147a0', family='matched', pilot=True)
    with pytest.raises(SystemExit):
        forks.parse_args(['demo', '--parent', 'e147a0', '--family', 'other'])
