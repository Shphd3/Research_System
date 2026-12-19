from copy import deepcopy

import numpy as np
import pytest
import torch

import ffn_normalizer as n


def test_full_vocabulary_matches_counterfactual_ce():
    rng = torch.Generator().manual_seed(13)
    weight = torch.randn(7, 5, dtype=torch.float64, generator=rng)
    states = torch.randn(2, 4, 3, 5, dtype=torch.float64, generator=rng)
    y = torch.randint(7, (2, 4), generator=rng)
    logits = states @ weight.T
    native = logits[..., 0, :]
    delta = states[..., 1:, :] - states[..., :1, :]
    target = n.dot(weight[y], delta)
    terms = n.normalizers(native, weight, delta, weight.mean(0), (1, 4, 7))
    ce = -logits.log_softmax(-1).gather(-1, y[..., None, None].expand(-1, -1, 3, 1)).squeeze(-1)
    torch.testing.assert_close(target - terms['top7'], ce[..., :1] - ce[..., 1:], atol=1e-12, rtol=0)
    zero = n.normalizers(native, weight, torch.zeros_like(delta), weight.mean(0), (1, 4, 7))
    for shift in zero.values():
        torch.testing.assert_close(shift, torch.zeros_like(shift), atol=1e-12, rtol=0)


def test_correct_wrong_and_linear_top16_share_native_probabilities():
    weight = torch.linspace(-2, 2, 20, dtype=torch.float64)[:, None]
    logits = torch.arange(20, dtype=torch.float64).reshape(1, 1, -1) / 4
    delta = torch.tensor([[[[.3], [-.5]]]], dtype=torch.float64)
    terms = n.normalizers(logits, weight, delta, weight.mean(0), (1, 4, 16, 20), controls=True)
    p = logits.softmax(-1)[0, 0]
    top = torch.arange(4, 20)
    weights = torch.cat((p[top], p[:4].sum()[None]))
    for key, ids in (('top16', top), ('wrong16', (top + 10) % 20)):
        rows = torch.cat((weight[ids], weight.mean(0, keepdim=True)))
        shift = delta[0, 0] @ rows.T
        torch.testing.assert_close(terms[key][0, 0], (shift.exp() @ weights).log())
        if key == 'top16':
            torch.testing.assert_close(terms['linear16'][0, 0], shift @ weights)


def test_tiny_rest_mass_can_contribute_and_zero_rest_is_safe():
    logits = torch.tensor([[0., -1000.]], dtype=torch.float64)
    weight = torch.tensor([[0.], [2000.]], dtype=torch.float64)
    delta = torch.ones((1, 1, 1), dtype=torch.float64)
    actual = n.normalizers(logits, weight, delta, weight.mean(0), (1, 2))
    torch.testing.assert_close(actual['top1'], torch.full_like(actual['top1'], np.log(2)))
    torch.testing.assert_close(actual['top2'], torch.full_like(actual['top2'], 1000.))
    logits[0, 1] = -torch.inf
    for value in n.normalizers(logits, weight, delta, weight.mean(0), (1, 2)).values():
        torch.testing.assert_close(value, torch.zeros_like(value), atol=0, rtol=0)


def example():
    ranks = np.tile(np.arange(4, dtype=np.uint8), (2, 5, 1))
    ranks[:, 1] = [0, 1, 3, 2]
    donor = np.array([[-1, 0, 0, 1, 1], [-1, 0, 0, 0, 2]], dtype=np.int16)
    sim = np.array([[-np.inf, .5, .9, .8, .7], [-np.inf, .6, .5, .2, .1]])
    support = np.broadcast_to(np.arange(5, dtype=np.uint16), donor.shape)
    gains = np.zeros((len(n.SIGNALS), 2, 5, 2))
    gains[n.SIGNALS.index('top16'), 0, 1] = [3., 1.]
    gains[n.SIGNALS.index('target'), 0, 1] = [-3., -1.]
    gains[n.SIGNALS.index('exact'), 0, 0] = [1., 3.]
    return ranks, donor, sim, support, gains


def test_physical_expert_transport_allocation_and_causal_mutations():
    ranks, donor, sim, support, gains = example()
    records, forced = n.recommend(ranks, donor, sim, support, gains)
    thresholds = dict.fromkeys(n.METHODS, .5)
    actions = {p: n.history.apply_threshold(records[p], thresholds[p]) for p in n.METHODS}
    np.testing.assert_array_equal(actions[n.PRIMARY][0], [0, 0, 0, 2, 2])
    np.testing.assert_array_equal(actions[n.EXACT][0], [0, 1, 2, 0, 0])
    extra = n.fixed_sites(actions, forced)
    np.testing.assert_array_equal(extra['H_top16_sites_target'][0], [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(extra['H_top16_sites_uniform'][0], [0, 0, 0, 3, 3])
    np.testing.assert_array_equal(extra['H_exact_sites_top16'][0], [0, 2, 1, 0, 0])
    for cut in range(1, donor.shape[1] + 1):
        n.audit_prefix(ranks, donor, sim, support, gains, thresholds, cut)
    changed = gains.copy()
    changed[:, 0] = 100.
    other, _ = n.recommend(ranks, donor, sim, support, changed)
    for method in n.METHODS:
        np.testing.assert_array_equal(other[method]['recommended'][1], records[method]['recommended'][1])
    donor[0, 1] = 1
    with pytest.raises(AssertionError):
        n.recommend(ranks, donor, sim, support, gains)


def test_lazy_demand_deduplicates_by_document_before_gain_selection():
    _, donor, sim, support, _ = example()
    assert n.lazy_demand(donor, sim, support, .5) == dict(queries=6, unique_donors=3, extra_expert_positions=6)
    assert n.lazy_demand(donor, sim, support, None) == dict(queries=0, unique_donors=0, extra_expert_positions=0)
    donor[0, 2] = 3
    with pytest.raises(AssertionError):
        n.lazy_demand(donor, sim, support, .5)


def test_uniform_placement_and_paired_full_denominator():
    ranks, donor, sim, support, gains = example()
    records, forced = n.recommend(ranks, donor, sim, support, gains)
    actions = {p: n.history.apply_threshold(records[p], .5) for p in n.METHODS}
    actions['native'] = np.zeros_like(donor, dtype=np.uint8)
    actions.update(n.fixed_sites(actions, forced))
    suffix = np.zeros((1, *donor.shape), dtype=np.uint16)
    suffix[0, 0, 3] = 1
    ce = np.broadcast_to([4., 2., 8.], (*donor.shape, 3))
    values = np.stack((ce, ce / 4, ce * .75, ce == 2), axis=-1)
    masks = {bucket: np.ones_like(donor, dtype=bool) for bucket in n.nr.BUCKETS}
    counts = np.stack([mask.sum(-1) for mask in masks.values()], axis=-1)
    sums, placement = n.admit.score_documents(values, masks, actions, suffix, n.POLICIES)
    uniform = 'H_top16_sites_uniform'
    rows = {(r['policy'], r['bucket']): r for r in n.summary_rows({}, sums * 2, placement * 2, counts, 2)}
    row = rows[uniform, 'all']
    assert (row['n'], row['nll_sum'], row['within_nll_sum']) == (20, 84., 63.)
    assert (row['switched'], row['hurt'], row['same_input_switched'], row['different_input_switched']) == (4, 2., 2, 2)
    paired = n.admit.paired_rows(np.stack((sums, sums)), np.stack((counts, counts)), n.POLICIES,
                                 [(uniform, 'native')], 'full_test', draws=8)
    contrast = next(r for r in paired if r['bucket'] == 'all' and r['metric'] == 'nll')
    assert contrast['n'] == 20
    assert contrast['point'] == pytest.approx(.2)


def test_admit_manifest_rejects_mismatched_source_bindings():
    tags = ['f03cap1']
    bindings = {key: dict(path=f'{key}/manifest.json', sha256=key) for key in ('compact', 'history', 'prior')}
    f10 = dict(sources={'f03cap1': 'source'}, upstream={'data': 'binding'},
               settings=dict(split_hashes={'test': 'test', 'tune': 'tune'}, split_ranges={'test': [0, 1]}))
    settings = dict(**bindings, **f10['settings'], runs=tags, policies=list(n.admit.POLICIES),
                    methods=list(n.admit.METHODS), signal_order=list(n.compact.SIGNALS),
                    rank_pairs=[list(pair) for pair in n.mass.PAIRS], arrays={'a.npz': 'array'})
    manifest = dict(**bindings, kind='v5_ffn_admit', sources=f10['sources'], upstream=f10['upstream'],
                    settings=settings, code={'/src/code.py': 'code'}, access_sha256='access',
                    files={'access.json': 'access', 'a.npz': 'array', 'src/code.py': 'code'})
    n.verify_admit_manifest(manifest, settings, tags, f10, bindings)
    for key in bindings:
        wrong = deepcopy(bindings)
        wrong[key]['sha256'] = 'changed'
        with pytest.raises(AssertionError):
            n.verify_admit_manifest(manifest, settings, tags, f10, wrong)
    with pytest.raises(AssertionError):
        n.verify_admit_manifest(dict(manifest, upstream={'data': 'wrong'}), settings, tags, f10, bindings)
