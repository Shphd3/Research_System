import numpy as np
import pytest
import torch

import e69_cluster as cluster
from e1_model import E1
from test_e1_model import X, base_model, one_thread


def test_cross_fit_recovers_shared_subspace_and_signed_routes():
    rng = np.random.default_rng(41)
    basis = np.eye(4)
    x = np.concatenate((basis, -basis))
    fit = cluster.fit_bases((x, x[::-1]), (x, x[::-1]), rng.normal(size=(4, 4)),
                            [rng.permutation(len(x)) for _ in range(2)])['cross']
    axes = fit[1]
    np.testing.assert_allclose(axes @ axes.T, np.eye(4), atol=1e-14)
    np.testing.assert_allclose(fit[3], np.full(4, 1 / 16))
    ids = cluster.route(x, fit)
    np.testing.assert_array_equal(ids[:4] ^ 1, ids[4:])
    assert len(np.unique(ids)) == 8


def test_sampling_and_choice_are_prefix_only():
    eligible = np.ones((2, 24), dtype=bool)
    eligible[1, 11:] = False
    sampled = cluster.sample_positions(eligible, np.random.default_rng(3))
    np.testing.assert_array_equal(np.bincount(sampled[:, 0]), [8, 3])
    assert (sampled[:, 1] >= 8).all() and len(np.unique(sampled, axis=0)) == len(sampled)
    tokens = torch.tensor([[0, 2, 1, 3], [0, 2, 3, 1]])
    tail = torch.tensor([False, True, True, True, True])
    first = cluster.first_positions(tokens, len(tail))
    mask = cluster.choice_mask(first, torch.tensor([1, 1]), tail)
    assert mask.tolist() == [[False, True, False, True, True]] * 2
    assert not cluster.choice_mask(first[:1], torch.tensor([2]), tail)[0, 1]
    logits = torch.tensor([[0., 1., 2., 3., 4.]])
    gold = torch.tensor([3])
    ce = cluster.losses(logits, gold, mask[:1])
    changed = logits + torch.tensor([[20., 0., 20., 0., 0.]])
    other = cluster.losses(changed, gold, mask[:1])
    assert other[0, 0] > ce[0, 0]
    assert other[0, 1] == ce[0, 1]


def test_bucket_excludes_both_token_ids_and_shuffle_preserves_load():
    rng = np.random.default_rng(21)
    bits = cluster.token_buckets(8, rng)
    assert bits.sum(axis=1).tolist() == [4, 4]
    site = np.zeros((64, len(cluster.SITE_FIELDS)), dtype=np.int64)
    site[:, cluster.INPUT] = np.repeat(np.arange(8), 8)
    site[:, cluster.TARGET] = np.tile(np.arange(8), 8)
    buckets = cluster.buckets(site, bits)
    for i, bucket in enumerate(buckets):
        sources = site[buckets == (bucket ^ 3)]
        assert (sources[:, cluster.INPUT] != site[i, cluster.INPUT]).all()
        assert (sources[:, cluster.TARGET] != site[i, cluster.TARGET]).all()
    np.testing.assert_array_equal(np.bincount(buckets), [16] * 4)
    ids = (site[:, cluster.INPUT] + site[:, cluster.TARGET]) % 3
    shuffled = cluster.shuffled_routes(ids, buckets, rng)
    assert (shuffled != ids).any()
    np.testing.assert_array_equal(cluster.load_table(buckets, ids, 3), cluster.load_table(buckets, shuffled, 3))


def test_opposite_bucket_step_and_centered_split_cosine():
    g = np.tile(np.array([[1., 0.], [0., 1.]], dtype=np.float32), (4, 1))
    bias, a_load, b_load, cos, halves = cluster.build_writes(
        g, np.repeat([0, 3], 4), np.tile([0, 1], 4), np.tile([0, 0, 1, 1], 2),
        np.array([0, 3]), np.array([2, 0]), 3, .02, 1)
    np.testing.assert_array_equal(a_load[3], [2, 2, 0])
    np.testing.assert_array_equal(b_load[0], [0, 0, 1])
    np.testing.assert_allclose(bias[0, 2], [-.02 / np.sqrt(2)] * 2)
    np.testing.assert_allclose(bias[3, 0], [-.02, 0.])
    np.testing.assert_allclose(np.linalg.norm(bias[[0, 3]], axis=-1), .02)
    np.testing.assert_allclose(cos[[0, 3], :2], 1.)
    assert np.isnan(cos[:, 2]).all()
    np.testing.assert_array_equal(halves[0], [[1, 1, 0], [1, 1, 0]])


def test_frozen_readout_explicit_update_and_actual_gains():
    active = E1(base_model(), 'continuous', reuse_gate='soft_detach', ffn_execution='selected').eval()
    active.requires_grad_(False)
    docs, offsets = torch.tensor([0, 1]), torch.tensor([2, 2])
    xv, mv, h, expert = cluster.factual(active, X[:, :-1], docs, offsets)
    assert xv.shape == mv.shape == h.shape and expert.shape == docs.shape
    targets = X[docs, offsets + 1]
    tail = torch.ones(active.base.vocab, dtype=torch.bool)
    first = cluster.first_positions(X[:, :-1], len(tail))
    allowed = cluster.choice_mask(first[docs], offsets, tail)
    ce, unit, norms = cluster.gradients(active.base, h, targets, allowed)
    explicit = cluster.check_explicit(active.base, h, targets, allowed, norms, unit, .01)
    assert explicit['norm'] == pytest.approx(.01)
    sites = np.zeros((2, len(cluster.SITE_FIELDS)), dtype=np.int64)
    sites[:, cluster.LINE] = docs.numpy()
    sites[:, cluster.POS] = offsets.numpy()
    sites[:, cluster.TARGET] = targets.numpy()
    b = dict(site=sites, h=h.numpy(), g=unit.numpy(), g_norm=norms.numpy(), ce=ce.numpy())
    delta = -.001 * unit
    gains = cluster.score(active.base, b, X.numpy(), 0, tail, delta.numpy(), h.device)
    expected = ce - cluster.losses(cluster.readout(active.base, h + delta), targets, allowed)
    np.testing.assert_allclose(gains[:, :2], expected.numpy())
    assert (gains[:, 1] > 0).all()
    np.testing.assert_allclose(gains[:, 2], .001 * norms.numpy(), rtol=1e-6)
    assert all(parameter.grad is None for parameter in active.parameters())
