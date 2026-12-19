import numpy as np
import torch

from e1_model import E1
import e69_cluster as c
import e69_residual as r
from test_e1_model import X, base_model, one_thread


def block(h, ids, x=None):
    site = np.zeros((len(ids), len(c.SITE_FIELDS)), dtype=np.int64)
    site[:, c.INPUT] = ids
    return dict(h=h, x=h if x is None else x, site=site)


def test_fit_only_conditional_means_and_ridge():
    groups = np.array([0, 0, 1, 1, 2])
    a = block(np.array([[3., 0.], [0., 2.]]), [0, 1])
    b = block(np.array([[0., 5.], [0., 4.]]), [1, 2])
    fit = r.fit_common((a, b), groups)
    held = block(np.array([[1., 0.], [0., -3.], [1., 1.]]), [0, 3, 4])
    features = r.residual_features(held, fit, groups)
    expected = np.array([[11 / 27, 16 / 27], [0., 1.], [.25, .75]])
    np.testing.assert_allclose(features['onlytoken'], expected)
    np.testing.assert_allclose(features['token'], r.normalized(held['h']) - expected)
    changed = r.residual_features(dict(held, h=-held['h']), fit, groups)
    np.testing.assert_array_equal(changed['onlytoken'], features['onlytoken'])
    assert np.linalg.norm(r.residual_features(a, fit, groups)['pred']) < .01


def test_remove_leading_common_axes_and_handle_zero_residual():
    basis = np.eye(10)
    h = np.concatenate((basis, -basis))
    h = np.repeat(h, np.tile([3] * 8 + [1, 1], 2), axis=0)
    fit = r.fit_common((block(h, np.zeros(len(h), dtype=int)),), np.array([0]))
    residual = r.residual_features(block(basis, np.zeros(10, dtype=int)), fit, np.array([0]))['svd']
    np.testing.assert_allclose(residual[:8], 0., atol=1e-14)
    np.testing.assert_allclose(residual[8:], basis[8:], atol=1e-14)
    zero = np.zeros((2, 10))
    fits, fallback = r.routing_fit((zero, zero), None, None, None, ('cross', 'pca'))
    assert fits == {} and fallback is None
    np.testing.assert_array_equal(r.fill_zero(residual, basis[-1])[:8], np.tile(basis[-1], (8, 1)))


def test_split_keeps_unseen_tail_on_gold_side_and_donors_differ_in_both_ids():
    x = torch.tensor([[0, 1, 4], [0, 3, 4]])
    tail = torch.tensor([False, True, True, True, True, True])
    bits = torch.tensor([0, 0, 0, 1, 1, 1])
    target = torch.tensor([2, 5])
    allowed = c.choice_mask(c.first_positions(x, len(tail)), torch.tensor([1, 1]), tail)
    assert r.split_mask(allowed, target, bits).tolist() == [[False, False, True, False, False, False],
                                                          [False, False, False, False, True, True]]
    site = np.zeros((36, len(c.SITE_FIELDS)), dtype=int)
    site[:, c.INPUT] = np.repeat(np.arange(6), 6)
    site[:, c.TARGET] = np.tile(np.arange(6), 6)
    partition = c.token_buckets(6, np.random.default_rng(24))
    bucket = c.buckets(site, partition)
    for row, key in zip(site, bucket, strict=True):
        peers = site[bucket == key ^ 3]
        assert len(peers) == 9
        assert (peers[:, [c.INPUT, c.TARGET]] != row[[c.INPUT, c.TARGET]]).all()


def test_pair_reconstruction_matches_factual_and_explicit_other_expert_pair():
    model = E1(base_model(), 'continuous', reuse_gate='soft_detach', ffn_execution='selected').eval()
    model.requires_grad_(False)
    docs = torch.tensor([0, 1])
    offsets = torch.tensor([2, 2])
    tokens = X[:, :-1]
    x, m, h, expert = c.factual(model, tokens, docs, offsets)
    target = X[docs, offsets + 1]
    allowed = c.choice_mask(c.first_positions(tokens, model.base.vocab), offsets,
                            torch.ones(model.base.vocab, dtype=torch.bool))
    measured, logit_error, ce_error = r.pair_responses(model.base, x, m, h, target, allowed, expert)
    assert max(logit_error, ce_error) < 2e-4
    layer = model.base.layers[-1]
    pair = list(r.PAIRS[-1])
    w = (x @ layer.router.weight[pair].T).softmax(dim=-1)
    outputs = [torch.nn.functional.gelu(x @ layer.expert_w1[i]) @ layer.expert_w2[i] for i in pair]
    alternate = h - m + w[:, :1] * outputs[0] + w[:, 1:] * outputs[1]
    expected = c.losses(c.readout(model.base, h), target, allowed) - c.losses(
        c.readout(model.base, alternate), target, allowed)
    torch.testing.assert_close(measured[:, -1], expected, atol=2e-6, rtol=0.)


def test_actions_use_A_only_and_keep_native_for_nonpositive_prediction():
    a = np.array([[0., 2., -1., 0., 0., 0.], [-1., 0., 0., -1., 0., -1.], [9., 0., 0., 0., 0., 0.]])
    loads = c.load_table(np.array([0, 0, 0]), np.array([0, 1, 2]), 3)
    pred = r.predict_pairs(a, np.array([3, 3, 0]), np.array([0, 1, 0]), loads)[0]
    np.testing.assert_array_equal(pred[2], a[:2].mean(axis=0))
    actual = np.zeros((3, 6, 2))
    actual[:, 0] = 10.
    actual[:, 1] = [-3., -2.]
    action, gain, dots, cosine = r.evaluate_actions(pred, actual)
    np.testing.assert_array_equal(action, [2, 0, 2])
    np.testing.assert_array_equal(gain, [[-3., -2.], [0., 0.], [-3., -2.]])
    reference = (pred[0] - pred[0].mean()) @ (actual[0, :, 1] - actual[0, :, 1].mean())
    np.testing.assert_allclose(dots[0], reference)
    assert np.isfinite(cosine).all()
    np.testing.assert_array_equal(r.evaluate_actions(pred, actual[:, ::-1])[0], action)


def test_full_route_and_partition_match_e69t_draw_order():
    rng = np.random.default_rng(15)
    blocks = [block(rng.normal(size=(32, 10)), rng.integers(8, size=32)) for _ in range(4)]
    for part in blocks:
        part['g'] = r.normalized(rng.normal(size=part['h'].shape))
    seed = 702
    groups = np.arange(8) // 2
    routes, bits, _, _ = r.routes_for(blocks, groups, np.random.default_rng(seed))
    old = np.random.default_rng(seed)
    grad = [part['g'] for part in blocks[:2]]
    permutations = [old.permutation(len(g)) for g in grad]
    random = old.standard_normal((10, c.WIDTH))
    np.testing.assert_array_equal(bits, c.token_buckets(8, old))
    fit = c.fit_bases([part['h'] for part in blocks[:2]], grad, random, permutations)['cross']
    for actual, part in zip(routes['full_cross'][:2], blocks[2:], strict=True):
        np.testing.assert_array_equal(actual, c.route(part['h'], fit))
