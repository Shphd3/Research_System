import numpy as np
import torch

import v12_route as route


def test_read_capture_documents_preserves_structured_index(tmp_path):
    shape = (2, 3)
    dtype = np.dtype([('shard', '<i4'), ('line', '<i4'), ('text', 'V32'), ('tokens', 'V32')])
    index = np.array([(3, 12, b'a' * 32, b'b' * 32), (4, 19, b'c' * 32, b'd' * 32)], dtype=dtype)
    docs = {key: np.full(shape, key in ('all', 'common'), dtype=bool) for key in route.nr.BUCKETS}
    docs.update(line=np.arange(254818, 254820), index=index)
    path = tmp_path / 'documents.npz'
    np.savez_compressed(path, **docs)
    spec = {key: dict(shape=list(value.shape), dtype=str(value.dtype)) for key, value in docs.items()}

    actual = route.read_capture_documents(path, spec, 254818, shape)

    assert actual['index'].dtype == dtype
    np.testing.assert_array_equal(actual['index'], index)


def test_pw_keeps_only_lexical_support_columns():
    prefix = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    support = np.arange(44, dtype=np.float32).reshape(2, 2, 11)
    arrays = dict(feature_prefix=prefix, feature_support=support,
                  feature_prediction=np.ones((2, 2, 9), dtype=np.float32))
    widths = dict(prefix=2, support=11, prediction=9)
    part = slice(1, 2)
    expected = np.concatenate((prefix[part], support[part][..., [0, 1, 2, 3, 6, 9]]), axis=-1).reshape(2, 8)
    actual = route.feature_batch(arrays, widths, 'PW', part, 'cpu')
    np.testing.assert_array_equal(actual.numpy(), expected)
    support[..., [4, 5, 7, 8, 10]] += 1000
    arrays['feature_prediction'] *= -1
    torch.testing.assert_close(route.feature_batch(arrays, widths, 'PW', part, 'cpu'), actual, rtol=0, atol=0)


def fixture_losses(delta):
    return np.stack((np.full_like(delta, 10.), 10. + delta), axis=-1)


def test_joint_ridge_matches_direct_solve_and_masks_constant_channel():
    x = np.array([[0., 4., 2.], [1., 4., -1.], [4., 4., 3.], [5., 4., -2.]])
    delta = np.stack((2 * x[:, 0] - 4, x[:, 2], x[:, 0] + x[:, 2]), axis=1)

    def read(part):
        return torch.tensor(x[part])

    fit = route.fit_ridges(read, 3, fixture_losses(delta[:, None]), slice(0, 4), 'cpu')
    assert fit['constant'].tolist() == [False, True, False]
    np.testing.assert_allclose(fit['origin'] + fit['centered_mean'], x.mean(0))
    z = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1.)
    y = np.stack((delta, np.tanh(delta / 2)), axis=-1).reshape(4, -1)
    np.testing.assert_allclose(fit['intercept'], y.mean(0))
    for i, alpha in enumerate(route.ALPHAS):
        expected = np.linalg.solve(z.T @ z + 4 * alpha * np.eye(3), z.T @ (y - y.mean(0)))
        np.testing.assert_allclose(fit['weights'][i], expected, atol=1e-12)
    changed = torch.tensor([[1., 200., 0.]])
    assert route.standardize(changed, fit)[0, 1] == 0


def test_selection_uses_selected_nll_and_breaks_ties_by_order():
    fit = dict(origin=torch.zeros(1, dtype=torch.float64), centered_mean=torch.zeros(1, dtype=torch.float64),
               scale=torch.ones(1, dtype=torch.float64), constant=torch.zeros(1, dtype=torch.bool),
               intercept=torch.zeros(6, dtype=torch.float64),
               weights=torch.tensor([[[-1.] * 6], [[1.] * 6], [[1.] * 6]], dtype=torch.float64))
    delta = np.ones((2, 1, 3))
    delta[1] *= -2

    def read(part):
        return torch.tensor([[1.], [-1.]], dtype=torch.float64)[part]

    nll, selected = route.tune_ridges(read, fit, fixture_losses(delta), slice(0, 2))
    np.testing.assert_allclose(nll[:, 0, 0], [10.5, 9., 9.])
    np.testing.assert_array_equal(selected, np.ones((3, 2), dtype=int))
    assert (route.select_alphas(np.ones_like(nll)) == 0).all()

    def tied(part):
        return torch.zeros((part.stop - part.start, 1), dtype=torch.float64)

    assert not route.infer(tied, fit, selected, slice(2, 4), 1).any()


def test_training_reads_only_fit_and_tune_and_decisions_survive_final_changes(monkeypatch):
    monkeypatch.setattr(route, 'BATCH', 1)
    x = torch.tensor([[-2.], [-1.], [1.], [2.], [3.], [-3.]], dtype=torch.float64)
    delta = np.broadcast_to(x.numpy()[:, None], (6, 1, 3)).copy()
    mix = fixture_losses(delta)
    calls = []

    def read(part):
        calls.extend(range(part.start, part.stop))
        return x[part].clone()

    fit = route.fit_ridges(read, 1, mix[:2], slice(0, 2), 'cpu')
    _, selected = route.tune_ridges(read, fit, mix[2:4], slice(2, 4))
    assert set(calls) == {0, 1, 2, 3}
    calls.clear()
    choice = route.infer(read, fit, selected, slice(4, 6), 1)[:, 0]
    assert calls == [4, 5]
    masks = {key: np.ones((2, 1), dtype=bool) for key in route.nr.BUCKETS}
    native = np.full((2, 1), 7.)
    before = choice.copy()
    sums, loads, oracle = route.stage_document_sums(mix[4:], native, {'fit': choice}, masks)
    changed_sums, changed_loads, changed_oracle = route.stage_document_sums(
        fixture_losses(-delta[4:]), native, {'fit': choice}, masks)
    np.testing.assert_array_equal(choice, before)
    np.testing.assert_array_equal(loads[:, 0], changed_loads[:, 0])
    np.testing.assert_array_equal(oracle, 1 - changed_oracle)
    assert (sums[:, 0] != changed_sums[:, 0]).any()


def test_sparse_batch_scatter_keeps_every_slot_and_channel_alignment():
    indices = np.arange(16, dtype=np.uint16).reshape(1, 1, 16)
    magnitudes = np.arange(1, 17, dtype=np.float32).reshape(1, 1, 16)
    arrays = dict(feature_prefix=np.array([[[8.]]], dtype=np.float32),
                  feature_sae_index=indices, feature_sae_magnitude=magnitudes,
                  feature_random_index=indices + 1, feature_random_magnitude=magnitudes * 2)
    width = dict(prefix=1, sae=17, random=17)
    result = route.feature_batch(arrays, width, 'PDZ', slice(0, 1), 'cpu')
    assert result.dtype == torch.float64
    expected = [8., *range(1, 17), 0., 0., *(2 * z for z in range(1, 17))]
    np.testing.assert_array_equal(result.numpy()[0], expected)


def test_controls_oracle_and_document_rotation_agree_with_direct_scoring():
    delta = np.broadcast_to(np.array([[2., -1.], [-2., 3.], [1., -1.]])[..., None], (3, 2, 3))
    ce = fixture_losses(delta)
    prefix = np.array([[0, 1], [1, 0], [1, 1]])
    support = np.array([[1, 0], [0, 0], [1, 0]])
    choices = route.control_choices(ce[:1], prefix, support)
    np.testing.assert_array_equal(choices['repeated_query'][0], prefix)
    np.testing.assert_array_equal(choices['past_tail_successor'][0], support)
    assert choices['fit_best'].all() and choices['always_A'].all() and not choices['always_B'].any()
    rotated = route.rotate(choices['past_tail_successor'])
    np.testing.assert_array_equal(rotated[:, 0], choices['past_tail_successor'][:, -1])
    np.testing.assert_array_equal(rotated.sum(axis=-2), choices['past_tail_successor'].sum(axis=-2))
    choices['rotated'] = rotated
    masks = dict.fromkeys(route.nr.BUCKETS, np.ones(prefix.shape, dtype=bool))
    native = np.full(prefix.shape, 6.)
    sums, loads, oracle = route.stage_document_sums(ce, native, choices, masks)
    for i, choice in enumerate((*choices.values(), oracle)):
        expected = np.where(choice[0], ce[..., 0, 0], ce[..., 0, 1])
        np.testing.assert_array_equal(sums[0, i, :, 0], expected.sum(-1))
        np.testing.assert_array_equal(loads[0, i, :, 0], choice[0].sum(-1))
    np.testing.assert_array_equal(sums[0, -2, :, 0], ce[..., 0, :].min(-1).sum(-1))
    np.testing.assert_array_equal(sums[0, -1, :, 0], native.sum(-1))


def test_paired_bootstrap_uses_shared_weighted_denominator_and_fixed_model_mean():
    policies = (*route.CONTROLS, route.ORACLE, route.NATIVE,
                *(name for family in route.FAMILIES for name in (f'ridge_raw_{family}', f'ridge_raw_{family}_rotated')))
    counts = np.zeros((3, len(route.nr.BUCKETS)), dtype=np.int64)
    counts[:, 0] = [1, 3, 2]
    sums = np.zeros((2, 3, 2, len(policies), *counts.shape))
    i = policies.index('ridge_raw_PSBM')
    sums[:, 0, 0, i, :, 0] = [[-1, -6, 2], [-3, 0, 6]]
    draws = 64
    rows = list(route.paired_rows(sums, counts, policies, draws=draws))
    row, = (row for row in rows if (row['pair'], row['stage'], row['policy'], row['reference'], row['bucket']) ==
            (route.PAIR_NAMES[0], 'mix', 'ridge_raw_PSBM', 'always_A', 'all'))
    lexical = {(r['pair'], r['stage'], r['policy'], r['bucket'])
               for r in rows if r['reference'] == 'ridge_raw_PW'}
    assert lexical == {(pair, stage, policy, bucket) for pair in route.PAIR_NAMES for stage in route.STAGES
                       for policy in ('ridge_raw_PSBM', 'ridge_raw_PSB') for bucket in route.nr.BUCKETS}
    delta = np.array([-2., -3., 4.])
    index = np.random.default_rng(route.SEED).integers(3, size=(draws, 3))
    expected = delta[index].sum(1) / counts[index, 0].sum(1)
    assert row['n_models'] == 2 and row['n_models_negative'] == 1
    assert row['n'] == 6 and row['valid_draws'] == draws
    np.testing.assert_allclose([row['point'], row['lower'], row['upper']],
                               [delta.sum() / 6, *np.percentile(expected, [2.5, 97.5])])
