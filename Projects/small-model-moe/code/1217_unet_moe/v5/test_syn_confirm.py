from itertools import product

import numpy as np
import pytest

import syn_confirm as confirm
import syn_report as sr


def test_saved_transform_matches_t5_and_never_refits(monkeypatch):
    fit = np.array([[1., 7.], [3., 7.], [5., 7.]])
    mean, scale, intercept, beta = sr.fit_ridge(fit, np.array([2., -1., 3.]))
    test = np.array([[9., 3.], [2., 8.], [6., 2.], [1., 1.]])
    blocks = dict(C=dict(a=test[:, 0], b=test[:, 1]))
    model = dict(view='C', columns=['a', 'b'], mean=mean.tolist(), scale=scale.tolist(),
                 intercept=intercept, beta=beta.tolist())
    expected = intercept + ((test - mean) / scale) @ beta

    def fail(*args):
        pytest.fail('confirmation attempted to refit the saved model')

    monkeypatch.setattr(sr, 'fit_ridge', fail)
    np.testing.assert_array_equal(confirm.predict(blocks, model), expected)
    single = dict(C=dict(a=test[:1, 0], b=test[:1, 1]))
    np.testing.assert_allclose(confirm.predict(single, model), expected[:1], rtol=1e-14, atol=1e-14)
    actual = np.array([1., -1., 2., -2.])
    sources, targets = np.array([0, 1, 0, 1]), np.array([2, 2, 3, 3])
    assert list(confirm.score_views(blocks, actual, sources, targets, [model])) == [
        ('C', sr.score(actual, expected, sources, targets))]
    with pytest.raises(AssertionError):
        confirm.predict(blocks, dict(model, columns=['b', 'a']))


def test_model_keys_and_fit_world_lock():
    rows = [dict(step=step, site=site, eta=eta, view=view, fit_worlds=list(sr.FIT), n_fit_pairs=12)
            for step, site, eta, view in product(sr.STEPS, sr.SITES, confirm.ETAS, sr.DESIGNS)]
    assert len(confirm.index_models(rows)) == len(rows)
    assert set(sr.FIT + sr.TEST).isdisjoint(confirm.WORLDS)
    assert confirm.WORLDS == tuple(range(173201, 173241))
    for arms in confirm.CONTRASTS:
        assert all('oracle' not in sr.DESIGNS[view] for view in arms)
    with pytest.raises(AssertionError):
        confirm.index_models(rows[:-1])
    with pytest.raises(AssertionError):
        confirm.index_models(rows + [rows[0]])
    rows[0] = dict(rows[0], fit_worlds=[*sr.FIT[:-1], confirm.WORLDS[0]])
    with pytest.raises(AssertionError):
        confirm.index_models(rows)


def test_function_strata_use_only_eligible_pairs_and_norms_use_source_cues():
    source_cue = np.array([0, 13, 26, 39])
    target_cue = np.array([1, 62, 75])
    zero = np.array([False, False, False, True])
    i, j, counts = sr.eligible_pairs(source_cue, target_cue, zero, np.where(zero, 0., .03), .03)
    # Shared first operands exclude (0, 1). Shared second operands exclude
    # (13, 1), (26, 62), and (39, 75). Zero direction then excludes (39, 1) and (39, 62).
    assert counts == dict(zero_sources=1, excluded_zero_pairs=2, excluded_shared_token_pairs=4)
    assert list(zip(source_cue[i], target_cue[j], strict=True)) == [
        (0, 62), (0, 75), (13, 62), (13, 75), (26, 1), (26, 75),
    ]
    pair_e = np.zeros(sr.CUES, dtype=int)
    pair_e[source_cue], pair_e[target_cue] = [0, 1, 2, 1], [0, 1, 2]
    arrays = dict(pair_e=pair_e, source_cue=source_cue, source_grad_norm_qk=np.array([1., 4., 8., 0.]))
    actual = np.arange(1., len(i) + 1)
    blocks = {name: {} for name in ('h', 'pca', 'random', 'sae', 'scores', 'gradient', 'utility')}
    rows = list(confirm.function_rows({}, arrays, 'qk', source_cue[i], target_cue[j], actual, blocks))
    by_group = {row['subgroup']: row for row in rows}
    whole = by_group['all_same_vs_other']
    assert (whole['n_same'], whole['n_other']) == (2, 4)
    assert (whole['mean_same'], whole['mean_other'], whole['same_minus_other']) == (4.5, 3., 1.5)
    rare = by_group['rare_same_vs_other']
    assert (rare['n_same'], rare['n_other']) == (2, 1)
    assert (rare['mean_same'], rare['mean_other'], rare['same_minus_other']) == (4.5, 4., .5)
    directional = by_group['public_to_rare_vs_rare_to_public']
    assert (directional['n_same'], directional['n_other']) == (2, 1)
    assert directional['mean_same'] == 1.5 and directional['mean_other'] == 5.
    norm = by_group['public_vs_rare']
    assert (norm['n_same'], norm['n_other'], norm['mean_same'], norm['mean_other']) == (1, 3, 1., 4.)


def test_paired_world_bootstrap_and_undefined_metrics():
    draws = confirm.bootstrap_indices(3)
    expected = np.random.default_rng(12171215).integers(3, size=(20000, 3))
    np.testing.assert_array_equal(draws, expected)
    for values in ([1., 4., -1.], [1., None, -1.], [None, None, None]):
        assert confirm.interval(values, draws) == sr.interval(values, draws)
    treated = [dict(world=world, mse=mse, n_pairs=n) for world, mse, n in ((1, 1., 10), (2, 9., 1000), (3, None, 0))]
    base = [dict(world=world, mse=mse) for world, mse in ((1, 3.), (2, 8.), (3, 2.))]
    actual = confirm.paired_interval(treated, base, 'mse', -1, draws)
    assert actual == sr.interval([2., -1., None], draws)
    assert actual['point'] == .5 and actual['n_worlds'] == 2
    with pytest.raises(AssertionError):
        confirm.paired_interval(treated, base[::-1], 'mse', -1, draws)


def test_only_primary_lower_bound_decides():
    primary = dict(step=48, site='gate', eta=.03, added='simple+sae', reference='simple',
                   metric='selected_gain_improvement', point=.02, lower=.001, upper=.04,
                   n_worlds=40, valid_draws=20000)
    qk = dict(primary, site='qk', lower=-.01)
    secondary = dict(primary, metric='mse_reduction', lower=.5)
    assert confirm.decision([secondary, qk, primary])['accepted'] is True
    assert confirm.decision([secondary, qk, dict(primary, lower=0.)])['accepted'] is False
    with pytest.raises(AssertionError):
        confirm.decision([dict(primary, n_worlds=39)])
