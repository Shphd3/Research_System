import inspect

import numpy as np
import pytest
import torch

import v06_utility as utility


CPU = torch.device('cpu')


def panel(signal):
    x = torch.as_tensor(signal, dtype=torch.float32).reshape(-1, 1)
    public = torch.full_like(x, 3.)
    ce = torch.stack((public, public - x, public + x, public + 2), dim=-1)
    features = {'prefix': torch.ones((*x.shape, 1)), 'match': x.unsqueeze(-1)}
    return utility.Panel(features, ce, torch.zeros_like(x, dtype=torch.uint8), torch.zeros_like(ce))


def test_family_labels_and_random_fit_coordinates():
    labels = {'+'.join(family) for family in utility.FAMILIES}
    assert labels == set(utility.VIEWS) | {f'prefix+{name}' for name in utility.VIEWS if name != 'prefix'} | {
        'prefix+match+prediction', 'prefix+match+sae', 'prefix+match+random',
    }
    assert len(labels) == len(utility.FAMILIES)
    coords = utility.fit_positions(64, 19, 8, 712)
    np.testing.assert_array_equal(coords, utility.fit_positions(64, 19, 8, 712))
    np.testing.assert_array_equal(coords // 8, np.broadcast_to(np.arange(3), (64, 3)))
    assert (coords < 19).all() and len(np.unique(coords[:, 0])) > 1
    with pytest.raises(AssertionError):
        utility.fit_positions(2, 1, 8, 712)


def test_predictive_signal_beats_shuffled_actions_and_auxiliary_view_at_t1():
    fit = panel([-1, 1] * 32)
    dev = panel([1, -1] * 8)
    test = panel([-1, -1, 1, 1] * 4)
    family = ('prefix', 'match')
    candidates = utility.fit_candidates(fit, family, 7, CPU)
    assert all(model.scale[0] == 1 and model.weight[0].count_nonzero() == 0 for model in candidates.values())
    _, dev_actions = utility.infer(candidates, dev.features, family, 3, CPU)
    alpha, scores = utility.choose_alpha(dev_actions, dev.ce)
    assert alpha == min(utility.ALPHAS) and set(scores.values()) == {2.}
    assert 'ce' not in inspect.signature(utility.infer).parameters
    selected = {alpha: candidates[alpha]}
    _, held = utility.infer(selected, test.features, family, 5, CPU)
    controls, donors = utility.action_controls(held[alpha], 712)
    _, ablated = utility.infer(selected, test.features, family, 4, CPU, donors=donors)
    torch.testing.assert_close(ablated[alpha], controls['permuted'])
    torch.testing.assert_close(controls['permuted'], controls['policy'][donors])
    assert (donors != torch.arange(len(donors))).all()
    torch.testing.assert_close(donors.sort().values, torch.arange(len(donors)))
    assert utility.route_loss(test.ce, controls['policy']).mean() < utility.route_loss(test.ce, controls['permuted']).mean()
    assert utility.route_loss(test.ce, controls['policy']).mean() < utility.route_loss(test.ce, controls['swap']).mean()
    changed_test = utility.Panel(test.features, test.ce.flip(-1), test.prior, test.log_gate)
    _, same_actions = utility.infer(selected, changed_test.features, family, 6, CPU)
    torch.testing.assert_close(same_actions[alpha], held[alpha])


def test_fit_normalization_and_dev_nll_select_distinct_roles():
    fit = panel([0, 2, 4, 2])
    dev = panel([10, 10])
    family = ('match',)
    candidates = utility.fit_candidates(fit, family, 3, CPU)
    for model in candidates.values():
        torch.testing.assert_close(model.mean, torch.tensor([2.], dtype=torch.float64))
        torch.testing.assert_close(model.scale, torch.tensor([np.sqrt(2)], dtype=torch.float64))
        torch.testing.assert_close(model.intercept, torch.tensor([-2., 2., 2.], dtype=torch.float64))
    actions = {alpha: torch.full((2, 1), route, dtype=torch.uint8)
               for alpha, route in zip(utility.ALPHAS, (0, 2, 1), strict=True)}
    # The action selector sees the observed DEV loss, so use nonnegative CEs.
    dev_ce = dev.ce.abs()
    chosen, scores = utility.choose_alpha(actions, dev_ce)
    assert chosen == 0.0001 and scores[0.0001] < scores[1.0] < scores[0.01]
    permuted_ce = dev_ce[..., [2, 1, 0, 3]]
    chosen, scores = utility.choose_alpha(actions, permuted_ce)
    assert chosen == 0.01 and scores[0.01] < scores[1.0] < scores[0.0001]


def test_donor_alignment_and_private_swap_preserve_position():
    a = (torch.arange(15).reshape(5, 3) % 4).to(torch.uint8)
    variants, donors = utility.action_controls(a, 33)
    torch.testing.assert_close(donors, utility.donor_order(5, 33))
    torch.testing.assert_close(variants['permuted'], a[donors, :])
    torch.testing.assert_close(variants['swap'], torch.tensor([0, 2, 3, 1], dtype=torch.uint8)[a.long()])
    prefix = torch.arange(15).reshape(5, 3, 1).float()
    features = {'prefix': prefix, 'match': prefix + 40, 'sae': prefix + 80}
    block = utility.feature_block(features, ('prefix', 'match', 'sae'), slice(1, 4), CPU, donors)
    expected = torch.cat((prefix[1:4], prefix[donors[1:4]] + 40, prefix[donors[1:4]] + 80), -1)
    torch.testing.assert_close(block, expected.double())


def test_paired_resampling_uses_token_counts_and_zero_support_is_blank():
    counts = np.zeros((2, len(utility.nr.BUCKETS)), dtype=np.int64)
    counts[:, 0] = (1, 3)
    counts[:, 1] = (1, 0)
    zero = np.zeros_like(counts, dtype=np.float64)
    trial = zero.copy()
    trial[0, :2] = 4.
    sums = {('public', 'policy'): zero, ('fit_fixed', 'policy'): zero,
            ('prefix', 'policy'): zero, ('match', 'policy'): trial, ('match', 'permuted'): zero}
    draws = 32
    boot = utility.bootstrap_means(sums, counts, draws)
    sampled = np.random.default_rng(utility.nr.SEED).integers(2, size=(draws, 2))
    expected = trial[sampled].sum(1)[:, 0] / counts[sampled].sum(1)[:, 0]
    np.testing.assert_array_equal(boot[:, 3, 0], expected)
    assert np.isnan(boot[np.all(sampled == 1, axis=1), 3, 1]).all()
    loads = {case: np.repeat(counts[..., None], utility.v06.ROUTES, axis=-1) * (np.arange(4) == 0)
             for case in sums}
    summary, paired = utility.report_rows(sums, loads, counts, draws)
    rows = {(row['method'], row['variant'], row['bucket']): row for row in summary}
    full = rows['match', 'policy', 'all']
    assert full['n'] == 4 and full['delta_vs_public'] == 1. and full['load_0'] == 4
    np.testing.assert_allclose([full['lower_vs_public'], full['upper_vs_public']], np.percentile(expected, (2.5, 97.5)))
    assert rows['match', 'policy', 'tail']['nll'] is None
    assert rows['match', 'policy', 'tail']['valid_draws_vs_public'] == 0
    interaction, = (row for row in paired if row['bucket'] == 'all')
    assert interaction['control'] == 'permuted' and interaction['point'] == 1.
