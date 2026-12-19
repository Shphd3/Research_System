import numpy as np
import pytest
import torch
from torch.nn import functional as F

import review_branch as branch
from test_nat_gain import backbone, tokens
from test_v06_train import spec, statistics


def test_common_conditional_and_mass_reconstruct_full_ce_and_gradient():
    logits = torch.tensor([[[1., 2., -2., 3.], [6., 1., 4., 0.], [4., 8., 9., -1.]]],
                          dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[0, 2, 1]])
    valid = torch.tensor([[True, True, False]])
    common = torch.tensor([True, False, True, False])
    within = branch.conditional_loss(logits, target, valid, common)
    mass = branch.mass_loss(logits, valid, common)
    ordinary = F.cross_entropy(logits[valid], target[valid])
    torch.testing.assert_close(within + mass, ordinary, atol=1e-14, rtol=0)
    split_grad, = torch.autograd.grad(within + mass, logits, retain_graph=True)
    ordinary_grad, = torch.autograd.grad(ordinary, logits, retain_graph=True)
    torch.testing.assert_close(split_grad, ordinary_grad, atol=1e-14, rtol=0)
    assert not split_grad[~valid].any()
    within_grad, = torch.autograd.grad(within, logits)
    assert not within_grad[..., ~common].any()


def test_observed_union_uses_only_supervised_labels_and_ignores_excluded_logits():
    observed = torch.zeros(5, dtype=torch.bool)
    keep = torch.tensor([[True, False]])
    branch.observe_labels(observed, torch.tensor([[2, 2, 3]]), torch.tensor([[True, True, False]]))
    assert observed.nonzero().flatten().tolist() == [2]
    target = torch.tensor([[0, 4]])
    branch.observe_labels(observed, target, keep)
    assert observed.nonzero().flatten().tolist() == [0, 2]
    logits = torch.tensor([[[1., 2., 3., 4., 5.], [6., 7., 8., 9., 10.]]], requires_grad=True)
    changed = logits.detach().clone()
    changed[..., ~observed] += 10000
    changed[~keep] -= 10000
    changed.requires_grad_()
    actual = branch.conditional_loss(logits, target, keep, observed)
    other = branch.conditional_loss(changed, torch.tensor([[0, 1]]), keep, observed)
    torch.testing.assert_close(actual, other, atol=0, rtol=0)
    grad, = torch.autograd.grad(actual, logits)
    other_grad, = torch.autograd.grad(other, changed)
    torch.testing.assert_close(grad, other_grad, atol=0, rtol=0)
    assert not grad[..., ~observed].any() and not grad[~keep].any()


@pytest.mark.parametrize('policy', ['within', 'observed'])
def test_restricted_training_matches_trainer_when_all_classes_are_eligible(policy):
    train = branch.trainer
    base, stats = backbone('gg'), statistics()
    arm_cfg = spec('linear')
    ordinary, opt = train.build_arm(base, arm_cfg, stats, 7)
    restricted, other_opt = train.build_arm(base, arm_cfg, stats, 7)
    words = tokens()[:, :7]
    x, y = words[:, :-1], words[:, 1:]
    valid = torch.arange(x.shape[1]).expand_as(x) % 2 == 0
    support = torch.ones(base.vocab, dtype=torch.bool)

    def forward(model, text):
        assert torch.equal(text, x)
        return train.predict(model, text, 'prefix', None, stats, {})

    expected = train.train_step(ordinary, opt, lambda text: forward(ordinary, text), x, y, valid, .95)
    actual = branch.restricted_step(restricted, other_opt, lambda text: forward(restricted, text),
                                    x, y, valid, policy, support)
    for key in ('loss', 'norm'):
        torch.testing.assert_close(actual[key], expected[key], atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(train.nt.trainables(restricted), train.nt.trainables(ordinary), atol=2e-7, rtol=1e-5)
    actual_adam, expected_adam = other_opt.state_dict(), opt.state_dict()
    assert actual_adam['param_groups'] == expected_adam['param_groups']
    torch.testing.assert_close(actual_adam['state'], expected_adam['state'], atol=1e-8, rtol=1e-5)
    train.group_clocks(other_opt, {'gain': 1})


def test_paired_document_bootstrap_matches_manual_counts_and_fixed_model_average():
    counts = np.repeat(np.array([[1], [4], [0]]), len(branch.nr.BUCKETS), axis=1)
    counts[:, -1] = 0
    zero = np.zeros((4, len(branch.mass.METRICS), *counts.shape))
    within = zero.copy()
    within[:, 0, 0, 0] = [-1., -3., -5., -7.]
    within[:, 0, 1, 0] = -8.
    panel = {('a', 'frozen'): zero, ('a', 'ordinary'): within / 2, ('a', 'within'): within}
    draws = 97
    rows = branch.paired_rows(panel, counts, draws)
    sampled = np.random.default_rng(branch.nr.SEED).integers(3, size=(draws, 3))
    expected = [np.array([-4., -8., 0.])[ids].sum() / counts[ids, 0].sum()
                for ids in sampled if counts[ids, 0].sum()]
    for base, scale in (('frozen', 1.), ('ordinary', .5)):
        row, = [r for r in rows if (r['policy'], r['base_policy'], r['metric'], r['bucket']) ==
                ('within', base, 'nll', 'all')]
        assert row['n'] == 5 and row['n_models'] == row['n_models_negative'] == 4
        assert row['point'] == pytest.approx(-scale * 12 / 5) and row['valid_draws'] == len(expected)
        np.testing.assert_allclose([row['lower'], row['upper']], np.percentile(scale * np.array(expected), (2.5, 97.5)))
    assert all(row['point'] is None and row['valid_draws'] == 0 for row in rows if row['bucket'] == branch.nr.BUCKETS[-1])
