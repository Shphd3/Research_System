import numpy as np
import pytest
import torch

import ffn_allocation as a
import ffn_anchor as anchor


@pytest.mark.parametrize('penalty_count', [2, 5])
def test_anchor_fit_matches_direct_solution_and_ignores_excluded_actions(monkeypatch, penalty_count):
    monkeypatch.setattr(a.route, 'BATCH', 2)
    rng = torch.Generator().manual_seed(81)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    x, delta, y = sample(12, 3), sample(12, 6, 4), sample(12, 5) + torch.arange(5)
    ce = torch.cat((torch.full_like(y[:, :1], 8.), 8. - y), dim=-1).reshape(6, 2, 6).numpy()
    span = slice(0, 6)

    def read(part):
        return x[2 * part.start:2 * part.stop].clone()

    def deltas(part):
        return delta[2 * part.start:2 * part.stop]

    kwargs = dict(alternatives=2, penalty_count=penalty_count)
    fit = a.fit_joint(read, deltas, 3, ce, span, 'cpu', **kwargs)
    normalized = (x - x.mean(0)) / x.std(0, correction=0)
    by_action = (normalized[:, None, :, None] * delta[:, 1:3, None, :]).flatten(2)
    intercept = torch.eye(2, dtype=torch.float64).expand(len(x), -1, -1)
    design = torch.cat((by_action, intercept), dim=-1).flatten(0, 1)
    for i, alpha in enumerate(a.ALPHAS):
        penalty = design.new_tensor([penalty_count * len(x) * alpha] * 12 + [0., 0.]).diag()
        expected = torch.linalg.solve(design.T @ design + penalty, design.T @ y[:, :2].reshape(-1))
        torch.testing.assert_close(fit['weights'][i].flatten(), expected[:12])
        torch.testing.assert_close(fit['intercept'][i], expected[12:])
        predicted = a.predict(read, deltas, fit, span)[i]
        assert not predicted[:, 0].any()
        torch.testing.assert_close(predicted[:, 1:], (design @ expected).reshape(-1, 2))
    altered = ce.copy()
    altered[..., 3:] += 1e9
    delta[:, 3:] *= -1e10
    repeat = a.fit_joint(read, deltas, 3, altered, span, 'cpu', **kwargs)
    torch.testing.assert_close(repeat, fit, atol=0, rtol=0)
    default = a.fit_joint(read, deltas, 3, ce, span, 'cpu') if penalty_count == 5 else None
    if default is not None:
        explicit = a.fit_joint(read, deltas, 3, ce, span, 'cpu', alternatives=5, penalty_count=5)
        torch.testing.assert_close(default, explicit, atol=0, rtol=0)


def test_tune_uses_three_choices_and_frozen_native_wins(monkeypatch):
    monkeypatch.setattr(a.route, 'BATCH', 1)
    zero = torch.zeros(1, dtype=torch.float64)
    fit = dict(origin=zero, centered_mean=zero, scale=zero + 1, constant=zero.bool(),
               weights=zero.new_zeros((3, 1, 4)), intercept=zero.new_tensor([[0, -1], [1, 0], [0, 2]]))
    touched = []

    def read(part):
        touched.append(part.start)
        return zero.new_zeros((2, 1))

    def deltas(part):
        return zero.new_zeros((2, 6, 4))

    ce = np.broadcast_to([1., 2., 3., -99., -99., -99.], (1, 2, 6))
    nll, selected = anchor.tune(read, deltas, fit, ce.copy(), slice(2, 3))
    np.testing.assert_array_equal(nll, [1, 2, 3])
    assert selected == 0 and touched == [2]
    scores, choices = anchor.infer(read, deltas, fit, selected, slice(3, 4), 2)
    assert touched == [2, 3]
    np.testing.assert_array_equal(scores, [[[0., 0., -1.], [0., 0., -1.]]])
    assert not choices.any()


def test_archived_actions_require_exact_coordinates_and_rank_ce():
    ce = np.ones((2, 3, 6), dtype=np.float32)
    noise = np.broadcast_to(np.arange(4, dtype=np.uint8), (2, 3, 4))
    coords = dict(line=np.array([5, 6]), index=np.array([19, 41]))
    actions = np.zeros((len(a.SCOPES), len(a.POLICIES), 2, 3), dtype=np.uint8)
    scores = np.zeros((len(a.SCOPES), len(a.FAMILIES), 2, 3, 6))
    archive = dict(**coords, scopes=tuple(a.SCOPES), policies=a.POLICIES, rank_pairs=a.PAIRS,
                   rank_ce=ce.copy(), actions=actions, predicted_advantage=scores,
                   prediction_policies=tuple(a.FAMILIES), noise_columns=noise, donor=[1, 0])
    assert set(anchor.archived_actions(archive, ce, coords, noise)) == set(anchor.ARCHIVED)
    with pytest.raises(AssertionError, match='line'):
        anchor.archived_actions(archive, ce, dict(coords, line=coords['line'][::-1]), noise)
    ce[0, 0, 0] = 2.
    with pytest.raises(AssertionError, match='Rank CE'):
        anchor.archived_actions(archive, ce, coords, noise)


def test_summary_and_paired_sign_preserve_token_denominator():
    ce = np.full((2, 2, 3), 10., dtype=np.float32)
    ce[..., 1] += [[-4, 1], [2, -3]]
    actions = np.zeros((len(anchor.POLICIES), 2, 2), dtype=np.uint8)
    chosen = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    actions[anchor.POLICIES.index('ID')] = chosen
    actions[anchor.POLICIES.index('ID_displaced')] = anchor.f.displace(chosen)
    masks = {bucket: np.ones_like(chosen, dtype=bool) for bucket in anchor.nr.BUCKETS}
    counts = np.stack([mask.sum(-1) for mask in masks.values()], axis=-1)
    sums, loads = anchor.f.document_results(ce, actions, masks)
    rows = {(row['policy'], row['bucket']): row for row in anchor.summarize({}, 2 * sums, 2 * loads[..., :3], counts, 2)}
    row = rows['ID', 'all']
    assert (row['n'], row['model_token_count'], row['nll_sum'], row['chosen_1']) == (4, 8, 66., 4)
    paired = {(row['policy'], row['reference'], row['bucket']): row
              for row in anchor.paired_rows(np.stack((sums, sums)), counts, draws=32)}
    assert paired['ID', 'ID_displaced', 'all']['point'] == -2.5
    assert paired['ID_fixed', 'joint_ID', 'all']['valid_draws'] == 32
