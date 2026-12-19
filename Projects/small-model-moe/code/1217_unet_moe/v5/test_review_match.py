from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import review_match as match


def test_save_verified_snapshots_restored_checkpoint(tmp_path, monkeypatch):
    def build():
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.AdamW([dict(params=model.parameters(), name='gain', lr=.01)])
        return model, optimizer

    def snapshot(state):
        return dict(deepcopy(state), snapshot_taken=True)

    assert_equal = match.trainer.assert_checkpoint_equal

    def require_snapshot(actual, expected):
        assert actual['snapshot_taken'] is True
        assert_equal(actual, expected)

    monkeypatch.setattr(match.trainer, 'assert_checkpoint_equal', require_snapshot)
    engine = SimpleNamespace(snapshot=snapshot, fingerprint=lambda model: model.weight.item())
    telemetry = SimpleNamespace(store_rng=lambda device: torch.random.get_rng_state(),
                                load_rng=torch.random.set_rng_state)
    u = SimpleNamespace(sha=lambda path: path.read_bytes())
    model, optimizer = build()
    rates = {'gain': .005}
    match.scaled_groups(optimizer, rates)
    model(torch.ones(1, 1)).sum().backward()
    optimizer.step()

    restored, _ = match.save_verified(u, engine, telemetry, tmp_path / 'branch', build, model,
                                      optimizer, rates, dict(progress=dict(group_steps={'gain': 1})))
    assert not restored.training


def test_first_bracket_on_nonmonotone_path():
    rates = (0., .25, .5, .75, 1.)
    found = match.bracket(rates, (5., 6., 2., 5., 1.), 4.)
    assert (found['left_rate'], found['right_rate'], found['right_weight']) == (.25, .5, .5)
    found = match.bracket(rates, (1., 5., 2., 5., 1.), 4.)
    assert (found['left_rate'], found['right_rate'], found['right_weight']) == (0., .25, .75)


@pytest.mark.parametrize(('losses', 'target', 'weight'), [((4., 2., 1.), 2., 1.),
                                                            ((2., 4., 1.), 2., 0.),
                                                            ((2., 2., 1.), 2., 0.)])
def test_endpoint_equality_and_flat_bracket(losses, target, weight):
    result = match.bracket((0., .5, 1.), losses, target)
    assert result['matched'] and result['left_rate'] == 0 and result['right_rate'] == .5
    assert result['right_weight'] == weight


def test_no_extrapolation():
    result = match.bracket((0., .5, 1.), (4., 2., 3.), 1.)
    assert result == dict(matched=False, left_rate=None, right_rate=None, left_nll=None,
                          right_nll=None, right_weight=None)


def synthetic():
    counts = np.tile(np.array([[1], [3], [2], [4]]), (1, len(match.nr.BUCKETS)))
    model = np.arange(4)[:, None, None, None]
    metric = np.arange(len(match.mass.METRICS))[None, :, None, None]
    bucket = np.arange(len(match.nr.BUCKETS))[None, None, None, :]
    baseline = (10 + model + metric + bucket) * counts
    panels = {match.rate_policy(rate): baseline - rate * counts for rate in match.RATES}
    panels['observed'] = baseline - .375 * counts
    return panels, counts


def test_match_uses_only_calibration_and_token_weights():
    panels, counts = synthetic()
    panels['observed'][:, :, 0] += .125 * counts[0]
    panels['observed'][:, :, 1] -= .125 * counts[1]
    found = match.fit_match(panels, counts, 2)
    assert (found['left_rate'], found['right_rate'], found['right_weight']) == (.25, .5, .75)
    for i, panel in enumerate(panels.values()):
        panel[:, :, 2:] += 10 * i
    assert match.fit_match(panels, counts, 2) == found


def test_matched_contrasts_use_fixed_weights_on_test():
    panels, counts = synthetic()
    found = match.fit_match(panels, counts, 2)
    assert found['right_weight'] == .5
    panels['observed'][:, :, 2:] += .25 * counts[2:]
    delta = dict(match.differences(panels, found))
    observed = delta['observed', 'interpolated_ordinary']
    np.testing.assert_array_equal(observed[:, :, :2], 0.)
    np.testing.assert_array_equal(observed[:, :, 2:] - .25 * counts[2:], 0.)
    for policy, value in (('rate_0.25', .125), ('rate_0.5', .375)):
        np.testing.assert_array_equal(delta['observed', policy][:, :, 2:] - value * counts[2:], 0.)
    rows = list(match.contrast_rows(panels, counts, found, 2, 16))
    focus = [r for r in rows if (r['policy'], r['base_policy']) == ('observed', 'interpolated_ordinary')]
    assert len(focus) == 2 * len(match.mass.METRICS) * len(match.nr.BUCKETS)
    for row in focus:
        if row['split'] == 'calibration':
            assert row['calibration_delta'] == 0 and row['n'] == 4
        else:
            expected = next(match.nr.bootstrap(observed[:, :, 2:].transpose(0, 2, 1, 3),
                                               counts[2:], seed=match.nr.SEED, draws=16).__iter__())
            assert row['test_statistics'] == expected and row['n'] == 6
    unmatched = dict(found, matched=False)
    assert all('interpolated_ordinary' not in key for key, _ in match.differences(panels, unmatched))
