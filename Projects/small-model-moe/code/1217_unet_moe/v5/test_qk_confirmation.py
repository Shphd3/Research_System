import numpy as np
import pytest

import qk_confirmation as c


def final_mix_row(hit=True):
    return dict(hit=hit, warm_ok=True, gate_mix=True, gate_post=True, tail_post_ok=True,
                tail_joint_worst_risk=.10, tail_joint_worst_accuracy=.95, restricted_k=384,
                first_k=360 if hit else None, confirm_k=384 if hit else None,
                confirm_tokens=384 * 64 if hit else None)


def test_observed_last_step_and_censored_last_step_share_counts_only():
    observed = c.confirmation(final_mix_row())
    failed = c.confirmation(final_mix_row(False))
    assert observed['joint'] and failed['joint']
    assert observed['strict'] and not failed['strict']
    assert observed['answer_count_at_k'] == failed['answer_count_at_k'] == 64 * 768
    assert observed['tail_count_at_k'] == failed['tail_count_at_k'] == 12 * 384
    with pytest.raises(AssertionError):
        c.confirmation(dict(final_mix_row(False), confirm_k=384))


@pytest.mark.parametrize('override', [dict(gate_mix=False), dict(gate_post=False), dict(tail_post_ok=False),
                                      dict(warm_ok=False), dict(tail_joint_worst_risk=.100001),
                                      dict(tail_joint_worst_accuracy=.949999)])
def test_strict_excludes_each_failed_component(override):
    assert not c.confirmation(dict(final_mix_row(), **override))['strict']


def pair_fixture(label, world, k, hit, strict):
    row = dict.fromkeys(c.DIFFERENCES, 0.)
    row.update(label=label, world=world, stream=f'stream{world}', restricted_k=k, hit=hit, strict=strict,
               answer_count_at_k=64 * (384 + k), timing_device='cpu')
    return row


def test_bootstrap_pairs_by_world_and_restricts_ratio_subsets():
    treated = [pair_fixture('route', 2, 96, True, False), pair_fixture('route', 1, 48, True, True),
               pair_fixture('route', 3, 384, False, False)]
    base = [pair_fixture('shared', 3, 384, False, False), pair_fixture('shared', 1, 60, True, False),
            pair_fixture('shared', 2, 120, True, True)]
    draws = c.bootstrap_indices(3)
    rows = {(r['metric'], r['subset']): r for r in c.pair_rows(treated, base, draws)}
    k = rows['restricted_k', 'all']
    assert k['estimate'] == -12 and k['wins'] == 2 and k['losses'] == 0 and k['ties'] == 1
    np.testing.assert_array_equal([k['lo'], k['hi']], np.percentile(np.array([-12, -24, 0])[draws].mean(1), [2.5, 97.5]))
    subset = rows['answer_count_at_k', 'both_hit']
    t, b = np.array([432, 480]), np.array([444, 504])
    sample = c.bootstrap_indices(2)
    assert subset['estimate'] == t.mean() / b.mean() and subset['n'] == 2
    np.testing.assert_array_equal([subset['lo'], subset['hi']], np.percentile(t[sample].mean(1) / b[sample].mean(1), [2.5, 97.5]))
    empty = rows['answer_count_at_k', 'both_strict']
    assert empty['n'] == 0 and empty['estimate'] is empty['lo'] is empty['hi'] is None
    base[0]['stream'] = 'unpaired'
    with pytest.raises(AssertionError):
        list(c.pair_rows(treated, base, draws))


def test_start_and_fresh_decision_thresholds():
    shared = dict(warm_sha='same', e0_warm_risk=0., e0_warm_accuracy=.98)
    assert c.paired_start(dict(shared, e0_warm_risk=.0001), shared)['start_pass']
    for changes in (dict(warm_sha='other'), dict(e0_warm_risk=.00010001), dict(e0_warm_accuracy=.98001)):
        assert not c.paired_start(dict(shared, **changes), shared)['start_pass']
    route = [dict(strict=i < 24, start_pass=True) for i in range(30)]
    base = [dict(strict=i < 24) for i in range(30)]
    effect = dict(estimate=-24, lo=-36, hi=-12, n=30)
    assert c.decide('fresh', route, base, effect)['accepted']
    assert not c.decide('first', route, base, effect)['accepted']
    assert not c.decide('fresh', route, base, dict(effect, hi=0))['accepted']
    route[0]['start_pass'] = False
    assert not c.decide('fresh', route, base, effect)['accepted']
    route[0]['start_pass'] = True
    base[-1]['strict'] = True
    assert not c.decide('fresh', route, base, effect)['accepted']
    base[-1]['strict'] = base[0]['strict'] = route[0]['strict'] = False
    assert not c.decide('fresh', route, base, effect)['accepted']


def test_exact_index_and_logical_prior_cost():
    row = dict(world=1, label='route', mode='gain', params=3500, stored_params=4000, forward_mac=1200, restricted_k=36)
    assert c.exact_index([row], [1], ['route']) == {(1, 'route'): row}
    for rows, worlds in (([row, row], [1]), ([row], [1, 2])):
        with pytest.raises(AssertionError):
            c.exact_index(rows, worlds, ['route'])
    budget = dict(effective_parameters=3500, stored_parameters=4000, forward_mac_per_example=1200,
                  train_forward_mac_per_example=4600, auxiliary_forward_mac=250, auxiliary_targets=100)
    prior = dict(auxiliary_forward_mac=250, auxiliary_targets=100, step_seconds=.5)
    cost = c.costs(row, budget, prior, np.ones(896))
    assert cost['nominal_active'] == 3500 - 3 * 56 and cost['nominal_infer_mac'] == 1200
    assert cost['step_seconds_at_k'] == 384 + 36 + .5 and cost['step_seconds_full'] == 896.5
    assert cost['forward_mac_at_k'] == 64 * (384 * 5312 + 36 * 4600) + 250
    assert cost['forward_mac_full'] == 64 * (384 * 5312 + 512 * 4600) + 250
