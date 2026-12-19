from copy import deepcopy

import numpy as np
import pytest
import torch

import qk_aggregate as agg
import qk_compute as cost
import qk_confirmation as confirmation
from test_qk_aggregate import warmed
from test_qk_core import batch


def test_cost_keeps_warm_rare_and_auxiliary_denominators_separate():
    data = cost.data
    seconds = np.full(data.STEPS, .25)
    rare = np.zeros(data.STEPS, dtype=int)
    rare[data.WARM:data.WARM + 36] = 12
    result = cost.costs(36, rare, seconds, 101, 211, 17, 19, 23, (24576, 300, 900, 2.))
    assert result['rare_examples_at_k'] == 36 * 12
    assert result['main_examples_at_k'] == 36 * 64
    assert result['examples_with_warm_at_k'] == (384 + 36) * 64
    assert result['aux_targets'] == 24576
    assert result['train_matmul_mac_at_k'] == 384 * 101 + 36 * 211 + 900
    assert result['train_matmul_mac_full'] == 384 * 101 + 512 * 211 + 900
    assert result['forward_mac_at_k'] == 64 * (384 * 19 + 36 * 23) + 300
    assert result['seconds_at_k'] == (384 + 36) / 4 + 2
    assert result['seconds_full'] == 896 / 4 + 2


def test_paired_ratio_of_means_and_conditioned_support():
    def row(world, value, hit, strict):
        return dict.fromkeys(cost.METRICS, value) | dict(world=world, stream=str(world), hit=hit, strict=strict)

    base = [row(3, 1, True, True), row(1, 3, True, False), row(2, 8, False, False)]
    arm = [row(3, 2, True, True), row(1, 3, False, False), row(2, 4, True, True)]
    rows = list(cost.paired_rows(dict(shared=base, kinit=arm)))
    ratios = {entry['subset']: entry for entry in rows if entry['metric'] == 'restricted_k'
              and entry['statistic'] == 'ratio_of_means'}
    assert ratios['all']['estimate'] == .75 and ratios['all']['n'] == 3
    assert ratios['both_hit']['estimate'] == ratios['both_strict']['estimate'] == 2
    assert ratios['both_hit']['n'] == ratios['both_strict']['n'] == 1
    draws = np.random.default_rng(121830).integers(3, size=(20_000, 3))
    samples = np.array([2, 3, 4])[draws].sum(1) / np.array([1, 3, 8])[draws].sum(1)
    np.testing.assert_array_equal([ratios['all']['lo'], ratios['all']['hi']], np.percentile(samples, [2.5, 97.5]))


def test_censored_final_mix_step_is_not_a_hit():
    row = dict(restricted_k=384, hit=False, first_k=None, confirm_k=None, confirm_tokens=None,
               tail_joint_worst_risk=.01, tail_joint_worst_accuracy=1., warm_ok=True,
               gate_mix=True, gate_post=True, tail_post_ok=True)
    assert not confirmation.confirmation(row)['strict']
    hit = dict(row, hit=True, first_k=360, confirm_k=384, confirm_tokens=384 * 64)
    assert confirmation.confirmation(hit)['strict']


def test_matrix_counter_excludes_pointwise_and_counts_backward():
    left = torch.ones((2, 3), requires_grad=True)
    right = torch.ones((3, 4), requires_grad=True)

    def step():
        loss = (left @ right).square().mean()
        return torch.autograd.grad(loss, (left, right))

    _, measured = cost.profile(step)
    assert measured['mac_by_operator'] == {'mm': 3 * 2 * 3 * 4}
    assert sum(row['calls'] for row in measured['shapes']) == 3


def test_cheap_bundle_checks_every_policy_and_requires_the_exact_arm_set():
    blends = ('qblend', 'kblend')
    arms = ('kanswer', 'qblend', 'qanswer', 'kblend')
    expected = {
        (7, 'qblend', 'channels'), (7, 'qblend', 'hard'),
        (7, 'kblend', 'channels'), (7, 'kblend', 'hard'),
        (7, 'qanswer', 'hard'), (7, 'qanswer', 'probability'),
        (7, 'kanswer', 'hard'), (7, 'kanswer', 'probability'),
    }
    assert cost.analysis_keys(arms, blends, (7, 9)) == expected | {
        (9, label, policy) for _, label, policy in expected
    }
    assert cost.analysis_keys(blends, blends, (7,)) == {key for key in expected if key[1] in blends}
    for invalid in ((*blends, 'qanswer'), (*arms, 'qblend'), (*arms, 'qscore')):
        with pytest.raises(AssertionError):
            cost.analysis_keys(invalid, blends, (7,))
    with pytest.raises(AssertionError):
        cost.analysis_keys((*cost.LIGHT_ARMS, 'qanswer', 'kanswer'), cost.LIGHT_ARMS, (7,))


@pytest.mark.parametrize('read', ['channels', 'probability'])
def test_guard_counts_match_for_all_mixed_and_no_admissions(read):
    model, state = agg.fork(warmed(), 19, parts='q')
    words, labels = batch()
    words, labels = words.repeat(64, 1)[:64], labels.repeat(64)[:64]
    words[:, 42] = 71
    words[::2, 42] = 72
    profiles = []
    for case, n in (('all', 64), ('mixed', 32), ('none', 0)):
        arm, adam = deepcopy(model), deepcopy(state)
        cost.force_prior(arm, words, case)
        result, measured = cost.profile(lambda: agg.step(arm, adam, words, labels, rates=agg.RATES,
                                                         read=read, parts='q', write='guard'))
        assert result['admitted'] == n
        assert result['qk_steps'].tolist() == [0, int(n > 0), int(n > 0), int(n > 0)]
        assert result['condition_steps'].item() == int(n > 0)
        assert result['value_steps'].item() == 1
        profiles.append(measured)
    cost.check_counts(profiles[0], profiles[1:])
    with pytest.raises(AssertionError):
        cost.check_counts(profiles[0], [{'mac_by_operator': {'mm': 0}}])
