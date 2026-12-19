from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

import qk_confirmation as c1
import qk_second as second


def test_actual_recipe_digest_order_and_rates():
    raw = second.RECIPE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == second.RECIPE_SHA
    recipe = json.loads(raw)
    second.check_config(recipe, json.loads(json.dumps(recipe, sort_keys=True)))
    arms = {arm['label']: arm for arm in recipe['arms']}
    for a, b, rate in (('safe', 'afree', .03), ('bsafe', 'bfree', .04), ('q95', 'route', .05)):
        assert arms[a]['q'] == arms[b]['q'] == [0., rate, rate, rate]
        assert arms[a]['spec']['write'] == dict(cut=.95, scope='qk', prior_power=1)
        assert 'write' not in arms[b]['spec']
    changed = deepcopy(recipe)
    changed['arms'][0]['q'] += .001
    with pytest.raises(AssertionError):
        second.check_config(recipe, changed)


def endpoint(k, hit=True, strict=True, **extra):
    row = dict(restricted_k=k, hit=hit, confirm_k=k if hit else None,
               first_k=k - 24 if hit else None, confirm_tokens=c1.BATCH * k if hit else None,
               tail_joint_worst_risk=.08, tail_joint_worst_accuracy=.98,
               warm_ok=True, gate_mix=True, gate_post=strict, tail_post_ok=True)
    row.update(extra)
    return dict(row, **c1.confirmation(row))


def test_confirmation_denominator_and_cpu_prior_costs():
    hit, missed = endpoint(384), endpoint(384, hit=False)
    assert hit['strict'] and not missed['strict']
    assert hit['answer_count_at_k'] == missed['answer_count_at_k'] == 64 * (384 + 384)
    row = dict(endpoint(36), label='safe', mode='gain', params=500, stored_params=600, forward_mac=100)
    budget = dict(effective_parameters=500, stored_parameters=600, forward_mac_per_example=100,
                  train_forward_mac_per_example=900, auxiliary_targets=24576, auxiliary_forward_mac=11)
    prior = dict(auxiliary_targets=24576, auxiliary_forward_mac=11, step_seconds=2.)
    cost = c1.costs(row, budget, prior, np.full(c1.END, .25))
    assert cost['timing_device'] == 'cpu'
    assert cost['step_seconds_at_k'] == (384 + 36) * .25 + 2
    assert cost['step_seconds_full'] == 896 * .25 + 2
    assert cost['forward_mac_at_k'] == 64 * (384 * c1.WARM_MAC + 36 * 900) + 11
    assert row['tail_count_at_k'] == 12 * 36


def test_fixed_draws_and_paired_subset_denominators():
    draws = second.bootstrap(3)
    np.testing.assert_array_equal(draws, np.random.default_rng(12171215).integers(0, 3, size=(20000, 3)))

    def row(world, label, k, hit, strict=True):
        metrics = dict.fromkeys(second.DIFFERENCES, 0.)
        metrics.update(endpoint(k, hit, strict))
        metrics['miss'] = not hit
        return dict(**metrics, world=world, label=label, stream=str(world))

    treated = [row(1, 'safe', 36, True), row(2, 'safe', 72, True, False), row(3, 'safe', 384, False)]
    base = [row(1, 'shared', 72, True), row(2, 'shared', 108, True), row(3, 'shared', 384, False)]
    pairs = list(second.pair_rows(treated, base, draws, {3: draws}))
    ratios = {r['subset']: r for r in pairs if r['statistic'] == 'ratio_of_means'}
    assert ratios['all']['n'] == 3
    assert ratios['all']['estimate'] == (3 * 384 + 36 + 72 + 384) / (3 * 384 + 72 + 108 + 384)
    assert ratios['both_hit']['n'] == 2 and ratios['both_strict']['n'] == 1
    assert ratios['both_strict']['estimate'] == (384 + 36) / (384 + 72)
    k, = (r for r in pairs if r['metric'] == 'restricted_k')
    samples = np.array([-36., -36., 0.])[draws].mean(1)
    assert k['estimate'] == -24 and k['n'] == 3
    np.testing.assert_allclose([k['lo'], k['hi']], np.percentile(samples, [2.5, 97.5]))
    empty = list(second.pair_rows(treated[2:], base[2:], second.bootstrap(1), {1: second.bootstrap(1)}))
    assert all(r['n'] == 0 and r['estimate'] is r['lo'] is r['hi'] is None
               for r in empty if r['subset'] in ('both_hit', 'both_strict'))
    with pytest.raises(AssertionError):
        list(second.pair_rows(treated, base[::-1], draws, {3: draws}))


def test_primary_decision_checks_all_worlds_and_strict_boundaries():
    def rows(n):
        return [dict(world=world, warm_ok=True, warm_sha=str(world), e0_warm_risk=.03,
                     e0_warm_accuracy=.99, strict=i < n, hit=i < n) for i, world in enumerate(second.WORLDS)]

    safe, shared = rows(32), rows(32)
    diff = dict(n=40, estimate=-8., lo=-12., hi=-1.)
    decided = second.decide(safe, shared, diff)
    assert decided['accepted'] and decided['safe_miss_n'] == 8
    assert not second.decide(safe, shared, dict(diff, hi=0.))['accepted']
    assert not second.decide(rows(31), shared, diff)['accepted']
    assert not second.decide(safe, rows(33), diff)['accepted']
    safe[0]['warm_ok'] = False
    assert not second.decide(safe, shared, diff)['checks']['all_safe_warm_ok']
    safe[0]['warm_ok'] = True
    shared[0]['warm_ok'] = False
    assert not second.decide(safe, shared, diff)['checks']['all_shared_warm_ok']
    shared[0]['warm_ok'] = True
    safe[-1]['warm_sha'] = 'changed'
    assert not second.decide(safe, shared, diff)['checks']['all_starts_pass']
    with pytest.raises(AssertionError):
        second.decide(safe[:-1], shared[:-1], dict(diff, n=39))
