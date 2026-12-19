import numpy as np
import pytest

import qk_feedback_cost as cost
from test_qk_core import batch


def test_snapshot_basenames_are_unique_with_implicit_copy_helper():
    from pathlib import Path

    import universal as u
    import util

    modules = (cost.c.sc, *cost.source_modules(u, util))
    names = [Path(module.__file__).resolve().name for module in modules]
    assert len(names) == len(set(names)), names


def trace_fixture():
    return [dict(step=cost.data.WARM + i, seconds=.25, loss=1., probed=0, recoverable=0, extra_forward_mac=0)
            for i in range(1, cost.MAIN + 1)]


def test_cost_charges_confirming_update_and_keeps_probe_and_credit_denominators():
    trace = trace_fixture()
    trace[96].update(probed=3, recoverable=2, extra_forward_mac=21)
    trace[97].update(probed=5, recoverable=1, extra_forward_mac=35)
    main_seconds, *ledger = cost.probe_ledger(trace, 'rescue', 7)
    data = cost.data
    seconds = np.r_[np.full(data.WARM, .5), main_seconds]
    rare = np.r_[np.zeros(data.WARM, dtype=int), np.full(data.MIX, 12), np.zeros(data.REVIEW, dtype=int)]
    prior = (100, 11, 22, .125)
    warm = dict(mac=30, forward_mac_per_example=2)
    main = dict(first=dict(mac=60))
    result = cost.charged_costs(97, rare, seconds, warm, main, 4, 3, prior, ledger, 2304)
    assert result['probes_at_k'] == 3 and result['feedback_credits_at_k'] == 2
    assert result['probes_full'] == 8 and result['feedback_credits_full'] == 3
    assert result['rare_examples_at_k'] == 97 * 12
    assert result['total_supervision_events_at_k'] == (data.WARM + 97) * data.BATCH + 102
    assert result['total_supervision_events_full'] == data.STEPS * data.BATCH + 103
    assert result['forward_mac_at_k'] == data.BATCH * (2 * data.WARM + 97 * 3) + 11 + 21
    assert result['forward_mac_full'] == data.BATCH * (2 * data.WARM + cost.MAIN * 3) + 11 + 56
    assert result['train_matmul_mac_at_k'] == 30 * data.WARM + 97 * 60 + 22 + 21
    assert result['train_matmul_mac_full'] == 30 * data.WARM + cost.MAIN * 60 + 22 + 56
    assert result['mix_train_matmul_mac'] == data.MIX * 60 + 56
    assert result['main_train_matmul_mac'] == cost.MAIN * 60 + 56
    assert result['seconds_at_k'] == data.WARM * .5 + 97 * .25 + .125
    assert result['seconds_full'] == data.WARM * .5 + cost.MAIN * .25 + .125
    assert result['feedback_counter_bytes'] == 2304


@pytest.mark.parametrize(('position', 'changes', 'message'), [
    (0, dict(seconds=float('nan')), 'Invalid update seconds'),
    (0, dict(seconds=-.1), 'Invalid update seconds'),
    (96, dict(probed=1, recoverable=2, extra_forward_mac=7), 'Invalid probe counts'),
    (96, dict(probed=1, recoverable=1, extra_forward_mac=0), 'Probe MAC ledger'),
    (384, dict(probed=1, recoverable=1, extra_forward_mac=7), 'scheduled mix window'),
])
def test_rejects_bad_clock_and_probe_traces(position, changes, message):
    trace = trace_fixture()
    trace[position].update(changes)
    with pytest.raises(AssertionError, match=message):
        cost.probe_ledger(trace, 'rescue', 7)


def test_forced_feedback_profiles_the_real_probe_path():
    agg = cost.agg
    warmed = agg.latent.core.Head(cond_width=32)
    model, state = agg.fork(warmed, 19, parts='k')
    x, y = batch()
    repeat = (cost.data.BATCH + len(x) - 1) // len(x)
    x, y = x.repeat(repeat, 1)[:cost.data.BATCH], y.repeat(repeat)[:cost.data.BATCH]
    before = cost.qr.weights_hash(model)
    base_model, base_state = agg.fork(warmed, 19, parts='k')
    _, base = cost.c.profile(lambda: agg.step(base_model, base_state, x, y, rates=agg.RATES,
                                               read='channels', parts='k', write='guard'))
    actual = cost.profile_probes(model, state, x, agg.RATES, base['mac'])
    unit = cost.ar.forward_mac(model, 'probability', diagnostic=False)
    assert actual['probe_mac_per_example'] == unit
    assert [case['probed'] for case in actual['cases']] == [0, 1, 12, 64]
    assert [case['extra_mac'] for case in actual['cases']] == [0, unit, 12 * unit, 64 * unit]
    assert cost.qr.weights_hash(model) == before
    assert not state.qk_steps.any() and not state.condition_steps and not state.value_steps


def summary_fixture(arm, policy, run, mode, missed):
    data = cost.data
    rare = np.zeros(data.STEPS, dtype=int)
    rare[data.WARM:data.WARM + data.MIX] = 12
    seconds = np.ones(data.STEPS)
    zeros = np.zeros(cost.MAIN, dtype=int)
    budgets = {k: cost.charged_costs(k, rare, seconds, dict(mac=30, forward_mac_per_example=2),
                                    dict(first=dict(mac=60)), 4, 3, (0, 0, 0, 0.), (zeros,) * 3, 0)
               for k in (312, data.MIX)}
    return [dict(world=world, arm=arm, policy=policy, run=run, feedback=mode,
                 stream='stream', data_sha256='data', warm_sha256='warm', prior_sha256=None, fork_sha256=None,
                 trainable_params=1, logical_params=2, stored_params=3, nominal_active_params=2,
                 confirm_k=None if world == missed else 312, restricted_k=data.MIX if world == missed else 312,
                 hit=world != missed, strict=False, warm_ok=True,
                 **budgets[data.MIX if world == missed else 312]) for world in cost.WORLDS]


def test_means_include_first_and_last_misses_with_one_schema(tmp_path):
    first = summary_fixture('shared', 'native', 'q58a', 'none', cost.WORLDS[0])
    last = summary_fixture('kblend', 'hard', 'q58rescue', 'rescue', cost.WORLDS[-1])
    means = list(cost.summarize([*first, *last]))
    metadata = {'world', 'arm', 'policy', 'run', 'feedback', 'stream', 'data_sha256', 'warm_sha256',
                'prior_sha256', 'fork_sha256', 'confirm_k', 'hit', 'strict', 'warm_ok'}
    metrics = first[0].keys() - metadata
    expected = {'arm', 'policy', 'run', 'feedback', 'n', 'hit_n', 'strict_n', 'warm_ok_n'}
    expected |= {f'{name}_mean' for name in metrics}
    restricted_mean = (159 * 312 + cost.data.MIX) / 160
    for row in means:
        assert row.keys() == expected
        assert row['n'] == row['warm_ok_n'] == 160 and row['hit_n'] == 159
        assert row['strict_n'] == 0
        assert row['restricted_k_mean'] == restricted_mean
        assert row['seconds_at_k_mean'] == cost.data.WARM + restricted_mean
    assert first[0]['confirm_k'] is None and last[-1]['confirm_k'] is None
    cost.report.write_csv(tmp_path / 'runs.csv', [*first, *last])
    cost.report.write_csv(tmp_path / 'means.csv', means)
    assert 'confirm_k' in cost.side.csv_rows(tmp_path / 'runs.csv')[0]
    assert all(row.keys() == expected for row in cost.side.csv_rows(tmp_path / 'means.csv'))


@pytest.mark.parametrize(('changes', 'message'), [
    (dict(hit=True), 'Confirmation disagrees with hit'),
    (dict(confirm_k=312), 'Confirmation disagrees with hit'),
    (dict(restricted_k=312), 'Invalid restricted_k'),
    (dict(hit=True, confirm_k=312), 'Invalid restricted_k'),
])
def test_means_reject_inconsistent_confirmation(changes, message):
    rows = summary_fixture('shared', 'native', 'q58a', 'none', cost.WORLDS[-1])
    rows[-1].update(changes)
    with pytest.raises(AssertionError, match=message):
        list(cost.summarize(rows))
