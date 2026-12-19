from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import qk_certify as c


def test_recount_retention_and_unscheduled_common():
    import meeting_stability as stability

    report = stability.report
    rows = [dict(step=step, tokens=step * report.BATCH, panel=panel, e=e, n=report.EVAL_ROWS,
                 accuracy=1., risk=0., nll=report.ENTROPY)
            for step in report.OLD_STEPS
            for panel in (c.PANELS if step in report.BOUNDARIES else ('old_seen',)) for e in range(4)]
    step = next(step for step in range(report.WARM + 1, report.WARM + stability.LIMIT)
                if step not in report.OLD_STEPS)
    extra = dict(rows[0], step=step, tokens=step * report.BATCH, panel='old_seen', e=0, accuracy=0.)
    frame = pd.DataFrame([*rows, extra])
    saved, _ = stability.recount(pd.DataFrame(rows))
    actual, scheduled, unscheduled = c.curve_audit(frame, saved, stability)
    assert actual['strict'] and actual['terminal_review'] and actual['stable_first']
    assert actual['restricted_k'] == actual['terminal_review_k'] == report.MIX_GRID[2]
    assert actual['old_seen_tail_joint_mean_nll'] == pytest.approx(report.ENTROPY)
    assert len(scheduled) == len(rows) and unscheduled['step'].tolist() == [step]
    with pytest.raises(AssertionError):
        c.curve_audit(frame.iloc[1:], saved, stability)
    with pytest.raises(AssertionError):
        c.curve_audit(frame, dict(saved, terminal_review=False), stability)
    with pytest.raises(ValueError):
        c.curve_audit(pd.concat([frame, frame.iloc[[0]]]), saved, stability)
    review = dict(saved, tail_joint_risk=.02, tail_post_risk=.05, review_dr=.03)
    c.curve_audit(frame, review, stability)
    with pytest.raises(AssertionError, match='review_dr'):
        c.curve_audit(frame, dict(review, review_dr=-.03), stability)


@pytest.mark.parametrize('mode', sorted(c.CHANNEL_GUARDS | c.PROFILE_GUARDS))
def test_zero_admission_profile_schemas(mode):
    original = dict(mac=1100, mac_by_operator={'bmm': 900, 'mm': 200}, shapes=[],
                    before={}, after={}, loss=1., admitted=0, step=385,
                    forced_public=True, delta_vs_real_update_mac=100)
    measured = dict(original, forward={'mac': 400}, backward_mac=700)
    assert c.zero_admission_mac(mode, measured, 400, 1000, 1100) == 1100
    if mode in ('single', 'recent', 'zsingle'):
        assert c.zero_admission_mac(mode, original, 400, 1000, 1100) == 1100
    else:
        with pytest.raises(AssertionError):
            c.zero_admission_mac(mode, original, 400, 1000, 1100)
    for invalid in (dict(original, forward={'mac': 400}), dict(original, backward_mac=700),
                    dict(measured, backward_mac=699), dict(measured, admitted=1),
                    dict(measured, forced_public=False), dict(measured, delta_vs_real_update_mac=99),
                    dict(measured, mac_by_operator={'bmm': 1099})):
        with pytest.raises(AssertionError):
            c.zero_admission_mac(mode, invalid, 400, 1000, 1100)


def test_partial_admission_macs_close_against_forward_operators_and_first_update():
    partial = dict(admitted=32, forward={'mac': 400}, backward_mac=700, mac=1100,
                   mac_by_operator={'mm': 500, 'bmm': 600}, delta_vs_real_update_mac=100)
    assert c.partial_admission_mac(partial, 400, 1000, 64) == 1100
    for change in (dict(admitted=0), dict(admitted=64), dict(backward_mac=699),
                   dict(mac_by_operator={'mm': 1099}), dict(delta_vs_real_update_mac=99)):
        with pytest.raises(AssertionError):
            c.partial_admission_mac(dict(partial, **change), 400, 1000, 64)


@pytest.mark.parametrize(('mode', 'admitted', 'base'), [
    ('kclean', [64, 32, 0], [1000, 1200, 1100]),
    ('zsingle', [64, 32, 0], [1000, 1000, 1100]),
    ('knearfree', [64, 64, 64], [1000, 1000, 1000]),
    ('fourk', [64, 64, 64], [1000, 1000, 1000]),
])
def test_k_split_uses_measured_admission_branches(mode, admitted, base):
    report = SimpleNamespace(WARM=384, BATCH=64, REVIEW_GRID=(387,), MIX_GRID=(2,))
    writes = np.asarray(admitted) > 0
    steps = np.arange(385, 388)
    updates = pd.DataFrame(dict(step=steps, tokens=steps * 64, admitted=admitted,
                                probed=0, recoverable=0, extra_forward_mac=0,
                                gate_write=writes.astype(int), condition_steps=writes.cumsum(),
                                replay_seconds=1., event_ema_seconds=0., slow_ema_seconds=0.))
    profiles = c.Profiles()
    profiles.update = {(mode, 'all'): 1000, (mode, 'mixed'): 1200, (mode, 'none'): 1100,
                       (mode, 'active'): 1000}
    trace = c.cost_trace(updates, mode, 'tournament', profiles, report)
    assert trace['matrix'].tolist() == np.cumsum(base).tolist()
    assert trace['extra'].tolist() == [0, 0, 0]
    with pytest.raises(AssertionError):
        c.cost_trace(updates.assign(extra_forward_mac=[1, 0, 0]), mode, 'tournament', profiles, report)


@pytest.mark.parametrize('mode', ('postpost', 'priorpost', 'postexpect', 'priorexpect', 'kprotect', 'gprotect'))
def test_q76_reads_measured_branches_and_checks_each_clock(mode):
    from io import BytesIO

    report = SimpleNamespace(WARM=384, BATCH=64, REVIEW_GRID=(388,), MIX_GRID=(3,))
    steps = np.arange(385, 389)
    writes = np.array([1, 1, int(mode == 'kprotect'), 0])
    private_steps = [1, 2, 2 + int(mode == 'gprotect'), 3 + int(mode == 'gprotect')]
    fields = dict(step=steps, tokens=steps * 64, admitted=[64, 32, 0, 0 if mode == 'gprotect' else 32],
                  probed=np.zeros(4), recoverable=np.zeros(4), extra_forward_mac=np.zeros(4),
                  gate_write=writes, condition_steps=writes.cumsum(), value_steps=[1, 2, 3, 3],
                  lr_q=np.tile([.08, .08, 0., .08], (4, 1)), lr_c=[.03, .03, .03, 0.], lr_v=[.004, .004, .004, 0.],
                  qk_steps=[[0, k, 0, k] for k in private_steps], replay_seconds=np.ones(4),
                  event_ema_seconds=np.zeros(4), slow_ema_seconds=np.zeros(4))
    raw = BytesIO()
    np.savez(raw, **fields)
    inputs = SimpleNamespace(member=lambda tag, parent, name: raw.getvalue())
    updates = c.load_updates(inputs, 'run', {}, 'w1/arm', 'tournament', mode)
    profiles = c.Profiles()
    profiles.update = {(mode, 'all'): 1000, (mode, 'mixed'): 1200, (mode, 'none'): 1100}
    trace = c.cost_trace(updates, mode, 'tournament', profiles, report)
    assert trace['matrix'].tolist() == [1000, 2200, 3300, 4400 if mode == 'gprotect' else 4500]
    assert trace['writes'].tolist() == writes.cumsum().tolist()
    wrong_writes = writes.copy()
    wrong_writes[2] ^= 1
    with pytest.raises(AssertionError):
        c.cost_trace(updates.assign(gate_write=wrong_writes, condition_steps=wrong_writes.cumsum()),
                     mode, 'tournament', profiles, report)
    wrong_qk = updates['qk_steps'].tolist()
    wrong_qk[2] = [0, 2 if mode == 'gprotect' else 3, 0, private_steps[2]]
    with pytest.raises(AssertionError):
        c.cost_trace(updates.assign(qk_steps=wrong_qk), mode, 'tournament', profiles, report)
    with pytest.raises(AssertionError):
        c.cost_trace(updates.assign(value_steps=[1, 2, 2, 2]), mode, 'tournament', profiles, report)


def test_recent_adds_only_measured_paid_read_macs():
    report = SimpleNamespace(WARM=384, BATCH=64, REVIEW_GRID=(482,), MIX_GRID=(97,))
    steps = np.arange(385, 483)
    updates = pd.DataFrame(dict(step=steps, tokens=steps * 64, admitted=64, probed=0, recoverable=0,
                                extra_forward_mac=0, gate_write=1, condition_steps=np.arange(1, 99),
                                replay_seconds=1., event_ema_seconds=0., slow_ema_seconds=0.))
    updates.loc[96, ['probed', 'recoverable', 'extra_forward_mac']] = [2, 1, 66]
    profiles = c.Profiles()
    profiles.update['recent', 'active'] = 1000
    profiles.probe['recent'] = 33
    trace = c.cost_trace(updates, 'recent', 'tournament', profiles, report)
    assert trace['matrix'].iloc[-3:].tolist() == [96_000, 97_066, 98_066]
    assert trace['extra'].iloc[-1] == 66
    assert trace['probes'].iloc[-1] == 2 and trace['credits'].iloc[-1] == 1
    updates.loc[96, 'extra_forward_mac'] = 33
    with pytest.raises(AssertionError):
        c.cost_trace(updates, 'recent', 'tournament', profiles, report)


def test_matrix_cost_and_contiguous_trace():
    report = SimpleNamespace(WARM=384, BATCH=64, REVIEW_GRID=(387,), MIX_GRID=(2,))
    updates = pd.DataFrame(dict(step=[385, 386, 387], tokens=np.arange(385, 388) * 64,
                                admitted=[64, 32, 0], probed=[0, 0, 0], recoverable=[0, 0, 0],
                                extra_forward_mac=[0, 0, 0], gate_write=[1, 1, 0], condition_steps=[1, 2, 2],
                                value_steps=[1, 2, 3], replay_seconds=[1., 2., 3.],
                                event_ema_seconds=[.25, .5, 0.], slow_ema_seconds=[.5, .5, 0.]))
    profiles = c.Profiles()
    profiles.update.update({('kguard', 'all'): 1000, ('kguard', 'mixed'): 1200, ('kguard', 'none'): 1100})
    profiles.selected['kguard'] = 2
    profiles.forward['kguard'] = 256
    profiles.warm['update'] = 500
    trace = c.cost_trace(updates, 'kguard', 'tournament', profiles, report)
    assert trace['matrix'].tolist() == [1000, 2200, 3300]
    assert trace['writes'].tolist() == [1, 2, 2]
    saved = dict(mode='kguard', policy='event', forward_mac_per_example=2, train_forward_mac_per_example=4,
                 aux_train_matmul_mac=20, warm_seconds=10., prior_seconds=2., restricted_k=1, terminal_review_k=2,
                 warm_forward_mac=100, aux_forward_mac=5, aux_targets=9)
    for suffix, stop in (('at_k', 1), ('at_terminal_review_k', 2), ('mix', 2), ('full', 3)):
        elapsed = sum(updates['replay_seconds'].iloc[:stop])
        ema = .5 + sum(updates['event_ema_seconds'].iloc[:stop])
        examples = (384 + stop) * 64
        clocks = dict(seconds=12. + elapsed + ema, update_seconds=elapsed, ema_seconds=ema,
                      observed_examples=examples, total_supervision_events=examples + 9,
                      forward_mac=105 + stop * 256, probes=0, credits=0, probe_forward_mac=0,
                      gate_writes=min(stop, 2), ema_updates=min(stop, 2))
        saved.update({f'{key}_{suffix}': value for key, value in clocks.items()})
    budget = c.costs(saved, updates, trace, dict(ema_init_seconds={'event': .5}), profiles, report, 'tournament')
    assert budget['train_matmul_mac_at_terminal_review_k'] == 384 * 500 + 20 + 2200
    assert budget['train_matmul_mac_full'] == 384 * 500 + 20 + 3300
    assert budget['seconds_at_terminal_review_k'] == 16.25
    assert budget['total_supervision_events_at_k'] == 385 * 64 + 9
    with pytest.raises(AssertionError):
        c.costs(dict(saved, seconds_full=1.), updates, trace, dict(ema_init_seconds={'event': .5}),
                profiles, report, 'tournament')
    with pytest.raises(AssertionError):
        c.cost_trace(updates.iloc[[0, 2, 1]], 'kguard', 'tournament', profiles, report)
    with pytest.raises(AssertionError):
        c.cost_trace(updates.assign(extra_forward_mac=[0, 1, 0]), 'kguard', 'tournament', profiles, report)


def test_paired_bootstrap_and_terminal_decomposition():
    samples = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [0, 1, 2, 3]])
    values = np.array([-4., -2., 0., 2.])
    weights = c.resample_counts(samples)
    np.testing.assert_array_equal(weights, [np.bincount(draw, minlength=len(values)) for draw in samples])
    np.testing.assert_allclose((weights @ values) / len(values), values[samples].mean(axis=1))
    actual = c.estimate(values, weights)
    assert actual['estimate'] == -1. and actual['valid_draws'] == 4
    for name, level in c.LEVELS:
        low, high = np.percentile([-4., -2., 0., -1.], [50 * (1 - level), 50 * (1 + level)])
        assert actual[f'lower_{name}'] == low and actual[f'upper_{name}'] == high
    a = pd.DataFrame(dict(terminal_review=[True, True, False, False], terminal_review_k=[48, 60, 384, 384]))
    b = pd.DataFrame(dict(terminal_review=[True, False, True, False], terminal_review_k=[36, 384, 84, 384]))
    result = c.terminal_subset(a, b, weights)
    assert result['estimate'] == 12. and result['n'] == 1 and result['valid_draws'] == 2
    assert [result[f'{key}_n'] for key in ('both', 'a_only', 'b_only', 'neither')] == [1, 1, 1, 1]
    assert [result[f'{key}_delta_sum'] for key in ('both', 'a_only', 'b_only', 'neither')] == [12, -324, 300, 0]
    assert sum(result[f'{key}_delta_sum'] for key in ('both', 'a_only', 'b_only', 'neither')) == -12
    assert c.mcnemar(0, 0) == c.mcnemar(2, 3) == 1.
    assert c.mcnemar(4, 0) == c.mcnemar(0, 4) == .125


def test_optional_review_deltas_use_the_effective_paired_seed():
    a, b = 'new/live', 'old/live'
    worlds = [3, 1, 4, 2]
    spec = dict(worlds=worlds, arms=[a, b], pairs=[[a, b]])
    required = [f'{metric}_{cut}' for metric in ('observed_examples', 'total_supervision_events',
                'train_matmul_mac', 'forward_mac', 'seconds', 'update_seconds')
                for cut in ('at_k', 'at_terminal_review_k', 'full')]
    rows = []
    for arm in (a, b):
        for i, world in enumerate(worlds):
            rows.append(dict(arm=arm, world=world, **dict.fromkeys(c.IDENTITY, 'shared'),
                             **dict.fromkeys(c.BINARY, True), **dict.fromkeys(required, 1.),
                             restricted_k=36, terminal_mix_k=36, terminal_review_k=36, selected_mac_per_query=1,
                             **{name: 2. + i ** 2 if arm == a else 2. for name in c.OPTIONAL_REVIEW_METRICS}))
    frame = pd.DataFrame(rows)
    default = c.paired_table(frame, spec, draws=64)
    explicit_default = c.paired_table(frame, dict(spec, bootstrap_seed=c.SEED), draws=64)
    pd.testing.assert_frame_equal(default, explicit_default)
    custom = dict(spec, bootstrap_seed=121876)
    c.validate_spec(custom)
    observed = c.paired_table(frame, custom, draws=64)
    pd.testing.assert_frame_equal(observed, c.paired_table(frame.iloc[::-1], custom, draws=64))
    assert observed['seed'].eq(121876).all() and default['seed'].eq(c.SEED).all()
    samples = np.random.default_rng(121876).integers(4, size=(64, 4))
    values = np.arange(4, dtype=float) ** 2
    expected = c.intervals(values[samples].mean(axis=1))
    review = observed.loc[observed['metric'].isin(c.OPTIONAL_REVIEW_METRICS)]
    assert review['metric'].tolist() == list(c.OPTIONAL_REVIEW_METRICS)
    assert review['statistic'].eq('delta').all() and review['estimate'].eq(values.mean()).all()
    for key, value in expected.items():
        assert review[key].eq(value).all()
    incomplete = frame.drop(columns=['tail_joint_risk']).copy()
    incomplete.loc[0, 'tail_post_risk'] = np.inf
    incomplete.loc[4, 'review_dr'] = np.nan
    filtered = c.paired_table(incomplete, custom, draws=64)
    assert set(filtered['metric']) & set(c.OPTIONAL_REVIEW_METRICS) == set(c.OPTIONAL_REVIEW_METRICS[:3])
    c.validate_spec(dict(spec, bootstrap_seed=0))
    for seed in (-1, True, 1., '1', None):
        with pytest.raises(AssertionError):
            c.validate_spec(dict(spec, bootstrap_seed=seed))


def test_provenance_reads_source_outside_execution_root(tmp_path):
    root = tmp_path / 'execution'
    root.mkdir()
    source = tmp_path / 'qk_certify.py'
    raw = b'# report source\n'
    source.write_bytes(raw)
    inputs = c.AuditInputs(root)
    assert inputs.read(source, 'source') == raw
    assert inputs.hashes == [dict(kind='source', file=source.as_posix(), sha256=sha256(raw).hexdigest())]


def test_alignment_and_sealed_members(tmp_path):
    c.cohort([3, 2, 1], [1, 2, 3])
    for bad in ([1, 2], [1, 2, 4], [1, 2, 2, 3]):
        with pytest.raises(AssertionError):
            c.cohort(bad, [1, 2, 3])
    a, b = 'a/slow', 'b/slow'
    rows = [dict(arm=arm, world=world, **dict.fromkeys(c.IDENTITY, 'shared'))
            for arm in (a, b) for world in (1, 2)]
    frame = pd.DataFrame(rows)
    frame.loc[3, 'stream_sha256'] = 'different'
    with pytest.raises(AssertionError):
        c.paired_table(frame, dict(worlds=[1, 2], pairs=[[a, b]]), draws=4)
    path = tmp_path / 'analysis' / 'held'
    path.mkdir(parents=True)
    raw = b'world\n1\n'
    (path / 'runs.csv').write_bytes(raw)
    parent = dict(files={'runs.csv': sha256(raw).hexdigest()})
    inputs = c.AuditInputs(tmp_path)
    assert inputs.member('held', parent, 'runs.csv') == raw
    assert inputs.hashes[-1]['file'] == 'analysis/held/runs.csv'
    (path / 'runs.csv').write_bytes(b'world\n2\n')
    with pytest.raises(AssertionError, match='SHA-256 mismatch'):
        inputs.member('held', parent, 'runs.csv')
