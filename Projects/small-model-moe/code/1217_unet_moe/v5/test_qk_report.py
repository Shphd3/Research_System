import numpy as np
import pytest

from qk_report import (BOUNDARIES, END, ENTROPY, EVAL_ROWS, JOINT, OLD_STEPS, PANELS,
                       WARM, detail_rows, recount, run_metrics, summarize, thresholds)


def gates():
    return {(step, 'old_seen', e): dict(accuracy=1. if e == 0 else 0., risk=.04 if e == 0 else .2)
            for step in OLD_STEPS for e in range(4)}


def pass_tail(points, *offsets):
    for k in offsets:
        for e in (1, 2, 3):
            points[WARM + k, 'old_seen', e] = dict(accuracy=.95, risk=.10)


def test_three_adjacent_points_and_all_three_functions_are_required():
    points = gates()
    pass_tail(points, 12, 24, 36, 48, 60, 72)
    points[WARM + 36, 'old_seen', 3]['risk'] = .1001
    row = thresholds(points)
    assert row['hit'] and row['first_k'] == 48 and row['confirm_k'] == 72
    assert row['confirm_tokens'] == 72 * 64 and row['tail_only_confirm_k'] == 72


def test_early_diagnostic_dip_is_ignored_but_grid_dip_blocks_later_crossing():
    points = gates()
    pass_tail(points, 12, 24, 36)
    points[WARM + 4, 'old_seen', 0]['accuracy'] = 0.
    assert thresholds(points)['confirm_k'] == 36
    points[WARM + 24, 'old_seen', 0]['risk'] = .0601
    row = thresholds(points)
    assert not row['hit'] and not row['gate_mix'] and row['gate_post']
    assert row['first_k'] is None and row['confirm_k'] is None and row['confirm_tokens'] is None
    assert row['tail_only_confirm_k'] == 36 and row['restricted_k'] == 384


def test_a_dip_after_confirmation_leaves_the_historical_hit_and_fails_full_protection():
    points = gates()
    pass_tail(points, 12, 24, 36, END - WARM)
    points[WARM + 48, 'old_seen', 0]['accuracy'] = .979
    points[JOINT + 4, 'old_seen', 0]['accuracy'] = .979
    row = thresholds(points)
    assert row['hit'] and row['confirm_k'] == 36
    assert not row['gate_mix'] and not row['gate_post'] and row['tail_post_ok']


def test_warm_must_qualify_even_when_later_regular_points_recover():
    points = gates()
    points[WARM, 'old_seen', 0]['risk'] = .081
    pass_tail(points, 12, 24, 36)
    row = thresholds(points)
    assert not row['warm_ok'] and not row['hit'] and row['tail_only_confirm_k'] == 36


@pytest.fixture
def saved():
    snapshots = dict(panels=np.array(PANELS), functions=np.arange(4))
    metrics = {}
    for panel in PANELS:
        steps = OLD_STEPS if panel == 'old_seen' else BOUNDARIES
        shape = (len(steps), 4, EVAL_ROWS)
        pred = np.zeros(shape, dtype=np.uint8)
        pred[steps.index(JOINT), 1, :5] = 1
        pred[steps.index(END), 1, 5:12] = 1
        attn = np.zeros(shape, dtype=np.uint8)
        attn[:, :, :2] = 1
        mass = np.full(shape, .75)
        mass[:, :, :2] = .125
        nll = np.full(shape, ENTROPY + .04)
        nll[steps.index(END), 1:] += .02
        snapshots[panel + '_steps'] = np.array(steps)
        snapshots[panel + '_y'] = np.zeros(shape[1:], dtype=np.uint8)
        snapshots[panel + '_pos'] = np.zeros(shape[1:], dtype=np.uint8)
        for key, values in [('pred', pred), ('attn_pred', attn), ('attn_hit', (attn == 0).astype(np.uint8)),
                            ('attn_mass', mass), ('nll', nll)]:
            snapshots[panel + '_' + key] = values
        for i, step in enumerate(steps):
            for e in range(4):
                wrong = 5 if (step, e) == (JOINT, 1) else 7 if (step, e) == (END, 1) else 0
                risk = .06 if step == END and e else .04
                metrics[step, panel, e] = dict(n=EVAL_ROWS, accuracy=(EVAL_ROWS - wrong) / EVAL_ROWS,
                    attn_acc=(EVAL_ROWS - 2) / EVAL_ROWS, attn_mass=((EVAL_ROWS - 2) * .75 + 2 * .125) / EVAL_ROWS,
                    nll=ENTROPY + risk, risk=risk)
    snapshots['future_extension'] = np.arange(2)
    return snapshots, metrics


def test_recount_and_review_transitions_keep_all_example_denominators(saved):
    snapshots, metrics = saved
    points, correct = recount(snapshots, metrics)
    row = run_metrics(points, correct)
    assert row['first_k'] == 12 and row['confirm_k'] == 36
    assert row['tail_review_n'] == 1152
    assert row['tail_review_before_correct'] == 1147
    assert row['tail_review_correct_to_wrong'] == 7 and row['tail_review_wrong_to_correct'] == 5
    assert row['tail_review_correct_to_wrong_rate'] == pytest.approx(7 / 1152)
    assert row['tail_review_wrong_to_correct_rate'] == pytest.approx(5 / 1152)
    assert row['review_dr'] == pytest.approx(.02)
    assert row['tail_mix_auc_accuracy'] == pytest.approx(1 - 5 / (384 * 3 * 32))
    details = detail_rows({'world': 82400}, points, correct)
    item = next(d for d in details if d['panel'] == 'tail_held' and d['e'] == 1)
    assert item['n'] == 384 and item['correct_to_wrong'] == 7 and item['wrong_to_correct'] == 5
    assert item['correct_to_wrong_rate'] == pytest.approx(7 / 384)
    assert item['retained_rate'] == pytest.approx(372 / 379)


def test_recount_rejects_missing_grid_step_and_mismatched_metric(saved):
    snapshots, metrics = saved
    missing = dict(snapshots, old_seen_steps=np.delete(snapshots['old_seen_steps'], 5))
    with pytest.raises(AssertionError, match='evaluation steps'):
        recount(missing, metrics)
    bad = dict(metrics)
    key = JOINT, 'old_seen', 1
    bad[key] = dict(bad[key], n=383)
    with pytest.raises(AssertionError, match='denominator'):
        recount(snapshots, bad)
    bad[key] = dict(metrics[key], risk=.2)
    with pytest.raises(AssertionError):
        recount(snapshots, bad)
    snapshots['old_seen_attn_hit'][0, 0, 0] = 1
    with pytest.raises(AssertionError):
        recount(snapshots, metrics)


def test_summary_keeps_failures_and_separates_same_label_across_sources(saved):
    base = run_metrics(*recount(*saved))
    base.update(data='v5q1r', label='same', mode='shared', d=32, c=32,
                params=1, stored_params=1, forward_mac=1, main_tokens_per_second=10.)
    rows = [dict(base, source='one', world=1, restricted_k=36),
            dict(base, source='one', world=2, hit=False, restricted_k=384, tail_post_risk=.2),
            dict(base, source='two', world=1, restricted_k=36)]
    a, b = summarize(rows)
    assert (a['worlds'], a['hit_n'], b['worlds'], b['hit_n']) == (2, 1, 1, 1)
    assert a['restricted_k_mean'] == a['restricted_k_median'] == 210
    assert a['tail_post_risk_mean'] == pytest.approx(.13)
