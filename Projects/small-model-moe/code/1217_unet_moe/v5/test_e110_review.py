import numpy as np
import pytest

import e110_review as run


def test_measurement_and_report_steps():
    full = run.schedule(False)
    pilot = run.schedule(True)
    assert full == (2048, (0, 1, 8, 32, 128, 256, 1024, 2048),
                    (0, 32, 256, 1024, 2048), (1, 32, 1024))
    assert pilot == (8, (0, 1, 8), (0, 8), (1,))
    assert run.review.report_points(full) == [1, 8, 32, *range(64, 2049, 64)]
    assert run.review.report_points(pilot) == [1, 8]


@pytest.mark.parametrize('at', run.start.STARTS)
def test_real_event_continues_from_pulse_clock(tmp_path, at):
    cfg = dict(lb=.01, arch=dict(engine='per_layer', depth=1, experts=2))
    run.u.save(tmp_path / 'config.json', cfg)
    events = run.engine.tensorboard(tmp_path)
    events.prev = initial = at * 8192 + 256
    blocks = []
    try:
        for k, size in ((1, 1), (8, 7)):
            records = np.tile([0., 1., .5, .01, .25, .75], (size, 1))
            blocks.append(run.log_block(events, cfg, ['layer0_load0', 'layer0_load1'], records,
                                        np.full(size, 8192), np.zeros(size, dtype=int), at, k, .2))
    finally:
        events.close()
    assert [block['step'] for block in blocks] == [at + 2, at + 9]
    assert [block['tokens'] for block in blocks] == [initial + 8192, initial + 8 * 8192]
    assert [block['increment'] for block in blocks] == [8192, 7 * 8192]
    assert [block['active_count'] for block in blocks] == [0, 0]
    assert run.engine.verify_events(tmp_path, at + 9, initial + 8 * 8192, .01, initial=initial)['count'] == 2


def panel():
    return dict(entity=np.array([[3, 4]]), answer_x=np.array([[0, 1]]), answer_y=np.array([[1, 0]]),
                template_names=np.array(['exact']), eval_source_row=np.arange(2).reshape(1, 1, 2, 1))


def scores(margin):
    values = np.full((1, 1, 2, 1), float(margin))
    logits = np.stack((values, np.zeros_like(values)), axis=-1)
    log_z = np.logaddexp(logits[..., 0], logits[..., 1])
    return dict(candidate_logits=logits, margin=values, nll=log_z[..., None] - logits,
                log_z=log_z, accuracy_x=.5 * (1. + np.sign(values)))


def test_pair_curve_uses_xy_and_fixed_candidate_orientation(tmp_path):
    arrays = panel()
    step, tokens = run.start.coordinate(2048, 1)
    for arm, margin in (('X', 4.), ('Y', -2.), ('skip', 90.), ('neutral', -90.)):
        root = tmp_path / arm
        root.mkdir()
        np.savez(root / 'facts_1.npz', local=1, step=step, tokens=tokens,
                 candidate_order=('X', 'Y'), **arrays, **scores(margin))
    row, = run.pair_curve(tmp_path, 2048, (1,), arrays)
    assert row['step'] == 2050 and row['tokens'] == 2049 * 8192 + 256
    template = row['templates']['exact']
    assert template['n'] == 2 and template['mean_log_odds'] == 3. and template['pair_accuracy'] == 1.


def test_parent_comparison_keeps_numeric_differences_and_checks_masks(tmp_path):
    at = 512
    step, tokens = run.start.coordinate(at)
    arrays = panel()
    facts = scores(2.)
    dev = dict(values=np.ones((1, 2, 1)), gold_class=np.zeros((1, 2), dtype=int),
               metric_names=np.array(['ce']), class_names=np.array(['A']), mask_names=np.array(['all']),
               masks=np.ones((1, 1, 2), dtype=bool))
    np.savez(tmp_path / f'facts_{step}.npz', step=step, tokens=tokens, candidate_order=('X', 'Y'), **arrays, **facts)
    np.savez(tmp_path / f'dev_{step}.npz', step=step, tokens=tokens, **dev)
    actual = dict(dev, values=dev['values'] + .25)
    comparison = run.compare_parent(tmp_path, scores(2.5), actual, arrays, at)
    assert not comparison['facts']['exact'] and comparison['facts']['fields']['margin']['max_abs'] == .5
    assert not comparison['dev']['exact'] and comparison['dev']['fields']['values']['max_abs'] == .25
    with pytest.raises(AssertionError):
        run.compare_parent(tmp_path, facts, dict(dev, masks=~dev['masks']), arrays, at)
