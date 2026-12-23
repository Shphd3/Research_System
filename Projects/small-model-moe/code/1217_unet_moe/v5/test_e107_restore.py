import numpy as np
import pytest

import e107_restore as restore


def test_schedule_recovers_only_the_injection_phase():
    assert restore.replay_schedule('e99base', False) == (512, (0, 64, 128, 256, 512), (0, 512))
    assert restore.replay_schedule('e99base', True) == (8, (0, 8), (0, 8))
    assert restore.train.coordinate(512) == (2560, 2560 * 8192)
    with pytest.raises(AssertionError):
        restore.replay_schedule('e99late', False)


def test_updates_report_exact_prefix_then_first_difference_and_per_column_errors():
    start, end = restore.train.START, restore.train.END
    source = dict(columns=np.array(['ce', 'balance', 'grad_norm', 'loss', 'layer0_load0']),
                  steps=np.arange(start + 1, start + end + 1), count=np.full(end, 8192),
                  lr=np.full(end, .0002), rows=np.arange(end * 5, dtype=np.float64).reshape(end, 5))
    replay = {key: value.copy() if key == 'columns' else value[:8].copy() for key, value in source.items()}
    assert restore.compare_updates(replay, source, 8)['exact']
    source['rows'][8, 0] += 100.
    replay['rows'][5, 3] += .125
    replay['rows'][2, 0] -= .5
    replay['rows'][7, 0] += .25
    replay['lr'][6] += .0001
    report = restore.compare_updates(replay, source, 8)
    assert not report['exact'] and report['compared_rows'] == 8
    assert report['first_differing_row'] == 2 and report['first_differing_step'] == start + 3
    assert report['columns']['ce']['mismatches'] == 2 and report['columns']['ce']['max_abs'] == .5
    assert report['columns']['loss']['max_abs'] == .125 and report['columns']['balance']['max_abs'] == 0.
    assert report['fields']['lr']['first_index'] == [6]


def test_eval_compares_numeric_values_masks_strings_and_scalar_bits():
    left = dict(values=np.array([[1., 2.], [3., 4.]], dtype=np.float32),
                masks=np.array([[True, False]]), names=np.array(['A', 'B']), step=np.int64(2560))
    right = {key: value.copy() for key, value in left.items()}
    assert restore.compare_eval(left, right)['exact']
    right['values'][1, 0] = 2.75
    right['masks'][0, 1] = True
    right['names'][1] = 'C'
    report = restore.compare_eval(left, right)
    assert not report['exact']
    assert report['fields']['values']['first_index'] == [1, 0]
    assert report['fields']['values']['max_abs'] == .25
    assert report['fields']['masks']['mismatches'] == 1
    assert report['fields']['names']['first_index'] == [1]
    zero = restore.compare_array(np.float32(0.), np.float32(-0.))
    assert not zero['exact'] and zero['first_index'] == [] and zero['max_abs'] == 0.


def test_pilot_compares_common_zero_and_lists_unarchived_eight(tmp_path):
    new, old = tmp_path / 'new', tmp_path / 'old'
    new.mkdir()
    old.mkdir()
    plan = restore.replay_schedule('e99base', True)
    start, end = restore.train.START, restore.train.END
    updates = dict(columns=np.array(['ce']), steps=np.arange(start + 1, start + end + 1),
                   count=np.full(end, 8192), lr=np.full(end, .0002), rows=np.zeros((end, 1)))
    np.savez(old / 'updates.npz', **updates)
    np.savez(new / 'updates.npz', **{key: value if key == 'columns' else value[:8] for key, value in updates.items()})
    for folder, points in ((old, (0,)), (new, (0, 8))):
        for local in points:
            step, _ = restore.train.coordinate(local)
            np.savez(folder / f'facts_{local}.npz', step=step, nll=np.array([.5]))
            np.savez(folder / f'dev_{step}.npz', step=step, masks=np.array([True]))
    settings = dict(binding_local_steps=[0, 64, 128, 256, 512, 768], natural_dev_local_steps=[0, 512, 768])
    result = restore.compare_world(new, old, plan, settings)
    assert result['exact'] and set(result['evaluations']) == {'facts_0.npz', f'dev_{start}.npz'}
    assert result['replay_only'] == ['facts_8.npz', f'dev_{start + 8}.npz']
