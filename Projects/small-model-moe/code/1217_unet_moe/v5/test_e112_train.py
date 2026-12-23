from copy import deepcopy

import numpy as np
import pytest

import e112_train as train
from test_e112_guard import fixture, make_guard, update


@pytest.mark.parametrize('pilot,expected', [
    (True, (1, 8, (1, 8))),
    (False, (32, 2048, (32, 128, 256, 1024, 2048))),
])
def test_plan_represents_each_remaining_update_once(pilot, expected):
    plan = train.schedule(pilot)
    assert plan == expected
    first, stop, evaluation = plan
    ranges = train.intervals(plan)
    assert [row for lo, hi in ranges for row in range(lo, hi)] == list(range(first, stop))
    assert all(lo < hi for lo, hi in ranges)
    assert set(evaluation[1:]) <= {hi for _, hi in ranges}
    s0, t0 = train.start.coordinate(2048, first)
    s1, t1 = train.start.coordinate(2048, stop)
    assert s1 - s0 == stop - first
    assert t1 - t0 == (stop - first) * train.e99.TOKENS_PER_STEP


@pytest.mark.parametrize('policy', train.guard.POLICIES)
def test_jobs_are_two_independent_arms(policy):
    for group in train.GROUPS:
        assert train.jobs(policy, group) == (dict(arm='X', policy=policy, group=group),
                                             dict(arm='Y', policy=policy, group=group))
    with pytest.raises(AssertionError):
        train.jobs(policy, 'unknown')
    with pytest.raises(AssertionError):
        train.jobs('unknown', 'VO_FFN')


def test_guard_artifact_reloads_only_with_its_base_and_receipt(tmp_path):
    model, opt, checkpoint, increment = fixture()
    isolated = make_guard(model, opt, checkpoint, increment, group='VO_FFN')
    update(model, opt)
    base = deepcopy(model.state_dict())
    path = tmp_path / 'guard.pt'
    receipt = train.save_artifact(tmp_path, path, isolated.state_dict(1))
    restored, restored_opt = deepcopy((model, opt))
    guard = train.restore_guard(tmp_path, receipt, restored, restored_opt, arm='X', checkpoint=checkpoint)
    with isolated.effective(1), guard.effective(1):
        train.guard._exact(restored.state_dict(), model.state_dict())
    train.guard._exact(base, restored.state_dict())
    with pytest.raises(AssertionError):
        train.restore_guard(tmp_path, receipt, restored, restored_opt, arm='Y', checkpoint=checkpoint)
    path.write_bytes(b'damaged')
    with pytest.raises(AssertionError):
        train.restore_guard(tmp_path, receipt, restored, restored_opt, arm='X', checkpoint=checkpoint)


def test_lock_comparison_uses_only_scheduled_archive_panels(monkeypatch):
    facts = dict(nll=np.ones((1, 2)))
    dev = dict(values=np.ones((1, 2, 1)), gold_class=np.zeros((1, 2), dtype=np.int64),
               metric_names=np.array(['ce']), class_names=np.array(['A']), mask_names=np.array(['all']),
               masks=np.ones((1, 1, 2), dtype=bool))
    calls = []

    def read_archive(context, arm, local, kind):
        calls.append((arm, local, kind))
        return dict(nll=facts['nll'] + .25) if kind == 'facts' else dev

    monkeypatch.setattr(train.measure, 'read_archive', read_archive)
    pilot = dict(settings=dict(natural_dev_local_steps=[0, 8]))
    report = train.compare_lock(pilot, 'X', 1, facts, dev)
    assert report['facts']['fields']['nll']['max_abs'] == .25
    assert calls == [('X', 1, 'facts')] and set(report) == {'facts'}
    full = dict(settings=dict(natural_dev_local_steps=[0, 32, 256, 1024, 2048]))
    report = train.compare_lock(full, 'Y', 32, facts, dev)
    assert report['dev']['exact'] and calls[-2:] == [('Y', 32, 'facts'), ('Y', 32, 'dev')]
    with pytest.raises(AssertionError):
        train.compare_lock(full, 'Y', 32, facts, dict(dev, masks=dev['masks'].astype(np.int64)))
