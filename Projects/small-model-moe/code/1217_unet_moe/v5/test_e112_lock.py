import numpy as np
import pytest
import torch

import e112_lock as lock
from test_e112_residue import AnswerModel


@pytest.mark.parametrize('pilot,k', [(True, 1), (False, 32)])
def test_lock_design_requires_matching_mixed_review(pilot, k):
    context = dict(pilot=pilot, settings=dict(mode='mixed'))
    assert lock.lock_point(context, pilot) == k
    with pytest.raises(AssertionError):
        lock.lock_point(context, not pilot)
    context['settings']['mode'] = 'common'
    with pytest.raises(AssertionError):
        lock.lock_point(context, pilot)


@pytest.mark.parametrize('arm', lock.WORLDS)
def test_opposite_label_column_does_not_change_marginal_pulse(tmp_path, arm):
    path = tmp_path / 'pulse_batch.npz'
    x = np.zeros((lock.start.SLOTS, lock.start.e70.SPAN - 1), dtype=np.int64)
    x[::2, -1] = 1
    y = np.arange(len(x)) % 3
    column = lock.WORLDS.index(arm)
    results = []
    for alternative in (0, 2):
        labels = np.full((len(x), 2), alternative, dtype=np.int64)
        labels[:, column] = y
        np.savez(path, x=x, labels=labels, candidate_order=lock.WORLDS)
        binding = dict(path=str(tmp_path), files={path.name: lock.u.sha(path)})
        batch = lock.read_batch(binding, arm)
        assert set(batch) == {'x', 'y'}
        np.testing.assert_array_equal(batch['y'], y)
        model = AnswerModel()
        opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(.01))
        opt.param_groups[0]['scale'] = 1.
        model.weight.sum().backward()
        opt.step()
        receipt = lock.marginal_step(model, opt, batch, torch.device('cpu'))
        slot = opt.state[model.weight]
        assert slot['step'].item() == 2 and receipt['active_count'] == len(y)
        results.append((model.weight.detach(), slot['exp_avg'], slot['exp_avg_sq']))
    for a, b in zip(*results, strict=True):
        assert lock.keep.same_bits(a, b)
    path.write_bytes(b'damaged')
    with pytest.raises(AssertionError):
        lock.read_batch(binding, arm)


@pytest.mark.parametrize('k', [1, 32])
def test_replay_checks_native_clock_rows_and_sealed_weights(tmp_path, k):
    arm, at = 'X', 2048
    folder = tmp_path / arm
    folder.mkdir()
    first, initial = lock.start.coordinate(at)
    step, tokens = lock.start.coordinate(at, k)
    path = folder / f'weights_{k}.pt'
    value = torch.tensor([0., 1.])
    torch.save({'p': value}, path)
    point = dict(local=k, step=step, tokens=tokens, path=str(path), sha256=lock.u.sha(path))
    context = dict(at=at, points={arm: {k: point}}, bindings={'review': {'path': str(tmp_path)}})
    updates = dict(steps=np.arange(first + 1, step + 1), columns=np.array(['ce']),
                   count=np.full(k, (tokens - initial) // k), active_count=np.full(k, (tokens - initial) // k),
                   rows=np.zeros((k, 1)), lr=np.full(k, lock.start.LR))
    archived = {key: np.concatenate((field, field[-1:])) for key, field in updates.items() if key != 'columns'}
    np.savez(folder / 'updates.npz', columns=updates['columns'], **archived)
    assert lock.check_updates(context, arm, k, updates)['exact']
    assert lock.check_weights(context, arm, k, {'p': value.clone()}) == point
    with pytest.raises(AssertionError):
        lock.check_updates(context, arm, k, dict(updates, steps=updates['steps'] + 1))
    with pytest.raises(AssertionError):
        lock.check_updates(context, arm, k, dict(updates, rows=-updates['rows']))
    with pytest.raises(AssertionError):
        lock.check_weights(context, arm, k, {'p': torch.tensor([-0., 1.])})
    point['tokens'] += 1
    with pytest.raises(AssertionError):
        lock.check_weights(context, arm, k, {'p': value})


def test_reconstruction_reports_rounding_without_mutating_native_or_delta():
    native = torch.tensor([.1, .5])
    delta = torch.tensor([1., .25])
    expected_error = float((native.double() - ((native - delta) + delta).double()).abs().max())
    assert expected_error > 0
    audit = lock.reconstruction_audit({'p': native}, {'p': delta})
    assert audit == dict(different_elements=1, max_abs=expected_error, elements=2)
    assert lock.keep.same_bits(native, torch.tensor([.1, .5]))
    assert lock.keep.same_bits(delta, torch.tensor([1., .25]))
