from hashlib import sha256

import numpy as np
import pytest
import torch

import e62_run as run


def test_segment_uses_absolute_branch_offsets():
    def schedule(start, end, points, verify=False):
        return run.segment_schedule(start, end, points, maximum=1908, verify_first=verify)

    assert schedule(0, 2, [0, 2], True) == (0, 2)
    assert schedule(4, 12, [0, 4, 8, 12]) == (4, 8, 12)
    assert schedule(4, 12, [4, 12]) == (4, 12)
    for start, end, points, verify in ((4, 4, [4], False), (4, 12, [0, 8, 12], False),
                                        (4, 12, [4, 8], False), (4, 12, [4, 8, 8, 12], False),
                                        (4, 12, [4, 12, 16], False), (4, 5, [4, 5], True),
                                        (4, 1909, [4, 1909], False)):
        with pytest.raises(AssertionError):
            schedule(start, end, points, verify)


def test_fixed_panel_and_token_weighted_bucket_denominators():
    np.testing.assert_array_equal(run.evaluation_ids(128), np.arange(0, 1024, 8))
    np.testing.assert_array_equal(run.evaluation_ids(1024), np.arange(1024))
    with pytest.raises(AssertionError):
        run.evaluation_ids(127)
    loss = np.array([[1., 2., 6.], [7., 8., 9.]], dtype=np.float32)
    metrics = run.panel_metrics(loss, dict(all=np.ones_like(loss, dtype=bool), tail_first=loss < 7.,
                                            tail_seen=loss < 0.))
    assert metrics['all'] == dict(n=6, nll=5.5)
    assert metrics['tail_first'] == dict(n=3, nll=3.)
    assert metrics['tail_seen'] == dict(n=0, nll=None)


def test_update_requires_historical_step_count_and_cumulative_tokens():
    full = 262144
    history = [[None, full, full, None, None, None], [None, 7, full + 7, None, None, None]]
    first = dict(optimizer_step=1, tokens_seen=full, effective_tokens_per_update=full, global_eligible_tokens=full)
    final = dict(optimizer_step=2, tokens_seen=full + 7, effective_tokens_per_update=7, global_eligible_tokens=7)
    run.check_update(first, 0, 0, history, full, 2)
    run.check_update(final, 1, full, history, full, 2)
    for bad in (dict(first, optimizer_step=2), dict(first, tokens_seen=0),
                dict(first, effective_tokens_per_update=full - 1)):
        with pytest.raises(AssertionError):
            run.check_update(bad, 0, 0, history, full, 2)


def test_checkpoint_digest_binding_and_exact_tensor_rejection(tmp_path):
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    path = tmp_path / 'rolling.pt'
    payload = dict(binding=dict(branch_contract_sha256='branch'), rule='soft_detach', optimizer_step=1909,
                   model={'blocks.0.moe.load_bias': torch.tensor([.1, -.1])},
                   optimizer={'state': {0: {'exp_avg': torch.ones(4)}}},
                   gate_optimizer={'state': {0: {'exp_avg_sq': torch.zeros(2)}}},
                   rng={'numpy': np.arange(4, dtype=np.uint32)})
    written = run.publish_state(path, payload, digest)
    saved, verified = run.read_state(path, digest, contract_sha256='branch', rule='soft_detach')
    assert verified == written
    run.exact_tree(saved, payload)
    wrong = dict(payload, gate_optimizer={'state': {0: {'exp_avg_sq': torch.ones(2)}}})
    with pytest.raises(AssertionError, match='exp_avg_sq'):
        run.exact_tree(wrong, saved)
    with pytest.raises(AssertionError):
        run.read_state(path, digest, contract_sha256='other', rule='soft_detach')
    with pytest.raises(AssertionError):
        run.read_state(path, digest, contract_sha256='branch', rule='standard')
    run.sidecar(path).write_text('0' * 64 + '\n')
    with pytest.raises(AssertionError):
        run.read_state(path, digest, contract_sha256='branch', rule='soft_detach')


def test_tensorboard_coordinates_and_exact_progress(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter

    rows = [dict(optimizer_step=1908 + i, tokens_seen=500_000_000 + i * 262144,
                 effective_tokens_per_update=262144, lm_loss=3.5 / i, total_loss=3.5 / i,
                 gate_learning_rate=.0003, gate_gradient_norm=.25, gate_gradient_norms=[.25],
                 **dict.fromkeys(run.TRAIN_FIELDS, .125)) for i in (1, 2)]
    points = [point for row in rows for point in run.train_scalars(row)]
    with SummaryWriter(str(tmp_path)) as writer:
        for tag, coordinate, value in points:
            writer.add_scalar(tag, value, coordinate)
    events = EventAccumulator(str(tmp_path), size_guidance={'scalars': 0}).Reload()
    run.check_events(events, points)
    assert [event.step for event in events.Scalars('progress/tokens_seen')] == [1909, 1910]
    assert [event.step for event in events.Scalars('progress/optimizer_step')] == [500262144, 500524288]
    tag, coordinate, value = points[0]
    with pytest.raises(AssertionError):
        run.check_events(events, [(tag, coordinate + 1, value), *points[1:]])
    with pytest.raises(AssertionError):
        run.check_events(events, [(tag, coordinate, float('nan')), *points[1:]])
