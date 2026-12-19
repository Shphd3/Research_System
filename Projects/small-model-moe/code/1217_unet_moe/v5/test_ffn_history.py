import json

import numpy as np
import pytest
import torch

import ffn_history as h


def test_model_complete_writes_one_progress_event(tmp_path):
    path = tmp_path / 'progress.jsonl'
    with path.open('x', buffering=1) as progress:
        h.write_model_complete(progress, 'f03cap1')
        line, = path.read_text().splitlines(keepends=True)
        assert line.endswith('\n')
        assert json.loads(line) == {'run': 'f03cap1', 'event': 'model_complete'}


def test_cli_requires_explicit_cuda_index(monkeypatch):
    monkeypatch.setattr(h, 'run', lambda name, tags, prior, device, threads: device)
    args = ['f10dev', 'f03cap1', 'f03cap2', 'f03cap3', 'f03cap4', '--prior', 'f09resume']
    assert h.main(args) == 'cpu'
    assert h.main([*args, '--device', 'cpu']) == 'cpu'
    assert h.main([*args, '--device', 'cuda:0']) == 'cuda:0'
    with pytest.raises(SystemExit) as error:
        h.main([*args, '--device', 'cuda'])
    assert error.value.code == 2


def example():
    ranks = torch.tensor([[[0, 1, 2, 3], [0, 1, 3, 2], [1, 0, 2, 3], [0, 1, 2, 3]]])
    words = torch.tensor([[7, 8, 9, 7]])
    ce = torch.tensor([[[4., 1., 3.], [4., 3., 1.], [1., 3., 3.], [1., 1., 3.]]])
    x = torch.tensor([[[1., 0.], [1., 0.], [0., 1.], [1., 0.]]], dtype=torch.float64)
    return ranks, words, ce, x


def test_rank_transport_and_ordered_strict_donors():
    ranks, words, ce, x = example()
    result = h.recommendations(ranks, words, ce, lambda: iter((('X', x.clone()),)), audit_prefix=True)
    recent = result['recent']
    np.testing.assert_array_equal(recent['donor'], [[-1, 0, -1, 1]])
    np.testing.assert_array_equal(recent['recommended'], [[0, 2, 0, 1]])
    np.testing.assert_array_equal(recent['support'], [[0, 1, 0, 2]])
    np.testing.assert_array_equal(recent['confidence'], [[-np.inf, -1., -np.inf, -2.]])
    assert result['X']['donor'][0, 3] == 1
    assert result['X_different']['support'][0, 3] == 1
    assert result['recent_same']['donor'][0, 3] == 0 and result['recent_same']['same_input'][0, 3]
    ce[0, 0] = torch.tensor([1., 1., 1.])
    assert h.transport(ranks, ce, torch.from_numpy(recent['donor']).long())[0, 1] == 0


def test_prefix_ignores_current_outcome_and_suffix():
    ranks, words, ce, x = example()
    original = h.recommendations(ranks, words, ce, lambda: iter((('X', x.clone()),)))
    ce[:, 1:] = ce[:, 1:].flip(-1)
    words[:, 2:] = 7
    x[:, 2:] = -x[:, 2:]
    ranks[:, 2:] = ranks[:, 2:].flip(-1)
    altered = h.recommendations(ranks, words, ce, lambda: iter((('X', x.clone()),)))
    for method, record in original.items():
        for key, value in record.items():
            np.testing.assert_array_equal(value[:, :2], altered[method][key][:, :2])


def test_tune_ties_and_test_all_requests():
    record = dict(recommended=np.array([[1, 1, 1, 0]], dtype=np.uint8),
                  confidence=np.array([[.1, .4, .8, -np.inf]]), support=np.array([[1, 1, 1, 0]]))
    ce = np.array([[[2., 3., 2.], [2., 2., 2.], [2., 1., 2.], [2., 2., 2.]]])
    threshold, rows = h.tune_threshold(record, ce)
    assert threshold == .8 and rows[3]['selected'] and rows[2]['ce_sum'] == rows[3]['ce_sum']
    np.testing.assert_array_equal(h.apply_threshold(record, threshold), [[0, 0, 1, 0]])
    np.testing.assert_array_equal(h.apply_threshold(record, -np.inf), record['recommended'])
    threshold, rows = h.tune_threshold(record, np.ones_like(ce))
    assert threshold is None and rows[0]['selected']
    empty = dict(record, recommended=np.zeros_like(record['recommended']), support=np.zeros_like(record['support']))
    threshold, rows = h.tune_threshold(empty, ce)
    assert threshold is None and rows[0]['status'] == 'no_support'
    assert all(not row['available'] for row in rows[1:])


def test_placebo_exact_margins_and_score_accounting():
    bins = np.array([[0, 0, 1], [0, 1, 1]], dtype=np.uint16)
    actions = np.array([[0, 1, 2], [2, 0, 1]], dtype=np.uint8)
    weights, _ = h.mass.matched_counts(bins, actions[None])
    draws = h.mass.PERMUTATIONS
    for bin_id in (0, 1):
        keep = bins == bin_id
        np.testing.assert_array_equal(weights[0, keep].sum(0), draws * np.bincount(actions[keep], minlength=3))
    ce = np.broadcast_to([2., 1., 3.], (*bins.shape, 3))
    metrics = np.stack((ce, ce / 4, ce * .75, ce == 1), axis=-1)
    masks = {bucket: np.ones_like(bins, dtype=bool) for bucket in h.nr.BUCKETS}
    masks['common'][:, 1:] = False
    sums, placement = h.score_documents(metrics, masks, actions=actions)
    np.testing.assert_array_equal(sums[:, 0, 0], [6., 6.])
    np.testing.assert_array_equal(sums[:, 3, 0], [1., 1.])
    np.testing.assert_array_equal(placement[:, :, 0], [[2, 1], [2, 1]])
    np.testing.assert_array_equal(sums[:, 0, 1], [2., 3.])
    placebo, expected_placement = h.score_documents(metrics, masks, weights=weights[0])
    expected = np.einsum('dpa,dpam->dm', weights[0] / draws, metrics)
    np.testing.assert_allclose(placebo[:, :, 0], expected)
    np.testing.assert_allclose(expected_placement[:, 1, 0], weights[0, ..., 2].sum(-1) / draws)
