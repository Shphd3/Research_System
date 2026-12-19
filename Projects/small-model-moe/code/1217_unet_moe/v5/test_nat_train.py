import numpy as np
import pytest
import torch

import nat_data as data
import nat_train as train
from test_lex_pairs import indexes


def test_masks_prefix_self_overlap_and_last_position_against_scalar_reference():
    rows = np.array([[2, 2, 2, 4, 3, 2, 4], [4, 3, 4, 4, 1, 1, 4], [3, 2, 3, 2, 1, 2, 3]])
    groups = np.array([0, 1, 2, 2, 3])
    masks = data.test_masks(rows, groups, batch=2)
    for b, row in enumerate(rows.tolist()):
        for t, (x, y) in enumerate(zip(row[:-1], row[1:], strict=True)):
            prefix = row[:t + 1]
            seen = y in prefix
            linked = (x, y) in set(zip(prefix[:-1], prefix[1:], strict=True))
            tail = groups[y] >= 2
            assert masks['common'][b, t] == (not tail)
            assert masks['tail_first'][b, t] == (tail and not seen)
            assert masks['tail_seen'][b, t] == (tail and seen)
            assert masks['tail_linked'][b, t] == (tail and linked)
            assert masks['tail_separate'][b, t] == (tail and seen and not linked)
    assert masks['tail_separate'][0, 0] and masks['tail_linked'][0, 1]
    modified = rows.copy()
    modified[:, 4:] = 0
    earlier = data.test_masks(modified, groups)
    for key in data.BUCKETS:
        np.testing.assert_array_equal(masks[key][:, :3], earlier[key][:, :3])
    loss = np.arange(18, dtype=np.float32).reshape(3, 6)
    stats = {row['bucket']: row for row in data.bucket_stats(loss, masks)}
    assert stats['all']['n'] == 18
    assert stats['common']['n'] + stats['tail']['n'] == 18
    assert stats['tail_first']['n'] + stats['tail_seen']['n'] == stats['tail']['n']
    assert stats['tail_separate']['n'] + stats['tail_linked']['n'] == stats['tail_seen']['n']
    assert stats['tail_seen']['nll'] == loss[masks['tail_seen']].mean(dtype=np.float64)


def test_exact_schedule_and_review_denominators():
    rows = np.tile(np.arange(257, dtype=np.uint16) % 4, (6, 1))
    groups = np.array([0, 1, 2, 3])
    cfg = dict(batch=2, mix=2, review=1)
    schedule = list(data.updates(rows, groups, cfg))
    assert [step for step, *_ in schedule] == [1, 2, 3]
    for step, x, y, keep, exposure in schedule:
        np.testing.assert_array_equal(x, rows[(step - 1) * 2:step * 2, :-1])
        np.testing.assert_array_equal(y, rows[(step - 1) * 2:step * 2, 1:])
        assert exposure['inputs'] == 512 and exposure['tail_targets_present'] == 256
        assert (exposure['answers'], exposure['tails']) == ((512, 256) if step <= 2 else (256, 0))
        np.testing.assert_array_equal(keep, np.ones_like(keep) if step <= 2 else groups[y] <= 1)


def test_disjoint_selection_keeps_requested_offsets_and_rejects_duplicates():
    rows = np.arange(8 * 257, dtype=np.uint16).reshape(8, 257)
    index = indexes(len(rows))
    cfg = dict(batch=1, mix=1, review=1, train_start=3, test_start=6, test_rows=2)
    pools, spans, audit = data.select_documents(rows, index, cfg, reserved_end=3)
    assert spans == dict(train=(3, 5), test=(6, 8))
    assert audit['train']['retained'] == audit['test']['retained'] == 2
    np.testing.assert_array_equal(pools['test'][1], index[6:8])
    with pytest.raises(AssertionError, match='intervals overlap'):
        data.select_documents(rows, index, dict(cfg, test_start=4), reserved_end=3)
    index['tokens'][6] = index['tokens'][3]
    with pytest.raises(AssertionError, match='test'):
        data.select_documents(rows, index, cfg, reserved_end=3)
    index = indexes(len(rows))
    rows[4] = rows[2]
    with pytest.raises(AssertionError, match='train'):
        data.select_documents(rows, index, cfg, reserved_end=3)


def test_calibration_has_one_centered_rms_and_pca_uses_feature_columns():
    hidden = torch.randn(3, 7, 20, generator=torch.Generator().manual_seed(42))
    center, vectors = train.pca16(hidden)
    assert center.shape == (20,) and vectors.shape == (20, 16)
    torch.testing.assert_close(center, hidden.flatten(0, 1).mean(0))
    torch.testing.assert_close(vectors.T @ vectors, torch.eye(16), atol=1e-6, rtol=0)
    projected = (hidden - center) @ vectors
    mean, scale = train.normalization(projected)
    scaled = (projected - mean) / scale
    assert scale.shape == torch.Size([])
    torch.testing.assert_close(scaled.mean((0, 1)), torch.zeros(16), atol=1e-7, rtol=0)
    torch.testing.assert_close(scaled.square().mean(), torch.tensor(1.))
