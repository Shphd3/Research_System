import numpy as np
import pytest
import torch

import lex_fresh as fresh
import lex_policy as policy
import lex_recheck as recheck
import lex_triples as triples
from lex_step import prefix_batch
from test_lex_pairs import indexes
from test_lex_triples import documents


def test_eligibility_filters_all_old_targets_and_preserves_record_bounds():
    words, groups = documents([30, 31, 32, 33, 34, 35])
    old = {name: dict(line=np.array([i + 1]), target=np.array([31 + i]))
           for i, name in enumerate(triples.SPLITS)}
    excluded, targets = fresh.exclusions(np.array([0, 16]), old)
    np.testing.assert_array_equal(excluded, [0, 16, 1, 2, 3])
    pool = np.arange(len(words))[~np.isin(np.arange(len(words)), excluded)]
    records = triples.candidate_records(words, pool, groups, fresh.WIDTH)
    assignment = np.zeros(triples.VOCAB, dtype=np.int64)
    cells = triples.candidate_cells(records, assignment)
    kept = fresh.eligible_cells(cells, targets)
    assert kept['bounds'] is cells['bounds']
    np.testing.assert_array_equal(kept['y'], [34])
    expected = np.flatnonzero(cells['y'] == 34).item()
    for key in ('first', 'x', 'y', 'block'):
        np.testing.assert_array_equal(kept[key], cells[key][[expected]])
    np.testing.assert_array_equal(np.concatenate(triples.cell_options(records, kept, 0)) >> 8, [12, 13, 14])


def test_combined_target_order_and_structured_index():
    blocks, partitions, n, kinds = 2, 3, 2, 3
    words, groups = documents(np.arange(30, 30 + blocks * partitions * n))
    line = np.arange(len(words)).reshape(blocks, partitions, n, kinds)
    packed = (line << 8) | (16 + np.arange(kinds))
    arrays = words, indexes(len(words)), groups, np.arange(triples.VOCAB)
    result = fresh.combined_target(packed, arrays, 60)
    parts = triples.make_splits(packed, *arrays, 60)
    for key in ('line', 'index', 'token', 'target', 'pos', 'nx', 'ny', 'nxy'):
        expected = np.concatenate([part[key].reshape(blocks, kinds, n) for part in parts.values()], axis=2)
        np.testing.assert_array_equal(result[key], expected.ravel())
    assert result['index'].dtype.kind == 'V'
    np.testing.assert_array_equal(result['sample'], np.tile(np.arange(partitions * n), blocks * kinds))
    target = result['target'].reshape(blocks, kinds, partitions * n)
    np.testing.assert_array_equal(target, np.broadcast_to(target[:, :1], target.shape))
    assert np.unique(target[:, 0]).size == blocks * partitions * n


def test_held_external_predictions_equal_t6_on_same_features():
    rng = np.random.default_rng(30)
    blocks, n, kinds = 4, 2, policy.KINDS
    size = blocks * n * kinds
    block = np.repeat(np.arange(blocks), n * kinds)
    kind = np.tile(np.repeat(np.arange(kinds), n), blocks)
    views = {name: rng.normal(size=(size, 20)) for name in 'PHSAR'}
    effects = rng.normal(size=(1, blocks, kinds, blocks, kinds, n))
    expected = policy.policies_oof(views, effects, block, kind)
    got = recheck.transfer(views, views, effects, block, block, kind, kind)
    names = [policy.POLICIES.index(name) for name in recheck.POLICIES]
    np.testing.assert_allclose(got['pred'], expected['pred'][names], atol=1e-12, rtol=0)
    np.testing.assert_allclose(got['old_pred'], expected['pred'][names], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(got['choice'], expected['choice'][names])
    np.testing.assert_array_equal(got['source_counts'], expected['source_counts'])
    changed = recheck.transfer(views, views, effects, block, block, kind, (kind + 1) % kinds)
    ordinary = [i for i, name in enumerate(recheck.POLICIES) if name != 'type']
    np.testing.assert_array_equal(changed['pred'][ordinary], got['pred'][ordinary])
    assert not np.array_equal(changed['pred'][-1], got['pred'][-1])


def test_predictor_ignores_the_label_suffix_and_matching_metadata():
    train = np.array([[1, 3, 1, 5, 7, 6], [2, 4, 2, 6, 8, 5]], dtype=np.uint16)
    lines, pos, counts = np.arange(2), np.array([2, 3]), np.array([11, 17])
    rng = np.random.default_rng(31)
    observed = dict(G=rng.normal(size=(2, 5)), scores=rng.normal(size=(2, 4)), target=np.array([5, 8]),
                    sample=np.array([0, 1]), kind=np.array([0, 2]), previous_y=np.array([-1, 0]),
                    nll=np.array([1., 2.]), target_count=np.array([1, 9]))
    for name in ('sae', 'random'):
        observed[name + '_idx'] = np.tile(np.arange(16), (2, 1))
        observed[name + '_values'] = rng.random((2, 16))
    changed = np.where(np.arange(train.shape[1]) > pos[:, None], 99, train)
    scrubbed, _, labels = prefix_batch(train, pos, torch.device('cpu'))
    other, _, changed_labels = prefix_batch(changed, pos, torch.device('cpu'))
    torch.testing.assert_close(scrubbed, other, atol=0, rtol=0)
    assert torch.all(labels != changed_labels)
    changed_metadata = dict(observed, target=changed_labels.numpy(), sample=[9, 8], kind=[1, 0],
                            previous_y=[0, -1], nll=[90., 80.], target_count=[80, 90])
    expected = recheck.prefix_views(train, lines, pos, counts, observed)
    actual = recheck.prefix_views(changed, lines, pos, counts, changed_metadata)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    np.testing.assert_array_equal(actual['P'][:, -1], np.log1p(counts.astype(np.float64)))


def test_36_direction_rows_and_fixed_source_denominator():
    blocks, n, kinds = 12, 2, policy.KINDS
    size = blocks * n * kinds
    raw = np.arange(36 * size).reshape(36, 1, size)
    effects = recheck.direction_effects(raw, blocks, n)
    actual = recheck.held_actual(effects)
    assert actual.shape == (size, 1, 3)
    block = np.repeat(np.arange(blocks), n * kinds)
    for held in range(blocks):
        use = block == held
        for action in range(kinds):
            rows = [s * kinds + action for s in range(blocks) if s != held]
            assert len(rows) == 11
            np.testing.assert_array_equal(actual[use, 0, action], raw[rows, 0][:, use].mean(axis=0))
    with pytest.raises(AssertionError):
        recheck.direction_effects(raw[:-1], blocks, n)


def test_matched_documents_share_one_mask_and_unsupported_draws_drop():
    blocks, n = 2, 2
    size = blocks * n * policy.KINDS
    keep = np.array([[True, False], [False, False]])
    actual = np.arange(size * 3, dtype=float).reshape(size, 1, 3)
    pred = np.broadcast_to(actual, (len(recheck.POLICIES), *actual.shape)).copy()
    pred[recheck.POLICIES.index('PHDSA'), ..., 0] += 10
    choice = pred.argmax(-1)
    gain = np.take_along_axis(actual[None], choice[..., None], axis=-1)[..., 0]
    stats = recheck.score_blocks(dict(actual=actual, pred=pred, choice=choice, gain=gain), keep)
    np.testing.assert_array_equal(stats['n'], [3, 0])
    np.testing.assert_array_equal(stats['triples'], [1, 0])
    np.testing.assert_array_equal(stats['actual'][0], actual[[0, 2, 4], 0].sum(0))
    draws = np.array([[0, 0], [1, 0], [1, 1]])
    first = next(recheck.paired_rows({'test': stats}, 'matched_positions', draws))
    assert first['n'] == 3 and first['triples'] == 1 and first['supported_draws'] == 2
    assert first['gain_difference'] == first['delta_test'] == -2
