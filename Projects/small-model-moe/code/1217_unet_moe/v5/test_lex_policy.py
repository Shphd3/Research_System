import csv

import numpy as np
import pytest
import torch

import lex_policy as policy
from nat_gain import _prefix_features


def test_prefix_matches_natural_gain_and_ignores_suffix():
    words = np.array([[1, 2, 1, 2, 1, 1, 2, 3], [4, 4, 4, 2, 4, 2, 4, 4]])
    expected = _prefix_features(torch.as_tensor(words)).numpy()
    lines = np.repeat(np.arange(len(words)), words.shape[1])
    pos = np.tile(np.arange(words.shape[1]), len(words))
    counts = np.arange(len(lines)) + 1
    actual = policy.prefix_matrix(words, lines, pos, counts)
    np.testing.assert_allclose(actual[:, :6], expected.reshape(-1, 6), atol=2e-7, rtol=0)
    np.testing.assert_array_equal(actual[:, 6], np.log1p(counts.astype(np.float64)))
    for column in range(words.shape[1]):
        changed = words.copy()
        changed[:, column + 1:] = 99
        at = np.flatnonzero(pos == column)
        np.testing.assert_array_equal(policy.prefix_matrix(changed, lines[at], pos[at], counts[at]), actual[at])


def scalar_fold_reference(effects, held):
    tasks, blocks, actions, _, kinds, samples = effects.shape
    expected = np.empty((blocks, kinds, samples, tasks, actions))
    counts = []
    for b in range(blocks):
        sources = [s for s in range(blocks) if s != b and s != held]
        counts.append(len(sources))
        for kind, sample, task, action in np.ndindex(kinds, samples, tasks, actions):
            total = sum(effects[task, s, action, b, kind, sample] for s in sources)
            expected[b, kind, sample, task, action] = total / len(sources)
    return expected.reshape(-1, tasks, actions), counts


@pytest.mark.parametrize('held', range(4))
def test_fold_excludes_held_incidents_and_own_source_block(held):
    shape = (2, 4, 3, 4, 3, 2)
    effects = np.arange(np.prod(shape), dtype=float).reshape(shape)
    original, counts = policy.fold_gains(effects, held)
    expected, expected_counts = scalar_fold_reference(effects, held)
    assert original.shape == (24, 2, 3)
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(original, expected)
    changed = effects.copy()
    changed[:, held] += 900
    changed[:, :, :, held] += 700
    for b in range(4):
        changed[:, b, :, b] += 500
    actual, _ = policy.fold_gains(changed, held)
    train = np.repeat(np.arange(4) != held, 6)
    np.testing.assert_array_equal(actual[train], original[train])
    np.testing.assert_array_equal(actual[~train], original[~train] + 700)


def test_kernel_and_multioutput_fit_use_training_center():
    rng = np.random.default_rng(10)
    x = rng.normal(size=(8, 4))
    train, test = np.arange(6), np.arange(6, 8)
    k, z, scale = policy.center_kernel(x @ x.T, train, test)
    centered = x - x[train].mean(axis=0)
    np.testing.assert_allclose(scale, np.square(centered[train]).sum(axis=1).mean())
    np.testing.assert_allclose(k, centered[train] @ centered[train].T / scale)
    np.testing.assert_allclose(z, centered[test] @ centered[train].T / scale)
    labels = policy.project(rng.normal(size=(6, 2, 3)))
    intercept = labels.mean(axis=0)
    prediction = policy.fit_design({'P': (k, z, scale)}, 'P', labels, intercept)
    for task, action in np.ndindex(2, 3):
        column = labels[:, task, action] - intercept[task, action]
        expected = intercept[task, action] + z @ np.linalg.solve(k + 10 * np.eye(6), column)
        np.testing.assert_allclose(prediction[:, task, action], expected)


def test_oof_policy_axes_and_csv_schema(tmp_path):
    rng = np.random.default_rng(11)
    blocks, samples, kinds = 4, 2, policy.KINDS
    size, tasks = blocks * kinds * samples, len(policy.TASKS)
    block = np.repeat(np.arange(blocks), kinds * samples)
    kind = np.tile(np.repeat(np.arange(kinds), samples), blocks)
    sample = np.tile(np.arange(samples), blocks * kinds)
    views = {name: rng.normal(size=(size, 20)) for name in 'PHSAR'}
    effects = rng.integers(-100, 100, size=(tasks, blocks, kinds, blocks, kinds, samples))
    result = policy.policies_oof(views, effects, block, kind)
    shape = (size, tasks, kinds)
    assert result['actual'].shape == shape
    assert result['pred'].shape == (len(policy.POLICIES), *shape)
    assert result['choice'].shape == result['gain'].shape == (len(policy.POLICIES), size, tasks)
    assert result['intercept'].shape == (blocks, tasks, kinds)
    assert result['source_counts'].shape == (blocks, blocks)
    for held in range(blocks):
        expected, counts = scalar_fold_reference(effects, held)
        np.testing.assert_array_equal(result['source_counts'][held], counts)
        np.testing.assert_array_equal(result['actual'][block == held], expected[block == held])
        np.testing.assert_allclose(result['intercept'][held], policy.project(expected[block != held]).mean(0))
    np.testing.assert_array_equal(result['choice'], result['pred'].argmax(axis=-1))
    np.testing.assert_array_equal(result['gain'], np.take_along_axis(
        result['actual'][None], result['choice'][..., None], axis=-1)[..., 0])

    matched = np.ones((blocks, samples), dtype=bool)
    target = dict(block=block, kind=kind, sample=sample, line=np.arange(size),
                  pos=np.full(size, 16), token=block, target=10 + block * samples + sample)
    identity = dict(tag='synthetic', lm='synthetic')
    raw = list(policy.raw_rows(identity, target, result, matched))
    stats = policy.score_blocks(result, matched)
    summary = list(policy.summary_rows(identity, stats, 'all', folds=True))
    contrasts = dict(B_minus_A=(1, 0), C_minus_A=(2, 0), C_minus_B=(2, 1))
    score_fields = [f'{prefix}_{action}' for prefix in ('actual', 'pred') for action in 'ABC']
    contrast_fields = [f'{prefix}_{name}' for prefix in ('actual', 'pred') for name in contrasts]
    raw_fields = ('tag lm group eta target_block kind triple line pos x y matched source_blocks '
                  'policy choice gain gain_minus_constant').split()
    summary_fields = ('tag lm subset target_block group eta policy n triples gain gain_minus_constant '
                      'rank_C_over_A choice_A choice_B choice_C').split()
    for name, rows, fields in (('raw', raw, raw_fields), ('summary', summary, summary_fields)):
        expected_keys = [*fields, *score_fields, *contrast_fields]
        assert all(list(row) == expected_keys for row in rows)
        path = tmp_path / f'{name}.csv'
        policy.lex_report.write_csv(path, rows)
        with path.open(newline='') as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames == expected_keys
            written = list(reader)
        assert len(written) == len(rows)
        for row in written:
            for prefix in ('actual', 'pred'):
                values = [float(row[f'{prefix}_{action}']) for action in 'ABC']
                for contrast, (right, left) in contrasts.items():
                    assert float(row[f'{prefix}_{contrast}']) == pytest.approx(values[right] - values[left])


def test_target_block_disjointness_is_on_y():
    def split(start):
        return dict(token=np.repeat([1, 2], 3), target=np.repeat([start, start + 1], 3))
    selection = {name: split(10 + 2 * i) for i, name in enumerate(policy.lex_triples.SPLITS)}
    policy.verify_target_ids(selection, 2, 1)
    selection['source']['target'][3:] = 10
    with pytest.raises(AssertionError, match='Target token reused'):
        policy.verify_target_ids(selection, 2, 1)


def test_block_resampling_uses_retained_document_counts():
    draws = np.array([[0, 1], [1, 1], [0, 0], [0, 2], [2, 2]])
    lo, hi, support = policy.paired_interval(np.array([3., 12., 0.]), np.array([3, 6, 0]), draws)
    np.testing.assert_allclose([lo, hi], np.percentile([15 / 9, 2., 1., 1.], [2.5, 97.5]))
    assert support == 4
