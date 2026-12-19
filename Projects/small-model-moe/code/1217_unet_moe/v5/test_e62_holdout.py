from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

import e62_compare as compare
import e62_holdout as holdout
import e62_strength as strength
from e62_run import panel_metrics


def test_extract_starts_after_first_eos_at_fixed_offset():
    tokens = np.array([holdout.EOS, 22, 23, holdout.EOS, 31, holdout.EOS, 33], dtype=np.uint32)
    raw, start, stop = holdout.extract(tokens, 2, 3)
    assert (start, stop) == (4, 7) and np.shares_memory(raw, tokens)
    assert raw.tolist() == [31, holdout.EOS, 33]
    with pytest.raises(ValueError, match='No EOS'):
        holdout.extract(tokens, 6, 1)
    with pytest.raises(AssertionError, match='Incomplete window'):
        holdout.extract(tokens, 2, 4)


def test_masks_use_the_current_row_prefix_and_include_current_input():
    raw = np.array([0, 2, 2, 1, 2, 1, 2], dtype=np.uint32)
    ranks = np.array([500, 10000, 10001])
    words = holdout.word_classes(raw, ranks, (2, 3))
    assert words.tolist() == [[2, 2, 1], [2, 1, 2]]
    assert holdout.word_classes(np.array([2, 0]), ranks, (1, 1)).item() == 0
    masks = holdout.bucket_masks(raw, words)
    assert masks['tail_first'].tolist() == [[True, False, False], [True, False, False]]
    assert masks['tail_seen'].tolist() == [[False, True, False], [False, False, True]]
    np.testing.assert_array_equal(masks['tail'], masks['tail_first'] | masks['tail_seen'])
    np.testing.assert_array_equal(masks['all'], masks['common'] | masks['middle'] | masks['tail'])


def test_strength_scopes_restore_original_function_and_keep_eval():
    model = SimpleNamespace(training=False)

    def exact(*, cue, alpha_scale):
        assert not model.training
        return cue, .5 * alpha_scale

    def soft(attention, *, training):
        assert not model.training
        return attention, .5 if training else .25

    api = SimpleNamespace(recall_read=exact, mix_soft_read=soft)
    for condition in ('exact_half', 'exact_full', 'soft_half', 'soft_full'):
        with pytest.raises(RuntimeError, match='leave scope'):
            with holdout.read_scope(api, condition, strength.read_scope):
                actual = (api.recall_read(cue=7, alpha_scale=.5) if condition.startswith('exact') else
                          api.mix_soft_read(7, training=model.training))
                assert actual == (7, .5 if condition.endswith('full') else .25)
                raise RuntimeError('leave scope')
        assert api.recall_read is exact and api.mix_soft_read is soft and not model.training


def test_bootstrap_uses_contiguous_units_and_token_denominators():
    counts = np.zeros((4, len(compare.BUCKETS)), dtype=int)
    counts[:, 0] = [2, 2, 2, 2]
    counts[:, -1] = [0, 1, 0, 2]
    baseline = 2. * counts
    sums = dict.fromkeys(holdout.CONDITIONS, baseline)
    sums['soft_full'] = baseline.copy()
    sums['soft_full'][:, -1] += [0., 2., 0., -2.]
    weights = np.array([[2., 0.], [1., 1.], [0., 2.]])
    result = list(holdout.aggregate_rows(compare, sums, counts, weights, unit=2))
    assert len(result) == len(set(holdout.PAIRS)) * len(compare.BUCKETS)
    row, = (r for r in result if (r['run'], r['reference'], r['bucket']) == ('soft_full', 'exact_full', 'tail_seen'))
    assert (row['n'], row['n_sequences'], row['bootstrap_units'], row['draws']) == (3, 4, 2, 3)
    assert row['run_nll'] == row['reference_nll'] == 2. and row['delta_nats'] == 0.
    assert row['delta_nats_lower_95'] == pytest.approx(-.95)
    assert row['delta_nats_upper_95'] == pytest.approx(1.9)
    empty = next(r for r in result if r['bucket'] == 'common')
    assert empty['n'] == 0 and empty['delta_nats'] is None and empty['zero_denominator_draws'] == 3
    blocks = holdout.block_rows(compare, sums, counts, block=2)
    assert [(r['first_seq_id'], r['n'], r['delta_nats']) for r in blocks
            if (r['run'], r['reference'], r['bucket']) == ('soft_full', 'exact_full', 'tail_seen')] == [
                (0, 1, 2.), (2, 2, -1.)]


def test_resume_rejects_sealed_binding_gap_duplicate_and_bad_payload(tmp_path):
    def save(path, value):
        path.write_text(json.dumps(value))

    def read(path):
        return json.loads(path.read_text())

    u = SimpleNamespace(save=save, read=read, sha=lambda path: sha256(path.read_bytes()).hexdigest())
    out = tmp_path / 'run'
    out.mkdir()
    directory = out / 'blocks'
    directory.mkdir()
    settings = dict(input_sha256='one', model_sha256='two', code_sha256='three', batch=2)
    save(out / 'settings.json', settings)
    holdout.check_resume(out, settings, read)
    with pytest.raises(AssertionError, match='binding changed'):
        holdout.check_resume(out, dict(settings, batch=1), read)
    plan = [('start', 0), ('start', 2), ('native', 0)]
    folder = directory / holdout.block_name('start', 0)
    ids = np.arange(2, dtype=np.int64)
    loss = np.ones((2, 2), dtype=np.float32)
    masks = dict(all=np.ones_like(loss, dtype=bool))
    metrics = panel_metrics(loss, masks)
    receipt = holdout.publish_block(u, folder, 'binding', 'start', ids, loss, metrics, .5)
    result, restored = holdout.read_block(u, panel_metrics, folder, 'binding', 'start', ids, masks)
    np.testing.assert_array_equal(result, loss)
    assert restored == receipt and holdout.check_prefix(directory, plan) == 1
    with pytest.raises(AssertionError):
        holdout.publish_block(u, folder, 'binding', 'start', ids, loss, metrics, .5)
    with pytest.raises(AssertionError):
        holdout.read_block(u, panel_metrics, folder, 'binding', 'start', ids[::-1], masks)
    (directory / holdout.block_name('native', 0)).mkdir()
    with pytest.raises(AssertionError, match='unique prefix'):
        holdout.check_prefix(directory, plan)
    with (folder / 'loss.npz').open('ab') as handle:
        handle.write(b'corrupt')
    with pytest.raises(AssertionError):
        holdout.read_block(u, panel_metrics, folder, 'binding', 'start', ids, masks)
    save(out / 'manifest.json', {})
    with pytest.raises(AssertionError, match='sealed'):
        holdout.check_resume(out, settings, read)
