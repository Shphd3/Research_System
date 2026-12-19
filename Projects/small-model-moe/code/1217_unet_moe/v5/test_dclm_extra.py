import importlib
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def extra(monkeypatch):
    from hashlib import sha256

    universal = ModuleType('universal')
    universal.np = np
    universal.digest = lambda value: sha256(value.tobytes(order='C')).hexdigest()
    text = ModuleType('data_text')
    text.T = 257
    text.digest = lambda value: sha256(value).digest()
    for module in (universal, text, ModuleType('util')):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    spec = importlib.util.spec_from_file_location('dclm_extra', Path(__file__).with_name('dclm_extra.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def block(extra, values, shards, lines=None):
    rows = np.repeat(np.asarray(values, dtype=np.uint16)[:, None], extra.data_text.T, axis=1)
    index = np.empty(len(rows), dtype=extra.INDEX_DTYPE)
    index['shard'] = shards
    index['line'] = np.arange(len(rows)) if lines is None else lines
    index['text'] = [extra.data_text.digest(f'text-{value}'.encode()) for value in values]
    index['tokens'] = [extra.data_text.digest(row.tobytes()) for row in rows]
    return rows, index


@pytest.mark.parametrize('fault', ['row', 'text', 'tokens', 'bytes'])
def test_validate_rows_rejects_overlap_and_changed_bytes(extra, fault):
    old, old_idx = block(extra, [1], [0])
    new, new_idx = block(extra, [2], [1], [0])
    if fault == 'row':
        new_idx['shard'] = 0
    elif fault == 'text':
        new_idx['text'] = old_idx['text']
    elif fault == 'tokens':
        new[:] = old
        new_idx['tokens'] = old_idx['tokens']
    else:
        new[0, -1] = 7
    paths = {0: 'old-raw', 1: 'new-raw'}
    state = set(), set(), set()
    extra.verify_rows(old, old_idx, paths, *state)
    with pytest.raises(AssertionError):
        extra.verify_rows(new, new_idx, paths, *state)


def test_validate_rows_qualifies_actual_shard_keys(extra):
    train, train_idx = block(extra, [11, 12], [3, 4], [0, 0])
    test, test_idx = block(extra, [13], [5], [0])
    texts, tokens, identities = set(), set(), set()
    extra.verify_rows(train, train_idx, {3: 'raw-3', 4: 'raw-4'}, texts, tokens, identities)
    extra.verify_rows(test, test_idx, {5: 'raw-5'}, texts, tokens, identities)
    assert identities == {('raw-3', 0), ('raw-4', 0), ('raw-5', 0)}


@pytest.mark.parametrize('shard', [-1, 0, 4])
def test_validate_rows_rejects_shards_outside_split(extra, shard):
    rows, index = block(extra, [11], [shard])
    with pytest.raises(AssertionError):
        extra.verify_rows(rows, index, {5: 'raw-5'}, set(), set(), set())


def test_validate_retained_urls_across_raw_paths(extra, monkeypatch):
    data = {'old': dict(text='a' * 650, url='shared'), 'fresh': dict(text='b' * 650, url='shared')}

    def lines(path):
        yield json.dumps(data[path]).encode()

    monkeypatch.setattr(extra.data_text, 'lines', lines, raising=False)
    _, index = block(extra, [1], [0])
    index['text'] = extra.data_text.digest(data['old']['text'].encode())
    seen = set()
    extra.verify_urls(index, {0: 'old'}, seen)
    index['shard'] = 5
    index['text'] = extra.data_text.digest(data['fresh']['text'].encode())
    with pytest.raises(AssertionError, match='duplicate URL'):
        extra.verify_urls(index, {5: 'fresh'}, seen)


def test_extract_remaps_shards_and_shuffles_rows_and_index_together(extra, monkeypatch):
    tokenizer = object()
    seen, urls, seqs = set(), set(), set()
    train, train_idx = block(extra, [11, 12, 13], [0, 1, 1])
    test, test_idx = block(extra, [21, 22], [0, 0])

    closed = []

    def records(paths, used_texts, used_urls):
        assert used_texts is seen and used_urls is urls
        try:
            yield paths
        finally:
            closed.append(paths)

    def extract(generator, count, model, used_tokens):
        paths = next(generator)
        assert model is tokenizer and used_tokens is seqs
        rows, index = (train, train_idx) if len(paths) == 2 else (test, test_idx)
        assert len(rows) == count
        return rows.copy(), index.copy()

    monkeypatch.setattr(extra.data_text, 'records', records, raising=False)
    monkeypatch.setattr(extra.data_text, 'extract', extract, raising=False)
    for numbers, rows, index, seed in (((3, 4), train, train_idx, 121844), ((5,), test, test_idx, 121845)):
        paths = tuple(extra.shard_path(Path('/raw'), n) for n in numbers)
        got, got_idx = extra.extract_block(paths, numbers, len(rows), seed, tokenizer, seen, urls, seqs)
        assert closed[-1] == paths
        order = np.random.default_rng(seed).permutation(len(rows))
        np.testing.assert_array_equal(got, rows[order])
        np.testing.assert_array_equal(got_idx['shard'], np.asarray(numbers)[index['shard'][order]])
        for field in ('line', 'text', 'tokens'):
            np.testing.assert_array_equal(got_idx[field], index[field][order])


def test_written_ranges_preserve_original_order_and_byte_digests(extra, tmp_path):
    blocks = [('original_train', *block(extra, [4, 2, 3], [0, 1, 2])),
              ('fresh_train', *block(extra, [8, 7], [4, 3])),
              ('fresh_test', *block(extra, [9], [5]))]
    ranges = extra.write_train(tmp_path, blocks)
    assert [(value['start'], value['stop']) for value in ranges.values()] == [(0, 3), (3, 5), (5, 6)]
    rows, index = extra.load_split(tmp_path, 'train', 6)
    np.testing.assert_array_equal(rows[:, 0], [4, 2, 3, 8, 7, 9])
    np.testing.assert_array_equal(index['shard'], [0, 1, 2, 4, 3, 5])
    for name, original_rows, original_index in blocks:
        record = ranges[name]
        part = slice(record['start'], record['stop'])
        assert record['rows_sha256'] == extra.u.digest(rows[part]) == extra.u.digest(original_rows)
        assert record['index_sha256'] == extra.u.digest(index[part]) == extra.u.digest(original_index)
