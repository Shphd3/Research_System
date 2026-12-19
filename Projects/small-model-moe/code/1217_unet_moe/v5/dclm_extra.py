"""Seal disjoint DCLM continuation blocks with the frozen tokenizer and population."""
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import universal as u
import data_text
import util


np = u.np
OLD_ID = 'um1217_inputs_dclm'
TEXT_ID = 'ce1216_text'
RAW_ID = 'dclm_gpt2_loop_exp1_source_20261205'
OLD_ROWS = 205_666
BLOCKS = (('fresh_train', (3, 4), 65_536, 121844), ('fresh_test', (5,), 32_768, 121845))
SPLITS = ('train', 'dev', 'eval')
COPIES = ('dev.npy', 'dev_index.npy', 'eval.npy', 'eval_index.npy', 'counts.npy', 'groups.npy', 'tokenizer.json')
INDEX_DTYPE = np.dtype([('shard', '<i4'), ('line', '<i4'), ('text', 'V32'), ('tokens', 'V32')])


def shard_path(folder, number):
    return folder / f'shard_{number:08d}_processed.jsonl.zst'


def read_sealed(asset):
    identity = asset['identity']
    path = Path(identity['manifest'])
    assert u.sha(path) == identity['sha256'], asset['id']
    manifest = u.read(path)
    assert len(manifest['files']) == identity['files'], asset['id']
    u.check_files(path.parent, manifest['files'])
    return path, manifest


def load_split(folder, split, count):
    rows = np.load(folder / f'{split}.npy', mmap_mode='r', allow_pickle=False)
    index = np.load(folder / f'{split}_index.npy', mmap_mode='r', allow_pickle=False)
    assert rows.dtype == np.uint16 and rows.shape == (count, data_text.T), split
    assert index.dtype == INDEX_DTYPE and index.shape == (count,), split
    return rows, index


def verify_rows(rows, index, paths, texts, tokens, identities):
    """Check digests against actual token bytes and qualify line IDs by raw path."""
    for row, entry in zip(rows, index, strict=True):
        shard, line = int(entry['shard']), int(entry['line'])
        assert shard in paths and line >= 0, (shard, line)
        identity = paths[shard], line
        text = bytes(entry['text'])
        token = data_text.digest(row.tobytes())
        assert token == bytes(entry['tokens']), ('token digest', identity)
        assert identity not in identities, ('duplicate row', identity)
        assert text not in texts, ('duplicate text', identity)
        assert token not in tokens, ('duplicate tokens', identity)
        identities.add(identity)
        texts.add(text)
        tokens.add(token)


def verify_urls(index, paths, urls):
    """Check URLs and text hashes at the exact retained raw line numbers."""
    by_shard = defaultdict(dict)
    for entry in index:
        by_shard[int(entry['shard'])][int(entry['line'])] = bytes(entry['text'])
    for shard, entries in by_shard.items():
        path = paths[shard]
        with_lines = data_text.lines(path)
        try:
            for line, raw in enumerate(with_lines):
                if line not in entries:
                    continue
                obj = json.loads(raw)
                text = obj['text'].strip()[:2200]
                assert len(text) >= 650 and data_text.digest(text.encode()) == entries.pop(line), (path, line)
                url = obj.get('url')
                if isinstance(url, str) and url:
                    digest = data_text.digest(url.encode())
                    assert digest not in urls, ('duplicate URL', path, line)
                    urls.add(digest)
                if not entries:
                    break
        finally:
            with_lines.close()
        assert not entries, ('missing raw lines', path)


def extract_block(paths, numbers, count, seed, tokenizer, seen, urls, seqs):
    records = data_text.records(paths, seen, urls)
    try:
        rows, index = data_text.extract(records, count, tokenizer, seqs)
    finally:
        records.close()
    assert rows.shape == (count, data_text.T) and rows.dtype == np.uint16
    assert index.shape == (count,) and index.dtype == INDEX_DTYPE
    local_shards = index['shard']
    assert ((0 <= local_shards) & (local_shards < len(numbers))).all()
    index['shard'] = np.asarray(numbers)[local_shards]
    order = np.random.default_rng(seed).permutation(count)
    return rows[order], index[order]


def write_train(out, blocks):
    """Write one contiguous array pair, then verify each persisted row range."""
    total = sum(len(rows) for _, rows, _ in blocks)
    train = np.lib.format.open_memmap(out / 'train.npy', mode='w+', dtype=np.uint16,
                                      shape=(total, data_text.T))
    ids = np.lib.format.open_memmap(out / 'train_index.npy', mode='w+', dtype=INDEX_DTYPE, shape=(total,))
    ranges, cursor = {}, 0
    for name, rows, index in blocks:
        end = cursor + len(rows)
        train[cursor:end] = rows
        ids[cursor:end] = index
        ranges[name] = dict(start=cursor, stop=end, rows_sha256=u.digest(rows), index_sha256=u.digest(index))
        cursor = end
    train.flush()
    ids.flush()
    del train, ids
    train, ids = load_split(out, 'train', total)
    for name, bounds in ranges.items():
        part = slice(bounds['start'], bounds['stop'])
        assert u.digest(train[part]) == bounds['rows_sha256'], name
        assert u.digest(ids[part]) == bounds['index_sha256'], name
    return ranges


def prepare(name):
    assert name.isidentifier()
    rel = 'inputs/' + name
    out = u.ROOT / rel
    out.mkdir(exist_ok=False)
    receipt = out / 'access.json'
    asset_ids = (OLD_ID, TEXT_ID, RAW_ID)
    flags = [value for key in asset_ids for value in ('--asset', key)]
    print('Checking registered assets', flush=True)
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags,
                    '--output', str(receipt.resolve())], cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    catalog_path = u.REPO / 'assets/catalog.json'
    catalog_sha = u.sha(catalog_path)
    raw_catalog_path = data_text.K1 / 'source_assets_v2.catalog.json'
    raw_catalog_sha = u.sha(raw_catalog_path)
    print('Verifying sealed inputs and raw shard hashes', flush=True)
    assets = {asset['id']: asset for asset in u.read(catalog_path)['assets']}
    old_path, old_meta = read_sealed(assets[OLD_ID])
    text_path, text_meta = read_sealed(assets[TEXT_ID])
    old = u.ROOT / 'inputs/dclm'
    assert old_path.resolve() == (old / 'manifest.json').resolve() and old_meta['id'] == OLD_ID
    assert (old_meta['kind'], old_meta['train'], old_meta['span'], old_meta['vocab']) == (
        'natural', OLD_ROWS, data_text.T - 1, data_text.V)
    source = u.read(old / 'source.json')
    assert Path(source['root']).resolve() == text_path.parent.resolve()
    assert source['manifest'] == assets[TEXT_ID]['identity']['sha256']
    assert all(old_meta['files'][file] == text_meta['files'][file] for file in COPIES)

    raw_location, = (location for location in assets[RAW_ID]['locations']
                     if location['role'] == 'train_raw_global01')
    raw_root = Path(raw_location['path']).resolve()
    folder = data_text.TRAIN[0].parent
    old_train = tuple(shard_path(folder, n) for n in range(3))
    assert tuple(data_text.TRAIN) == old_train and folder.parent.resolve() == raw_root
    val = tuple(data_text.VAL)
    raw_old = {str(path): text_meta['digests'][str(path)] for path in (*old_train, *val)}
    fresh = tuple(shard_path(folder, n) for _, numbers, _, _ in BLOCKS for n in numbers)
    canonical = tuple(path.resolve() for path in (*old_train, *val, *fresh))
    assert len(set(canonical)) == len(canonical)
    assert all(path.resolve().is_relative_to(raw_root) for path in (*old_train, *fresh))
    u.check_files(raw_root, raw_old)
    raw_new = {str(path): u.sha(path) for path in fresh}

    sources = (Path(__file__), Path(u.__file__), Path(data_text.__file__), Path(util.__file__))
    snapshot = out / 'src'
    snapshot.mkdir()
    source_hashes = {path.name: u.sha(path) for path in sources}
    for path in sources:
        shutil.copyfile(path, snapshot / path.name)
    u.check_files(snapshot, source_hashes)
    preparation_sources = {}
    for filename in ('data_text.py', 'util.py'):
        archived_sha = text_meta['files'][filename]
        imported_sha = source_hashes[filename]
        preparation_sources[filename] = dict(archived_sha256=archived_sha, imported_sha256=imported_sha,
                                             matches_archive=imported_sha == archived_sha)

    print('Auditing retained DCLM rows', flush=True)
    old_splits = {split: load_split(old, split, old_meta[split]) for split in SPLITS}
    texts, tokens, identities, retained_urls = set(), set(), set(), set()
    for split, (rows, index) in old_splits.items():
        paths = old_train if split == 'train' else val
        indexed_paths = {shard: path.resolve() for shard, path in enumerate(paths)}
        verify_rows(rows, index, indexed_paths, texts, tokens, identities)
        verify_urls(index, indexed_paths, retained_urls)
    old_url_count = len(retained_urls)
    seen, urls = set(), set()
    print('Scanning original shards for exclusions', flush=True)
    deque(data_text.records((*old_train, *val), seen, urls), maxlen=0)
    seen.update(texts)
    urls.update(retained_urls)
    seqs = tokens.copy()
    exclusions = dict(texts=len(seen), urls=len(urls), token_rows=len(seqs), retained_urls=old_url_count)
    tokenizer = data_text.Tokenizer.from_file(str(old / 'tokenizer.json'))
    assert tokenizer.get_vocab_size() == data_text.V == 8192

    blocks = [('original_train', *old_splits['train'])]
    ledger = {}
    for block, shard_numbers, count, seed in BLOCKS:
        print(f'Extracting and auditing {block}', flush=True)
        paths = tuple(shard_path(folder, n) for n in shard_numbers)
        rows, index = extract_block(paths, shard_numbers, count, seed, tokenizer, seen, urls, seqs)
        indexed_paths = {n: path.resolve() for n, path in zip(shard_numbers, paths, strict=True)}
        url_count = len(retained_urls)
        verify_rows(rows, index, indexed_paths, texts, tokens, identities)
        verify_urls(index, indexed_paths, retained_urls)
        blocks.append((block, rows, index))
        ledger[block] = dict(seed=seed, rows=count, shards=list(shard_numbers), urls=len(retained_urls) - url_count)
    assert seqs == tokens
    assert len(texts) == len(tokens) == len(identities) == sum(old_meta[split] for split in SPLITS) + sum(
        block['rows'] for block in ledger.values())

    print('Writing and verifying continuation arrays', flush=True)
    ranges = write_train(out, blocks)
    for file in COPIES:
        shutil.copyfile(old / file, out / file)
    copied = {file: old_meta['files'][file] for file in COPIES}
    u.check_files(out, copied)
    metadata = dict(id=u.registry_id(rel), kind='natural', vocab=old_meta['vocab'], span=old_meta['span'],
                    train=ranges['fresh_test']['stop'], dev=old_meta['dev'], eval=old_meta['eval'],
                    source=dict(original=assets[OLD_ID]['identity'], text=assets[TEXT_ID]['identity'],
                                original_source=source, original_source_sha256=old_meta['files']['source.json'],
                                raw_asset=RAW_ID, raw_location=raw_location, catalog_sha256=catalog_sha,
                                raw_catalog=dict(path=str(raw_catalog_path), sha256=raw_catalog_sha),
                                preparation_sources=preparation_sources,
                                original_raw_sha256=raw_old, new_raw_sha256=raw_new, access_sha256=receipt_sha),
                    ranges=ranges, copied=copied, blocks=ledger, exclusions=exclusions,
                    uniqueness=dict(texts=len(texts), token_rows=len(tokens), row_ids=len(identities),
                                    retained_urls=len(retained_urls)),
                    snapshot_sha256=source_hashes, tokenizers=data_text.tokenizers.__version__,
                    command=[sys.executable, *sys.orig_argv[1:]])
    assert u.sha(raw_catalog_path) == raw_catalog_sha, raw_catalog_path
    print('Sealing output and rechecking inputs', flush=True)
    u.seal(out, metadata)
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    u.check_files(raw_root, raw_old | raw_new)
    for path, manifest, key in ((old_path, old_meta, OLD_ID), (text_path, text_meta, TEXT_ID)):
        assert u.sha(path) == assets[key]['identity']['sha256'], key
        u.check_files(path.parent, manifest['files'])
    assert u.sha(catalog_path) == catalog_sha and u.sha(receipt) == receipt_sha
    assert u.sha(raw_catalog_path) == raw_catalog_sha, raw_catalog_path
    assert all(u.sha(path) == source_hashes[path.name] for path in sources)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    return prepare(parser.parse_args(argv).name)


if __name__ == '__main__':
    main()
