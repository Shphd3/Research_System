"""Seal the DCLM end-to-end continuation and its two independent held-out blocks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

import dclm_extra as extra


u, data_text = extra.u, extra.data_text
NAME = 'dclm_e2e'
RELATIVE = f'inputs/{NAME}'
PREVIOUS = 'inputs/dclm_extra'
PREVIOUS_ID = 'um1217_inputs_dclm_extra'
PREVIOUS_SHA = '6a097a169e9eddc83bc9049de8e84eb97f8552f131e337cfdb4fe0a5f013d46b'
PREVIOUS_ROWS = 303_970
TOTAL_ROWS = 648_034
BLOCKS = (
    ('e2e_train', (6, 7, 8, 9, 10, 11), 262_144, 121861),
    ('e2e_dev', (12,), 16_384, 121862),
    ('e2e_test', (13, 14, 15), 65_536, 121863),
)


def catalog_snapshot(path):
    content = path.read_bytes()
    return sha256(content).hexdigest(), json.loads(content)['assets']


def referenced_assets(records):
    return {asset['id']: asset for asset in records if asset['id'] in (PREVIOUS_ID, extra.RAW_ID)}


def read_previous(asset):
    identity = asset['identity']
    expected = u.ROOT / PREVIOUS / 'manifest.json'
    assert asset['id'] == PREVIOUS_ID
    assert identity['sha256'] == PREVIOUS_SHA, 'Unexpected dclm_extra manifest digest'
    assert Path(identity['manifest']).resolve() == expected.resolve(), 'Unexpected dclm_extra manifest path'
    path, manifest = extra.read_sealed(asset)
    assert (manifest['id'], manifest['kind'], manifest['train'], manifest['vocab'], manifest['span']) == (
        PREVIOUS_ID, 'natural', PREVIOUS_ROWS, 8192, 256)
    return path, manifest


def raw_inputs(raw_asset, previous, raw_records):
    location, = (item for item in raw_asset['locations'] if item['role'] == 'train_raw_global01')
    raw_root = Path(location['path']).resolve()
    folder = data_text.TRAIN[0].parent
    old_train = tuple(extra.shard_path(folder, n) for n in range(6))
    val = tuple(data_text.VAL)
    catalog_train, catalog_val = (tuple(Path(loc['path']) for loc in asset['locations'])
                                  for asset in raw_records[:2])
    assert tuple(data_text.TRAIN) == catalog_train == old_train[:3] and val == catalog_val
    assert folder.parent.resolve() == raw_root
    new_train = tuple(extra.shard_path(folder, n) for _, numbers, _, _ in BLOCKS for n in numbers)
    train = (*old_train, *new_train)
    canonical = tuple(path.resolve() for path in (*train, *val))
    assert len(set(canonical)) == len(canonical)
    assert all(path.resolve().is_relative_to(raw_root) for path in train)
    source = previous['source']
    original = source['original_raw_sha256']
    added = source['new_raw_sha256']
    assert original.keys() == {str(path) for path in (*old_train[:3], *val)}
    assert added.keys() == {str(path) for path in old_train[3:]}
    old_hashes = original | added
    u.check_files(raw_root, old_hashes)
    new_hashes = dict(zip(map(str, new_train), u.file_digests(new_train), strict=True))
    return folder, old_train, val, location, old_hashes, new_hashes


def scan_old_exclusions(paths, texts, urls):
    """Collect both keys independently, including records rejected on either key."""
    for path in paths:
        stream = data_text.lines(path)
        try:
            for raw in stream:
                obj = json.loads(raw)
                text = obj['text'].strip()[:2200]
                if len(text) >= 650:
                    texts.add(data_text.digest(text.encode()))
                url = obj.get('url')
                if isinstance(url, str) and url:
                    urls.add(data_text.digest(url.encode()))
        finally:
            stream.close()


def extract_blocks(old, manifest, folder, old_train, val):
    texts, tokens, identities, retained_urls = set(), set(), set(), set()
    previous = {split: extra.load_split(old, split, manifest[split]) for split in extra.SPLITS}
    for split, (rows, index) in previous.items():
        paths = old_train if split == 'train' else val
        indexed = {number: path.resolve() for number, path in enumerate(paths)}
        extra.verify_rows(rows, index, indexed, texts, tokens, identities)
        extra.verify_urls(index, indexed, retained_urls)

    seen, urls = set(), set()
    scan_old_exclusions((*old_train, *val), seen, urls)
    assert texts <= seen and retained_urls <= urls
    token_exclusions = tokens.copy()
    exclusions = dict(texts=len(seen), urls=len(urls), retained_urls=len(retained_urls), token_rows=len(tokens))
    tokenizer = data_text.Tokenizer.from_file(str(old / 'tokenizer.json'))
    assert tokenizer.get_vocab_size() == data_text.V == 8192 and data_text.T == 257
    blocks = [('previous', *previous['train'])]
    ledger = {}
    for name, numbers, count, seed in BLOCKS:
        paths = tuple(extra.shard_path(folder, number) for number in numbers)
        rows, index = extra.extract_block(paths, numbers, count, seed, tokenizer, seen, urls, token_exclusions)
        indexed = {number: path.resolve() for number, path in zip(numbers, paths, strict=True)}
        before = len(retained_urls)
        extra.verify_rows(rows, index, indexed, texts, tokens, identities)
        extra.verify_urls(index, indexed, retained_urls)
        blocks.append((name, rows, index))
        ledger[name] = dict(shards=list(numbers), rows=count, seed=seed, retained_urls=len(retained_urls) - before)
    assert tokens == token_exclusions
    assert len(texts) == len(tokens) == len(identities) == TOTAL_ROWS + manifest['dev'] + manifest['eval']
    uniqueness = dict(texts=len(texts), token_rows=len(tokens), row_ids=len(identities), retained_urls=len(retained_urls))
    return blocks, ledger, exclusions, uniqueness


def verify_ranges(ranges):
    expected = (('previous', PREVIOUS_ROWS), *((name, count) for name, _, count, _ in BLOCKS))
    assert list(ranges) == [name for name, _ in expected]
    cursor = 0
    for name, count in expected:
        row = ranges[name]
        assert (row['start'], row['stop']) == (cursor, cursor + count), name
        cursor += count
    assert cursor == TOTAL_ROWS


def prepare():
    out = u.ROOT / RELATIVE
    out.mkdir(exist_ok=False)
    receipt = out / 'access.json'
    flags = [part for asset_id in (PREVIOUS_ID, extra.RAW_ID) for part in ('--asset', asset_id)]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags,
                    '--output', str(receipt.resolve())], cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)

    catalog = u.REPO / 'assets/catalog.json'
    raw_catalog = data_text.K1 / 'source_assets_v2.catalog.json'
    catalog_sha, records = catalog_snapshot(catalog)
    raw_catalog_sha, raw_records = catalog_snapshot(raw_catalog)
    assets = referenced_assets(records)
    previous_path, manifest = read_previous(assets[PREVIOUS_ID])
    folder, old_train, val, location, old_hashes, new_hashes = raw_inputs(assets[extra.RAW_ID], manifest, raw_records)

    sources = (Path(__file__).resolve(), Path(extra.__file__).resolve(), Path(u.__file__).resolve(),
               Path(data_text.__file__).resolve(), Path(extra.util.__file__).resolve(),
               Path(__file__).with_name('test_dclm_extension.py').resolve(), u.REPO / 'tools/check_assets.py')
    snapshot = out / 'src'
    snapshot.mkdir()
    source_hashes = {path.name: u.sha(path) for path in sources}
    for path in sources:
        shutil.copyfile(path, snapshot / path.name)

    old = previous_path.parent
    blocks, ledger, exclusions, uniqueness = extract_blocks(old, manifest, folder, old_train, val)
    ranges = extra.write_train(out, blocks)
    verify_ranges(ranges)
    for name in extra.COPIES:
        shutil.copyfile(old / name, out / name)
    copied = {name: manifest['files'][name] for name in extra.COPIES}
    u.check_files(out, copied)
    u.check_files(snapshot, source_hashes)

    metadata = dict(id=u.registry_id(RELATIVE), kind='natural', train=TOTAL_ROWS, vocab=8192, span=256,
                    dev=manifest['dev'], eval=manifest['eval'], ranges=ranges, copied=copied, blocks=ledger,
                    exclusions=exclusions, uniqueness=uniqueness, snapshot_sha256=source_hashes,
                    tokenizers=data_text.tokenizers.__version__, command=[sys.executable, *sys.orig_argv[1:]],
                    source=dict(previous_manifest=str(previous_path), previous_manifest_sha256=PREVIOUS_SHA,
                                assets=assets, catalog=dict(path=str(catalog), sha256=catalog_sha),
                                raw_catalog=dict(path=str(raw_catalog), sha256=raw_catalog_sha, assets=raw_records[:2]),
                                raw_location=location, original_raw_sha256=old_hashes, new_raw_sha256=new_hashes,
                                access_sha256=receipt_sha))
    u.check_files(Path(location['path']).resolve(), old_hashes | new_hashes)
    assert u.sha(previous_path) == PREVIOUS_SHA
    u.check_files(old, manifest['files'])
    assert referenced_assets(catalog_snapshot(catalog)[1]) == assets
    assert catalog_snapshot(raw_catalog)[1][:2] == raw_records[:2]
    assert u.sha(receipt) == receipt_sha
    assert all(u.sha(path) == source_hashes[path.name] for path in sources)
    u.seal(out, metadata)
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=(NAME,))
    parser.parse_args(argv)
    return prepare()


if __name__ == '__main__':
    main()
