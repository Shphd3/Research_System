"""Reconstruct a frozen DCLM/Gemma 16k benchmark from separate source shards."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import TextIOWrapper
from itertools import islice
import json
import os
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import zstandard


SEQ = 512
VOCAB = 16384
SOURCE_VOCAB = 262144
VAL_SEQUENCES = 2048
RANKS = 16
BATCH = 1024
FREQUENCY_CUTS = (0.50, 0.80, 0.95, 0.99)
DOC_INDEX_DTYPE = np.dtype([('source', '<i4'), ('line', '<i8'), ('sha256', 'V32')])


def file_hash(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def iter_records(paths):
    for source, path in enumerate(paths):
        with path.open('rb') as compressed:
            with zstandard.ZstdDecompressor().stream_reader(compressed) as raw:
                for line, payload in enumerate(TextIOWrapper(raw, encoding='utf-8')):
                    row = json.loads(payload)
                    value = row['text'][: 8 * SEQ]
                    yield source, line, value, row.get('url', '')


def collect(paths, tokenizer, seen, urls, *, doc_limit=None, token_limit=None):
    """Tokenize complete source records, sealing exact input duplicates across splits."""
    source = iter_records(paths)
    sequences = []
    index = []
    token_count = 0
    skipped = Counter()
    bos_id = tokenizer.token_to_id('<bos>')
    for chunk in iter(lambda: list(islice(source, BATCH)), []):
        texts = [row[2] for row in chunk]
        encoded = tokenizer.encode_batch(texts, add_special_tokens=True)
        for (shard, line, content, url), enc in zip(chunk, encoded):
            ids = enc.ids
            if len(ids) < 64 or ids[0] != bos_id:
                skipped['short_or_missing_bos'] += 1
                continue
            fingerprint = sha256(content.encode()).digest()
            url_id = sha256(url.encode()).digest() if isinstance(url, str) and url else None
            if fingerprint in seen or (url_id is not None and url_id in urls):
                skipped['duplicate_text_or_url'] += 1
                continue
            seen.add(fingerprint)
            if url_id is not None:
                urls.add(url_id)
            sequences.append(np.asarray(ids, dtype=np.int32))
            index.append((shard, line, fingerprint))
            token_count += len(ids)
            done = (doc_limit is not None and len(sequences) >= doc_limit) or (
                token_limit is not None and token_count >= token_limit
            )
            if done:
                source.close()
                return sequences, np.array(index, dtype=DOC_INDEX_DTYPE), dict(skipped)
    raise ValueError(f'Only {len(sequences):,} documents and {token_count:,} tokens available at {paths}')


def document_order(count):
    # Upstream writes one rank per stride, then shuffles concatenated rank files.
    rank_major = np.concatenate([np.arange(r, count, RANKS) for r in range(RANKS)])
    np.random.default_rng(0).shuffle(rank_major)
    return rank_major


def pack(sequences, remap, token_limit=None, *, preserve_doc_ids=False):
    order = document_order(len(sequences))
    source = np.concatenate([sequences[doc] for doc in order])
    size = token_limit if token_limit is not None else len(source) // SEQ * SEQ
    tokens = remap[source[:size]].reshape(-1, SEQ)
    if not preserve_doc_ids:
        return tokens, None, None
    lengths = np.array([len(sequences[doc]) for doc in order], dtype=np.int64)
    stop = np.cumsum(lengths).clip(max=size)
    start = np.concatenate(([0], stop[:-1]))
    boundaries = np.stack((start, stop, order), axis=1)
    boundaries = boundaries[boundaries[:, 0] < boundaries[:, 1]]
    doc_ids = np.repeat(order.astype(np.int32), stop - start).reshape(-1, SEQ)
    return tokens, doc_ids, boundaries


def buckets(frequency):
    order = np.argsort(-frequency)
    cumulative = np.cumsum(frequency[order]) / frequency.sum()
    result = np.empty(VOCAB, dtype=np.int64)
    # A type crossing a threshold enters the following bucket, as upstream.
    result[order] = np.searchsorted(FREQUENCY_CUTS, cumulative, side='left')
    return result


def prepare(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if set(args.train_shard) & set(args.val_shard):
        raise ValueError('Training and validation shards must be disjoint')
    inputs = [args.tokenizer, *args.train_shard, *args.val_shard]
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(lambda: {str(path): file_hash(path) for path in inputs})
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.enable_truncation(max_length=SEQ)
        seen, urls = set(), set()
        train, train_index, train_skips = collect(args.train_shard, tokenizer, seen, urls, doc_limit=args.train_docs)
        print(f'Tokenized {len(train):,} training documents', flush=True)
        val, val_index, val_skips = collect(args.val_shard, tokenizer, seen, urls,
                                           token_limit=VAL_SEQUENCES * SEQ + SEQ)
        print(f'Tokenized {len(val):,} validation documents', flush=True)
        source_frequency = np.bincount(np.concatenate(train), minlength=SOURCE_VOCAB)
        keep = np.argsort(-source_frequency)[:VOCAB - 1]
        if source_frequency[keep[-1]] == 0:
            raise ValueError(f'The training split needs at least {VOCAB - 1:,} seen tokenizer IDs')
        remap = np.zeros(SOURCE_VOCAB, dtype=np.uint16)
        remap[keep] = np.arange(1, VOCAB, dtype=np.uint16)
        train_array, _, _ = pack(train, remap)
        val_array, val_doc_ids, boundaries = pack(val, remap, token_limit=VAL_SEQUENCES * SEQ, preserve_doc_ids=True)
        train_frequency = np.bincount(train_array.reshape(-1), minlength=VOCAB)
        token_bucket = buckets(train_frequency)
        val_count = np.bincount(token_bucket[val_array[:, 1:]].reshape(-1), minlength=5)
        if not val_count[-1]:
            raise ValueError('No tail target in the held-out split')
        if np.intersect1d(train_index['sha256'], val_index['sha256']).size:
            raise ValueError('An exact text duplicate crossed the split')
        source_hashes = pending.result()
    if set(source_hashes[str(shard)] for shard in args.train_shard) & set(
        source_hashes[str(shard)] for shard in args.val_shard
    ):
        raise ValueError('Byte-identical training and validation shards')

    temp = args.output.with_name(f'{args.output.name}.preparing.{os.getpid()}')
    temp.mkdir(parents=True)
    arrays = {
        'train.npy': train_array, 'val.npy': val_array, 'tok_bucket.npy': token_bucket,
        'train_frequency.npy': train_frequency, 'token_remap.npy': remap,
        'val_doc_ids.npy': val_doc_ids, 'val_document_boundaries.npy': boundaries,
        'train_document_index.npy': train_index, 'val_document_index.npy': val_index,
    }
    for name, payload in arrays.items():
        np.save(temp / name, payload, allow_pickle=False)
    meta = {
        'dataset_lineage': 'Reconstructed DCLM sample using upstream Gemma vocabulary-reduction recipe',
        'upstream_commit': 'b4afee2a1c06f825197bf43f1b03447432534a6f',
        'tokenizer_path': str(args.tokenizer), 'tokenizer_bos': tokenizer.token_to_id('<bos>'),
        'tokenizer_sha256': source_hashes[str(args.tokenizer)],
        'train_sources': [str(path) for path in args.train_shard],
        'val_sources': [str(path) for path in args.val_shard], 'source_sha256': source_hashes,
        'vocab': VOCAB, 'seq': SEQ, 'unknown_id': 0, 'seed': 0, 'rank_major_stride': RANKS,
        'document_character_cap': SEQ * 8, 'document_min_tokens': 64,
        'train_docs': len(train), 'val_docs_collected': len(val), 'val_docs_exposed': len(boundaries),
        'train_skips': train_skips, 'val_skips': val_skips, 'cross_split_exact_text_duplicates': 0,
        'train_seqs': len(train_array), 'val_seqs': len(val_array), 'train_tokens': train_array.size,
        'val_tokens': val_array.size, 'coverage': float(1 - train_frequency[0] / train_frequency.sum()),
        'frequency_definition': 'Token occurrence count on the packed training split only (including position zero)',
        'frequency_mass_cuts': FREQUENCY_CUTS, 'bucket_sizes': np.bincount(token_bucket, minlength=5).tolist(),
        'val_targets_by_bucket': val_count.tolist(),
        'payload_sha256': {name: file_hash(temp / name) for name in arrays},
    }
    (temp / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
    if args.output.exists():
        raise FileExistsError(args.output)
    temp.rename(args.output)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-shard', type=Path, action='append', required=True)
    parser.add_argument('--val-shard', type=Path, action='append', required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-docs', type=int, default=160000)
    prepare(parser.parse_args())
