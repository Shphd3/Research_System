"""Build two same-answer, single-exposure contrast panels from training rows."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from numba import njit
import numpy as np

from cue_layout import EOT, PROMPT, SEQ, TEST_PREFIX, TRAIN_ROWS, VOCAB
from history_panel import PARENT_END, find_slot, index_keys, pack, row_stages


EXPOSURE_ROWS = 38400
TEST_ROWS = 262144
PAIR_CAP = 8192


def split_stages(order, n_rows, cuts):
    p_end, a_end, b_end, c_start = cuts
    if not b_end <= c_start <= n_rows:
        raise ValueError('Test slice must be disjoint from the parent and exposure slices')
    stages = row_stages(order, n_rows, p_end, a_end, b_end)
    stages[order[c_start:]] = 3
    return stages


@njit(inline='always')
def key_at(row, p, gap):
    return pack(row[p - 2 - gap], row[p - 1 - gap], row[p])


@njit(boundscheck=True)
def seed_keys(train, buckets, stages, gap, exposure_rows):
    keys = np.empty(exposure_rows * (train.shape[1] - PROMPT), dtype=np.uint64)
    seen = np.zeros(len(buckets), dtype=np.int64)
    stamp, n = 0, 0
    for r in range(len(train)):
        if not 1 <= stages[r] <= 2:
            continue
        stamp += 1
        last_eot = -1
        row = train[r]
        for p in range(len(row)):
            y = row[p]
            if y == EOT:
                stamp += 1
                last_eot = p
                continue
            if p >= PROMPT and p - last_eot > PROMPT and seen[y] != stamp and buckets[y] >= 2:
                keys[n] = key_at(row, p, gap)
                n += 1
            seen[y] = stamp
    return keys[:n]


@njit(boundscheck=True)
def recount(train, buckets, stages, gap, table, index, nkeys):
    # An eligible key has exactly one saved continuation position. Any parent
    # hit or second continuation hit permanently disqualifies it.
    source = np.full(nkeys, -1, dtype=np.int64)
    width = train.shape[1]
    span = 2 + gap
    for r in range(len(train)):
        stage = stages[r]
        if not 0 <= stage <= 2:
            continue
        row = train[r]
        last_eot = -1
        for p in range(width):
            y = row[p]
            if y == EOT:
                last_eot = p
                continue
            if p < span or p - last_eot <= span or buckets[y] < 2:
                continue
            code = key_at(row, p, gap) + np.uint64(1)
            slot = find_slot(table, code)
            if table[slot] == code:
                i = index[slot]
                source[i] = r * width + p if stage != 0 and source[i] == -1 else -2
    return source


@njit
def document_before_row(train, r, cache):
    # Cache the latest physical EOT before the row, including through rows
    # outside P/A/B/C. -1 denotes the document at the start of the file.
    end = r
    width = train.shape[1]
    doc = -1
    while r > 0:
        if cache[r] != -2:
            doc = cache[r]
            break
        row = train[r - 1]
        for p in range(width - 1, -1, -1):
            if row[p] == EOT:
                doc = (r - 1) * width + p
                break
        if doc >= 0:
            break
        r -= 1
    cache[r:end + 1] = doc
    return doc


@njit(boundscheck=True)
def test_hits(train, buckets, stages, gap, prefix, table, index, source):
    width = train.shape[1]
    tests = np.full(len(source), -1, dtype=np.int64)
    source_docs = np.full(len(source), -2, dtype=np.int64)
    test_docs = np.empty(len(source), dtype=np.int64)
    row_docs = np.full(len(train), -2, dtype=np.int64)
    seen = np.zeros(len(buckets), dtype=np.int64)
    stamp = 0
    for r in range(len(train)):
        if stages[r] != 3:
            continue
        row = train[r]
        stamp += 1
        last_eot = -1
        for p in range(width):
            y = row[p]
            if y == EOT:
                stamp += 1
                last_eot = p
                continue
            first = seen[y] != stamp
            seen[y] = stamp
            if not first or p < prefix or p - last_eot <= prefix or buckets[y] < 2:
                continue
            code = key_at(row, p, gap) + np.uint64(1)
            slot = find_slot(table, code)
            if table[slot] != code:
                continue
            i = index[slot]
            if source[i] < 0 or tests[i] >= 0:
                continue
            sr, sp = divmod(source[i], width)
            source_row = train[sr]
            if gap == 1 and source_row[sp - 1] == row[p - 1]:
                continue
            if np.all(source_row[sp - PROMPT:sp] == row[p - PROMPT:p]):
                continue
            if source_docs[i] == -2:
                doc = -1
                for q in range(sp - 1, -1, -1):
                    if source_row[q] == EOT:
                        doc = sr * width + q
                        break
                source_docs[i] = doc if doc >= 0 else document_before_row(train, sr, row_docs)
            doc = r * width + last_eot if last_eot >= 0 else document_before_row(train, r, row_docs)
            if doc != source_docs[i]:
                tests[i] = r * width + p
                test_docs[i] = doc
    return tests, source_docs, test_docs


@njit
def greedy_pairs(a_hits, b_hits, answers, source_docs, test_docs, vocab, cap):
    # Keep a physical-order list of unused B hits for each answer. An
    # incompatible hit stays available for the next A.
    head = np.full(vocab, -1, dtype=np.int64)
    links = np.empty(len(b_hits), dtype=np.int64)
    for j in range(len(b_hits) - 1, -1, -1):
        y = answers[b_hits[j]]
        links[j] = head[y]
        head[y] = j
    limit = min(cap, len(a_hits), len(b_hits))
    pairs = np.empty((limit, 2), dtype=np.int64)
    n = 0
    for a in a_hits:
        if n == limit:
            break
        y = answers[a]
        sa, ta = source_docs[a], test_docs[a]
        prev, j = -1, head[y]
        while j >= 0:
            b = b_hits[j]
            sb, tb = source_docs[b], test_docs[b]
            if sa != sb and sa != tb and ta != sb and ta != tb:
                pairs[n, 0], pairs[n, 1] = a, b
                n += 1
                if prev < 0:
                    head[y] = links[j]
                else:
                    links[prev] = links[j]
                break
            prev, j = j, links[j]
    return pairs[:n]


def build_panel(train, buckets, stages, gap, *, test_prefix=TEST_PREFIX, cap=PAIR_CAP):
    started = perf_counter()
    exposure_rows = int(np.count_nonzero((stages == 1) | (stages == 2)))
    seeded = seed_keys(train, buckets, stages, gap, exposure_rows)
    candidates = len(seeded)
    keys = np.unique(seeded)
    unique_seeded = len(keys)
    del seeded
    table, index = index_keys(keys, 1 << (2 * len(keys)).bit_length())
    source = recount(train, buckets, stages, gap, table, index, len(keys))
    eligible = source >= 0
    eligible_count = int(np.count_nonzero(eligible))
    # Test lookup needs only the keys that survived the exact recount.
    keys, source = keys[eligible], source[eligible]
    del table, index, eligible
    table, index = index_keys(keys, 1 << (2 * len(keys)).bit_length())
    tests, source_docs, test_docs = test_hits(train, buckets, stages, gap, test_prefix, table, index, source)
    width = train.shape[1]
    hits = np.flatnonzero(tests >= 0)
    hits = hits[np.argsort(tests[hits])]
    hit_side = stages[source[hits] // width]
    a_hits, b_hits = hits[hit_side == 1], hits[hit_side == 2]
    answers = (keys & np.uint64(0xffff)).astype(np.uint16)
    pairs = greedy_pairs(a_hits, b_hits, answers, source_docs, test_docs, len(buckets), cap)
    source_row, source_pos = np.divmod(source[pairs], width)
    test_row, test_pos = np.divmod(tests[pairs], width)
    y = answers[pairs[:, 0]]
    bucket = buckets[y]
    panel = dict(source_row=source_row, source_pos=source_pos, source_doc=source_docs[pairs],
                 test_row=test_row, test_pos=test_pos, test_doc=test_docs[pairs], key=keys[pairs], y=y, bucket=bucket)
    rare = bucket >= 3
    return panel, dict(candidates=candidates, unique_seeded=unique_seeded, count_eligible=eligible_count,
                       test_hits=dict(A=len(a_hits), B=len(b_hits)),
                       pairs=len(pairs), unique_answers=int(np.unique(y).size), pairs_bucket_ge3=int(rare.sum()),
                       unique_answers_bucket_ge3=int(np.unique(y[rare]).size), seconds=perf_counter() - started)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'order', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    started = perf_counter()
    train_path, bucket_path = (args.data / name for name in ('train.bin', 'tok_bucket.npy'))
    raw = np.memmap(train_path, dtype='<u2', mode='r')
    n_rows, tail = divmod(len(raw), SEQ)
    if n_rows != TRAIN_ROWS:
        raise ValueError('train.bin does not contain the expected complete training rows')
    train = raw[:TRAIN_ROWS * SEQ].reshape(TRAIN_ROWS, SEQ)
    buckets = np.load(bucket_path, allow_pickle=False)
    if buckets.shape != (VOCAB,) or buckets.dtype.kind not in 'iu':
        raise ValueError('Expected one integer frequency bucket per vocabulary entry')
    order = np.load(args.order, mmap_mode='r', allow_pickle=False)
    a_end = PARENT_END + EXPOSURE_ROWS
    b_end = a_end + EXPOSURE_ROWS
    c_start = TRAIN_ROWS - TEST_ROWS
    stages = split_stages(order, TRAIN_ROWS, (PARENT_END, a_end, b_end, c_start))
    args.output.mkdir(parents=True, exist_ok=False)
    audits = {}
    for gap in (0, 1):
        panel, audit = build_panel(train, buckets, stages, gap)
        name = f'gap{gap}'
        with (args.output / f'{name}.npz').open('xb') as stream:
            np.savez_compressed(stream, **panel)
        audits[name] = audit
    summary = dict(train=str(train_path.resolve()), buckets=str(bucket_path.resolve()), order=str(args.order.resolve()),
                   train_shape=list(train.shape), order_shape=list(order.shape), bucket_shape=list(buckets.shape),
                   ignored_trailing_words=tail, order_slices=dict(P=[0, PARENT_END], A=[PARENT_END, a_end],
                                                                  B=[a_end, b_end], C=[c_start, TRAIN_ROWS]),
                   eot=EOT, initial_doc=-1, bucket_min=2, source_prefix=PROMPT, test_prefix=TEST_PREFIX,
                   pair_cap=PAIR_CAP, panels=audits, seconds=perf_counter() - started)
    with (args.output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
