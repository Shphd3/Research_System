"""Build the fixed low-exposure V7 validation panel from exact BPE trigrams."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from numba import njit
import numpy as np

from cue_layout import EOT, PROMPT, SEQ, TRAIN_ROWS, VOCAB


VAL_START, VAL_STOP = 1024, 2048
PARENT_END = 26200 * 128
EARLY_END = PARENT_END + 100 * 128
LATE_END = PARENT_END + 300 * 128
POSITION_BIN = 256
GROUPS = ('new', 'old', 'unseen')


@njit(inline='always')
def pack(a, b, y):
    return (np.uint64(a) << np.uint64(32)) | (np.uint64(b) << np.uint64(16)) | np.uint64(y)


def row_stages(order, n_rows, parent_end, early_end, late_end):
    if order.shape != (n_rows,) or order.dtype != np.int64 or order.min() < 0 or order.max() >= n_rows:
        raise ValueError('Order must be a full int64 permutation of complete training rows')
    if not np.all(np.bincount(order, minlength=n_rows) == 1):
        raise ValueError('Order contains a duplicate or missing training row')
    assert 0 <= parent_end <= early_end <= late_end <= n_rows
    stages = np.full(n_rows, -1, dtype=np.int8)
    for stage, (start, stop) in enumerate(zip((0, parent_end, early_end), (parent_end, early_end, late_end))):
        stages[order[start:stop]] = stage
    return stages


@njit(boundscheck=True)
def candidate_positions(val, buckets):
    size = val.size
    rows = np.empty(size, dtype=np.int32)
    positions = np.empty(size, dtype=np.int16)
    keys = np.empty(size, dtype=np.uint64)
    seen = np.zeros(len(buckets), dtype=np.int32)
    stamp, n = 0, 0
    for r in range(val.shape[0]):
        stamp += 1
        last_eot = -1
        for p in range(val.shape[1]):
            y = val[r, p]
            if y == EOT:
                stamp += 1
                last_eot = p
                continue
            if p >= PROMPT and p - last_eot > PROMPT and seen[y] != stamp and buckets[y] >= 2:
                rows[n], positions[n] = r, p
                keys[n] = pack(val[r, p - 2], val[r, p - 1], y)
                n += 1
            seen[y] = stamp
    return rows[:n], positions[:n], keys[:n]


def validation_candidates(val, buckets):
    rows, positions, keys = candidate_positions(val, buckets)
    _, first = np.unique(keys, return_index=True)
    first.sort()
    return rows[first], positions[first], keys[first], len(keys)


@njit(inline='always')
def hash_slot(code, mask):
    h = (code ^ (code >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return np.int64((h ^ (h >> np.uint64(31))) & np.uint64(mask))


@njit(inline='always')
def find_slot(table, code):
    mask = len(table) - 1
    slot = hash_slot(code, mask)
    while table[slot] != 0 and table[slot] != code:
        slot = (slot + 1) & mask
    return slot


@njit
def index_keys(keys, capacity):
    table = np.zeros(capacity, dtype=np.uint64)
    index = np.empty(capacity, dtype=np.int32)
    for i in range(len(keys)):
        code = keys[i] + np.uint64(1)
        slot = find_slot(table, code)
        table[slot], index[slot] = code, i
    return table, index


@njit(boundscheck=True)
def scan(train, stages, buckets, table, index, nkeys):
    counts = np.zeros((nkeys, 3), dtype=np.int64)
    hit_rows = np.full((nkeys, 3), -1, dtype=np.int32)
    hit_positions = np.full((nkeys, 3), -1, dtype=np.int16)
    for r in range(train.shape[0]):
        stage = stages[r]
        if stage < 0:
            continue
        for p in range(2, train.shape[1]):
            y = train[r, p]
            if y == EOT or buckets[y] < 2:
                continue
            a, b = train[r, p - 2], train[r, p - 1]
            if a == EOT or b == EOT:
                continue
            code = pack(a, b, y) + np.uint64(1)
            slot = find_slot(table, code)
            if table[slot] == 0:
                continue
            i = index[slot]
            total = counts[i, 0] + counts[i, 1] + counts[i, 2]
            if total < 3:
                hit_rows[i, total] = r
                hit_positions[i, total] = p
            counts[i, stage] += 1
    return counts, hit_rows, hit_positions


@njit
def duplicate_prompts(train, val, rows, positions, hit_rows, hit_positions, eligible):
    exact = np.zeros(len(rows), dtype=np.bool_)
    short = np.zeros(len(rows), dtype=np.bool_)
    for i in np.flatnonzero(eligible):
        val_start = positions[i] - PROMPT
        for j in range(3):
            tr, tp = hit_rows[i, j], hit_positions[i, j]
            if tr < 0:
                break
            if tp < PROMPT:
                short[i] = True
                continue
            equal = True
            for k in range(PROMPT + 1):
                if train[tr, tp - PROMPT + k] != val[rows[i], val_start + k]:
                    equal = False
                    break
            exact[i] |= equal
    return exact, short


@njit
def match_controls(rows, positions, exposed, unseen, starts, stops):
    controls = np.full(len(rows), -1, dtype=np.int64)
    for i in range(len(exposed)):
        src = exposed[i]
        best = -1
        best_key = (2, 0, 0, 0)
        for j in range(starts[i], stops[i]):
            dst = unseen[j]
            if rows[src] == rows[dst]:
                continue
            key = (int(positions[src] // POSITION_BIN != positions[dst] // POSITION_BIN),
                   abs(int(positions[src]) - int(positions[dst])), int(rows[dst]), int(positions[dst]))
            if key < best_key:
                best, best_key = dst, key
        controls[src] = best
    return controls


def controls_for(rows, positions, answers, group):
    unseen = np.flatnonzero(group == 'unseen')
    unseen = unseen[np.argsort(answers[unseen], kind='stable')]
    exposed = np.flatnonzero(group != 'unseen')
    ordered = answers[unseen]
    return match_controls(rows, positions, exposed, unseen,
                          np.searchsorted(ordered, answers[exposed], side='left'),
                          np.searchsorted(ordered, answers[exposed], side='right'))


def build_panel(train, val, buckets, stages, val_start):
    rows, positions, keys, candidates = validation_candidates(val, buckets)
    capacity = 1 << (2 * len(keys)).bit_length()
    table, index = index_keys(keys, capacity)
    counts, hit_rows, hit_positions = scan(train, stages, buckets, table, index, len(keys))
    parent, early, late = counts.T
    continuation = early + late
    total = parent + continuation
    new = (parent == 0) & (continuation >= 1) & (continuation <= 3)
    old = (parent >= 1) & (parent <= 3) & (continuation == 0)
    unseen = total == 0
    eligible = new | old | unseen
    exact, short = duplicate_prompts(train, val, rows, positions, hit_rows, hit_positions, new | old)
    keep = eligible & ~(exact | short)
    group = np.select((new[keep], old[keep]), ('new', 'old'), default='unseen')
    rows, positions, keys = rows[keep], positions[keep], keys[keep]
    a, b, y = (val[rows, positions - shift] for shift in (2, 1, 0))
    absolute_rows = rows.astype(np.int64) + val_start
    control = controls_for(absolute_rows, positions, y, group)
    panel = dict(val_row=absolute_rows, target_pos=positions, a=a, b=b, y=y, bucket=buckets[y],
                 parent=parent[keep], early=early[keep], late=late[keep], early_only=(new & (late == 0))[keep],
                 group=group, control=control, trigram_key=keys,
                 train_hit_row=hit_rows[keep], train_hit_pos=hit_positions[keep])
    matching = {}
    for name in GROUPS:
        mask = group == name
        matched = mask & (control >= 0)
        matching[name] = dict(records=int(mask.sum()), answers=int(np.unique(y[mask]).size),
                              matched_records=int(matched.sum()), matched_answers=int(np.unique(y[matched]).size),
                              unique_controls=int(np.unique(control[matched]).size))
    matched = control >= 0
    audit = dict(validation_candidates=candidates, after_trigram_dedup=len(keep),
                 trigram_duplicates_removed=candidates - len(keep), exposure_eligible=int(eligible.sum()),
                 exact_prompt_duplicates=int(exact.sum()), insufficient_prompt_evidence=int(short.sum()),
                 prompt_exclusions=int((exact | short).sum()), retained=int(keep.sum()),
                 early_only=int(panel['early_only'].sum()), answers=int(np.unique(y).size), by_group=matching,
                 matched_records=int(matched.sum()), matched_answers=int(np.unique(y[matched]).size),
                 unique_controls=int(np.unique(control[matched]).size))
    return panel, audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'order', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    train_path, val_path, bucket_path = (args.data / name for name in ('train.bin', 'val.npy', 'tok_bucket.npy'))
    raw = np.memmap(train_path, dtype='<u2', mode='r')
    if len(raw) // SEQ != TRAIN_ROWS:
        raise ValueError('train.bin does not contain the expected number of complete rows')
    train = raw[:TRAIN_ROWS * SEQ].reshape(TRAIN_ROWS, SEQ)
    val = np.load(val_path, mmap_mode='r', allow_pickle=False)
    buckets = np.load(bucket_path, allow_pickle=False)
    order = np.load(args.order, mmap_mode='r', allow_pickle=False)
    assert val.shape == (4096, SEQ) and val.dtype == np.uint16
    assert buckets.shape == (VOCAB,) and buckets.dtype.kind in 'iu'
    stages = row_stages(order, TRAIN_ROWS, PARENT_END, EARLY_END, LATE_END)
    panel, audit = build_panel(train, val[VAL_START:VAL_STOP], buckets, stages, VAL_START)
    with (args.output / 'panel.npz').open('xb') as stream:
        np.savez_compressed(stream, **panel)
    done = dict(files=dict(train=str(train_path.resolve()), val=str(val_path.resolve()),
                           buckets=str(bucket_path.resolve()), order=str(args.order.resolve())),
                val_rows=[VAL_START, VAL_STOP], train_rows=TRAIN_ROWS, ignored_trailing_words=len(raw) % SEQ,
                seq=SEQ, eot=EOT, bucket_min=2, prompt_tokens=PROMPT, target_positions=[PROMPT, SEQ],
                prompt_scope='Validation requires first target in the current row document and a clean eight-token prompt',
                train_target_start=2, train_trigram_scope='Three consecutive tokens within one row and without EOT',
                train_order_slices=dict(parent=[0, PARENT_END], early=[PARENT_END, EARLY_END], late=[EARLY_END, LATE_END]),
                deduplication='First validation trigram in row/position order; reject matching train nine-gram or train target before position 8',
                matching='Same answer on another row; same position bin first, then distance, row and position; reuse allowed',
                position_bin=POSITION_BIN, control_missing=-1, seconds=perf_counter() - started, **audit)
    with (args.output / 'done.json').open('x', encoding='utf-8') as stream:
        json.dump(done, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
