"""Build and seal the E120 fixed-last-token natural transfer panel with E115 fillers."""
import argparse
from collections import Counter, defaultdict
from itertools import accumulate, combinations
from pathlib import Path
import re
import shutil
import sys
from typing import NamedTuple

import numpy as np

import e113_pairs as shared_pairs
import e113_prepare as shared
import e115_pairs
import e115_prepare
import e115_train
import universal as u
import util


FILES = shared.FILES
WIDTH = e115_pairs.WIDTH
MAX_CUE_BPE = e115_pairs.MAX_CUE_BPE
SPANS = shared_pairs.SPANS
PARENT_ROWS = shared.PARENT_ROWS
SELECT_SEED = shared_pairs.SELECT_SEED
ARM_SEED = shared_pairs.ARM_SEED
MAIN_LIMIT = 64
TOTAL_LIMIT = 256
MAX_PER_X = 24
KIND = 'v5_e120_prepare'

X_RE = re.compile(rb' [a-z]+')
C_RE = re.compile(rb' [a-z]{3,}')
SPLITTER = re.compile(rb'[a-z0-9_]+|[^a-z0-9_\s]+')


class MainGroup(NamedTuple):
    y: int
    x: int
    cues: tuple  # (ca_id, cb_id) with ca_id < cb_id
    a: tuple     # (Hit_a0, Hit_a1)
    b: tuple     # (Hit_b0, Hit_b1)
    p_docs: int
    p_raw: int

    @property
    def a_key(self):
        return (self.y, self.x, self.cues[0])

    @property
    def b_key(self):
        return (self.y, self.x, self.cues[1])


def _token_masks(lexicon):
    valid_x = np.asarray([X_RE.fullmatch(p) is not None for p in lexicon.pieces], dtype=bool)
    valid_c = np.asarray([C_RE.fullmatch(p) is not None for p in lexicon.pieces], dtype=bool)
    return valid_x, valid_c


def scan_hits(rows, span, lexicon, *, width=WIDTH):
    """Scan rows[lo:hi] for t in [width, len(row)-1) and return all hits per (y, x, c)."""
    pieces = lexicon.pieces
    eligible = lexicon.eligible
    follow = lexicon.follow
    valid_x, valid_c = _token_masks(lexicon)
    hits = defaultdict(list)
    audit = Counter()
    lo, hi = span
    row_len = rows.shape[1]
    assert row_len > width + 1

    for row_id in range(lo, hi):
        row = rows[row_id]
        audit['documents'] += 1
        y_slice = row[width:row_len - 1]
        cand_mask = (
            eligible[y_slice]
            & follow[row[width + 1:row_len]]
            & valid_x[row[width - 1:row_len - 2]]
            & valid_c[row[width - 2:row_len - 3]]
        )
        positions = np.flatnonzero(cand_mask)
        if not len(positions):
            continue

        row_pieces = [pieces[int(v)] for v in row]
        offsets = tuple(accumulate(map(len, row_pieces), initial=0))
        text_lower = b''.join(row_pieces).lower()
        sentinel = len(text_lower) + 1
        first_end = {}
        for match in SPLITTER.finditer(text_lower):
            word = match[0]
            if word not in first_end:
                first_end[word] = match.end()

        for offset in positions:
            t = int(offset) + width
            y = int(row[t])
            x = int(row[t - 1])
            c = int(row[t - 2])
            audit['prefilter_sites'] += 1
            if c == x or c == y or x == y:
                continue
            if np.any(row[:t] == y):
                continue
            cut = offsets[t - 2]
            c_word = pieces[c][1:]
            y_word = pieces[y][1:]
            if first_end.get(c_word, sentinel) <= cut or first_end.get(y_word, sentinel) <= cut:
                continue
            key = (y, x, c)
            hits[key].append(shared_pairs.Hit(row_id, t, t - 2))
            audit['sites'] += 1

    audit['keys'] = len(hits)
    return hits, dict(audit)


def exposure(rows, lexicon, keys):
    """Count per-doc lexical triple/word exposure and total exact token-ID triple counts."""
    pieces = lexicon.pieces
    lex_to_key = {}
    raw_to_key = {}
    wanted_lex_c = set()
    wanted_lex_y = set()
    wanted_y_ids = np.zeros(len(pieces), dtype=bool)
    for k in keys:
        y, x, c = k
        wc, wx, wy = pieces[c][1:], pieces[x][1:], pieces[y][1:]
        lex_to_key[(wc, wx, wy)] = k
        raw_to_key[(c, x, y)] = k
        wanted_lex_c.add(wc)
        wanted_lex_y.add(wy)
        wanted_y_ids[y] = True
    wanted_words = wanted_lex_c | wanted_lex_y

    lex_docs = Counter()
    raw_total = Counter()
    word_docs = Counter()

    for row in rows:
        words = SPLITTER.findall(b''.join(pieces[int(v)] for v in row).lower())
        present = set(words)
        word_docs.update(present & wanted_words)
        if not present.isdisjoint(wanted_lex_y):
            matched = {tri for tri in zip(words, words[1:], words[2:]) if tri in lex_to_key}
            for tri in matched:
                lex_docs[lex_to_key[tri]] += 1

    chunk_size = 4096
    for start in range(0, len(rows), chunk_size):
        chunk = np.asarray(rows[start:start + chunk_size])
        ri, ci = np.nonzero(wanted_y_ids[chunk[:, 2:]])
        for r, j in zip(ri.tolist(), ci.tolist(), strict=True):
            tri = (int(chunk[r, j]), int(chunk[r, j + 1]), int(chunk[r, j + 2]))
            key = raw_to_key.get(tri)
            if key is not None:
                raw_total[key] += 1

    return dict(lex_docs=lex_docs, raw_total=raw_total, word_docs=word_docs)


def first_witnesses(rows, a_hits, b_hits, parent_exp, cont_exp, *, width=WIDTH):
    """Keep first compatible (A, B) witness per exposure-eligible shared key."""
    shared_keys = sorted(a_hits.keys() & b_hits.keys())
    audit = Counter(shared_keys=len(shared_keys))
    witnesses = {}
    gram_cache = {}

    def get_grams(hit):
        if hit not in gram_cache:
            gram_cache[hit] = shared_pairs._grams(shared_pairs._prefix(rows, hit, width))
        return gram_cache[hit]

    for k in shared_keys:
        if parent_exp['lex_docs'][k] > 3:
            continue
        audit['parent_eligible'] += 1
        if cont_exp['lex_docs'][k] != 0 or cont_exp['raw_total'][k] != 0:
            continue
        audit['continuation_eligible'] += 1
        a_list = sorted(a_hits[k])
        b_list = sorted(b_hits[k])
        found = None
        for a in a_list:
            pre_a = int(rows[a.row, a.target - 3])
            ga = get_grams(a)
            for b in b_list:
                if pre_a == int(rows[b.row, b.target - 3]):
                    continue
                if ga.isdisjoint(get_grams(b)):
                    found = (a, b)
                    break
            if found is not None:
                break
        if found is not None:
            witnesses[k] = found
            audit['witness_keys'] += 1

    return witnesses, dict(audit)


def candidate_pool(rows, index, lexicon, witnesses, parent_exp, *, width=WIDTH):
    """Form all valid candidate pairs (a < b) per (y, x), sorted numerically by (a_key, b_key)."""
    pieces = lexicon.pieces
    by_yx = defaultdict(list)
    for k in witnesses:
        by_yx[(k[0], k[1])].append(k)

    audit = Counter(witness_yx=len(by_yx))
    gram_cache = {}
    word_cache = {}

    def prefix_info(hit):
        if hit not in gram_cache:
            prefix = shared_pairs._prefix(rows, hit, width)
            gram_cache[hit] = shared_pairs._grams(prefix)
            decoded = b''.join(pieces[int(v)] for v in prefix).lower()
            word_cache[hit] = set(SPLITTER.findall(decoded))
        return gram_cache[hit], word_cache[hit]

    pool = []
    for (y, x), keys in sorted(by_yx.items()):
        keys.sort()
        for ka, kb in combinations(keys, 2):
            audit['combinations'] += 1
            p_a = parent_exp['lex_docs'][ka]
            p_b = parent_exp['lex_docs'][kb]
            if p_a != p_b or p_a > 3:
                continue
            audit['p_docs_matched'] += 1
            raw_a = parent_exp['raw_total'][ka]
            raw_b = parent_exp['raw_total'][kb]
            if raw_a != raw_b:
                continue
            audit['p_raw_matched'] += 1
            ca, cb = ka[2], kb[2]
            ca_word, cb_word = pieces[ca][1:], pieces[cb][1:]
            pf_low, pf_high = sorted((parent_exp['word_docs'][ca_word], parent_exp['word_docs'][cb_word]))
            if pf_high + 1 > 3 * (pf_low + 1):
                continue
            audit['pf_ratio_matched'] += 1

            a0, b0 = witnesses[ka]
            a1, b1 = witnesses[kb]
            sites = (a0, b0, a1, b1)
            if len({h.row for h in sites}) != 4:
                continue
            doc_keys = shared_pairs._group_keys(rows, index, sites)
            if len(set(doc_keys)) != len(doc_keys):
                continue
            audit['documents_distinct'] += 1

            infos = [prefix_info(h) for h in sites]
            if any(other in info[1] for info, other in zip(infos, (cb_word, cb_word, ca_word, ca_word), strict=True)):
                continue
            audit['other_cue_absent'] += 1

            if any(not left[0].isdisjoint(right[0]) for left, right in combinations(infos, 2)):
                continue
            audit['prefix_isolated'] += 1

            pool.append(MainGroup(y=y, x=x, cues=(ca, cb), a=(a0, a1), b=(b0, b1), p_docs=p_a, p_raw=raw_a))

    pool.sort(key=lambda g: (g.a_key, g.b_key))
    audit['pool_pairs'] = len(pool)
    audit['pool_unique_y'] = len({g.y for g in pool})
    audit['pool_unique_x'] = len({g.x for g in pool})
    return pool, dict(audit)


def select_main_groups(pool, rows, index, *, seed=SELECT_SEED, max_per_x=MAX_PER_X, limit=MAIN_LIMIT):
    """Run un-truncated greedy selection on permuted pool, then apply per-x cap and take first limit."""
    order = np.random.default_rng(seed).permutation(len(pool))
    used_y = set()
    cue_counts = Counter()
    used_rows = set()
    used_doc_keys = set()
    stage1_indices = []
    audit = Counter()

    for pos in order.tolist():
        g = pool[pos]
        audit['considered'] += 1
        if g.y in used_y:
            audit['target_conflict'] += 1
            continue
        if cue_counts[g.cues[0]] >= 2 or cue_counts[g.cues[1]] >= 2:
            audit['cue_limit'] += 1
            continue
        row_ids = (g.a[0].row, g.b[0].row, g.a[1].row, g.b[1].row)
        doc_keys = shared_pairs._group_keys(rows, index, (*g.a, *g.b))
        if not used_rows.isdisjoint(row_ids) or len(set(doc_keys)) != len(doc_keys) or not used_doc_keys.isdisjoint(doc_keys):
            audit['document_conflict'] += 1
            continue
        stage1_indices.append(pos)
        used_y.add(g.y)
        cue_counts[g.cues[0]] += 1
        cue_counts[g.cues[1]] += 1
        used_rows.update(row_ids)
        used_doc_keys.update(doc_keys)

    x_counts_stage1 = Counter(pool[i].x for i in stage1_indices)
    x_counts = Counter()
    stage2_indices = []
    for pos in stage1_indices:
        g = pool[pos]
        if x_counts[g.x] >= max_per_x:
            audit['x_cap'] += 1
            continue
        x_counts[g.x] += 1
        stage2_indices.append(pos)

    selected_indices = stage2_indices[:limit]
    selected = [pool[i] for i in selected_indices]
    x_counts_selected = Counter(g.x for g in selected)
    receipt = dict(
        audit,
        pool_pairs=len(pool),
        pool_unique_y=len({g.y for g in pool}),
        stage1_selected=len(stage1_indices),
        stage2_after_x_cap=len(stage2_indices),
        requested=limit,
        selected=len(selected),
        shortfall=max(0, limit - len(selected)),
        max_per_x=max_per_x,
        x_counts_stage1={str(k): int(v) for k, v in sorted(x_counts_stage1.items())},
        x_counts_selected={str(k): int(v) for k, v in sorted(x_counts_selected.items())},
    )
    return selected, stage1_indices, selected_indices, receipt


def export_main_table(groups, rows, lexicon, parent_exp, cont_exp, *, width=WIDTH, panel=False):
    """Export E120 main groups with axes [group, split A/B, context 0/1]."""
    n = len(groups)
    pieces = lexicon.pieces
    y = np.asarray([g.y for g in groups], dtype=np.int64)
    x = np.asarray([g.x for g in groups], dtype=np.int64)
    cue_words = [[pieces[c][1:] for c in g.cues] for g in groups]
    cues = np.asarray(cue_words, dtype='S').reshape(n, 2)
    sites = np.asarray([(g.a, g.b) for g in groups], dtype=np.int64).reshape(n, 2, 2, 3)
    source, target, cue = (sites[..., i] for i in range(3))
    starts = target - width
    widths = np.full((n, 2), 2, dtype=np.int64)
    bpe = np.full((n, 2, MAX_CUE_BPE), -1, dtype=np.int64)
    for i, g in enumerate(groups):
        bpe[i, 0, 0] = g.cues[0]
        bpe[i, 0, 1] = g.x
        bpe[i, 1, 0] = g.cues[1]
        bpe[i, 1, 1] = g.x
    last = np.stack((x, x), axis=1)
    pre_cue = rows[source, cue - 1].astype(np.int64)

    result = dict(
        y=y,
        y_group=lexicon.groups[y],
        cues=cues,
        cue_bpe=bpe,
        cue_bpe_width=widths,
        cue_last_bpe=last,
        cue_last_bpe_equal=last[:, 0] == last[:, 1],
        source_row=source,
        target_pos=target,
        cue_pos=cue,
        prefix_start=starts,
        cue_offset=cue - starts,
        pre_cue_token=pre_cue,
        parent_triple_docs=np.asarray(
            [[parent_exp['lex_docs'][(g.y, g.x, c)] for c in g.cues] for g in groups], dtype=np.int32
        ).reshape(n, 2),
        continuation_triple_docs=np.asarray(
            [[cont_exp['lex_docs'][(g.y, g.x, c)] for c in g.cues] for g in groups], dtype=np.int32
        ).reshape(n, 2),
        parent_triple_raw=np.asarray(
            [[parent_exp['raw_total'][(g.y, g.x, c)] for c in g.cues] for g in groups], dtype=np.int32
        ).reshape(n, 2),
        continuation_triple_raw=np.asarray(
            [[cont_exp['raw_total'][(g.y, g.x, c)] for c in g.cues] for g in groups], dtype=np.int32
        ).reshape(n, 2),
        parent_cue_docs=np.asarray(
            [[parent_exp['word_docs'][pieces[c][1:]] for c in g.cues] for g in groups], dtype=np.int32
        ).reshape(n, 2),
        continuation_cue_docs=np.asarray(
            [[cont_exp['word_docs'][pieces[c][1:]] for c in g.cues] for g in groups], dtype=np.int32
        ).reshape(n, 2),
        parent_y_docs=np.asarray(
            [parent_exp['word_docs'][pieces[g.y][1:]] for g in groups], dtype=np.int32
        ),
        continuation_y_docs=np.asarray(
            [cont_exp['word_docs'][pieces[g.y][1:]] for g in groups], dtype=np.int32
        ),
    )
    if panel:
        prefixes = rows[source[..., None], starts[..., None] + np.arange(width)]
        b_cross = prefixes[:, 1].copy()
        for i in range(n):
            b_cross[i, :, -2:] = bpe[i, ::-1, :2]
        result.update(
            prefixes=prefixes,
            b_cross=b_cross,
            b_cross_offset=result['cue_offset'][:, 1].copy(),
        )
    return result


def open_e115_source(root):
    """Verify and load sealed E115 outputs directly without calling e115_prepare.open_prepared."""
    root = Path(root)
    manifest_path = root / 'manifest.json'
    digest = u.sha(manifest_path)
    manifest = u.read(manifest_path)
    assert manifest['kind'] == e115_prepare.KIND
    u.check_files(root, manifest['files'])
    summary = u.read(root / 'summary.json')
    assert summary == manifest['summary']
    tables = []
    for name in ('pairs', 'evidence'):
        filename = f'{name}.npz'
        assert summary['artifacts'][name] == dict(file=filename, sha256=manifest['files'][filename])
        with np.load(root / filename, allow_pickle=False) as raw:
            table = {key: raw[key] for key in raw.files}
        assert e115_prepare.schema(table) == summary['schema'][name]
        tables.append(table)
    assert u.sha(manifest_path) == digest
    binding = dict(path=str(root.resolve()), manifest_sha256=digest, files=manifest['files'])
    return tables[0], tables[1], summary, binding


def assemble_panel(main_table, e115_panel, rows, index, *, total_limit=TOTAL_LIMIT, arm_seed=ARM_SEED):
    """Append E115 filler groups in original order with strict y and document deduplication."""
    n_main = len(main_table['y'])
    needed_filler = total_limit - n_main
    assert needed_filler >= 0

    used_y = {int(v) for v in main_table['y']}
    used_doc_keys = {
        k for row_id in main_table['source_row'].flat
        for k in shared_pairs._document_keys(rows, index, int(row_id))
    }
    assert len(used_doc_keys) == 5 * 4 * n_main

    filler_idx = []
    audit = Counter()
    for i in range(len(e115_panel['y'])):
        if len(filler_idx) == needed_filler:
            break
        audit['considered'] += 1
        fy = int(e115_panel['y'][i])
        if fy in used_y:
            audit['target_conflict'] += 1
            continue
        f_keys = [
            k for row_id in e115_panel['source_row'][i].flat
            for k in shared_pairs._document_keys(rows, index, int(row_id))
        ]
        if len(set(f_keys)) != len(f_keys) or not used_doc_keys.isdisjoint(f_keys):
            audit['document_conflict'] += 1
            continue
        filler_idx.append(i)
        used_y.add(fy)
        used_doc_keys.update(f_keys)

    if len(filler_idx) != needed_filler:
        raise RuntimeError(f'E120 matched {len(filler_idx)} of {needed_filler} required E115 filler groups')

    idx = np.asarray(filler_idx, dtype=np.int64)
    common_keys = (
        'y', 'y_group', 'cues', 'cue_bpe', 'cue_bpe_width', 'cue_last_bpe', 'cue_last_bpe_equal',
        'source_row', 'target_pos', 'cue_pos', 'prefix_start', 'cue_offset', 'pre_cue_token',
        'prefixes', 'b_cross', 'b_cross_offset',
        'parent_cue_docs', 'continuation_cue_docs', 'parent_y_docs', 'continuation_y_docs',
    )
    merged = {}
    for key in common_keys:
        merged[key] = np.concatenate((main_table[key], e115_panel[key][idx]), axis=0)

    for key in ('parent_triple_docs', 'continuation_triple_docs', 'parent_triple_raw', 'continuation_triple_raw'):
        pad = np.full((needed_filler, 2), -1, dtype=np.int32)
        merged[key] = np.concatenate((main_table[key], pad), axis=0)

    merged['fixed_last'] = np.concatenate(
        (np.ones(n_main, dtype=bool), np.zeros(needed_filler, dtype=bool)), axis=0
    )
    merged['filler_e115_index'] = np.concatenate(
        (np.full(n_main, -1, dtype=np.int64), idx), axis=0
    )
    merged['arm_context'] = shared_pairs.arm_contexts(total_limit, seed=arm_seed)

    main_cues = {bytes(c) for c in main_table['cues'].ravel()}
    filler_cues = {bytes(c) for c in e115_panel['cues'][idx].ravel()}
    overlap = sorted(c.decode('ascii') for c in (main_cues & filler_cues))
    filler_audit = dict(
        audit,
        requested=needed_filler,
        selected=len(filler_idx),
        main_groups=n_main,
        total_groups=total_limit,
        e115_indices=filler_idx,
        cue_overlap_count=len(overlap),
        cue_overlap_words=overlap,
    )
    return merged, filler_audit


def audit_panel(panel, rows, index, lexicon, *, spans=SPANS, width=WIDTH):
    """Verify full E115 evaluation contract, fixed-last main constraints, and 1024-doc uniqueness."""
    e115_train.evaluation_inputs(panel)
    n = len(panel['y'])
    fixed = panel['fixed_last']
    assert fixed.dtype == bool and fixed.shape == (n,)
    n_main = int(fixed.sum())
    assert fixed[:n_main].all() and not fixed[n_main:].any()

    source, target, cue = (panel[k] for k in ('source_row', 'target_pos', 'cue_pos'))
    starts = target - width
    np.testing.assert_array_equal(panel['prefix_start'], starts)
    np.testing.assert_array_equal(panel['cue_offset'], cue - starts)
    np.testing.assert_array_equal(rows[source, target], np.broadcast_to(panel['y'][:, None, None], target.shape))
    np.testing.assert_array_equal(lexicon.groups[panel['y']], panel['y_group'])
    for split, (lo, hi) in enumerate(spans[:2]):
        assert ((lo <= source[:, split]) & (source[:, split] < hi)).all()

    prefixes = rows[source[..., None], starts[..., None] + np.arange(width)]
    np.testing.assert_array_equal(panel['prefixes'], prefixes)
    np.testing.assert_array_equal(panel['pre_cue_token'], rows[source, cue - 1])
    assert (panel['pre_cue_token'][:, 0] != panel['pre_cue_token'][:, 1]).all()
    np.testing.assert_array_equal(panel['cue_last_bpe_equal'], panel['cue_last_bpe'][:, 0] == panel['cue_last_bpe'][:, 1])

    # Main groups: cue length 2 [c, x], identical last token x, b_cross swaps only -2.
    assert (panel['cue_bpe_width'][:n_main] == 2).all()
    assert panel['cue_last_bpe_equal'][:n_main].all()
    assert (panel['cue_bpe'][:n_main, 0, 0] < panel['cue_bpe'][:n_main, 1, 0]).all()
    assert (panel['cue_bpe'][:n_main, 0, 1] == panel['cue_bpe'][:n_main, 1, 1]).all()
    assert (panel['cue_bpe'][:n_main, :, 2:] == -1).all()
    np.testing.assert_array_equal(panel['b_cross'][:n_main, :, -1], prefixes[:n_main, 1, :, -1])
    assert (panel['b_cross'][:n_main, :, -2] != prefixes[:n_main, 1, :, -2]).all()
    np.testing.assert_array_equal(panel['b_cross'][:n_main, :, :-2], prefixes[:n_main, 1, :, :-2])
    assert (panel['filler_e115_index'][:n_main] == -1).all()
    assert (panel['filler_e115_index'][n_main:] >= 0).all()

    # Exact physical(shard,line), tokens, text, and row uniqueness across all 4*N rows.
    all_rows = [int(r) for r in source.flat]
    assert len(set(all_rows)) == 4 * n
    physical = {(int(index[r]['shard']), int(index[r]['line'])) for r in all_rows}
    texts = {index[r]['text'].tobytes() for r in all_rows}
    toks = {index[r]['tokens'].tobytes() for r in all_rows}
    assert len(physical) == len(texts) == len(toks) == 4 * n


def schema(table):
    details = shared.schema(table)
    for name in (
        'cue_bpe_width', 'cue_last_bpe',
        'parent_triple_docs', 'continuation_triple_docs',
        'parent_triple_raw', 'continuation_triple_raw',
    ):
        if name in details:
            details[name]['axes'] = ['group', 'context']
    if 'cue_bpe' in details:
        details['cue_bpe']['axes'] = ['group', 'context', 'cue_piece']
    if 'pre_cue_token' in details:
        details['pre_cue_token']['axes'] = ['group', 'split', 'context']
    if 'b_cross' in details:
        details['b_cross']['axes'] = ['group', 'context', 'position']
        details['b_cross_offset']['axes'] = ['group', 'context']
    return details


def open_prepared(root):
    """Verify the E120 seal and return (panel, evidence, summary)."""
    root = Path(root)
    manifest_path = root / 'manifest.json'
    digest = u.sha(manifest_path)
    manifest = u.read(manifest_path)
    assert manifest['kind'] == KIND
    u.check_files(root, manifest['files'])
    summary = u.read(root / 'summary.json')
    assert summary == manifest['summary']
    tables = []
    for name in ('pairs', 'evidence'):
        filename = f'{name}.npz'
        assert summary['artifacts'][name] == dict(file=filename, sha256=manifest['files'][filename])
        with np.load(root / filename, allow_pickle=False) as raw:
            table = {key: raw[key] for key in raw.files}
        assert schema(table) == summary['schema'][name]
        tables.append(table)
    panel, evidence = tables
    e115_train.evaluation_inputs(panel)
    fixed = panel['fixed_last']
    n_main = int(fixed.sum())
    assert fixed[:n_main].all() and not fixed[n_main:].any()
    assert panel['cue_last_bpe_equal'][:n_main].all()
    np.testing.assert_array_equal(panel['b_cross'][:n_main, :, -1], panel['prefixes'][:n_main, 1, :, -1])
    assert u.sha(manifest_path) == digest
    return panel, evidence, summary


def build_candidates_and_main(
    tokenizer,
    groups,
    parent_rows,
    rows,
    index,
    *,
    spans=SPANS,
    width=WIDTH,
    seed=SELECT_SEED,
    max_per_x=MAX_PER_X,
    main_limit=MAIN_LIMIT,
):
    """Build all E120 candidate pairs and select the main fixed-last groups."""
    a_span, b_span, c_span = spans
    lexicon = shared_pairs.Lexicon(tokenizer, groups)
    a_hits, a_audit = scan_hits(rows, a_span, lexicon, width=width)
    b_hits, b_audit = scan_hits(rows, b_span, lexicon, width=width)
    shared_keys = a_hits.keys() & b_hits.keys()
    c_rows = rows[slice(*c_span)]
    parent_exp = exposure(parent_rows, lexicon, shared_keys)
    cont_exp = exposure(c_rows, lexicon, shared_keys)
    witnesses, witness_audit = first_witnesses(rows, a_hits, b_hits, parent_exp, cont_exp, width=width)
    del a_hits, b_hits
    pool, pool_audit = candidate_pool(rows, index, lexicon, witnesses, parent_exp, width=width)
    selected, stage1_indices, selected_indices, sel_audit = select_main_groups(
        pool, rows, index, seed=seed, max_per_x=max_per_x, limit=main_limit
    )
    evidence = export_main_table(pool, rows, lexicon, parent_exp, cont_exp, width=width, panel=False)
    stage1_mask = np.zeros(len(pool), dtype=bool)
    stage1_mask[stage1_indices] = True
    selected_mask = np.zeros(len(pool), dtype=bool)
    selected_rank = np.full(len(pool), -1, dtype=np.int64)
    for rank, pos in enumerate(selected_indices):
        selected_mask[pos] = True
        selected_rank[pos] = rank
    evidence['stage1_selected'] = stage1_mask
    evidence['selected_main'] = selected_mask
    evidence['selected_rank'] = selected_rank

    audit = dict(
        parent_documents=len(parent_rows),
        continuation_documents=len(c_rows),
        a=a_audit,
        b=b_audit,
        witness=witness_audit,
        pool=pool_audit,
        selection=sel_audit,
    )
    if len(selected) != main_limit:
        raise RuntimeError(
            f'E120 matched {len(selected)} of {main_limit} required main groups '
            f'(pool={len(pool)}, unique_y={pool_audit["pool_unique_y"]}, '
            f'stage1={sel_audit["stage1_selected"]}, after_x_cap={sel_audit["stage2_after_x_cap"]})'
        )
    main_table = export_main_table(selected, rows, lexicon, parent_exp, cont_exp, width=width, panel=True)
    return main_table, evidence, lexicon, audit


def write_outputs(out, panel, evidence, summary):
    out.mkdir(exist_ok=False)
    src = out / 'src'
    src.mkdir()
    code = {}
    modules = (
        Path(__file__).resolve(),
        Path(e115_prepare.__file__).resolve(),
        Path(e115_pairs.__file__).resolve(),
        Path(e115_train.__file__).resolve(),
        Path(shared.__file__).resolve(),
        Path(shared_pairs.__file__).resolve(),
    )
    paths = []
    for mod in modules:
        paths.append(mod)
        test_path = mod.with_name(f'test_{mod.name}')
        if test_path.exists():
            paths.append(test_path)
    paths.extend((Path(u.__file__).resolve(), Path(util.__file__).resolve()))
    for path in paths:
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, src / path.name)

    artifacts = {}
    for name, table in (('pairs', panel), ('evidence', evidence)):
        filename = f'{name}.npz'
        np.savez_compressed(out / filename, **table)
        artifacts[name] = dict(file=filename, sha256=u.sha(out / filename))

    summary = dict(
        summary,
        artifacts=artifacts,
        code=code,
        schema=dict(pairs=schema(panel), evidence=schema(evidence)),
    )
    u.save(out / 'summary.json', summary)
    for binding in summary['sources'].values():
        root = Path(binding['path'])
        u.check_files(root, binding['files'])
        assert u.sha(root / 'manifest.json') == binding['manifest_sha256']
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(src / path.name) == digest
    u.seal(out, dict(kind=KIND, summary=summary))
    open_prepared(out)
    return out


def run(tag):
    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    inputs = u.ROOT / 'inputs'
    parent, parent_index, parent_groups, parent_tokenizer, parent_source = shared.open_corpus(inputs / 'dclm', 205666)
    rows, index, groups, tokenizer, extended_source = shared.open_corpus(inputs / 'dclm_e2e', 648034)
    n = PARENT_ROWS
    parent, parent_index = parent[:n], parent_index[:n]
    np.testing.assert_array_equal(parent, rows[:n])
    np.testing.assert_array_equal(parent_index, index[:n])
    assert parent_groups.dtype == groups.dtype and parent_tokenizer == tokenizer
    np.testing.assert_array_equal(parent_groups, groups)

    spans = dict(parent=(0, n), **dict(zip(('A', 'B', 'C'), SPANS, strict=True)))
    isolation = shared.split_isolation(dict(parent=parent_index, **{
        name: index[slice(*spans[name])] for name in ('A', 'B', 'C')}))

    e115_root = u.ROOT / 'analysis' / 'e115'
    e115_panel, _, e115_summary, e115_source = open_e115_source(e115_root)
    assert e115_summary['sources']['parent'] == parent_source
    assert e115_summary['sources']['extended'] == extended_source

    main_table, evidence, lexicon, audit = build_candidates_and_main(
        tokenizer, groups, parent, rows, index, spans=SPANS, width=WIDTH,
        seed=SELECT_SEED, max_per_x=MAX_PER_X, main_limit=MAIN_LIMIT,
    )
    panel, filler_audit = assemble_panel(
        main_table, e115_panel, rows, index, total_limit=TOTAL_LIMIT, arm_seed=ARM_SEED
    )
    audit_panel(panel, rows, index, lexicon, spans=SPANS, width=WIDTH)
    audit['filler'] = filler_audit

    summary = dict(
        command=sys.orig_argv,
        versions=dict(python=sys.version, numpy=np.__version__),
        sources=dict(parent=parent_source, extended=extended_source, e115=e115_source),
        parent_prefix_equal=True,
        spans=spans,
        isolation=isolation,
        split_sources=dict(parent='parent', A='extended', B='extended', C='extended'),
        axis_values=dict(split=['A', 'B'], context=['c0', 'c1'], arm=['X', 'Y']),
        group_count=TOTAL_LIMIT,
        main_group_count=MAIN_LIMIT,
        filler_group_count=TOTAL_LIMIT - MAIN_LIMIT,
        candidate_groups=len(evidence['y']),
        audit=audit,
        seeds=dict(selection=SELECT_SEED, arm=ARM_SEED),
        constraints=dict(
            prefix_width=WIDTH,
            target_positions=[WIDTH, 255],
            main_cue_bpe_width=2,
            max_cue_bpe=MAX_CUE_BPE,
            max_per_x=MAX_PER_X,
            cue_group_cap=2,
            parent_triple_docs=[0, 3],
            continuation_triple_docs=0,
            continuation_triple_raw=0,
            cue_frequency_ratio=3,
            forbidden_shared_ngram=5,
            group_types='Groups 0..63 (fixed_last=True) are E120 fixed-last [c, x] -> y main groups; groups 64..255 (fixed_last=False) are deduplicated E115 filler groups.',
        ),
        examples=e115_prepare.examples(panel, rows, lexicon),
    )
    return write_outputs(out, panel, evidence, summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    return run(parser.parse_args(argv).tag)


if __name__ == '__main__':
    main()
