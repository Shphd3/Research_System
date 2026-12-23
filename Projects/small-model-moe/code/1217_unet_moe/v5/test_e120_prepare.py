from hashlib import sha256
from unittest.mock import patch

import numpy as np
import pytest

import e113_pairs as shared_pairs
import e113_prepare as shared
import e115_prepare
import e115_train
import e120_prepare as prep


def _byte_encoder():
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    enc = {v: chr(v) for v in direct}
    for i, v in enumerate(sorted(set(range(256)) - set(direct))):
        enc[v] = chr(256 + i)
    return enc


def _make_synth_lexicon():
    enc = _byte_encoder()
    raw_pieces = [
        b'<eos>',   # 0 special
        b'.',       # 1 boundary punct
        b'ing',     # 2 continuation suffix (no leading space)
        b' a',      # 3 short x (valid x, invalid c)
        b' of',     # 4 short x (valid x, invalid c)
        b' the',    # 5 valid x & c
        b' cat',    # 6 valid c
        b' dog',    # 7 valid c
        b' fox',    # 8 valid c
        b' owl',    # 9 valid c
        b' bee',    # 10 valid c (alphabetically before cat, higher ID!)
        b' elk',    # 11 valid c
        b' rare',   # 12 eligible y (group 2)
        b' mint',   # 13 eligible y (group 3)
        b' jade',   # 14 eligible y (group 4)
        b' ruby',   # 15 eligible y (group 2)
        b' opal',   # 16 eligible y (group 3)
        b' zinc',   # 17 eligible y (group 4)
        b' Cap',    # 18 uppercase word (invalid c/x/y)
        b' 123',    # 19 digits (invalid x/c)
        b' Cat',    # 20 uppercase variant of cat (for case-folded before check)
        b' cat_x',  # 21 underscore word containing cat (not standalone cat)
        b' filler', # 22 filler cue
        b' other',  # 23 filler cue
    ]
    # Add filler noise tokens 24..79 with distinct lowercase words
    for i in range(56):
        w = f' z{chr(97 + (i // 26))}{chr(97 + (i % 26))}'.encode('ascii')
        raw_pieces.append(w)

    vocab = {}
    for tid, bs in enumerate(raw_pieces):
        key = bs.decode('ascii') if tid == 0 else ''.join(enc[b] for b in bs)
        vocab[key] = tid
    groups = np.zeros(len(raw_pieces), dtype=np.int64)
    groups[12] = 2
    groups[13] = 3
    groups[14] = 4
    groups[15] = 2
    groups[16] = 3
    groups[17] = 4
    tokenizer = dict(
        model=dict(type='BPE', vocab=vocab),
        decoder=dict(type='ByteLevel'),
        added_tokens=[dict(id=0, special=True)],
    )
    return tokenizer, groups, shared_pairs.Lexicon(tokenizer, groups)


def _make_index(rows):
    idx = np.zeros(len(rows), dtype=shared.INDEX_DTYPE)
    for i, row in enumerate(rows):
        idx[i]['shard'] = 1
        idx[i]['line'] = i
        idx[i]['text'] = np.frombuffer(sha256(f'text:{i}'.encode()).digest(), dtype='V32')[0]
        idx[i]['tokens'] = np.frombuffer(sha256(row.tobytes()).digest(), dtype='V32')[0]
    return idx


def _distinct_prefix(seed, length, *, exclude=()):
    rng = np.random.default_rng(seed)
    pool = [t for t in range(24, 80) if t not in exclude]
    return rng.choice(pool, size=length, replace=True).astype(np.uint16)


def _make_row(seed, length, pos, c, x, y, *, pre_c=None, follow_tok=1):
    row = _distinct_prefix(seed, length)
    row[pos - 2] = c
    row[pos - 1] = x
    row[pos] = y
    row[pos + 1] = follow_tok
    if pre_c is not None:
        row[pos - 3] = pre_c
    return row


def test_scan_hits_filters_and_matches_naive_before_splitter():
    _, _, lex = _make_synth_lexicon()
    width, length = 8, 16
    rows = np.zeros((7, length), dtype=np.uint16)
    # Row 0: valid hit at pos=10 (c=6 ' cat', x=3 ' a', y=12 ' rare', follow=1 '.')
    rows[0] = _make_row(10, length, 10, 6, 3, 12)
    # Row 1: invalid follow (2 'ing' is not in BOUNDARY)
    rows[1] = _make_row(11, length, 10, 6, 3, 12, follow_tok=2)
    # Row 2: uppercase ' Cat' (20) appears in before -> rejected by case-folded splitter
    rows[2] = _make_row(12, length, 10, 6, 3, 12)
    rows[2, 2] = 20
    # Row 3: ' cat_x' (21) appears in before -> allowed (not standalone 'cat')
    rows[3] = _make_row(13, length, 10, 6, 3, 12)
    rows[3, 2] = 21
    # Row 4: x=19 (' 123') fails rb' [a-z]+'
    rows[4] = _make_row(14, length, 10, 6, 19, 12)
    # Row 5: c=4 (' of') fails rb' [a-z]{3,}'
    rows[5] = _make_row(15, length, 10, 4, 3, 12)
    # Row 6: y=12 appears earlier in row[:t]
    rows[6] = _make_row(16, length, 10, 6, 3, 12)
    rows[6, 1] = 12

    hits, audit = prep.scan_hits(rows, (0, len(rows)), lex, width=width)
    assert list(hits.keys()) == [(12, 3, 6)]
    assert hits[(12, 3, 6)] == [shared_pairs.Hit(0, 10, 8), shared_pairs.Hit(3, 10, 8)]
    assert audit['sites'] == 2

    # Verify equivalence against brute-force per-position SPLITTER.findall on row[:t-2].
    valid_x, valid_c = prep._token_masks(lex)
    expected = []
    for rid, row in enumerate(rows):
        for t in range(width, length - 1):
            y, x, c = int(row[t]), int(row[t - 1]), int(row[t - 2])
            if not (lex.eligible[y] and lex.follow[row[t + 1]] and valid_x[x] and valid_c[c]):
                continue
            if len({c, x, y}) < 3 or np.any(row[:t] == y):
                continue
            before = prep.SPLITTER.findall(b''.join(lex.pieces[int(v)] for v in row[:t - 2]).lower())
            if lex.pieces[c][1:] in before or lex.pieces[y][1:] in before:
                continue
            expected.append(((y, x, c), shared_pairs.Hit(rid, t, t - 2)))
    assert expected == [((12, 3, 6), shared_pairs.Hit(0, 10, 8)), ((12, 3, 6), shared_pairs.Hit(3, 10, 8))]


def test_exposure_lexical_doc_once_vs_raw_bpe_total_including_long_word():
    _, _, lex = _make_synth_lexicon()
    k = (12, 3, 6)  # y=12 (' rare'), x=3 (' a'), c=6 (' cat')
    # Doc 0: two complete (c, x, y) + one (c, x, y, 'ing') -> lex_docs += 1, raw_total += 3, Pf[cat] += 1
    row0 = np.full(20, 24, dtype=np.uint16)
    row0[1:5] = [6, 3, 12, 1]
    row0[6:10] = [6, 3, 12, 1]
    row0[11:15] = [6, 3, 12, 2]  # ' rareing' -> raw counts it, lexical does not
    # Doc 1: only (c, x, y, 'ing') -> lex_docs += 0, raw_total += 1, Pf[cat] += 1
    row1 = np.full(20, 25, dtype=np.uint16)
    row1[3:7] = [6, 3, 12, 2]
    # Doc 2: only ' cat' alone -> Pf[cat] += 1
    row2 = np.full(20, 26, dtype=np.uint16)
    row2[4] = 6
    rows = np.stack([row0, row1, row2])

    exp = prep.exposure(rows, lex, {k})
    assert exp['lex_docs'][k] == 1
    assert exp['raw_total'][k] == 4
    assert exp['word_docs'][b'cat'] == 3
    assert exp['word_docs'][b'rare'] == 1


def test_first_compatible_witness_and_numeric_sorted_all_combinations_pool():
    _, _, lex = _make_synth_lexicon()
    width, length = 8, 16
    # Key k0 = (12, 3, 6) 'cat', k1 = (12, 3, 7) 'dog', k2 = (12, 3, 10) 'bee' (alphabetically < 'cat', ID 10 > 6)
    rows = []
    # A[0] for k0: pre_c=30, prefix starts with [31,32,33,34,35,30,6,3]
    r_a0 = np.array([24, 25, 31, 32, 33, 34, 35, 30, 6, 3, 12, 1, 26, 27, 28, 29], dtype=np.uint16)
    # B[0] for k0: same pre_c=30 -> rejected
    r_b0 = np.array([40, 41, 42, 43, 44, 45, 46, 30, 6, 3, 12, 1, 47, 48, 49, 50], dtype=np.uint16)
    # B[1] for k0: different pre_c=51, but shares 5-gram [31,32,33,34,35] with A[0] -> rejected
    r_b1 = np.array([40, 41, 31, 32, 33, 34, 35, 51, 6, 3, 12, 1, 52, 53, 54, 55], dtype=np.uint16)
    # B[2] for k0: different pre_c=56 and disjoint 5-grams -> ACCEPTED first compatible pair (A[0], B[2])!
    r_b2 = np.array([60, 61, 62, 63, 64, 65, 66, 56, 6, 3, 12, 1, 67, 68, 69, 70], dtype=np.uint16)
    # Witnesses for k1=(12,3,7) and k2=(12,3,10) with completely disjoint prefixes
    r_k1_a = np.array([24, 24, 71, 72, 73, 74, 75, 76, 7, 3, 12, 1, 24, 24, 24, 24], dtype=np.uint16)
    r_k1_b = np.array([25, 25, 77, 78, 79, 26, 27, 28, 7, 3, 12, 1, 25, 25, 25, 25], dtype=np.uint16)
    r_k2_a = np.array([29, 29, 36, 37, 38, 39, 40, 41, 10, 3, 12, 1, 29, 29, 29, 29], dtype=np.uint16)
    r_k2_b = np.array([42, 42, 43, 44, 45, 46, 47, 48, 10, 3, 12, 1, 42, 42, 42, 42], dtype=np.uint16)
    rows = np.stack([r_a0, r_b0, r_b1, r_b2, r_k1_a, r_k1_b, r_k2_a, r_k2_b])
    idx = _make_index(rows)

    k0, k1, k2 = (12, 3, 6), (12, 3, 7), (12, 3, 10)
    a_hits = {k0: [shared_pairs.Hit(0, 10, 8)], k1: [shared_pairs.Hit(4, 10, 8)], k2: [shared_pairs.Hit(6, 10, 8)]}
    b_hits = {
        k0: [shared_pairs.Hit(1, 10, 8), shared_pairs.Hit(2, 10, 8), shared_pairs.Hit(3, 10, 8)],
        k1: [shared_pairs.Hit(5, 10, 8)],
        k2: [shared_pairs.Hit(7, 10, 8)],
    }
    p_exp = dict(
        lex_docs={k0: 1, k1: 1, k2: 1},
        raw_total={k0: 1, k1: 1, k2: 1},
        word_docs={b'cat': 2, b'dog': 2, b'bee': 2},
    )
    c_exp = dict(lex_docs={k0: 0, k1: 0, k2: 0}, raw_total={k0: 0, k1: 0, k2: 0}, word_docs={})

    witnesses, _ = prep.first_witnesses(rows, a_hits, b_hits, p_exp, c_exp, width=width)
    assert witnesses[k0] == (shared_pairs.Hit(0, 10, 8), shared_pairs.Hit(3, 10, 8))

    # All 3 combinations (6,7), (6,10), (7,10) must be kept and sorted by numeric ID (NOT string 'bee' < 'cat').
    pool, audit = prep.candidate_pool(rows, idx, lex, witnesses, p_exp, width=width)
    assert [(g.cues) for g in pool] == [(6, 7), (6, 10), (7, 10)]
    assert audit['pool_pairs'] == 3 and audit['pool_unique_y'] == 1

    # Continuation raw_total > 0 rejects a key even when lex_docs == 0.
    c_bad = dict(c_exp, raw_total={k0: 1, k1: 0, k2: 0})
    w_bad, _ = prep.first_witnesses(rows, a_hits, b_hits, p_exp, c_bad, width=width)
    assert k0 not in w_bad and k1 in w_bad and k2 in w_bad


def test_selection_order_cue_cap_x_cap_and_shortfall():
    # Build 5 independent candidate groups with distinct rows & y, testing x cap=2 and deterministic seed.
    rows = np.arange(20 * 12, dtype=np.uint16).reshape(20, 12)
    idx = _make_index(rows)
    pool = []
    # 3 groups share x=3, 2 groups share x=4; each has unique y (12..16) and distinct rows.
    specs = [(12, 3, (6, 7)), (13, 3, (8, 9)), (14, 3, (10, 11)), (15, 4, (6, 8)), (16, 4, (7, 9))]
    for i, (y, x, cues) in enumerate(specs):
        base = 4 * i
        pool.append(prep.MainGroup(
            y=y, x=x, cues=cues,
            a=(shared_pairs.Hit(base, 10, 8), shared_pairs.Hit(base + 1, 10, 8)),
            b=(shared_pairs.Hit(base + 2, 10, 8), shared_pairs.Hit(base + 3, 10, 8)),
            p_docs=1, p_raw=1,
        ))
    pool.sort(key=lambda g: (g.a_key, g.b_key))

    selected, s1, s2, receipt = prep.select_main_groups(pool, rows, idx, seed=prep.SELECT_SEED, max_per_x=2, limit=4)
    assert receipt['stage1_selected'] == 5
    assert receipt['stage2_after_x_cap'] == 4 and receipt['x_cap'] == 1
    assert len(selected) == 4 and receipt['shortfall'] == 0
    # Verify exact permutation order matches np.random.default_rng(1132026).permutation(5).
    perm = np.random.default_rng(prep.SELECT_SEED).permutation(len(pool)).tolist()
    assert s1 == perm
    assert sum(g.x == 3 for g in selected) == 2 and sum(g.x == 4 for g in selected) == 2

    # Cue cap <= 2 skips a 3rd group reusing cue 6.
    rows_ext = np.arange(24 * 12, dtype=np.uint16).reshape(24, 12)
    idx_ext = _make_index(rows_ext)
    extra = prep.MainGroup(
        y=17, x=5, cues=(6, 10),
        a=(shared_pairs.Hit(20, 10, 8), shared_pairs.Hit(21, 10, 8)),
        b=(shared_pairs.Hit(22, 10, 8), shared_pairs.Hit(23, 10, 8)),
        p_docs=1, p_raw=1,
    )
    _, _, _, rec2 = prep.select_main_groups(
        sorted([*pool, extra], key=lambda g: (g.a_key, g.b_key)), rows_ext, idx_ext, max_per_x=5, limit=10
    )
    assert rec2['cue_limit'] == 1 and rec2['shortfall'] == 5


def test_assembly_fixed_last_b_cross_dedup_filler_seal_and_no_patch_recursion(tmp_path):
    tokenizer, groups, lex = _make_synth_lexicon()
    width, length = 8, 16
    # Build 28 distinct rows: 0..13 in A (span 0..14), 14..27 in B (span 14..28)
    rows = np.zeros((28, length), dtype=np.uint16)
    for r in range(28):
        rows[r] = _distinct_prefix(1000 + r, length)
    # 2 main groups (y=12, 13; fixed last x=3, 4) using A rows 0..3 and B rows 14..17
    # Main group 0: y=12, x=3, cues=(6 'cat', 7 'dog')
    rows[0] = _make_row(100, length, 10, 6, 3, 12, pre_c=30)
    rows[14] = _make_row(101, length, 10, 6, 3, 12, pre_c=31)
    rows[1] = _make_row(102, length, 10, 7, 3, 12, pre_c=32)
    rows[15] = _make_row(103, length, 10, 7, 3, 12, pre_c=33)
    # Main group 1: y=13, x=4, cues=(8 'fox', 9 'owl')
    rows[2] = _make_row(104, length, 10, 8, 4, 13, pre_c=34)
    rows[16] = _make_row(105, length, 10, 8, 4, 13, pre_c=35)
    rows[3] = _make_row(106, length, 10, 9, 4, 13, pre_c=36)
    rows[17] = _make_row(107, length, 10, 9, 4, 13, pre_c=37)

    # E115 filler candidates:
    # Filler 0: conflicts on y=12 (must be skipped!)
    # Filler 1: conflicts on row 0 (must be skipped!)
    # Filler 2 (y=14, cues 'cat'/'filler' -> overlaps lexical 'cat' with main! recorded, allowed): A 4,5; B 18,19
    rows[4] = _make_row(108, length, 10, 24, 6, 14, pre_c=38)   # 1-token cue [6] at pos 9
    rows[18] = _make_row(109, length, 10, 25, 6, 14, pre_c=39)
    rows[5] = _make_row(110, length, 10, 26, 22, 14, pre_c=40)  # 1-token cue [22] at pos 9
    rows[19] = _make_row(111, length, 10, 27, 22, 14, pre_c=41)
    # Filler 3 (y=15, cues 'elk'/'other'): A 6,7; B 20,21
    rows[6] = _make_row(112, length, 10, 28, 11, 15, pre_c=42)
    rows[20] = _make_row(113, length, 10, 29, 11, 15, pre_c=43)
    rows[7] = _make_row(114, length, 10, 30, 23, 15, pre_c=44)
    rows[21] = _make_row(115, length, 10, 31, 23, 15, pre_c=45)
    # Make sure filler rows 4..7 and 18..21 have distinct pre_cue at pos 8 (cue_pos - 1 = 8)
    rows[4, 8], rows[18, 8] = 46, 47
    rows[5, 8], rows[19, 8] = 48, 49
    rows[6, 8], rows[20, 8] = 50, 51
    rows[7, 8], rows[21, 8] = 52, 53
    index = _make_index(rows)

    main_groups = [
        prep.MainGroup(12, 3, (6, 7), (shared_pairs.Hit(0, 10, 8), shared_pairs.Hit(1, 10, 8)),
                       (shared_pairs.Hit(14, 10, 8), shared_pairs.Hit(15, 10, 8)), 0, 0),
        prep.MainGroup(13, 4, (8, 9), (shared_pairs.Hit(2, 10, 8), shared_pairs.Hit(3, 10, 8)),
                       (shared_pairs.Hit(16, 10, 8), shared_pairs.Hit(17, 10, 8)), 0, 0),
    ]
    empty_exp = dict(lex_docs=prep.Counter(), raw_total=prep.Counter(), word_docs=prep.Counter())
    main_table = prep.export_main_table(main_groups, rows, lex, empty_exp, empty_exp, width=width, panel=True)
    evidence = prep.export_main_table(main_groups, rows, lex, empty_exp, empty_exp, width=width, panel=False)

    # Construct synthetic E115 panel with 4 rows (2 conflicting, 2 clean)
    src = np.array([
        [[8, 9], [22, 23]],     # filler 0: y=12 conflict
        [[0, 10], [24, 25]],    # filler 1: row 0 conflict
        [[4, 5], [18, 19]],     # filler 2: clean, cue 'cat' overlaps main
        [[6, 7], [20, 21]],     # filler 3: clean
    ], dtype=np.int64)
    tgt = np.full((4, 2, 2), 10, dtype=np.int64)
    cpos = np.full((4, 2, 2), 9, dtype=np.int64)
    pstart = tgt - width
    bpe = np.full((4, 2, 4), -1, dtype=np.int64)
    bpe[0, :, 0] = [6, 22]
    bpe[1, :, 0] = [11, 23]
    bpe[2, :, 0] = [6, 22]
    bpe[3, :, 0] = [11, 23]
    prefixes_f = rows[src[..., None], pstart[..., None] + np.arange(width)]
    b_cross_f = prefixes_f[:, 1].copy()
    for i in range(4):
        b_cross_f[i, :, -1:] = bpe[i, ::-1, :1]
    e115_panel = dict(
        y=np.array([12, 16, 14, 15], dtype=np.int64),
        y_group=groups[[12, 16, 14, 15]],
        cues=np.array([[b'cat', b'filler'], [b'elk', b'other'], [b'cat', b'filler'], [b'elk', b'other']], dtype='S'),
        cue_bpe=bpe,
        cue_bpe_width=np.ones((4, 2), dtype=np.int64),
        cue_last_bpe=bpe[:, :, 0],
        cue_last_bpe_equal=bpe[:, 0, 0] == bpe[:, 1, 0],
        source_row=src,
        target_pos=tgt,
        cue_pos=cpos,
        prefix_start=pstart,
        cue_offset=cpos - pstart,
        pre_cue_token=rows[src, cpos - 1].astype(np.int64),
        prefixes=prefixes_f,
        b_cross=b_cross_f,
        b_cross_offset=(cpos - pstart)[:, 1],
        arm_context=shared_pairs.arm_contexts(4),
        parent_cue_docs=np.zeros((4, 2), dtype=np.int32),
        continuation_cue_docs=np.zeros((4, 2), dtype=np.int32),
        parent_y_docs=np.zeros(4, dtype=np.int32),
        continuation_y_docs=np.zeros(4, dtype=np.int32),
        parent_adjacent_docs=np.zeros((4, 2), dtype=np.int32),
        continuation_adjacent_docs=np.zeros((4, 2), dtype=np.int32),
        parent_together_docs=np.zeros((4, 2), dtype=np.int32),
        continuation_together_docs=np.zeros((4, 2), dtype=np.int32),
    )

    # Seal synthetic E115 dir and verify open_e115_source does NOT recurse under e115_prepare.open_prepared patch.
    e115_dir = tmp_path / 'e115'
    e115_dir.mkdir()
    np.savez_compressed(e115_dir / 'pairs.npz', **e115_panel)
    np.savez_compressed(e115_dir / 'evidence.npz', **e115_panel)
    e115_summary = dict(
        artifacts=dict(
            pairs=dict(file='pairs.npz', sha256=prep.u.sha(e115_dir / 'pairs.npz')),
            evidence=dict(file='evidence.npz', sha256=prep.u.sha(e115_dir / 'evidence.npz')),
        ),
        schema=dict(pairs=e115_prepare.schema(e115_panel), evidence=e115_prepare.schema(e115_panel)),
        sources={},
    )
    prep.u.save(e115_dir / 'summary.json', e115_summary)
    prep.u.seal(e115_dir, dict(kind=e115_prepare.KIND, summary=e115_summary))

    with patch.object(e115_train.prepare, 'open_prepared', prep.open_prepared):
        loaded_e115, _, _, e115_binding = prep.open_e115_source(e115_dir)
    assert loaded_e115['y'].tolist() == [12, 16, 14, 15]

    merged, filler_audit = prep.assemble_panel(main_table, loaded_e115, rows, index, total_limit=4)
    assert filler_audit['target_conflict'] == 1
    assert filler_audit['document_conflict'] == 1
    assert filler_audit['e115_indices'] == [2, 3]
    assert filler_audit['cue_overlap_words'] == ['cat']

    spans = ((0, 14), (14, 28), (28, 28))
    prep.audit_panel(merged, rows, index, lex, spans=spans, width=width)
    # Main groups keep last token fixed; filler groups swap last token.
    assert merged['fixed_last'].tolist() == [True, True, False, False]
    assert merged['cue_last_bpe_equal'].tolist() == [True, True, False, False]
    np.testing.assert_array_equal(merged['b_cross'][:2, :, -1], merged['prefixes'][:2, 1, :, -1])
    assert (merged['b_cross'][:2, :, -2] != merged['prefixes'][:2, 1, :, -2]).all()
    assert (merged['b_cross'][2:, :, -1] != merged['prefixes'][2:, 1, :, -1]).all()
    np.testing.assert_array_equal(merged['arm_context'], shared_pairs.arm_contexts(4))

    # Seal E120 dir and reopen through the exact patched path Astra uses.
    out_dir = tmp_path / 'e120_out'
    summary = dict(sources=dict(e115=e115_binding), group_count=4, main_group_count=2, filler_group_count=2)
    prep.write_outputs(out_dir, merged, evidence, summary)
    with patch.object(e115_train.prepare, 'open_prepared', prep.open_prepared):
        re_panel, re_ev, re_sum = e115_train.prepare.open_prepared(out_dir)
    np.testing.assert_array_equal(re_panel['y'], merged['y'])
    np.testing.assert_array_equal(re_ev['y'], evidence['y'])
    assert re_sum['group_count'] == 4
