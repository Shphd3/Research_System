from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from pair_words import build, convert, decode


def _make_x(scheme_ids: np.ndarray, words: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = len(scheme_ids)
    x = rng.integers(0, 71, size=(N, 45), dtype=np.uint8)
    x[:, 42] = 71
    x[:, 43] = words[scheme_ids].astype(np.uint8)
    x[:, 44] = 72
    return x


def test_build_determinism_randomness_and_combinatorial_invariants():
    # Determinism for identical seed
    p0_a = build(0)
    p0_b = build(0)
    assert p0_a.shape == (13, 2) and p0_a.dtype == np.int64
    assert np.array_equal(p0_a, p0_b)

    # Exact RNG replay check
    rng = np.random.default_rng([19, 171219])
    pool = rng.permutation(np.arange(74, 82, dtype=np.int64))
    a_ref, b_ref = pool[:4], pool[4:]
    p19 = build(19)
    assert p19[0].tolist() == [73, 72]
    for rows, shift in (([1, 2, 5, 6], 0), ([3, 4, 7, 8], 1), ([9, 10, 11, 12], 2)):
        perm = rng.permutation(4)
        assert np.array_equal(p19[rows, 0], a_ref[perm])
        assert np.array_equal(p19[rows, 1], b_ref[(perm + shift) % 4])

    # Randomness across seeds
    built = [build(s) for s in (0, 1, 2, 7, 42)]
    assert len({tuple(p.reshape(-1).tolist()) for p in built}) == len(built)

    # Structural invariants across multiple seeds
    for p in built:
        assert p[0].tolist() == [73, 72]
        a_set = set(p[1:, 0].tolist())
        b_set = set(p[1:, 1].tolist())
        assert len(a_set) == 4 and len(b_set) == 4
        assert a_set.isdisjoint(b_set)
        assert a_set | b_set == set(range(74, 82))

        # All 13 pairs unique; novel pairs 9..12 disjoint from seen pairs 0..8
        all_pairs = [tuple(row.tolist()) for row in p]
        assert len(set(all_pairs)) == 13
        seen_pairs = set(all_pairs[:9])
        novel_pairs = set(all_pairs[9:])
        assert seen_pairs.isdisjoint(novel_pairs)

        # Each of the three 4-row groups covers A once in slot 0 and B once in slot 1
        for grp in ([1, 2, 5, 6], [3, 4, 7, 8], [9, 10, 11, 12]):
            assert set(p[grp, 0].tolist()) == a_set
            assert set(p[grp, 1].tolist()) == b_set


def test_marginal_frequency_invariance_across_dose_swaps():
    pairs = build(123)
    g1 = np.array([1, 2, 5, 6], dtype=np.int64)
    g2 = np.array([3, 4, 7, 8], dtype=np.int64)
    g_new = np.array([9, 10, 11, 12], dtype=np.int64)

    def _word_hists(w1: int, w2: int):
        ids = np.concatenate([np.repeat(g1, w1), np.repeat(g2, w2)])
        chosen = pairs[ids]
        h0 = np.bincount(chosen[:, 0], minlength=86)
        h1 = np.bincount(chosen[:, 1], minlength=86)
        return h0, h1, chosen

    h0_a, h1_a, ch_a = _word_hists(5, 2)
    h0_b, h1_b, ch_b = _word_hists(2, 5)
    h0_c, h1_c, _ = _word_hists(7, 0)
    h0_d, h1_d, _ = _word_hists(0, 7)

    # Swapping doses between the two groups leaves EVERY word's slot-0 and slot-1 frequency identical
    assert np.array_equal(h0_a, h0_b) and np.array_equal(h1_a, h1_b)
    assert np.array_equal(h0_a, h0_c) and np.array_equal(h1_a, h1_c)
    assert np.array_equal(h0_a, h0_d) and np.array_equal(h1_a, h1_d)

    # Yet the pair frequencies genuinely differ when doses are swapped
    pair_counts_a = np.bincount(ch_a[:, 0] * 256 + ch_a[:, 1])
    pair_counts_b = np.bincount(ch_b[:, 0] * 256 + ch_b[:, 1])
    assert not np.array_equal(pair_counts_a, pair_counts_b)

    # Novel group has identical unigram distribution per slot (scaled by total count)
    h0_new = np.bincount(pairs[np.repeat(g_new, 7), 0], minlength=86)
    h1_new = np.bincount(pairs[np.repeat(g_new, 7), 1], minlength=86)
    assert np.array_equal(h0_new, h0_a) and np.array_equal(h1_new, h1_a)


def test_convert_and_decode_roundtrip_and_no_overwrite():
    pairs = build(55)
    rng = np.random.default_rng(77)
    words = np.concatenate(
        [np.array([73], dtype=np.int64), rng.permutation(np.arange(74, 86, dtype=np.int64))]
    )

    ids_pre = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
    ids_tail = np.array([0, 9, 10, 11, 12, 9, 1, 8, 12], dtype=np.int64)
    arrays = {
        "pre_x": _make_x(ids_pre, words, seed=1),
        "pre_y": np.arange(len(ids_pre), dtype=np.uint8),
        "tail_x": _make_x(ids_tail, words, seed=2),
        "tail_y": np.arange(len(ids_tail), dtype=np.int64),
        "rare_count": np.array([0, 1, 1, 0], dtype=np.int64),
    }
    snaps = {k: v.copy() for k, v in arrays.items()}
    pairs_snap = pairs.copy()

    converted = convert(arrays, words, pairs)

    # Originals are completely untouched and returned arrays are independent deep copies
    assert set(converted.keys()) == set(arrays.keys())
    for k in arrays:
        assert np.array_equal(arrays[k], snaps[k])
        assert converted[k] is not arrays[k]
        assert not np.shares_memory(converted[k], arrays[k])
    assert np.array_equal(pairs, pairs_snap)

    # Non-_x fields equal originals; _x fields preserve cols 0..42 and replace 43..44
    for k in ("pre_y", "tail_y", "rare_count"):
        assert np.array_equal(converted[k], arrays[k])
        assert converted[k].dtype == arrays[k].dtype

    for key, exp_ids in (("pre_x", ids_pre), ("tail_x", ids_tail)):
        cx = converted[key]
        assert cx.dtype == np.uint8 and cx.shape == arrays[key].shape
        assert np.array_equal(cx[:, :43], arrays[key][:, :43])
        assert np.array_equal(cx[:, 43:45], pairs[exp_ids].astype(np.uint8))

        # Inverse decode recovers exact 0..12 scheme IDs without modifying cx
        cx_snap = cx.copy()
        dec = decode(cx, pairs)
        assert dec.dtype == np.int64 and dec.shape == (len(exp_ids),)
        assert np.array_equal(dec, exp_ids)
        assert np.array_equal(words[dec], arrays[key][:, 43].astype(np.int64))
        assert np.array_equal(cx, cx_snap)


def test_invalid_inputs_raise_value_error():
    pairs = build(9)
    words = np.arange(73, 86, dtype=np.int64)
    x_ok = _make_x(np.arange(13, dtype=np.int64), words, seed=3)
    c_ok = convert({"a_x": x_ok}, words, pairs)["a_x"]

    # build failures
    for bad_seed in (-1, True, False, 1.5, "0"):
        with pytest.raises(ValueError):
            build(bad_seed)

    # convert failures: bad words
    bad_words_0 = words.copy()
    bad_words_0[0] = 72
    with pytest.raises(ValueError):
        convert({"a_x": x_ok}, bad_words_0, pairs)
    bad_words_dup = words.copy()
    bad_words_dup[2] = bad_words_dup[1]
    with pytest.raises(ValueError):
        convert({"a_x": x_ok}, bad_words_dup, pairs)
    with pytest.raises(ValueError):
        convert({"a_x": x_ok}, words.astype(np.int32), pairs)

    # convert failures: bad pairs
    bad_pairs_0 = pairs.copy()
    bad_pairs_0[0, 1] = 71
    with pytest.raises(ValueError):
        convert({"a_x": x_ok}, words, bad_pairs_0)
    bad_pairs_dup = pairs.copy()
    bad_pairs_dup[5] = bad_pairs_dup[1]
    with pytest.raises(ValueError):
        convert({"a_x": x_ok}, words, bad_pairs_dup)
    with pytest.raises(ValueError):
        convert({"a_x": x_ok}, words, pairs.astype(np.int32))
    bad_pairs_oob = pairs.copy()
    bad_pairs_oob[1, 0] = 256
    with pytest.raises(ValueError):
        convert({"a_x": x_ok}, words, bad_pairs_oob)

    # convert failures: bad _x arrays
    with pytest.raises(ValueError):
        convert({"a_x": x_ok[:0]}, words, pairs)
    with pytest.raises(ValueError):
        convert({"a_x": x_ok[:, :44]}, words, pairs)
    with pytest.raises(ValueError):
        convert({"a_x": x_ok.astype(np.int64)}, words, pairs)
    x_bad42 = x_ok.copy()
    x_bad42[0, 42] = 70
    with pytest.raises(ValueError):
        convert({"a_x": x_bad42}, words, pairs)
    x_bad44 = x_ok.copy()
    x_bad44[0, 44] = 71
    with pytest.raises(ValueError):
        convert({"a_x": x_bad44}, words, pairs)
    x_bad43 = x_ok.copy()
    x_bad43[0, 43] = 86
    with pytest.raises(ValueError):
        convert({"a_x": x_bad43}, words, pairs)

    # decode failures: bad x shape/dtype/col42 and invalid pairs (including unused 4th shift & swapped pair)
    with pytest.raises(ValueError):
        decode(c_ok[:0], pairs)
    with pytest.raises(ValueError):
        decode(c_ok[:, :44], pairs)
    with pytest.raises(ValueError):
        decode(c_ok.astype(np.int64), pairs)
    c_bad42 = c_ok.copy()
    c_bad42[0, 42] = 0
    with pytest.raises(ValueError):
        decode(c_bad42, pairs)

    # Swapped (B, A) pair is not in pairs
    c_swap = c_ok.copy()
    c_swap[1, 43], c_swap[1, 44] = c_swap[1, 44], c_swap[1, 43]
    with pytest.raises(ValueError):
        decode(c_swap, pairs)

    # Unused 4th cyclic shift (A[0], B[3]) is not in pairs
    rng_ref = np.random.default_rng([9, 171219])
    pool_ref = rng_ref.permutation(np.arange(74, 82, dtype=np.int64))
    a0, b3 = int(pool_ref[0]), int(pool_ref[7])
    c_unused = c_ok.copy()
    c_unused[1, 43] = a0
    c_unused[1, 44] = b3
    with pytest.raises(ValueError):
        decode(c_unused, pairs)

    # Bad pairs passed to decode
    with pytest.raises(ValueError):
        decode(c_ok, bad_pairs_dup)


if __name__ == "__main__":
    test_build_determinism_randomness_and_combinatorial_invariants()
    test_marginal_frequency_invariance_across_dose_swaps()
    test_convert_and_decode_roundtrip_and_no_overwrite()
    test_invalid_inputs_raise_value_error()
    print("All pair_words tests passed.")
