from __future__ import annotations

import numpy as np

import nested_probe
from nested_probe import packed_gram, select_parents


def _dense_gram_ref(x: np.ndarray, dim: int) -> np.ndarray:
    arr = np.asarray(x)
    z = np.zeros((arr.shape[0], dim), dtype=np.float64)
    rows, cols = np.nonzero(arr >= 0)
    z[rows, arr[rows, cols].astype(np.int64)] = 1.0
    return z.T @ z


def _select_parents_ref(
    observed: np.ndarray,
    expected: np.ndarray,
    cf: np.ndarray,
    cg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    f_dim, g_dim = observed.shape
    parent = np.full(f_dim, -1, dtype=np.int64)
    wrong = np.full(f_dim, -1, dtype=np.int64)
    for i in range(f_dim):
        cands = [j for j in range(g_dim) if cg[j] >= 2.0 * cf[i]]
        if len(cands) < 2:
            continue
        best_j = max(
            cands,
            key=lambda j: (
                (float(observed[i, j]) - float(expected[i, j]))
                / np.sqrt(float(expected[i, j]) + 32.0),
                -j,
            ),
        )
        other = [j for j in cands if j != best_j]
        best_w = min(
            other,
            key=lambda j: (abs(float(cg[j]) - float(cg[best_j])), j),
        )
        parent[i] = best_j
        wrong[i] = best_w
    return parent, wrong


def _make_sparse_rows(
    rng: np.random.Generator,
    n_rows: int,
    k_cols: int,
    dim: int,
    max_active: int,
    dtype: np.dtype = np.int32,
) -> np.ndarray:
    x = np.full((n_rows, k_cols), -1, dtype=dtype)
    for i in range(n_rows):
        cnt = int(rng.integers(0, max_active + 1))
        if cnt > 0:
            feats = rng.choice(dim, size=cnt, replace=False)
            slots = rng.choice(k_cols, size=cnt, replace=False)
            x[i, slots] = feats
    return x


def test_packed_gram_unsorted_and_multiple_empty_slots() -> None:
    rng = np.random.default_rng(0)
    x = _make_sparse_rows(rng, n_rows=120, k_cols=12, dim=40, max_active=8)
    explicit = np.array(
        [
            [-1, 5, -1, -1, 1, -1, 3, -1, -1, -1, -1, -1],
            [7, -1, -1, 2, -1, -1, -1, 0, -1, -1, -1, -1],
        ],
        dtype=np.int32,
    )
    x = np.vstack([explicit, x])

    got = packed_gram(x, 40)
    ref = _dense_gram_ref(x, 40)

    assert got.shape == (40, 40)
    assert got.dtype == np.float64
    assert np.array_equal(got, ref)


def test_packed_gram_non_contiguous_inputs() -> None:
    rng = np.random.default_rng(1)
    base = _make_sparse_rows(rng, n_rows=32, k_cols=10, dim=30, max_active=6)

    strided = base[::2, ::-2]
    assert not strided.flags["C_CONTIGUOUS"]
    got_strided = packed_gram(strided, 30)
    assert got_strided.dtype == np.float64
    assert np.array_equal(got_strided, _dense_gram_ref(strided, 30))

    transposed = np.ascontiguousarray(base[:14, :8].T).T
    assert not transposed.flags["C_CONTIGUOUS"]
    got_transposed = packed_gram(transposed, 30)
    assert got_transposed.dtype == np.float64
    assert np.array_equal(got_transposed, _dense_gram_ref(transposed, 30))


def test_packed_gram_single_activation() -> None:
    x_multi_col = np.array(
        [[-1, 2, -1], [0, -1, -1], [-1, -1, 2], [-1, 4, -1]], dtype=np.int32
    )
    got_multi = packed_gram(x_multi_col, 5)
    assert got_multi.dtype == np.float64
    assert np.array_equal(got_multi, np.diag([1.0, 0.0, 2.0, 0.0, 1.0]))

    x_one_col = np.array([[3], [-1], [3], [1]], dtype=np.int32)
    got_one = packed_gram(x_one_col, 5)
    assert got_one.dtype == np.float64
    assert np.array_equal(got_one, np.diag([0.0, 1.0, 0.0, 2.0, 0.0]))


def test_packed_gram_all_empty_rows() -> None:
    all_empty = np.full((10, 6), -1, dtype=np.int32)
    got_empty = packed_gram(all_empty, 7)
    assert got_empty.shape == (7, 7)
    assert got_empty.dtype == np.float64
    assert np.array_equal(got_empty, np.zeros((7, 7), dtype=np.float64))

    mixed = np.array(
        [[-1, -1, -1], [2, -1, 0], [-1, -1, -1], [0, 2, -1]], dtype=np.int32
    )
    got_mixed = packed_gram(mixed, 4)
    assert got_mixed.dtype == np.float64
    assert np.array_equal(got_mixed, _dense_gram_ref(mixed, 4))


def test_packed_gram_indices_above_255_and_int16_overflow() -> None:
    dim = 1700
    x = np.array(
        [
            [1699, -1, 256, -1, 1000],
            [-1, 1698, 1699, -1, -1],
            [256, 1698, -1, 1699, -1],
            [-1, -1, -1, -1, -1],
        ],
        dtype=np.int16,
    )

    ref = _dense_gram_ref(x, dim)
    got = packed_gram(x, dim)
    assert got.shape == (dim, dim)
    assert got.dtype == np.float64
    assert np.array_equal(got, ref)

    got_int16_dim = packed_gram(x, np.int16(dim))
    assert got_int16_dim.dtype == np.float64
    assert np.array_equal(got_int16_dim, ref)


def test_packed_gram_multi_chunk_and_buffer_flush(monkeypatch) -> None:
    rng = np.random.default_rng(2)
    x = _make_sparse_rows(
        rng, n_rows=50, k_cols=10, dim=35, max_active=9, dtype=np.int16
    )
    monkeypatch.setattr(nested_probe, "_ROW_CHUNK", 7)
    monkeypatch.setattr(nested_probe, "_PAIR_BUDGET", 11)

    got = packed_gram(x, 35)
    ref = _dense_gram_ref(x, 35)
    assert got.dtype == np.float64
    assert np.array_equal(got, ref)


def test_select_parents_excess_and_shrinkage() -> None:
    cf = np.array([10.0, 10.0, 10.0])
    cg = np.array([19.0, 20.0, 50.0, 100.0, 105.0])
    observed = np.array(
        [
            [100.0, 100.0, 20.0, 30.0, 10.0],
            [50.0, 4.0, 0.0, 76.0, 0.0],
            [50.0, 10.0, 0.0, 0.0, 0.0],
        ]
    )
    expected = np.array(
        [
            [0.0, 95.0, 4.0, 20.0, 10.0],
            [0.0, 0.0, 0.0, 68.0, 10.0],
            [0.0, 14.0, 32.0, 68.0, 68.0],
        ]
    )

    parent, wrong = select_parents(observed, expected, cf, cg)

    assert parent.dtype == np.int64
    assert wrong.dtype == np.int64
    assert np.array_equal(parent, np.array([2, 3, 1], dtype=np.int64))
    assert np.array_equal(wrong, np.array([1, 4, 2], dtype=np.int64))


def test_select_parents_tie_breaking() -> None:
    cf = np.array([5.0, 5.0, 5.0])
    cg = np.array([20.0, 30.0, 40.0, 50.0, 30.0])
    observed = np.array(
        [
            [0.0, 16.0, 16.0, 0.0, 16.0],
            [0.0, 0.0, 16.0, 0.0, 0.0],
            [5.0, 5.0, 5.0, 5.0, 5.0],
        ]
    )
    expected = np.array(
        [
            [0.0, 4.0, 4.0, 0.0, 4.0],
            [0.0, 0.0, 4.0, 0.0, 0.0],
            [5.0, 5.0, 5.0, 5.0, 5.0],
        ]
    )

    parent, wrong = select_parents(observed, expected, cf, cg)

    assert parent.dtype == np.int64
    assert wrong.dtype == np.int64
    assert np.array_equal(parent, np.array([1, 2, 0], dtype=np.int64))
    assert np.array_equal(wrong, np.array([4, 1, 1], dtype=np.int64))


def test_select_parents_insufficient_candidates() -> None:
    cf = np.array([50.0, 20.0, 10.0, 5.0])
    cg = np.array([10.0, 20.0, 40.0])
    observed = np.array(
        [
            [10.0, 10.0, 10.0],
            [10.0, 10.0, 10.0],
            [50.0, 2.0, 10.0],
            [20.0, 2.0, 2.0],
        ]
    )
    expected = np.zeros_like(observed)

    parent, wrong = select_parents(observed, expected, cf, cg)

    assert parent.dtype == np.int64
    assert wrong.dtype == np.int64
    assert np.array_equal(parent, np.array([-1, -1, 2, 0], dtype=np.int64))
    assert np.array_equal(wrong, np.array([-1, -1, 1, 1], dtype=np.int64))

    parent_g1, wrong_g1 = select_parents(
        np.ones((3, 1)),
        np.zeros((3, 1)),
        np.array([1.0, 2.0, 3.0]),
        np.array([100.0]),
    )
    assert parent_g1.dtype == np.int64
    assert wrong_g1.dtype == np.int64
    assert np.array_equal(parent_g1, np.array([-1, -1, -1], dtype=np.int64))
    assert np.array_equal(wrong_g1, np.array([-1, -1, -1], dtype=np.int64))


def test_select_parents_matches_bruteforce_reference() -> None:
    rng = np.random.default_rng(3)
    f_dim, g_dim = 40, 15
    cf = rng.integers(0, 12, size=f_dim).astype(np.float64)
    cg = rng.integers(0, 20, size=g_dim).astype(np.float64)
    observed = rng.integers(0, 30, size=(f_dim, g_dim)).astype(np.float64)
    expected = rng.integers(0, 30, size=(f_dim, g_dim)).astype(np.float64)

    got_parent, got_wrong = select_parents(observed, expected, cf, cg)
    ref_parent, ref_wrong = _select_parents_ref(observed, expected, cf, cg)

    assert got_parent.dtype == np.int64
    assert got_wrong.dtype == np.int64
    assert np.array_equal(got_parent, ref_parent)
    assert np.array_equal(got_wrong, ref_wrong)

# Independent integration tests for the full fit, including the Schur solve.
from nested_probe import run, _rotate


def _draw(seed, n):
    rng = np.random.default_rng(seed)

    def side(p):
        u = np.clip(rng.uniform(size=(n, len(p))), 1.e-10, 1.)
        ids = np.argsort(-np.log(u) / np.asarray(p)[None], axis=1)[:, :3]
        return ids, np.ones(ids.shape, np.float32)

    f = side([10, 10, 10, 10, 10, 10, 8, 8, 6, 4, 2, 1])
    g = side([20, 18, 15, 8, 7, 6, 5, 4, 3, 3, 2, 2])
    return rng.integers(0, 5, n), f, g, rng.uniform(size=(n, 6))


def test_joint_matches_direct_dense_ridge_and_labels_absent(tmp_path):
    t, f, g, l = _draw(1221, 4096)
    u, a, c, _ = _draw(1222, 1024)
    u[0] = 7  # Word unseen on DEV.
    pred = run(tmp_path, t, l, f, g, u, a, c, width=12, span=32)
    with np.load(tmp_path/'nested_fit.npz') as z:
        fi, gi, roots = z['fine_id'], z['common_id'], z['parent']
        assert np.count_nonzero(roots >= 0) > 0

        def direct(tok, one, two):
            first, second = one[0], two[0]
            fs = (first[:, :, None] == fi).any(1)
            gs = (second[:, :, None] == gi).any(1)
            both = fs & gs[:, roots] & (roots >= 0)
            return np.column_stack((np.eye(8)[tok], fs, gs, both))

        dev, test = direct(t, f, g), direct(u, a, c)
        y = l - l.mean(1, keepdims=True)
        prior = np.zeros((dev.shape[1], 6))
        prior[:8] = y.mean(0)
        b = np.linalg.solve(dev.T @ dev + 32 * np.eye(len(prior)), dev.T @ y + 32 * prior)
        np.testing.assert_allclose(test @ b, pred['nested'], atol=1.e-12)
        np.testing.assert_array_equal(z['doc_hit'], test[:, -len(fi):].sum(1).reshape(-1, 32).sum(1))
        group, fake, beta = z['group'], z['fake'], z['additive']
        for lab, key in ((group, 'prototype'), (fake, 'placebo')):
            proto = z[key]
            for i in range(len(lab)):
                rest = np.where((lab == lab[i]) & (np.arange(len(lab)) != i))[0]
                expected = beta[rest].mean(0) if len(rest) else np.zeros(6)
                np.testing.assert_allclose(proto[i], expected, atol=1.e-12)
        assert np.array_equal(u[z['rotation']], u)

    repeated = tmp_path/'other'
    repeated.mkdir()
    other = run(repeated, t, l+np.linspace(0, 1., len(l))[:, None],
                f, g, u, (a[0], a[1]*123), (c[0], c[1]*.01), width=12, span=32)
    assert set(other) == {'fine', 'common', 'additive', 'nested', 'shuffled',
                          'cluster', 'cluster_wrong', 'within_token'}
    for key in other:
        np.testing.assert_allclose(other[key], pred[key], atol=1.e-12)


def test_within_word_permutation():
    t = np.asarray([7, 0, 1, 0, 5, 1, 2, 0, 0])
    ids = _rotate(t)
    assert np.array_equal(np.sort(ids), np.arange(len(t)))
    assert np.array_equal(t, t[ids])
    assert np.array_equal(ids == np.arange(len(t)), np.bincount(t)[t] == 1)



def _single(v):
    return v[:, None], np.ones((len(v), 1))


def test_shared_expert_pair_control(tmp_path):
    # Sixteen rare features implement four shared prediction functions.
    def sample(seed):
        rng = np.random.default_rng(seed)
        n = 32768
        t = rng.integers(0, 12, n)
        p = np.r_[np.repeat(.02, 16), np.repeat(.0425, 16)]
        f = rng.choice(32, size=n, p=p)
        g = rng.integers(0, 32, n)
        y = np.ones((n, 6))
        y[f >= 16] = .5
        y[np.flatnonzero(f < 16), f[f < 16] % 4] = 0
        return t, y, _single(f), _single(g)

    t, y, f, g = sample(7127)
    u, held, a, c = sample(7132)
    pred = run(tmp_path, t, y, f, g, u, a, c, width=32, span=256)
    valid = a[0].ravel() < 16
    rates = {k: (held[np.arange(len(u)), s.argmin(1)][valid] == 0).mean()
             for k, s in pred.items()}
    assert rates['cluster'] > .99 and rates['cluster_wrong'] < .55


def test_same_word_confounding_control(tmp_path):
    # F0 and G0 both indicate t=0, but are independent conditional on t.
    ids = np.indices((4, 32, 32, 8)).reshape(4, -1)
    t, a, b = ids[:3]
    f = t * 4 + np.where(a < 2, 0, np.where(a < 7, 1, np.where(a < 16, 2, 3)))
    g = np.where(b < 16, t, 4 + t * 3 + b % 3)
    y = np.zeros((len(t), 6))
    run(tmp_path, t, y, _single(f), _single(g), t, _single(f), _single(g),
        width=16, span=256)
    with np.load(tmp_path/'nested_fit.npz') as z:
        np.testing.assert_allclose(z['observed'], z['expected'], atol=1.e-9)
        np.testing.assert_allclose(z['doc_hit'].sum(), z['doc_null'].sum(), atol=1.e-9)
        i = int(np.flatnonzero(z['fine_id'] == 0)[0])
        j = int(np.flatnonzero(z['common_id'] == 0)[0])
        assert z['observed'][i, j] == 256
        assert z['cf'][0] * z['cg'][0] / len(t) == 64


def test_nonadditive_combination_control(tmp_path):
    # Selecting the right function for an XOR requires the correct parent.
    def fixture(seed):
        rng = np.random.default_rng(seed)
        n = 32768
        t = rng.integers(0, 16, n)
        f = rng.choice(16, p=np.array([.035] * 8 + [.09] * 8), size=n)
        g = rng.choice(16, p=np.array([.25, .23, .18, .14] + [.2/12] * 12), size=n)
        g[(f == 0) & (rng.random(n) < .45)] = 0
        y = np.ones((n, 6), float) * 4
        y[np.arange(n), np.logical_xor(f == 0, g == 0).astype(int)] = 0
        return t, y, _single(f), _single(g)

    t, y, f, g = fixture(19)
    u, held, a, c = fixture(27)
    scores = run(tmp_path, t, y, f, g, u, a, c, width=16, seed=61, span=256)
    hits = {k: (held[np.arange(len(u)), v.argmin(1)] == 0).mean()
            for k, v in scores.items()}
    with np.load(tmp_path/'nested_fit.npz') as z:
        i = int(np.flatnonzero(z['fine_id'] == 0)[0])
        assert z['common_id'][z['parent'][i]] == 0
    assert hits['nested'] > .999
    assert hits['nested'] - hits['additive'] > .02
    assert hits['nested'] - hits['shuffled'] > .02

