import numpy as np
import pytest

from choice_probe import calibrate, calibrate_sparse, predict, predict_sparse


def _oracle_calibrate(
    token: np.ndarray,
    x: np.ndarray,
    losses: np.ndarray,
    vocab: int,
) -> dict[str, np.ndarray]:
    N, D = x.shape
    xf = x.astype(np.float64)
    lf = losses.astype(np.float64)
    r = np.empty((N, 6), dtype=np.float64)
    for i in range(N):
        r[i] = lf[i] - lf[i].mean()
    glob = r.mean(axis=0)

    sums = np.zeros((vocab, 6), dtype=np.float64)
    counts = np.zeros(vocab, dtype=np.float64)
    for i in range(N):
        t = int(token[i])
        sums[t] += r[i]
        counts[t] += 1.0
    table = np.empty((vocab, 6), dtype=np.float64)
    for v in range(vocab):
        table[v] = (sums[v] + 32.0 * glob) / (counts[v] + 32.0)

    residual = np.empty((N, 6), dtype=np.float64)
    for i in range(N):
        residual[i] = r[i] - table[int(token[i])]

    center = xf.mean(axis=0)
    z = xf - center
    gram = z.T @ z
    ridge = 0.01 * np.trace(gram) / float(D)
    beta = np.linalg.solve(gram + ridge * np.eye(D, dtype=np.float64), z.T @ residual)
    return {
        "global": glob,
        "table": table,
        "residual": residual,
        "center": center,
        "beta": beta,
    }


def _oracle_sparse(
    residual: np.ndarray,
    idx: np.ndarray,
    val: np.ndarray,
    width: int,
    base_eval: np.ndarray,
    idx_eval: np.ndarray,
    val_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N, K = idx.shape
    sums = np.zeros((width, 6), dtype=np.float64)
    counts = np.zeros(width, dtype=np.int64)
    for i in range(N):
        for j in range(K):
            if val[i, j] > 0.0:
                f = int(idx[i, j])
                sums[f] += residual[i]
                counts[f] += 1
    means = np.zeros((width, 6), dtype=np.float64)
    for f in range(width):
        means[f] = sums[f] / (float(counts[f]) + 32.0)

    M, Ke = idx_eval.shape
    pred = base_eval.astype(np.float64).copy()
    for i in range(M):
        acc = np.zeros(6, dtype=np.float64)
        cnt = 0
        for j in range(Ke):
            if val_eval[i, j] > 0.0:
                acc += means[int(idx_eval[i, j])]
                cnt += 1
        if cnt > 0:
            pred[i] += acc / float(cnt)
    return means, counts, pred


def _sample_distinct_idx(rng: np.random.Generator, n: int, k: int, width: int) -> np.ndarray:
    return np.stack([rng.choice(width, size=k, replace=False) for _ in range(n)], axis=0)


def test_oracle_agreement_unseen_tokens_and_different_dev_eval_lengths() -> None:
    rng = np.random.default_rng(101)
    vocab, D, width = 12, 5, 20
    N, M, K = 25, 11, 4

    # Reserve tokens 10 and 11 as unseen in DEV
    tok_dev = rng.integers(0, 10, size=N, dtype=np.int64)
    x_dev = rng.standard_normal((N, D)).astype(np.float32)
    losses_dev = rng.uniform(1.0, 5.0, size=(N, 6)).astype(np.float32)

    tok_eval = np.concatenate([rng.integers(0, 10, size=M - 2), np.array([10, 11])]).astype(np.int64)
    x_eval = rng.standard_normal((M, D)).astype(np.float32)

    idx_dev = _sample_distinct_idx(rng, N, K, width)
    val_dev = rng.standard_normal((N, K)).astype(np.float32)
    val_dev[0, :] = 0.0  # zero-activation row in DEV

    idx_eval = _sample_distinct_idx(rng, M, K, width)
    val_eval = rng.standard_normal((M, K)).astype(np.float32)
    val_eval[0, :] = 0.0  # zero-activation row in EVAL
    val_eval[1, :] = -2.0  # negative-only row in EVAL

    fit = calibrate(tok_dev, x_dev, losses_dev, vocab=vocab)
    ref = _oracle_calibrate(tok_dev, x_dev, losses_dev, vocab=vocab)

    assert set(fit.keys()) == {"global", "table", "residual", "center", "beta"}
    for key in ref:
        assert fit[key].dtype == np.float64
        assert np.allclose(fit[key], ref[key], atol=1e-13, rtol=1e-13)

    # Unseen tokens shrink identically to global
    assert np.allclose(fit["table"][10], fit["global"], atol=1e-14, rtol=1e-14)
    assert np.allclose(fit["table"][11], fit["global"], atol=1e-14, rtol=1e-14)

    preds = predict(fit, tok_eval, x_eval)
    assert set(preds.keys()) == {"constant", "token", "linear"}
    for key in preds:
        assert preds[key].shape == (M, 6) and preds[key].dtype == np.float64
    assert np.allclose(preds["constant"], np.tile(fit["global"], (M, 1)), atol=1e-14)
    assert np.allclose(preds["token"], fit["table"][tok_eval], atol=1e-14)
    assert np.allclose(preds["token"][-2:], np.tile(fit["global"], (2, 1)), atol=1e-14)
    assert np.allclose(
        preds["linear"],
        fit["table"][tok_eval] + (x_eval.astype(np.float64) - fit["center"]) @ fit["beta"],
        atol=1e-13,
    )

    means, count = calibrate_sparse(fit["residual"], idx_dev, val_dev, width=width)
    pred_sp = predict_sparse(preds["token"], idx_eval, val_eval, means)
    ref_means, ref_count, ref_pred_sp = _oracle_sparse(
        fit["residual"], idx_dev, val_dev, width, preds["token"], idx_eval, val_eval
    )

    assert means.dtype == np.float64 and means.shape == (width, 6)
    assert count.shape == (width,) and np.issubdtype(count.dtype, np.integer)
    assert pred_sp.dtype == np.float64 and pred_sp.shape == (M, 6)
    assert np.array_equal(count, ref_count)
    assert np.allclose(means, ref_means, atol=1e-13, rtol=1e-13)
    assert np.allclose(pred_sp, ref_pred_sp, atol=1e-13, rtol=1e-13)

    # Zero-activation and negative-only rows fall back identically to base
    assert np.array_equal(pred_sp[0], preds["token"][0])
    assert np.array_equal(pred_sp[1], preds["token"][1])


def test_all_zero_activations_and_unseen_features() -> None:
    rng = np.random.default_rng(202)
    N, M, K, width = 10, 7, 3, 15
    residual = rng.standard_normal((N, 6))
    base = rng.standard_normal((M, 6))
    idx_dev = _sample_distinct_idx(rng, N, K, width)
    idx_eval = _sample_distinct_idx(rng, M, K, width)
    val_zero_dev = np.zeros((N, K), dtype=np.float64)
    val_neg_eval = -np.abs(rng.standard_normal((M, K)))

    means, count = calibrate_sparse(residual, idx_dev, val_zero_dev, width=width)
    assert np.array_equal(count, np.zeros(width, dtype=np.int64))
    assert np.array_equal(means, np.zeros((width, 6), dtype=np.float64))

    pred = predict_sparse(base, idx_eval, val_neg_eval, means)
    assert np.array_equal(pred, base)
    assert pred is not base


def test_row_constant_shift_positive_magnitude_and_permutation_invariances() -> None:
    rng = np.random.default_rng(303)
    vocab, D, width = 8, 4, 14
    N, M, K = 30, 9, 4

    tok = rng.integers(0, vocab, size=N)
    x = rng.standard_normal((N, D))
    losses = rng.uniform(0.5, 4.0, size=(N, 6))
    idx_dev = _sample_distinct_idx(rng, N, K, width)
    val_dev = rng.standard_normal((N, K))

    tok_e = rng.integers(0, vocab, size=M)
    x_e = rng.standard_normal((M, D))
    idx_e = _sample_distinct_idx(rng, M, K, width)
    val_e = rng.standard_normal((M, K))

    fit1 = calibrate(tok, x, losses, vocab)
    pred1 = predict(fit1, tok_e, x_e)
    means1, cnt1 = calibrate_sparse(fit1["residual"], idx_dev, val_dev, width)
    sp1 = predict_sparse(pred1["token"], idx_e, val_e, means1)

    # 1. Row-wise constant shift in losses leaves every output invariant
    row_shift = rng.uniform(-50.0, 50.0, size=(N, 1))
    fit_shift = calibrate(tok, x, losses + row_shift, vocab)
    for key in fit1:
        assert np.allclose(fit_shift[key], fit1[key], atol=1e-12, rtol=1e-12)
    means_shift, cnt_shift = calibrate_sparse(fit_shift["residual"], idx_dev, val_dev, width)
    assert np.array_equal(cnt_shift, cnt1)
    assert np.allclose(means_shift, means1, atol=1e-12, rtol=1e-12)

    # 2. Rescaling positive val magnitudes leaves sparse calibration and prediction bitwise identical
    pos_scale_dev = rng.uniform(0.01, 100.0, size=(N, K))
    pos_scale_e = rng.uniform(0.01, 100.0, size=(M, K))
    val_dev_scaled = np.where(val_dev > 0.0, val_dev * pos_scale_dev, val_dev)
    val_e_scaled = np.where(val_e > 0.0, val_e * pos_scale_e, val_e)
    means_sc, cnt_sc = calibrate_sparse(fit1["residual"], idx_dev, val_dev_scaled, width)
    sp_sc = predict_sparse(pred1["token"], idx_e, val_e_scaled, means_sc)
    assert np.array_equal(cnt_sc, cnt1)
    assert np.array_equal(means_sc, means1)
    assert np.array_equal(sp_sc, sp1)

    # 3. Permuting DEV rows preserves all fitted parameters identically
    perm = rng.permutation(N)
    fit_p = calibrate(tok[perm], x[perm], losses[perm], vocab)
    for key in ("global", "table", "center", "beta"):
        assert np.allclose(fit_p[key], fit1[key], atol=1e-12, rtol=1e-12)
    assert np.allclose(fit_p["residual"], fit1["residual"][perm], atol=1e-12, rtol=1e-12)
    means_p, cnt_p = calibrate_sparse(fit_p["residual"], idx_dev[perm], val_dev[perm], width)
    assert np.array_equal(cnt_p, cnt1)
    assert np.allclose(means_p, means1, atol=1e-12, rtol=1e-12)

    # 4. Permuting pair columns permutes all predictions identically
    col_perm = np.array([3, 0, 5, 2, 1, 4])
    fit_cp = calibrate(tok, x, losses[:, col_perm], vocab)
    pred_cp = predict(fit_cp, tok_e, x_e)
    means_cp, _ = calibrate_sparse(fit_cp["residual"], idx_dev, val_dev, width)
    sp_cp = predict_sparse(pred_cp["token"], idx_e, val_e, means_cp)
    for key in ("constant", "token", "linear"):
        assert np.allclose(pred_cp[key], pred1[key][:, col_perm], atol=1e-12, rtol=1e-12)
    assert np.allclose(sp_cp, sp1[:, col_perm], atol=1e-12, rtol=1e-12)


def test_shuffled_pairing_vs_true_signal_and_input_immutability() -> None:
    rng = np.random.default_rng(404)
    vocab, D, width = 6, 4, 6
    N, M = 180, 60

    # Synthetic signal: each active feature f in 0..5 reduces pair f's NLL by 2.0
    tok_dev = rng.integers(0, vocab, size=N)
    x_dev = rng.standard_normal((N, D))
    feat_dev = rng.integers(0, 6, size=N)
    idx_dev = feat_dev[:, None]
    val_dev = np.ones((N, 1), dtype=np.float64)
    losses_dev = np.full((N, 6), 3.0, dtype=np.float64)
    losses_dev[np.arange(N), feat_dev] = 1.0

    tok_eval = rng.integers(0, vocab, size=M)
    x_eval = rng.standard_normal((M, D))
    feat_eval = rng.integers(0, 6, size=M)
    idx_eval = feat_eval[:, None]
    val_eval = np.ones((M, 1), dtype=np.float64)
    losses_eval = np.full((M, 6), 3.0, dtype=np.float64)
    losses_eval[np.arange(M), feat_eval] = 1.0

    # Snapshot all inputs to verify zero in-place mutation
    snaps = [a.copy() for a in (tok_dev, x_dev, losses_dev, idx_dev, val_dev, tok_eval, x_eval, idx_eval, val_eval)]

    fit = calibrate(tok_dev, x_dev, losses_dev, vocab)
    base_eval = predict(fit, tok_eval, x_eval)["token"]

    means_aligned, _ = calibrate_sparse(fit["residual"], idx_dev, val_dev, width)
    pred_aligned = predict_sparse(base_eval, idx_eval, val_eval, means_aligned)
    aligned_loss = losses_eval[np.arange(M), pred_aligned.argmin(axis=1)].mean()
    assert aligned_loss == 1.0

    # Breaking residual-to-feature pairing destroys the held-out sparse gain
    perm = rng.permutation(N)
    means_shuf, _ = calibrate_sparse(fit["residual"][perm], idx_dev, val_dev, width)
    pred_shuf = predict_sparse(base_eval, idx_eval, val_eval, means_shuf)
    shuf_loss = losses_eval[np.arange(M), pred_shuf.argmin(axis=1)].mean()
    assert shuf_loss > aligned_loss + 0.5

    for arr, snap in zip(
        (tok_dev, x_dev, losses_dev, idx_dev, val_dev, tok_eval, x_eval, idx_eval, val_eval), snaps
    ):
        assert np.array_equal(arr, snap)


def test_invalid_inputs() -> None:
    tok = np.array([0, 1, 2], dtype=np.int64)
    x = np.array([[1.0, 2.0], [3.0, -1.0], [-2.0, 0.5]], dtype=np.float64)
    losses = np.ones((3, 6), dtype=np.float64)

    with pytest.raises(ValueError):
        calibrate(tok, x, losses, vocab=0)
    with pytest.raises(ValueError):
        calibrate(tok, x, losses, vocab=True)
    with pytest.raises(ValueError):
        calibrate(tok, x, losses, vocab=2)  # token 2 out of range
    with pytest.raises(ValueError):
        calibrate(tok.astype(np.float64), x, losses, vocab=4)
    with pytest.raises(ValueError):
        calibrate(tok, x, np.ones((3, 5)), vocab=4)
    with pytest.raises(np.linalg.LinAlgError):
        calibrate(tok, np.ones((3, 2)), losses, vocab=4)  # zero trace -> no fallback

    fit = calibrate(tok, x, losses, vocab=4)
    with pytest.raises(KeyError):
        predict({"global": fit["global"]}, tok, x)
    with pytest.raises(ValueError):
        predict(fit, np.array([4]), x[:1])
    with pytest.raises(ValueError):
        predict(fit, tok, np.ones((3, 3)))

    idx = np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int64)
    val = np.ones((3, 2), dtype=np.float64)
    with pytest.raises(ValueError):
        calibrate_sparse(fit["residual"], idx, val, width=0)
    with pytest.raises(ValueError):
        calibrate_sparse(fit["residual"], idx, val, width=True)
    with pytest.raises(ValueError):
        calibrate_sparse(fit["residual"], idx, val, width=2)  # index 2 out of range
    with pytest.raises(ValueError):
        calibrate_sparse(fit["residual"], idx, np.ones((3, 3)), width=4)

    means, _ = calibrate_sparse(fit["residual"], idx, val, width=4)
    with pytest.raises(ValueError):
        predict_sparse(np.ones((3, 5)), idx, val, means)
    with pytest.raises(ValueError):
        predict_sparse(np.ones((3, 6)), idx, val, np.ones((2, 6)))  # index 2 out of range
