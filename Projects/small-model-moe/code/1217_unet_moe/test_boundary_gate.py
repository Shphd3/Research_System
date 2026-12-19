import numpy as np
import pytest

from boundary_gate import PAIRS, apply_boundary, calibrate_boundary

_PAIR_TO_COL = {pair: col for col, pair in enumerate(PAIRS)}


def _pairs_from_logits(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-logits, axis=1, kind="stable")
    a = np.array([_PAIR_TO_COL[tuple(sorted((int(r[0]), int(r[1]))))] for r in order], dtype=np.int64)
    b = np.array([_PAIR_TO_COL[tuple(sorted((int(r[0]), int(r[2]))))] for r in order], dtype=np.int64)
    return a, b


def _oracle_calibrate_and_apply(
    dev_logits: np.ndarray,
    dev_a: np.ndarray,
    dev_b: np.ndarray,
    dev_losses: np.ndarray,
    dev_tok: np.ndarray | None,
    dev_ext: np.ndarray | None,
    eval_logits: np.ndarray,
    eval_a: np.ndarray,
    eval_b: np.ndarray,
    eval_tok: np.ndarray | None,
    eval_ext: np.ndarray | None,
):
    def build_x(lg, aa, bb, tp, ex):
        lg64 = lg.astype(np.float64)
        n = lg64.shape[0]
        rows = []
        margins = np.empty(n, dtype=np.float64)
        distinct = np.empty(n, dtype=bool)
        for i in range(n):
            s = np.sort(lg64[i])[::-1]
            d01 = s[0] - s[1]
            m = s[1] - s[2]
            d23 = s[2] - s[3]
            margins[i] = m
            distinct[i] = (d01 > 0.0) and (m > 0.0) and (d23 > 0.0)
            oa = np.zeros(6, dtype=np.float64)
            oa[int(aa[i])] = 1.0
            ob = np.zeros(6, dtype=np.float64)
            ob[int(bb[i])] = 1.0
            feat = [1.0, m, d01, d23, *oa.tolist(), *ob.tolist()]
            if tp is not None:
                feat.append(float(tp[i, int(bb[i])]) - float(tp[i, int(aa[i])]))
            if ex is not None:
                feat.append(float(ex[i, int(bb[i])]) - float(ex[i, int(aa[i])]))
            rows.append(feat)
        return np.array(rows, dtype=np.float64), margins, distinct

    x_dev, m_dev, dist_dev = build_x(dev_logits, dev_a, dev_b, dev_tok, dev_ext)
    cutoff = float(np.quantile(m_dev, 0.20))
    elig_dev = dist_dev & (m_dev <= cutoff)
    x_fit = x_dev[elig_dev]
    p = x_fit.shape[1]

    mean = np.zeros(p, dtype=np.float64)
    std = np.ones(p, dtype=np.float64)
    for j in range(1, p):
        mean[j] = x_fit[:, j].mean()
        sj = x_fit[:, j].std()
        std[j] = 1.0 if sj == 0.0 else sj

    xs_fit = (x_fit - mean) / std
    y_fit = np.array(
        [
            float(dev_losses[i, int(dev_b[i])]) - float(dev_losses[i, int(dev_a[i])])
            for i in range(dev_logits.shape[0])
            if elig_dev[i]
        ],
        dtype=np.float64,
    )
    reg = np.eye(p, dtype=np.float64) * 32.0
    reg[0, 0] = 0.0
    w = np.linalg.solve(xs_fit.T @ xs_fit + reg, xs_fit.T @ y_fit)

    x_eval, m_eval, dist_eval = build_x(eval_logits, eval_a, eval_b, eval_tok, eval_ext)
    elig_eval = dist_eval & (m_eval <= cutoff)
    pred = ((x_eval - mean) / std) @ w
    choice = np.where(elig_eval & (pred < 0.0), eval_b, eval_a).astype(np.int64)
    return cutoff, mean, std, w, int(elig_dev.sum()), choice, pred, elig_eval


@pytest.mark.parametrize("use_tok", [False, True])
@pytest.mark.parametrize("use_ext", [False, True])
def test_oracle_agreement_and_optional_features(use_tok: bool, use_ext: bool) -> None:
    rng = np.random.default_rng(101 + int(use_tok) + 2 * int(use_ext))
    n_dev, n_eval = 50, 17

    dev_logits = rng.standard_normal((n_dev, 4)).astype(np.float32)
    dev_a, dev_b = _pairs_from_logits(dev_logits)
    dev_losses = rng.uniform(1.0, 5.0, size=(n_dev, 6)).astype(np.float32)
    dev_tok = rng.standard_normal((n_dev, 6)).astype(np.float32) if use_tok else None
    dev_ext = rng.standard_normal((n_dev, 6)).astype(np.float32) if use_ext else None

    eval_logits = rng.standard_normal((n_eval, 4)).astype(np.float32)
    eval_a, eval_b = _pairs_from_logits(eval_logits)
    eval_tok = rng.standard_normal((n_eval, 6)).astype(np.float32) if use_tok else None
    eval_ext = rng.standard_normal((n_eval, 6)).astype(np.float32) if use_ext else None

    snaps = [arr.copy() for arr in (dev_logits, dev_a, dev_b, dev_losses, eval_logits, eval_a, eval_b)]

    fit = calibrate_boundary(dev_logits, dev_a, dev_b, dev_losses, token_pred=dev_tok, extra=dev_ext)
    choice, pred, elig = apply_boundary(fit, eval_logits, eval_a, eval_b, token_pred=eval_tok, extra=eval_ext)

    exp_cutoff, exp_mean, exp_std, exp_w, exp_cnt, exp_choice, exp_pred, exp_elig = _oracle_calibrate_and_apply(
        dev_logits, dev_a, dev_b, dev_losses, dev_tok, dev_ext, eval_logits, eval_a, eval_b, eval_tok, eval_ext
    )

    # All fit values strictly np.ndarray or int/float/bool
    for val in fit.values():
        assert isinstance(val, (np.ndarray, int, float, bool))
    assert fit["use_token_pred"] is use_tok
    assert fit["use_extra"] is use_ext
    assert fit["fit_count"] == exp_cnt
    expected_p = 16 + int(use_tok) + int(use_ext)
    assert fit["weight"].shape == (expected_p,)
    assert np.isclose(fit["cutoff"], exp_cutoff, atol=1e-13, rtol=1e-13)
    assert np.allclose(fit["mean"], exp_mean, atol=1e-13, rtol=1e-13)
    assert np.allclose(fit["std"], exp_std, atol=1e-13, rtol=1e-13)
    assert np.allclose(fit["weight"], exp_w, atol=1e-12, rtol=1e-12)

    assert choice.dtype == np.int64 and pred.dtype == np.float64 and elig.dtype == np.bool_
    assert np.array_equal(elig, exp_elig)
    assert np.allclose(pred, exp_pred, atol=1e-12, rtol=1e-12)
    assert np.array_equal(choice, exp_choice)

    # Inputs never mutated
    for arr, snap in zip((dev_logits, dev_a, dev_b, dev_losses, eval_logits, eval_a, eval_b), snaps):
        assert np.array_equal(arr, snap)


def test_cutoff_never_recomputed_on_heldout_and_ties_never_act() -> None:
    # Build DEV with small margins in [0.01, 0.20] so DEV q20 cutoff is ~0.048
    n_dev = 50
    margins_dev = np.linspace(0.01, 0.20, n_dev)
    dev_logits = np.stack([2.0 + margins_dev, 1.0 + margins_dev, np.ones(n_dev), np.zeros(n_dev)], axis=1)
    dev_a, dev_b = _pairs_from_logits(dev_logits)
    # Make swap always strongly favorable on DEV so predicted < 0 everywhere
    dev_losses = np.full((n_dev, 6), 3.0, dtype=np.float64)
    dev_losses[np.arange(n_dev), dev_b] = 1.0

    fit = calibrate_boundary(dev_logits, dev_a, dev_b, dev_losses)
    assert fit["cutoff"] < 0.06

    # Held-out with margins ALL > 1.0: if cutoff were recomputed on held-out, 20% would be eligible;
    # using DEV cutoff, ZERO rows are eligible and ZERO swaps occur!
    m_hi = np.linspace(1.0, 5.0, 20)
    eval_hi = np.stack([10.0 + m_hi, 2.0 + m_hi, np.full(20, 2.0), np.zeros(20)], axis=1)
    ea_hi, eb_hi = _pairs_from_logits(eval_hi)
    ch_hi, pred_hi, elig_hi = apply_boundary(fit, eval_hi, ea_hi, eb_hi)
    assert not elig_hi.any()
    assert (pred_hi < 0.0).all()
    assert np.array_equal(ch_hi, ea_hi)

    # Held-out with margins ALL below DEV cutoff: ALL distinct rows are eligible and swap
    m_lo = np.linspace(0.005, 0.02, 10)
    eval_lo = np.stack([2.0 + m_lo, 1.0 + m_lo, np.ones(10), np.zeros(10)], axis=1)
    ea_lo, eb_lo = _pairs_from_logits(eval_lo)
    ch_lo, pred_lo, elig_lo = apply_boundary(fit, eval_lo, ea_lo, eb_lo)
    assert elig_lo.all()
    assert (pred_lo < 0.0).all()
    assert np.array_equal(ch_lo, eb_lo)

    # Tied logits (top1==top2, top2==top3, top3==top4, all equal): NEVER eligible, NEVER act
    tied_logits = np.array(
        [
            [2.0, 2.0, 1.99, 0.0],   # top1 == top2
            [3.0, 1.0, 1.0, 0.0],    # top2 == top3 (margin == 0 <= cutoff!)
            [3.0, 1.01, 1.0, 1.0],   # top3 == top4 (margin == 0.01 <= cutoff!)
            [1.0, 1.0, 1.0, 1.0],    # all equal
        ],
        dtype=np.float64,
    )
    ta = np.array([0, 0, 0, 0], dtype=np.int64)
    tb = np.array([1, 1, 1, 1], dtype=np.int64)
    ch_t, pred_t, elig_t = apply_boundary(fit, tied_logits, ta, tb)
    assert not elig_t.any()
    assert (pred_t < 0.0).all()
    assert np.array_equal(ch_t, ta)

    # Strictly negative requirement: predicted == 0.0 must NOT swap
    zero_fit = dict(fit, weight=np.zeros_like(fit["weight"]))
    ch_z, pred_z, elig_z = apply_boundary(zero_fit, eval_lo, ea_lo, eb_lo)
    assert elig_z.all()
    assert np.array_equal(pred_z, np.zeros(10))
    assert np.array_equal(ch_z, ea_lo)


def test_learns_favorable_swaps_and_row_constant_loss_invariance() -> None:
    rng = np.random.default_rng(303)
    n_dev, n_eval = 400, 150

    def sample_data(n: int):
        # First 40% have small margin in (0.01, 0.05); rest have large margin in (0.5, 1.5)
        n_small = int(0.4 * n)
        m = np.concatenate([rng.uniform(0.01, 0.05, n_small), rng.uniform(0.5, 1.5, n - n_small)])
        rng.shuffle(m)
        base_hi = rng.uniform(2.5, 4.0, n)
        base_mid = rng.uniform(0.5, 1.5, n)
        base_lo = rng.uniform(-2.0, -0.5, n)
        raw = np.stack([base_hi, base_mid + m, base_mid, base_lo], axis=1)
        # Randomize expert column order per row
        logits = np.empty_like(raw)
        for i in range(n):
            logits[i] = raw[i, rng.permutation(4)]
        a, b = _pairs_from_logits(logits)
        # Extra signal accurately predicts whether swapping a -> b helps or hurts
        signal = rng.standard_normal(n)
        extra = np.zeros((n, 6), dtype=np.float64)
        extra[np.arange(n), b] = signal
        losses = np.full((n, 6), 3.0, dtype=np.float64)
        losses[np.arange(n), a] = 3.0
        # When signal < 0, b is much better (lower NLL); when signal > 0, b is much worse
        losses[np.arange(n), b] = 3.0 + 1.5 * signal + rng.normal(0.0, 0.05, n)
        return logits, a, b, losses, extra

    d_lg, d_a, d_b, d_loss, d_ext = sample_data(n_dev)
    e_lg, e_a, e_b, e_loss, e_ext = sample_data(n_eval)

    fit = calibrate_boundary(d_lg, d_a, d_b, d_loss, extra=d_ext)
    choice, pred, elig = apply_boundary(fit, e_lg, e_a, e_b, extra=e_ext)

    assert elig.sum() > 10
    # Must actually swap on favorable eligible rows and keep a on unfavorable ones
    swapped = choice != e_a
    assert swapped.sum() > 0 and (elig & ~swapped).sum() > 0

    nll_keep = e_loss[np.arange(n_eval), e_a].mean()
    nll_gated = e_loss[np.arange(n_eval), choice].mean()
    assert nll_gated < nll_keep - 0.05
    elig_rows = np.nonzero(elig)[0]
    assert e_loss[elig_rows, choice[elig]].mean() < e_loss[elig_rows, e_a[elig]].mean() - 0.3

    # Row-wise constant shift to all 6 columns of forced_losses leaves fit and decisions invariant
    shift = rng.uniform(-100.0, 100.0, size=(n_dev, 1))
    fit_s = calibrate_boundary(d_lg, d_a, d_b, d_loss + shift, extra=d_ext)
    ch_s, pred_s, elig_s = apply_boundary(fit_s, e_lg, e_a, e_b, extra=e_ext)
    assert np.allclose(fit_s["weight"], fit["weight"], atol=1e-12, rtol=1e-12)
    assert np.allclose(pred_s, pred, atol=1e-12, rtol=1e-12)
    assert np.array_equal(elig_s, elig)
    assert np.array_equal(ch_s, choice)


def test_invalid_inputs_and_feature_mismatch() -> None:
    logits = np.array([[4.0, 2.1, 2.0, 0.0], [3.0, 1.5, 1.0, 0.0], [5.0, 3.0, 1.0, 0.0]], dtype=np.float64)
    a, b = _pairs_from_logits(logits)
    losses = np.ones((3, 6), dtype=np.float64)
    tok = np.zeros((3, 6), dtype=np.float64)

    with pytest.raises(ValueError):
        calibrate_boundary(logits[:, :3], a, b, losses)
    with pytest.raises(ValueError):
        calibrate_boundary(logits.astype(np.int64), a, b, losses)
    with pytest.raises(ValueError):
        calibrate_boundary(logits, a.astype(np.float64), b, losses)
    with pytest.raises(ValueError):
        calibrate_boundary(logits, np.array([0, 6, 0]), b, losses)
    with pytest.raises(ValueError):
        calibrate_boundary(logits, a, b, np.ones((3, 5)))
    # All calibration rows tied -> zero eligible rows -> ValueError
    with pytest.raises(ValueError):
        calibrate_boundary(np.ones((3, 4)), a, b, losses)

    fit_plain = calibrate_boundary(logits, a, b, losses)
    fit_tok = calibrate_boundary(logits, a, b, losses, token_pred=tok)

    with pytest.raises(ValueError):
        apply_boundary(fit_plain, logits, a, b, token_pred=tok)
    with pytest.raises(ValueError):
        apply_boundary(fit_tok, logits, a, b, token_pred=None)
    with pytest.raises(ValueError):
        apply_boundary(fit_plain, logits, a, b, extra=tok)
    with pytest.raises(KeyError):
        apply_boundary({"cutoff": 0.1}, logits, a, b)
