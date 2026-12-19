"""CPU unit tests for contrasts() and ContrastRoute."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from contrast_route import contrasts

ALL_MODES = ("sphere", "temp", "normsoft", "tanh", "linear")
SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=16, rank=16)


def _reference_contrasts(
    logits: torch.Tensor, mode: str, scale: float, floor: float
) -> torch.Tensor:
    L = logits.to(dtype=torch.float64)
    e = L.shape[-1]
    t = L - L.mean(dim=-1, keepdim=True)
    v = t / torch.sqrt(t.square().mean(dim=-1, keepdim=True) + floor * floor)
    beta = scale * math.sqrt(e - 1) / e
    if mode == "sphere":
        out = (1.0 / e) + beta * v
    elif mode == "tanh":
        u = torch.tanh(t)
        out = (1.0 / e) + beta * (u - u.mean(dim=-1, keepdim=True))
    elif mode == "linear":
        out = (1.0 / e) + beta * t
    elif mode == "temp":
        out = (scale * L).softmax(dim=-1)
    elif mode == "normsoft":
        out = (scale * v).softmax(dim=-1)
    else:
        raise ValueError(mode)
    return out.to(dtype=torch.float32)


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    return x, y


def _require_model_classes():
    innovation_mod = pytest.importorskip("innovation")
    import contrast_route

    if not hasattr(contrast_route, "ContrastRoute"):
        pytest.skip("ContrastRoute unavailable because model dependencies are missing")
    return (
        innovation_mod.Innovation,
        contrast_route.ContrastRoute,
        contrast_route.parse_contrast_arm,
    )


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("scale", [0.25, 1.0, 2.0])
@pytest.mark.parametrize("floor", [0.05, 0.25, 1.0])
def test_contrasts_formulas_shapes_and_sum_to_one(
    mode: str, scale: float, floor: float
) -> None:
    gen = torch.Generator().manual_seed(17)
    for shape in ((2,), (3, 4), (2, 5, 8)):
        logits = torch.randn(shape, generator=gen, dtype=torch.float32) * 2.5
        q = contrasts(logits, mode, scale, floor)
        ref = _reference_contrasts(logits, mode, scale, floor)
        assert q.dtype == torch.float32
        assert q.shape == shape
        assert torch.allclose(q, ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(q.sum(dim=-1), torch.ones(shape[:-1]), atol=1e-5)

    # Empty leading dimensions and non-FP32 input dtypes.
    for empty_shape in ((0, 4), (2, 0, 4)):
        q_empty = contrasts(torch.empty(empty_shape), mode, scale, floor)
        assert q_empty.shape == empty_shape and q_empty.dtype == torch.float32

    for dtype in (torch.float16, torch.bfloat16, torch.float64):
        x = torch.randn(2, 4, generator=gen).to(dtype)
        q = contrasts(x, mode, scale, floor)
        assert q.dtype == torch.float32
        assert torch.allclose(q.sum(dim=-1), torch.ones(2), atol=1e-5)


def test_contrasts_signed_weights_unclamped_and_simplex_geometry() -> None:
    # Single trough [-10, 2, 2, 2] yields signed negative weight on index 0 without clamping.
    trough = torch.tensor([-10.0, 2.0, 2.0, 2.0])
    for mode, scale in (("sphere", 1.0), ("tanh", 2.0), ("linear", 1.0)):
        q = contrasts(trough, mode, scale, 0.05)
        assert q[0].item() < 0.0, f"{mode} should allow negative weights"
        assert torch.allclose(q.sum(dim=-1), torch.tensor(1.0), atol=1e-5)

    # Sphere touches simplex vertices at scale=1, tiny floor:
    # one-hot peak -> [1, 0, 0, 0]; one-hot trough -> [-0.5, 0.5, 0.5, 0.5].
    peak = torch.tensor([10.0, 0.0, 0.0, 0.0])
    q_peak = contrasts(peak, "sphere", 1.0, 1e-4)
    assert torch.allclose(q_peak, torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-4)
    q_trough = contrasts(trough, "sphere", 1.0, 1e-4)
    assert torch.allclose(q_trough, torch.tensor([-0.5, 0.5, 0.5, 0.5]), atol=1e-4)
    # Larger scale exceeds [0, 1] without clipping.
    q_big = contrasts(peak, "sphere", 2.0, 1e-4)
    assert q_big[0].item() > 1.5 and (q_big[1:] < 0.0).all()
    assert torch.allclose(q_big.sum(dim=-1), torch.tensor(1.0), atol=1e-5)

    # Softmax modes remain strictly positive.
    for mode in ("temp", "normsoft"):
        q = contrasts(trough, mode, 2.0, 0.05)
        assert (q > 0.0).all()
        assert torch.allclose(q.sum(dim=-1), torch.tensor(1.0), atol=1e-5)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_contrasts_invariances_and_constant_logits(mode: str) -> None:
    gen = torch.Generator().manual_seed(29)
    logits = torch.randn(3, 5, 6, generator=gen) * 1.7
    shift = torch.randn(3, 5, 1, generator=gen) * 13.0

    # 1. Shift invariance: L -> L + c.
    q0 = contrasts(logits, mode, 1.5, 0.25)
    q_shift = contrasts(logits + shift, mode, 1.5, 0.25)
    assert torch.allclose(q0, q_shift, atol=1e-5)

    # 2. Permutation equivariance along expert axis.
    perm = torch.tensor([3, 0, 5, 2, 4, 1])
    q_perm = contrasts(logits[..., perm], mode, 1.5, 0.25)
    assert torch.allclose(q_perm, q0[..., perm], atol=1e-5)

    # 3. Constant logits -> exact uniform 1/E.
    const = torch.full((2, 6), 7.25)
    q_const = contrasts(const, mode, 1.5, 0.25)
    assert torch.allclose(q_const, torch.full((2, 6), 1.0 / 6.0), atol=1e-6)

    # 4. Joint scaling invariance of (L, floor) for normalized contrast modes.
    if mode in ("sphere", "normsoft"):
        alpha = 3.5
        q_scaled = contrasts(alpha * logits, mode, 1.5, alpha * 0.25)
        assert torch.allclose(q_scaled, q0, atol=1e-5)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_contrasts_finite_gradients_zero_contrast_and_bf16(mode: str) -> None:
    gen = torch.Generator().manual_seed(43)
    w = torch.randn(2, 4, generator=gen)
    logits = (torch.randn(2, 4, generator=gen) * 1.3).requires_grad_(True)

    q = contrasts(logits, mode, 1.0, 0.25)
    loss = (q * w).sum()
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    # Shift invariance implies gradient sum along expert axis is zero.
    assert torch.allclose(logits.grad.sum(dim=-1), torch.zeros(2), atol=1e-5)

    # Finite-difference Jacobian verification.
    eps = 1e-3
    num_grad = torch.zeros_like(logits)
    with torch.no_grad():
        base = logits.detach().clone()
        for b in range(2):
            for e in range(4):
                lp = base.clone()
                lm = base.clone()
                lp[b, e] += eps
                lm[b, e] -= eps
                fp = (contrasts(lp, mode, 1.0, 0.25) * w).sum()
                fm = (contrasts(lm, mode, 1.0, 0.25) * w).sum()
                num_grad[b, e] = (fp - fm) / (2.0 * eps)
    assert torch.allclose(logits.grad, num_grad, atol=2e-3, rtol=2e-2)

    # Zero-contrast (constant) logits must yield finite non-NaN gradients.
    zeros = torch.full((2, 4), 3.0, requires_grad=True)
    (contrasts(zeros, mode, 1.5, 0.05) * w).sum().backward()
    assert zeros.grad is not None and torch.isfinite(zeros.grad).all()

    # CPU BF16 autocast preserves FP32 output and finite gradients.
    bf_in = torch.randn(2, 4, generator=gen).to(torch.bfloat16).requires_grad_(True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        q_bf = contrasts(bf_in, mode, 1.5, 0.25)
        loss_bf = (q_bf * w).sum()
    assert q_bf.dtype == torch.float32 and torch.isfinite(q_bf).all()
    loss_bf.backward()
    assert bf_in.grad is not None and torch.isfinite(bf_in.grad).all()


def test_contrasts_input_validation() -> None:
    with pytest.raises(TypeError):
        contrasts([1.0, 2.0], "sphere", 1.0, 0.25)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        contrasts(torch.tensor(1.0), "sphere", 1.0, 0.25)
    with pytest.raises(ValueError):
        contrasts(torch.zeros(2, 1), "sphere", 1.0, 0.25)
    with pytest.raises(ValueError):
        contrasts(torch.zeros(2, 4), "unknown", 1.0, 0.25)
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            contrasts(torch.zeros(2, 4), "sphere", bad, 0.25)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            contrasts(torch.zeros(2, 4), "sphere", 1.0, bad)  # type: ignore[arg-type]


def test_parse_arm_and_init_parity_with_innovation() -> None:
    Innovation, ContrastRoute, parse_contrast_arm = _require_model_classes()

    assert issubclass(ContrastRoute, Innovation)
    assert parse_contrast_arm("contrast_sphere_150_25_lift_free_4_16_gridpast1") == (
        "sphere",
        1.5,
        0.25,
        "lift",
        "free",
        4,
        16,
        "gridpast1",
    )

    with pytest.raises(TypeError):
        parse_contrast_arm(123)  # type: ignore[arg-type]
    for bad in (
        "innov_sig_err_0_4_16_gridpast1",
        "contrast_bad_100_25_sig_err_4_16_gridpast1",
        "contrast_sphere_75_25_sig_err_4_16_gridpast1",
        "contrast_sphere_025_25_sig_err_4_16_gridpast1",
        "contrast_sphere_100_10_sig_err_4_16_gridpast1",
        "contrast_sphere_100_05_sig_err_4_16_gridpast1",
        "contrast_sphere_100_25_bad_err_4_16_gridpast1",
        "contrast_sphere_100_25_sig_bad_4_16_gridpast1",
        "contrast_sphere_100_25_sig_err_1_16_gridpast1",
        "contrast_sphere_100_25_sig_err_0_16_gridpast1",
        "contrast_sphere_100_25_sig_err_4_0_gridpast1",
        "contrast_sphere_100_25_sig_err_4_16_badsub",
        "contrast_sphere_100_25_sig_err_4_16",
    ):
        with pytest.raises(ValueError):
            ContrastRoute(bad, **SMALL_KW)

    for gate, content in (("sig", "err"), ("lift", "free")):
        torch.manual_seed(101)
        ref = Innovation(f"innov_{gate}_{content}_0_4_16_gridpast1", **SMALL_KW)
        ref_params = list(ref.named_parameters())
        ref_sd = ref.state_dict()
        for mode in ALL_MODES:
            arm = f"contrast_{mode}_100_25_{gate}_{content}_4_16_gridpast1"
            torch.manual_seed(101)
            m = ContrastRoute(arm, **SMALL_KW)
            assert m.arm == arm
            assert m.contrast_mode == mode
            assert m.contrast_scale == 1.0 and m.contrast_floor == 0.25
            assert torch.equal(m.query_write_a.detach(), torch.zeros_like(m.query_write_a))
            m_params = list(m.named_parameters())
            assert [n for n, _ in m_params] == [n for n, _ in ref_params]
            assert list(m.state_dict().keys()) == list(ref_sd.keys())
            for k, v in ref_sd.items():
                assert torch.equal(m.state_dict()[k], v), f"Init mismatch on {k} ({mode})"


def test_temp_100_matches_innovation_and_manual_dual_source_logits() -> None:
    Innovation, ContrastRoute, _ = _require_model_classes()

    torch.manual_seed(202)
    ref = Innovation("innov_sig_err_0_4_16_gridpast1", **SMALL_KW)
    with torch.no_grad():
        ref.operator_both.weight.normal_(0.0, 0.3)
        ref.operator_both.bias.copy_(torch.tensor([-0.4, 0.2, 0.5, -0.3]))
        ref.query_q.normal_(0.0, 0.25)
    sd = ref.state_dict()

    m_temp = ContrastRoute("contrast_temp_100_25_sig_err_4_16_gridpast1", **SMALL_KW)
    m_temp.load_state_dict(sd, strict=True)

    x, y = _sample_xy(2, 9, SMALL_KW["vocab"], seed=21)
    for x_in in (x[:, :1], x):
        ref.eval()
        m_temp.eval()
        with torch.no_grad():
            c_ref, rev_ref, info_ref = ref.traces(x_in)
            c_new, rev_new, info_new = m_temp.traces(x_in)
        assert torch.allclose(c_new[0], c_ref[0], atol=1e-6)
        assert torch.allclose(info_new["r"], info_ref["r"], atol=1e-6)
        assert torch.allclose(info_new["u"], info_ref["u"], atol=1e-6)
        assert torch.allclose(rev_new[0], rev_ref[0], atol=1e-6)

    # Exact gradient match between temp(100) and Innovation.
    ref.train()
    m_temp.train()
    ref.zero_grad(set_to_none=True)
    m_temp.zero_grad(set_to_none=True)
    torch.manual_seed(777)
    ref(x, y).mean().backward()
    torch.manual_seed(777)
    m_temp(x, y).mean().backward()
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), m_temp.named_parameters()):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"Grad mismatch on {n1}"

    # Verify manual dual-source L = 8 * z_q + operator_both(h) across all 5 modes.
    from queries import _LAG_WINDOW

    for mode in ALL_MODES:
        m = ContrastRoute(f"contrast_{mode}_150_25_sig_err_4_16_gridpast1", **SMALL_KW).eval()
        m.load_state_dict(sd, strict=True)
        with torch.no_grad():
            h = m.encode(x)
            z = m.lm_head(h).float()
            lp = z.log_softmax(dim=-1)
            c = torch.sigmoid(-m.salient_w(h).float()[..., :1] + math.log(4))
            q_x = torch.nn.functional.embedding(x, m.query_q).float()
            p_prev = lp[:, :-1, :].exp()
            exp_q = torch.matmul(p_prev.to(dtype=m.query_q.dtype), m.query_q).float()
            u_tok = torch.cat([q_x[:, :1, :], q_x[:, 1:, :] - exp_q], dim=1)
            u_pad = torch.nn.functional.pad(u_tok, (0, 0, _LAG_WINDOW - 1, 0))
            z_q = (u_pad.unfold(1, _LAG_WINDOW, 1) * m.query_k.float().flip(0)).sum(dim=-1)
            L_manual = 8.0 * z_q + m.operator_both(h).float()
            q_manual = contrasts(L_manual, mode, 1.5, 0.25)
            r_manual = torch.cat([1.0 - c, c * q_manual], dim=-1)
            _, _, info = m.traces(x)
        assert torch.allclose(info["r"], r_manual, atol=1e-6)
        assert torch.allclose(info["r"].sum(dim=-1), torch.ones(2, 9), atol=1e-5)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_model_signed_routes_gradients_causality_flatgate_and_bf16(
    mode: str, tmp_path: Path
) -> None:
    _, ContrastRoute, _ = _require_model_classes()

    torch.manual_seed(303)
    m = ContrastRoute(f"contrast_{mode}_100_25_sig_err_4_16_gridpast1", **SMALL_KW)
    with torch.no_grad():
        m.operator_both.weight.normal_(0.0, 0.15)
        m.operator_both.bias.copy_(torch.tensor([-6.0, 2.0, 2.0, 2.0]))
        m.query_q.normal_(0.0, 0.15)
        m.operator_a.add_(torch.randn_like(m.operator_a) * 0.25)

    x, y = _sample_xy(2, 10, SMALL_KW["vocab"], seed=31)

    m.eval()
    with torch.no_grad():
        _, rev_full, info_full = m.traces(x)
        _, rev_flat, info_flat = m.traces(x, disable=("flatgate",))
        cut = 6
        x_mut = x.clone()
        x_mut[:, cut:] = (x_mut[:, cut:] + 5) % SMALL_KW["vocab"]
        _, rev_mut, info_mut = m.traces(x_mut)
        _, rev_pref, _ = m.traces(x[:, :cut])

    assert torch.allclose(info_full["r"].sum(dim=-1), torch.ones(2, 10), atol=1e-5)
    if mode in ("sphere", "linear"):
        assert (info_full["r"][..., 1:] < 0.0).any()

    # Prefix causality.
    assert torch.allclose(rev_full[0][:, :cut], rev_mut[0][:, :cut], atol=1e-5)
    assert torch.allclose(rev_full[0][:, :cut], rev_pref[0], atol=1e-5)
    assert torch.allclose(info_full["r"][:, :cut], info_mut["r"][:, :cut], atol=1e-5)

    # flatgate collapses expert weights to uniform c / E.
    c_est = 1.0 - info_full["r"][..., :1]
    assert torch.allclose(
        info_flat["r"][..., 1:],
        (c_est / 4.0).expand_as(info_flat["r"][..., 1:]),
        atol=1e-5,
    )
    assert not torch.allclose(rev_full[0], rev_flat[0], atol=1e-4)

    # FP32 + CPU BF16 autocast gradients are finite on every parameter.
    m.train()
    m.zero_grad(set_to_none=True)
    loss = m(x, y).mean()
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

    m.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        _, _, info_bf = m.traces(x)
        bf_loss = m(x, y).mean()
    assert info_bf["r"].dtype == torch.float32 and torch.isfinite(info_bf["r"]).all()
    assert torch.isfinite(bf_loss)
    bf_loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"

    # State dict roundtrip reproduces identical predictions.
    ckpt = tmp_path / f"contrast_{mode}.pt"
    torch.save(m.state_dict(), ckpt)
    m2 = ContrastRoute(f"contrast_{mode}_100_25_sig_err_4_16_gridpast1", **SMALL_KW).eval()
    m2.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    m.eval()
    with torch.no_grad():
        assert torch.equal(m.predict(x)[0], m2.predict(x)[0])
