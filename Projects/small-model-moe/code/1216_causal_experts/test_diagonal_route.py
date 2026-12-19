"""CPU unit tests for DiagonalRoute learnable causal self-token discount."""
from __future__ import annotations

import math
from typing import Iterable, Optional, Union

import pytest
import torch

from diagonal_route import DiagonalRoute

PARAM_FREE_MODES = ("off", "fixed")
LEARNABLE_MODES = ("scalar", "reader", "writer", "both", "shifted", "plain", "detach")
ALL_MODES = PARAM_FREE_MODES + LEARNABLE_MODES
_RMS_EPS = 1e-5


def _reference_loop_fp64(
    mod: DiagonalRoute,
    z: torch.Tensor,
    x: torch.Tensor,
    h: torch.Tensor,
    U: torch.Tensor,
    D: torch.Tensor,
    gamma: torch.Tensor,
    strength: Optional[torch.Tensor],
    r: torch.Tensor,
    disable: Union[str, Iterable[str]] = (),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Independent nested-loop FP64 reference over batch, time t, and prefix j <= t."""
    dis = {disable} if isinstance(disable, str) else set(disable)
    batch, seq_len, vocab = z.shape
    width = U.shape[1]

    z_d = z.to(torch.float64)
    h_d = h.to(torch.float64)
    u_d = U.to(torch.float64)
    d_d = D.to(torch.float64)
    gamma_d = gamma.detach().to(torch.float64)
    str_d = None if strength is None else strength.to(torch.float64)
    r_d = r.to(torch.float64)

    scores_b, a_b, g_b, coeff_b, debit_b = [], [], [], [], []
    for b in range(batch):
        a_raw_list = []
        a_list = []
        g_list = []
        s_acc = torch.zeros(width, dtype=torch.float64)
        for t in range(seq_len):
            tok = int(x[b, t].item())
            w_t = torch.ones((), dtype=torch.float64) if t == 0 else gamma_d[b, t] * str_d[b, t - 1, 0]
            a_t = u_d[tok].square().sum() * w_t
            a_raw_list.append(a_t)
            if mod.mode == "plain":
                a_list.append(sum(a_raw_list) / float(t + 1))
            else:
                a_list.append(a_t)
            s_acc = s_acc + d_d[b, t]
            g_list.append(r_d[b, t, 0] * torch.rsqrt(s_acc.square().mean() + _RMS_EPS))

        a_vec = torch.stack(a_list, dim=0)
        g_vec = torch.stack(g_list, dim=0)

        coeff_rows = []
        debit_rows = []
        score_rows = []
        for t in range(seq_len):
            c_row = []
            deb_row = []
            d_vocab = [torch.zeros((), dtype=torch.float64) for _ in range(vocab)]
            for j in range(seq_len):
                if j > t or mod.mode == "off":
                    c_tj = torch.zeros((), dtype=torch.float64)
                    deb_tj = torch.zeros((), dtype=torch.float64)
                else:
                    if "nodiscount" in dis:
                        c_tj = torch.zeros((), dtype=torch.float64)
                    elif "constant" in dis or mod.mode == "fixed":
                        c_tj = torch.tensor(mod.initial, dtype=torch.float64)
                    else:
                        eta = mod.base.to(torch.float64)
                        if mod.mode in ("reader", "both", "shifted", "plain", "detach"):
                            eta = eta + (h_d[b, t] @ mod.A.weight.to(torch.float64).T).squeeze(0)
                        if mod.mode in ("writer", "both", "shifted", "plain", "detach"):
                            if mod.mode == "shifted":
                                hj = torch.zeros_like(h_d[b, 0]) if j == 0 else h_d[b, j - 1]
                            else:
                                hj = h_d[b, j]
                            eta = eta + (hj @ mod.L.weight.to(torch.float64).T).squeeze(0)
                        c_tj = torch.sigmoid(eta)

                    a_j = a_vec[j].detach() if mod.mode == "detach" else a_vec[j]
                    g_t = g_vec[t].detach() if mod.mode == "detach" else g_vec[t]
                    deb_tj = g_t * a_j * c_tj
                    tok_j = int(x[b, j].item())
                    d_vocab[tok_j] = d_vocab[tok_j] + deb_tj

                c_row.append(c_tj)
                deb_row.append(deb_tj)

            coeff_rows.append(torch.stack(c_row, dim=0))
            debit_rows.append(torch.stack(deb_row, dim=0))
            score_rows.append(z_d[b, t] - torch.stack(d_vocab, dim=0))

        scores_b.append(torch.stack(score_rows, dim=0))
        a_b.append(a_vec)
        g_b.append(g_vec)
        coeff_b.append(torch.stack(coeff_rows, dim=0))
        debit_b.append(torch.stack(debit_rows, dim=0))

    details = {
        "a": torch.stack(a_b, dim=0),
        "g": torch.stack(g_b, dim=0),
        "coeff": torch.stack(coeff_b, dim=0),
        "debit": torch.stack(debit_b, dim=0),
    }
    return torch.stack(scores_b, dim=0), details


def _make_inputs(
    batch: int,
    seq_len: int,
    vocab: int,
    hidden: int,
    width: int,
    seed: int,
    dtype: torch.dtype = torch.float64,
    x_override: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn((batch, seq_len, vocab), generator=gen, dtype=dtype)
    if x_override is not None:
        x = x_override.clone()
    else:
        x = torch.randint(0, vocab, (batch, seq_len), generator=gen, dtype=torch.long)
    h = torch.randn((batch, seq_len, hidden), generator=gen, dtype=dtype)
    U = torch.randn((vocab, width), generator=gen, dtype=dtype)
    D = torch.randn((batch, seq_len, width), generator=gen, dtype=dtype)
    gamma = torch.rand((batch, seq_len), generator=gen, dtype=dtype)
    strength = (
        None
        if seq_len == 1
        else torch.rand((batch, seq_len - 1, 1), generator=gen, dtype=dtype)
    )
    r = torch.randn((batch, seq_len, 1), generator=gen, dtype=dtype)
    return z, x, h, U, D, gamma, strength, r


def test_parameter_counts_rng_isolation_and_initial_values() -> None:
    hidden = 7
    torch.manual_seed(17)
    ref_draw = torch.randn(5)
    for mode in PARAM_FREE_MODES:
        for init in (0.0, 0.4, 1.0):
            torch.manual_seed(17)
            m = DiagonalRoute(hidden=hidden, mode=mode, initial=init)
            assert sum(p.numel() for p in m.parameters()) == 0
            assert torch.equal(torch.randn(5), ref_draw)

    z, x, h, U, D, gamma, strength, r = _make_inputs(2, 4, 5, hidden, 6, seed=21, dtype=torch.float32)
    tril = torch.tril(torch.ones((1, 4, 4), dtype=torch.bool)).expand(2, 4, 4)

    for mode in LEARNABLE_MODES:
        m = DiagonalRoute(hidden=hidden, mode=mode, initial=0.3)
        names = [n for n, _ in m.named_parameters()]
        assert names == ["base", "A.weight", "L.weight"]
        assert sum(p.numel() for p in m.parameters()) == 2 * hidden + 1
        assert m.A.bias is None and m.L.bias is None
        assert torch.equal(m.A.weight, torch.zeros((1, hidden)))
        assert torch.equal(m.L.weight, torch.zeros((1, hidden)))
        _, det = m(z, x, h, U, D, gamma, strength, r)
        assert torch.allclose(det["coeff"][tril], torch.full((int(tril.sum()),), 0.3), atol=1e-6)
        assert torch.equal(det["coeff"][~tril], torch.zeros_like(det["coeff"][~tril]))


@pytest.mark.parametrize("mode", ALL_MODES)
def test_for_loop_equivalence_repeated_tokens_and_dtypes(mode: str) -> None:
    hidden, vocab, width = 6, 5, 4
    # Force repeated tokens in every sequence (multiple occurrences of 1, 2, 0).
    x_rep = torch.tensor([[1, 2, 1, 0, 2, 1, 3, 2], [4, 4, 0, 4, 1, 1, 4, 0]], dtype=torch.long)
    z, x, h, U, D, gamma, strength, r = _make_inputs(
        2, 8, vocab, hidden, width, seed=101, dtype=torch.float64, x_override=x_rep
    )

    mod = DiagonalRoute(hidden=hidden, mode=mode, initial=0.35)
    if mode in LEARNABLE_MODES:
        gen = torch.Generator().manual_seed(102)
        with torch.no_grad():
            mod.A.weight.copy_(torch.randn((1, hidden), generator=gen) * 0.4)
            mod.L.weight.copy_(torch.randn((1, hidden), generator=gen) * 0.4)

    z_snap = z.clone()
    scores, det = mod(z, x, h, U, D, gamma, strength, r)
    assert torch.equal(z, z_snap)  # Never mutate input z in-place.
    assert "d" not in det  # Must not store full [B, T, V] debit tensor.

    ref_scores, ref_det = _reference_loop_fp64(mod, z, x, h, U, D, gamma, strength, r)
    assert scores.dtype == torch.float64 and scores.shape == (2, 8, vocab)
    assert det["a"].shape == (2, 8) and det["g"].shape == (2, 8)
    assert det["coeff"].shape == (2, 8, 8) and det["debit"].shape == (2, 8, 8)

    assert torch.allclose(scores, ref_scores, atol=1e-12, rtol=1e-12)
    for key in ("a", "g", "coeff", "debit"):
        assert torch.allclose(det[key], ref_det[key], atol=1e-12, rtol=1e-12)

    triu = torch.triu(torch.ones((1, 8, 8), dtype=torch.bool), diagonal=1).expand(2, 8, 8)
    assert torch.equal(det["coeff"][triu], torch.zeros_like(det["coeff"][triu]))
    assert torch.equal(det["debit"][triu], torch.zeros_like(det["debit"][triu]))

    # FP32 and mixed-dtype (z FP64, h FP32) both compute and return FP32.
    s32, d32 = mod(z.float(), x, h.float(), U.float(), D.float(), gamma.float(), strength.float(), r.float())
    assert s32.dtype == torch.float32
    assert torch.allclose(s32, ref_scores.float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(d32["debit"], ref_det["debit"].float(), atol=1e-5, rtol=1e-5)

    s_mix, d_mix = mod(z, x, h.float(), U, D, gamma, strength, r)
    assert s_mix.dtype == torch.float32 and d_mix["debit"].dtype == torch.float32


@pytest.mark.parametrize("mode", ALL_MODES)
def test_strict_causality_future_tampering(mode: str) -> None:
    hidden, vocab, width = 5, 6, 4
    z, x, h, U, D, gamma, strength, r = _make_inputs(2, 6, vocab, hidden, width, seed=201, dtype=torch.float64)
    mod = DiagonalRoute(hidden=hidden, mode=mode, initial=0.4)
    if mode in LEARNABLE_MODES:
        with torch.no_grad():
            mod.A.weight.fill_(0.3)
            mod.L.weight.fill_(-0.25)

    t_cut = 3
    z2, x2, h2, U2, D2, g2, str2, r2 = [t.clone() for t in (z, x, h, U, D, gamma, strength, r)]
    gen = torch.Generator().manual_seed(202)
    z2[:, t_cut:] = torch.randn((2, 3, vocab), generator=gen, dtype=torch.float64)
    x2[:, t_cut:] = torch.randint(0, vocab, (2, 3), generator=gen, dtype=torch.long)
    h2[:, t_cut:] = torch.randn((2, 3, hidden), generator=gen, dtype=torch.float64)
    D2[:, t_cut:] = torch.randn((2, 3, width), generator=gen, dtype=torch.float64)
    g2[:, t_cut:] = torch.rand((2, 3), generator=gen, dtype=torch.float64)
    str2[:, t_cut - 1 :] = torch.rand((2, 3, 1), generator=gen, dtype=torch.float64)
    r2[:, t_cut:] = torch.randn((2, 3, 1), generator=gen, dtype=torch.float64)

    s1, det1 = mod(z, x, h, U, D, gamma, strength, r)
    s2, det2 = mod(z2, x2, h2, U2, D2, g2, str2, r2)
    assert torch.equal(s1[:, :t_cut], s2[:, :t_cut])
    assert torch.equal(det1["a"][:, :t_cut], det2["a"][:, :t_cut])
    assert torch.equal(det1["g"][:, :t_cut], det2["g"][:, :t_cut])
    assert torch.equal(det1["coeff"][:, :t_cut, :t_cut], det2["coeff"][:, :t_cut, :t_cut])
    assert torch.equal(det1["debit"][:, :t_cut, :t_cut], det2["debit"][:, :t_cut, :t_cut])


@pytest.mark.parametrize("mode", ALL_MODES)
def test_gradients_disables_and_fp64_autograd_parity(mode: str) -> None:
    hidden, vocab, width = 5, 4, 4
    x_rep = torch.tensor([[0, 1, 0, 2, 1], [3, 2, 2, 0, 3]], dtype=torch.long)
    z0, x0, h0, u0, d0, g0, s0, r0 = _make_inputs(
        2, 5, vocab, hidden, width, seed=301, dtype=torch.float64, x_override=x_rep
    )
    gen = torch.Generator().manual_seed(302)
    w_loss = torch.randn((2, 5, vocab), generator=gen, dtype=torch.float64)

    mod = DiagonalRoute(hidden=hidden, mode=mode, initial=0.4)
    if mode in LEARNABLE_MODES:
        with torch.no_grad():
            mod.A.weight.copy_(torch.randn((1, hidden), generator=gen) * 0.3)
            mod.L.weight.copy_(torch.randn((1, hidden), generator=gen) * 0.3)
    mod_ref = DiagonalRoute(hidden=hidden, mode=mode, initial=0.4)
    mod_ref.load_state_dict(mod.state_dict())

    z, h, U, D, gamma, strength, r = [t.clone().requires_grad_(True) for t in (z0, h0, u0, d0, g0, s0, r0)]
    scores, _ = mod(z, x0, h, U, D, gamma, strength, r)
    (scores * w_loss).sum().backward()

    zr, hr, Ur, Dr, gammar, strengthr, rr = [t.clone().requires_grad_(True) for t in (z0, h0, u0, d0, g0, s0, r0)]
    ref_scores, _ = _reference_loop_fp64(mod_ref, zr, x0, hr, Ur, Dr, gammar, strengthr, rr)
    (ref_scores * w_loss).sum().backward()

    # gamma is unconditionally detached; z always receives w_loss.
    assert gamma.grad is None
    assert z.grad is not None and torch.allclose(z.grad, w_loss, atol=1e-12)

    if mode == "off":
        for t in (h, U, D, strength, r):
            assert t.grad is None
    elif mode == "detach":
        for t in (U, D, strength, r):
            assert t.grad is None
        assert h.grad is not None and h.grad.abs().max() > 0.0
        assert torch.allclose(h.grad, hr.grad, atol=1e-10)
    else:
        for t, tr in ((U, Ur), (D, Dr), (strength, strengthr), (r, rr)):
            assert t.grad is not None and t.grad.abs().max() > 0.0
            assert torch.allclose(t.grad, tr.grad, atol=1e-10)
        if mode in ("reader", "writer", "both", "shifted", "plain"):
            assert h.grad is not None and h.grad.abs().max() > 0.0
            assert torch.allclose(h.grad, hr.grad, atol=1e-10)

    if mode in LEARNABLE_MODES:
        for (name, p), (_, pr) in zip(mod.named_parameters(), mod_ref.named_parameters()):
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing grad {mode}.{name}"
            disabled_proj = (
                (mode == "scalar" and name in ("A.weight", "L.weight"))
                or (mode == "reader" and name == "L.weight")
                or (mode == "writer" and name == "A.weight")
            )
            if disabled_proj:
                assert p.grad.abs().max() == 0.0
            else:
                assert p.grad.abs().max() > 0.0
                assert pr.grad is not None and torch.allclose(p.grad, pr.grad, atol=1e-6, rtol=1e-5)

    # Disable flags ('nodiscount', 'constant', unrelated) and finite zero grads on learnable params.
    s_unrel, d_unrel = mod(z0, x0, h0, u0, d0, g0, s0, r0, disable=("unrelated",))
    s_clean, _ = mod(z0, x0, h0, u0, d0, g0, s0, r0, disable=())
    assert torch.equal(s_unrel, s_clean)

    for dis in ("nodiscount", "constant"):
        mod.zero_grad(set_to_none=True)
        zd = z0.clone().requires_grad_(True)
        sd, detd = mod(zd, x0, h0, u0, d0, g0, s0, r0, disable=dis)
        ref_sd, ref_detd = _reference_loop_fp64(mod, z0, x0, h0, u0, d0, g0, s0, r0, disable=dis)
        assert torch.allclose(sd, ref_sd, atol=1e-12)
        assert torch.allclose(detd["debit"], ref_detd["debit"], atol=1e-12)
        if dis == "nodiscount":
            assert torch.equal(sd, z0)
            assert torch.equal(detd["coeff"], torch.zeros_like(detd["coeff"]))
        (sd * w_loss).sum().backward()
        assert zd.grad is not None and torch.allclose(zd.grad, w_loss, atol=1e-12)
        for name, p in mod.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() == 0.0


def test_boundary_t1_empty_batch_all_same_token_and_bf16_autocast() -> None:
    hidden, vocab, width = 5, 4, 4

    # 1. T=1 with strength=None and strength=[B, 0, 1] across all modes.
    for mode in ALL_MODES:
        mod = DiagonalRoute(hidden=hidden, mode=mode, initial=0.35)
        z0, x, h, U0, D0, gamma, _, r0 = _make_inputs(2, 1, vocab, hidden, width, seed=401, dtype=torch.float64)
        for st_in in (None, torch.zeros((2, 0, 1), dtype=torch.float64)):
            mod.zero_grad(set_to_none=True)
            z = z0.clone().requires_grad_(True)
            U = U0.clone().requires_grad_(True)
            D = D0.clone().requires_grad_(True)
            r = r0.clone().requires_grad_(True)
            sc, det = mod(z, x, h, U, D, gamma, st_in, r)
            ref_sc, ref_det = _reference_loop_fp64(mod, z0, x, h, U0, D0, gamma, st_in, r0)
            assert torch.allclose(sc, ref_sc, atol=1e-12)
            assert torch.allclose(det["debit"], ref_det["debit"], atol=1e-12)
            sc.sum().backward()
            assert z.grad is not None and torch.isfinite(z.grad).all()
            for name, p in mod.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"T=1 grad {mode}.{name}"

    # 2. All identical tokens x = [[2, 2, 2, 2, 2]] accumulates all prefix debits onto token 2.
    x_same = torch.full((1, 5), 2, dtype=torch.long)
    z, x, h, U, D, gamma, strength, r = _make_inputs(
        1, 5, vocab, hidden, width, seed=402, dtype=torch.float64, x_override=x_same
    )
    mod_b = DiagonalRoute(hidden=hidden, mode="both", initial=0.5)
    sc, det = mod_b(z, x, h, U, D, gamma, strength, r)
    assert torch.allclose(z[0, :, 2] - sc[0, :, 2], det["debit"][0].sum(dim=-1), atol=1e-12)
    for v in (0, 1, 3):
        assert torch.equal(sc[0, :, v], z[0, :, v])

    # 3. Empty batch B=0.
    z_e, x_e, h_e, U_e, D_e, g_e, st_e, r_e = _make_inputs(0, 3, vocab, hidden, width, seed=403, dtype=torch.float32)
    sc_e, det_e = mod_b(z_e, x_e, h_e, U_e, D_e, g_e, st_e, r_e)
    assert sc_e.shape == (0, 3, vocab) and det_e["debit"].shape == (0, 3, 3)

    # 4. CPU BF16 autocast with BF16 inputs -> FP32 outputs and finite grads across all modes.
    gen = torch.Generator().manual_seed(404)
    for mode in ALL_MODES:
        mod = DiagonalRoute(hidden=hidden, mode=mode, initial=0.4)
        z, x, h, U, D, gamma, strength, r = _make_inputs(2, 4, vocab, hidden, width, seed=405, dtype=torch.float32)
        z_bf = z.to(torch.bfloat16).requires_grad_(True)
        h_bf = h.to(torch.bfloat16).requires_grad_(True)
        u_bf = U.to(torch.bfloat16).requires_grad_(True)
        d_bf = D.to(torch.bfloat16).requires_grad_(True)
        g_bf = gamma.to(torch.bfloat16).requires_grad_(True)
        s_bf = strength.to(torch.bfloat16).requires_grad_(True)
        r_bf = r.to(torch.bfloat16).requires_grad_(True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            sc_bf, det_bf = mod(z_bf, x, h_bf, u_bf, d_bf, g_bf, s_bf, r_bf)
            loss = (sc_bf * torch.randn((2, 4, vocab), generator=gen)).sum()
        assert sc_bf.dtype == torch.float32 and torch.isfinite(sc_bf).all()
        for k in ("a", "g", "coeff", "debit"):
            assert det_bf[k].dtype == torch.float32 and torch.isfinite(det_bf[k]).all()
        loss.backward()
        assert z_bf.grad is not None and torch.isfinite(z_bf.grad).all()
        assert g_bf.grad is None
        for p in mod.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()


def test_invalid_arguments_raise() -> None:
    for kw in (
        dict(hidden=0, mode="both", initial=0.5),
        dict(hidden=True, mode="both", initial=0.5),
        dict(hidden=4, mode="bad", initial=0.5),
        dict(hidden=4, mode="fixed", initial=-0.1),
        dict(hidden=4, mode="fixed", initial=1.1),
        dict(hidden=4, mode="both", initial=0.0),
        dict(hidden=4, mode="both", initial=1.0),
        dict(hidden=4, mode="scalar", initial=float("nan")),
        dict(hidden=4, mode="fixed", initial=False),
    ):
        with pytest.raises(ValueError):
            DiagonalRoute(**kw)

    mod = DiagonalRoute(hidden=5, mode="both", initial=0.5)
    z, x, h, U, D, gamma, strength, r = _make_inputs(2, 3, 4, 5, 4, seed=501, dtype=torch.float32)

    with pytest.raises(ValueError):
        mod(z, x, h, U, D, gamma, None, r)  # strength=None forbidden when T>1
    with pytest.raises(ValueError):
        mod(z[:, :0], x[:, :0], h[:, :0], U, D[:, :0], gamma[:, :0], None, r[:, :0])
    with pytest.raises(ValueError):
        mod(z, x.int(), h, U, D, gamma, strength, r)
    with pytest.raises(ValueError):
        mod(z, x, h[..., :4], U, D, gamma, strength, r)
    with pytest.raises(ValueError):
        mod(z, x, h, U[:3], D, gamma, strength, r)
    with pytest.raises(ValueError):
        mod(z, x, h, U, D, gamma, strength[:, :1], r)
    with pytest.raises(ValueError):
        mod(z, x, h, U, D, gamma, strength, r.squeeze(-1))
    with pytest.raises(ValueError):
        mod(z, x, h, U, D, gamma, strength, r, disable=("nodiscount", "constant"))
    with pytest.raises(TypeError):
        mod(z, x, h, U, D, gamma, strength, r, disable=(123,))  # type: ignore[arg-type]
