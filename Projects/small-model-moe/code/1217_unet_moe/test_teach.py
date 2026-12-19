from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from cross import Cross
from ranked import Ranked
from teach import teach_loss


def _assert_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} to be raised, but nothing was raised")


def _ref_teach_loss(
    model: Cross,
    out: Dict[str, torch.Tensor],
    y: torch.Tensor,
    mode: str = "teach",
    temperature: float = 1.0,
    period: int = 1,
) -> torch.Tensor:
    """Independent explicit-loop double-precision reference for teach_loss."""
    scores = out["scores"].detach().to(dtype=torch.float64)
    attn = out["attention"].detach().to(dtype=torch.float64)
    exp_in = out["expert_input"].detach().to(dtype=torch.float64)
    w1 = model.expert_w1.detach().to(dtype=torch.float64)
    w2 = model.expert_w2.detach().to(dtype=torch.float64)
    fn_w = model.final_norm.weight.detach().to(dtype=torch.float64)
    head_w = model.lm_head.weight.detach().to(dtype=torch.float64)
    eps = model.final_norm.eps

    B, T, E = scores.shape
    selected = []
    if y.ndim == 1:
        for i in range(B):
            selected.append((i, T - 1, int(y[i].item())))
    else:
        for i in range(B):
            j = i % period
            while j < T:
                selected.append((i, j, int(y[i, j].item())))
                j += period

    M = len(selected)
    a_rows = []
    sc_rows = []
    valid_flags = []

    for i, j, tgt in selected:
        sc_rows.append(scores[i, j])
        is_valid = tgt != -100
        valid_flags.append(is_valid)
        a_e = []
        for e in range(E):
            delta_e = torch.matmul(F.gelu(torch.matmul(exp_in[i, j], w1[e])), w2[e])
            h_e = attn[i, j] + delta_e
            inv_rms = torch.rsqrt(h_e.pow(2).mean() + eps)
            h_norm = h_e * inv_rms * fn_w
            logits_e = F.linear(h_norm, head_w)
            lp = F.log_softmax(logits_e, dim=-1)
            a_e.append(lp[tgt if is_valid else 0])
        a_rows.append(torch.stack(a_e))

    a_mat = torch.stack(a_rows)  # [M, E]
    sc_mat = torch.stack(sc_rows)  # [M, E]
    valid_t = torch.tensor(valid_flags, dtype=torch.bool, device=scores.device)
    denom = max(1, sum(1 for v in valid_flags if v))

    if mode == "marginal":
        per_pos = -torch.logsumexp(a_mat, dim=-1) + math.log(float(E))
    elif mode == "latent":
        log_q = F.log_softmax(sc_mat, dim=-1)
        per_pos = -torch.logsumexp(log_q + a_mat, dim=-1)
    else:
        log_q = F.log_softmax(sc_mat, dim=-1)
        r = F.softmax(a_mat / temperature, dim=-1)
        if mode == "permute":
            r_clean = []
            for m_i in range(M):
                if valid_flags[m_i]:
                    r_clean.append(r[m_i])
                else:
                    r_clean.append(F.softmax(sc_mat[m_i], dim=-1))
            r_clean_t = torch.stack(r_clean)
            r = r_clean_t.roll(shifts=1, dims=0)
        per_pos = -(r * log_q).sum(dim=-1)

    total = torch.zeros((), dtype=torch.float64, device=scores.device)
    for m_i in range(M):
        if valid_flags[m_i]:
            total = total + per_pos[m_i]
    out_dtype = (
        torch.float64
        if (out["scores"].dtype == torch.float64 and model.lm_head.weight.dtype == torch.float64)
        else torch.float32
    )
    return (total / float(denom)).to(dtype=out_dtype)


def test_independent_reference_all_modes_1d_and_2d():
    torch.manual_seed(7)
    B, T, V = 3, 6, 17
    x = torch.randint(0, V, (B, T), dtype=torch.int64)
    y_1d = torch.tensor([3, -100, 11], dtype=torch.int64)
    y_2d = torch.randint(0, V, (B, T), dtype=torch.int64)
    y_2d[0, 2] = -100
    y_2d[1, 1] = -100
    y_2d[2, 4] = -100

    for use, source in (("state", "mm"), ("read", "cf")):
        for dtype in (torch.float64, torch.float32):
            tol = 1e-12 if dtype == torch.float64 else 1e-5
            torch.manual_seed(13)
            m = Cross(
                vocab=V, dim=16, heads=4, span=10, stride=3, window=4, experts=4, hidden=16,
                site="after", rule="soft", carrier="fine", route="nested",
                read_heads=2, match_width=6, source=source, use=use,
            ).to(dtype=dtype)

            out_1d = m(x, last=True, trace=True)
            out_2d = m(x, last=False, trace=True)

            # 1D y with period=1
            for mode, temps in (
                ("teach", (0.5, 1.0, 2.0)),
                ("permute", (0.7, 1.0)),
                ("latent", (1.0,)),
                ("marginal", (1.0,)),
            ):
                for temp in temps:
                    got = teach_loss(m, out_1d, y_1d, mode=mode, temperature=temp, period=1)
                    ref = _ref_teach_loss(m, out_1d, y_1d, mode=mode, temperature=temp, period=1)
                    assert got.ndim == 0 and got.dtype == dtype
                    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)

            # 2D y with period in (1, 2, 3)
            for period in (1, 2, 3):
                for mode, temp in (
                    ("teach", 0.8),
                    ("permute", 0.8),
                    ("latent", 1.0),
                    ("marginal", 1.0),
                ):
                    got = teach_loss(m, out_2d, y_2d, mode=mode, temperature=temp, period=period)
                    ref = _ref_teach_loss(m, out_2d, y_2d, mode=mode, temperature=temp, period=period)
                    assert got.ndim == 0 and got.dtype == dtype
                    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)


def test_gradient_destinations_and_double_gradcheck():
    torch.manual_seed(23)
    B, T, V = 2, 6, 13
    x = torch.randint(0, V, (B, T), dtype=torch.int64)
    y = torch.randint(0, V, (B, T), dtype=torch.int64)
    y[0, 0] = -100

    # 1) Detached leaf out dict: verify exact gradient destinations per mode
    m = Cross(
        vocab=V, dim=8, heads=2, span=8, stride=2, window=3, experts=3, hidden=8,
        site="after", rule="soft", source="cf", use="read", read_heads=2, match_width=4,
    ).double()
    base_out = m(x, last=False, trace=True)

    for mode in ("teach", "permute", "latent", "marginal"):
        m.zero_grad(set_to_none=True)
        sc_leaf = base_out["scores"].detach().clone().requires_grad_(True)
        at_leaf = base_out["attention"].detach().clone().requires_grad_(True)
        ei_leaf = base_out["expert_input"].detach().clone().requires_grad_(True)
        out_leaf = {"scores": sc_leaf, "attention": at_leaf, "expert_input": ei_leaf}

        loss = teach_loss(m, out_leaf, y, mode=mode, temperature=1.0, period=2)
        loss.backward()

        if mode in ("teach", "permute"):
            assert sc_leaf.grad is not None and sc_leaf.grad.abs().max().item() > 1e-6
            # Ignored position (0, 0) must receive strictly zero gradient (even via permute fallback)
            assert torch.equal(sc_leaf.grad[0, 0], torch.zeros_like(sc_leaf.grad[0, 0]))
            assert at_leaf.grad is None
            assert ei_leaf.grad is None
            assert m.expert_w1.grad is None and m.expert_w2.grad is None
            assert m.final_norm.weight.grad is None and m.lm_head.weight.grad is None
        elif mode == "latent":
            assert sc_leaf.grad is not None and sc_leaf.grad.abs().max().item() > 1e-6
            assert at_leaf.grad is not None and at_leaf.grad.abs().max().item() > 1e-6
            assert ei_leaf.grad is not None and ei_leaf.grad.abs().max().item() > 1e-6
            assert m.expert_w1.grad is not None and m.expert_w1.grad.abs().max().item() > 1e-6
            assert m.lm_head.weight.grad is not None and m.lm_head.weight.grad.abs().max().item() > 1e-6
        else:  # marginal
            assert sc_leaf.grad is None
            assert at_leaf.grad is not None and at_leaf.grad.abs().max().item() > 1e-6
            assert ei_leaf.grad is not None and ei_leaf.grad.abs().max().item() > 1e-6
            assert m.expert_w1.grad is not None and m.expert_w1.grad.abs().max().item() > 1e-6
            assert m.lm_head.weight.grad is not None and m.lm_head.weight.grad.abs().max().item() > 1e-6

        # Double-precision gradcheck on active inputs
        # For permute, use all-valid targets because invalid-row fallback detaches scores[m]
        y_gc = torch.where(y == -100, torch.zeros_like(y), y) if mode == "permute" else y
        if mode in ("teach", "permute"):
            assert torch.autograd.gradcheck(
                lambda sc_: teach_loss(
                    m,
                    {"scores": sc_, "attention": at_leaf.detach(), "expert_input": ei_leaf.detach()},
                    y_gc,
                    mode=mode,
                    temperature=1.0,
                    period=2,
                ),
                (sc_leaf.detach().clone().requires_grad_(True),),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )
        elif mode == "latent":
            assert torch.autograd.gradcheck(
                lambda sc_, at_, ei_: teach_loss(
                    m,
                    {"scores": sc_, "attention": at_, "expert_input": ei_},
                    y,
                    mode="latent",
                    temperature=1.0,
                    period=2,
                ),
                (
                    sc_leaf.detach().clone().requires_grad_(True),
                    at_leaf.detach().clone().requires_grad_(True),
                    ei_leaf.detach().clone().requires_grad_(True),
                ),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )
        else:
            assert torch.autograd.gradcheck(
                lambda at_, ei_: teach_loss(
                    m,
                    {"scores": sc_leaf.detach(), "attention": at_, "expert_input": ei_},
                    y,
                    mode="marginal",
                    temperature=1.0,
                    period=2,
                ),
                (
                    at_leaf.detach().clone().requires_grad_(True),
                    ei_leaf.detach().clone().requires_grad_(True),
                ),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )

    # 2) Live model(x) graph: verify router_out vs experts/lm_head grads
    for mode in ("teach", "permute", "latent", "marginal"):
        m.zero_grad(set_to_none=True)
        out_live = m(x, last=False, trace=True)
        teach_loss(m, out_live, y, mode=mode, period=2).backward()
        if mode in ("teach", "permute"):
            assert m.router_out.weight.grad is not None and m.router_out.weight.grad.abs().max().item() > 1e-6
            assert m.expert_w1.grad is None
            assert m.lm_head.weight.grad is None
        elif mode == "latent":
            assert m.router_out.weight.grad is not None and m.router_out.weight.grad.abs().max().item() > 1e-6
            assert m.expert_w1.grad is not None and m.expert_w1.grad.abs().max().item() > 1e-6
            assert m.lm_head.weight.grad is not None and m.lm_head.weight.grad.abs().max().item() > 1e-6
        else:  # marginal
            assert m.router_out.weight.grad is None
            assert m.expert_w1.grad is not None and m.expert_w1.grad.abs().max().item() > 1e-6
            assert m.lm_head.weight.grad is not None and m.lm_head.weight.grad.abs().max().item() > 1e-6


def test_ignored_targets_and_permute_placeholder_rule():
    torch.manual_seed(31)
    B, T, V = 3, 6, 15
    x = torch.randint(0, V, (B, T), dtype=torch.int64)
    m = Cross(
        vocab=V, dim=12, heads=4, span=8, stride=2, experts=4, hidden=12,
        site="after", rule="soft", source="cf", use="state",
    ).double()
    out_2d = m(x, last=False, trace=True)
    out_1d = m(x, last=True, trace=True)

    # 1) All targets ignored -> exact zero loss and finite zero gradients (no NaN / div-by-zero)
    y_all_ign_2d = torch.full((B, T), -100, dtype=torch.int64)
    y_all_ign_1d = torch.full((B,), -100, dtype=torch.int64)
    for mode in ("teach", "permute", "latent", "marginal"):
        for out_cur, y_cur, per in ((out_2d, y_all_ign_2d, 2), (out_1d, y_all_ign_1d, 1)):
            sc = out_cur["scores"].detach().clone().requires_grad_(True)
            at = out_cur["attention"].detach().clone().requires_grad_(True)
            ei = out_cur["expert_input"].detach().clone().requires_grad_(True)
            loss = teach_loss(
                m, {"scores": sc, "attention": at, "expert_input": ei}, y_cur, mode=mode, period=per
            )
            assert torch.equal(loss, torch.tensor(0.0, dtype=torch.float64))
            loss.backward()
            for g in (sc.grad, at.grad, ei.grad):
                if g is not None:
                    assert torch.equal(g, torch.zeros_like(g))

    # 2) permute placeholder: invalid row m uses detached softmax(scores[m]), NOT dummy token 0's a[m]
    y_ph = torch.tensor([-100, 5, 9], dtype=torch.int64)  # row 0 invalid -> rolled into valid row 1
    sc0 = out_1d["scores"].detach().clone()
    at0 = out_1d["attention"].detach().clone()
    ei0 = out_1d["expert_input"].detach().clone()
    loss_base = teach_loss(
        m, {"scores": sc0, "attention": at0, "expert_input": ei0}, y_ph, mode="permute"
    )

    # Perturbing attention[0] changes dummy a[0] (on token 0) but must NOT change permute loss
    at_alt = at0.clone()
    at_alt[0, -1] += 10.0
    loss_alt_at = teach_loss(
        m, {"scores": sc0, "attention": at_alt, "expert_input": ei0}, y_ph, mode="permute"
    )
    torch.testing.assert_close(loss_alt_at, loss_base, rtol=0.0, atol=0.0)

    # Perturbing scores[0] changes fallback softmax(scores[0]) rolled into row 1 -> MUST change loss
    sc_alt = sc0.clone()
    sc_alt[0, -1] += torch.tensor([5.0, -5.0, 2.0, -2.0], dtype=torch.float64)
    loss_alt_sc = teach_loss(
        m, {"scores": sc_alt, "attention": at0, "expert_input": ei0}, y_ph, mode="permute"
    )
    assert not torch.allclose(loss_alt_sc, loss_base)


def test_sampling_positions_consistency_and_inference_invariance():
    torch.manual_seed(41)
    B, T, V = 4, 6, 17
    x = torch.randint(0, V, (B, T), dtype=torch.int64)
    m = Cross(
        vocab=V, dim=16, heads=4, span=10, stride=2, experts=4, hidden=16,
        site="after", rule="soft", source="cf", use="read", read_heads=2, match_width=6,
    ).double()

    # Snapshot model state & inference before teach_loss
    sd_before = {k: v.detach().clone() for k, v in m.state_dict().items()}
    inf_before = m(x, last=False, trace=False)["logits"].detach().clone()

    out_2d = m(x, last=False, trace=True)
    out_snaps = {k: v.detach().clone() for k, v in out_2d.items()}

    # 1) Exact sampling pattern: row i selects j = i%period, i%period+period, ... < T
    for period in (2, 3):
        y_full = torch.randint(0, V, (B, T), dtype=torch.int64)
        selected_mask = torch.zeros(B, T, dtype=torch.bool)
        for i in range(B):
            j = i % period
            while j < T:
                selected_mask[i, j] = True
                j += period

        # Masking OUT unselected positions with -100 does not change loss at all
        y_only_sel = torch.where(selected_mask, y_full, torch.full_like(y_full, -100))
        # Masking OUT selected positions with -100 yields exact zero loss
        y_only_unsel = torch.where(~selected_mask, y_full, torch.full_like(y_full, -100))

        for mode in ("teach", "permute", "latent", "marginal"):
            l_full = teach_loss(m, out_2d, y_full, mode=mode, period=period)
            l_sel = teach_loss(m, out_2d, y_only_sel, mode=mode, period=period)
            l_unsel = teach_loss(m, out_2d, y_only_unsel, mode=mode, period=period)
            torch.testing.assert_close(l_sel, l_full, rtol=0.0, atol=0.0)
            assert torch.equal(l_unsel, torch.tensor(0.0, dtype=torch.float64))

    # 2) 1D last-step consistency with 2D y masked everywhere except last column
    y_1d = torch.randint(0, V, (B,), dtype=torch.int64)
    y_2d_last = torch.full((B, T), -100, dtype=torch.int64)
    y_2d_last[:, -1] = y_1d
    out_1d = m(x, last=True, trace=True)
    for mode in ("teach", "latent", "marginal"):
        l_1d = teach_loss(m, out_1d, y_1d, mode=mode, period=1)
        l_2d = teach_loss(m, out_2d, y_2d_last, mode=mode, period=1)
        torch.testing.assert_close(l_1d, l_2d, rtol=1e-12, atol=1e-12)

    # 3) Single-position permute (B=1, 1D y) equals teach
    x1 = x[:1]
    y1 = y_1d[:1]
    out1 = m(x1, last=True, trace=True)
    torch.testing.assert_close(
        teach_loss(m, out1, y1, mode="permute", temperature=0.7),
        teach_loss(m, out1, y1, mode="teach", temperature=0.7),
        rtol=1e-12,
        atol=1e-12,
    )

    # 4) Identical experts consistency: latent == marginal == single-expert CE
    torch.manual_seed(43)
    m_eq = Cross(vocab=V, dim=12, heads=4, span=8, experts=4, hidden=12, site="after", rule="soft").double()
    with torch.no_grad():
        m_eq.expert_w1.copy_(m_eq.expert_w1[:1].expand_as(m_eq.expert_w1))
        m_eq.expert_w2.copy_(m_eq.expert_w2[:1].expand_as(m_eq.expert_w2))
    out_eq = m_eq(x, last=True, trace=True)
    ce_ref = F.cross_entropy(out_eq["logits"], y_1d)
    torch.testing.assert_close(
        teach_loss(m_eq, out_eq, y_1d, mode="latent"), ce_ref, rtol=1e-11, atol=1e-11
    )
    torch.testing.assert_close(
        teach_loss(m_eq, out_eq, y_1d, mode="marginal"), ce_ref, rtol=1e-11, atol=1e-11
    )

    # 5) Inference & state invariance: neither model nor out mutated by teach_loss
    for k, v in sd_before.items():
        assert torch.equal(m.state_dict()[k], v)
    for k, v in out_snaps.items():
        assert torch.equal(out_2d[k], v)
    inf_after = m(x, last=False, trace=False)["logits"]
    torch.testing.assert_close(inf_after, inf_before, rtol=0.0, atol=0.0)


def test_bf16_autocast_and_invalid_arguments():
    torch.manual_seed(53)
    B, T, V = 2, 6, 17
    x = torch.randint(0, V, (B, T), dtype=torch.int64)
    y = torch.randint(0, V, (B, T), dtype=torch.int64)
    y[0, 1] = -100

    # BF16 CPU autocast returns FP32 scalar loss and finite grads
    m_fp32 = Cross(
        vocab=V, dim=16, heads=4, span=10, stride=2, experts=4, hidden=16,
        site="after", rule="soft", source="cf", use="read", read_heads=2, match_width=6,
    )
    for mode in ("teach", "permute", "latent", "marginal"):
        m_fp32.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_ac = m_fp32(x, last=False, trace=True)
            loss = teach_loss(m_fp32, out_ac, y, mode=mode, period=2)
        assert loss.dtype == torch.float32 and loss.ndim == 0 and torch.isfinite(loss)
        loss.backward()
        for p in m_fp32.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()

    # Invalid model / out / y / mode / temperature / period
    out_ok = m_fp32(x, last=False, trace=True)
    y_1d = torch.randint(0, V, (B,), dtype=torch.int64)

    _assert_raises(TypeError, teach_loss, nn.Linear(4, 4), out_ok, y)
    _assert_raises(
        TypeError,
        teach_loss,
        Ranked(vocab=V, dim=16, heads=4, span=10, experts=4, hidden=16),
        out_ok,
        y,
    )
    _assert_raises(
        ValueError,
        teach_loss,
        Cross(vocab=V, dim=16, heads=4, span=10, experts=4, hidden=16, site="both"),
        out_ok,
        y,
    )
    _assert_raises(
        ValueError,
        teach_loss,
        Cross(vocab=V, dim=16, heads=4, span=10, experts=4, hidden=16, site="after", rule="sphere"),
        out_ok,
        y,
    )

    _assert_raises(TypeError, teach_loss, m_fp32, [], y)
    _assert_raises(ValueError, teach_loss, m_fp32, {"scores": out_ok["scores"]}, y)
    _assert_raises(
        TypeError,
        teach_loss,
        m_fp32,
        {**out_ok, "scores": out_ok["scores"].to(torch.int64)},
        y,
    )
    _assert_raises(
        ValueError,
        teach_loss,
        m_fp32,
        {**out_ok, "attention": torch.zeros(B, T, 15)},
        y,
    )
    _assert_raises(
        ValueError,
        teach_loss,
        m_fp32,
        {**out_ok, "scores": torch.empty(B, T, 4, device="meta")},
        y,
    )

    _assert_raises(TypeError, teach_loss, m_fp32, out_ok, y.to(torch.int32))
    _assert_raises(TypeError, teach_loss, m_fp32, out_ok, y.float())
    _assert_raises(TypeError, teach_loss, m_fp32, out_ok, y.tolist())
    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, y.unsqueeze(-1))
    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, torch.zeros(B + 1, dtype=torch.int64))
    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, torch.zeros(B, T - 1, dtype=torch.int64))
    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, torch.empty(B, T, dtype=torch.int64, device="meta"))

    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, y, mode="bad")
    _assert_raises(TypeError, teach_loss, m_fp32, out_ok, y, mode=123)
    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, y, mode="teach", temperature=0.0)
    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, y, mode="teach", temperature=-1.0)
    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, y, mode="teach", temperature=float("nan"))
    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, y, mode="teach", temperature=float("inf"))
    _assert_raises(TypeError, teach_loss, m_fp32, out_ok, y, mode="teach", temperature=True)
    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, y, mode="latent", temperature=0.5)
    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, y, mode="marginal", temperature=2.0)

    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, y, period=0)
    _assert_raises(TypeError, teach_loss, m_fp32, out_ok, y, period=True)
    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, y, period=4)  # 6 % 4 != 0
    _assert_raises(ValueError, teach_loss, m_fp32, out_ok, y_1d, period=2)  # 1D requires period=1


if __name__ == "__main__":
    test_independent_reference_all_modes_1d_and_2d()
    test_gradient_destinations_and_double_gradcheck()
    test_ignored_targets_and_permute_placeholder_rule()
    test_sampling_positions_consistency_and_inference_invariance()
    test_bf16_autocast_and_invalid_arguments()
    print("All teach tests passed.")
