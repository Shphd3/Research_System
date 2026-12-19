from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from cross import Cross
from pyramid import _rms_norm_no_param
from split_gate import SplitGate


def _assert_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} to be raised, but nothing was raised")


def _ref_split_gate_deltas(
    expert_in: torch.Tensor,
    cond: torch.Tensor,
    weights: torch.Tensor,
    wi: torch.Tensor,
    wo: torch.Tensor,
    a: int,
    b: int,
    gate: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Independent per-expert loop double-precision reference."""
    B, T, D = expert_in.shape
    E = wi.shape[0]
    plain_out = torch.zeros(B, T, D, dtype=torch.float64)
    gated_out = torch.zeros(B, T, D, dtype=torch.float64)

    R = expert_in.detach().to(torch.float64)
    P = cond.detach().to(torch.float64)
    W = weights.detach().to(torch.float64)
    Wi = wi.detach().to(torch.float64)
    Wo = wo.detach().to(torch.float64)

    for e in range(E):
        we = W[..., e : e + 1]
        if a > 0:
            Ae = torch.matmul(F.gelu(torch.matmul(R, Wi[e, :, :a])), Wo[e, :a, :])
            plain_out = plain_out + we * Ae

        Ve = torch.matmul(R, Wi[e, :, a : a + b])
        Wge = torch.cat((Wi[e, :, a + b :], Wo[e, a + b :, :].t()), dim=-1)
        Ge = torch.matmul(P, Wge)
        if gate == "silu":
            act = F.silu(Ge)
        elif gate == "tanh":
            act = torch.tanh(Ge)
        elif gate == "shift":
            act = 1.0 + torch.tanh(Ge)
        else:  # gate == "top"
            k_top = b // 4
            act = torch.zeros_like(Ge)
            for bi in range(B):
                for ti in range(T):
                    row = Ge[bi, ti].tolist()
                    top_idx = sorted(range(b), key=lambda u: row[u], reverse=True)[:k_top]
                    for u in top_idx:
                        gval = row[u]
                        act[bi, ti, u] = gval / (1.0 + math.exp(-gval))
        Be = torch.matmul(Ve * act, Wo[e, a : a + b, :])
        gated_out = gated_out + we * Be

    return plain_out, gated_out


def test_init_matches_cross_and_groups_coverage():
    base_kw = dict(
        vocab=21, dim=16, heads=4, span=14, stride=4, window=4,
        experts=4, hidden=24, source="cf", read_heads=2, match_width=6,
        feature="sparse", balance="bal", route="nested",
    )

    for use in ("state", "read"):
        torch.manual_seed(101)
        m_c = Cross(**base_kw, use=use)
        sd_c = m_c.state_dict()
        g_c = m_c.groups()

        for cond, gate, pw in (
            ("coarse", "silu", None),
            ("state", "tanh", 0),
            ("content", "shift", 12),
            ("nested", "top", 12),
            ("product", "top", 0),
        ):
            torch.manual_seed(101)
            m_s = SplitGate(**base_kw, use=use, condition=cond, gate=gate, plain_width=pw)
            sd_s = m_s.state_dict()

            assert list(sd_s.keys()) == list(sd_c.keys())
            assert [n for n, _ in m_s.named_parameters()] == [n for n, _ in m_c.named_parameters()]
            assert [n for n, _ in m_s.named_buffers()] == [n for n, _ in m_c.named_buffers()]
            for k in sd_c:
                assert torch.equal(sd_s[k], sd_c[k])

            g_s = m_s.groups()
            assert set(g_s.keys()) == {"qk", "vo", "router", "experts", "rest"}
            seen = set()
            for gname, plist in g_s.items():
                assert [p.shape for p in plist] == [p.shape for p in g_c[gname]]
                for p in plist:
                    assert isinstance(p, nn.Parameter) and id(p) not in seen
                    seen.add(id(p))
            assert seen == {id(p) for p in m_s.parameters()}


def test_independent_loop_reference_all_conditions_gates_and_a_zero():
    torch.manual_seed(7)
    B, T, D, H = 2, 7, 16, 24  # a=12 -> b=8 (div by 4); a=0 -> b=16 (div by 4)
    x = torch.randint(0, 19, (B, T), dtype=torch.int64)

    for condition in ("coarse", "state", "content", "nested", "product"):
        for gate in ("silu", "tanh", "shift", "top"):
            for use, pw in (("read", None), ("state", 0)):
                torch.manual_seed(19)
                m = SplitGate(
                    vocab=19, dim=D, heads=4, span=12, stride=4, window=4,
                    experts=4, hidden=H, balance="bal", route="nested",
                    carrier="fine", lag=8, address="token", read_heads=2, match_width=6,
                    source="cf", use=use, condition=condition, gate=gate, plain_width=pw,
                ).double()

                out_plain = m(x, trace=False, parts=False)
                out_tr = m(x, trace=True, parts=False)
                out_pt = m(x, trace=True, parts=True)

                assert set(out_plain.keys()) == {"logits", "aux", "loads"}
                assert "plain_delta" not in out_tr and "gated_delta" not in out_tr and "gate_input" not in out_tr
                assert "plain_delta" in out_pt and "gated_delta" in out_pt and "gate_input" in out_pt

                for k in ("logits", "aux", "loads"):
                    torch.testing.assert_close(out_tr[k], out_plain[k], rtol=0.0, atol=0.0)
                    torch.testing.assert_close(out_pt[k], out_plain[k], rtol=0.0, atol=0.0)
                for k in out_tr:
                    torch.testing.assert_close(out_pt[k], out_tr[k], rtol=0.0, atol=0.0)

                X = m.dec_moe_norm(out_pt["attention"])
                C = out_pt["coarse"]
                exp_in = out_pt["expert_input"]
                if condition == "coarse":
                    exp_cond = _rms_norm_no_param(C)
                elif condition == "state":
                    exp_cond = X
                elif condition == "content":
                    exp_cond = exp_in
                elif condition == "nested":
                    exp_cond = (X + _rms_norm_no_param(C)) / math.sqrt(2.0)
                else:
                    exp_cond = X * torch.tanh(_rms_norm_no_param(C))

                torch.testing.assert_close(out_pt["gate_input"], exp_cond, rtol=1e-12, atol=1e-12)

                a_exp = H // 2 if pw is None else pw
                b_exp = 2 * (H - a_exp) // 3
                p_ref, g_ref = _ref_split_gate_deltas(
                    exp_in, exp_cond, out_pt["weights"], m.expert_w1, m.expert_w2, a_exp, b_exp, gate
                )
                torch.testing.assert_close(out_pt["plain_delta"], p_ref, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(out_pt["gated_delta"], g_ref, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(
                    out_pt["plain_delta"] + out_pt["gated_delta"],
                    out_pt["delta"],
                    rtol=1e-12,
                    atol=1e-12,
                )
                if a_exp == 0:
                    assert torch.equal(out_pt["plain_delta"], torch.zeros_like(out_pt["delta"]))
                    torch.testing.assert_close(out_pt["gated_delta"], out_pt["delta"], rtol=0.0, atol=0.0)

    # Confirm gate='top' selects by raw g (even when all g < 0, top b/4 remain non-zero silu(g))
    m_top = SplitGate(
        vocab=19, dim=16, heads=4, span=12, experts=4, hidden=24,
        condition="content", gate="top", plain_width=0,
    ).double()
    g_neg = torch.tensor([[[-0.2, -0.8, -3.0, -6.0] * 4]], dtype=torch.float64)  # [1, 1, 16]
    act_neg = m_top._apply_gate(g_neg)
    assert (act_neg != 0).sum().item() == 4  # b//4 = 4
    expected_top_val = F.silu(torch.tensor(-0.2, dtype=torch.float64))
    torch.testing.assert_close(
        act_neg[0, 0, [0, 4, 8, 12]],
        expected_top_val.expand(4),
        rtol=1e-12,
        atol=1e-12,
    )


def test_overrides_coarse_route_coarse_and_weights():
    torch.manual_seed(203)
    B, T, D = 2, 9, 16
    x = torch.randint(0, 19, (B, T), dtype=torch.int64)
    rc_alt = torch.randn(B, T, D, dtype=torch.float64) * 3.0 + 1.0

    # 1) route='flat', condition='coarse': route_coarse ONLY changes gate_input -> gated_delta -> delta -> logits!
    torch.manual_seed(211)
    m = SplitGate(
        vocab=19, dim=D, heads=4, span=12, stride=4, experts=4, hidden=24,
        route="flat", source="cf", use="read", read_heads=2, match_width=6,
        condition="coarse", gate="silu", plain_width=12,
    ).double()
    out0 = m(x, trace=True, parts=True)

    # Identity override reproduces every key including parts
    out_id = m(
        x,
        trace=True,
        parts=True,
        override={
            "coarse": out0["coarse"],
            "weights": out0["weights"],
            "route_coarse": out0["coarse"],
        },
    )
    for k in out0:
        torch.testing.assert_close(out_id[k], out0[k], rtol=0.0, atol=0.0)

    # route_coarse isolation
    out_rc = m(x, trace=True, parts=True, override={"route_coarse": rc_alt})
    for unchanged in (
        "fine", "coarse", "merged", "q", "k", "v", "read", "attention",
        "expert_input", "route_input", "scores", "weights", "loads", "aux", "plain_delta",
    ):
        torch.testing.assert_close(out_rc[unchanged], out0[unchanged], rtol=0.0, atol=0.0)
    assert not torch.allclose(out_rc["gate_input"], out0["gate_input"])
    assert not torch.allclose(out_rc["gated_delta"], out0["gated_delta"])
    assert not torch.allclose(out_rc["delta"], out0["delta"])
    assert not torch.allclose(out_rc["logits"], out0["logits"])
    torch.testing.assert_close(
        out_rc["plain_delta"] + out_rc["gated_delta"], out_rc["delta"], rtol=1e-12, atol=1e-12
    )

    # weights override updates plain_delta & gated_delta while preserving scores/loads/aux/gate_input
    w_ov = torch.tensor([0.7, 0.3, 0.0, 0.0], dtype=torch.float64).view(1, 1, 4).expand(B, T, 4).clone()
    out_w = m(x, trace=True, parts=True, override={"weights": w_ov})
    for unchanged in ("scores", "loads", "aux", "gate_input"):
        torch.testing.assert_close(out_w[unchanged], out0[unchanged], rtol=0.0, atol=0.0)
    assert not torch.allclose(out_w["plain_delta"], out0["plain_delta"])
    assert not torch.allclose(out_w["gated_delta"], out0["gated_delta"])
    torch.testing.assert_close(
        out_w["plain_delta"] + out_w["gated_delta"], out_w["delta"], rtol=1e-12, atol=1e-12
    )

    # coarse override changes coarse, merged, gate_input, logits
    out_c = m(x, trace=True, parts=True, override={"coarse": torch.zeros_like(out0["coarse"])})
    assert not torch.allclose(out_c["logits"][:, 3:], out0["logits"][:, 3:])


def test_causality_bf16_and_double_gradcheck():
    torch.manual_seed(307)
    B, T_full, D = 2, 11, 16
    x = torch.randint(0, 21, (B, T_full), dtype=torch.int64)

    for cond, gate, pw in (("product", "top", 12), ("coarse", "silu", 0)):
        torch.manual_seed(311)
        m = SplitGate(
            vocab=21, dim=D, heads=4, span=14, stride=4, window=3, experts=4, hidden=24,
            balance="bal", route="nested", carrier="fine", lag=12, address="token",
            read_heads=2, match_width=6, source="cf", use="read",
            condition=cond, gate=gate, plain_width=pw,
        ).double()
        out_full = m(x, trace=True, parts=True)

        for t1 in (1, 3, 4, 7, 8, 10):
            out_pre = m(x[:, :t1], trace=True, parts=True)
            for k in ("logits", "delta", "plain_delta", "gated_delta", "gate_input"):
                torch.testing.assert_close(
                    out_pre[k], out_full[k][:, :t1], rtol=1e-11, atol=1e-11
                )

            x_p = x.clone()
            x_p[:, t1:] = (x_p[:, t1:] + 5) % 21
            out_p = m(x_p, trace=True, parts=True)
            for k in ("logits", "delta", "plain_delta", "gated_delta", "gate_input"):
                torch.testing.assert_close(
                    out_p[k][:, :t1], out_full[k][:, :t1], rtol=1e-11, atol=1e-11
                )

        # Backward causality
        x_disj = torch.tensor([[0, 1, 2, 3, 10, 11, 12, 13, 14, 15, 16]], dtype=torch.int64)
        m.zero_grad(set_to_none=True)
        m(x_disj)["logits"][:, :4].square().sum().backward()
        assert torch.equal(
            m.tok_emb.weight.grad[10:17],
            torch.zeros_like(m.tok_emb.weight.grad[10:17]),
        )

    # BF16 CPU autocast forward + backward & verify ALL three weight slices receive gradients
    torch.manual_seed(317)
    m_bf = SplitGate(
        vocab=19, dim=16, heads=4, span=12, stride=4, experts=4, hidden=24,
        balance="bal", route="product", source="cf", use="read",
        read_heads=2, match_width=6, condition="product", gate="top", plain_width=12,
    )
    x_bf = torch.randint(0, 19, (2, 9), dtype=torch.int64)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = m_bf(x_bf, trace=True, parts=True)
        loss = out_bf["logits"].float().square().mean() + 0.1 * out_bf["aux"]
    loss.backward()
    assert out_bf["aux"].dtype == torch.float32
    assert out_bf["scores"].dtype == torch.float32
    for p in m_bf.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    # All slices (:a, a:a+b, a+b:) of expert_w1 and expert_w2 have non-zero gradients
    a, b = m_bf.plain_width, m_bf.gated_width
    for sl in (slice(0, a), slice(a, a + b), slice(a + b, 24)):
        assert m_bf.expert_w1.grad[:, :, sl].abs().max().item() > 0.0
        assert m_bf.expert_w2.grad[:, sl, :].abs().max().item() > 0.0

    # Double-precision gradcheck across gates & plain_width=0 / >0
    x_s = torch.tensor([[0, 1, 2]], dtype=torch.int64)
    for gate, pw in (("silu", 6), ("tanh", 0), ("shift", 6), ("top", 0)):
        torch.manual_seed(331)
        m64 = SplitGate(
            vocab=11, dim=6, heads=2, span=6, stride=2, window=3, experts=2, hidden=12,
            topk=2, route="nested", source="cf", use="read", read_heads=2, match_width=4,
            lag=5, address="token", condition="product", gate=gate, plain_width=pw,
        ).double()
        c_var = torch.randn(1, 3, 6, dtype=torch.float64, requires_grad=True)
        rc_var = torch.randn(1, 3, 6, dtype=torch.float64, requires_grad=True)

        def _fn(c_, rc_):
            o = m64(x_s, override={"coarse": c_, "route_coarse": rc_})
            return o["logits"], o["aux"]

        assert torch.autograd.gradcheck(
            _fn,
            (c_var, rc_var),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

        # Directional finite-difference check on expert_w1 & expert_w2 (covers plain, V, Wo, and Wg slices)
        m64.zero_grad(set_to_none=True)
        m64(x_s)["logits"].square().sum().backward()
        v1 = torch.randn_like(m64.expert_w1)
        v2 = torch.randn_like(m64.expert_w2)
        analytic = (m64.expert_w1.grad * v1).sum() + (m64.expert_w2.grad * v2).sum()
        eps = 1e-6
        with torch.no_grad():
            m64.expert_w1.add_(v1, alpha=eps)
            m64.expert_w2.add_(v2, alpha=eps)
            loss_p = m64(x_s)["logits"].square().sum()
            m64.expert_w1.add_(v1, alpha=-2.0 * eps)
            m64.expert_w2.add_(v2, alpha=-2.0 * eps)
            loss_m = m64(x_s)["logits"].square().sum()
            m64.expert_w1.add_(v1, alpha=eps)
            m64.expert_w2.add_(v2, alpha=eps)
        numeric = (loss_p - loss_m) / (2.0 * eps)
        torch.testing.assert_close(analytic, numeric, rtol=1e-5, atol=1e-5)


def test_invalid_arguments():
    base_kw = dict(vocab=19, dim=16, heads=4, span=12, stride=4, experts=4, hidden=24)

    # Site & use constraints
    _assert_raises(ValueError, SplitGate, **base_kw, site="both")
    _assert_raises(ValueError, SplitGate, **base_kw, site="skip")
    _assert_raises(ValueError, SplitGate, **base_kw, use="skip")
    _assert_raises(ValueError, SplitGate, **base_kw, use="parent")

    # Invalid condition / gate
    _assert_raises(ValueError, SplitGate, **base_kw, condition="bad")
    _assert_raises(TypeError, SplitGate, **base_kw, condition=None)
    _assert_raises(ValueError, SplitGate, **base_kw, gate="bad")
    _assert_raises(TypeError, SplitGate, **base_kw, gate=123)

    # Invalid plain_width
    _assert_raises(TypeError, SplitGate, **base_kw, plain_width=True)
    _assert_raises(TypeError, SplitGate, **base_kw, plain_width=False)
    _assert_raises(TypeError, SplitGate, **base_kw, plain_width=12.0)
    _assert_raises(ValueError, SplitGate, **base_kw, plain_width=-3)
    _assert_raises(ValueError, SplitGate, **base_kw, plain_width=24)  # a == hidden
    _assert_raises(ValueError, SplitGate, **base_kw, plain_width=27)  # a > hidden
    _assert_raises(ValueError, SplitGate, **base_kw, plain_width=10)  # (24-10)=14 % 3 != 0
    _assert_raises(ValueError, SplitGate, vocab=19, dim=16, heads=4, span=12, experts=4, hidden=14)  # default a=7, 7%3!=0
    # gate='top' requires b % 4 == 0: hidden=12, a=3 -> b=6 (6 % 4 != 0)
    _assert_raises(
        ValueError,
        SplitGate,
        vocab=19, dim=16, heads=4, span=12, experts=4, hidden=12,
        gate="top", plain_width=3,
    )

    # Invalid forward parts / trace
    m = SplitGate(**base_kw)
    x = torch.randint(0, 19, (2, 5), dtype=torch.int64)
    _assert_raises(ValueError, m, x, trace=False, parts=True)
    _assert_raises(TypeError, m, x, trace=True, parts=1)
    _assert_raises(TypeError, m, x, trace=1, parts=False)


if __name__ == "__main__":
    test_init_matches_cross_and_groups_coverage()
    test_independent_loop_reference_all_conditions_gates_and_a_zero()
    test_overrides_coarse_route_coarse_and_weights()
    test_causality_bf16_and_double_gradcheck()
    test_invalid_arguments()
    print("All split_gate tests passed.")
