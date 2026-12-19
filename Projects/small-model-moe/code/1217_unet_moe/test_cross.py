from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from cross import Cross
from ranked import Ranked


def _assert_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} to be raised, but nothing was raised")


def _manual_causal_sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, read_heads: int
) -> torch.Tensor:
    B, T, A = q.shape
    B_w = v.shape[2]
    d_qk = A // read_heads
    d_vo = B_w // read_heads
    qh = q.reshape(B, T, read_heads, d_qk).transpose(1, 2)
    kh = k.reshape(B, T, read_heads, d_qk).transpose(1, 2)
    vh = v.reshape(B, T, read_heads, d_vo).transpose(1, 2)
    scores = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(float(d_qk))
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
    attn = F.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
    return torch.matmul(attn, vh).transpose(1, 2).reshape(B, T, B_w)


def _manual_experts(
    expert_in: torch.Tensor,
    weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    B, T, D = expert_in.shape
    E = w1.shape[0]
    out = torch.zeros(B, T, D, dtype=expert_in.dtype, device=expert_in.device)
    for e in range(E):
        ye = torch.matmul(F.gelu(torch.matmul(expert_in, w1[e])), w2[e])
        out = out + ye * weights[..., e : e + 1]
    return out


def test_default_mm_state_matches_ranked_forward_and_gradients():
    x = torch.randint(0, 21, (2, 9), dtype=torch.int64)
    base_kw = dict(vocab=21, dim=16, heads=4, span=14, stride=4, window=4, experts=4, hidden=16)

    configs = [
        dict(
            site="after", rule="soft", carrier="merged", address="token",
            read_heads=2, match_width=6, feature="sparse", balance="bal", route="nested",
        ),
        dict(
            site="both", rule="sphere", carrier="fine", address="fine",
            read_heads=4, match_width=24, feature="fixed", balance="aux", route="product",
        ),
        dict(
            site="qk", rule="linear", carrier="lexical", address="none",
            read_heads=2, match_width=10, feature="wide", balance="raw", route="coarse",
        ),
    ]

    for idx, cfg in enumerate(configs):
        seed = 100 + idx
        torch.manual_seed(seed)
        m_r = Ranked(**base_kw, **cfg).double()
        torch.manual_seed(seed)
        m_c = Cross(**base_kw, **cfg, source="mm", use="state").double()

        # Identical state_dict and parameter groups
        sd_r, sd_c = m_r.state_dict(), m_c.state_dict()
        assert list(sd_c.keys()) == list(sd_r.keys())
        for k in sd_r:
            assert torch.equal(sd_c[k], sd_r[k])

        g_r, g_c = m_r.groups(), m_c.groups()
        assert set(g_c.keys()) == set(g_r.keys()) == {"qk", "vo", "router", "experts", "rest"}
        for gname in g_r:
            assert [p.shape for p in g_c[gname]] == [p.shape for p in g_r[gname]]

        # Forward & trace match item-by-item
        out_r = m_r(x, trace=True)
        out_c = m_c(x, trace=True)
        out_c_plain = m_c(x, trace=False)
        for k in ("logits", "aux", "loads"):
            torch.testing.assert_close(out_c[k], out_c_plain[k], rtol=0.0, atol=0.0)
        for k in out_r:
            torch.testing.assert_close(out_c[k], out_r[k], rtol=1e-12, atol=1e-12)
        assert "expert_input" in out_c and "route_input" in out_c

        torch.testing.assert_close(
            m_c(x, last=True)["logits"], m_r(x, last=True)["logits"], rtol=1e-12, atol=1e-12
        )

        # Gradients match on every parameter
        (out_r["logits"].square().mean() + 0.1 * out_r["aux"]).backward()
        (out_c["logits"].square().mean() + 0.1 * out_c["aux"]).backward()
        for (nr, pr), (nc, pc) in zip(m_r.named_parameters(), m_c.named_parameters()):
            assert nr == nc
            if not pr.requires_grad:
                assert pr.grad is None and pc.grad is None
            else:
                torch.testing.assert_close(pc.grad, pr.grad, rtol=1e-11, atol=1e-11)


def test_cf_fc_and_source_combinations_independent_formula():
    torch.manual_seed(201)
    B, T, D, H = 2, 7, 16, 4
    r_heads, A = 2, 6
    x = torch.randint(0, 19, (B, T), dtype=torch.int64)
    gain = 1.2
    sharp = 1.4
    inv_norm = 1.0 / math.sqrt(1.0 + gain * gain)

    cases = [
        ("cf", "after", "state", "fine", "token"),
        ("fc", "after", "read", "lexical", "fine"),
        ("cf", "qk", "state", "merged", "token"),
        ("fc", "both", "skip", "fine", "none"),
        ("cm", "vo", "parent", "lexical", "token"),
        ("mf", "q", "skip", "merged", "fine"),
        ("cc", "k", "parent", "fine", "none"),
    ]

    for source, site, use, carrier, address in cases:
        torch.manual_seed(211)
        m = Cross(
            vocab=19,
            dim=D,
            heads=H,
            span=12,
            stride=4,
            window=4,
            experts=4,
            hidden=D,
            site=site,
            rule="sphere",
            carrier=carrier,
            route="nested",
            lag=9,
            address=address,
            gain=gain,
            match_init="copy",
            sharp=sharp,
            read_heads=r_heads,
            match_width=A,
            source=source,
            use=use,
        ).double()

        out = m(x, trace=True)
        h0 = m.tok_emb(x) + m.pos_emb[:T].unsqueeze(0)
        F_seq, C, M = out["fine"], out["coarse"], out["merged"]
        delta = out["delta"]
        src_map = {"m": M, "f": F_seq, "c": C}
        P = src_map[source[0]]
        S = src_map[source[1]]
        R = M if carrier == "merged" else (F_seq if carrier == "fine" else h0)

        if site == "after":
            q_in = m.dec_attn_norm(P)
            k_in = m.dec_attn_norm(S)
            v_in = m.dec_attn_norm(R)
        else:
            q_in = m.dec_attn_norm(P + delta if site in ("qk", "both", "q") else P)
            k_in = m.dec_attn_norm(S + delta if site in ("qk", "both", "k") else S)
            v_in = m.dec_attn_norm(R + delta if site in ("vo", "both") else R)

        if address != "none":
            q_in = (q_in + gain * out["uq"]) * inv_norm
            k_in = (k_in + gain * out["uk"]) * inv_norm

        exp_q = m.dec_attn.q_proj(q_in) * sharp
        exp_k = m.dec_attn.k_proj(k_in)
        exp_v = m.dec_attn.v_proj(v_in)
        exp_read = _manual_causal_sdpa(exp_q, exp_k, exp_v, r_heads)
        exp_attn_delta = m.dec_attn.o_proj(exp_read)
        exp_attn = M + exp_attn_delta

        torch.testing.assert_close(out["q"], exp_q, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["k"], exp_k, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["v"], exp_v, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["read"], exp_read, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["attention"], exp_attn, rtol=1e-12, atol=1e-12)

        # Hand-check expert_input, route_input, delta, and final logits
        if site == "after":
            X_ref = m.dec_moe_norm(exp_attn)
            exp_in_ref = X_ref if use == "state" else m.dec_moe_norm(exp_attn_delta)
        else:
            X_ref = m.dec_moe_norm(M)
            if use == "state":
                exp_in_ref = X_ref
            elif use == "skip":
                exp_in_ref = m.dec_moe_norm(F_seq)
            else:
                exp_in_ref = m.dec_moe_norm(C)

        exp_route_in = m._route_input(X_ref, C)
        exp_delta = _manual_experts(exp_in_ref, out["weights"], m.expert_w1, m.expert_w2)
        exp_hout = (exp_attn + exp_delta) if site == "after" else (M + exp_delta + exp_attn_delta)
        exp_logits = m.lm_head(m.final_norm(exp_hout))

        torch.testing.assert_close(out["expert_input"], exp_in_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["route_input"], exp_route_in, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["delta"], exp_delta, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["logits"], exp_logits, rtol=1e-12, atol=1e-12)

    # Confirm use='read' differs from 'state', and 'skip'/'parent' differ from 'state'
    torch.manual_seed(227)
    m_st_a = Cross(vocab=19, dim=D, heads=H, span=12, site="after", source="cf", use="state").double()
    torch.manual_seed(227)
    m_rd_a = Cross(vocab=19, dim=D, heads=H, span=12, site="after", source="cf", use="read").double()
    o_st_a, o_rd_a = m_st_a(x, trace=True), m_rd_a(x, trace=True)
    # Same routing weights & scores, different expert_input & delta
    torch.testing.assert_close(o_rd_a["scores"], o_st_a["scores"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(o_rd_a["weights"], o_st_a["weights"], rtol=0.0, atol=0.0)
    assert not torch.allclose(o_rd_a["expert_input"], o_st_a["expert_input"])
    assert not torch.allclose(o_rd_a["delta"], o_st_a["delta"])

    torch.manual_seed(229)
    m_st_b = Cross(vocab=19, dim=D, heads=H, span=12, site="both", source="cf", use="state").double()
    torch.manual_seed(229)
    m_sk_b = Cross(vocab=19, dim=D, heads=H, span=12, site="both", source="cf", use="skip").double()
    torch.manual_seed(229)
    m_pa_b = Cross(vocab=19, dim=D, heads=H, span=12, site="both", source="cf", use="parent").double()
    o_st_b = m_st_b(x, trace=True)
    o_sk_b = m_sk_b(x, trace=True)
    o_pa_b = m_pa_b(x, trace=True)
    for o_alt in (o_sk_b, o_pa_b):
        torch.testing.assert_close(o_alt["scores"], o_st_b["scores"], rtol=0.0, atol=0.0)
        torch.testing.assert_close(o_alt["weights"], o_st_b["weights"], rtol=0.0, atol=0.0)
        assert not torch.allclose(o_alt["expert_input"], o_st_b["expert_input"])
        assert not torch.allclose(o_alt["delta"], o_st_b["delta"])


def test_overrides_route_coarse_isolation_and_gradcheck():
    torch.manual_seed(307)
    B, T, D = 2, 9, 16
    x = torch.randint(0, 19, (B, T), dtype=torch.int64)
    rc_alt = torch.randn(B, T, D, dtype=torch.float64) * 3.0 + 1.0

    # 1) site='after', use='read': route_coarse ONLY affects router -> weights -> delta -> logits
    torch.manual_seed(311)
    m_read = Cross(
        vocab=19, dim=D, heads=4, span=12, stride=4, experts=4, hidden=D,
        site="after", source="cf", use="read", route="product", read_heads=2, match_width=6,
    ).double()
    out0 = m_read(x, trace=True)
    # Identity overrides
    out_id = m_read(
        x,
        trace=True,
        override={
            "coarse": out0["coarse"],
            "weights": out0["weights"],
            "route_coarse": out0["coarse"],
        },
    )
    for k in out0:
        torch.testing.assert_close(out_id[k], out0[k], rtol=0.0, atol=0.0)

    out_rc = m_read(x, trace=True, override={"route_coarse": rc_alt})
    for unchanged in ("fine", "coarse", "merged", "q", "k", "v", "read", "attention", "expert_input"):
        torch.testing.assert_close(out_rc[unchanged], out0[unchanged], rtol=0.0, atol=0.0)
    assert not torch.allclose(out_rc["route_input"], out0["route_input"])
    assert not torch.allclose(out_rc["scores"], out0["scores"])
    assert not torch.allclose(out_rc["delta"], out0["delta"])
    assert not torch.allclose(out_rc["logits"], out0["logits"])

    # 2) site='skip', use='parent': route_coarse does NOT change expert_input=norm(C), Q/K/V, or M
    torch.manual_seed(313)
    m_par = Cross(
        vocab=19, dim=D, heads=4, span=12, stride=4, experts=4, hidden=D,
        site="skip", source="cf", use="parent", route="nested", read_heads=2, match_width=6,
    ).double()
    o_p0 = m_par(x, trace=True)
    o_prc = m_par(x, trace=True, override={"route_coarse": rc_alt})
    for unchanged in ("fine", "coarse", "merged", "q", "k", "v", "read", "attention", "expert_input"):
        torch.testing.assert_close(o_prc[unchanged], o_p0[unchanged], rtol=0.0, atol=0.0)
    assert not torch.allclose(o_prc["route_input"], o_p0["route_input"])
    assert not torch.allclose(o_prc["scores"], o_p0["scores"])
    assert not torch.allclose(o_prc["delta"], o_p0["delta"])

    # 3) site='both', use='parent': route_coarse leaves coarse/merged/expert_input unchanged,
    #    while changing weights -> delta -> Q/K/V -> logits
    torch.manual_seed(317)
    m_both = Cross(
        vocab=19, dim=D, heads=4, span=12, stride=4, experts=4, hidden=D,
        site="both", source="cf", use="parent", route="coarse", read_heads=2, match_width=6,
    ).double()
    o_b0 = m_both(x, trace=True)
    o_brc = m_both(x, trace=True, override={"route_coarse": rc_alt})
    for unchanged in ("fine", "coarse", "merged", "expert_input"):
        torch.testing.assert_close(o_brc[unchanged], o_b0[unchanged], rtol=0.0, atol=0.0)
    assert not torch.allclose(o_brc["route_input"], o_b0["route_input"])
    assert not torch.allclose(o_brc["q"], o_b0["q"])
    assert not torch.allclose(o_brc["k"], o_b0["k"])
    assert not torch.allclose(o_brc["v"], o_b0["v"])

    # 4) Double-precision gradcheck w.r.t. coarse & route_coarse across read / skip / parent
    x_s = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    for site, use, source in (
        ("after", "read", "cf"),
        ("both", "skip", "fc"),
        ("qk", "parent", "cf"),
    ):
        torch.manual_seed(331)
        m64 = Cross(
            vocab=11, dim=8, heads=2, span=6, stride=2, window=3, experts=3, hidden=8,
            site=site, rule="sphere", carrier="fine", route="product", lag=5, address="token",
            read_heads=2, match_width=4, source=source, use=use,
        ).double()
        c_var = torch.randn(1, 4, 8, dtype=torch.float64, requires_grad=True)
        rc_var = torch.randn(1, 4, 8, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda c_, rc_: (
                m64(x_s, override={"coarse": c_, "route_coarse": rc_})["logits"],
                m64(x_s, override={"coarse": c_, "route_coarse": rc_})["aux"],
            ),
            (c_var, rc_var),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )


def test_causality_bf16_groups_and_invalid_combinations():
    torch.manual_seed(401)
    B, T_full = 2, 11
    x = torch.randint(0, 21, (B, T_full), dtype=torch.int64)

    for source, site, use in (
        ("cf", "after", "read"),
        ("fc", "both", "skip"),
        ("cm", "qk", "parent"),
    ):
        torch.manual_seed(409)
        m = Cross(
            vocab=21, dim=16, heads=4, span=14, stride=4, window=3, experts=4, hidden=16,
            site=site, rule="sphere", carrier="fine", route="nested", feature="sparse",
            balance="bal", lag=12, address="token", read_heads=2, match_width=6,
            source=source, use=use,
        ).double()
        out_full = m(x, trace=True)

        for t1 in (1, 3, 4, 7, 8, 10):
            out_pre = m(x[:, :t1], trace=True)
            for k in ("logits", "q", "k", "v", "read", "delta", "expert_input", "route_input"):
                torch.testing.assert_close(
                    out_pre[k], out_full[k][:, :t1], rtol=1e-11, atol=1e-11
                )

            x_p = x.clone()
            x_p[:, t1:] = (x_p[:, t1:] + 5) % 21
            out_p = m(x_p, trace=True)
            for k in ("logits", "q", "k", "v", "read", "delta", "expert_input", "route_input"):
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

    # BF16 CPU autocast & groups() completeness
    torch.manual_seed(419)
    m_bf = Cross(
        vocab=19, dim=16, heads=4, span=12, stride=4, experts=4, hidden=16,
        site="after", rule="sphere", carrier="fine", route="product", feature="fixed",
        balance="bal", lag=8, address="fine", read_heads=2, match_width=6,
        source="cf", use="read",
    )
    g = m_bf.groups()
    assert set(g.keys()) == {"qk", "vo", "router", "experts", "rest"}
    seen = set()
    for plist in g.values():
        for p in plist:
            assert isinstance(p, nn.Parameter) and id(p) not in seen
            seen.add(id(p))
    assert seen == {id(p) for p in m_bf.parameters()}

    x_bf = torch.randint(0, 19, (2, 9), dtype=torch.int64)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = m_bf(x_bf, trace=True)
        loss = out_bf["logits"].float().square().mean() + 0.1 * out_bf["aux"]
    loss.backward()
    assert out_bf["aux"].dtype == torch.float32
    assert out_bf["scores"].dtype == torch.float32
    for name, p in m_bf.named_parameters():
        if name == "router_in.weight":
            assert not p.requires_grad and p.grad is None
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all()

    # Invalid source / use / (use, site) combinations & invalid overrides
    base_kw = dict(vocab=19, dim=16, heads=4, span=12, stride=4, experts=4, hidden=16)
    for bad_src in ("", "m", "mmm", "mx", "xm", "CF"):
        _assert_raises(ValueError, Cross, **base_kw, source=bad_src)
    _assert_raises(TypeError, Cross, **base_kw, source=12)
    _assert_raises(TypeError, Cross, **base_kw, source=None)

    _assert_raises(ValueError, Cross, **base_kw, use="bad")
    _assert_raises(TypeError, Cross, **base_kw, use=None)

    for pre_site in ("skip", "qk", "vo", "both", "q", "k"):
        _assert_raises(ValueError, Cross, **base_kw, site=pre_site, use="read")
    _assert_raises(ValueError, Cross, **base_kw, site="after", use="skip")
    _assert_raises(ValueError, Cross, **base_kw, site="after", use="parent")

    m_v = Cross(**base_kw, site="after", source="cf", use="read")
    xv = torch.randint(0, 19, (2, 5), dtype=torch.int64)
    _assert_raises(ValueError, m_v, xv, override={"unknown": torch.zeros(2, 5, 16)})
    _assert_raises(ValueError, m_v, xv, override={"route_coarse": torch.zeros(2, 4, 16)})
    _assert_raises(TypeError, m_v, xv, override={"route_coarse": torch.zeros(2, 5, 16, dtype=torch.int64)})
    _assert_raises(ValueError, m_v, xv, override={"route_coarse": torch.empty(2, 5, 16, device="meta")})


if __name__ == "__main__":
    test_default_mm_state_matches_ranked_forward_and_gradients()
    test_cf_fc_and_source_combinations_independent_formula()
    test_overrides_route_coarse_isolation_and_gradcheck()
    test_causality_bf16_groups_and_invalid_combinations()
    print("All cross tests passed.")
