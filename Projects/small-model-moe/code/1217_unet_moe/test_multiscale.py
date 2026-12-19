from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from cross import Cross
from multiscale import MultiScale


def test_degenerate_equivalence_with_cross_and_params():
    base_kw = dict(
        vocab=23, dim=16, heads=4, span=12, stride=4, window=4,
        experts=4, hidden=24, balance="bal", route="nested",
        read_heads=2, match_width=12, sharp=1.3,
    )
    x = torch.randint(0, 23, (2, 9), dtype=torch.int64)

    cases = [
        # (cross_kw, multiscale_kw)
        (
            dict(source="cf", carrier="fine", use="read"),
            dict(qsrc="cc", ksrc="ff", vsrc="ff", esrc="rr", parts=(2, 2, 2)),
        ),
        (
            dict(source="cf", carrier="lexical", use="state"),
            dict(qsrc="cm", ksrc="fl", vsrc="ml", esrc="xr", parts=(4, 0, 4)),
        ),
        (
            dict(source="mm", carrier="merged", use="state"),
            dict(qsrc="fm", ksrc="cm", vsrc="ml", esrc="rx", parts=(0, 4, 0)),
        ),
    ]

    for cross_kw, ms_kw in cases:
        torch.manual_seed(77)
        m_cross = Cross(
            **base_kw, site="after", address="none", match_init="free", **cross_kw
        ).double()
        torch.manual_seed(77)
        m_ms = MultiScale(**base_kw, **ms_kw).double()

        # Identical parameter set, state_dict, and groups()
        assert list(m_ms.state_dict().keys()) == list(m_cross.state_dict().keys())
        assert [n for n, _ in m_ms.named_parameters()] == [n for n, _ in m_cross.named_parameters()]
        assert [n for n, _ in m_ms.named_buffers()] == [n for n, _ in m_cross.named_buffers()]
        for k in m_cross.state_dict():
            assert torch.equal(m_ms.state_dict()[k], m_cross.state_dict()[k])
        g_c, g_m = m_cross.groups(), m_ms.groups()
        assert set(g_m.keys()) == {"qk", "vo", "router", "experts", "rest"}
        assert sum(p.numel() for p in m_ms.parameters()) == sum(p.numel() for p in m_cross.parameters())
        seen = set()
        for gname, plist in g_m.items():
            assert [p.shape for p in plist] == [p.shape for p in g_c[gname]]
            for p in plist:
                assert isinstance(p, nn.Parameter) and id(p) not in seen
                seen.add(id(p))
        assert seen == {id(p) for p in m_ms.parameters()}

        # Forward + trace + backward gradient equivalence
        for last in (False, True):
            m_cross.zero_grad(set_to_none=True)
            m_ms.zero_grad(set_to_none=True)
            oc = m_cross(x, last=last, trace=True)
            om = m_ms(x, last=last, trace=True)
            for key in (
                "logits", "aux", "loads", "fine", "coarse", "merged",
                "attention", "weights", "delta", "scores", "q", "k", "v", "read", "route_input",
            ):
                torch.testing.assert_close(om[key], oc[key], rtol=1e-12, atol=1e-12)

            (oc["logits"].square().mean() + 0.1 * oc["aux"]).backward()
            (om["logits"].square().mean() + 0.1 * om["aux"]).backward()
            for (nc, pc), (nm, pm) in zip(m_cross.named_parameters(), m_ms.named_parameters()):
                assert nc == nm
                torch.testing.assert_close(pm.grad, pc.grad, rtol=1e-11, atol=1e-11)


def test_manual_multiscale_heads_unequal_width_and_split_experts():
    torch.manual_seed(131)
    B, T, D = 2, 7, 16
    x = torch.randint(0, 19, (B, T), dtype=torch.int64)

    configs = [
        # Unequal QK/VO widths: d_qk=6 (6*2/4=3), d_vo=10 (10*2/4=5), hidden=20 (20*1/4=5)
        dict(
            read_heads=2, match_width=12, hidden=20, sharp=1.25,
            qsrc="cf", ksrc="ml", vsrc="lf", esrc="rc", parts=(2, 2, 1),
        ),
        # 4 read heads, equal widths: d_qk=4 (4*1/4=1), d_vo=4 (4*3/4=3), hidden=16 (16*3/4=12)
        dict(
            read_heads=4, match_width=16, hidden=16, sharp=0.8,
            qsrc="fm", ksrc="cl", vsrc="cm", esrc="xf", parts=(1, 3, 3),
        ),
    ]

    for cfg in configs:
        torch.manual_seed(137)
        m = MultiScale(
            vocab=19, dim=D, heads=4, span=12, stride=4, window=3,
            experts=4, balance="bal", route="product", **cfg,
        ).double()

        out_plain = m(x, trace=False)
        out = m(x, trace=True)
        assert set(out_plain.keys()) == {"logits", "aux", "loads"}
        expected_trace_keys = {
            "logits", "aux", "loads", "fine", "coarse", "merged", "attention",
            "weights", "delta", "scores", "q", "k", "v", "read", "route_input",
            "expert_left", "expert_right",
        }
        assert set(out.keys()) == expected_trace_keys
        for k in ("logits", "aux", "loads"):
            torch.testing.assert_close(out[k], out_plain[k], rtol=0.0, atol=0.0)

        # Manual per-head QKV, additive-score single-softmax causal attention, and split W1 MoE
        h0 = m.tok_emb(x) + m.pos_emb[:T].unsqueeze(0)
        F_seq = out["fine"]
        C = out["coarse"]
        M = out["merged"]
        raw_qkv = {"c": C, "f": F_seq, "m": M, "l": h0}

        H_r = m.read_heads
        d_qk = m.match_head_dim
        d_vo = m.value_head_dim
        s_qk = (d_qk * cfg["parts"][0]) // 4
        s_v = (d_vo * cfg["parts"][1]) // 4
        s_e = (cfg["hidden"] * cfg["parts"][2]) // 4

        wq = m.dec_attn.q_proj.weight.view(H_r, d_qk, D)
        wk = m.dec_attn.k_proj.weight.view(H_r, d_qk, D)
        wv = m.dec_attn.v_proj.weight.view(H_r, d_vo, D)

        q0_in = m.dec_attn_norm(raw_qkv[cfg["qsrc"][0]])
        q1_in = m.dec_attn_norm(raw_qkv[cfg["qsrc"][1]])
        k0_in = m.dec_attn_norm(raw_qkv[cfg["ksrc"][0]])
        k1_in = m.dec_attn_norm(raw_qkv[cfg["ksrc"][1]])
        v0_in = m.dec_attn_norm(raw_qkv[cfg["vsrc"][0]])
        v1_in = m.dec_attn_norm(raw_qkv[cfg["vsrc"][1]])

        q_heads = []
        k_heads = []
        v_heads = []
        read_heads = []
        causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scale = 1.0 / math.sqrt(d_qk)

        for h in range(H_r):
            qh0 = (q0_in @ wq[h, :s_qk].t()) * cfg["sharp"]
            qh1 = (q1_in @ wq[h, s_qk:].t()) * cfg["sharp"]
            kh0 = k0_in @ wk[h, :s_qk].t()
            kh1 = k1_in @ wk[h, s_qk:].t()
            vh0 = v0_in @ wv[h, :s_v].t()
            vh1 = v1_in @ wv[h, s_v:].t()

            qh = torch.cat((qh0, qh1), dim=-1)
            kh = torch.cat((kh0, kh1), dim=-1)
            vh = torch.cat((vh0, vh1), dim=-1)
            q_heads.append(qh)
            k_heads.append(kh)
            v_heads.append(vh)

            # Two resolution scores added BEFORE a single causal softmax
            scores_h = (torch.bmm(qh0, kh0.transpose(1, 2)) + torch.bmm(qh1, kh1.transpose(1, 2))) * scale
            scores_h = scores_h.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
            attn_p = F.softmax(scores_h, dim=-1)
            read_heads.append(torch.bmm(attn_p, vh))

        q_ref = torch.stack(q_heads, dim=2).reshape(B, T, m.match_width)
        k_ref = torch.stack(k_heads, dim=2).reshape(B, T, m.match_width)
        v_ref = torch.stack(v_heads, dim=2).reshape(B, T, m.value_width)
        read_ref = torch.stack(read_heads, dim=2).reshape(B, T, m.value_width)
        attn_delta_ref = read_ref @ m.dec_attn.o_proj.weight.t()
        h_attn_ref = M + attn_delta_ref

        torch.testing.assert_close(out["q"], q_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["k"], k_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["v"], v_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["read"], read_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["attention"], h_attn_ref, rtol=1e-12, atol=1e-12)

        # Split-input expert W1 reference
        X_ref = m.dec_moe_norm(h_attn_ref)
        raw_e = {"r": attn_delta_ref, "x": h_attn_ref, "c": C, "f": F_seq}
        e_left_ref = X_ref if cfg["esrc"][0] == "x" else m.dec_moe_norm(raw_e[cfg["esrc"][0]])
        e_right_ref = X_ref if cfg["esrc"][1] == "x" else m.dec_moe_norm(raw_e[cfg["esrc"][1]])
        torch.testing.assert_close(out["expert_left"], e_left_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["expert_right"], e_right_ref, rtol=1e-12, atol=1e-12)

        delta_ref = torch.zeros(B, T, D, dtype=torch.float64)
        for e in range(m.experts):
            hl = e_left_ref @ m.expert_w1[e, :, :s_e]
            hr = e_right_ref @ m.expert_w1[e, :, s_e:]
            he = F.gelu(torch.cat((hl, hr), dim=-1))
            ye = he @ m.expert_w2[e]
            delta_ref = delta_ref + out["weights"][..., e : e + 1] * ye

        torch.testing.assert_close(out["delta"], delta_ref, rtol=1e-12, atol=1e-12)
        logits_ref = m.lm_head(m.final_norm(h_attn_ref + delta_ref))
        torch.testing.assert_close(out["logits"], logits_ref, rtol=1e-12, atol=1e-12)

    # CPU BF16 autocast forward & backward
    torch.manual_seed(149)
    m_bf = MultiScale(
        vocab=19, dim=16, heads=4, span=12, stride=4, experts=4, hidden=24,
        read_heads=2, match_width=12, qsrc="cf", ksrc="mf", vsrc="lf", esrc="rc", parts=(2, 2, 2),
    )
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = m_bf(x, trace=True)
        loss = out_bf["logits"].float().square().mean() + 0.1 * out_bf["aux"]
    loss.backward()
    for p in m_bf.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_causality_prefix_invariance_and_backward():
    torch.manual_seed(211)
    B, T_full, D = 2, 11, 16
    x = torch.randint(0, 21, (B, T_full), dtype=torch.int64)
    m = MultiScale(
        vocab=21, dim=D, heads=4, span=14, stride=4, window=3, experts=4, hidden=24,
        balance="bal", route="nested", read_heads=2, match_width=12,
        qsrc="cf", ksrc="mf", vsrc="cl", esrc="rc", parts=(2, 2, 2),
    ).double()

    out_full = m(x, trace=True)
    keys = ("logits", "q", "k", "v", "read", "delta", "expert_left", "expert_right")
    for t1 in (1, 3, 4, 7, 8, 10):
        out_pre = m(x[:, :t1], trace=True)
        for k in keys:
            torch.testing.assert_close(out_pre[k], out_full[k][:, :t1], rtol=1e-11, atol=1e-11)

        x_p = x.clone()
        x_p[:, t1:] = (x_p[:, t1:] + 7) % 21
        out_p = m(x_p, trace=True)
        for k in keys:
            torch.testing.assert_close(out_p[k][:, :t1], out_full[k][:, :t1], rtol=1e-11, atol=1e-11)

    # Backward causality: loss on prefix [:4] has zero gradient on suffix-only tokens
    x_disj = torch.tensor([[0, 1, 2, 3, 10, 11, 12, 13, 14, 15, 16]], dtype=torch.int64)
    m.zero_grad(set_to_none=True)
    m(x_disj)["logits"][:, :4].square().sum().backward()
    assert torch.equal(
        m.tok_emb.weight.grad[10:17],
        torch.zeros_like(m.tok_emb.weight.grad[10:17]),
    )


def test_overrides_including_query_coarse_isolation():
    torch.manual_seed(307)
    B, T, D = 2, 9, 16
    x = torch.randint(0, 19, (B, T), dtype=torch.int64)
    # Put 'c' in qsrc[0], ksrc, vsrc, esrc, and route='nested' so query_coarse isolation is strictly tested
    m = MultiScale(
        vocab=19, dim=D, heads=4, span=12, stride=4, experts=4, hidden=24,
        route="nested", read_heads=2, match_width=12,
        qsrc="cf", ksrc="cc", vsrc="cc", esrc="cc", parts=(2, 2, 2),
    ).double()

    out0 = m(x, trace=True)

    # Identity override reproduces every key bitwise
    out_id = m(
        x,
        trace=True,
        override={
            "coarse": out0["coarse"],
            "weights": out0["weights"],
            "route_coarse": out0["coarse"],
            "query_coarse": out0["coarse"],
        },
    )
    for k in out0:
        torch.testing.assert_close(out_id[k], out0[k], rtol=0.0, atol=0.0)

    # query_coarse ONLY replaces 'c' inside qsrc (front half of each Q head); K, V, C, M, expert inputs stay identical
    qc_alt = torch.randn(B, T, D, dtype=torch.float64) * 2.5 - 0.7
    out_qc = m(x, trace=True, override={"query_coarse": qc_alt})

    for unchanged in ("fine", "coarse", "merged", "k", "v", "expert_left", "expert_right"):
        torch.testing.assert_close(out_qc[unchanged], out0[unchanged], rtol=0.0, atol=0.0)

    q0_h = out0["q"].view(B, T, m.read_heads, m.match_head_dim)
    qqc_h = out_qc["q"].view(B, T, m.read_heads, m.match_head_dim)
    # Back half of each Q head (from 'f') is untouched; front half (from 'c') changes
    torch.testing.assert_close(qqc_h[..., m.qk_split :], q0_h[..., m.qk_split :], rtol=0.0, atol=0.0)
    assert not torch.allclose(qqc_h[..., : m.qk_split], q0_h[..., : m.qk_split])
    assert not torch.allclose(out_qc["read"], out0["read"])
    assert not torch.allclose(out_qc["logits"], out0["logits"])

    # When qsrc has no 'c', query_coarse leaves everything identical
    m_noc = MultiScale(
        vocab=19, dim=D, heads=4, span=12, stride=4, experts=4, hidden=24,
        qsrc="fm", ksrc="cf", vsrc="cl", esrc="cr", parts=(2, 2, 2),
    ).double()
    o_noc0 = m_noc(x, trace=True)
    o_noc1 = m_noc(x, trace=True, override={"query_coarse": qc_alt})
    for k in o_noc0:
        torch.testing.assert_close(o_noc1[k], o_noc0[k], rtol=0.0, atol=0.0)

    # route_coarse only changes router/weights/delta/logits, not QKV/attention/expert inputs
    rc_alt = torch.randn(B, T, D, dtype=torch.float64) * 3.0
    out_rc = m(x, trace=True, override={"route_coarse": rc_alt})
    for unchanged in ("fine", "coarse", "merged", "q", "k", "v", "read", "attention", "expert_left", "expert_right"):
        torch.testing.assert_close(out_rc[unchanged], out0[unchanged], rtol=0.0, atol=0.0)
    assert not torch.allclose(out_rc["route_input"], out0["route_input"])
    assert not torch.allclose(out_rc["logits"], out0["logits"])

    # weights override preserves scores/loads/aux and changes delta/logits
    w_ov = torch.tensor([0.6, 0.4, 0.0, 0.0], dtype=torch.float64).view(1, 1, 4).expand(B, T, 4).clone()
    out_w = m(x, trace=True, override={"weights": w_ov})
    for unchanged in ("scores", "loads", "aux", "attention", "expert_left", "expert_right"):
        torch.testing.assert_close(out_w[unchanged], out0[unchanged], rtol=0.0, atol=0.0)
    assert not torch.allclose(out_w["delta"], out0["delta"])

    # coarse override changes coarse/merged/q/k/v/logits
    out_c = m(x, trace=True, override={"coarse": torch.zeros_like(out0["coarse"])})
    assert not torch.allclose(out_c["logits"][:, 3:], out0["logits"][:, 3:])


def test_invalid_arguments():
    base_kw = dict(vocab=19, dim=16, heads=4, span=12, stride=4, experts=4, hidden=24)

    # Forbidden parent kwargs
    for bad_kw in (
        {"site": "after"},
        {"site": "both"},
        {"address": "none"},
        {"address": "token"},
        {"match_init": "free"},
        {"match_init": "copy"},
        {"source": "mm"},
        {"carrier": "fine"},
        {"use": "read"},
    ):
        with pytest.raises(TypeError):
            MultiScale(**base_kw, **bad_kw)

    # Invalid src strings
    for bad_kw in (
        {"qsrc": "rx"},
        {"ksrc": "c"},
        {"vsrc": "cff"},
        {"esrc": "ml"},
        {"esrc": "rrx"},
    ):
        with pytest.raises(ValueError):
            MultiScale(**base_kw, **bad_kw)
    with pytest.raises(TypeError):
        MultiScale(**base_kw, qsrc=12)

    # Invalid parts
    with pytest.raises(ValueError):
        MultiScale(**base_kw, parts=(2, 2))
    with pytest.raises(ValueError):
        MultiScale(**base_kw, parts=(2, 2, 5))
    with pytest.raises(ValueError):
        MultiScale(**base_kw, parts=(-1, 2, 2))
    with pytest.raises(TypeError):
        MultiScale(**base_kw, parts=(True, 2, 2))
    # Divisibility checks: dim=16, read_heads=2, match_width=12 -> d_qk=6, d_vo=10; 6*1 % 4 != 0
    with pytest.raises(ValueError):
        MultiScale(**base_kw, read_heads=2, match_width=12, parts=(1, 2, 2))
    # d_vo=10; 10*3 % 4 != 0
    with pytest.raises(ValueError):
        MultiScale(**base_kw, read_heads=2, match_width=12, parts=(2, 3, 2))
    # hidden=18; 18*1 % 4 != 0
    with pytest.raises(ValueError):
        MultiScale(vocab=19, dim=16, heads=4, span=12, experts=4, hidden=18, parts=(2, 2, 1))

    # Invalid forward overrides
    m = MultiScale(**base_kw)
    x = torch.randint(0, 19, (2, 5), dtype=torch.int64)
    with pytest.raises(ValueError):
        m(x, override={"bad_key": torch.zeros(2, 5, 16)})
    with pytest.raises(ValueError):
        m(x, override={"query_coarse": torch.zeros(2, 5, 8)})
    with pytest.raises(TypeError):
        m(x, override={"query_coarse": torch.zeros(2, 5, 16, dtype=torch.int64)})


if __name__ == "__main__":
    test_degenerate_equivalence_with_cross_and_params()
    test_manual_multiscale_heads_unequal_width_and_split_experts()
    test_causality_prefix_invariance_and_backward()
    test_overrides_including_query_coarse_isolation()
    test_invalid_arguments()
    print("All multiscale tests passed.")
