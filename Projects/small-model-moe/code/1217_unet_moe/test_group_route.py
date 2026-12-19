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

from group_route import GroupRoute
from multiscale import MultiScale


def _rms_no_param(t: torch.Tensor) -> torch.Tensor:
    return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def test_shared_equivalence_with_multiscale_and_gradients():
    base_kw = dict(
        vocab=23, dim=16, heads=4, span=12, stride=4, window=4,
        experts=4, hidden=24, balance="bal", route="flat", feature="plain",
        read_heads=2, match_width=12, qsrc="cf", ksrc="ff", vsrc="ll", parts=(2, 2, 2),
    )
    x = torch.randint(0, 23, (2, 9), dtype=torch.int64)

    for esrc in ("rr", "xx"):
        torch.manual_seed(41)
        m_ms = MultiScale(**base_kw, esrc=esrc).double()
        torch.manual_seed(41)
        m_gr = GroupRoute(**base_kw, esrc=esrc, pieces=4, prior="shared", detail="product", gain_local=1.5).double()

        # Identical parameters, buffers, state_dict, and groups()
        assert list(m_gr.state_dict().keys()) == list(m_ms.state_dict().keys())
        assert [n for n, _ in m_gr.named_parameters()] == [n for n, _ in m_ms.named_parameters()]
        assert [n for n, _ in m_gr.named_buffers()] == [n for n, _ in m_ms.named_buffers()]
        assert sum(p.numel() for p in m_gr.parameters()) == sum(p.numel() for p in m_ms.parameters())
        for k in m_ms.state_dict():
            assert torch.equal(m_gr.state_dict()[k], m_ms.state_dict()[k])

        g_ms, g_gr = m_ms.groups(), m_gr.groups()
        assert set(g_gr.keys()) == {"qk", "vo", "router", "experts", "rest"}
        seen = set()
        for gname, plist in g_gr.items():
            assert [p.shape for p in plist] == [p.shape for p in g_ms[gname]]
            for p in plist:
                assert isinstance(p, nn.Parameter) and id(p) not in seen
                seen.add(id(p))
        assert seen == {id(p) for p in m_gr.parameters()}

        # Apply non-zero balance bias to both to confirm bal selection equivalence
        bias = torch.tensor([0.12, -0.08, 0.05, -0.09], dtype=torch.float64)
        with torch.no_grad():
            m_ms.balance_bias.copy_(bias)
            m_gr.balance_bias.copy_(bias)

        o_ms = m_ms(x, trace=True)
        o_gr = m_gr(x, trace=True)

        assert o_gr["scores"].shape == (2, 9, 4, 4)
        assert o_gr["weights"].shape == (2, 9, 4, 4)
        assert o_gr["loads"].shape == (4,)

        for k in ("logits", "aux", "loads", "delta"):
            torch.testing.assert_close(o_gr[k], o_ms[k], rtol=1e-12, atol=1e-12)
        for g in range(4):
            torch.testing.assert_close(o_gr["scores"][:, :, g, :], o_ms["scores"], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(o_gr["weights"][:, :, g, :], o_ms["weights"], rtol=1e-12, atol=1e-12)

        (o_ms["logits"].square().mean() + 0.1 * o_ms["aux"]).backward()
        (o_gr["logits"].square().mean() + 0.1 * o_gr["aux"]).backward()
        for (nm, pm), (ng, pg) in zip(m_ms.named_parameters(), m_gr.named_parameters()):
            assert nm == ng
            torch.testing.assert_close(pg.grad, pm.grad, rtol=1e-11, atol=1e-11)

        # update_balance matches parent identically
        m_ms.update_balance(o_ms["loads"])
        m_gr.update_balance(o_gr["loads"])
        torch.testing.assert_close(m_gr.balance_bias, m_ms.balance_bias, rtol=0.0, atol=0.0)


def test_manual_group_subexperts_scores_weights_aux_loads_and_override():
    torch.manual_seed(107)
    B, T, D, G, E, H = 2, 7, 16, 4, 4, 24
    x = torch.randint(0, 19, (B, T), dtype=torch.int64)

    configs = [
        ("coarse", "state", 1.0, "rr", "bal"),
        ("state", "read", 0.6, "rr", "raw"),
        ("read", "coarse", 0.0, "xx", "aux"),
        ("coarse", "product", 1.4, "rr", "bal"),
        ("independent", "product", 1.0, "rr", "bal"),
        ("independent", "read", 1.0, "xx", "raw"),
    ]

    for prior, detail, gain_local, esrc, balance in configs:
        torch.manual_seed(113)
        m = GroupRoute(
            vocab=19, dim=D, heads=4, span=12, stride=4, window=3,
            experts=E, hidden=H, balance=balance, route="flat", feature="plain",
            read_heads=2, match_width=12, qsrc="cf", ksrc="ff", vsrc="ll",
            esrc=esrc, parts=(2, 2, 2),
            pieces=G, prior=prior, detail=detail, gain_local=gain_local,
        ).double()
        if balance == "bal":
            with torch.no_grad():
                m.balance_bias.copy_(torch.tensor([0.25, -0.15, 0.10, -0.20], dtype=torch.float64))

        out = m(x, trace=True)
        X = m.dec_moe_norm(out["attention"])
        C = out["coarse"]
        R = out["expert_left"]
        A = _rms_no_param(C)
        W = m.router_out.weight  # [E, D]

        d_map = {"state": X, "read": R, "coarse": A, "product": X * torch.tanh(A)}
        p_map = {"coarse": A, "state": X, "read": R}
        d_vec = d_map[detail]

        # Manual per-group raw scores
        scores_ref = torch.empty(B, T, G, E, dtype=torch.float64)
        if prior == "independent":
            d_g = D // G
            for g in range(G):
                scores_ref[:, :, g, :] = (
                    d_vec[:, :, g * d_g : (g + 1) * d_g] @ W[:, g * d_g : (g + 1) * d_g].t()
                ) * math.sqrt(G)
        else:
            half = D // 2
            d_sub = half // G
            p_vec = p_map[prior]
            prior_l = p_vec[:, :, :half] @ W[:, :half].t()  # [B, T, E]
            scale_l = math.sqrt(G) * gain_local
            scale_t = math.sqrt(2.0 / (1.0 + gain_local * gain_local))
            for g in range(G):
                s0 = half + g * d_sub
                s1 = s0 + d_sub
                loc_g = d_vec[:, :, s0:s1] @ W[:, s0:s1].t()
                scores_ref[:, :, g, :] = (prior_l + loc_g * scale_l) * scale_t

        torch.testing.assert_close(out["scores"], scores_ref, rtol=1e-12, atol=1e-12)

        # Manual per-group top-k selection, raw-score softmax weights, load, aux, and per-group sub-expert FFN
        k = m.topk
        sel_logits = scores_ref + m.balance_bias if balance == "bal" else scores_ref
        weights_ref = torch.zeros_like(scores_ref)
        load_group_ref = torch.zeros(G, E, dtype=torch.float64)
        aux_groups = []
        hg = H // G
        delta_ref = torch.zeros(B, T, D, dtype=torch.float64)

        for g in range(G):
            idx_g = torch.topk(sel_logits[:, :, g, :], k=k, dim=-1, largest=True, sorted=False).indices
            z_g = torch.gather(scores_ref[:, :, g, :], dim=-1, index=idx_g)
            w_g = torch.zeros(B, T, E, dtype=torch.float64).scatter(-1, idx_g, F.softmax(z_g, dim=-1))
            weights_ref[:, :, g, :] = w_g

            sel_g = torch.zeros(B, T, E, dtype=torch.float64).scatter(-1, idx_g, 1.0)
            load_g = sel_g.sum(dim=(0, 1)) / float(B * T * k)
            load_group_ref[g] = load_g
            p_g = F.softmax(scores_ref[:, :, g, :], dim=-1).mean(dim=(0, 1))
            aux_groups.append(float(E) * (load_g * p_g).sum())

            # Explicitly compute each sub-expert's full output for group g, then weight and sum
            for e in range(E):
                w1_eg = m.expert_w1[e, :, g * hg : (g + 1) * hg]
                w2_eg = m.expert_w2[e, g * hg : (g + 1) * hg, :]
                sub_out = F.gelu(R @ w1_eg) @ w2_eg
                delta_ref = delta_ref + w_g[..., e : e + 1] * sub_out

        loads_ref = load_group_ref.mean(dim=0)
        aux_ref = torch.stack(aux_groups).mean()

        torch.testing.assert_close(out["weights"], weights_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["loads"], loads_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["aux"], aux_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["delta"], delta_ref, rtol=1e-12, atol=1e-12)
        logits_ref = m.lm_head(m.final_norm(out["attention"] + delta_ref))
        torch.testing.assert_close(out["logits"], logits_ref, rtol=1e-12, atol=1e-12)

    # Override weights ([B, T, E] broadcast to all groups) and route_coarse
    torch.manual_seed(127)
    m_ov = GroupRoute(
        vocab=19, dim=D, heads=4, span=12, stride=4, experts=E, hidden=H,
        balance="bal", route="flat", feature="plain", read_heads=2, match_width=12,
        qsrc="cf", ksrc="ff", vsrc="ll", esrc="rr", parts=(2, 2, 2),
        pieces=G, prior="coarse", detail="product", gain_local=0.8,
    ).double()
    o0 = m_ov(x, trace=True)
    w_ov = torch.tensor([0.7, 0.3, 0.0, 0.0], dtype=torch.float64).view(1, 1, E).expand(B, T, E).clone()
    ow = m_ov(x, trace=True, override={"weights": w_ov})
    for g in range(G):
        torch.testing.assert_close(ow["weights"][:, :, g, :], w_ov, rtol=0.0, atol=0.0)
    for keep in ("scores", "loads", "aux", "attention"):
        torch.testing.assert_close(ow[keep], o0[keep], rtol=0.0, atol=0.0)
    assert not torch.allclose(ow["delta"], o0["delta"])

    rc_alt = torch.randn(B, T, D, dtype=torch.float64) * 3.0
    orc = m_ov(x, trace=True, override={"route_coarse": rc_alt})
    for keep in ("fine", "coarse", "merged", "q", "k", "v", "read", "attention", "expert_left", "expert_right"):
        torch.testing.assert_close(orc[keep], o0[keep], rtol=0.0, atol=0.0)
    assert not torch.allclose(orc["scores"], o0["scores"])
    assert not torch.allclose(orc["logits"], o0["logits"])

    # CPU BF16 autocast: router stays FP32, all parameter grads finite
    m_bf = GroupRoute(
        vocab=19, dim=D, heads=4, span=12, stride=4, experts=E, hidden=H,
        balance="bal", read_heads=2, match_width=12, pieces=G, prior="coarse", detail="product",
    )
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        o_bf = m_bf(x, trace=True)
        loss = o_bf["logits"].float().square().mean() + 0.1 * o_bf["aux"]
    loss.backward()
    assert o_bf["scores"].dtype == torch.float32
    assert o_bf["weights"].dtype == torch.float32
    assert o_bf["aux"].dtype == torch.float32
    for p in m_bf.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_causality_and_balance_update():
    torch.manual_seed(223)
    B, T_full, D = 2, 11, 16
    x = torch.randint(0, 21, (B, T_full), dtype=torch.int64)
    m = GroupRoute(
        vocab=21, dim=D, heads=4, span=14, stride=4, window=3, experts=4, hidden=24,
        balance="bal", read_heads=2, match_width=12,
        qsrc="cf", ksrc="ff", vsrc="ll", esrc="rr", parts=(2, 2, 2),
        pieces=4, prior="coarse", detail="product", gain_local=1.0,
    ).double()

    bias_before = m.balance_bias.clone()
    out_full = m(x, trace=True)
    # forward does not mutate balance_bias
    assert torch.equal(m.balance_bias, bias_before)

    for t1 in (1, 3, 4, 7, 8, 10):
        out_pre = m(x[:, :t1], trace=True)
        for k in ("logits", "delta", "scores", "weights"):
            torch.testing.assert_close(out_pre[k], out_full[k][:, :t1], rtol=1e-11, atol=1e-11)

        x_p = x.clone()
        x_p[:, t1:] = (x_p[:, t1:] + 5) % 21
        out_p = m(x_p, trace=True)
        for k in ("logits", "delta", "scores", "weights"):
            torch.testing.assert_close(out_p[k][:, :t1], out_full[k][:, :t1], rtol=1e-11, atol=1e-11)

    # Backward causality
    x_disj = torch.tensor([[0, 1, 2, 3, 10, 11, 12, 13, 14, 15, 16]], dtype=torch.int64)
    m.zero_grad(set_to_none=True)
    m(x_disj)["logits"][:, :4].square().sum().backward()
    assert torch.equal(
        m.tok_emb.weight.grad[10:17],
        torch.zeros_like(m.tok_emb.weight.grad[10:17]),
    )

    # Balance update rule on bal vs no-op on raw
    loads = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)
    m.update_balance(loads)
    step = 0.001 * torch.sign(0.25 - loads)
    expected_bias = step - step.mean()
    torch.testing.assert_close(m.balance_bias, expected_bias, rtol=1e-12, atol=1e-12)

    m_raw = GroupRoute(
        vocab=21, dim=D, heads=4, span=14, stride=4, experts=4, hidden=24,
        balance="raw", pieces=4,
    )
    assert not hasattr(m_raw, "balance_bias")
    m_raw.update_balance(loads.float())


def test_invalid_arguments():
    base_kw = dict(vocab=19, dim=16, heads=4, span=12, stride=4, experts=4, hidden=24)

    with pytest.raises(ValueError):
        GroupRoute(**base_kw, pieces=0)
    with pytest.raises(ValueError):
        GroupRoute(**base_kw, pieces=True)
    with pytest.raises(ValueError):
        GroupRoute(**base_kw, prior="bad")
    with pytest.raises(ValueError):
        GroupRoute(**base_kw, detail="bad")
    with pytest.raises(TypeError):
        GroupRoute(**base_kw, gain_local=True)
    with pytest.raises(ValueError):
        GroupRoute(**base_kw, gain_local=-0.1)
    with pytest.raises(ValueError):
        GroupRoute(**base_kw, gain_local=float("nan"))
    with pytest.raises(ValueError):
        GroupRoute(**base_kw, gain_local=float("inf"))

    # Restricted parent configs
    with pytest.raises(ValueError):
        GroupRoute(**base_kw, esrc="rx")
    with pytest.raises(ValueError):
        GroupRoute(**base_kw, esrc="cc")
    with pytest.raises(ValueError):
        GroupRoute(**base_kw, parts=(2, 2, 4))
    with pytest.raises(ValueError):
        GroupRoute(**base_kw, feature="wide")
    with pytest.raises(ValueError):
        GroupRoute(**base_kw, route="nested")
    with pytest.raises(ValueError):
        GroupRoute(**base_kw, rule="sphere")

    # Divisibility checks: H % G == 0 and D % (2*G) == 0
    with pytest.raises(ValueError):
        GroupRoute(vocab=19, dim=16, heads=4, span=12, experts=4, hidden=20, pieces=8)  # 20%8!=0
    with pytest.raises(ValueError):
        GroupRoute(vocab=19, dim=16, heads=4, span=12, experts=4, hidden=24, pieces=3)  # 16%(2*3)!=0


if __name__ == "__main__":
    test_shared_equivalence_with_multiscale_and_gradients()
    test_manual_group_subexperts_scores_weights_aux_loads_and_override()
    test_causality_and_balance_update()
    test_invalid_arguments()
    print("All group_route tests passed.")
