from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from inside import Inside
from pyramid import Pyramid

_ALL_SITES = ("after", "skip", "qk", "vo", "both", "q", "k")
_ALL_RULES = ("soft", "sphere", "linear", "uniform")
_ALL_CARRIERS = ("merged", "fine", "lexical")


def _assert_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} to be raised, but nothing was raised")


def test_identical_state_dict_groups_and_invalid_init():
    base_kw = dict(vocab=21, dim=16, heads=4, span=12, stride=4, window=4, experts=4, hidden=16)

    for cfg in (
        dict(trunk="unet", feature="plain", balance="raw", route="flat"),
        dict(trunk="unet", feature="sparse", balance="bal", route="product", depth=2),
        dict(trunk="unet", feature="fixed", balance="aux", route="nested"),
        dict(trunk="stack", feature="wide", balance="bal", route="self"),
    ):
        torch.manual_seed(101)
        p_model = Pyramid(**base_kw, **cfg)
        p_sd = p_model.state_dict()
        p_groups = p_model.groups()

        for site, rule, carrier in (
            ("after", "soft", "merged"),
            ("both", "sphere", "fine"),
            ("vo", "linear", "lexical"),
            ("q", "uniform", "merged"),
        ):
            torch.manual_seed(101)
            i_model = Inside(**base_kw, **cfg, site=site, rule=rule, carrier=carrier)
            i_sd = i_model.state_dict()
            assert list(i_sd.keys()) == list(p_sd.keys())
            for k in p_sd:
                assert torch.equal(i_sd[k], p_sd[k])

            i_groups = i_model.groups()
            assert set(i_groups.keys()) == set(p_groups.keys())
            for gname in p_groups:
                assert [p.shape for p in i_groups[gname]] == [
                    p.shape for p in p_groups[gname]
                ]

    # Non-base qk / vo explicitly rejected (keyword and positional)
    _assert_raises(ValueError, Inside, **base_kw, qk="coarse")
    _assert_raises(ValueError, Inside, **base_kw, vo="fine")
    _assert_raises(ValueError, Inside, **base_kw, qk="local", vo="local")
    _assert_raises(
        ValueError,
        Inside,
        21, 16, 4, 12, 4, 4, 4, 16, "raw", "flat", "coarse", "base",
    )
    _assert_raises(
        ValueError,
        Inside,
        21, 16, 4, 12, 4, 4, 4, 16, "raw", "flat", "base", "fine",
    )

    # Invalid site, rule, carrier
    _assert_raises(ValueError, Inside, **base_kw, site="unknown")
    _assert_raises(TypeError, Inside, **base_kw, site=123)
    _assert_raises(ValueError, Inside, **base_kw, rule="unknown")
    _assert_raises(TypeError, Inside, **base_kw, rule=None)
    _assert_raises(ValueError, Inside, **base_kw, carrier="unknown")
    _assert_raises(TypeError, Inside, **base_kw, carrier=True)


def test_after_matches_parent_forward_and_gradients():
    x = torch.randint(0, 23, (2, 10), dtype=torch.int64)
    configs = [
        dict(trunk="unet", feature="wide", balance="aux", route="nested", topk=2),
        dict(trunk="unet", feature="sparse", balance="bal", route="product", topk=2),
        dict(trunk="unet", feature="fixed", balance="raw", route="coarse", topk=2),
        dict(trunk="stack", feature="plain", balance="bal", route="self", topk=1),
    ]

    for idx, cfg in enumerate(configs):
        seed = 200 + idx
        kw = dict(vocab=23, dim=24, heads=4, span=14, stride=4, window=4, experts=4, hidden=24, **cfg)
        torch.manual_seed(seed)
        p_m = Pyramid(**kw).double()
        torch.manual_seed(seed)
        i_m = Inside(**kw, site="after", rule="soft", carrier="merged").double()

        # Exercise balance_bias update in sync when balance='bal'
        if cfg["balance"] == "bal":
            step_loads = torch.tensor([0.55, 0.25, 0.15, 0.05], dtype=torch.float64)
            p_m.update_balance(step_loads)
            i_m.update_balance(step_loads)

        p_out = p_m(x, trace=True)
        i_out = i_m(x, trace=True)
        for key in ("logits", "aux", "loads", "fine", "coarse", "merged", "attention", "weights"):
            torch.testing.assert_close(i_out[key], p_out[key], rtol=1e-12, atol=1e-12)

        # last=True matches too
        torch.testing.assert_close(
            i_m(x, last=True)["logits"], p_m(x, last=True)["logits"], rtol=1e-12, atol=1e-12
        )

        # Gradients match on every trainable parameter
        (p_out["logits"].square().mean() + 0.1 * p_out["aux"]).backward()
        (i_out["logits"].square().mean() + 0.1 * i_out["aux"]).backward()

        for (pname, pp), (iname, ip) in zip(p_m.named_parameters(), i_m.named_parameters()):
            assert pname == iname
            assert pp.requires_grad == ip.requires_grad
            if not pp.requires_grad:
                assert pp.grad is None and ip.grad is None
            else:
                assert pp.grad is not None and ip.grad is not None
                torch.testing.assert_close(ip.grad, pp.grad, rtol=1e-11, atol=1e-11)


def test_algebraic_sites_carriers_and_trace_invariance():
    torch.manual_seed(301)
    B, T, D, H = 2, 9, 16, 4
    d_h = D // H
    x = torch.randint(0, 19, (B, T), dtype=torch.int64)

    for carrier in _ALL_CARRIERS:
        for site in _ALL_SITES:
            torch.manual_seed(307)
            m = Inside(
                vocab=19,
                dim=D,
                heads=H,
                span=12,
                stride=4,
                window=4,
                experts=4,
                hidden=16,
                route="nested",
                site=site,
                rule="sphere",
                carrier=carrier,
            ).double()

            out_plain = m(x, trace=False)
            out = m(x, trace=True)
            assert set(out_plain.keys()) == {"logits", "aux", "loads"}
            assert set(out.keys()) == {
                "logits",
                "aux",
                "loads",
                "fine",
                "coarse",
                "merged",
                "attention",
                "weights",
                "delta",
                "scores",
                "q",
                "k",
                "v",
                "read",
            }
            for key in ("logits", "aux", "loads"):
                torch.testing.assert_close(out[key], out_plain[key], rtol=0.0, atol=0.0)

            h0 = m.tok_emb(x) + m.pos_emb[:T].unsqueeze(0)
            F_seq = out["fine"]
            M = out["merged"]
            delta = out["delta"]
            R = M if carrier == "merged" else (F_seq if carrier == "fine" else h0)

            if site == "after":
                q_in = m.dec_attn_norm(M)
                k_in = q_in
                v_in = m.dec_attn_norm(R)
            else:
                q_in = m.dec_attn_norm(M + delta) if site in ("qk", "both", "q") else m.dec_attn_norm(M)
                k_in = m.dec_attn_norm(M + delta) if site in ("qk", "both", "k") else m.dec_attn_norm(M)
                v_in = m.dec_attn_norm(R + delta) if site in ("vo", "both") else m.dec_attn_norm(R)

            exp_q = m.dec_attn.q_proj(q_in)
            exp_k = m.dec_attn.k_proj(k_in)
            exp_v = m.dec_attn.v_proj(v_in)
            exp_read = (
                F.scaled_dot_product_attention(
                    exp_q.reshape(B, T, H, d_h).transpose(1, 2),
                    exp_k.reshape(B, T, H, d_h).transpose(1, 2),
                    exp_v.reshape(B, T, H, d_h).transpose(1, 2),
                    is_causal=True,
                )
                .transpose(1, 2)
                .reshape(B, T, D)
            )
            exp_attn = M + m.dec_attn.o_proj(exp_read)
            exp_hout = (exp_attn + delta) if site == "after" else (M + delta + m.dec_attn.o_proj(exp_read))
            exp_logits = m.lm_head(m.final_norm(exp_hout))

            torch.testing.assert_close(out["q"], exp_q, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(out["k"], exp_k, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(out["v"], exp_v, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(out["read"], exp_read, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(out["attention"], exp_attn, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(out["logits"], exp_logits, rtol=1e-12, atol=1e-12)

    # When delta == 0 (override weights=0), all 7 sites collapse to identical outputs for a fixed carrier
    zero_w = torch.zeros(B, T, 4, dtype=torch.float64)
    for carrier in _ALL_CARRIERS:
        torch.manual_seed(311)
        ref_out = Inside(
            vocab=19, dim=D, heads=H, span=12, experts=4, hidden=16, site="after", carrier=carrier
        ).double()(x, trace=True, override={"weights": zero_w})
        for site in _ALL_SITES:
            torch.manual_seed(311)
            cur_out = Inside(
                vocab=19, dim=D, heads=H, span=12, experts=4, hidden=16, site=site, carrier=carrier
            ).double()(x, trace=True, override={"weights": zero_w})
            for key in ("q", "k", "v", "read", "attention", "logits"):
                torch.testing.assert_close(cur_out[key], ref_out[key], rtol=1e-12, atol=1e-12)


def test_hand_calculated_rules_signed_weights_and_balance():
    torch.manual_seed(401)
    B, T, E = 2, 7, 4
    x = torch.randint(0, 17, (B, T), dtype=torch.int64)

    for topk in (1, 2, 3):
        for rule in _ALL_RULES:
            torch.manual_seed(409)
            m = Inside(
                vocab=17,
                dim=16,
                heads=4,
                span=10,
                experts=E,
                hidden=16,
                topk=topk,
                balance="bal",
                site="both",
                rule=rule,
            ).double()
            with torch.no_grad():
                # Scale router weights up so linear / sphere hit signed regime for topk=3
                m.router_out.weight.mul_(12.0)
                m.balance_bias.copy_(
                    torch.tensor([1.5, -0.5, 0.25, -1.25], dtype=torch.float64)
                )

            out = m(x, trace=True)
            scores = out["scores"]
            weights = out["weights"]
            loads = out["loads"]
            aux = out["aux"]

            # Independent scalar-loop hand calculation per (b, t)
            bias_l = m.balance_bias.tolist()
            expected_w = torch.zeros_like(weights)
            counts = [0] * E

            for b in range(B):
                for t in range(T):
                    sc = scores[b, t].tolist()
                    sel_sc = [sc[e] + bias_l[e] for e in range(E)]
                    top_idx = sorted(range(E), key=lambda e: sel_sc[e], reverse=True)[:topk]
                    for e in top_idx:
                        counts[e] += 1
                    z = [sc[e] for e in top_idx]
                    if topk == 1:
                        w_sel = [1.0]
                    elif rule == "soft":
                        mx = max(z)
                        ex = [math.exp(v - mx) for v in z]
                        s_ex = sum(ex)
                        w_sel = [v / s_ex for v in ex]
                    elif rule == "uniform":
                        w_sel = [1.0 / topk] * topk
                    else:
                        mean_z = sum(z) / topk
                        tv = [v - mean_z for v in z]
                        scale_k = math.sqrt(topk - 1) / topk
                        if rule == "linear":
                            w_sel = [1.0 / topk + scale_k * v for v in tv]
                        else:  # sphere
                            denom = math.sqrt(sum(v * v for v in tv) / topk + 0.25 * 0.25)
                            w_sel = [1.0 / topk + scale_k * (v / denom) for v in tv]

                    for e, wv in zip(top_idx, w_sel):
                        expected_w[b, t, e] = wv

            torch.testing.assert_close(weights, expected_w, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(
                weights.sum(dim=-1),
                torch.ones(B, T, dtype=torch.float64),
                rtol=1e-12,
                atol=1e-12,
            )
            expected_loads = torch.tensor(
                [c / float(B * T * topk) for c in counts], dtype=torch.float64
            )
            torch.testing.assert_close(loads, expected_loads, rtol=1e-12, atol=1e-12)
            p_ref = F.softmax(scores, dim=-1).mean(dim=(0, 1))
            expected_aux = float(E) * (expected_loads * p_ref).sum()
            torch.testing.assert_close(aux, expected_aux, rtol=1e-12, atol=1e-12)

            # Confirm signed (negative) weights actually occur for linear & sphere at topk=3
            if topk == 3 and rule in ("linear", "sphere"):
                assert weights.min().item() < 0.0

    # Verify uniform does not backprop logits loss into router_out.weight, while soft/sphere/linear do
    for rule in _ALL_RULES:
        torch.manual_seed(421)
        m = Inside(
            vocab=17, dim=16, heads=4, span=10, experts=4, hidden=16, topk=2, site="both", rule=rule
        ).double()
        out = m(x)
        out["logits"].square().mean().backward()
        if rule == "uniform":
            assert m.router_out.weight.grad is None
        else:
            assert (
                m.router_out.weight.grad is not None
                and m.router_out.weight.grad.abs().max().item() > 1e-6
            )


def test_strict_causality_and_independent_interventions():
    torch.manual_seed(503)
    B, T_full = 2, 11
    x = torch.randint(0, 21, (B, T_full), dtype=torch.int64)

    # 1) Prefix truncation & suffix perturbation across sites, rules, carriers, and trunks
    combos = [
        dict(trunk="unet", site="both", rule="sphere", carrier="fine", feature="sparse", balance="bal"),
        dict(trunk="unet", site="q", rule="linear", carrier="lexical", feature="wide", balance="raw"),
        dict(trunk="unet", site="vo", rule="uniform", carrier="merged", feature="fixed", balance="aux"),
        dict(trunk="stack", site="k", rule="soft", carrier="fine", feature="plain", balance="raw"),
    ]
    for cfg in combos:
        torch.manual_seed(509)
        m = Inside(
            vocab=21, dim=16, heads=4, span=14, stride=4, window=3, experts=4, hidden=16, depth=2, **cfg
        ).double()
        out_full = m(x, trace=True)
        for t1 in (1, 3, 4, 7, 8, 10):
            out_pre = m(x[:, :t1], trace=True)
            for key in ("logits", "q", "k", "v", "read", "delta", "scores", "weights"):
                torch.testing.assert_close(
                    out_pre[key], out_full[key][:, :t1], rtol=1e-11, atol=1e-11
                )

            x_p = x.clone()
            x_p[:, t1:] = (x_p[:, t1:] + 5) % 21
            out_p = m(x_p, trace=True)
            for key in ("logits", "q", "k", "v", "read", "delta", "scores", "weights"):
                torch.testing.assert_close(
                    out_p[key][:, :t1], out_full[key][:, :t1], rtol=1e-11, atol=1e-11
                )

        # Backward causality: prefix loss gives zero grad to suffix-only token embeddings
        x_disj = torch.tensor([[0, 1, 2, 3, 10, 11, 12, 13, 14, 15, 16]], dtype=torch.int64)
        m.zero_grad(set_to_none=True)
        m(x_disj)["logits"][:, :4].square().sum().backward()
        assert torch.equal(
            m.tok_emb.weight.grad[10:17],
            torch.zeros_like(m.tok_emb.weight.grad[10:17]),
        )

    # 2) Independent channel interventions via override['weights'] and override['coarse']
    x_s = torch.randint(0, 21, (2, 9), dtype=torch.int64)
    w_custom = torch.tensor([1.4, -0.4, 0.0, 0.0], dtype=torch.float64).view(1, 1, 4).expand(2, 9, 4).clone()

    expected_changed = {
        "skip": (False, False, False),
        "q": (True, False, False),
        "k": (False, True, False),
        "qk": (True, True, False),
        "vo": (False, False, True),
        "both": (True, True, True),
    }
    for site, (chg_q, chg_k, chg_v) in expected_changed.items():
        torch.manual_seed(521)
        m = Inside(
            vocab=21, dim=16, heads=4, span=12, stride=4, experts=4, hidden=16,
            site=site, rule="sphere", carrier="fine",
        ).double()
        out0 = m(x_s, trace=True)
        # Identity override reproduces exact values
        out_id = m(x_s, trace=True, override={"coarse": out0["coarse"], "weights": out0["weights"]})
        for key in out0:
            torch.testing.assert_close(out_id[key], out0[key], rtol=0.0, atol=0.0)

        # Custom signed weights override: loads, aux, scores stay original; only targeted channels change
        out_w = m(x_s, trace=True, override={"weights": w_custom})
        torch.testing.assert_close(out_w["loads"], out0["loads"], rtol=0.0, atol=0.0)
        torch.testing.assert_close(out_w["aux"], out0["aux"], rtol=0.0, atol=0.0)
        torch.testing.assert_close(out_w["scores"], out0["scores"], rtol=0.0, atol=0.0)
        torch.testing.assert_close(out_w["weights"], w_custom, rtol=0.0, atol=0.0)
        assert not torch.allclose(out_w["delta"], out0["delta"])
        assert (not torch.allclose(out_w["q"], out0["q"])) == chg_q
        assert (not torch.allclose(out_w["k"], out0["k"])) == chg_k
        assert (not torch.allclose(out_w["v"], out0["v"])) == chg_v
        if site == "skip":
            torch.testing.assert_close(out_w["read"], out0["read"], rtol=0.0, atol=0.0)
            torch.testing.assert_close(out_w["attention"], out0["attention"], rtol=0.0, atol=0.0)
        assert not torch.allclose(out_w["logits"], out0["logits"])

    # Lexical carrier with site='skip': overriding coarse does not alter v
    torch.manual_seed(523)
    m_lex = Inside(
        vocab=21, dim=16, heads=4, span=12, stride=4, experts=4, hidden=16,
        site="skip", rule="soft", carrier="lexical",
    ).double()
    out_lex0 = m_lex(x_s, trace=True)
    out_lex_c = m_lex(x_s, trace=True, override={"coarse": torch.zeros_like(out_lex0["coarse"])})
    torch.testing.assert_close(out_lex_c["v"], out_lex0["v"], rtol=0.0, atol=0.0)
    assert not torch.allclose(out_lex_c["q"][:, 3:], out_lex0["q"][:, 3:])


def test_mixed_precision_bf16_autocast_and_double_gradcheck():
    torch.manual_seed(601)
    x = torch.randint(0, 19, (2, 9), dtype=torch.int64)

    # 1) BF16 CPU autocast across non-default site, rule, carrier, feature, balance
    for site, rule, carrier, feature in (
        ("both", "sphere", "fine", "sparse"),
        ("vo", "linear", "lexical", "wide"),
        ("qk", "uniform", "merged", "fixed"),
    ):
        torch.manual_seed(607)
        m = Inside(
            vocab=19,
            dim=16,
            heads=4,
            span=12,
            stride=4,
            window=4,
            experts=4,
            hidden=16,
            route="nested",
            balance="bal",
            site=site,
            rule=rule,
            carrier=carrier,
            feature=feature,
        )
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = m(x, trace=True)
            loss = out["logits"].float().square().mean() + 0.1 * out["aux"]
        loss.backward()

        assert out["scores"].dtype == torch.float32
        assert out["weights"].dtype == torch.float32
        assert out["loads"].dtype == torch.float32
        assert out["aux"].dtype == torch.float32
        assert torch.isfinite(out["logits"]).all()
        assert torch.isfinite(out["delta"]).all()
        for name, p in m.named_parameters():
            if feature == "fixed" and name == "router_in.weight":
                assert not p.requires_grad and p.grad is None
            else:
                assert p.grad is not None and torch.isfinite(p.grad).all()

    # 2) Double-precision gradcheck across all rules and key sites
    x_small = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.int64)
    for site, rule, carrier in (
        ("after", "soft", "merged"),
        ("both", "sphere", "fine"),
        ("vo", "linear", "lexical"),
        ("qk", "uniform", "merged"),
    ):
        torch.manual_seed(613)
        m64 = Inside(
            vocab=11,
            dim=8,
            heads=2,
            span=6,
            stride=2,
            window=3,
            experts=3,
            hidden=8,
            route="product",
            site=site,
            rule=rule,
            carrier=carrier,
            topk=2,
        ).double()
        out64 = m64(x_small, trace=True)
        for key in out64:
            assert out64[key].dtype == torch.float64

        c_var = torch.randn_like(out64["coarse"], requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda c_: (
                m64(x_small, override={"coarse": c_})["logits"],
                m64(x_small, override={"coarse": c_})["aux"],
            ),
            (c_var,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )


if __name__ == "__main__":
    test_identical_state_dict_groups_and_invalid_init()
    test_after_matches_parent_forward_and_gradients()
    test_algebraic_sites_carriers_and_trace_invariance()
    test_hand_calculated_rules_signed_weights_and_balance()
    test_strict_causality_and_independent_interventions()
    test_mixed_precision_bf16_autocast_and_double_gradcheck()
    print("All inside tests passed.")
