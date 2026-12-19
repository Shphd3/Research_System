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
from pyramid import _rms_norm_no_param
from roles import Roles


def _assert_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} to be raised, but nothing was raised")


def _manual_half_experts(
    expert_in: torch.Tensor,
    weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    start: int,
    end: int,
) -> torch.Tensor:
    B, T, D = expert_in.shape
    out = torch.zeros(B, T, D, dtype=expert_in.dtype, device=expert_in.device)
    for e in range(start, end):
        ye = torch.matmul(F.gelu(torch.matmul(expert_in, w1[e])), w2[e])
        out = out + ye * weights[..., e : e + 1]
    return out


def test_all_combinations_hand_computed_routing_weights_loads_aux_and_parts():
    torch.manual_seed(7)
    B, T, D, E = 2, 7, 16, 6  # E=6 -> half=3
    half = E // 2
    x = torch.randint(0, 19, (B, T), dtype=torch.int64)

    for correction in ("state", "same", "product"):
        for partition in ("both", "free"):
            for mix in ("pair", "sigmoid"):
                for use in ("state", "read"):
                    torch.manual_seed(17)
                    m = Roles(
                        vocab=19,
                        dim=D,
                        heads=4,
                        span=12,
                        stride=4,
                        window=4,
                        experts=E,
                        hidden=D,
                        balance="bal",
                        route="nested",
                        site="after",
                        rule="soft",
                        carrier="fine",
                        lag=8,
                        address="token",
                        read_heads=2,
                        match_width=6,
                        source="cf",
                        use=use,
                        correction=correction,
                        partition=partition,
                        mix=mix,
                    ).double()
                    with torch.no_grad():
                        m.balance_bias.copy_(
                            torch.tensor([0.8, -0.4, 0.2, -0.6, 0.5, -0.5], dtype=torch.float64)
                        )

                    out_plain = m(x, trace=False, parts=False)
                    out_tr = m(x, trace=True, parts=False)
                    out_pt = m(x, trace=True, parts=True)

                    assert set(out_plain.keys()) == {"logits", "aux", "loads"}
                    assert "correction_input" in out_tr
                    assert "first_delta" not in out_tr and "second_delta" not in out_tr
                    assert "first_delta" in out_pt and "second_delta" in out_pt

                    for k in ("logits", "aux", "loads"):
                        torch.testing.assert_close(out_tr[k], out_plain[k], rtol=0.0, atol=0.0)
                        torch.testing.assert_close(out_pt[k], out_plain[k], rtol=0.0, atol=0.0)
                    for k in out_tr:
                        torch.testing.assert_close(out_pt[k], out_tr[k], rtol=0.0, atol=0.0)

                    # Hand-compute P, S, scores, top_idx, weights, loads, aux, first_delta, second_delta
                    X = m.dec_moe_norm(out_pt["attention"])
                    C = out_pt["coarse"]
                    P = m._route_input(X, C)
                    if correction == "state":
                        S = X
                    elif correction == "same":
                        S = P
                    else:
                        S = X * torch.tanh(_rms_norm_no_param(C))

                    torch.testing.assert_close(out_pt["route_input"], P, rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(out_pt["correction_input"], S, rtol=1e-12, atol=1e-12)

                    w = m.router_out.weight
                    sc1 = F.linear(P, w[:half])
                    sc2 = F.linear(S, w[half:])
                    sc = torch.cat((sc1, sc2), dim=-1)
                    torch.testing.assert_close(out_pt["scores"], sc, rtol=1e-12, atol=1e-12)

                    bias_l = m.balance_bias.tolist()
                    exp_w = torch.zeros(B, T, E, dtype=torch.float64)
                    counts = [0] * E

                    for b_i in range(B):
                        for t_i in range(T):
                            row = sc[b_i, t_i].tolist()
                            sel_row = [row[e] + bias_l[e] for e in range(E)]
                            if partition == "both":
                                e1 = max(range(0, half), key=lambda e: sel_row[e])
                                e2 = max(range(half, E), key=lambda e: sel_row[e])
                                chosen = [e1, e2]
                            else:
                                chosen = sorted(
                                    range(E), key=lambda e: sel_row[e], reverse=True
                                )[:2]
                            for e in chosen:
                                counts[e] += 1
                            z = [row[e] for e in chosen]
                            if mix == "pair":
                                mx = max(z)
                                ex = [math.exp(v - mx) for v in z]
                                tot = sum(ex)
                                wv = [v / tot for v in ex]
                            else:
                                wv = [1.0 / (1.0 + math.exp(-v)) for v in z]
                            for e, val in zip(chosen, wv):
                                exp_w[b_i, t_i, e] = val

                    torch.testing.assert_close(out_pt["weights"], exp_w, rtol=1e-12, atol=1e-12)
                    exp_loads = torch.tensor(
                        [c / float(B * T * 2) for c in counts], dtype=torch.float64
                    )
                    torch.testing.assert_close(out_pt["loads"], exp_loads, rtol=1e-12, atol=1e-12)

                    if partition == "both":
                        p_ref = (
                            0.5
                            * torch.cat(
                                (F.softmax(sc1, dim=-1), F.softmax(sc2, dim=-1)), dim=-1
                            )
                        ).mean(dim=(0, 1))
                        torch.testing.assert_close(
                            out_pt["loads"][:half].sum(),
                            torch.tensor(0.5, dtype=torch.float64),
                            rtol=1e-12,
                            atol=1e-12,
                        )
                    else:
                        p_ref = F.softmax(sc, dim=-1).mean(dim=(0, 1))

                    exp_aux = float(E) * (exp_loads * p_ref).sum()
                    torch.testing.assert_close(out_pt["aux"], exp_aux, rtol=1e-12, atol=1e-12)

                    # Hand-compute first_delta, second_delta and verify sum == delta
                    fd_ref = _manual_half_experts(
                        out_pt["expert_input"], exp_w, m.expert_w1, m.expert_w2, 0, half
                    )
                    sd_ref = _manual_half_experts(
                        out_pt["expert_input"], exp_w, m.expert_w1, m.expert_w2, half, E
                    )
                    torch.testing.assert_close(out_pt["first_delta"], fd_ref, rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(out_pt["second_delta"], sd_ref, rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(
                        out_pt["first_delta"] + out_pt["second_delta"],
                        out_pt["delta"],
                        rtol=1e-12,
                        atol=1e-12,
                    )

                    if mix == "sigmoid":
                        # Independent sigmoid does NOT divide by sum
                        assert not torch.allclose(
                            out_pt["weights"].sum(dim=-1),
                            torch.ones(B, T, dtype=torch.float64),
                        )


def test_same_free_pair_matches_cross_and_shared_init_no_extra_params():
    x = torch.randint(0, 21, (2, 9), dtype=torch.int64)
    base_kw = dict(vocab=21, dim=16, heads=4, span=14, stride=4, window=4, experts=4, hidden=16)

    for idx, cfg in enumerate(
        (
            dict(use="state", balance="raw", route="flat", source="mm"),
            dict(use="read", balance="bal", route="product", source="cf", read_heads=2, match_width=6),
            dict(use="read", balance="aux", route="nested", source="fc", carrier="lexical"),
        )
    ):
        seed = 100 + idx
        torch.manual_seed(seed)
        m_c = Cross(**base_kw, **cfg).double()
        torch.manual_seed(seed)
        m_r = Roles(
            **base_kw, **cfg, correction="same", partition="free", mix="pair"
        ).double()

        # Identical parameters, buffers, state_dict, and groups
        sd_c, sd_r = m_c.state_dict(), m_r.state_dict()
        assert list(sd_r.keys()) == list(sd_c.keys())
        for k in sd_c:
            assert torch.equal(sd_r[k], sd_c[k])
        assert [n for n, _ in m_r.named_buffers()] == [n for n, _ in m_c.named_buffers()]
        assert [n for n, _ in m_r.named_parameters()] == [n for n, _ in m_c.named_parameters()]

        g_r = m_r.groups()
        assert set(g_r.keys()) == {"qk", "vo", "router", "experts", "rest"}
        seen = set()
        for plist in g_r.values():
            for p in plist:
                assert isinstance(p, nn.Parameter) and id(p) not in seen
                seen.add(id(p))
        assert seen == {id(p) for p in m_r.parameters()}

        # Any Roles config shares exact same initial state_dict with Cross
        torch.manual_seed(seed)
        m_alt = Roles(
            **base_kw, **cfg, correction="product", partition="both", mix="sigmoid"
        ).double()
        for k in sd_c:
            assert torch.equal(m_alt.state_dict()[k], sd_c[k])

        # Forward & gradients match Cross under correction=same, partition=free, mix=pair
        if cfg["balance"] == "bal":
            step_loads = torch.tensor([0.5, 0.25, 0.15, 0.10], dtype=torch.float64)
            m_c.update_balance(step_loads)
            m_r.update_balance(step_loads)

        out_c = m_c(x, trace=True)
        out_r = m_r(x, trace=True)
        for k in out_c:
            torch.testing.assert_close(out_r[k], out_c[k], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            m_r(x, last=True)["logits"], m_c(x, last=True)["logits"], rtol=1e-12, atol=1e-12
        )

        (out_c["logits"].square().mean() + 0.1 * out_c["aux"]).backward()
        (out_r["logits"].square().mean() + 0.1 * out_r["aux"]).backward()
        for (nc, pc), (nr, pr) in zip(m_c.named_parameters(), m_r.named_parameters()):
            assert nc == nr
            torch.testing.assert_close(pr.grad, pc.grad, rtol=1e-11, atol=1e-11)


def test_balance_bias_separation_and_update():
    torch.manual_seed(211)
    x = torch.randint(0, 19, (2, 8), dtype=torch.int64)

    for mix in ("pair", "sigmoid"):
        torch.manual_seed(223)
        m_raw = Roles(
            vocab=19, dim=16, heads=4, span=12, experts=4, hidden=16,
            balance="raw", use="read", correction="product", partition="both", mix=mix,
        ).double()
        torch.manual_seed(223)
        m_bal = Roles(
            vocab=19, dim=16, heads=4, span=12, experts=4, hidden=16,
            balance="bal", use="read", correction="product", partition="both", mix=mix,
        ).double()

        # Before bias update, raw and bal match identically; forward does not change balance_bias
        o_raw = m_raw(x, trace=True)
        o_bal0 = m_bal(x, trace=True)
        for k in o_raw:
            torch.testing.assert_close(o_bal0[k], o_raw[k], rtol=0.0, atol=0.0)
        assert torch.equal(m_bal.balance_bias, torch.zeros(4, dtype=torch.float64))

        # update_balance on raw is no-op; on bal follows 0.001*sign(1/E-loads) - mean
        loads_in = torch.tensor([0.5, 0.0, 0.25, 0.25], dtype=torch.float64)
        m_raw.update_balance(loads_in)
        m_bal.update_balance(loads_in)
        raw_step = 0.001 * torch.sign(0.25 - loads_in)
        torch.testing.assert_close(
            m_bal.balance_bias, raw_step - raw_step.mean(), rtol=1e-12, atol=1e-12
        )

        # Force extreme balance_bias: selects expert 0 (first half) & expert 3 (second half),
        # while scores and weights remain derived from UNBIASED scores
        with torch.no_grad():
            m_bal.balance_bias.copy_(
                torch.tensor([50.0, -50.0, -50.0, 50.0], dtype=torch.float64)
            )
            o_bal1 = m_bal(x, trace=True, parts=True)
            torch.testing.assert_close(o_bal1["scores"], o_raw["scores"], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(
                o_bal1["loads"],
                torch.tensor([0.5, 0.0, 0.0, 0.5], dtype=torch.float64),
                rtol=1e-12,
                atol=1e-12,
            )
            assert torch.equal(o_bal1["weights"][..., 1], torch.zeros(2, 8, dtype=torch.float64))
            assert torch.equal(o_bal1["weights"][..., 2], torch.zeros(2, 8, dtype=torch.float64))
            z03 = o_raw["scores"][..., [0, 3]]
            exp_w03 = F.softmax(z03, dim=-1) if mix == "pair" else torch.sigmoid(z03)
            torch.testing.assert_close(
                o_bal1["weights"][..., [0, 3]], exp_w03, rtol=1e-12, atol=1e-12
            )


def test_overrides_causality_bf16_and_gradcheck():
    torch.manual_seed(307)
    B, T_full, D = 2, 11, 16
    x = torch.randint(0, 21, (B, T_full), dtype=torch.int64)

    m = Roles(
        vocab=21, dim=D, heads=4, span=14, stride=4, window=3, experts=4, hidden=D,
        balance="bal", route="nested", carrier="fine", lag=12, address="token",
        read_heads=2, match_width=6, source="cf", use="read",
        correction="product", partition="both", mix="sigmoid",
    ).double()

    out_full = m(x, trace=True, parts=True)

    # 1) Identity overrides reproduce all keys including parts
    out_id = m(
        x,
        trace=True,
        parts=True,
        override={
            "coarse": out_full["coarse"],
            "weights": out_full["weights"],
            "route_coarse": out_full["coarse"],
        },
    )
    for k in out_full:
        torch.testing.assert_close(out_id[k], out_full[k], rtol=0.0, atol=0.0)

    # 2) override['route_coarse'] affects BOTH P (route_input) and S (correction_input),
    #    without changing coarse, merged, Q/K/V, read, attention, or expert_input
    rc_alt = torch.randn(B, T_full, D, dtype=torch.float64) * 3.0 + 1.0
    out_rc = m(x, trace=True, parts=True, override={"route_coarse": rc_alt})
    for unchanged in ("fine", "coarse", "merged", "q", "k", "v", "read", "attention", "expert_input"):
        torch.testing.assert_close(out_rc[unchanged], out_full[unchanged], rtol=0.0, atol=0.0)
    assert not torch.allclose(out_rc["route_input"], out_full["route_input"])
    assert not torch.allclose(out_rc["correction_input"], out_full["correction_input"])
    assert not torch.allclose(out_rc["scores"], out_full["scores"])
    assert not torch.allclose(out_rc["first_delta"], out_full["first_delta"])
    assert not torch.allclose(out_rc["second_delta"], out_full["second_delta"])
    torch.testing.assert_close(
        out_rc["first_delta"] + out_rc["second_delta"], out_rc["delta"], rtol=1e-12, atol=1e-12
    )

    # 3) override['weights'] updates delta/first_delta/second_delta while keeping scores/loads/aux
    w_ov = torch.tensor([0.8, 0.0, 0.0, 0.3], dtype=torch.float64).view(1, 1, 4).expand(B, T_full, 4).clone()
    out_w = m(x, trace=True, parts=True, override={"weights": w_ov})
    torch.testing.assert_close(out_w["scores"], out_full["scores"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_w["loads"], out_full["loads"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_w["aux"], out_full["aux"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        out_w["first_delta"] + out_w["second_delta"], out_w["delta"], rtol=1e-12, atol=1e-12
    )

    # 4) Strict prefix truncation & suffix perturbation + backward causality
    for t1 in (1, 3, 4, 7, 8, 10):
        out_pre = m(x[:, :t1], trace=True, parts=True)
        for k in (
            "logits", "delta", "first_delta", "second_delta",
            "route_input", "correction_input", "scores", "weights",
        ):
            torch.testing.assert_close(
                out_pre[k], out_full[k][:, :t1], rtol=1e-11, atol=1e-11
            )

        x_p = x.clone()
        x_p[:, t1:] = (x_p[:, t1:] + 5) % 21
        out_p = m(x_p, trace=True, parts=True)
        for k in (
            "logits", "delta", "first_delta", "second_delta",
            "route_input", "correction_input", "scores", "weights",
        ):
            torch.testing.assert_close(
                out_p[k][:, :t1], out_full[k][:, :t1], rtol=1e-11, atol=1e-11
            )

    x_disj = torch.tensor([[0, 1, 2, 3, 10, 11, 12, 13, 14, 15, 16]], dtype=torch.int64)
    m.zero_grad(set_to_none=True)
    m(x_disj)["logits"][:, :4].square().sum().backward()
    assert torch.equal(
        m.tok_emb.weight.grad[10:17],
        torch.zeros_like(m.tok_emb.weight.grad[10:17]),
    )

    # 5) BF16 CPU autocast forward + backward
    torch.manual_seed(317)
    m_bf = Roles(
        vocab=19, dim=16, heads=4, span=12, stride=4, experts=4, hidden=16,
        balance="bal", route="product", source="cf", use="read",
        read_heads=2, match_width=6, correction="product", partition="both", mix="sigmoid",
    )
    x_bf = torch.randint(0, 19, (2, 9), dtype=torch.int64)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = m_bf(x_bf, trace=True, parts=True)
        loss = out_bf["logits"].float().square().mean() + 0.1 * out_bf["aux"]
    loss.backward()
    assert out_bf["scores"].dtype == torch.float32
    assert out_bf["weights"].dtype == torch.float32
    assert out_bf["aux"].dtype == torch.float32
    assert out_bf["loads"].dtype == torch.float32
    for p in m_bf.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # 6) Double-precision gradcheck w.r.t. coarse and route_coarse
    x_s = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    for correction, mix in (("product", "pair"), ("state", "sigmoid")):
        torch.manual_seed(331)
        m64 = Roles(
            vocab=11, dim=8, heads=2, span=6, stride=2, window=3, experts=4, hidden=8,
            route="nested", source="cf", use="read", read_heads=2, match_width=4,
            lag=5, address="token", correction=correction, partition="both", mix=mix,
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


def test_invalid_inputs_and_configs():
    base_kw = dict(vocab=19, dim=16, heads=4, span=12, stride=4, experts=4, hidden=16)

    # Disallowed parent configs for Roles
    _assert_raises(ValueError, Roles, **base_kw, site="both")
    _assert_raises(ValueError, Roles, **base_kw, site="skip")
    _assert_raises(ValueError, Roles, **base_kw, feature="wide")
    _assert_raises(ValueError, Roles, **base_kw, feature="sparse")
    _assert_raises(ValueError, Roles, **base_kw, feature="fixed")
    _assert_raises(ValueError, Roles, **base_kw, rule="sphere")
    _assert_raises(ValueError, Roles, **base_kw, rule="linear")
    _assert_raises(ValueError, Roles, **base_kw, rule="uniform")
    _assert_raises(ValueError, Roles, **base_kw, topk=1)
    _assert_raises(ValueError, Roles, **base_kw, topk=3)
    _assert_raises(ValueError, Roles, vocab=19, dim=16, heads=4, span=12, experts=2, hidden=16, topk=2)
    _assert_raises(ValueError, Roles, vocab=19, dim=16, heads=4, span=12, experts=3, hidden=16, topk=2)
    _assert_raises(ValueError, Roles, vocab=19, dim=16, heads=4, span=12, experts=5, hidden=16, topk=2)
    _assert_raises(ValueError, Roles, **base_kw, use="skip")
    _assert_raises(ValueError, Roles, **base_kw, use="parent")

    # Invalid Roles-specific kwargs
    _assert_raises(ValueError, Roles, **base_kw, correction="bad")
    _assert_raises(TypeError, Roles, **base_kw, correction=None)
    _assert_raises(ValueError, Roles, **base_kw, partition="bad")
    _assert_raises(TypeError, Roles, **base_kw, partition=123)
    _assert_raises(ValueError, Roles, **base_kw, mix="bad")
    _assert_raises(TypeError, Roles, **base_kw, mix=True)

    # Invalid forward parts / trace
    m = Roles(**base_kw)
    x = torch.randint(0, 19, (2, 5), dtype=torch.int64)
    _assert_raises(ValueError, m, x, trace=False, parts=True)
    _assert_raises(TypeError, m, x, trace=True, parts=1)
    _assert_raises(TypeError, m, x, trace=1, parts=False)


if __name__ == "__main__":
    test_all_combinations_hand_computed_routing_weights_loads_aux_and_parts()
    test_same_free_pair_matches_cross_and_shared_init_no_extra_params()
    test_balance_bias_separation_and_update()
    test_overrides_causality_bf16_and_gradcheck()
    test_invalid_inputs_and_configs()
    print("All roles tests passed.")
