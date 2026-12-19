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

from binding import Bound, CausalAddress
from inside import Inside
from pyramid import _rms_norm_no_param

_ALL_SITES = ("after", "skip", "qk", "vo", "both", "q", "k")


def _assert_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} to be raised, but nothing was raised")


def _slow_ref_causal_address(
    h: torch.Tensor, kernels: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Explicit scalar-loop double-precision reference for CausalAddress."""
    B, T, D = h.shape
    lag = kernels.shape[2]
    h_l = h.detach().to(dtype=torch.float64, device="cpu").tolist()
    k_l = kernels.detach().to(dtype=torch.float64, device="cpu").tolist()

    # Softmax over lag per (side, channel)
    a = [[[0.0] * lag for _ in range(D)] for _ in range(2)]
    for side in range(2):
        for j in range(D):
            row = k_l[side][j]
            m = max(row)
            ex = [math.exp(v - m) for v in row]
            s = sum(ex)
            a[side][j] = [v / s for v in ex]

    scale = math.sqrt(float(lag))
    u = [[[0.0] * D for _ in range(T)] for _ in range(B)]
    w = [[[0.0] * D for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            for j in range(D):
                su = 0.0
                sw = 0.0
                for i in range(lag):
                    if t - i >= 0:
                        hv = h_l[b][t - i][j]
                        su += a[0][j][i] * hv
                        sw += a[1][j][i] * hv
                u[b][t][j] = scale * su
                w[b][t][j] = scale * sw

    dtype = h.dtype
    return torch.tensor(u, dtype=dtype), torch.tensor(w, dtype=dtype)


def test_causal_address_slow_loop_pairing_short_and_gradcheck():
    torch.manual_seed(7)

    # Test multi-channel pairing across short sequences, lag > T, lag == T, lag < T, lag == 1
    for B, T, D, lag in (
        (2, 1, 5, 1),
        (2, 1, 6, 5),
        (2, 3, 7, 12),
        (2, 5, 4, 5),
        (2, 9, 8, 4),
    ):
        addr = CausalAddress(D, lag).double()
        assert list(addr.parameters()) == [addr.kernels]
        assert addr.kernels.shape == (2, D, lag)

        # Give each side and channel sharply distinct kernel peaks to catch any channel swap
        with torch.no_grad():
            for j in range(D):
                addr.kernels[0, j, :] = -2.0
                addr.kernels[1, j, :] = -2.0
                addr.kernels[0, j, j % lag] = 3.0
                addr.kernels[1, j, (j + 1) % lag] = 3.0

        h = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
        u, w = addr(h)
        u_ref, w_ref = _slow_ref_causal_address(h, addr.kernels)
        torch.testing.assert_close(u, u_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(w, w_ref, rtol=1e-12, atol=1e-12)

        # Double-precision gradcheck w.r.t. both h and kernels
        if T <= 5 and D <= 7:
            assert torch.autograd.gradcheck(
                lambda h_, k_: _call_addr_with_k(addr, h_, k_),
                (h, addr.kernels),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )

    # Prefix causality & backward causality of CausalAddress
    addr_c = CausalAddress(6, 12).double()
    h_full = torch.randn(2, 7, 6, dtype=torch.float64)
    u_full, w_full = addr_c(h_full)
    for t1 in (1, 2, 4, 6):
        u_pre, w_pre = addr_c(h_full[:, :t1])
        torch.testing.assert_close(u_pre, u_full[:, :t1], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(w_pre, w_full[:, :t1], rtol=1e-12, atol=1e-12)

        h_pert = h_full.clone()
        h_pert[:, t1:] = torch.randn_like(h_pert[:, t1:]) * 20.0
        u_p, w_p = addr_c(h_pert)
        torch.testing.assert_close(u_p[:, :t1], u_full[:, :t1], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(w_p[:, :t1], w_full[:, :t1], rtol=1e-12, atol=1e-12)

        h_g = h_full.clone().requires_grad_(True)
        ug, wg = addr_c(h_g)
        (ug[:, :t1].square().sum() + wg[:, :t1].square().sum()).backward()
        assert torch.equal(h_g.grad[:, t1:], torch.zeros_like(h_g.grad[:, t1:]))


def _call_addr_with_k(addr: CausalAddress, h: torch.Tensor, k: torch.Tensor):
    orig = addr.kernels
    addr._parameters["kernels"] = k
    try:
        return addr(h)
    finally:
        addr._parameters["kernels"] = orig


def test_none_free_sharp1_matches_inside_and_seed_invariance():
    x = torch.randint(0, 21, (2, 9), dtype=torch.int64)
    configs = [
        dict(site="after", rule="soft", carrier="merged", feature="plain", balance="raw"),
        dict(site="both", rule="sphere", carrier="fine", feature="sparse", balance="bal"),
        dict(site="vo", rule="linear", carrier="lexical", feature="fixed", balance="aux"),
        dict(site="q", rule="uniform", carrier="merged", feature="wide", balance="raw"),
    ]

    for idx, cfg in enumerate(configs):
        seed = 100 + idx
        kw = dict(vocab=21, dim=16, heads=4, span=14, stride=4, window=4, experts=4, hidden=16, **cfg)
        torch.manual_seed(seed)
        m_in = Inside(**kw).double()
        torch.manual_seed(seed)
        m_bd = Bound(**kw, address="none", match_init="free", sharp=1.0).double()

        # Identical state_dict keys and values
        sd_in, sd_bd = m_in.state_dict(), m_bd.state_dict()
        assert list(sd_bd.keys()) == list(sd_in.keys())
        for k in sd_in:
            assert torch.equal(sd_bd[k], sd_in[k])
        assert not hasattr(m_bd, "address_net")

        # Forward & trace identical (no uq/uk when address='none')
        out_in = m_in(x, trace=True)
        out_bd = m_bd(x, trace=True)
        assert set(out_bd.keys()) == set(out_in.keys())
        assert "uq" not in out_bd and "uk" not in out_bd
        for k in out_in:
            torch.testing.assert_close(out_bd[k], out_in[k], rtol=1e-12, atol=1e-12)

        # Gradients match identically
        (out_in["logits"].square().mean() + 0.1 * out_in["aux"]).backward()
        (out_bd["logits"].square().mean() + 0.1 * out_bd["aux"]).backward()
        for (ni, pi), (nb, pb) in zip(m_in.named_parameters(), m_bd.named_parameters()):
            assert ni == nb
            if not pi.requires_grad:
                assert pi.grad is None and pb.grad is None
            else:
                torch.testing.assert_close(pb.grad, pi.grad, rtol=1e-11, atol=1e-11)

        # Same seed with address='token' and match_init='free' preserves ALL base parameter values
        torch.manual_seed(seed)
        m_tok = Bound(**kw, lag=8, address="token", match_init="free").double()
        sd_tok = m_tok.state_dict()
        for k in sd_in:
            assert torch.equal(sd_tok[k], sd_in[k])


def test_copy_init_independence_and_free_init():
    base_kw = dict(vocab=19, dim=16, heads=4, span=12, stride=4, window=4, experts=4, hidden=16)

    torch.manual_seed(211)
    m_in = Inside(**base_kw).double()
    torch.manual_seed(211)
    m_copy = Bound(**base_kw, lag=6, address="token", match_init="copy").double()
    torch.manual_seed(211)
    m_free = Bound(**base_kw, lag=6, address="token", match_init="free").double()

    # copy_init copies q_proj.weight into k_proj.weight without aliasing or shifting other weights
    assert m_copy.dec_attn.k_proj.weight is not m_copy.dec_attn.q_proj.weight
    assert torch.equal(m_copy.dec_attn.k_proj.weight, m_copy.dec_attn.q_proj.weight)
    assert not torch.equal(m_free.dec_attn.k_proj.weight, m_free.dec_attn.q_proj.weight)

    sd_in = m_in.state_dict()
    sd_copy = m_copy.state_dict()
    for k in sd_in:
        if k == "dec_attn.k_proj.weight":
            continue
        assert torch.equal(sd_copy[k], sd_in[k])

    # Gradients and parameter updates diverge independently for q_proj vs k_proj
    x = torch.randint(0, 19, (2, 8), dtype=torch.int64)
    out = m_copy(x)
    out["logits"].square().mean().backward()
    gq = m_copy.dec_attn.q_proj.weight.grad
    gk = m_copy.dec_attn.k_proj.weight.grad
    assert gq is not None and gk is not None
    assert not torch.allclose(gq, gk)

    with torch.no_grad():
        m_copy.dec_attn.q_proj.weight.sub_(0.1 * gq)
        m_copy.dec_attn.k_proj.weight.sub_(0.1 * gk)
    assert not torch.allclose(m_copy.dec_attn.q_proj.weight, m_copy.dec_attn.k_proj.weight)


def test_algebraic_sites_address_sharp_and_token_no_pos():
    torch.manual_seed(307)
    B, T, D, H = 2, 7, 16, 4
    d_h = D // H
    x = torch.randint(0, 19, (B, T), dtype=torch.int64)
    gain = 1.3
    sharp = 1.7
    inv_norm = 1.0 / math.sqrt(1.0 + gain * gain)

    for address in ("token", "fine", "none"):
        for site in _ALL_SITES:
            torch.manual_seed(313)
            m = Bound(
                vocab=19,
                dim=D,
                heads=H,
                span=12,
                stride=4,
                window=4,
                experts=4,
                hidden=16,
                site=site,
                rule="sphere",
                carrier="fine",
                lag=12,  # lag > T
                address=address,
                gain=gain,
                match_init="copy",
                sharp=sharp,
            ).double()

            out_plain = m(x, trace=False)
            out = m(x, trace=True)
            for k in ("logits", "aux", "loads"):
                torch.testing.assert_close(out[k], out_plain[k], rtol=0.0, atol=0.0)

            tok = m.tok_emb(x)
            h0 = tok + m.pos_emb[:T].unsqueeze(0)
            F_seq = out["fine"]
            M = out["merged"]
            delta = out["delta"]
            R = F_seq

            if address == "none":
                assert "uq" not in out and "uk" not in out
                uq = uk = None
            else:
                assert "uq" in out and "uk" in out
                h_addr = _rms_norm_no_param(tok) if address == "token" else _rms_norm_no_param(F_seq)
                uq, uk = _slow_ref_causal_address(h_addr, m.address_net.kernels)
                torch.testing.assert_close(out["uq"], uq, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(out["uk"], uk, rtol=1e-12, atol=1e-12)

            if site == "after":
                q_in = m.dec_attn_norm(M)
                k_in = q_in
                v_in = m.dec_attn_norm(R)
            else:
                q_in = m.dec_attn_norm(M + delta) if site in ("qk", "both", "q") else m.dec_attn_norm(M)
                k_in = m.dec_attn_norm(M + delta) if site in ("qk", "both", "k") else m.dec_attn_norm(M)
                v_in = m.dec_attn_norm(R + delta) if site in ("vo", "both") else m.dec_attn_norm(R)

            if uq is not None:
                q_in = (q_in + gain * uq) * inv_norm
                k_in = (k_in + gain * uk) * inv_norm

            exp_q = m.dec_attn.q_proj(q_in) * sharp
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

    # address='token' must NOT include pos_emb in H
    torch.manual_seed(317)
    m_tok = Bound(vocab=19, dim=D, heads=H, span=12, lag=6, address="token").double()
    torch.manual_seed(317)
    m_fine = Bound(vocab=19, dim=D, heads=H, span=12, lag=6, address="fine").double()
    out_t1 = m_tok(x, trace=True)
    out_f1 = m_fine(x, trace=True)
    with torch.no_grad():
        m_tok.pos_emb.add_(2.5)
        m_fine.pos_emb.add_(2.5)
    out_t2 = m_tok(x, trace=True)
    out_f2 = m_fine(x, trace=True)
    torch.testing.assert_close(out_t2["uq"], out_t1["uq"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_t2["uk"], out_t1["uk"], rtol=0.0, atol=0.0)
    assert not torch.allclose(out_f2["uq"], out_f1["uq"])


def test_causality_overrides_bf16_and_gradcheck():
    torch.manual_seed(401)
    B, T_full = 2, 11
    x = torch.randint(0, 21, (B, T_full), dtype=torch.int64)

    for address, site in (("token", "after"), ("fine", "both"), ("token", "vo")):
        torch.manual_seed(409)
        m = Bound(
            vocab=21,
            dim=16,
            heads=4,
            span=14,
            stride=4,
            window=3,
            experts=4,
            hidden=16,
            site=site,
            rule="sphere",
            carrier="fine",
            feature="sparse",
            balance="bal",
            lag=12,  # lag > T_full
            address=address,
            gain=1.1,
            sharp=1.4,
        ).double()
        out_full = m(x, trace=True)

        # Identity overrides
        out_ov = m(
            x,
            trace=True,
            override={"coarse": out_full["coarse"], "weights": out_full["weights"]},
        )
        for k in out_full:
            torch.testing.assert_close(out_ov[k], out_full[k], rtol=0.0, atol=0.0)

        # Strict prefix truncation & suffix perturbation
        for t1 in (1, 3, 4, 7, 8, 10):
            out_pre = m(x[:, :t1], trace=True)
            for k in ("logits", "q", "k", "v", "read", "uq", "uk", "delta", "weights"):
                torch.testing.assert_close(
                    out_pre[k], out_full[k][:, :t1], rtol=1e-11, atol=1e-11
                )

            x_p = x.clone()
            x_p[:, t1:] = (x_p[:, t1:] + 5) % 21
            out_p = m(x_p, trace=True)
            for k in ("logits", "q", "k", "v", "read", "uq", "uk", "delta", "weights"):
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

    # BF16 CPU autocast forward + backward
    torch.manual_seed(419)
    m_bf = Bound(
        vocab=19,
        dim=16,
        heads=4,
        span=12,
        stride=4,
        experts=4,
        hidden=16,
        site="both",
        rule="sphere",
        carrier="lexical",
        feature="fixed",
        balance="bal",
        lag=12,
        address="fine",
        gain=0.9,
        sharp=1.5,
    )
    x_bf = torch.randint(0, 19, (2, 9), dtype=torch.int64)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = m_bf(x_bf, trace=True)
        loss = out_bf["logits"].float().square().mean() + 0.1 * out_bf["aux"]
    loss.backward()
    assert out_bf["scores"].dtype == torch.float32
    assert out_bf["weights"].dtype == torch.float32
    assert out_bf["aux"].dtype == torch.float32
    for name, p in m_bf.named_parameters():
        if name == "router_in.weight":
            assert not p.requires_grad and p.grad is None
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all()

    # End-to-end double gradcheck w.r.t. address_net.kernels
    torch.manual_seed(431)
    m64 = Bound(
        vocab=11,
        dim=8,
        heads=2,
        span=6,
        stride=2,
        window=3,
        experts=3,
        hidden=8,
        site="after",
        rule="soft",
        lag=5,
        address="token",
        gain=1.2,
        sharp=1.3,
    ).double()
    x_s = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)

    def _fn_with_kernels(k_param: torch.Tensor):
        orig = m64.address_net.kernels
        m64.address_net._parameters["kernels"] = k_param
        try:
            out_g = m64(x_s)
            return out_g["logits"], out_g["aux"]
        finally:
            m64.address_net._parameters["kernels"] = orig

    k_var = m64.address_net.kernels.detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        _fn_with_kernels, (k_var,), eps=1e-6, atol=1e-4, rtol=1e-3
    )


def test_groups_and_invalid_arguments():
    base_kw = dict(vocab=19, dim=16, heads=4, span=12, stride=4, window=4, experts=4, hidden=16)

    for cfg in (
        dict(address="token", match_init="copy", feature="plain", balance="raw", depth=1),
        dict(address="fine", match_init="free", feature="fixed", balance="bal", depth=2),
        dict(address="none", match_init="copy", feature="sparse", balance="aux", depth=1),
    ):
        m = Bound(**base_kw, **cfg)
        g = m.groups()
        assert set(g.keys()) == {"qk", "vo", "router", "experts", "rest"}
        seen = set()
        for gname, plist in g.items():
            assert isinstance(plist, list)
            for p in plist:
                assert isinstance(p, nn.Parameter)
                pid = id(p)
                assert pid not in seen, f"Duplicate param in {gname}"
                seen.add(pid)
        assert seen == {id(p) for p in m.parameters()}
        qk_ids = {id(p) for p in g["qk"]}
        if cfg["address"] == "none":
            assert not hasattr(m, "address_net")
        else:
            assert id(m.address_net.kernels) in qk_ids

    # Invalid Bound __init__ args
    _assert_raises(ValueError, Bound, **base_kw, trunk="stack")
    _assert_raises(ValueError, Bound, **base_kw, qk="coarse")
    _assert_raises(ValueError, Bound, **base_kw, vo="fine")
    _assert_raises(ValueError, Bound, **base_kw, lag=0)
    _assert_raises(ValueError, Bound, **base_kw, lag=-3)
    _assert_raises(TypeError, Bound, **base_kw, lag=True)
    _assert_raises(TypeError, Bound, **base_kw, lag=4.0)
    _assert_raises(ValueError, Bound, **base_kw, address="bad")
    _assert_raises(TypeError, Bound, **base_kw, address=None)
    _assert_raises(ValueError, Bound, **base_kw, gain=-0.1)
    _assert_raises(ValueError, Bound, **base_kw, gain=float("nan"))
    _assert_raises(ValueError, Bound, **base_kw, gain=float("inf"))
    _assert_raises(TypeError, Bound, **base_kw, gain=True)
    _assert_raises(TypeError, Bound, **base_kw, gain=False)
    _assert_raises(TypeError, Bound, **base_kw, gain=1 + 0j)
    _assert_raises(ValueError, Bound, **base_kw, match_init="bad")
    _assert_raises(TypeError, Bound, **base_kw, match_init=123)
    _assert_raises(ValueError, Bound, **base_kw, sharp=0.0)
    _assert_raises(ValueError, Bound, **base_kw, sharp=-1.0)
    _assert_raises(ValueError, Bound, **base_kw, sharp=float("nan"))
    _assert_raises(ValueError, Bound, **base_kw, sharp=float("inf"))
    _assert_raises(TypeError, Bound, **base_kw, sharp=True)

    # Invalid CausalAddress args
    _assert_raises(ValueError, CausalAddress, 0, 4)
    _assert_raises(ValueError, CausalAddress, 4, 0)
    _assert_raises(TypeError, CausalAddress, True, 4)
    _assert_raises(TypeError, CausalAddress, 4, False)
    addr = CausalAddress(8, 4)
    _assert_raises(TypeError, addr, torch.zeros(2, 3, 8, dtype=torch.int64))
    _assert_raises(TypeError, addr, torch.zeros(2, 3, 8) > 0)
    _assert_raises(ValueError, addr, torch.zeros(2, 8))
    _assert_raises(ValueError, addr, torch.zeros(2, 3, 7))
    _assert_raises(ValueError, addr, torch.empty(0, 3, 8))
    _assert_raises(ValueError, addr, torch.empty(2, 0, 8))
    _assert_raises(ValueError, addr, torch.empty(2, 3, 8, device="meta"))


if __name__ == "__main__":
    test_causal_address_slow_loop_pairing_short_and_gradcheck()
    test_none_free_sharp1_matches_inside_and_seed_invariance()
    test_copy_init_independence_and_free_init()
    test_algebraic_sites_address_sharp_and_token_no_pos()
    test_causality_overrides_bf16_and_gradcheck()
    test_groups_and_invalid_arguments()
    print("All binding tests passed.")
