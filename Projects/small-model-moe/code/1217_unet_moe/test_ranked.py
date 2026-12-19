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

from binding import Bound
from pyramid import _rms_norm_no_param
from ranked import Ranked

_ALL_SITES = ("after", "skip", "qk", "vo", "both", "q", "k")


def _assert_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} to be raised, but nothing was raised")


def _manual_causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    read_heads: int,
) -> torch.Tensor:
    """Independent manual causal multi-head attention supporting A != B."""
    B, T, A = q.shape
    B_w = v.shape[2]
    d_qk = A // read_heads
    d_vo = B_w // read_heads

    qh = q.reshape(B, T, read_heads, d_qk).transpose(1, 2)
    kh = k.reshape(B, T, read_heads, d_qk).transpose(1, 2)
    vh = v.reshape(B, T, read_heads, d_vo).transpose(1, 2)

    scores = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(float(d_qk))
    causal_mask = torch.triu(
        torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1
    )
    scores = scores.masked_fill(causal_mask, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    out = torch.matmul(attn, vh)
    return out.transpose(1, 2).reshape(B, T, B_w)


def test_default_matches_bound_bitwise_and_budget_seed_invariance():
    x = torch.randint(0, 21, (2, 9), dtype=torch.int64)
    base_kw = dict(vocab=21, dim=16, heads=4, span=14, stride=4, window=4, experts=4, hidden=16)

    # 1) Default Ranked (read_heads=None, match_width=None) and explicit equal width/heads match Bound bitwise
    for idx, cfg in enumerate(
        (
            dict(site="after", rule="soft", carrier="merged", address="token", match_init="copy", sharp=1.3),
            dict(site="both", rule="sphere", carrier="fine", address="fine", match_init="free", feature="sparse", balance="bal"),
            dict(site="vo", rule="linear", carrier="lexical", address="none", match_init="free", feature="fixed"),
        )
    ):
        seed = 100 + idx
        torch.manual_seed(seed)
        m_b = Bound(**base_kw, **cfg).double()
        torch.manual_seed(seed)
        m_r_def = Ranked(**base_kw, **cfg).double()
        torch.manual_seed(seed)
        m_r_eq = Ranked(**base_kw, **cfg, read_heads=4, match_width=16).double()

        for m_r in (m_r_def, m_r_eq):
            sd_b, sd_r = m_b.state_dict(), m_r.state_dict()
            assert list(sd_r.keys()) == list(sd_b.keys())
            for k in sd_b:
                assert torch.equal(sd_r[k], sd_b[k])

            out_b = m_b(x, trace=True)
            out_r = m_r(x, trace=True)
            assert set(out_r.keys()) == set(out_b.keys())
            for k in out_b:
                torch.testing.assert_close(out_r[k], out_b[k], rtol=0.0, atol=0.0)

        # Gradients also match Bound identically
        (m_b(x)["logits"].square().mean() + 0.1 * m_b(x)["aux"]).backward()
        (m_r_def(x)["logits"].square().mean() + 0.1 * m_r_def(x)["aux"]).backward()
        for (nb, pb), (nr, pr) in zip(m_b.named_parameters(), m_r_def.named_parameters()):
            assert nb == nr
            if not pb.requires_grad:
                assert pb.grad is None and pr.grad is None
            else:
                torch.testing.assert_close(pr.grad, pb.grad, rtol=1e-12, atol=1e-12)

    # 2) Reallocated width preserves total param count and ALL shared trunk/router/expert/address params
    dec_proj_keys = {
        "dec_attn.q_proj.weight",
        "dec_attn.k_proj.weight",
        "dec_attn.v_proj.weight",
        "dec_attn.o_proj.weight",
    }
    for dim, heads, r_heads, m_width in (
        (16, 4, 4, 8),   # A=8 < B=24
        (16, 4, 4, 24),  # A=24 > B=8
        (16, 4, 2, 6),   # read_heads=2 != heads=4, A=6, B=26
        (16, 4, 8, 16),  # A==D, read_heads=8 != heads=4 -> reuses dec_attn init
        (12, 4, 3, 9),   # read_heads=3 does not divide heads=4, A=9, B=15
    ):
        kw = dict(
            vocab=19, dim=dim, heads=heads, span=12, stride=4, window=4,
            experts=4, hidden=dim, address="token", match_init="copy", feature="sparse",
        )
        torch.manual_seed(151)
        m_b = Bound(**kw)
        torch.manual_seed(151)
        m_r = Ranked(**kw, read_heads=r_heads, match_width=m_width)

        # Total parameter count strictly invariant
        assert sum(p.numel() for p in m_r.parameters()) == sum(
            p.numel() for p in m_b.parameters()
        )
        # Pooling / fine / coarse still use original heads
        assert m_r.heads == heads
        assert m_r.pool.out_features == heads

        sd_b, sd_r = m_b.state_dict(), m_r.state_dict()
        assert list(sd_r.keys()) == list(sd_b.keys())
        for k in sd_b:
            if m_width != dim and k in dec_proj_keys:
                continue
            assert torch.equal(sd_r[k], sd_b[k])

        # match_init='copy' copies Q to K independently even when A != D
        assert m_r.dec_attn.k_proj.weight is not m_r.dec_attn.q_proj.weight
        assert torch.equal(m_r.dec_attn.k_proj.weight, m_r.dec_attn.q_proj.weight)
        assert m_r.dec_attn.q_proj.weight.shape == (m_width, dim)
        assert m_r.dec_attn.v_proj.weight.shape == (2 * dim - m_width, dim)
        assert m_r.dec_attn.o_proj.weight.shape == (dim, 2 * dim - m_width)

        # When A == D and read_heads != heads, weights are identical but attention output differs
        if m_width == dim and r_heads != heads:
            x_t = torch.randint(0, 19, (2, 8), dtype=torch.int64)
            assert not torch.allclose(m_r(x_t)["logits"], m_b(x_t)["logits"])


def test_manual_asymmetric_sdpa_all_sites_and_double_gradcheck():
    torch.manual_seed(211)
    B, T = 2, 7
    x = torch.randint(0, 19, (B, T), dtype=torch.int64)

    # 1) Manual SDPA & algebraic check across all 7 sites with A != B and read_heads != heads
    for dim, heads, r_heads, A in ((16, 4, 2, 6), (16, 4, 4, 24), (12, 4, 3, 9)):
        B_w = 2 * dim - A
        gain = 1.2
        sharp = 1.5
        inv_norm = 1.0 / math.sqrt(1.0 + gain * gain)

        for site in _ALL_SITES:
            torch.manual_seed(223)
            m = Ranked(
                vocab=19,
                dim=dim,
                heads=heads,
                span=12,
                stride=4,
                window=4,
                experts=4,
                hidden=dim,
                site=site,
                rule="sphere",
                carrier="fine",
                lag=10,
                address="token",
                gain=gain,
                match_init="copy",
                sharp=sharp,
                read_heads=r_heads,
                match_width=A,
            ).double()

            out_plain = m(x, trace=False)
            out = m(x, trace=True)
            out_last = m(x, last=True)
            for k in ("logits", "aux", "loads"):
                torch.testing.assert_close(out[k], out_plain[k], rtol=0.0, atol=0.0)
            torch.testing.assert_close(
                out_last["logits"], out["logits"][:, -1, :], rtol=1e-12, atol=1e-12
            )

            assert out["q"].shape == (B, T, A)
            assert out["k"].shape == (B, T, A)
            assert out["v"].shape == (B, T, B_w)
            assert out["read"].shape == (B, T, B_w)
            assert out["attention"].shape == (B, T, dim)

            M = out["merged"]
            F_seq = out["fine"]
            delta = out["delta"]
            uq, uk = out["uq"], out["uk"]
            R = F_seq

            if site == "after":
                q_in = m.dec_attn_norm(M)
                k_in = q_in
                v_in = m.dec_attn_norm(R)
            else:
                q_in = m.dec_attn_norm(M + delta) if site in ("qk", "both", "q") else m.dec_attn_norm(M)
                k_in = m.dec_attn_norm(M + delta) if site in ("qk", "both", "k") else m.dec_attn_norm(M)
                v_in = m.dec_attn_norm(R + delta) if site in ("vo", "both") else m.dec_attn_norm(R)

            q_in = (q_in + gain * uq) * inv_norm
            k_in = (k_in + gain * uk) * inv_norm

            exp_q = m.dec_attn.q_proj(q_in) * sharp
            exp_k = m.dec_attn.k_proj(k_in)
            exp_v = m.dec_attn.v_proj(v_in)
            exp_read = _manual_causal_sdpa(exp_q, exp_k, exp_v, r_heads)
            exp_attn = M + m.dec_attn.o_proj(exp_read)
            exp_hout = (exp_attn + delta) if site == "after" else (M + delta + m.dec_attn.o_proj(exp_read))
            exp_logits = m.lm_head(m.final_norm(exp_hout))

            torch.testing.assert_close(out["q"], exp_q, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(out["k"], exp_k, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(out["v"], exp_v, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(out["read"], exp_read, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(out["attention"], exp_attn, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(out["logits"], exp_logits, rtol=1e-12, atol=1e-12)

    # 2) Double-precision gradcheck for A < B and A > B w.r.t. coarse override and all 4 dec_attn projections
    x_s = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    for r_heads, A in ((2, 4), (2, 12)):
        torch.manual_seed(233)
        m64 = Ranked(
            vocab=11,
            dim=8,
            heads=2,
            span=6,
            stride=2,
            window=3,
            experts=3,
            hidden=8,
            site="both",
            rule="sphere",
            carrier="fine",
            lag=5,
            address="fine",
            gain=0.9,
            match_init="copy",
            sharp=1.3,
            read_heads=r_heads,
            match_width=A,
        ).double()

        c_var = torch.randn(1, 4, 8, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda c_: (
                m64(x_s, override={"coarse": c_})["logits"],
                m64(x_s, override={"coarse": c_})["aux"],
            ),
            (c_var,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

        # Verify q_proj, k_proj, v_proj, o_proj gradients via finite differences and independent copy grads
        def _run_with_proj(qw, kw, vw, ow):
            orig = (
                m64.dec_attn.q_proj.weight,
                m64.dec_attn.k_proj.weight,
                m64.dec_attn.v_proj.weight,
                m64.dec_attn.o_proj.weight,
            )
            m64.dec_attn.q_proj._parameters["weight"] = qw
            m64.dec_attn.k_proj._parameters["weight"] = kw
            m64.dec_attn.v_proj._parameters["weight"] = vw
            m64.dec_attn.o_proj._parameters["weight"] = ow
            try:
                return m64(x_s)["logits"]
            finally:
                (
                    m64.dec_attn.q_proj._parameters["weight"],
                    m64.dec_attn.k_proj._parameters["weight"],
                    m64.dec_attn.v_proj._parameters["weight"],
                    m64.dec_attn.o_proj._parameters["weight"],
                ) = orig

        qw = m64.dec_attn.q_proj.weight.detach().clone().requires_grad_(True)
        kw = m64.dec_attn.k_proj.weight.detach().clone().requires_grad_(True)
        vw = m64.dec_attn.v_proj.weight.detach().clone().requires_grad_(True)
        ow = m64.dec_attn.o_proj.weight.detach().clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            _run_with_proj, (qw, kw, vw, ow), eps=1e-6, atol=1e-4, rtol=1e-3
        )

        m64.zero_grad(set_to_none=True)
        m64(x_s)["logits"].square().mean().backward()
        assert not torch.allclose(
            m64.dec_attn.q_proj.weight.grad, m64.dec_attn.k_proj.weight.grad
        )


def test_suffix_invisibility_overrides_groups_and_bf16_autocast():
    torch.manual_seed(307)
    B, T_full = 2, 11
    x = torch.randint(0, 21, (B, T_full), dtype=torch.int64)

    for site, r_heads, A in (("after", 2, 6), ("both", 4, 24), ("vo", 8, 8)):
        torch.manual_seed(311)
        m = Ranked(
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
            carrier="lexical",
            feature="sparse",
            balance="bal",
            lag=12,
            address="token",
            gain=1.1,
            sharp=1.4,
            read_heads=r_heads,
            match_width=A,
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

        # Prefix truncation & suffix perturbation
        for t1 in (1, 3, 4, 7, 8, 10):
            out_pre = m(x[:, :t1], trace=True)
            for k in ("logits", "q", "k", "v", "read", "uq", "uk", "delta"):
                torch.testing.assert_close(
                    out_pre[k], out_full[k][:, :t1], rtol=1e-11, atol=1e-11
                )

            x_p = x.clone()
            x_p[:, t1:] = (x_p[:, t1:] + 5) % 21
            out_p = m(x_p, trace=True)
            for k in ("logits", "q", "k", "v", "read", "uq", "uk", "delta"):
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

    # groups() completeness & membership when A != D
    m_g = Ranked(
        vocab=19, dim=16, heads=4, span=12, experts=4, hidden=16,
        address="fine", feature="fixed", balance="bal", depth=2,
        read_heads=2, match_width=6,
    )
    g = m_g.groups()
    assert set(g.keys()) == {"qk", "vo", "router", "experts", "rest"}
    seen = set()
    for gname, plist in g.items():
        for p in plist:
            assert isinstance(p, nn.Parameter)
            assert id(p) not in seen, f"Duplicate in {gname}"
            seen.add(id(p))
    assert seen == {id(p) for p in m_g.parameters()}
    assert id(m_g.dec_attn.q_proj.weight) in {id(p) for p in g["qk"]}
    assert id(m_g.dec_attn.k_proj.weight) in {id(p) for p in g["qk"]}
    assert id(m_g.address_net.kernels) in {id(p) for p in g["qk"]}
    assert id(m_g.dec_attn.v_proj.weight) in {id(p) for p in g["vo"]}
    assert id(m_g.dec_attn.o_proj.weight) in {id(p) for p in g["vo"]}

    # BF16 CPU autocast forward + backward with A != B and read_heads != heads
    x_bf = torch.randint(0, 19, (2, 9), dtype=torch.int64)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = m_g(x_bf, trace=True)
        loss = out_bf["logits"].float().square().mean() + 0.1 * out_bf["aux"]
    loss.backward()
    assert out_bf["q"].shape == (2, 9, 6)
    assert out_bf["v"].shape == (2, 9, 26)
    assert out_bf["read"].shape == (2, 9, 26)
    assert out_bf["aux"].dtype == torch.float32
    for name, p in m_g.named_parameters():
        if name == "router_in.weight":
            assert not p.requires_grad and p.grad is None
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all()


def test_invalid_dimensions_and_args():
    base_kw = dict(vocab=19, dim=16, heads=4, span=12, stride=4, window=4, experts=4, hidden=16)

    # Invalid read_heads
    _assert_raises(ValueError, Ranked, **base_kw, read_heads=0)
    _assert_raises(ValueError, Ranked, **base_kw, read_heads=-2)
    _assert_raises(TypeError, Ranked, **base_kw, read_heads=True)
    _assert_raises(TypeError, Ranked, **base_kw, read_heads=2.0)

    # Invalid match_width (non-positive, >= 2*dim, bool/float, not divisible)
    _assert_raises(ValueError, Ranked, **base_kw, match_width=0)
    _assert_raises(ValueError, Ranked, **base_kw, match_width=-4)
    _assert_raises(TypeError, Ranked, **base_kw, match_width=True)
    _assert_raises(TypeError, Ranked, **base_kw, match_width=8.0)
    _assert_raises(ValueError, Ranked, **base_kw, match_width=32)  # B_w = 0
    _assert_raises(ValueError, Ranked, **base_kw, match_width=36)  # B_w = -4
    _assert_raises(ValueError, Ranked, **base_kw, read_heads=4, match_width=10)  # A % 4 != 0
    _assert_raises(ValueError, Ranked, **base_kw, read_heads=3, match_width=12)  # B_w = 20, 20 % 3 != 0
    _assert_raises(ValueError, Ranked, **base_kw, read_heads=3)  # A = 16, 16 % 3 != 0

    # Inherited rejections preserved
    _assert_raises(ValueError, Ranked, **base_kw, trunk="stack")
    _assert_raises(ValueError, Ranked, **base_kw, qk="coarse")
    _assert_raises(ValueError, Ranked, **base_kw, vo="fine")


if __name__ == "__main__":
    test_default_matches_bound_bitwise_and_budget_seed_invariance()
    test_manual_asymmetric_sdpa_all_sites_and_double_gradcheck()
    test_suffix_invisibility_overrides_groups_and_bf16_autocast()
    test_invalid_dimensions_and_args()
    print("All ranked tests passed.")
