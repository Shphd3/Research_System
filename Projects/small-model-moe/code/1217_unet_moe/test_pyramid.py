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

import pyramid
from pyramid import Pyramid


def _assert_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} to be raised, but nothing was raised")


def test_suffix_invisibility_and_coarse_block_boundaries():
    torch.manual_seed(7)
    configs = [
        dict(
            trunk="unet",
            qk="coarse",
            vo="fine",
            route="product",
            feature="sparse",
            balance="bal",
        ),
        dict(
            trunk="unet",
            qk="local",
            vo="coarse",
            route="nested",
            feature="wide",
            balance="raw",
        ),
        dict(
            trunk="unet",
            qk="fine",
            vo="local",
            route="coarse",
            feature="fixed",
            balance="aux",
        ),
        dict(
            trunk="stack",
            qk="coarse",
            vo="fine",
            route="self",
            feature="plain",
            balance="raw",
        ),
    ]

    B, T_full = 2, 11  # Not divisible by stride=4 -> 2 complete blocks + 1 incomplete
    x = torch.randint(0, 23, (B, T_full), dtype=torch.int64)

    for cfg in configs:
        torch.manual_seed(11)
        model = Pyramid(
            vocab=23,
            dim=16,
            heads=4,
            span=15,
            stride=4,
            window=3,
            experts=4,
            hidden=16,
            depth=2,
            topk=2,
            **cfg,
        ).double()

        out_full = model(x, trace=True)

        # Check coarse block alignment & unread trailing incomplete block in unet
        if cfg["trunk"] == "unet":
            C = out_full["coarse"]
            # t = 0, 1, 2: (t+1)//4 - 1 < 0 -> strictly zero
            assert torch.equal(C[:, :3], torch.zeros_like(C[:, :3]))
            # t = 3, 4, 5, 6: all read G[0]
            for t in (4, 5, 6):
                torch.testing.assert_close(C[:, t], C[:, 3], rtol=0.0, atol=0.0)
            # t = 7, 8, 9, 10: all read G[1] (incomplete block 2 covering t=8..10 is unread)
            for t in (8, 9, 10):
                torch.testing.assert_close(C[:, t], C[:, 7], rtol=0.0, atol=0.0)
            # U-skip merge alignment
            torch.testing.assert_close(
                out_full["merged"],
                (out_full["fine"] + out_full["coarse"]) / math.sqrt(2.0),
                rtol=1e-12,
                atol=1e-12,
            )
        else:
            torch.testing.assert_close(
                out_full["merged"], out_full["coarse"], rtol=0.0, atol=0.0
            )

        # Prefix truncation and suffix perturbation across sub-block, exact-block, and incomplete-block boundaries
        for t1 in (1, 3, 4, 5, 7, 8, 9, 10):
            out_pre = model(x[:, :t1], trace=True)
            for key in ("logits", "fine", "coarse", "merged", "attention", "weights"):
                torch.testing.assert_close(
                    out_pre[key], out_full[key][:, :t1], rtol=1e-11, atol=1e-11
                )

            x_pert = x.clone()
            x_pert[:, t1:] = (x_pert[:, t1:] + 7) % 23
            out_pert = model(x_pert, trace=True)
            for key in ("logits", "fine", "coarse", "merged", "attention", "weights"):
                torch.testing.assert_close(
                    out_pert[key][:, :t1], out_full[key][:, :t1], rtol=1e-11, atol=1e-11
                )

        # Backward causality: loss on prefix [:4] gives zero gradient on tokens appearing only in [4:]
        x_disjoint = torch.tensor(
            [[0, 1, 2, 3, 10, 11, 12, 13, 14, 15, 16]], dtype=torch.int64
        )
        model.zero_grad(set_to_none=True)
        out_d = model(x_disjoint, trace=False)
        out_d["logits"][:, :4].square().sum().backward()
        assert torch.equal(
            model.tok_emb.weight.grad[10:17],
            torch.zeros_like(model.tok_emb.weight.grad[10:17]),
        )

    # Local window causality check: with window=3, fine[:, 3] cannot see x[:, 0] in unet
    torch.manual_seed(13)
    m_unet = Pyramid(vocab=20, dim=16, heads=4, span=10, stride=4, window=3, trunk="unet").double()
    m_stack = Pyramid(vocab=20, dim=16, heads=4, span=10, stride=4, window=3, trunk="stack").double()
    x1 = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int64)
    x2 = x1.clone()
    x2[0, 0] = 17
    f1_u = m_unet(x1, trace=True)["fine"]
    f2_u = m_unet(x2, trace=True)["fine"]
    torch.testing.assert_close(f1_u[:, 3:], f2_u[:, 3:], rtol=1e-12, atol=1e-12)
    assert not torch.allclose(f1_u[:, :3], f2_u[:, :3])

    f1_s = m_stack(x1, trace=True)["fine"]
    f2_s = m_stack(x2, trace=True)["fine"]
    assert not torch.allclose(f1_s[:, 3:], f2_s[:, 3:])


def test_last_flag_trace_invariance_and_conditioning_gates():
    torch.manual_seed(19)
    model = Pyramid(
        vocab=29,
        dim=24,
        heads=4,
        span=16,
        stride=4,
        window=4,
        experts=4,
        hidden=24,
        qk="coarse",
        vo="fine",
        route="nested",
        feature="wide",
    ).double()
    x = torch.randint(0, 29, (2, 10), dtype=torch.int64)

    out_plain = model(x, last=False, trace=False)
    out_trace = model(x, last=False, trace=True)
    out_last = model(x, last=True, trace=False)

    assert set(out_plain.keys()) == {"logits", "aux", "loads"}
    assert set(out_trace.keys()) == {
        "logits",
        "aux",
        "loads",
        "fine",
        "coarse",
        "merged",
        "attention",
        "weights",
    }
    assert out_plain["logits"].shape == (2, 10, 29)
    assert out_last["logits"].shape == (2, 29)

    torch.testing.assert_close(out_trace["logits"], out_plain["logits"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_trace["aux"], out_plain["aux"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_trace["loads"], out_plain["loads"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        out_last["logits"], out_plain["logits"][:, -1, :], rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(out_last["aux"], out_plain["aux"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_last["loads"], out_plain["loads"], rtol=0.0, atol=0.0)

    # Zero-initialized qk_cond / vo_cond gives gate 1+tanh(0)=1 -> identical to base
    torch.manual_seed(23)
    m_base = Pyramid(vocab=19, dim=16, heads=4, span=12, qk="base", vo="base").double()
    torch.manual_seed(23)
    m_cond = Pyramid(vocab=19, dim=16, heads=4, span=12, qk="coarse", vo="fine").double()
    with torch.no_grad():
        m_cond.qk_cond.weight.zero_()
        m_cond.vo_cond.weight.zero_()
        m_cond.router_out.weight.copy_(m_base.router_out.weight)
    x_s = torch.randint(0, 19, (2, 9), dtype=torch.int64)
    torch.testing.assert_close(
        m_cond(x_s)["logits"], m_base(x_s)["logits"], rtol=1e-12, atol=1e-12
    )

    # Verify VO second-half gate is applied BEFORE o_proj (not after o_proj)
    with torch.no_grad():
        # Set first half of vo_cond (gv) to 0 -> gv=1, second half (go) non-uniform
        m_cond.vo_cond.weight[:16].zero_()
        m_cond.vo_cond.weight[16:].normal_(0.0, 0.5)
        out_c = m_cond(x_s, trace=True)
        M = out_c["merged"]
        F_seq = out_c["fine"]
        s_vo = pyramid._rms_norm_no_param(F_seq)
        go = 1.0 + torch.tanh(m_cond.vo_cond(s_vo)).chunk(2, dim=-1)[1]
        x_norm = m_cond.dec_attn_norm(M)
        q = m_cond.dec_attn.q_proj(x_norm).reshape(2, 9, 4, 4).transpose(1, 2)
        k = m_cond.dec_attn.k_proj(x_norm).reshape(2, 9, 4, 4).transpose(1, 2)
        v = m_cond.dec_attn.v_proj(x_norm).reshape(2, 9, 4, 4).transpose(1, 2)
        sdpa_cat = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(2, 9, 16)
        expected_pre_o = M + m_cond.dec_attn.o_proj(sdpa_cat * go)
        wrong_post_o = M + m_cond.dec_attn.o_proj(sdpa_cat) * go
        torch.testing.assert_close(out_c["attention"], expected_pre_o, rtol=1e-12, atol=1e-12)
        assert not torch.allclose(out_c["attention"], wrong_post_o)


def test_topk_loads_aux_and_balance_updates():
    x = torch.randint(0, 21, (3, 9), dtype=torch.int64)

    for experts, topk in ((4, 2), (5, 1), (3, 3)):
        torch.manual_seed(31)
        m = Pyramid(
            vocab=21, dim=16, heads=4, span=12, experts=experts, hidden=16, topk=topk
        ).double()
        out = m(x, trace=True)
        w = out["weights"]
        loads = out["loads"]
        aux = out["aux"]

        assert w.shape == (3, 9, experts)
        assert loads.shape == (experts,)
        assert aux.ndim == 0
        assert torch.equal((w > 0).sum(dim=-1), torch.full((3, 9), topk, dtype=torch.int64))
        torch.testing.assert_close(
            w.sum(dim=-1), torch.ones(3, 9, dtype=torch.float64), rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            loads.sum(), torch.tensor(1.0, dtype=torch.float64), rtol=1e-12, atol=1e-12
        )
        expected_loads = (w > 0).to(torch.float64).sum(dim=(0, 1)) / float(3 * 9 * topk)
        torch.testing.assert_close(loads, expected_loads, rtol=1e-12, atol=1e-12)

    # Compare raw, aux, bal with identical seed
    models = {}
    for bal in ("raw", "aux", "bal"):
        torch.manual_seed(37)
        models[bal] = Pyramid(
            vocab=21, dim=16, heads=4, span=12, experts=4, hidden=16, balance=bal, topk=2
        ).double()

    o_raw = models["raw"](x, trace=True)
    o_aux = models["aux"](x, trace=True)
    o_bal = models["bal"](x, trace=True)
    for k in ("logits", "aux", "loads", "weights"):
        torch.testing.assert_close(o_raw[k], o_aux[k], rtol=0.0, atol=0.0)
        torch.testing.assert_close(o_raw[k], o_bal[k], rtol=0.0, atol=0.0)

    # forward does not mutate balance_bias
    assert torch.equal(models["bal"].balance_bias, torch.zeros(4, dtype=torch.float64))

    # update_balance on raw and aux is a no-op
    custom_loads = torch.tensor([0.5, 0.25, 0.15, 0.10], dtype=torch.float64)
    models["raw"].update_balance(custom_loads)
    models["aux"].update_balance(custom_loads)
    torch.testing.assert_close(models["raw"](x)["logits"], o_raw["logits"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(models["aux"](x)["logits"], o_aux["logits"], rtol=0.0, atol=0.0)

    # update_balance on bal applies 0.001 * sign(1/E - loads) then subtracts mean
    models["bal"].update_balance(custom_loads)
    raw_delta = 0.001 * torch.sign(0.25 - custom_loads)
    expected_bias = raw_delta - raw_delta.mean()
    torch.testing.assert_close(
        models["bal"].balance_bias, expected_bias, rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        models["bal"].balance_bias.mean(),
        torch.tensor(0.0, dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )

    # Large balance_bias forces selection of {0, 1}, but weights remain softmax of UNBIASED logits
    with torch.no_grad():
        models["bal"].balance_bias.copy_(
            torch.tensor([50.0, 40.0, -45.0, -45.0], dtype=torch.float64)
        )
        out_b = models["bal"](x, trace=True)
        w_b = out_b["weights"]
        assert torch.equal(w_b[..., 2:], torch.zeros_like(w_b[..., 2:]))
        # Compute unbiased router logits directly
        X = models["bal"].dec_moe_norm(out_b["attention"])
        unbiased_logits = F.linear(X, models["bal"].router_out.weight)
        expected_w01 = F.softmax(unbiased_logits[..., :2], dim=-1)
        torch.testing.assert_close(w_b[..., :2], expected_w01, rtol=1e-12, atol=1e-12)


def test_override_identity_and_intervention():
    torch.manual_seed(41)
    model = Pyramid(
        vocab=23,
        dim=16,
        heads=4,
        span=14,
        stride=4,
        window=4,
        experts=4,
        hidden=16,
        qk="coarse",
        vo="coarse",
        route="product",
    ).double()
    x = torch.randint(0, 23, (2, 10), dtype=torch.int64)

    out = model(x, trace=True)
    out_c = model(x, trace=True, override={"coarse": out["coarse"]})
    out_w = model(x, trace=True, override={"weights": out["weights"]})
    out_cw = model(
        x, trace=True, override={"coarse": out["coarse"], "weights": out["weights"]}
    )

    for cand in (out_c, out_w, out_cw):
        for k in ("logits", "aux", "loads", "fine", "coarse", "merged", "attention", "weights"):
            torch.testing.assert_close(cand[k], out[k], rtol=0.0, atol=0.0)

    # Non-trivial intervention changes logits
    out_zero_c = model(
        x, trace=True, override={"coarse": torch.zeros_like(out["coarse"])}
    )
    assert not torch.allclose(out_zero_c["logits"][:, 3:], out["logits"][:, 3:])

    custom_w = torch.zeros_like(out["weights"])
    custom_w[..., 0] = 1.0
    out_one_e = model(x, trace=True, override={"weights": custom_w})
    torch.testing.assert_close(out_one_e["weights"], custom_w, rtol=0.0, atol=0.0)
    assert not torch.allclose(out_one_e["logits"], out["logits"])


def test_precision_bf16_autocast_and_double_grad():
    torch.manual_seed(47)
    x = torch.randint(0, 19, (2, 9), dtype=torch.int64)

    # 1) BF16 CPU autocast with FP32 model: router stays FP32, backward finite
    m_fp32 = Pyramid(
        vocab=19,
        dim=16,
        heads=4,
        span=12,
        stride=4,
        window=4,
        experts=4,
        hidden=16,
        qk="coarse",
        vo="fine",
        route="nested",
        feature="sparse",
        balance="bal",
    )
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_ac = m_fp32(x, trace=True)
        loss = out_ac["logits"].float().square().mean() + 0.1 * out_ac["aux"]
    loss.backward()

    assert out_ac["aux"].dtype == torch.float32
    assert out_ac["loads"].dtype == torch.float32
    assert out_ac["weights"].dtype == torch.float32
    assert torch.isfinite(out_ac["logits"]).all()
    assert torch.isfinite(out_ac["aux"])
    for p in m_fp32.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()

    # 2) Double precision gradcheck via override['coarse'] and continuous parameters
    torch.manual_seed(53)
    m_f64 = Pyramid(
        vocab=11,
        dim=8,
        heads=2,
        span=6,
        stride=2,
        window=3,
        experts=3,
        hidden=8,
        qk="coarse",
        vo="local",
        route="product",
        feature="plain",
        topk=2,
    ).double()
    x_small = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.int64)
    out64 = m_f64(x_small, trace=True)
    for k in ("logits", "aux", "loads", "fine", "coarse", "merged", "attention", "weights"):
        assert out64[k].dtype == torch.float64

    c_var = torch.randn_like(out64["coarse"], requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda c_: (
            m_f64(x_small, override={"coarse": c_})["logits"],
            m_f64(x_small, override={"coarse": c_})["aux"],
        ),
        (c_var,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # Check gradients flow to every trainable parameter & fixed feature stays frozen,
    # using dim=24 (4*dim=96, ~48 ReLU positives > 32) so sparse/fixed genuinely cap at Top-32.
    out_by_feat = {}
    for feat in ("plain", "wide", "sparse", "fixed"):
        torch.manual_seed(59)
        mf = Pyramid(
            vocab=13,
            dim=24,
            heads=4,
            span=8,
            stride=3,
            window=3,
            experts=4,
            hidden=24,
            qk="fine",
            vo="coarse",
            route="nested",
            feature=feat,
            topk=2,
        ).double()
        x_f = torch.randint(0, 13, (2, 7), dtype=torch.int64)
        out_f = mf(x_f, trace=True)
        out_by_feat[feat] = out_f["logits"].detach().clone()
        (out_f["logits"].square().mean() + 0.1 * out_f["aux"]).backward()
        for name, p in mf.named_parameters():
            if feat == "fixed" and name == "router_in.weight":
                assert not p.requires_grad
                assert p.grad is None
            else:
                assert p.requires_grad
                assert p.grad is not None and torch.isfinite(p.grad).all()
                assert p.grad.abs().max().item() > 0.0

    # fixed matches sparse forward identically (same seed), and differs from dense wide (4*24=96 > 32)
    torch.testing.assert_close(out_by_feat["fixed"], out_by_feat["sparse"], rtol=0.0, atol=0.0)
    assert not torch.allclose(out_by_feat["sparse"], out_by_feat["wide"])


def test_paired_seed_initialization_and_parameter_groups():
    def _state_params(m: nn.Module):
        return {name: p.detach().clone() for name, p in m.named_parameters()}

    # 1) Same seed -> identical parameters across balance and route modes
    base_kw = dict(vocab=19, dim=16, heads=4, span=12, stride=4, window=4, experts=4, hidden=16)
    torch.manual_seed(101)
    p_ref = _state_params(Pyramid(**base_kw, balance="raw", route="flat"))
    for bal in ("aux", "bal"):
        torch.manual_seed(101)
        p_cur = _state_params(Pyramid(**base_kw, balance=bal, route="flat"))
        assert set(p_cur.keys()) == set(p_ref.keys())
        for k in p_ref:
            assert torch.equal(p_cur[k], p_ref[k])
    for rt in ("coarse", "nested", "product", "self"):
        torch.manual_seed(101)
        p_cur = _state_params(Pyramid(**base_kw, balance="raw", route=rt))
        assert set(p_cur.keys()) == set(p_ref.keys())
        for k in p_ref:
            assert torch.equal(p_cur[k], p_ref[k])

    # 2) Same seed -> identical parameters across qk (local/coarse/fine) and vo (local/coarse/fine)
    torch.manual_seed(103)
    p_qk_ref = _state_params(Pyramid(**base_kw, qk="local", vo="local"))
    for qk_m in ("coarse", "fine"):
        for vo_m in ("coarse", "fine"):
            torch.manual_seed(103)
            p_cur = _state_params(Pyramid(**base_kw, qk=qk_m, vo=vo_m))
            assert set(p_cur.keys()) == set(p_qk_ref.keys())
            for k in p_qk_ref:
                assert torch.equal(p_cur[k], p_qk_ref[k])

    # 3) feature modes initialized AFTER all shared parameters
    torch.manual_seed(107)
    p_plain = _state_params(Pyramid(**base_kw, qk="coarse", vo="fine", feature="plain"))
    torch.manual_seed(107)
    p_wide = _state_params(Pyramid(**base_kw, qk="coarse", vo="fine", feature="wide"))
    torch.manual_seed(107)
    p_sparse = _state_params(Pyramid(**base_kw, qk="coarse", vo="fine", feature="sparse"))
    torch.manual_seed(107)
    p_fixed = _state_params(Pyramid(**base_kw, qk="coarse", vo="fine", feature="fixed"))

    shared_keys = [k for k in p_plain if not k.startswith("router_")]
    for k in shared_keys:
        assert torch.equal(p_plain[k], p_wide[k])
        assert torch.equal(p_plain[k], p_sparse[k])
        assert torch.equal(p_plain[k], p_fixed[k])
    for k in p_wide:
        assert torch.equal(p_wide[k], p_sparse[k])
        assert torch.equal(p_wide[k], p_fixed[k])

    # 4) No unused parameters / buffers registered
    m_stack = Pyramid(**base_kw, trunk="stack", qk="base", vo="base", feature="plain", balance="raw")
    assert not hasattr(m_stack, "pool")
    assert not hasattr(m_stack, "qk_cond")
    assert not hasattr(m_stack, "vo_cond")
    assert not hasattr(m_stack, "router_in")
    assert not hasattr(m_stack, "balance_bias")

    # 5) groups() exact keys, pairwise disjoint, complete coverage across configs
    for cfg in (
        dict(trunk="unet", qk="base", vo="base", feature="plain", balance="raw", depth=1),
        dict(trunk="unet", qk="coarse", vo="fine", feature="fixed", balance="bal", depth=2),
        dict(trunk="stack", qk="local", vo="base", feature="sparse", balance="aux", depth=2),
    ):
        m = Pyramid(**base_kw, **cfg)
        g = m.groups()
        assert set(g.keys()) == {"qk", "vo", "router", "experts", "rest"}
        seen = set()
        for grp_name, plist in g.items():
            assert isinstance(plist, list)
            for p in plist:
                assert isinstance(p, nn.Parameter)
                pid = id(p)
                assert pid not in seen, f"Duplicate parameter in group {grp_name}"
                seen.add(pid)
        all_ids = {id(p) for p in m.parameters()}
        assert seen == all_ids

        # Spot-check membership
        if cfg["qk"] != "base":
            assert id(m.qk_cond.weight) in {id(p) for p in g["qk"]}
        if cfg["vo"] != "base":
            assert id(m.vo_cond.weight) in {id(p) for p in g["vo"]}
        assert id(m.expert_w1) in {id(p) for p in g["experts"]}
        assert id(m.expert_w2) in {id(p) for p in g["experts"]}
        assert id(m.router_out.weight) in {id(p) for p in g["router"]}
        if cfg["feature"] != "plain":
            assert id(m.router_in.weight) in {id(p) for p in g["router"]}
        assert id(m.lm_head.weight) in {id(p) for p in g["rest"]}
        assert id(m.tok_emb.weight) in {id(p) for p in g["rest"]}
        assert id(m.lm_head.weight) != id(m.tok_emb.weight)  # untied


def test_invalid_arguments():
    # Invalid __init__ parameters
    _assert_raises(ValueError, Pyramid, vocab=0)
    _assert_raises(ValueError, Pyramid, dim=15, heads=4)
    _assert_raises(ValueError, Pyramid, heads=0)
    _assert_raises(ValueError, Pyramid, span=0)
    _assert_raises(ValueError, Pyramid, stride=0)
    _assert_raises(ValueError, Pyramid, window=0)
    _assert_raises(ValueError, Pyramid, experts=0)
    _assert_raises(ValueError, Pyramid, hidden=0)
    _assert_raises(ValueError, Pyramid, depth=0)
    _assert_raises(ValueError, Pyramid, experts=4, topk=0)
    _assert_raises(ValueError, Pyramid, experts=4, topk=5)
    _assert_raises(TypeError, Pyramid, dim=True)
    _assert_raises(TypeError, Pyramid, topk=True)
    _assert_raises(ValueError, Pyramid, balance="bad")
    _assert_raises(ValueError, Pyramid, route="bad")
    _assert_raises(ValueError, Pyramid, qk="bad")
    _assert_raises(ValueError, Pyramid, vo="bad")
    _assert_raises(ValueError, Pyramid, trunk="bad")
    _assert_raises(ValueError, Pyramid, feature="bad")
    _assert_raises(TypeError, Pyramid, trunk=123)

    # Invalid forward inputs
    m = Pyramid(vocab=17, dim=16, heads=4, span=8, experts=4, hidden=16, balance="bal")
    x = torch.randint(0, 17, (2, 5), dtype=torch.int64)
    _assert_raises(TypeError, m, x.tolist())
    _assert_raises(TypeError, m, x.float())
    _assert_raises(TypeError, m, x > 0)
    _assert_raises(ValueError, m, x[0])
    _assert_raises(ValueError, m, torch.empty(0, 5, dtype=torch.int64))
    _assert_raises(ValueError, m, torch.empty(2, 0, dtype=torch.int64))
    _assert_raises(ValueError, m, torch.randint(0, 17, (2, 9), dtype=torch.int64))
    _assert_raises(ValueError, m, torch.empty(2, 5, dtype=torch.int64, device="meta"))
    _assert_raises(TypeError, m, x, last=1)
    _assert_raises(TypeError, m, x, trace="yes")

    # Invalid override
    _assert_raises(TypeError, m, x, override=[])
    _assert_raises(ValueError, m, x, override={"unknown": torch.zeros(2, 5, 16)})
    _assert_raises(ValueError, m, x, override={"coarse": torch.zeros(2, 4, 16)})
    _assert_raises(TypeError, m, x, override={"coarse": torch.zeros(2, 5, 16, dtype=torch.int64)})
    _assert_raises(ValueError, m, x, override={"weights": torch.zeros(2, 5, 3)})
    _assert_raises(ValueError, m, x, override={"coarse": torch.empty(2, 5, 16, device="meta")})

    # Invalid update_balance
    _assert_raises(TypeError, m.update_balance, [0.25, 0.25, 0.25, 0.25])
    _assert_raises(TypeError, m.update_balance, torch.ones(4, dtype=torch.int64))
    _assert_raises(ValueError, m.update_balance, torch.ones(5))
    _assert_raises(ValueError, m.update_balance, torch.ones(1, 4))


if __name__ == "__main__":
    test_suffix_invisibility_and_coarse_block_boundaries()
    test_last_flag_trace_invariance_and_conditioning_gates()
    test_topk_loads_aux_and_balance_updates()
    test_override_identity_and_intervention()
    test_precision_bf16_autocast_and_double_grad()
    test_paired_seed_initialization_and_parameter_groups()
    test_invalid_arguments()
    print("All pyramid tests passed.")
