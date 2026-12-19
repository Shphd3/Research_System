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

from per_layer import PerLayer


def _ref_per_layer_forward(m: PerLayer, x: torch.Tensor):
    """Independent double-precision manual reference forward."""
    B, T = x.shape
    D = m.dim
    H = m.heads
    d_h = D // H
    E = m.experts
    L = m.depth
    k_top = m.topk

    h0 = m.tok_emb(x) + m.pos_emb[:T].unsqueeze(0)
    h = h0

    causal_mask = torch.triu(
        torch.full((T, T), float("-inf"), dtype=h.dtype, device=h.device), diagonal=1
    )

    aux_list = []
    loads_list = []
    weights_list = []
    scores_list = []
    values_list = []

    for l_idx in range(L):
        layer = m.layers[l_idx]
        qk_in = layer.norm1(h)
        v_in = layer.norm1(h0) if (m.lexical and l_idx == L - 1) else qk_in

        q = layer.attn.q_proj(qk_in)
        k = layer.attn.k_proj(qk_in)
        v = layer.attn.v_proj(v_in)

        qh = q.reshape(B, T, H, d_h).transpose(1, 2)
        kh = k.reshape(B, T, H, d_h).transpose(1, 2)
        vh = v.reshape(B, T, H, d_h).transpose(1, 2)
        att = torch.softmax(
            torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(d_h) + causal_mask,
            dim=-1,
        )
        y = torch.matmul(att, vh).transpose(1, 2).reshape(B, T, D)
        h = h + layer.attn.o_proj(y)

        X = layer.norm2(h)
        scores = F.linear(X, layer.router.weight)
        probs = F.softmax(scores, dim=-1)
        p = probs.mean(dim=(0, 1))

        sel_logits = scores + m.balance_bias[l_idx] if m.balance == "bal" else scores
        top_idx = torch.topk(sel_logits, k=k_top, dim=-1, largest=True, sorted=False).indices

        # Unbiased softmax over selected indices
        w = torch.zeros_like(scores)
        load_counts = torch.zeros(E, dtype=scores.dtype, device=scores.device)
        for bi in range(B):
            for ti in range(T):
                chosen = top_idx[bi, ti]
                raw_z = scores[bi, ti, chosen]
                renorm = F.softmax(raw_z, dim=-1)
                w[bi, ti, chosen] = renorm
                for idx_e in chosen.tolist():
                    load_counts[idx_e] += 1.0
        loads_l = load_counts / float(B * T * k_top)
        aux_l = float(E) * (loads_l * p).sum()

        moe_out = torch.zeros_like(X)
        for e in range(E):
            he = F.gelu(torch.matmul(X, layer.expert_w1[e]))
            ye = torch.matmul(he, layer.expert_w2[e])
            moe_out = moe_out + w[..., e : e + 1] * ye
        h = h + moe_out

        aux_list.append(aux_l)
        loads_list.append(loads_l)
        weights_list.append(w)
        scores_list.append(scores)
        values_list.append(v)

    logits = m.lm_head(m.final_norm(h))
    return {
        "logits": logits,
        "aux": torch.stack(aux_list).mean(),
        "loads": torch.stack(loads_list, dim=0),
        "weights": torch.stack(weights_list, dim=2),
        "scores": torch.stack(scores_list, dim=2),
        "values": torch.stack(values_list, dim=2),
    }


def test_shapes_attributes_groups_and_paired_init():
    base_kw = dict(vocab=23, dim=16, heads=4, span=12, experts=4, hidden=20, depth=3)

    # Paired initialization: all 6 (balance, lexical) combos share identical parameter draws
    models = {}
    for bal in ("raw", "aux", "bal"):
        for lex in (False, True):
            torch.manual_seed(101)
            models[(bal, lex)] = PerLayer(**base_kw, balance=bal, lexical=lex)

    ref_m = models[("raw", False)]
    ref_params = dict(ref_m.named_parameters())

    # Required host attributes
    for attr in (
        "tok_emb", "pos_emb", "lm_head", "final_norm",
        "dim", "heads", "experts", "hidden", "depth", "topk", "span", "vocab", "balance",
    ):
        assert hasattr(ref_m, attr)
    assert ref_m.lm_head.weight is not ref_m.tok_emb.weight

    for (bal, lex), m in models.items():
        cur_params = dict(m.named_parameters())
        assert list(cur_params.keys()) == list(ref_params.keys())
        for name, p in cur_params.items():
            assert torch.equal(p, ref_params[name])
        if bal == "bal":
            assert "balance_bias" in m.state_dict()
            assert m.balance_bias.shape == (3, 4)
            assert torch.equal(m.balance_bias, torch.zeros(3, 4))
        else:
            assert "balance_bias" not in m.state_dict()

        # Groups: exact 5 mutually exclusive groups covering all parameters, no cross-layer sharing
        g = m.groups()
        assert set(g.keys()) == {"qk", "vo", "experts", "router", "rest"}
        assert len(g["qk"]) == 2 * 3
        assert len(g["vo"]) == 2 * 3
        assert len(g["experts"]) == 2 * 3
        assert len(g["router"]) == 3
        assert len(g["rest"]) == 2 * 3 + 4
        seen = set()
        for plist in g.values():
            for p in plist:
                assert isinstance(p, nn.Parameter) and id(p) not in seen
                seen.add(id(p))
        assert seen == {id(p) for p in m.parameters()}

    # Output keys, shapes, last=True, and trace invariance
    torch.manual_seed(7)
    x = torch.randint(0, 23, (2, 9), dtype=torch.int64)
    out = ref_m(x, last=False, trace=False)
    out_tr = ref_m(x, last=False, trace=True)
    out_last = ref_m(x, last=True, trace=True)

    assert set(out.keys()) == {"logits", "aux", "loads"}
    assert set(out_tr.keys()) == {"logits", "aux", "loads", "weights", "scores", "values", "fine", "context", "q_input", "k_input"}
    for k in ("fine", "context", "q_input", "k_input"):
        assert out_tr[k].shape == (2, 9, 16)
    assert out["logits"].shape == (2, 9, 23)
    assert out["aux"].ndim == 0
    assert out["loads"].shape == (3, 4)
    assert out_tr["weights"].shape == (2, 9, 3, 4)
    assert out_tr["scores"].shape == (2, 9, 3, 4)
    assert out_tr["values"].shape == (2, 9, 3, 16)
    assert out_last["logits"].shape == (2, 23)

    for k in ("logits", "aux", "loads"):
        torch.testing.assert_close(out_tr[k], out[k], rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_last["logits"], out["logits"][:, -1, :], rtol=1e-6, atol=1e-6)


def test_independent_layer_reference_loads_unbiased_renorm_and_grads():
    torch.manual_seed(31)
    B, T = 2, 6
    x = torch.randint(0, 17, (B, T), dtype=torch.int64)

    for lex in (False, True):
        torch.manual_seed(37)
        m = PerLayer(
            vocab=17, dim=12, heads=3, span=10, experts=4, hidden=14,
            depth=3, balance="bal", lexical=lex,
        ).double()
        # Inject strong per-layer balance bias so top-2 selection flips on multiple tokens
        with torch.no_grad():
            m.balance_bias.copy_(
                torch.tensor(
                    [
                        [1.5, -1.5, 0.5, -0.5],
                        [-1.0, 2.0, -1.0, 0.0],
                        [0.0, -2.0, 1.0, 1.0],
                    ],
                    dtype=torch.float64,
                )
            )

        out = m(x, last=False, trace=True)
        ref = _ref_per_layer_forward(m, x)
        for k in ("logits", "aux", "loads", "weights", "scores", "values"):
            torch.testing.assert_close(out[k], ref[k], rtol=1e-12, atol=1e-12)

        # Verify unbiased renormalization inside selected set explicitly
        w = out["weights"]
        s = out["scores"]
        assert ((w > 0).sum(dim=-1) == 2).all()
        torch.testing.assert_close(w.sum(dim=-1), torch.ones(B, T, 3, dtype=torch.float64), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["loads"].sum(dim=-1), torch.ones(3, dtype=torch.float64), rtol=1e-12, atol=1e-12)
        # Confirm bias actually altered selection relative to unbiased scores on at least one (b,t,l)
        biased_top = torch.topk(s + m.balance_bias.view(1, 1, 3, 4), k=2, dim=-1).indices
        unbiased_top = torch.topk(s, k=2, dim=-1).indices
        assert not torch.equal(biased_top.sort(dim=-1).values, unbiased_top.sort(dim=-1).values)
        # Active weights equal softmax of raw scores (NOT biased scores)
        chosen_raw = torch.gather(s, dim=-1, index=biased_top)
        chosen_w = torch.gather(w, dim=-1, index=biased_top)
        torch.testing.assert_close(chosen_w, F.softmax(chosen_raw, dim=-1), rtol=1e-12, atol=1e-12)

        # Per-layer gradient & directional finite-difference check across all parameters
        m.zero_grad(set_to_none=True)
        loss = out["logits"].square().mean() + 0.1 * out["aux"]
        loss.backward()
        for p in m.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert p.grad.abs().max().item() > 0.0

        dirs = [torch.randn_like(p) for p in m.parameters()]
        analytic = sum((p.grad * d).sum() for p, d in zip(m.parameters(), dirs))
        eps = 1e-6
        with torch.no_grad():
            for p, d in zip(m.parameters(), dirs):
                p.add_(d, alpha=eps)
            o_p = m(x)
            loss_p = o_p["logits"].square().mean() + 0.1 * o_p["aux"]
            for p, d in zip(m.parameters(), dirs):
                p.add_(d, alpha=-2.0 * eps)
            o_m = m(x)
            loss_m = o_m["logits"].square().mean() + 0.1 * o_m["aux"]
            for p, d in zip(m.parameters(), dirs):
                p.add_(d, alpha=eps)
        numeric = (loss_p - loss_m) / (2.0 * eps)
        torch.testing.assert_close(analytic, numeric, rtol=1e-5, atol=1e-5)

    # CPU BF16 autocast check: router/aux/loads stay float32, all grads finite
    torch.manual_seed(41)
    m_bf = PerLayer(vocab=17, dim=16, heads=4, span=10, experts=4, hidden=16, depth=2, balance="bal", lexical=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        o_bf = m_bf(x, trace=True)
        loss_bf = o_bf["logits"].float().square().mean() + 0.1 * o_bf["aux"]
    assert o_bf["aux"].dtype == torch.float32
    assert o_bf["loads"].dtype == torch.float32
    assert o_bf["scores"].dtype == torch.float32
    loss_bf.backward()
    for p in m_bf.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_causality_future_changes_and_backward_isolation():
    torch.manual_seed(53)
    B, T_full = 2, 10
    x = torch.randint(0, 21, (B, T_full), dtype=torch.int64)

    for lex in (False, True):
        torch.manual_seed(59)
        m = PerLayer(
            vocab=21, dim=16, heads=4, span=12, experts=4, hidden=16,
            depth=3, balance="raw", lexical=lex,
        ).double()
        out_full = m(x, trace=True)

        for t1 in (1, 2, 5, 8):
            out_pre = m(x[:, :t1], trace=True)
            for k in ("logits", "weights", "scores", "values"):
                torch.testing.assert_close(out_pre[k], out_full[k][:, :t1], rtol=1e-11, atol=1e-11)

            x_pert = x.clone()
            x_pert[:, t1:] = (x_pert[:, t1:] + 7) % 21
            out_pert = m(x_pert, trace=True)
            for k in ("logits", "weights", "scores", "values"):
                torch.testing.assert_close(out_pert[k][:, :t1], out_full[k][:, :t1], rtol=1e-11, atol=1e-11)

        # Backward causality: loss on prefix gives strictly zero grad to suffix token embeddings
        x_disj = torch.tensor([[0, 1, 2, 3, 10, 11, 12, 13, 14, 15]], dtype=torch.int64)
        m.zero_grad(set_to_none=True)
        m(x_disj)["logits"][:, :4].square().sum().backward()
        assert torch.equal(
            m.tok_emb.weight.grad[10:16],
            torch.zeros_like(m.tok_emb.weight.grad[10:16]),
        )


def test_three_balance_modes_and_update_balance():
    kw = dict(vocab=19, dim=16, heads=4, span=10, experts=4, hidden=16, depth=3)
    torch.manual_seed(71)
    m_raw = PerLayer(**kw, balance="raw")
    torch.manual_seed(71)
    m_aux = PerLayer(**kw, balance="aux")
    torch.manual_seed(71)
    m_bal = PerLayer(**kw, balance="bal")

    x = torch.randint(0, 19, (2, 7), dtype=torch.int64)
    o_raw = m_raw(x)
    o_aux = m_aux(x)
    o_bal = m_bal(x)

    # All three agree at init (balance_bias == 0) and forward never mutates balance_bias
    for k in ("logits", "aux", "loads"):
        torch.testing.assert_close(o_raw[k], o_aux[k], rtol=0.0, atol=0.0)
        torch.testing.assert_close(o_raw[k], o_bal[k], rtol=0.0, atol=0.0)
    assert torch.equal(m_bal.balance_bias, torch.zeros(3, 4))

    fake_loads = torch.tensor(
        [
            [0.50, 0.25, 0.15, 0.10],  # sign(0.25 - l) = [-1, 0, +1, +1], mean=+0.25
            [0.05, 0.05, 0.45, 0.45],  # sign = [+1, +1, -1, -1], mean=0
            [0.25, 0.25, 0.25, 0.25],  # sign = [0, 0, 0, 0], mean=0
        ],
        dtype=torch.float32,
    )

    # raw and aux do not change on update_balance
    m_raw.update_balance(fake_loads)
    m_aux.update_balance(fake_loads)
    assert "balance_bias" not in m_raw.state_dict()
    assert "balance_bias" not in m_aux.state_dict()
    torch.testing.assert_close(m_raw(x)["logits"], o_raw["logits"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(m_aux(x)["logits"], o_aux["logits"], rtol=0.0, atol=0.0)

    # bal updates each layer independently and centers within each layer
    m_bal.update_balance(fake_loads)
    expected_bias = torch.tensor(
        [
            [-0.00125, -0.00025, 0.00075, 0.00075],
            [0.001, 0.001, -0.001, -0.001],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(m_bal.balance_bias, expected_bias, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        m_bal.balance_bias.mean(dim=-1), torch.zeros(3), rtol=0.0, atol=1e-7
    )


def test_lexical_matches_standard_weights_and_preserves_first_L_minus_1_layers():
    kw = dict(vocab=19, dim=16, heads=4, span=12, experts=4, hidden=16, depth=3, balance="raw")
    torch.manual_seed(83)
    m_std = PerLayer(**kw, lexical=False).double()
    torch.manual_seed(83)
    m_lex = PerLayer(**kw, lexical=True).double()

    for name in m_std.state_dict():
        assert torch.equal(m_std.state_dict()[name], m_lex.state_dict()[name])

    x = torch.randint(0, 19, (2, 8), dtype=torch.int64)
    o_std = m_std(x, trace=True)
    o_lex = m_lex(x, trace=True)

    # First L-1 layers are bitwise identical
    for k in ("values", "scores", "weights"):
        torch.testing.assert_close(o_lex[k][:, :, :-1, :], o_std[k][:, :, :-1, :], rtol=0.0, atol=0.0)
    torch.testing.assert_close(o_lex["loads"][:-1], o_std["loads"][:-1], rtol=0.0, atol=0.0)

    # Last layer V uses last_layer.norm1(h0)
    h0 = m_lex.tok_emb(x) + m_lex.pos_emb[:8].unsqueeze(0)
    last_layer = m_lex.layers[-1]
    expected_v_last = last_layer.attn.v_proj(last_layer.norm1(h0))
    torch.testing.assert_close(o_lex["values"][:, :, -1, :], expected_v_last, rtol=1e-12, atol=1e-12)
    assert not torch.allclose(o_lex["values"][:, :, -1, :], o_std["values"][:, :, -1, :])
    assert not torch.allclose(o_lex["logits"], o_std["logits"])


def test_contract_rejections():
    kw = dict(vocab=19, dim=16, heads=4, span=12, experts=4, hidden=16, depth=2, balance="raw")
    with pytest.raises(ValueError):
        PerLayer(**{**kw, "depth": 1})
    with pytest.raises(ValueError):
        PerLayer(**{**kw, "route": "nested"})
    with pytest.raises(ValueError):
        PerLayer(**{**kw, "topk": 1})
    with pytest.raises(ValueError):
        PerLayer(**{**kw, "experts": 2})
    with pytest.raises(ValueError):
        PerLayer(**{**kw, "balance": "other"})
    with pytest.raises(ValueError):
        PerLayer(**{**kw, "dim": 14})

    m = PerLayer(**kw)
    with pytest.raises(ValueError):
        m.update_balance(torch.zeros(4))


if __name__ == "__main__":
    test_shapes_attributes_groups_and_paired_init()
    test_independent_layer_reference_loads_unbiased_renorm_and_grads()
    test_causality_future_changes_and_backward_isolation()
    test_three_balance_modes_and_update_balance()
    test_lexical_matches_standard_weights_and_preserves_first_L_minus_1_layers()
    test_contract_rejections()
    print("All per_layer tests passed.")
