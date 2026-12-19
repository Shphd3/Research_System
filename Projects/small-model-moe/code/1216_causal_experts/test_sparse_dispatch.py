"""CPU unit tests for token-sparse Top-2 / parallel / chain FFN dispatch."""
from __future__ import annotations

import pytest
import torch

from expert import Predictor
from fair_layers import FairLayers
import sparse_dispatch
from sparse_dispatch import dispatch, enable_sparse

SMALL_KW = dict(vocab=29, dim=32, layers=4, heads=4, span=16, rank=16)


class FairPredictor(FairLayers, Predictor):
    pass


def _sample_x(batch: int, seq_len: int, vocab: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)


@pytest.mark.parametrize("style", ["top", "parallel", "chain"])
@pytest.mark.parametrize("pass_mask", [True, False])
@pytest.mark.parametrize("live_01_only", [False, True])
def test_direct_dispatch_matches_dense_and_counts_exact_rows(
    monkeypatch: pytest.MonkeyPatch,
    style: str,
    pass_mask: bool,
    live_01_only: bool,
) -> None:
    torch.manual_seed(101)
    m_dense = FairPredictor("dense", **SMALL_KW).install_fair(style, "plain", "raw")
    torch.manual_seed(101)
    m_sparse = FairPredictor("dense", **SMALL_KW).install_fair(style, "plain", "raw")

    if live_01_only:
        with torch.no_grad():
            m_dense.fair_live[:, 2:] = False
            m_sparse.fair_live[:, 2:] = False

    bsz, seq_len, dim = 2, 7, SMALL_KW["dim"]
    g_gen = torch.Generator().manual_seed(19)
    x_raw = torch.randn(bsz, seq_len, dim, generator=g_gen)
    upstream = torch.randn(bsz, seq_len, dim, generator=g_gen)

    # Record row counts passed to each _expert call.
    orig_expert = sparse_dispatch._expert
    recorded_rows: list[int] = []

    def _spy_expert(ffn, half, slot, x_sub):
        recorded_rows.append(int(x_sub.shape[0]))
        return orig_expert(ffn, half, slot, x_sub)

    monkeypatch.setattr(sparse_dispatch, "_expert", _spy_expert)

    moe_idx = 0
    layer_idx = m_dense.intra_layers[moe_idx]

    # Dense forward & backward.
    x_d = x_raw.clone().requires_grad_(True)
    out_d, gate_d, sel_d, _ = m_dense._fair_moe_ffn(
        m_dense.blocks[layer_idx].ffn, x_d, x_d, moe_idx
    )
    (out_d * upstream).sum().backward()

    # Sparse forward & backward via direct dispatch() using independent gate tensor.
    x_s = x_raw.clone().requires_grad_(True)
    gate_s_raw, sel_s = m_sparse.route(x_s.detach(), moe_idx)
    gate_s = gate_s_raw.detach().clone().requires_grad_(True)
    out_s = dispatch(
        m_sparse,
        m_sparse.blocks[layer_idx].ffn,
        x_s,
        gate_s,
        moe_idx,
        mask=sel_s if pass_mask else None,
    )
    assert out_s.shape == (bsz, seq_len, dim) and out_s.dtype == out_d.dtype
    assert torch.allclose(out_s, out_d, atol=1e-5)

    # Verify per-expert row counts match mask exactly and sum to 2*B*T.
    expected_counts = [int(sel_s[..., e].sum().item()) for e in range(4)]
    assert recorded_rows == expected_counts
    assert sum(recorded_rows) == 2 * bsz * seq_len
    if live_01_only:
        assert recorded_rows[2] == 0 and recorded_rows[3] == 0

    (out_s * upstream).sum().backward()

    # Compare gate grad against dense path with detached router input.
    x_d2 = x_raw.clone().requires_grad_(True)
    gate_d2 = gate_s_raw.detach().clone().requires_grad_(True)
    m_dense_check = FairPredictor("dense", **SMALL_KW).install_fair(style, "plain", "raw")
    m_dense_check.load_state_dict(m_dense.state_dict())
    # Evaluate dense FFN using gate_d2 directly to check exact dL/dx and dL/dgate parity.
    ffn = m_dense_check.blocks[layer_idx].ffn
    extra = m_dense_check.intra_extra_ffns[moe_idx]
    half = ffn.hidden_dim // 2
    if style == "chain":
        h0 = torch.nn.functional.silu(torch.nn.functional.linear(x_d2, ffn.w_gate.weight[:half])) * torch.nn.functional.linear(x_d2, ffn.w_up.weight[:half])
        p0 = torch.nn.functional.linear(h0, ffn.w_down.weight[:, :half])
        xr = x_d2 + 0.25 * (p0 * torch.rsqrt(p0.pow(2).mean(-1, keepdim=True) + 1e-5))
        h1 = torch.nn.functional.silu(torch.nn.functional.linear(xr, ffn.w_gate.weight[half:])) * torch.nn.functional.linear(xr, ffn.w_up.weight[half:])
        o1 = torch.nn.functional.linear(h1 * gate_d2[..., 1:2], ffn.w_down.weight[:, half:])
        h23 = torch.nn.functional.silu(extra.w_gate(xr)) * extra.w_up(xr)
        o23 = extra.w_down((h23.reshape(bsz, seq_len, 2, half) * gate_d2[..., 2:].unsqueeze(-1)).reshape(bsz, seq_len, ffn.hidden_dim))
        out_check = gate_d2[..., 0:1] * p0 + o1 + o23
    else:
        h01 = torch.nn.functional.silu(ffn.w_gate(x_d2)) * ffn.w_up(x_d2)
        o01 = ffn.w_down((h01.reshape(bsz, seq_len, 2, half) * gate_d2[..., :2].unsqueeze(-1)).reshape(bsz, seq_len, ffn.hidden_dim))
        h23 = torch.nn.functional.silu(extra.w_gate(x_d2)) * extra.w_up(x_d2)
        o23 = extra.w_down((h23.reshape(bsz, seq_len, 2, half) * gate_d2[..., 2:].unsqueeze(-1)).reshape(bsz, seq_len, ffn.hidden_dim))
        out_check = o01 + o23
    (out_check * upstream).sum().backward()

    assert torch.allclose(x_s.grad, x_d2.grad, atol=1e-5)
    assert torch.allclose(gate_s.grad[sel_s], gate_d2.grad[sel_s], atol=1e-5)
    assert torch.all(gate_s.grad[~sel_s] == 0.0)

    for (n1, p1), (n2, p2) in zip(
        m_sparse.blocks[layer_idx].ffn.named_parameters(),
        m_dense_check.blocks[layer_idx].ffn.named_parameters(),
    ):
        assert p1.grad is not None and torch.allclose(p1.grad, p2.grad, atol=1e-5), n1
    for (n1, p1), (n2, p2) in zip(
        m_sparse.intra_extra_ffns[moe_idx].named_parameters(),
        m_dense_check.intra_extra_ffns[moe_idx].named_parameters(),
    ):
        assert p1.grad is not None and torch.allclose(p1.grad, p2.grad, atol=1e-5), n1
        if live_01_only:
            assert p1.grad.abs().max() == 0.0


@pytest.mark.parametrize(
    ("style", "feature", "balance"),
    [
        ("top", "plain", "raw"),
        ("top", "wide", "bal"),
        ("top", "sparse", "aux"),
        ("parallel", "both", "raw"),
        ("chain", "plain", "raw"),
        ("chain", "both", "raw"),
    ],
)
def test_enable_sparse_multilayer_full_forward_and_backward_parity(
    monkeypatch: pytest.MonkeyPatch,
    style: str,
    feature: str,
    balance: str,
) -> None:
    torch.manual_seed(202)
    m_dense = FairPredictor("gridpast1", **SMALL_KW).install_fair(style, feature, balance)
    torch.manual_seed(202)
    m_sparse = enable_sparse(
        FairPredictor("gridpast1", **SMALL_KW).install_fair(style, feature, balance), on=True
    )

    assert set(m_sparse.state_dict().keys()) == set(m_dense.state_dict().keys())

    orig_expert = sparse_dispatch._expert
    recorded_rows: list[int] = []

    def _spy_expert(ffn, half, slot, x_sub):
        recorded_rows.append(int(x_sub.shape[0]))
        return orig_expert(ffn, half, slot, x_sub)

    monkeypatch.setattr(sparse_dispatch, "_expert", _spy_expert)

    bsz, seq_len = 2, 8
    m_dense.fair_watch = True
    m_sparse.fair_watch = True

    # Run 2 steps so bal bias updates and applies on step 2.
    for step in range(2):
        recorded_rows.clear()
        x = _sample_x(bsz, seq_len, SMALL_KW["vocab"], seed=31 + step)
        upstream = torch.randn(
            bsz, seq_len, SMALL_KW["dim"], generator=torch.Generator().manual_seed(71 + step)
        )

        m_dense.zero_grad(set_to_none=True)
        m_sparse.zero_grad(set_to_none=True)
        h_d = m_dense.encode(x)
        h_s = m_sparse.encode(x)
        assert torch.allclose(h_s, h_d, atol=1e-5)

        # 2 MoE layers * 4 experts = 8 _expert calls; each layer totals 2*B*T rows.
        assert len(recorded_rows) == len(m_sparse.intra_layers) * 4
        for layer_i, entry in enumerate(m_sparse.fair_trace):
            layer_counts = recorded_rows[layer_i * 4 : (layer_i + 1) * 4]
            expected = [int(entry["mask"][..., e].sum().item()) for e in range(4)]
            assert layer_counts == expected
            assert sum(layer_counts) == 2 * bsz * seq_len

        loss_d = (h_d * upstream).sum()
        loss_s = (h_s * upstream).sum()
        if balance == "aux":
            assert m_dense.fair_aux is not None and m_sparse.fair_aux is not None
            assert torch.allclose(m_sparse.fair_aux, m_dense.fair_aux, atol=1e-6)
            loss_d = loss_d + 0.05 * m_dense.fair_aux
            loss_s = loss_s + 0.05 * m_sparse.fair_aux

        loss_d.backward()
        loss_s.backward()

        assert torch.equal(m_sparse.intra_counts, m_dense.intra_counts)
        if balance == "bal":
            assert torch.equal(m_sparse.intra_bias, m_dense.intra_bias)

        for (n1, p1), (n2, p2) in zip(m_dense.named_parameters(), m_sparse.named_parameters()):
            assert n1 == n2
            if p1.grad is None:
                assert p2.grad is None
            else:
                assert p2.grad is not None
                assert torch.allclose(p2.grad, p1.grad, atol=1e-4), f"Grad mismatch on {n1}"


@pytest.mark.parametrize("style", ["top", "parallel", "chain"])
def test_live_mask_empty_experts_and_eval_override_fallback(
    monkeypatch: pytest.MonkeyPatch, style: str
) -> None:
    torch.manual_seed(303)
    m_dense = FairPredictor("dense", **SMALL_KW).install_fair(style, "both", "raw")
    torch.manual_seed(303)
    m_sparse = enable_sparse(
        FairPredictor("dense", **SMALL_KW).install_fair(style, "both", "raw"), on=True
    )

    with torch.no_grad():
        m_dense.fair_live[:, 2:] = False
        m_sparse.fair_live[:, 2:] = False

    x = _sample_x(2, 7, SMALL_KW["vocab"], seed=53)
    upstream = torch.randn(2, 7, SMALL_KW["dim"], generator=torch.Generator().manual_seed(59))

    orig_expert = sparse_dispatch._expert
    calls: list[int] = []
    monkeypatch.setattr(
        sparse_dispatch,
        "_expert",
        lambda ffn, half, slot, x_sub: (calls.append(int(x_sub.shape[0])), orig_expert(ffn, half, slot, x_sub))[1],
    )

    h_d = m_dense.encode(x)
    h_s = m_sparse.encode(x)
    assert torch.allclose(h_s, h_d, atol=1e-5)
    assert calls[2] == 0 and calls[3] == 0 and calls[6] == 0 and calls[7] == 0

    (h_d * upstream).sum().backward()
    (h_s * upstream).sum().backward()
    for ffn_s, ffn_d in zip(m_sparse.intra_extra_ffns, m_dense.intra_extra_ffns):
        for p_s, p_d in zip(ffn_s.parameters(), ffn_d.parameters()):
            assert p_s.grad is not None and p_s.grad.abs().max() == 0.0
            assert p_d.grad is not None and p_d.grad.abs().max() == 0.0

    # Eval override (including non-Top-2 / slot 0 = 0 on chain) must fall back to dense verbatim.
    def _custom_override(moe_idx, key, logits, gate):
        g = torch.zeros_like(gate)
        g[..., 1] = 0.25
        g[..., 2] = 0.5
        g[..., 3] = 0.25
        return g

    m_sparse.fair_override = _custom_override
    with pytest.raises(RuntimeError):
        m_sparse.encode(x)

    m_dense.eval()
    m_sparse.eval()
    m_dense.fair_override = _custom_override
    calls.clear()
    with torch.no_grad():
        h_ov_d = m_dense.encode(x)
        h_ov_s = m_sparse.encode(x)
    assert calls == [], "fair_override must fall back to dense path without calling sparse _expert"
    assert torch.equal(h_ov_s, h_ov_d)


def test_enable_disable_idempotency_bf16_amp_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(404)
    m_ref = FairPredictor("dense", **SMALL_KW).install_fair("chain", "plain", "raw")
    torch.manual_seed(404)
    m = FairPredictor("dense", **SMALL_KW).install_fair("chain", "plain", "raw")

    # Idempotent enable & disable.
    assert enable_sparse(m, True) is m
    assert enable_sparse(m, True) is m
    assert enable_sparse(m, False) is m
    assert enable_sparse(m, False) is m

    # After disabling, original dense code runs directly without touching sparse _expert.
    monkeypatch.setattr(
        sparse_dispatch,
        "_expert",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not call sparse _expert when disabled")),
    )
    x = _sample_x(2, 6, SMALL_KW["vocab"], seed=81)
    with torch.no_grad():
        assert torch.equal(m.encode(x), m_ref.encode(x))
    monkeypatch.undo()

    # CPU BF16 autocast preserves output dtype and finite gradients.
    enable_sparse(m, True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        h_bf_d = m_ref.encode(x)
        h_bf_s = m.encode(x)
        # Direct dispatch output dtype matches dense _fair_moe_ffn under autocast.
        x_in = torch.randn(2, 6, SMALL_KW["dim"], dtype=torch.bfloat16)
        g_raw, sel = m.route(x_in, 0)
        d_out = dispatch(m, m.blocks[1].ffn, x_in, g_raw, 0, mask=sel)
        dense_out, _, _, _ = FairLayers._fair_moe_ffn(m_ref, m_ref.blocks[1].ffn, x_in, x_in, 0)
    assert d_out.dtype == dense_out.dtype
    assert h_bf_s.dtype == h_bf_d.dtype and torch.isfinite(h_bf_s).all()
    assert torch.allclose(h_bf_s.float(), h_bf_d.float(), atol=5e-2)
    h_bf_s.float().pow(2).mean().backward()
    for name, p in m.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite BF16 grad on {name}"

    # Empty batch support + validation errors.
    x_empty = torch.empty((0, 4, SMALL_KW["dim"]))
    g_empty = torch.empty((0, 4, 4))
    assert dispatch(m, m.blocks[1].ffn, x_empty, g_empty, 0).shape == (0, 4, SMALL_KW["dim"])

    bad_mask = torch.zeros((2, 6, 4), dtype=torch.bool)
    bad_mask[..., 1] = True
    bad_mask[..., 2] = True
    with pytest.raises(ValueError):
        dispatch(m, m.blocks[1].ffn, torch.randn(2, 6, SMALL_KW["dim"]), torch.ones(2, 6, 4) * 0.25, 0, mask=bad_mask)

    uninstalled = FairPredictor("dense", **SMALL_KW)
    with pytest.raises(RuntimeError):
        enable_sparse(uninstalled, True)
    with pytest.raises(TypeError):
        enable_sparse(Predictor("dense", **SMALL_KW), True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        enable_sparse(m, 1)  # type: ignore[arg-type]
    with pytest.raises(IndexError):
        dispatch(m, m.blocks[1].ffn, torch.randn(2, 6, SMALL_KW["dim"]), torch.ones(2, 6, 4), 5)
