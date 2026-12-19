"""CPU unit tests for pursuit.parse_style and pursuit.pursue."""
from __future__ import annotations

import pytest
import torch

from pursuit import parse_style, pursue

ALL_MODES = ("sub", "add", "roll", "direct", "frozen")
ALL_SCALES = ("25", "50", "100", "150")
ALL_GATES = ("raw", "rescore")


def _ref_pursue_fp64(
    x: torch.Tensor,
    W: torch.Tensor,
    bias: torch.Tensor | None,
    style: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Independent FP64 per-token / per-group differentiable reference."""
    mode, scale, gate_mode = parse_style(style)
    bsz, seq_len, dim = x.shape
    groups = W.shape[0] // 4

    x_d = x.to(torch.float64)
    w_d = W.to(torch.float64).reshape(groups, 4, dim)
    b_d = None if bias is None else bias.detach().to(torch.float64)

    logits = torch.einsum("btd,ged->btge", x_d, w_d)
    first_list = []
    proj_list = []
    for b in range(bsz):
        row_first = []
        row_proj = []
        for t in range(seq_len):
            p_acc = torch.zeros(dim, dtype=torch.float64)
            g_first = []
            for g in range(groups):
                l_g = logits[b, t, g]
                rk = l_g if b_d is None else (l_g + b_d[g])
                i = int(rk.argmax().item())
                g_first.append(i)
                w_row = w_d[g, i]
                denom = w_row.square().sum().clamp_min(1e-8)
                p_acc = p_acc + (l_g[i] / denom) * w_row
            xp = (x_d[b, t] * p_acc).sum()
            pp = p_acc.square().sum().clamp_min(1e-8)
            a = (xp / pp).clamp(0.0, 1.0).detach()
            row_first.append(g_first)
            row_proj.append(p_acc * a)
        first_list.append(row_first)
        proj_list.append(torch.stack(row_proj, dim=0))

    first = torch.tensor(first_list, dtype=torch.long).unsqueeze(-1)
    projection = torch.stack(proj_list, dim=0)

    if mode == "sub":
        residue = x_d - scale * projection
    elif mode == "add":
        residue = x_d + scale * projection
    elif mode == "roll":
        residue = x_d - scale * torch.roll(projection, shifts=1, dims=-1)
    elif mode == "direct":
        residue = x_d - 0.0 * projection
    else:  # "frozen"
        residue = x_d - scale * projection.detach()

    second_logits = torch.einsum("btd,ged->btge", residue, w_d)
    second_list = []
    gate_rows = []
    selected = torch.zeros((bsz, seq_len, groups, 4), dtype=torch.bool)
    for b in range(bsz):
        b_sec = []
        b_gate = []
        for t in range(seq_len):
            t_sec = []
            t_gate = []
            for g in range(groups):
                i = int(first[b, t, g, 0].item())
                rk2 = (
                    second_logits[b, t, g].clone()
                    if b_d is None
                    else (second_logits[b, t, g] + b_d[g])
                )
                rk2[i] = float("-inf")
                j = int(rk2.argmax().item())
                t_sec.append(j)
                selected[b, t, g, i] = True
                selected[b, t, g, j] = True
                li = logits[b, t, g, i]
                lj = logits[b, t, g, j] if gate_mode == "raw" else second_logits[b, t, g, j]
                pw = torch.softmax(torch.stack((li, lj)), dim=0)
                g_vec = [torch.zeros((), dtype=torch.float64) for _ in range(4)]
                g_vec[i] = pw[0]
                g_vec[j] = pw[1]
                t_gate.append(torch.stack(g_vec))
            b_sec.append(t_sec)
            b_gate.append(torch.stack(t_gate))
        second_list.append(b_sec)
        gate_rows.append(torch.stack(b_gate))

    second = torch.tensor(second_list, dtype=torch.long).unsqueeze(-1)
    gate = torch.stack(gate_rows, dim=0)
    info = {
        "first": first,
        "second": second,
        "projection": projection,
        "second_logits": second_logits,
        "residue": residue,
    }
    return gate, selected, logits, info


def test_parse_style_valid_and_invalid() -> None:
    for mode in ALL_MODES:
        for sc in ALL_SCALES:
            for gm in ALL_GATES:
                parsed = parse_style(f"mp{mode}{sc}{gm}")
                assert parsed == (mode, int(sc) / 100.0, gm)

    with pytest.raises(TypeError):
        parse_style(123)  # type: ignore[arg-type]
    for bad in (
        "",
        "mpsub100raw\n",
        "sub100raw",
        "mpbad100raw",
        "mpsub0raw",
        "mpsub75raw",
        "mpsub200raw",
        "mpsub025raw",
        "mpsub100other",
        "mp_sub_100_raw",
        "mp{sub}100raw",
    ):
        with pytest.raises(ValueError):
            parse_style(bad)


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("gate_mode", ALL_GATES)
def test_reference_forward_and_backward_gradients(mode: str, gate_mode: str) -> None:
    style = f"mp{mode}100{gate_mode}"
    gen = torch.Generator().manual_seed(101)
    x0 = torch.randn(2, 4, 6, generator=gen)
    w0 = torch.randn(12, 6, generator=gen)  # G = 3
    b0 = torch.randn(3, 4, generator=gen) * 0.4
    target = torch.randn(2, 4, 3, 4, generator=gen)

    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    gate, sel, logits, detail = pursue(x, w, b, style, detail=True)

    # Inputs untouched.
    assert torch.equal(x.detach(), x0)
    assert torch.equal(w.detach(), w0)
    assert torch.equal(b.detach(), b0)
    assert gate.dtype == torch.float32 and sel.dtype == torch.bool and logits.dtype == torch.float32
    assert set(detail.keys()) == {"first", "second", "projection", "second_logits", "residue"}
    assert detail["first"].shape == (2, 4, 3, 1) and detail["second"].shape == (2, 4, 3, 1)

    (gate * target).sum().backward()
    assert b.grad is None, "bias must only rank and never receive gate gradients"
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()

    xr = x0.double().requires_grad_(True)
    wr = w0.double().requires_grad_(True)
    gr, sr, lr, dr = _ref_pursue_fp64(xr, wr, b0, style)
    (gr * target.double()).sum().backward()

    assert torch.equal(sel, sr)
    assert torch.equal(detail["first"], dr["first"])
    assert torch.equal(detail["second"], dr["second"])
    assert torch.allclose(gate, gr.float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(logits, lr.float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(detail["projection"], dr["projection"].float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(detail["second_logits"], dr["second_logits"].float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(detail["residue"], dr["residue"].float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(x.grad, xr.grad.float(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(w.grad, wr.grad.float(), atol=1e-4, rtol=1e-4)

    # Non-detail API returns 3-tuple matching detail outputs.
    g3, s3, l3 = pursue(x0, w0, b0, style)
    assert torch.equal(g3, gate.detach()) and torch.equal(s3, sel) and torch.equal(l3, logits.detach())


def test_frozen_matches_sub_forward_but_stops_projection_gradient() -> None:
    gen = torch.Generator().manual_seed(151)
    x0 = torch.randn(2, 4, 8, generator=gen)
    w0 = torch.randn(12, 8, generator=gen)
    target = torch.randn(2, 4, 3, 4, generator=gen)

    xs, ws = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    xf, wf = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    gs, ss, ls, ds = pursue(xs, ws, None, "mpsub100rescore", detail=True)
    gf, sf, lf, df = pursue(xf, wf, None, "mpfrozen100rescore", detail=True)

    assert torch.allclose(gs, gf, atol=1e-6)
    assert torch.equal(ss, sf) and torch.allclose(ls, lf, atol=1e-6)
    assert torch.allclose(ds["residue"], df["residue"], atol=1e-6)

    (gs * target).sum().backward()
    (gf * target).sum().backward()
    assert not torch.allclose(ws.grad, wf.grad, atol=1e-4)


@pytest.mark.parametrize("groups", [1, 32, 176])
def test_group_counts_1_32_176_and_1d_orthogonality(groups: int) -> None:
    gen = torch.Generator().manual_seed(202 + groups)
    x = torch.randn(2, 5, 32, generator=gen)
    W = torch.randn(4 * groups, 32, generator=gen)
    bias = torch.randn(groups, 4, generator=gen) * 0.2

    gate, sel, logits, det = pursue(x, W, bias, "mpsub100rescore", detail=True)
    assert gate.shape == (2, 5, groups, 4)
    assert sel.shape == (2, 5, groups, 4)
    assert logits.shape == (2, 5, groups, 4)
    assert (sel.sum(dim=-1) == 2).all()
    assert (det["first"] != det["second"]).all()
    assert torch.allclose(gate.sum(dim=-1), torch.ones(2, 5, groups), atol=1e-5)
    assert torch.equal(gate[~sel], torch.zeros_like(gate[~sel]))

    if groups == 1:
        # For G=1 with scale=1, residue x2 = x - proj_w(x) is orthogonal to the first-choice row.
        assert torch.allclose(det["second_logits"].gather(-1, det["first"]), torch.zeros(2, 5, 1, 1), atol=1e-5)


def test_bias_does_not_alter_weights_direct_control_and_sub_reselection() -> None:
    # 1. Construct a redundant duplicate expert so direct picks (0, 1) while sub picks (0, 2).
    x = torch.tensor([[[1.0, 0.4, 0.0, 0.0]]])
    W = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.95, 0.05, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    g_dir, s_dir, l_dir, d_dir = pursue(x, W, None, "mpdirect100raw", detail=True)
    g_dir_rs, s_dir_rs, _ = pursue(x, W, None, "mpdirect100rescore")
    g_sub, s_sub, l_sub, d_sub = pursue(x, W, None, "mpsub100rescore", detail=True)

    assert d_dir["first"].item() == 0 and d_dir["second"].item() == 1
    assert d_sub["first"].item() == 0 and d_sub["second"].item() == 2
    assert torch.equal(l_dir, l_sub)
    # direct raw and direct rescore match standard grouped top-2 softmax identically.
    top_v, top_i = l_dir.topk(2, dim=-1)
    std_gate = torch.zeros_like(l_dir).scatter(-1, top_i, top_v.softmax(dim=-1))
    assert torch.allclose(g_dir, std_gate, atol=1e-6)
    assert torch.allclose(g_dir_rs, std_gate, atol=1e-6)
    assert torch.equal(s_dir, s_dir_rs)

    # 2. A small bias that preserves ranking leaves gate, logits, projection, residue unchanged.
    tiny_bias = torch.tensor([[0.01, -0.01, 0.02, -0.02]])
    g_b, s_b, l_b, d_b = pursue(x, W, tiny_bias, "mpsub100rescore", detail=True)
    assert torch.equal(s_b, s_sub)
    assert torch.allclose(g_b, g_sub, atol=1e-6)
    assert torch.allclose(l_b, l_sub, atol=1e-6)
    assert torch.allclose(d_b["projection"], d_sub["projection"], atol=1e-6)
    assert torch.allclose(d_b["residue"], d_sub["residue"], atol=1e-6)


def test_prefix_independence_rank_deficient_identical_rows_zeros_and_ties() -> None:
    gen = torch.Generator().manual_seed(303)
    x = torch.randn(2, 7, 8, generator=gen)
    W = torch.randn(16, 8, generator=gen)
    bias = torch.randn(4, 4, generator=gen) * 0.2

    # 1. Per-token / prefix independence.
    cut = 4
    x_mut = x.clone()
    x_mut[:, cut:] += 5.0
    g1, s1, l1 = pursue(x, W, bias, "mpsub100rescore")
    g2, s2, l2 = pursue(x_mut, W, bias, "mpsub100rescore")
    gp, sp, lp = pursue(x[:, :cut], W, bias, "mpsub100rescore")
    assert torch.allclose(g1[:, :cut], g2[:, :cut], atol=1e-6)
    assert torch.equal(s1[:, :cut], s2[:, :cut])
    assert torch.allclose(g1[:, :cut], gp, atol=1e-6)
    assert torch.allclose(l1[:, :cut], lp, atol=1e-6)

    # 2. Rank-deficient identical rows across all 4G experts -> step a = 1/G prevents overshoot.
    v = torch.tensor([1.0, -2.0, 0.5, 1.5, -0.5, 0.25, -1.0, 0.75])
    w_id = v.unsqueeze(0).expand(16, 8).clone().requires_grad_(True)
    x_id = x.clone().requires_grad_(True)
    g_id, s_id, _, det_id = pursue(x_id, w_id, None, "mpsub100rescore", detail=True)
    expected_proj = ((x * v).sum(dim=-1, keepdim=True) / v.square().sum()) * v
    assert torch.allclose(det_id["projection"], expected_proj, atol=1e-5)
    assert (s_id.sum(dim=-1) == 2).all() and (det_id["first"] != det_id["second"]).all()
    assert torch.isfinite(g_id).all()
    g_id.pow(2).sum().backward()
    assert torch.isfinite(x_id.grad).all() and torch.isfinite(w_id.grad).all()

    # 3. Exact zeros and ties -> finite outputs, exactly 2 distinct selected, finite gradients.
    for x_z, w_z in (
        (torch.zeros(2, 3, 6, requires_grad=True), torch.randn(8, 6, generator=gen, requires_grad=True)),
        (torch.randn(2, 3, 6, generator=gen, requires_grad=True), torch.zeros(8, 6, requires_grad=True)),
        (torch.zeros(2, 3, 6, requires_grad=True), torch.zeros(8, 6, requires_grad=True)),
    ):
        gz, sz, lz, dz = pursue(x_z, w_z, None, "mpsub100rescore", detail=True)
        assert torch.isfinite(gz).all() and torch.isfinite(lz).all()
        assert (sz.sum(dim=-1) == 2).all() and (dz["first"] != dz["second"]).all()
        assert torch.allclose(gz.sum(dim=-1), torch.ones(2, 3, 2), atol=1e-6)
        (gz * torch.arange(4, dtype=torch.float32)).sum().backward()
        assert x_z.grad is not None and torch.isfinite(x_z.grad).all()
        assert w_z.grad is not None and torch.isfinite(w_z.grad).all()


def test_mixed_precision_empty_and_invalid_inputs() -> None:
    gen = torch.Generator().manual_seed(404)
    x_bf = torch.randn(2, 4, 8, generator=gen).to(torch.bfloat16).requires_grad_(True)
    w_bf = torch.randn(12, 8, generator=gen).to(torch.bfloat16).requires_grad_(True)
    b_bf = torch.randn(3, 4, generator=gen).to(torch.bfloat16)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        g_bf, s_bf, l_bf, d_bf = pursue(x_bf, w_bf, b_bf, "mpsub50rescore", detail=True)
    assert g_bf.dtype == torch.float32 and s_bf.dtype == torch.bool and l_bf.dtype == torch.float32
    for key in ("projection", "second_logits", "residue"):
        assert d_bf[key].dtype == torch.float32 and torch.isfinite(d_bf[key]).all()
    gr, sr, lr, _ = _ref_pursue_fp64(x_bf.detach(), w_bf.detach(), b_bf, "mpsub50rescore")
    assert torch.equal(s_bf, sr)
    assert torch.allclose(g_bf, gr.float(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(l_bf, lr.float(), atol=1e-4, rtol=1e-4)
    (g_bf.pow(2).sum() + l_bf.pow(2).sum()).backward()
    assert x_bf.grad is not None and torch.isfinite(x_bf.grad).all()
    assert w_bf.grad is not None and torch.isfinite(w_bf.grad).all()

    # Empty batch / sequence shapes.
    for bsz, seq_len in ((0, 3), (2, 0)):
        ge, se, le = pursue(torch.empty(bsz, seq_len, 8), torch.randn(8, 8), None, "mpsub100raw")
        assert ge.shape == (bsz, seq_len, 2, 4) and ge.dtype == torch.float32
        assert se.shape == (bsz, seq_len, 2, 4) and se.dtype == torch.bool
        assert le.shape == (bsz, seq_len, 2, 4) and le.dtype == torch.float32

    # Invalid inputs.
    x = torch.randn(2, 3, 8)
    W = torch.randn(8, 8)
    with pytest.raises(TypeError):
        pursue(x.tolist(), W, None, "mpsub100raw")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        pursue(x, W, None, "mpsub100raw", detail=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        pursue(x, W, [0.0], "mpsub100raw")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        pursue(x.long(), W, None, "mpsub100raw")
    with pytest.raises(ValueError):
        pursue(x[0], W, None, "mpsub100raw")
    with pytest.raises(ValueError):
        pursue(x, torch.randn(6, 8), None, "mpsub100raw")  # not multiple of 4
    with pytest.raises(ValueError):
        pursue(x, torch.empty(0, 8), None, "mpsub100raw")
    with pytest.raises(ValueError):
        pursue(x, torch.randn(8, 7), None, "mpsub100raw")  # D mismatch
    with pytest.raises(ValueError):
        pursue(x, W, torch.zeros(3, 4), "mpsub100raw")  # bias G mismatch
    with pytest.raises(ValueError):
        pursue(x, W, torch.zeros(2, 4, dtype=torch.int64), "mpsub100raw")
