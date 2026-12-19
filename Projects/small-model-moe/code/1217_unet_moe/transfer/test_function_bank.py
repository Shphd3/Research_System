import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from function_bank import MODES, combine


class _SmallBank(nn.Module):
    def __init__(self, dim: int, hidden: int | None = None, seed: int = 123) -> None:
        super().__init__()
        h = dim if hidden is None else hidden
        self.dim = dim
        self.hidden = h
        self.experts = 8
        self.w1 = nn.Parameter(torch.empty(8, dim, h))
        self.w2 = nn.Parameter(torch.empty(8, h, dim))
        self.router = nn.Linear(dim, 8, bias=False)
        self.refine = nn.Linear(dim, 4, bias=False)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            self.w1.copy_(torch.randn((8, dim, h), generator=gen) / math.sqrt(dim))
            self.w2.copy_(torch.randn((8, h, dim), generator=gen) / math.sqrt(h))
            self.router.weight.copy_(torch.randn((8, dim), generator=gen) * (0.2 / math.sqrt(dim)))
            self.refine.weight.copy_(torch.randn((4, dim), generator=gen) * (0.2 / math.sqrt(dim)))


def _sparse_hand_reference(
    x: torch.Tensor,
    z: torch.Tensor,
    bank: _SmallBank,
    mode: str,
) -> dict[str, torch.Tensor]:
    B, D = x.shape
    scores = z @ bank.router.weight.T  # [B, 8]
    ref = x @ bank.refine.weight.T  # [B, 4]
    exp_in = (x + z) / math.sqrt(2.0) if mode in ("joint", "st_joint") else x

    delta = torch.empty((B, D), dtype=torch.float64)
    weights = torch.zeros((B, 8), dtype=torch.float64)
    counts = torch.zeros(8, dtype=torch.float64)

    for b in range(B):
        s_b = scores[b]
        e0 = int(torch.argmax(s_b[:4]).item())
        e1 = 4 + int(torch.argmax(s_b[4:]).item())
        counts[e0] += 1.0
        counts[e1] += 1.0

        c0 = ref[b, 0] - ref[b, 1]
        c1 = ref[b, 2] - ref[b, 3]
        mix_w = F.softmax(torch.stack((s_b[e0] + c0, s_b[e1] + c1)), dim=0)
        weights[b, e0] = mix_w[0]
        weights[b, e1] = mix_w[1]

        # Sparse: run only the 2 selected experts
        y0 = F.gelu(exp_in[b] @ bank.w1[e0]) @ bank.w2[e0]
        y1 = F.gelu(exp_in[b] @ bank.w1[e1]) @ bank.w2[e1]
        delta[b] = mix_w[0] * y0 + mix_w[1] * y1

    loads = counts / float(2 * B)
    p0 = F.softmax(scores[:, :4], dim=-1).mean(dim=0)
    p1 = F.softmax(scores[:, 4:], dim=-1).mean(dim=0)
    aux = 0.5 * (4.0 * torch.dot(2.0 * loads[:4], p0) + 4.0 * torch.dot(2.0 * loads[4:], p1))
    return {"delta": delta, "weights": weights, "aux": aux, "loads": loads, "scores": scores}


@pytest.mark.parametrize("mode", MODES)
def test_sparse_hand_calculation_and_nested_aux(mode: str) -> None:
    B, D = 7, 12
    bank = _SmallBank(D, hidden=12, seed=101).double()
    gen = torch.Generator(device="cpu").manual_seed(102)
    x = torch.randn((B, D), generator=gen, dtype=torch.float64)
    z = torch.randn((B, D), generator=gen, dtype=torch.float64)

    out = combine(x, z, bank, mode)
    ref = _sparse_hand_reference(x, z, bank, mode)

    assert set(out.keys()) == {"delta", "weights", "aux", "loads", "scores"}
    assert torch.allclose(out["delta"], ref["delta"], atol=1e-12, rtol=1e-12)
    assert torch.allclose(out["weights"], ref["weights"], atol=1e-12, rtol=1e-12)
    assert torch.allclose(out["scores"], ref["scores"], atol=1e-12, rtol=1e-12)
    assert torch.allclose(out["loads"], ref["loads"], atol=1e-12, rtol=1e-12)
    assert torch.allclose(out["aux"], ref["aux"], atol=1e-12, rtol=1e-12)

    # Load invariants
    assert torch.allclose(out["loads"].sum(), torch.tensor(1.0, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(out["loads"][:4].sum(), torch.tensor(0.5, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(out["loads"][4:].sum(), torch.tensor(0.5, dtype=torch.float64), atol=1e-12)

    # Zero router -> uniform probs [0.25]*4 per group -> aux == 1.0
    bank_u = _SmallBank(D, seed=103).double()
    with torch.no_grad():
        bank_u.router.weight.zero_()
    out_u = combine(x, z, bank_u, mode)
    assert torch.allclose(out_u["aux"], torch.tensor(1.0, dtype=torch.float64), atol=1e-12)


@pytest.mark.parametrize("mode", MODES)
def test_name_determines_experts_and_content_weights_only_mix(mode: str) -> None:
    B, D = 6, 10
    bank = _SmallBank(D, seed=202).double()
    gen = torch.Generator(device="cpu").manual_seed(203)

    # Same name z across all B samples, completely different content x
    z_same = torch.randn((1, D), generator=gen, dtype=torch.float64).expand(B, D).contiguous()
    x_a = torch.randn((B, D), generator=gen, dtype=torch.float64)
    x_b = torch.randn((B, D), generator=gen, dtype=torch.float64)

    out_a = combine(x_a, z_same, bank, mode)
    out_b = combine(x_b, z_same, bank, mode)

    # Routing identity (which 2 experts are active) is identical across all samples with same z and across x_a vs x_b
    active_a = out_a["weights"] > 0
    active_b = out_b["weights"] > 0
    assert torch.equal(active_a, active_a[:1].expand(B, 8))
    assert torch.equal(active_a, active_b)
    assert torch.equal(out_a["scores"], out_b["scores"])
    assert torch.equal(out_a["loads"], out_b["loads"])

    # Changing content x changes the 2-expert mixing weights via refine(x)
    assert not torch.allclose(out_a["weights"], out_b["weights"], atol=1e-4)

    # Verify refine(x) uses channel 0 minus channel 1: adding a shared offset to channels (0,1) or (2,3) leaves weights unchanged
    bank_shift = _SmallBank(D, seed=202).double()
    delta_row = torch.randn((1, D), generator=gen, dtype=torch.float64)
    with torch.no_grad():
        bank_shift.refine.weight[0] += delta_row[0]
        bank_shift.refine.weight[1] += delta_row[0]
        bank_shift.refine.weight[2] -= delta_row[0]
        bank_shift.refine.weight[3] -= delta_row[0]
    out_shift = combine(x_a, z_same, bank_shift, mode)
    assert torch.allclose(out_shift["weights"], out_a["weights"], atol=1e-12, rtol=1e-12)
    assert torch.allclose(out_shift["delta"], out_a["delta"], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("hard_mode,st_mode", [("name", "st"), ("joint", "st_joint")])
def test_st_surrogate_exact_forward_and_router_only_extra_grad(hard_mode: str, st_mode: str) -> None:
    B, D = 5, 10
    bank_hard = _SmallBank(D, seed=303).double()
    bank_st = _SmallBank(D, seed=303).double()
    gen = torch.Generator(device="cpu").manual_seed(304)

    x0 = torch.randn((B, D), generator=gen, dtype=torch.float64)
    z0 = torch.randn((B, D), generator=gen, dtype=torch.float64)
    g_delta = torch.randn((B, D), generator=gen, dtype=torch.float64)

    xh, zh = x0.clone().requires_grad_(True), z0.clone().requires_grad_(True)
    xs, zs = x0.clone().requires_grad_(True), z0.clone().requires_grad_(True)

    out_h = combine(xh, zh, bank_hard, hard_mode)
    out_s = combine(xs, zs, bank_st, st_mode)

    # Forward outputs must be bitwise identical to hard routing
    for key in ("delta", "weights", "aux", "loads", "scores"):
        assert torch.equal(out_s[key], out_h[key])

    # Backward through delta ONLY (no aux, no labels)
    (out_h["delta"] * g_delta).sum().backward()
    (out_s["delta"] * g_delta).sum().backward()

    # Experts, refine, and x gradients must remain strictly unchanged
    assert torch.allclose(bank_st.w1.grad, bank_hard.w1.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(bank_st.w2.grad, bank_hard.w2.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(bank_st.refine.weight.grad, bank_hard.refine.weight.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(xs.grad, xh.grad, atol=1e-12, rtol=1e-12)

    # Router gradient differs by exact analytical surrogate gradient
    router_diff = bank_st.router.weight.grad - bank_hard.router.weight.grad
    assert router_diff.abs().max() > 1e-4

    # Independent hand calculation of the surrogate contribution to router.weight.grad
    with torch.no_grad():
        exp_in = (x0 + z0) / math.sqrt(2.0) if hard_mode == "joint" else x0
        y_all = torch.stack([F.gelu(exp_in @ bank_hard.w1[e]) @ bank_hard.w2[e] for e in range(8)], dim=1)  # [B, 8, D]
        y_grp = y_all.reshape(B, 2, 4, D)
        scores_det = (z0 @ bank_hard.router.weight.T).reshape(B, 2, 4)
        max_l = scores_det.max(dim=-1).values
        ref = (x0 @ bank_hard.refine.weight.T).reshape(B, 2, 2)
        mix_w = F.softmax(max_l + (ref[:, :, 0] - ref[:, :, 1]), dim=-1)  # [B, 2]

    s_var = (z0 @ bank_hard.router.weight.T).detach().reshape(B, 2, 4).requires_grad_(True)
    soft = F.softmax(s_var, dim=-1)
    surr_loss = (soft.unsqueeze(-1) * mix_w.unsqueeze(-1).unsqueeze(-1) * y_grp * g_delta[:, None, None, :]).sum()
    (d_s,) = torch.autograd.grad(surr_loss, (s_var,))
    expected_router_diff = d_s.reshape(B, 8).T @ z0  # [8, D]
    assert torch.allclose(router_diff, expected_router_diff, atol=1e-12, rtol=1e-12)

    # In eval() mode, st forward stays bitwise identical and skips surrogate
    bank_st.eval()
    bank_st.zero_grad()
    xe, ze = x0.clone().requires_grad_(True), z0.clone().requires_grad_(True)
    out_e = combine(xe, ze, bank_st, st_mode)
    assert torch.equal(out_e["delta"], out_h["delta"])
    (out_e["delta"] * g_delta).sum().backward()
    assert torch.allclose(bank_st.router.weight.grad, bank_hard.router.weight.grad, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", MODES)
def test_finite_gradients_and_bf16_autocast(device_type: str, mode: str) -> None:
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device(device_type)
    B, D = 4, 16
    bank = _SmallBank(D, seed=404).to(device)
    gen = torch.Generator(device="cpu").manual_seed(405)
    x = torch.randn((B, D), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    z = torch.randn((B, D), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)

    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        out = combine(x, z, bank, mode)

    assert out["delta"].device == x.device
    assert torch.isfinite(out["delta"]).all()
    assert torch.isfinite(out["aux"]).all()
    assert torch.isfinite(out["loads"]).all()

    (out["delta"].float().pow(2).sum() + 0.01 * out["aux"].float()).backward()
    for t in (x.grad, z.grad, bank.w1.grad, bank.w2.grad, bank.router.weight.grad, bank.refine.weight.grad):
        assert t is not None and torch.isfinite(t).all()


def test_invalid_args() -> None:
    bank = _SmallBank(8, seed=505)
    x = torch.randn(3, 8)
    z = torch.randn(3, 8)

    with pytest.raises(ValueError):
        combine(x, z, bank, "flat")
    with pytest.raises(ValueError):
        combine(x, z, bank, "unknown")
    with pytest.raises(ValueError):
        combine(x.unsqueeze(0), z.unsqueeze(0), bank, "name")
    with pytest.raises(ValueError):
        combine(x, torch.randn(4, 8), bank, "name")
    with pytest.raises(ValueError):
        combine(torch.randn(3, 10), torch.randn(3, 10), bank, "name")
