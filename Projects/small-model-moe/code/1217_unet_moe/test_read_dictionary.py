from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from read_dictionary import ReadDictionary, fit, stats


def test_init_project_zero_column_and_arbitrary_leading_dims():
    torch.manual_seed(11)
    D, W, k = 8, 12, 3
    m = ReadDictionary(D, W, k).double()

    assert set(m.state_dict().keys()) == {"center", "encoder.weight", "decoder.weight"}
    assert torch.equal(m.center, torch.zeros(D, dtype=torch.float64))
    torch.testing.assert_close(
        m.decoder.weight.norm(dim=0), torch.ones(W, dtype=torch.float64), rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(m.encoder.weight, m.decoder.weight.T, rtol=0.0, atol=0.0)
    assert m.encoder.weight is not m.decoder.weight

    # project_() normalizes decoder columns only and handles exact-zero columns without NaN
    enc_snap = m.encoder.weight.detach().clone()
    with torch.no_grad():
        m.decoder.weight.mul_(3.5)
        m.decoder.weight[:, 0].zero_()
    ptr = m.decoder.weight.data_ptr()
    m.project_()
    assert m.decoder.weight.data_ptr() == ptr
    assert torch.equal(m.encoder.weight, enc_snap)
    assert torch.isfinite(m.decoder.weight).all()
    assert torch.equal(m.decoder.weight[:, 0], torch.zeros(D, dtype=torch.float64))
    torch.testing.assert_close(
        m.decoder.weight[:, 1:].norm(dim=0),
        torch.ones(W - 1, dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )

    # Arbitrary leading dimensions: 1D, 2D, 3D, 4D
    for shape in ((D,), (5, D), (2, 4, D), (2, 3, 2, D)):
        x = torch.randn(shape, dtype=torch.float64)
        recon, z = m(x)
        assert recon.shape == shape
        assert z.shape == shape[:-1] + (W,)
        assert ((z > 0).sum(dim=-1) <= k).all()


def test_manual_topk_encode_forward_and_stats():
    torch.manual_seed(29)
    N, D, W, k = 6, 5, 8, 3
    m = ReadDictionary(D, W, k).double()
    with torch.no_grad():
        m.center.copy_(torch.randn(D, dtype=torch.float64))
        m.encoder.weight.copy_(torch.randn(W, D, dtype=torch.float64))
        m.decoder.weight.copy_(torch.randn(D, W, dtype=torch.float64))
        m.project_()

    x = torch.randn(N, D, dtype=torch.float64)
    # Force row 0 to equal center -> all zeros after ReLU (active=0 on row 0)
    x[0] = m.center

    recon, z = m(x)
    # Explicit per-row hand calculation of ReLU + top-k scatter + decoder + center
    pre = F.relu((x - m.center) @ m.encoder.weight.T)
    z_ref = torch.zeros(N, W, dtype=torch.float64)
    for i in range(N):
        row = pre[i].tolist()
        top_idx = sorted(range(W), key=lambda j: row[j], reverse=True)[:k]
        for j in top_idx:
            z_ref[i, j] = row[j]
    recon_ref = m.center + z_ref @ m.decoder.weight.T

    torch.testing.assert_close(z, z_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(recon, recon_ref, rtol=1e-12, atol=1e-12)
    assert (z[0] == 0).all()

    # Hand-checked stats()
    st = stats(m, x)
    assert set(st.keys()) == {"n", "nmse", "active", "used"}
    assert st["n"] == N
    exp_nmse = float(
        (recon_ref - x).pow(2).sum().item()
        / max((x - x.mean(dim=0, keepdim=True)).pow(2).sum().item(), 1e-12)
    )
    exp_active = float((z_ref > 0).sum(dim=-1).double().mean().item())
    exp_used = int((z_ref > 0).any(dim=0).sum().item())
    assert abs(st["nmse"] - exp_nmse) <= 1e-12
    assert abs(st["active"] - exp_active) <= 1e-12
    assert st["used"] == exp_used

    # Constant x (zero centered energy) yields finite nmse without NaN
    x_const = m.center.unsqueeze(0).expand(4, D).clone()
    st_const = stats(m, x_const)
    assert st_const["nmse"] == 0.0 and st_const["active"] == 0.0 and st_const["used"] == 0


def test_bf16_autocast_and_double_gradcheck():
    torch.manual_seed(43)
    B, T, D, W, k = 2, 5, 8, 12, 3
    m32 = ReadDictionary(D, W, k)
    x32 = torch.randn(B, T, D)

    # FP32 reference
    recon_ref, z_ref = m32(x32)

    # CPU BF16 autocast: topk/scatter run cleanly via float32 path, grads finite
    m32.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        recon_bf, z_bf = m32(x32)
        loss = (recon_bf.float() - x32).pow(2).mean()
    assert z_bf.dtype == torch.bfloat16
    assert ((z_bf > 0).sum(dim=-1) <= k).all()
    torch.testing.assert_close(z_bf.float(), z_ref, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(recon_bf.float(), recon_ref, rtol=3e-2, atol=3e-2)
    loss.backward()
    for p in m32.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().max().item() > 0.0

    # Pure bfloat16 module & input without autocast also works
    m_pure_bf = ReadDictionary(D, W, k).to(dtype=torch.bfloat16)
    recon_p, z_p = m_pure_bf(x32.to(dtype=torch.bfloat16))
    assert recon_p.dtype == torch.bfloat16 and z_p.dtype == torch.bfloat16
    assert ((z_p > 0).sum(dim=-1) <= k).all()

    # Double-precision gradcheck on encode & forward (use distinct values to stay away from topk ties)
    torch.manual_seed(53)
    m64 = ReadDictionary(6, 10, 3).double()
    x64 = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: m64(t)[0], (x64,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Directional finite-difference check on encoder.weight and decoder.weight
    m64.zero_grad(set_to_none=True)
    m64(x64.detach())[0].square().sum().backward()
    dirs = [torch.randn_like(p) for p in m64.parameters()]
    analytic = sum((p.grad * d).sum() for p, d in zip(m64.parameters(), dirs))
    eps = 1e-6
    with torch.no_grad():
        for p, d in zip(m64.parameters(), dirs):
            p.add_(d, alpha=eps)
        loss_p = m64(x64.detach())[0].square().sum()
        for p, d in zip(m64.parameters(), dirs):
            p.add_(d, alpha=-2.0 * eps)
        loss_m = m64(x64.detach())[0].square().sum()
        for p, d in zip(m64.parameters(), dirs):
            p.add_(d, alpha=eps)
    numeric = (loss_p - loss_m) / (2.0 * eps)
    torch.testing.assert_close(analytic, numeric, rtol=1e-5, atol=1e-5)


def test_fit_learns_sparse_dictionary_determinism_and_rng_isolation():
    # Generate clean synthetic sparse-dictionary data: N=256, D=10, 14 true atoms, 2 active per sample
    gen = torch.Generator(device="cpu")
    gen.manual_seed(701)
    N, D, atoms = 256, 10, 14
    true_dict = torch.randn((D, atoms), generator=gen)
    true_dict = true_dict / true_dict.norm(dim=0, keepdim=True)
    mean_shift = torch.randn((1, D), generator=gen) * 2.0
    codes = torch.zeros((N, atoms))
    for i in range(N):
        chosen = torch.randperm(atoms, generator=gen)[:2]
        codes[i, chosen] = torch.rand((2,), generator=gen) * 2.0 + 0.5
    x = (mean_shift + codes @ true_dict.T).contiguous()

    rng_before = torch.get_rng_state()
    cuda_rng_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    m1, info1 = fit(x, width=20, k=2, seed=42, steps=250, batch=64, lr=0.01)
    assert torch.equal(torch.get_rng_state(), rng_before)
    if cuda_rng_before is not None:
        assert all(
            torch.equal(a, b)
            for a, b in zip(torch.cuda.get_rng_state_all(), cuda_rng_before)
        )

    # Exact determinism for identical seed
    m2, info2 = fit(x, width=20, k=2, seed=42, steps=250, batch=64, lr=0.01)
    assert torch.equal(torch.get_rng_state(), rng_before)
    if cuda_rng_before is not None:
        assert all(
            torch.equal(a, b)
            for a, b in zip(torch.cuda.get_rng_state_all(), cuda_rng_before)
        )
        fit(x.cuda(), width=20, k=2, seed=42, steps=4, batch=64, lr=0.01)
        assert torch.equal(torch.get_rng_state(), rng_before)
        assert all(
            torch.equal(a, b)
            for a, b in zip(torch.cuda.get_rng_state_all(), cuda_rng_before)
        )
    assert info1 == info2
    for key in m1.state_dict():
        assert torch.equal(m1.state_dict()[key], m2.state_dict()[key])

    # Different seed produces different model
    m3, _ = fit(x, width=20, k=2, seed=99, steps=20, batch=64, lr=0.01)
    assert not torch.allclose(m1.decoder.weight, m3.decoder.weight)

    # JSON serializability, center fixed to mean, decoder unit-norm, and strong reconstruction drop
    dumped = json.dumps(info1)
    assert isinstance(dumped, str)
    torch.testing.assert_close(m1.center, x.mean(dim=0), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(m1.decoder.weight.norm(dim=0), torch.ones(20), rtol=1e-5, atol=1e-5)
    assert info1["final_nmse"] < 0.25 * info1["init_nmse"]
    assert info1["final_nmse"] < 0.15

    st = stats(m1, x)
    assert abs(st["nmse"] - info1["final_nmse"]) <= 1e-12
    assert 0.0 < st["active"] <= 2.0
    assert st["used"] >= 2


def test_invalid_arguments():
    with pytest.raises(ValueError):
        ReadDictionary(0, 4, 1)
    with pytest.raises(ValueError):
        ReadDictionary(4, 0, 1)
    with pytest.raises(ValueError):
        ReadDictionary(4, 4, 0)
    with pytest.raises(ValueError):
        ReadDictionary(4, 4, 5)
    with pytest.raises(ValueError):
        ReadDictionary(4, 4, True)

    x = torch.randn(8, 4)
    with pytest.raises(TypeError):
        fit(x.double(), width=6, k=2, seed=0)
    with pytest.raises(ValueError):
        fit(x.clone().requires_grad_(True), width=6, k=2, seed=0)
    x_nan = x.clone()
    x_nan[0, 0] = float("nan")
    with pytest.raises(ValueError):
        fit(x_nan, width=6, k=2, seed=0)
    with pytest.raises(ValueError):
        fit(x, width=6, k=7, seed=0)
    with pytest.raises(ValueError):
        fit(x, width=6, k=2, seed=-1)
    with pytest.raises(ValueError):
        fit(x, width=6, k=2, seed=0, steps=-1)
    with pytest.raises(ValueError):
        fit(x, width=6, k=2, seed=0, batch=0)
    with pytest.raises(ValueError):
        fit(x, width=6, k=2, seed=0, lr=0.0)

    m = ReadDictionary(4, 6, 2)
    with pytest.raises(ValueError):
        stats(m, torch.randn(8, 5))


if __name__ == "__main__":
    test_init_project_zero_column_and_arbitrary_leading_dims()
    test_manual_topk_encode_forward_and_stats()
    test_bf16_autocast_and_double_gradcheck()
    test_fit_learns_sparse_dictionary_determinism_and_rng_isolation()
    test_invalid_arguments()
    print("All read_dictionary tests passed.")
