"""CPU unit tests for standalone FP32 TopKSAE and feature frequency/ablation utilities."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from topk_sae import TopKSAE, frequency


def _naive_encode_decode(
    sae: TopKSAE, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z = F.relu(F.linear(x.float() - sae.b_dec.float(), sae.encoder.float(), sae.b_enc.float()))
    values, idx = torch.topk(z, k=sae.k, dim=-1)
    # Explicit gathered sum without dense scatter.
    gathered = sae.decoder.float()[idx]  # [..., k, D]
    xhat = sae.b_dec.float() + (values.unsqueeze(-1) * gathered).sum(dim=-2)
    return xhat, idx, values


def test_init_center_unit_norms_and_parameter_independence() -> None:
    torch.manual_seed(11)
    sae0 = TopKSAE(dim=16, width=48, k=4)
    assert sae0.b_dec.dtype == torch.float32
    assert sae0.b_enc.dtype == torch.float32
    assert sae0.encoder.dtype == torch.float32
    assert sae0.decoder.dtype == torch.float32
    assert torch.all(sae0.b_dec == 0.0)
    assert torch.all(sae0.b_enc == 0.0)
    assert torch.allclose(sae0.decoder.norm(dim=-1), torch.ones(48), atol=1e-6)
    assert torch.equal(sae0.encoder, sae0.decoder)
    assert sae0.encoder is not sae0.decoder and sae0.encoder.data_ptr() != sae0.decoder.data_ptr()

    # Mutating encoder must not mutate decoder.
    with torch.no_grad():
        sae0.encoder[0].add_(1.0)
    assert not torch.equal(sae0.encoder[0], sae0.decoder[0])

    # Provided center is copied independently into b_dec.
    center = torch.linspace(-2.0, 2.0, 16, dtype=torch.float64)
    sae_c = TopKSAE(dim=16, width=32, k=4, center=center)
    assert sae_c.b_dec.dtype == torch.float32
    assert torch.allclose(sae_c.b_dec, center.float(), atol=1e-6)
    center.zero_()
    assert sae_c.b_dec.abs().max() > 1.0


@pytest.mark.parametrize("lead_shape", [(), (5,), (2, 4), (2, 2, 3), (0,)])
def test_naive_encode_decode_and_arbitrary_leading_dims(lead_shape: tuple[int, ...]) -> None:
    torch.manual_seed(23)
    sae = TopKSAE(dim=12, width=32, k=5, center=torch.randn(12) * 0.5)
    with torch.no_grad():
        sae.b_enc.normal_(0.0, 0.2)
    x = torch.randn(*lead_shape, 12)

    xhat, idx, values = sae(x)
    idx_e, val_e = sae.encode(x)
    xhat_d = sae.decode(idx_e, val_e)

    assert idx.shape == (*lead_shape, 5) and idx.dtype == torch.long
    assert values.shape == (*lead_shape, 5) and values.dtype == torch.float32
    assert xhat.shape == (*lead_shape, 12) and xhat.dtype == torch.float32
    assert torch.equal(idx, idx_e) and torch.equal(values, val_e)
    assert torch.allclose(xhat, xhat_d, atol=1e-6)

    if x.numel() > 0:
        ref_xhat, ref_idx, ref_val = _naive_encode_decode(sae, x)
        assert torch.equal(idx, ref_idx)
        assert torch.allclose(values, ref_val, atol=1e-6)
        assert torch.allclose(xhat, ref_xhat, atol=1e-5)

    # Edge cases: k == width, k == 1, dim == 1, and duplicate indices in manual decode.
    sae_full = TopKSAE(dim=1, width=4, k=4)
    x1 = torch.tensor([[2.0], [-1.5]])
    xh1, i1, v1 = sae_full(x1)
    r1, _, _ = _naive_encode_decode(sae_full, x1)
    assert torch.allclose(xh1, r1, atol=1e-6)

    dup_idx = torch.tensor([[3, 3, 1]], dtype=torch.long)
    dup_val = torch.tensor([[0.4, 0.6, 2.0]], dtype=torch.float32)
    exp_dup = sae.b_dec + 1.0 * sae.decoder[3] + 2.0 * sae.decoder[1]
    assert torch.allclose(sae.decode(dup_idx, dup_val)[0], exp_dup, atol=1e-6)


def test_decoder_grad_projection_renorm_and_bf16_autocast() -> None:
    torch.manual_seed(37)
    sae = TopKSAE(dim=16, width=40, k=6, center=torch.randn(16) * 0.3)
    sae_ref = TopKSAE(dim=16, width=40, k=6)
    sae_ref.load_state_dict(sae.state_dict())

    # Safe no-op when decoder.grad is None.
    sae.project_grad()

    x = torch.randn(3, 5, 16)
    xhat, _, _ = sae(x)
    loss = (xhat - x).pow(2).mean()
    loss.backward()

    ref_xhat, _, _ = _naive_encode_decode(sae_ref, x)
    (ref_xhat - x).pow(2).mean().backward()

    # Dense-scatter backward matches naive gathered backward on every parameter.
    for (n1, p1), (n2, p2) in zip(sae.named_parameters(), sae_ref.named_parameters()):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"Grad mismatch on {n1}"

    # Verify directional derivative projection removes exact component parallel to decoder rows.
    g_before = sae.decoder.grad.clone()
    d = sae.decoder.detach()
    expected_proj = g_before - (g_before * d).sum(dim=-1, keepdim=True) * d

    sae.project_grad()
    assert torch.allclose(sae.decoder.grad, expected_proj, atol=1e-6)
    assert torch.allclose((sae.decoder.grad * d).sum(dim=-1), torch.zeros(40), atol=1e-6)

    # Simulated update + renorm restores exact unit norm on all rows.
    with torch.no_grad():
        sae.decoder.add_(sae.decoder.grad, alpha=-0.25)
    sae.renorm()
    assert torch.allclose(sae.decoder.norm(dim=-1), torch.ones(40), atol=1e-6)
    assert torch.isfinite(sae.decoder).all()

    # CPU BF16 autocast forward, backward, project_grad, renorm remain finite and unit-norm.
    sae.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        xhat_bf, idx_bf, val_bf = sae(x)
        bf_loss = (xhat_bf - x).pow(2).mean()
    assert xhat_bf.dtype == torch.float32 and torch.isfinite(xhat_bf).all()
    assert val_bf.dtype == torch.float32 and torch.isfinite(val_bf).all()
    assert idx_bf.shape == (3, 5, 6)
    bf_loss.backward()
    sae.project_grad()
    for name, p in sae.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"
    with torch.no_grad():
        sae.decoder.add_(sae.decoder.grad, alpha=-0.1)
    sae.renorm()
    assert torch.allclose(sae.decoder.norm(dim=-1), torch.ones(40), atol=1e-6)


@pytest.mark.parametrize("lead_shape", [(), (6,), (2, 4)])
def test_remove_intervention_identities_and_dedup(lead_shape: tuple[int, ...]) -> None:
    torch.manual_seed(51)
    sae = TopKSAE(dim=12, width=32, k=5, center=torch.randn(12) * 0.7)
    x = torch.randn(*lead_shape, 12)

    with torch.no_grad():
        xhat, idx, values = sae(x)
        residual = x - xhat

        # 1. Removing empty set leaves x unchanged.
        empty = torch.empty(0, dtype=torch.long)
        assert torch.equal(sae.remove(x, idx, values, empty), x)

        # 2. Removing all features (or all active non-zero features) leaves residual + b_dec.
        all_ids = torch.arange(sae.width, dtype=torch.long)
        x_none = sae.remove(x, idx, values, all_ids)
        assert torch.allclose(x_none, residual + sae.b_dec, atol=1e-5)

        active_ids = torch.unique(idx[values > 0])
        x_no_active = sae.remove(x, idx, values, active_ids)
        assert torch.allclose(x_no_active, residual + sae.b_dec, atol=1e-5)

        # 3. Removing a subset matches explicit naive subtraction and deduplicates repeated ids.
        sub_ids = torch.tensor([1, 4, 9, 15, 22], dtype=torch.long)
        dup_ids = torch.tensor([1, 4, 4, 9, 15, 1, 22], dtype=torch.long)
        x_sub = sae.remove(x, idx, values, sub_ids)
        x_dup = sae.remove(x, idx, values, dup_ids)
        assert torch.equal(x_sub, x_dup)

        sub_set = set(sub_ids.tolist())
        mask = torch.tensor([int(i) in sub_set for i in idx.reshape(-1)]).reshape(idx.shape)
        naive_contrib = (values.masked_fill(~mask, 0.0).unsqueeze(-1) * sae.decoder[idx]).sum(dim=-2)
        assert torch.allclose(x_sub, x - naive_contrib, atol=1e-5)

        # 4. Removing features not present in idx leaves x unchanged.
        present = set(idx.reshape(-1).tolist())
        absent = [i for i in range(sae.width) if i not in present]
        if absent:
            x_abs = sae.remove(x, idx, values, torch.tensor(absent, dtype=torch.long))
            assert torch.allclose(x_abs, x, atol=1e-6)


def test_frequency_positive_only_repeats_and_batch_additivity() -> None:
    width = 10
    # Batch A: includes repeated features within a row, across rows, and exact zero values.
    idx_a = torch.tensor(
        [
            [[1, 3, 1], [3, 5, 0]],
            [[7, 1, 5], [9, 3, 2]],
        ],
        dtype=torch.long,
    )
    val_a = torch.tensor(
        [
            [[2.0, 0.0, 1.5], [0.5, 3.0, 0.0]],
            [[0.0, 4.0, 0.0], [1.25, 2.5, 0.0]],
        ],
        dtype=torch.float32,
    )
    idx_b = torch.tensor([[[1, 5, 9], [3, 7, 1]]], dtype=torch.long)
    val_b = torch.tensor([[[0.5, 0.0, 0.75], [1.0, 2.0, 0.0]]], dtype=torch.float32)

    cnt_a, sum_a = frequency(idx_a, val_a, width=width)
    cnt_b, sum_b = frequency(idx_b, val_b, width=width)
    cnt_all, sum_all = frequency(
        torch.cat([idx_a, idx_b], dim=0),
        torch.cat([val_a, val_b], dim=0),
        width=width,
    )

    # Expected counts for batch A (strictly values > 0):
    # feat 1: 2.0, 1.5, 4.0 -> count 3, sum 7.5
    # feat 3: 0.0 (ignored), 0.5, 2.5 -> count 2, sum 3.0
    # feat 5: 3.0, 0.0 (ignored) -> count 1, sum 3.0
    # feat 9: 1.25 -> count 1, sum 1.25; all others 0.
    exp_cnt_a = torch.tensor([0, 3, 0, 2, 0, 1, 0, 0, 0, 1], dtype=torch.long)
    exp_sum_a = torch.tensor([0.0, 7.5, 0.0, 3.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.25])
    assert torch.equal(cnt_a, exp_cnt_a)
    assert torch.allclose(sum_a, exp_sum_a, atol=1e-6)

    # Additive across batches.
    assert torch.equal(cnt_a + cnt_b, cnt_all)
    assert torch.allclose(sum_a + sum_b, sum_all, atol=1e-6)

    # Empty tensors return zeros.
    c0, s0 = frequency(torch.empty(0, 3, dtype=torch.long), torch.empty(0, 3), width=width)
    assert torch.equal(c0, torch.zeros(width, dtype=torch.long))
    assert torch.equal(s0, torch.zeros(width, dtype=torch.float32))


def test_save_reload_and_invalid_inputs(tmp_path: Path) -> None:
    torch.manual_seed(61)
    sae = TopKSAE(dim=8, width=20, k=3, center=torch.randn(8))
    with torch.no_grad():
        sae.b_enc.normal_(0.0, 0.1)
    ckpt = tmp_path / "sae.pt"
    torch.save(sae.state_dict(), ckpt)

    reloaded = TopKSAE(dim=8, width=20, k=3)
    reloaded.load_state_dict(torch.load(ckpt, map_location="cpu"))

    x = torch.randn(2, 4, 8)
    ids = torch.tensor([2, 7, 13], dtype=torch.long)
    with torch.no_grad():
        xh1, i1, v1 = sae(x)
        xh2, i2, v2 = reloaded(x)
        assert torch.equal(i1, i2) and torch.equal(v1, v2) and torch.equal(xh1, xh2)
        assert torch.equal(sae.remove(x, i1, v1, ids), reloaded.remove(x, i2, v2, ids))

    # Constructor validation.
    for args in ((0, 10, 2), (8, 0, 2), (8, 10, 0), (8, 10, 11)):
        with pytest.raises(ValueError):
            TopKSAE(*args)
    with pytest.raises(TypeError):
        TopKSAE(True, 10, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TopKSAE(8, 10, 2, center=torch.zeros(7))
    with pytest.raises(ValueError):
        TopKSAE(8, 10, 2, center=torch.tensor([float("nan")] * 8))

    # Method & frequency validation.
    with pytest.raises(ValueError):
        sae.encode(torch.zeros(2, 7))
    with pytest.raises(TypeError):
        sae.encode(torch.zeros(2, 8, dtype=torch.long))
    with pytest.raises(ValueError):
        sae.decode(torch.tensor([[20, 0, 1]], dtype=torch.long), torch.ones(1, 3))
    with pytest.raises(ValueError):
        sae.decode(torch.tensor([[0, 1, 2]], dtype=torch.long), torch.ones(1, 2))
    with pytest.raises(ValueError):
        sae.remove(x, i1, v1, torch.zeros((1, 2), dtype=torch.long))
    with pytest.raises(ValueError):
        sae.remove(x, i1, v1, torch.tensor([25], dtype=torch.long))
    with pytest.raises(ValueError):
        frequency(torch.tensor([10], dtype=torch.long), torch.tensor([1.0]), width=10)
    with pytest.raises(ValueError):
        frequency(torch.tensor([0, 1], dtype=torch.long), torch.tensor([1.0]), width=10)
    with pytest.raises(ValueError):
        frequency(torch.tensor([0], dtype=torch.long), torch.tensor([1.0]), width=0)
