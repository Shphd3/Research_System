"""CPU unit tests for atom_patch greedy target-blind counterfactuals and FWHT rotate."""
from __future__ import annotations

import math

import pytest
import torch

from atom_patch import greedy, rotate


def _naive_greedy_ref(
    delta: torch.Tensor,
    values: torch.Tensor,
    directions: torch.Tensor,
    k: int,
) -> dict[str, torch.Tensor]:
    """Explicit per-row, per-step, per-atom residual-norm reference implementation."""
    n_rows, dim_l = delta.shape
    dim_m = values.shape[1]
    d_f = delta.float()
    v_f = values.float()
    dir_f = directions.float()

    indices = torch.full((n_rows, k), -1, dtype=torch.long)
    updates = torch.zeros((n_rows, k, dim_l), dtype=torch.float32)
    gain = torch.zeros((n_rows, k), dtype=torch.float32)
    remaining = torch.zeros((n_rows, k + 1), dtype=torch.float32)

    for n in range(n_rows):
        r = d_f[n].clone()
        remaining[n, 0] = r.square().sum()
        used: set[int] = set()
        stopped = False
        for s in range(k):
            if stopped:
                remaining[n, s + 1] = remaining[n, s]
                continue
            cur_rem = remaining[n, s]
            best_m = -1
            best_g = 0.0
            for m in range(dim_m):
                if m in used:
                    continue
                cand_u = v_f[n, m] * dir_f[m]
                cand_g = float((cur_rem - (r - cand_u).square().sum()).item())
                if cand_g > best_g:
                    best_g = cand_g
                    best_m = m
            if best_m < 0:
                stopped = True
                remaining[n, s + 1] = cur_rem
            else:
                used.add(best_m)
                upd = v_f[n, best_m] * dir_f[best_m]
                r = r - upd
                new_rem = r.square().sum()
                indices[n, s] = best_m
                updates[n, s] = upd
                remaining[n, s + 1] = new_rem
                gain[n, s] = cur_rem - new_rem

    return dict(indices=indices, updates=updates, gain=gain, remaining=remaining)


def _sylvester_hadamard(m: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < m:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(m))


def test_greedy_matches_explicit_loop_and_preserves_inputs() -> None:
    gen = torch.Generator().manual_seed(101)
    n_rows, dim_m, dim_l, k = 6, 16, 12, 5
    directions = torch.randn(dim_m, dim_l, generator=gen) * 0.4
    values = torch.randn(n_rows, dim_m, generator=gen)
    values[0, ::3] = 0.0  # mix of positive, negative, and zero activation diffs
    # Build delta with some sparse atom combinations plus noise.
    delta = values @ directions * 0.3 + torch.randn(n_rows, dim_l, generator=gen) * 0.2

    d_snap, v_snap, dir_snap = delta.clone(), values.clone(), directions.clone()
    out = greedy(delta, values, directions, k=k)
    ref = _naive_greedy_ref(delta, values, directions, k=k)

    # Inputs untouched.
    assert torch.equal(delta, d_snap)
    assert torch.equal(values, v_snap)
    assert torch.equal(directions, dir_snap)

    # Exact shapes & dtypes.
    assert out["indices"].shape == (n_rows, k) and out["indices"].dtype == torch.long
    assert out["updates"].shape == (n_rows, k, dim_l) and out["updates"].dtype == torch.float32
    assert out["gain"].shape == (n_rows, k) and out["gain"].dtype == torch.float32
    assert out["remaining"].shape == (n_rows, k + 1) and out["remaining"].dtype == torch.float32

    assert torch.equal(out["indices"], ref["indices"])
    assert torch.allclose(out["updates"], ref["updates"], atol=1e-6)
    assert torch.allclose(out["gain"], ref["gain"], atol=1e-5)
    assert torch.allclose(out["remaining"], ref["remaining"], atol=1e-5)

    # Individual updates sum to total reduction; remaining telescopes with gain; no duplicate indices.
    final_resid = delta.float() - out["updates"].sum(dim=1)
    assert torch.allclose(final_resid.square().sum(dim=-1), out["remaining"][:, -1], atol=1e-5)
    assert torch.allclose(out["gain"], out["remaining"][:, :-1] - out["remaining"][:, 1:], atol=1e-6)
    for n in range(n_rows):
        picked = [int(i) for i in out["indices"][n].tolist() if i >= 0]
        assert len(picked) == len(set(picked))


def test_greedy_top1_tie_break_oversized_harmful_and_multistep_stopping() -> None:
    # Orthogonal unit directions [4, 4] for clean hand-verified behavior.
    directions = torch.eye(4, dtype=torch.float32)
    # Row 0: exact top-1 recovery on atom 2 with negative value (-3.0), stops at step 1..3.
    # Row 1: exact tie between atoms 1 and 3 (both gain 4.0) -> must pick 1 first, then 3, then stop.
    # Row 2: atom 0 has oversized magnitude (v=10 vs delta=1 -> gain=-80 < 0), no positive gain -> all -1.
    # Row 3: 2 useful atoms (0 and 2), atom 1 harmful, atom 3 zero -> takes 2 steps then stops.
    delta = torch.tensor(
        [
            [0.0, 0.0, -3.0, 0.0],
            [0.0, 2.0, 0.0, -2.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.5, 0.2, -1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    values = torch.tensor(
        [
            [0.0, 0.0, -3.0, 0.0],
            [0.0, 2.0, 0.0, -2.0],
            [10.0, 0.0, 0.0, 0.0],
            [1.5, 5.0, -1.0, 0.0],
        ],
        dtype=torch.float32,
    )

    # k = 1 (top-1)
    out1 = greedy(delta, values, directions, k=1)
    assert out1["indices"].tolist() == [[2], [1], [-1], [0]]
    assert torch.allclose(out1["remaining"][0, 1], torch.tensor(0.0), atol=1e-6)

    # k = 6 (> M = 4): tests multi-step early stop & k > M safety.
    out = greedy(delta, values, directions, k=6)
    assert out["indices"][0].tolist() == [2, -1, -1, -1, -1, -1]
    assert out["indices"][1].tolist() == [1, 3, -1, -1, -1, -1]
    assert out["indices"][2].tolist() == [-1, -1, -1, -1, -1, -1]
    assert out["indices"][3].tolist() == [0, 2, -1, -1, -1, -1]

    # Stopped steps are exact no-ops.
    assert torch.all(out["updates"][0, 1:] == 0.0)
    assert torch.all(out["gain"][0, 1:] == 0.0)
    assert torch.all(out["updates"][2] == 0.0)
    assert torch.all(out["gain"][2] == 0.0)
    assert torch.allclose(out["remaining"][2], torch.ones(7), atol=1e-6)
    assert torch.allclose(out["remaining"][1, 2:], torch.zeros(5), atol=1e-6)
    assert torch.allclose(out["remaining"][3, 2:], torch.full((5,), 0.04), atol=1e-6)


def test_greedy_zeros_single_row_empty_batch_and_validation() -> None:
    # All-zero inputs.
    out_z = greedy(torch.zeros(3, 5), torch.zeros(3, 4), torch.zeros(4, 5), k=3)
    assert torch.all(out_z["indices"] == -1)
    assert torch.all(out_z["updates"] == 0.0)
    assert torch.all(out_z["gain"] == 0.0)
    assert torch.all(out_z["remaining"] == 0.0)

    # Single row (N=1).
    d1 = torch.tensor([[2.0, -1.0]])
    v1 = torch.tensor([[1.0, -0.5, 2.0]])
    dir1 = torch.tensor([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    o1 = greedy(d1, v1, dir1, k=2)
    assert o1["indices"].shape == (1, 2) and o1["indices"][0].tolist() == [0, 1]
    assert torch.allclose(o1["remaining"][0], torch.tensor([5.0, 2.0, 1.0]), atol=1e-6)

    # Empty batch (N=0), empty M=0, empty L=0, k=0.
    o_empty_n = greedy(torch.empty(0, 4), torch.empty(0, 8), torch.randn(8, 4), k=3)
    assert o_empty_n["indices"].shape == (0, 3) and o_empty_n["updates"].shape == (0, 3, 4)
    assert o_empty_n["gain"].shape == (0, 3) and o_empty_n["remaining"].shape == (0, 4)

    o_empty_m = greedy(torch.ones(2, 4), torch.empty(2, 0), torch.empty(0, 4), k=2)
    assert torch.all(o_empty_m["indices"] == -1)
    assert torch.allclose(o_empty_m["remaining"], torch.full((2, 3), 4.0))

    o_empty_l = greedy(torch.empty(2, 0), torch.ones(2, 4), torch.empty(4, 0), k=2)
    assert torch.all(o_empty_l["indices"] == -1) and o_empty_l["updates"].shape == (2, 2, 0)

    o_k0 = greedy(torch.ones(2, 4), torch.ones(2, 3), torch.ones(3, 4), k=0)
    assert o_k0["indices"].shape == (2, 0) and o_k0["remaining"].shape == (2, 1)
    assert torch.allclose(o_k0["remaining"], torch.full((2, 1), 4.0))

    # Validation errors.
    with pytest.raises(ValueError):
        greedy(torch.zeros(2, 4), torch.zeros(2, 3), torch.zeros(3, 4), k=-1)
    with pytest.raises(ValueError):
        greedy(torch.zeros(2, 4), torch.zeros(2, 3), torch.zeros(3, 4), k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        greedy(torch.zeros(2, 4), torch.zeros(3, 3), torch.zeros(3, 4), k=2)
    with pytest.raises(ValueError):
        greedy(torch.zeros(2, 4), torch.zeros(2, 3), torch.zeros(4, 4), k=2)
    with pytest.raises(ValueError):
        greedy(torch.zeros(2, 4), torch.zeros(2, 3), torch.zeros(3, 5), k=2)
    with pytest.raises(TypeError):
        greedy(torch.zeros(2, 4, dtype=torch.long), torch.zeros(2, 3), torch.zeros(3, 4), k=2)


@pytest.mark.parametrize("dim_m", [1, 2, 4, 8, 64])
def test_rotate_preserves_product_norms_involution_and_matches_hadamard(dim_m: int) -> None:
    gen = torch.Generator().manual_seed(200 + dim_m)
    values = torch.randn(5, dim_m, generator=gen)
    directions = torch.randn(dim_m, 11, generator=gen)
    v_snap, d_snap = values.clone(), directions.clone()

    rv, rd = rotate(values, directions)
    assert torch.equal(values, v_snap) and torch.equal(directions, d_snap)
    assert rv.shape == values.shape and rv.dtype == torch.float32
    assert rd.shape == directions.shape and rd.dtype == torch.float32

    # Exact product, row norms, column norms, and involution.
    assert torch.allclose(rv @ rd, values @ directions, atol=1e-4)
    assert torch.allclose(rv.norm(dim=-1), values.norm(dim=-1), atol=1e-5)
    assert torch.allclose(rd.norm(dim=0), directions.norm(dim=0), atol=1e-5)

    v_back, d_back = rotate(rv, rd)
    assert torch.allclose(v_back, values, atol=1e-5)
    assert torch.allclose(d_back, directions, atol=1e-5)

    # Explicit matrix check for M <= 8.
    if dim_m <= 8:
        h_mat = _sylvester_hadamard(dim_m)
        assert torch.allclose(rv, values @ h_mat, atol=1e-6)
        assert torch.allclose(rd, h_mat @ directions, atol=1e-6)


def test_rotate_empty_and_validation() -> None:
    rv0, rd0 = rotate(torch.empty(0, 8), torch.randn(8, 5))
    assert rv0.shape == (0, 8) and rd0.shape == (8, 5)
    rv1, rd1 = rotate(torch.randn(3, 8), torch.empty(8, 0))
    assert rv1.shape == (3, 8) and rd1.shape == (8, 0)

    for bad_m in (0, 3, 6, 12, 100):
        with pytest.raises(ValueError):
            rotate(torch.zeros(2, bad_m), torch.zeros(bad_m, 4))
    with pytest.raises(ValueError):
        rotate(torch.zeros(2, 8), torch.zeros(4, 4))
    with pytest.raises(TypeError):
        rotate(torch.zeros(2, 8, dtype=torch.long), torch.zeros(8, 4))


def test_autocast_disabled_and_fp32_outputs() -> None:
    gen = torch.Generator().manual_seed(303)
    delta = torch.randn(4, 12, generator=gen)
    values = torch.randn(4, 16, generator=gen)
    directions = torch.randn(16, 12, generator=gen) * 0.3

    ref_g = greedy(delta, values, directions, k=4)
    ref_rv, ref_rd = rotate(values, directions)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        ac_g = greedy(delta, values, directions, k=4)
        ac_rv, ac_rd = rotate(values, directions)
        bf_g = greedy(delta.to(torch.bfloat16), values.to(torch.bfloat16), directions.to(torch.bfloat16), k=4)
        bf_rv, bf_rd = rotate(values.to(torch.bfloat16), directions.to(torch.bfloat16))

    # Autocast must be disabled internally -> exact FP32 match with non-autocast FP32 inputs.
    assert torch.equal(ac_g["indices"], ref_g["indices"])
    for key in ("updates", "gain", "remaining"):
        assert ac_g[key].dtype == torch.float32 and torch.equal(ac_g[key], ref_g[key])
        assert bf_g[key].dtype == torch.float32 and torch.isfinite(bf_g[key]).all()
    assert ac_rv.dtype == torch.float32 and ac_rd.dtype == torch.float32
    assert torch.equal(ac_rv, ref_rv) and torch.equal(ac_rd, ref_rd)
    assert bf_rv.dtype == torch.float32 and bf_rd.dtype == torch.float32
    assert torch.allclose(bf_rv @ bf_rd, values.to(torch.bfloat16).float() @ directions.to(torch.bfloat16).float(), atol=1e-4)
