"""CPU unit tests for local_tree.tree_weights."""
from __future__ import annotations

import math

import pytest
import torch

import local_tree
from local_tree import tree_weights

ALL_MODES = ("tree", "flat", "product", "coupled", "linear")


def _slow_scalar_ref(
    logits: torch.Tensor,
    mode: str,
    gain: float = 1.0,
    scale: float = 1.0,
    live: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent pure-Python scalar reference implementation."""
    flat = logits.detach().to(torch.float64).reshape(-1, 4)
    prefix = logits.shape[:-1]
    if live is None:
        live_flat = [1.0] * flat.shape[0]
    else:
        live_bcast = torch.broadcast_to(live.detach().to(torch.float64), prefix).reshape(-1)
        live_flat = [float(v.item()) for v in live_bcast]

    inv_s2 = 1.0 / math.sqrt(2.0)
    rows: list[list[float]] = []
    for row, lv in zip(flat, live_flat):
        a, b, c, d = (float(row[0].item()), float(row[1].item()), float(row[2].item()), float(row[3].item()))
        p_raw = 0.5 * (a + b - c - d)
        u_raw = inv_s2 * (a - b)
        v_raw = inv_s2 * (c - d)
        if mode == "linear":
            x, y, z = gain * p_raw, lv * gain * u_raw, lv * gain * v_raw
        elif mode == "flat":
            x = math.tanh(gain * p_raw)
            y = lv * math.tanh(gain * u_raw)
            z = lv * math.tanh(gain * v_raw)
        elif mode == "tree":
            p = math.tanh(gain * p_raw)
            u = math.tanh(gain * u_raw)
            v = math.tanh(gain * v_raw)
            x, y, z = p, lv * (1.0 + p) * u, lv * (1.0 - p) * v
        elif mode == "product":
            p = math.tanh(gain * p_raw)
            up = math.tanh(gain * inv_s2 * (u_raw + v_raw))
            x, y, z = p, lv * (1.0 + p) * up, lv * (1.0 - p) * up
        elif mode == "coupled":
            p = math.tanh(gain * p_raw)
            u = math.tanh(gain * u_raw)
            x, y, z = p, lv * (1.0 + p) * u, lv * (1.0 - p) * (-u)
        else:
            raise ValueError(mode)
        q = [
            0.25 + 0.25 * scale * (x + y),
            0.25 + 0.25 * scale * (x - y),
            0.25 + 0.25 * scale * (-x + z),
            0.25 + 0.25 * scale * (-x - z),
        ]
        rows.append(q)
    return torch.tensor(rows, dtype=torch.float32).reshape(logits.shape)


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("shape", [(4,), (3, 4), (2, 5, 4), (2, 1, 3, 4)])
def test_slow_scalar_reference_shapes_and_zero_input(
    mode: str, shape: tuple[int, ...]
) -> None:
    gen = torch.Generator().manual_seed(101 + len(shape) * 17)
    logits = torch.randn(shape, generator=gen) * 1.8
    orig = logits.clone()

    for gain, scale in ((0.7, 1.0), (1.4, 1.6)):
        q = local_tree.tree_weights(logits, mode, gain=gain, scale=scale)
        ref = _slow_scalar_ref(logits, mode, gain=gain, scale=scale)
        assert q.dtype == torch.float32 and q.shape == shape
        assert torch.equal(logits, orig)
        assert torch.allclose(q, ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(q.sum(dim=-1), torch.ones(shape[:-1]), atol=1e-6)

    # 0-D and prefix-broadcastable live tensors.
    live_0d = torch.tensor(0.35)
    q_0d = tree_weights(logits, mode, gain=1.2, scale=0.8, live=live_0d)
    assert torch.allclose(
        q_0d, _slow_scalar_ref(logits, mode, gain=1.2, scale=0.8, live=live_0d), atol=1e-6
    )
    if len(shape) >= 3:
        live_bcast = torch.rand((shape[0],) + (1,) * (len(shape) - 2), generator=gen)
        q_bc = tree_weights(logits, mode, gain=1.2, scale=1.0, live=live_bcast)
        assert torch.allclose(
            q_bc, _slow_scalar_ref(logits, mode, gain=1.2, scale=1.0, live=live_bcast), atol=1e-6
        )

    # Zero logits -> exact 1/4 everywhere.
    q_zero = tree_weights(torch.zeros(shape), mode, gain=2.0, scale=2.5, live=live_0d)
    assert torch.allclose(q_zero, torch.full(shape, 0.25), atol=1e-7)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_empty_prefix_shapes(mode: str) -> None:
    for shape in ((0, 4), (2, 0, 4), (0, 3, 4)):
        x = torch.empty(shape, dtype=torch.float32)
        q = tree_weights(x, mode, live=torch.tensor(0.5))
        assert q.shape == shape and q.dtype == torch.float32


def test_exact_soft_tree_product_and_coupled_binary_factorizations() -> None:
    gen = torch.Generator().manual_seed(202)
    logits = torch.randn(4, 7, 4, generator=gen) * 3.0
    gain = 1.3
    a, b, c, d = logits.unbind(dim=-1)
    p_raw = 0.5 * (a + b - c - d)
    u_raw = (a - b) / math.sqrt(2.0)
    v_raw = (c - d) / math.sqrt(2.0)

    # 1. tree == soft binary decision tree (scale=1, live=1).
    p_left = torch.sigmoid(2.0 * gain * p_raw)
    p_right = 1.0 - p_left
    p_a_given_l = torch.sigmoid(2.0 * gain * u_raw)
    p_c_given_r = torch.sigmoid(2.0 * gain * v_raw)
    expected_tree = torch.stack(
        (
            p_left * p_a_given_l,
            p_left * (1.0 - p_a_given_l),
            p_right * p_c_given_r,
            p_right * (1.0 - p_c_given_r),
        ),
        dim=-1,
    )
    q_tree = tree_weights(logits, "tree", gain=gain, scale=1.0)
    assert torch.allclose(q_tree, expected_tree, atol=1e-6)

    # 2. product == exact product of two independent binary classifiers.
    p2 = torch.sigmoid(2.0 * gain * (0.5 * (a - b + c - d)))
    expected_prod = torch.stack(
        (
            p_left * p2,
            p_left * (1.0 - p2),
            p_right * p2,
            p_right * (1.0 - p2),
        ),
        dim=-1,
    )
    q_prod = tree_weights(logits, "product", gain=gain, scale=1.0)
    assert torch.allclose(q_prod, expected_prod, atol=1e-6)

    # 3. coupled == shared child classifier with opposite direction on right branch.
    expected_coupled = torch.stack(
        (
            p_left * p_a_given_l,
            p_left * (1.0 - p_a_given_l),
            p_right * (1.0 - p_a_given_l),
            p_right * p_a_given_l,
        ),
        dim=-1,
    )
    q_coupled = tree_weights(logits, "coupled", gain=gain, scale=1.0)
    assert torch.allclose(q_coupled, expected_coupled, atol=1e-6)

    # Non-negativity for tree/product/coupled at scale=1 across extreme logits and live in [0, 1].
    extreme = torch.randn(50, 4, generator=gen) * 15.0
    for mode in ("tree", "product", "coupled"):
        for lv in (0.0, 0.4, 1.0):
            q = tree_weights(extreme, mode, gain=1.5, scale=1.0, live=torch.tensor(lv))
            assert (q >= -1e-7).all()
            assert torch.allclose(q.sum(dim=-1), torch.ones(50), atol=1e-6)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_gradients_zero_components_live_zero_and_jacobian(mode: str) -> None:
    gen = torch.Generator().manual_seed(303)
    w = torch.randn(2, 3, 4, generator=gen)
    logits = (torch.randn(2, 3, 4, generator=gen) * 0.9).requires_grad_(True)
    live = torch.tensor(0.75)

    q = tree_weights(logits, mode, gain=1.1, scale=1.2, live=live)
    (q * w).sum().backward()
    grad = logits.grad
    assert grad is not None and torch.isfinite(grad).all()

    # Central finite-difference Jacobian check.
    eps = 1e-3
    num_grad = torch.zeros_like(logits)
    with torch.no_grad():
        base = logits.detach().clone()
        for b in range(2):
            for t in range(3):
                for j in range(4):
                    lp = base.clone()
                    lm = base.clone()
                    lp[b, t, j] += eps
                    lm[b, t, j] -= eps
                    fp = (tree_weights(lp, mode, gain=1.1, scale=1.2, live=live) * w).sum()
                    fm = (tree_weights(lm, mode, gain=1.1, scale=1.2, live=live) * w).sum()
                    num_grad[b, t, j] = (fp - fm) / (2.0 * eps)
    assert torch.allclose(grad, num_grad, atol=2e-3, rtol=2e-2)

    # Orthonormal basis projections of grad.
    e0 = torch.tensor([0.5, 0.5, 0.5, 0.5])
    ep = torch.tensor([0.5, 0.5, -0.5, -0.5])
    eu = torch.tensor([1.0, -1.0, 0.0, 0.0]) / math.sqrt(2.0)
    ev = torch.tensor([0.0, 0.0, 1.0, -1.0]) / math.sqrt(2.0)
    e_unused_prod = torch.tensor([0.5, -0.5, -0.5, 0.5])

    # Common shift direction e0 always has zero gradient.
    assert torch.allclose((grad * e0).sum(dim=-1), torch.zeros(2, 3), atol=1e-5)
    assert (grad * ep).sum(dim=-1).abs().max().item() > 1e-3

    if mode == "product":
        assert torch.allclose((grad * e_unused_prod).sum(dim=-1), torch.zeros(2, 3), atol=1e-5)
    elif mode == "coupled":
        assert torch.allclose((grad * ev).sum(dim=-1), torch.zeros(2, 3), atol=1e-5)
        assert (grad * eu).sum(dim=-1).abs().max().item() > 1e-3
    else:
        assert (grad * eu).sum(dim=-1).abs().max().item() > 1e-3
        assert (grad * ev).sum(dim=-1).abs().max().item() > 1e-3

    # live = 0 closes all child branches: only parent decision remains, zero grad on u & v.
    logits_z = logits.detach().clone().requires_grad_(True)
    q_z = tree_weights(logits_z, mode, gain=1.1, scale=1.2, live=torch.tensor(0.0))
    assert torch.allclose(q_z[..., 0], q_z[..., 1], atol=1e-6)
    assert torch.allclose(q_z[..., 2], q_z[..., 3], atol=1e-6)
    assert torch.allclose(q_z.sum(dim=-1), torch.ones(2, 3), atol=1e-6)
    (q_z * w).sum().backward()
    gz = logits_z.grad
    assert gz is not None and torch.isfinite(gz).all()
    assert torch.allclose((gz * eu).sum(dim=-1), torch.zeros(2, 3), atol=1e-6)
    assert torch.allclose((gz * ev).sum(dim=-1), torch.zeros(2, 3), atol=1e-6)
    assert (gz * ep).sum(dim=-1).abs().max().item() > 1e-3


def test_tree_parent_modulation_suppresses_inactive_child_gradient() -> None:
    # Strong left parent decision (p -> +1) keeps u gradient alive while suppressing v gradient.
    w = torch.tensor([1.0, -1.0, 1.0, -1.0])
    logits = torch.tensor([10.0, 10.0, -10.0, -10.0], requires_grad=True)
    eu = torch.tensor([1.0, -1.0, 0.0, 0.0]) / math.sqrt(2.0)
    ev = torch.tensor([0.0, 0.0, 1.0, -1.0]) / math.sqrt(2.0)

    (tree_weights(logits, "tree", gain=1.0, scale=1.0) * w).sum().backward()
    g_tree = logits.grad
    assert g_tree is not None
    assert abs((g_tree * eu).sum().item()) > 0.5
    assert abs((g_tree * ev).sum().item()) < 1e-5

    # Compare with flat, where both child branches retain equal unmodulated gradient.
    logits_f = logits.detach().clone().requires_grad_(True)
    (tree_weights(logits_f, "flat", gain=1.0, scale=1.0) * w).sum().backward()
    g_flat = logits_f.grad
    assert g_flat is not None
    assert abs((g_flat * eu).sum().item()) > 0.25
    assert abs((g_flat * ev).sum().item()) > 0.25


@pytest.mark.parametrize("mode", ALL_MODES)
def test_invariances_negative_weights_and_unclamped_scale(mode: str) -> None:
    gen = torch.Generator().manual_seed(404)
    logits = torch.randn(3, 5, 4, generator=gen) * 2.0
    shift = torch.randn(3, 5, 1, generator=gen) * 19.0

    # 1. Constant-offset invariance.
    q0 = tree_weights(logits, mode, gain=1.2, scale=1.5)
    q_sh = tree_weights(logits + shift, mode, gain=1.2, scale=1.5)
    assert torch.allclose(q0, q_sh, atol=1e-5)

    # 2. Unused-direction invariance for product and coupled.
    if mode == "product":
        delta = torch.tensor([1.0, -1.0, -1.0, 1.0]) * 7.5
        assert torch.allclose(tree_weights(logits + delta, mode, gain=1.2, scale=1.5), q0, atol=1e-5)
    elif mode == "coupled":
        delta = torch.tensor([0.0, 0.0, 1.0, -1.0]) * 7.5
        assert torch.allclose(tree_weights(logits + delta, mode, gain=1.2, scale=1.5), q0, atol=1e-5)

    # 3. Signed / negative weights allowed without clamping or re-normalization.
    if mode in ("flat", "linear"):
        # p < 0 and u < 0 -> q0 < 0 even at scale = 1.0.
        l_neg = torch.tensor([-4.0, 2.0, 5.0, 5.0])
        q_neg = tree_weights(l_neg, mode, gain=1.0, scale=1.0)
        assert q_neg[0].item() < 0.0
        assert torch.allclose(q_neg.sum(), torch.tensor(1.0), atol=1e-6)
    else:
        # scale > 1 produces negative entries and entries > 1 without re-normalization.
        l_ext = torch.tensor([6.0, -6.0, -6.0, -6.0])
        q_ext = tree_weights(l_ext, mode, gain=1.0, scale=2.0)
        assert q_ext.max().item() > 1.0 and q_ext.min().item() < 0.0
        assert torch.allclose(q_ext.sum(), torch.tensor(1.0), atol=1e-6)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_bf16_fp16_fp64_and_autocast(mode: str) -> None:
    gen = torch.Generator().manual_seed(505)
    base = torch.randn(2, 4, 4, generator=gen) * 1.5
    w = torch.randn(2, 4, 4, generator=gen)

    for dt in (torch.float16, torch.bfloat16, torch.float64):
        x = base.to(dt)
        q = tree_weights(x, mode, gain=1.1, scale=1.2, live=torch.tensor(0.6, dtype=dt))
        assert q.dtype == torch.float32 and torch.isfinite(q).all()
        assert torch.allclose(q.sum(dim=-1), torch.ones(2, 4), atol=1e-5)

    bf_in = base.to(torch.bfloat16).requires_grad_(True)
    lv_bf = torch.tensor(0.8, dtype=torch.bfloat16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        q_bf = tree_weights(bf_in, mode, gain=1.1, scale=1.2, live=lv_bf)
        loss = (q_bf * w).sum()
    assert q_bf.dtype == torch.float32 and torch.isfinite(q_bf).all()
    assert torch.allclose(q_bf, _slow_scalar_ref(bf_in, mode, gain=1.1, scale=1.2, live=lv_bf), atol=1e-5)
    loss.backward()
    assert bf_in.grad is not None and torch.isfinite(bf_in.grad).all()


def test_invalid_arguments() -> None:
    x = torch.zeros(2, 3, 4)
    with pytest.raises(TypeError):
        tree_weights([[0.0, 0.0, 0.0, 0.0]], "tree")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tree_weights(torch.zeros(2, 4, dtype=torch.int64), "tree")
    with pytest.raises(ValueError):
        tree_weights(torch.tensor(1.0), "tree")
    with pytest.raises(ValueError):
        tree_weights(torch.zeros(2, 3), "tree")
    with pytest.raises(ValueError):
        tree_weights(torch.zeros(2, 5), "tree")
    with pytest.raises(ValueError):
        tree_weights(x, "unknown")
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            tree_weights(x, "tree", gain=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            tree_weights(x, "tree", scale=bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        tree_weights(x, "tree", live=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tree_weights(x, "tree", live=torch.ones(2, 3, dtype=torch.int64))
    with pytest.raises(ValueError):
        tree_weights(x, "tree", live=torch.ones(5))
    with pytest.raises(ValueError):
        tree_weights(x, "tree", live=torch.ones(5, 2, 3))
    with pytest.raises(ValueError):
        tree_weights(torch.zeros(4), "tree", live=torch.ones(1))
