from __future__ import annotations

import inspect
import itertools
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from learn import HistoryRouter, RoutedBank, route_loss


def _sample_history() -> tuple[torch.Tensor, torch.Tensor]:
    hx = torch.tensor(
        [
            [[1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [-1.0, -1.0, -1.0]],
            [[-1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, -1.0]],
        ]
    )
    hy = torch.tensor(
        [
            [[-1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0]],
            [[-1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, -1.0]],
        ]
    )
    return hx, hy


@pytest.mark.parametrize(
    ("kind", "expected_feat"),
    [("outer", 16), ("mean", 8), ("mlp", 12), ("factor", 12)],
)
def test_random_init_without_global_seed_change(kind: str, expected_feat: int) -> None:
    b1 = RoutedBank(dim=4, experts=3, kind=kind, width=12)
    b2 = RoutedBank(dim=4, experts=3, kind=kind, width=12)

    assert b1.delta.shape == (3, 4, 4)
    assert b1.router.head.weight.shape == (4, expected_feat)
    assert b1.router.head.bias.shape == (4,)
    assert not torch.equal(b1.delta, b2.delta)
    assert not torch.equal(b1.router.head.weight, b2.router.head.weight)
    assert not torch.equal(b1.router.head.bias, b2.router.head.bias)

    if kind == "factor":
        assert b1.router.proj_x.bias is None
        assert b1.router.proj_r.bias is None


@pytest.mark.parametrize("kind", ["outer", "mean", "mlp", "factor"])
def test_all_kinds_leave_one_out_permutation_and_k0_k1(kind: str) -> None:
    hx, hy = _sample_history()  # [2, 4, 3]
    router = HistoryRouter(dim=3, experts=2, kind=kind, width=8)

    loo = router.leave_one_out(hx, hy)
    assert loo.shape == (2, 4, 3)

    # Every leave-one-out position i must match forward() on the K-1 remaining records.
    for i in range(4):
        keep = [j for j in range(4) if j != i]
        expected_i = router(hx[:, keep, :], hy[:, keep, :])
        assert torch.allclose(loo[:, i, :], expected_i, atol=1e-6)

    # History permutation invariance for forward() and equivariance for leave_one_out().
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    assert torch.allclose(router(hx[:, perm, :], hy[:, perm, :]), router(hx, hy), atol=1e-6)
    assert torch.allclose(
        router.leave_one_out(hx[:, perm, :], hy[:, perm, :]),
        loo[:, perm, :],
        atol=1e-6,
    )

    # K=0 pools to zero features (-> head.bias); K=1 leave-one-out matches K=0.
    empty = torch.empty((2, 0, 3))
    out_k0 = router(empty, empty)
    assert out_k0.shape == (2, 3)
    assert torch.allclose(out_k0, router.head.bias.unsqueeze(0).expand(2, -1))

    loo_k1 = router.leave_one_out(hx[:, :1, :], hy[:, :1, :])
    assert loo_k1.shape == (2, 1, 3)
    assert torch.allclose(loo_k1, out_k0.unsqueeze(1))
    assert router.leave_one_out(empty, empty).shape == (2, 0, 3)


@pytest.mark.parametrize("kind", ["outer", "mean", "mlp", "factor"])
def test_leave_one_out_held_out_target_has_zero_grad_and_no_effect(kind: str) -> None:
    assert list(inspect.signature(RoutedBank.forward).parameters.keys()) == [
        "self",
        "hx",
        "hy",
        "q",
    ]
    hx_base, hy_base = _sample_history()
    router = HistoryRouter(dim=3, experts=2, kind=kind, width=8)
    route_weights = torch.tensor([[1.0, -0.5, 0.25], [-0.75, 0.5, 1.25]])

    for i in range(4):
        hx = hx_base.clone().requires_grad_(True)
        hy = hy_base.clone().requires_grad_(True)
        loo = router.leave_one_out(hx, hy)
        (loo[:, i, :] * route_weights).sum().backward()

        assert hy.grad is not None
        assert hx.grad is not None
        assert torch.equal(hy.grad[:, i, :], torch.zeros((2, 3)))
        assert torch.equal(hx.grad[:, i, :], torch.zeros((2, 3)))

        # Drastic perturbation of held-out answer hy[:, i] leaves loo[:, i] bit-identical.
        hy_perturbed = hy_base.clone()
        hy_perturbed[:, i, :] = -50.0 * hy_base[:, i, :]
        loo_perturbed = router.leave_one_out(hx_base, hy_perturbed)
        assert torch.equal(loo[:, i, :].detach(), loo_perturbed[:, i, :].detach())

    # K=1 leave-one-out has no dependence on the single history item.
    hx1 = hx_base[:, :1, :].clone().requires_grad_(True)
    hy1 = hy_base[:, :1, :].clone().requires_grad_(True)
    router.leave_one_out(hx1, hy1).sum().backward()
    assert hx1.grad is None
    assert hy1.grad is None


def test_bypass_and_expert_logits() -> None:
    hx, hy = _sample_history()  # K_h = 4
    q = hx[:, :3, :]  # K_q = 3 != K_h
    bank = RoutedBank(dim=3, experts=2, kind="outer")

    logits, gate = bank(hx, hy, q)
    assert logits.shape == (2, 3, 3, 3)
    assert gate.shape == (2, 3)

    # Channel 0 is fixed log(999) * q -> bit probability 0.999 on matching target q.
    assert torch.allclose(logits[:, :, 0, :], math.log(999.0) * q)
    assert torch.allclose(torch.sigmoid(logits[:, :, 0, :] * q), torch.full((2, 3, 3), 0.999))

    # Expert channels e=0..E-1 equal 2*q + q @ delta[e].
    for e in range(2):
        expected_e = 2.0 * q + torch.matmul(q, bank.delta[e])
        assert torch.allclose(logits[:, :, e + 1, :], expected_e, atol=1e-6)

    # Bypass-only gate gives exact NLL = -D * log(0.999) when y == q.
    bypass_gate = torch.tensor([[100.0, -100.0, -100.0], [100.0, -100.0, -100.0]])
    nll = route_loss(logits, q, bypass_gate, top=0)
    expected_nll = torch.full((2, 3), -3.0 * math.log(0.999))
    assert torch.allclose(nll, expected_nll, atol=1e-5)


@pytest.mark.parametrize("experts", [1, 3])
@pytest.mark.parametrize("top", [0, 2])
@pytest.mark.parametrize("gate_ndim", [2, 3])
def test_single_expert_and_full_code_probability_normalization(
    experts: int,
    top: int,
    gate_ndim: int,
) -> None:
    bank = RoutedBank(dim=3, experts=experts, kind="mean")
    with torch.no_grad():
        bank.delta.copy_(
            torch.arange(experts * 9, dtype=torch.float32).reshape(experts, 3, 3) * 0.05 - 0.2
        )
    all_codes = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)), dtype=torch.float32)
    q_single = torch.tensor([[[1.0, -1.0, 1.0]], [[-1.0, 1.0, -1.0]]])  # [2, 1, 3]
    q_rep = q_single.expand(2, 8, 3)
    y_rep = all_codes.unsqueeze(0).expand(2, 8, 3)
    logits = bank.logits(q_rep)  # [2, 8, E+1, 3]

    base_gate = torch.arange((experts + 1) * 2, dtype=torch.float32).reshape(2, experts + 1) * 0.4
    gate = base_gate if gate_ndim == 2 else base_gate.unsqueeze(1).expand(2, 8, experts + 1)

    nll = route_loss(logits, y_rep, gate, top=top)
    assert nll.shape == (2, 8)
    assert torch.isfinite(nll).all()
    assert (nll >= 0.0).all()
    assert torch.allclose(torch.exp(-nll).sum(dim=1), torch.ones(2), atol=1e-6)


def test_top2_routing_isolation_and_end_to_end_gradients() -> None:
    bank = RoutedBank(dim=2, experts=3, kind="outer")
    with torch.no_grad():
        bank.delta.copy_(
            torch.tensor(
                [
                    [[0.4, -0.2], [0.1, 0.3]],
                    [[-0.5, 0.3], [0.2, -0.4]],
                    [[0.2, 0.5], [-0.3, 0.1]],
                ]
            )
        )
    q = torch.tensor([[[1.0, -1.0], [-1.0, 1.0]], [[1.0, 1.0], [-1.0, -1.0]]])
    y = torch.tensor([[[-1.0, -1.0], [1.0, 1.0]], [[-1.0, 1.0], [1.0, -1.0]]])
    logits = bank.logits(q)  # [2, 2, 4, 2]

    # Columns 0 (bypass) and 2 (expert 1) are top-2; columns 1 (expert 0) and 3 (expert 2) excluded.
    gate = torch.tensor([[2.0, -1.0, 1.0, -2.0], [1.5, -1.5, 0.5, -2.5]], requires_grad=True)
    nll = route_loss(logits, y, gate, top=2)

    # Compare against manual 2-route mixture over columns [0, 2].
    logw_02 = F.log_softmax(gate[:, [0, 2]], dim=-1).unsqueeze(1)
    bit_02 = F.logsigmoid(logits[:, :, [0, 2], :] * y.unsqueeze(2)).sum(dim=-1)
    expected_nll = -torch.logsumexp(logw_02 + bit_02, dim=-1)
    assert torch.allclose(nll, expected_nll, atol=1e-6)

    nll.mean().backward()
    assert gate.grad is not None and torch.isfinite(gate.grad).all()
    assert torch.equal(gate.grad[:, [1, 3]], torch.zeros((2, 2)))
    assert gate.grad[:, [0, 2]].abs().sum() > 0

    assert bank.delta.grad is not None and torch.isfinite(bank.delta.grad).all()
    assert torch.equal(bank.delta.grad[0], torch.zeros((2, 2)))
    assert torch.equal(bank.delta.grad[2], torch.zeros((2, 2)))
    assert bank.delta.grad[1].abs().sum() > 0

    # End-to-end gradient flow through leave_one_out + logits + route_loss across all kinds.
    hx, hy = _sample_history()
    for kind in ("outer", "mean", "mlp", "factor"):
        for experts in (1, 2):
            for top in (0, 2):
                model = RoutedBank(dim=3, experts=experts, kind=kind, width=8)
                loo_gate = model.router.leave_one_out(hx, hy)
                all_logits = model.logits(hx)
                loss = route_loss(all_logits, hy, loo_gate, top=top).mean()
                loss.backward()
                for name, param in model.named_parameters():
                    assert param.grad is not None, f"missing grad for {kind} E={experts} top={top} {name}"
                    assert torch.isfinite(param.grad).all(), f"non-finite grad for {kind} {name}"
                    assert param.grad.abs().sum() > 0, f"zero grad for {kind} E={experts} top={top} {name}"


def test_validation_and_empty_batches() -> None:
    with pytest.raises(ValueError):
        HistoryRouter(dim=0, experts=2)
    with pytest.raises(ValueError):
        HistoryRouter(dim=2, experts=0)
    with pytest.raises(ValueError):
        HistoryRouter(dim=2, experts=2, kind="bad")
    with pytest.raises(ValueError):
        HistoryRouter(dim=2, experts=2, width=0)
    with pytest.raises(ValueError):
        RoutedBank(dim=2, experts=2, kind="bad")

    bank = RoutedBank(dim=3, experts=2, kind="outer")
    empty_q = torch.empty((2, 0, 3))
    empty_h = torch.empty((2, 0, 3))
    logits_e, gate_e = bank(empty_h, empty_h, empty_q)
    assert logits_e.shape == (2, 0, 3, 3)
    assert gate_e.shape == (2, 3)
    assert route_loss(logits_e, empty_q, gate_e, top=2).shape == (2, 0)

    with pytest.raises(ValueError):
        bank(torch.ones((2, 2, 3)), torch.ones((2, 2, 3)), torch.ones((3, 2, 3)))
    with pytest.raises(ValueError):
        route_loss(torch.ones((2, 2, 3, 3)), torch.ones((2, 2, 3)), torch.ones((2, 3)), top=-1)
    with pytest.raises(ValueError):
        route_loss(torch.ones((2, 2, 3, 3)), torch.ones((2, 2, 3)), torch.ones((2, 4)))
    with pytest.raises(ValueError):
        bank.logits(torch.tensor([[[float("nan"), 1.0, 1.0]]]))
