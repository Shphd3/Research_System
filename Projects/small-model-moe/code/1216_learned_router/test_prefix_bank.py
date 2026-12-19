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

import learn
from prefix_bank import PrefixBank, PrefixRouter


def _sample_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h = torch.tensor(
        [
            [1.0, -0.5, 0.25, 0.75, -1.0],
            [-0.5, 1.0, 0.5, -0.25, 0.5],
            [0.25, 0.5, -1.0, 1.0, -0.25],
            [-1.0, -0.25, 0.75, 0.5, 1.0],
        ]
    )
    q = torch.tensor(
        [
            [[1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]],
            [[-1.0, -1.0, 1.0], [1.0, 1.0, -1.0]],
            [[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]],
            [[-1.0, 1.0, -1.0], [1.0, -1.0, -1.0]],
        ]
    )
    y = torch.tensor(
        [
            [[-1.0, -1.0, 1.0], [1.0, 1.0, 1.0]],
            [[-1.0, 1.0, 1.0], [1.0, -1.0, -1.0]],
            [[1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
            [[-1.0, 1.0, -1.0], [1.0, -1.0, -1.0]],
        ]
    )
    return h, q, y


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_init_parity_across_split_and_no_idle_params(kind: str) -> None:
    saved_rng = torch.get_rng_state()
    try:
        m_split = PrefixBank(dim=3, experts=2, context=5, kind=kind, split=True, width=10)
        rng_after = torch.get_rng_state()
        torch.set_rng_state(saved_rng)
        m_raw = PrefixBank(dim=3, experts=2, context=5, kind=kind, split=False, width=10)
        assert torch.equal(rng_after, torch.get_rng_state())
        # Consecutive initialization (before restoring RNG) draws different random parameters.
        m_other = PrefixBank(dim=3, experts=2, context=5, kind=kind, split=True, width=10)
    finally:
        torch.set_rng_state(saved_rng)

    assert isinstance(m_split, learn.RoutedBank)
    assert isinstance(m_split.router, PrefixRouter)

    expected_names = {"delta", "router.head.weight", "router.head.bias"}
    if kind == "mlp":
        expected_names |= {"router.proj.weight", "router.proj.bias"}
    assert set(dict(m_split.named_parameters()).keys()) == expected_names
    assert set(dict(m_raw.named_parameters()).keys()) == expected_names

    # Identical seed/dims/kind produces bit-identical initial parameters regardless of split.
    for name, p_split in m_split.named_parameters():
        assert torch.equal(p_split, dict(m_raw.named_parameters())[name])

    assert not torch.equal(m_split.delta, m_other.delta)
    assert not torch.equal(m_split.router.head.weight, m_other.router.head.weight)


@pytest.mark.parametrize("kind", ["linear", "mlp"])
@pytest.mark.parametrize("split", [True, False])
def test_no_labels_record_independence_and_permutation(kind: str, split: bool) -> None:
    assert list(inspect.signature(PrefixBank.forward).parameters.keys()) == ["self", "h", "q"]
    assert list(inspect.signature(PrefixRouter.forward).parameters.keys()) == ["self", "h"]

    h_base, q_base, _ = _sample_inputs()
    model = PrefixBank(dim=3, experts=2, context=5, kind=kind, split=split, width=8)
    logits, gate = model(h_base, q_base)
    assert logits.shape == (4, 2, 3, 3)
    assert gate.shape == (4, 3)

    # Single-record calls match batched slices.
    for i in range(4):
        l_i, g_i = model(h_base[i : i + 1], q_base[i : i + 1])
        assert torch.allclose(l_i, logits[i : i + 1], atol=1e-6)
        assert torch.allclose(g_i, gate[i : i + 1], atol=1e-6)

    # Perturbing other rows has zero effect on row 0 and zero cross-row gradient.
    h_pert = h_base.clone()
    h_pert[1:] = -50.0 * h_base[1:]
    _, gate_pert = model(h_pert, q_base)
    assert torch.allclose(gate[0], gate_pert[0], atol=1e-6)

    h_req = h_base.clone().requires_grad_(True)
    _, gate_req = model(h_req, q_base)
    (gate_req[0] * torch.tensor([1.0, -0.5, 0.25])).sum().backward()
    assert h_req.grad is not None
    assert torch.equal(h_req.grad[1:], torch.zeros((3, 5)))
    assert h_req.grad[0].abs().sum() > 0

    # Batch permutation equivariance.
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    logits_p, gate_p = model(h_base[perm], q_base[perm])
    assert torch.allclose(logits_p, logits[perm], atol=1e-6)
    assert torch.allclose(gate_p, gate[perm], atol=1e-6)


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_split_two_level_probabilities_and_gradients(kind: str) -> None:
    h, _, _ = _sample_inputs()
    m_split = PrefixBank(dim=3, experts=3, context=5, kind=kind, split=True, width=8)
    m_raw = PrefixBank(dim=3, experts=3, context=5, kind=kind, split=False, width=8)
    m_raw.load_state_dict(m_split.state_dict())

    h_req = h.clone().requires_grad_(True)
    z = m_raw.router(h)
    logp = m_split.router(h_req)

    expected_p0 = F.logsigmoid(z[:, :1])
    expected_sub = F.logsigmoid(-z[:, :1]) + F.log_softmax(z[:, 1:], dim=-1)
    expected = torch.cat([expected_p0, expected_sub], dim=-1)
    assert torch.allclose(logp, expected, atol=1e-6)
    assert torch.allclose(torch.exp(logp).sum(dim=-1), torch.ones(4), atol=1e-6)
    assert torch.allclose(torch.logsumexp(logp, dim=-1), torch.zeros(4), atol=1e-6)
    assert torch.allclose(F.log_softmax(logp, dim=-1), logp, atol=1e-6)

    # Stability under large magnitude prefix vectors.
    h_large = h * 500.0
    logp_large = m_split.router(h_large)
    assert torch.isfinite(logp_large).all()
    assert torch.allclose(torch.exp(logp_large).sum(dim=-1), torch.ones(4), atol=1e-6)

    # Gradients flow to both bypass logit z0 and sub-expert logits z_sub.
    weights = torch.tensor([[1.0, -0.5, 0.25, 0.75]]).expand(4, 4)
    (logp * weights).sum().backward()
    assert h_req.grad is not None and torch.isfinite(h_req.grad).all() and h_req.grad.abs().sum() > 0
    assert m_split.router.head.weight.grad is not None
    assert m_split.router.head.weight.grad[0].abs().sum() > 0
    assert m_split.router.head.weight.grad[1:].abs().sum() > 0


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("top", [0, 2])
def test_bypass_consistency_and_route_loss_integration(split: bool, top: int) -> None:
    h, q, y = _sample_inputs()
    model = PrefixBank(dim=3, experts=2, context=5, kind="mlp", split=split, width=8)

    # Bypass and expert logits match learn.RoutedBank.logits identically.
    ref_bank = learn.RoutedBank(dim=3, experts=2, kind="outer")
    with torch.no_grad():
        ref_bank.delta.copy_(model.delta)
    logits, gate = model(h, q)
    assert torch.equal(logits, ref_bank.logits(q))
    assert torch.allclose(logits[:, :, 0, :], math.log(999.0) * q)

    # Full-code probability normalization over all 2^3 = 8 codes with learn.route_loss.
    all_codes = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)), dtype=torch.float32)
    q_rep = q[:, :1, :].expand(4, 8, 3)
    y_rep = all_codes.unsqueeze(0).expand(4, 8, 3)
    logits_all, gate_all = model(h, q_rep)
    nll_all = learn.route_loss(logits_all, y_rep, gate_all, top=top)
    assert nll_all.shape == (4, 8)
    assert torch.allclose(torch.exp(-nll_all).sum(dim=1), torch.ones(4), atol=1e-6)

    # End-to-end backward through learn.route_loss updates delta and router parameters.
    loss = learn.route_loss(logits, y, gate, top=top).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"
        assert param.grad.abs().sum() > 0, f"zero grad for {name}"

    # When z0 strongly favors bypass (split=True), route_loss on y == q equals -D*log(0.999).
    if split and top == 0:
        m_byp = PrefixBank(dim=3, experts=2, context=5, kind="linear", split=True)
        with torch.no_grad():
            m_byp.router.head.weight.zero_()
            m_byp.router.head.bias.copy_(torch.tensor([50.0, 0.0, 0.0]))
        l_byp, g_byp = m_byp(h, q)
        nll_byp = learn.route_loss(l_byp, q, g_byp, top=0)
        assert torch.allclose(nll_byp, torch.full((4, 2), -3.0 * math.log(0.999)), atol=1e-5)


@pytest.mark.parametrize("kind", ["linear", "mlp"])
@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("top", [0, 2])
def test_single_expert_compatibility(kind: str, split: bool, top: int) -> None:
    h, q, y = _sample_inputs()
    model = PrefixBank(dim=3, experts=1, context=5, kind=kind, split=split, width=8)
    logits, gate = model(h, q)
    assert logits.shape == (4, 2, 2, 3)
    assert gate.shape == (4, 2)

    if split:
        assert torch.allclose(torch.exp(gate).sum(dim=-1), torch.ones(4), atol=1e-6)

    all_codes = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)), dtype=torch.float32)
    l_all, g_all = model(h, q[:, :1, :].expand(4, 8, 3))
    nll_all = learn.route_loss(l_all, all_codes.unsqueeze(0).expand(4, 8, 3), g_all, top=top)
    assert torch.allclose(torch.exp(-nll_all).sum(dim=1), torch.ones(4), atol=1e-6)

    loss = learn.route_loss(logits, y, gate, top=top).mean()
    loss.backward()
    assert model.delta.grad is not None and torch.isfinite(model.delta.grad).all()
    assert model.delta.grad.abs().sum() > 0
    assert model.router.head.weight.grad is not None
    assert torch.isfinite(model.router.head.weight.grad).all()
    assert model.router.head.weight.grad[0].abs().sum() > 0
    if split:
        # With E=1, log_softmax over the single sub-expert is constant 0 -> exact 0 grad on row 1.
        assert torch.equal(
            model.router.head.weight.grad[1],
            torch.zeros_like(model.router.head.weight.grad[1]),
        )


def test_validation_and_empty_batches() -> None:
    with pytest.raises(ValueError):
        PrefixBank(dim=0, experts=2, context=4)
    with pytest.raises(ValueError):
        PrefixBank(dim=3, experts=0, context=4)
    with pytest.raises(ValueError):
        PrefixBank(dim=3, experts=2, context=0)
    with pytest.raises(ValueError):
        PrefixBank(dim=3, experts=2, context=4, kind="outer")
    with pytest.raises(TypeError):
        PrefixBank(dim=3, experts=2, context=4, split=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PrefixBank(dim=3, experts=2, context=4, width=0)

    for kind in ("linear", "mlp"):
        for split in (True, False):
            m = PrefixBank(dim=3, experts=2, context=4, kind=kind, split=split, width=8)
            l0, g0 = m(torch.empty((0, 4)), torch.empty((0, 2, 3)))
            assert l0.shape == (0, 2, 3, 3) and g0.shape == (0, 3)
            lk0, gk0 = m(torch.ones((2, 4)), torch.empty((2, 0, 3)))
            assert lk0.shape == (2, 0, 3, 3) and gk0.shape == (2, 3)

    m = PrefixBank(dim=3, experts=2, context=4)
    with pytest.raises(ValueError):
        m(torch.ones((2, 5)), torch.ones((2, 1, 3)))
    with pytest.raises(ValueError):
        m(torch.ones((2, 4)), torch.ones((3, 1, 3)))
    with pytest.raises(ValueError):
        m(torch.tensor([[float("nan"), 0.0, 0.0, 0.0]]), torch.ones((1, 1, 3)))
