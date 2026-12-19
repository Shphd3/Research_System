from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from gates import Bank

MODES = ("flat", "shared", "residual", "nested")


def _explicit_per_sample_reference(
    bank: Bank, x: torch.Tensor, z: torch.Tensor
) -> dict[str, torch.Tensor]:
    b_size = x.shape[0]
    deltas = []
    weights_list = []
    scores_list = []
    counts = torch.zeros(8, dtype=torch.float32, device=x.device)

    for b in range(b_size):
        xb = x[b]
        zb = z[b]
        sb = zb @ bank.router.weight.T

        y_first = [F.gelu(xb @ bank.w1[e]) @ bank.w2[e] for e in range(4)]

        if bank.mode == "residual":
            x_second = xb + y_first[0]
            refine_in = xb
        elif bank.mode == "nested":
            p = int(torch.argmax(sb[:4]).item())
            x_second = xb + y_first[p]
            refine_in = x_second
        else:
            x_second = xb
            refine_in = xb

        y_second = [
            F.gelu(x_second @ bank.w1[e]) @ bank.w2[e] for e in range(4, 8)
        ]
        y_all = y_first + y_second

        scores_b = torch.cat(
            [sb[:4], sb[4:] + refine_in @ bank.refine.weight.T], dim=0
        )

        if bank.mode == "flat":
            top2 = torch.topk(scores_b, k=2).indices
            i0, i1 = int(top2[0].item()), int(top2[1].item())
        elif bank.mode == "nested":
            i0 = p
            i1 = int(torch.argmax(scores_b[4:]).item()) + 4
        else:
            i0 = 0
            i1 = int(torch.argmax(scores_b[1:]).item()) + 1

        sel_scores = torch.stack([scores_b[i0], scores_b[i1]])
        sel_w = F.softmax(sel_scores.float(), dim=0).to(scores_b.dtype)
        delta_b = sel_w[0] * y_all[i0] + sel_w[1] * y_all[i1]

        w_b = torch.zeros(8, dtype=scores_b.dtype, device=x.device)
        w_b = w_b.scatter(
            0, torch.tensor([i0, i1], dtype=torch.long, device=x.device), sel_w
        )

        deltas.append(delta_b)
        weights_list.append(w_b)
        scores_list.append(scores_b)
        counts[i0] += 1.0
        counts[i1] += 1.0

    delta = torch.stack(deltas, dim=0)
    weights = torch.stack(weights_list, dim=0)
    scores = torch.stack(scores_list, dim=0)
    loads = (counts / (2.0 * b_size)).detach()

    if bank.mode == "flat":
        probs = F.softmax(scores.float(), dim=-1)
        aux = 8.0 * torch.dot(loads, probs.mean(dim=0))
    elif bank.mode == "nested":
        probs_first = F.softmax(scores[:, :4].float(), dim=-1)
        probs_second = F.softmax(scores[:, 4:].float(), dim=-1)
        aux = 0.5 * (
            4.0 * torch.dot(2.0 * loads[:4], probs_first.mean(dim=0))
            + 4.0 * torch.dot(2.0 * loads[4:], probs_second.mean(dim=0))
        )
    else:
        probs = F.softmax(scores[:, 1:].float(), dim=-1)
        aux = 7.0 * torch.dot(2.0 * loads[1:], probs.mean(dim=0))

    return {
        "delta": delta,
        "aux": aux,
        "weights": weights,
        "scores": scores,
        "loads": loads,
    }


@pytest.mark.parametrize("mode", MODES)
def test_forward_and_gradients_match_explicit_reference(mode: str) -> None:
    torch.manual_seed(17)
    dim, hidden, batch = 12, 20, 9
    bank = Bank(dim=dim, hidden=hidden, mode=mode)
    bank_ref = Bank(dim=dim, hidden=hidden, mode=mode)
    bank_ref.load_state_dict(bank.state_dict())

    x = torch.randn(batch, dim, requires_grad=True)
    z = torch.randn(batch, dim, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    z_ref = z.detach().clone().requires_grad_(True)
    grad_w = torch.randn(batch, dim)

    out = bank(x, z)
    ref = _explicit_per_sample_reference(bank_ref, x_ref, z_ref)

    assert set(out.keys()) == {"delta", "aux", "weights", "scores", "loads"}
    assert out["delta"].shape == (batch, dim)
    assert out["aux"].shape == ()
    assert out["weights"].shape == (batch, 8)
    assert out["scores"].shape == (batch, 8)
    assert out["loads"].shape == (8,)
    assert not out["loads"].requires_grad

    for key in ("delta", "aux", "weights", "scores", "loads"):
        assert torch.allclose(out[key], ref[key], atol=1e-5, rtol=1e-5), key

    loss = (out["delta"] * grad_w).sum() + 0.3 * out["aux"]
    loss_ref = (ref["delta"] * grad_w).sum() + 0.3 * ref["aux"]
    loss.backward()
    loss_ref.backward()

    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(z.grad, z_ref.grad, atol=1e-5, rtol=1e-5)

    for (name, p), (_, p_ref) in zip(
        bank.named_parameters(), bank_ref.named_parameters()
    ):
        assert p.grad is not None, name
        assert torch.allclose(p.grad, p_ref.grad, atol=1e-5, rtol=1e-5), name


def test_param_count_order_state_dict_and_same_seed_identity() -> None:
    dim, hidden = 16, 24
    expected_names = ["w1", "w2", "router.weight", "refine.weight"]
    expected_total = 16 * dim * hidden + 12 * dim

    banks = {}
    for mode in MODES:
        torch.manual_seed(2025)
        banks[mode] = Bank(dim=dim, hidden=hidden, mode=mode)

    base = banks["flat"]
    for mode, bank in banks.items():
        names = [n for n, _ in bank.named_parameters()]
        assert names == expected_names, mode
        assert list(bank.named_buffers()) == [], mode
        assert sum(p.numel() for p in bank.parameters()) == expected_total, mode

        for key in expected_names:
            assert torch.equal(
                bank.state_dict()[key], base.state_dict()[key]
            ), (mode, key)

    for src in MODES:
        for dst in MODES:
            banks[dst].load_state_dict(banks[src].state_dict(), strict=True)


@pytest.mark.parametrize("mode", MODES)
def test_two_selected_experts_loads_aux_and_equal_bmm_count(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(99)
    dim, hidden, batch = 10, 14, 16
    bank = Bank(dim=dim, hidden=hidden, mode=mode)
    x = torch.randn(batch, dim)
    z = torch.randn(batch, dim)

    orig_bmm = torch.bmm
    bmm_calls = 0

    def counting_bmm(*args, **kwargs):
        nonlocal bmm_calls
        bmm_calls += 1
        return orig_bmm(*args, **kwargs)

    monkeypatch.setattr(torch, "bmm", counting_bmm)
    out = bank(x, z)

    assert bmm_calls == 4

    weights = out["weights"]
    loads = out["loads"]
    scores = out["scores"]
    aux = out["aux"]

    active = weights > 0
    assert torch.equal(active.sum(dim=-1), torch.full((batch,), 2))
    assert torch.all(weights >= 0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch), atol=1e-6)

    if mode in ("shared", "residual"):
        assert torch.all(active[:, 0])
        assert torch.equal(active[:, 1:].sum(dim=-1), torch.ones(batch, dtype=torch.long))
        assert torch.isclose(loads[0], torch.tensor(0.5))
    elif mode == "nested":
        assert torch.equal(active[:, :4].sum(dim=-1), torch.ones(batch, dtype=torch.long))
        assert torch.equal(active[:, 4:].sum(dim=-1), torch.ones(batch, dtype=torch.long))
        assert torch.isclose(loads[:4].sum(), torch.tensor(0.5))
        assert torch.isclose(loads[4:].sum(), torch.tensor(0.5))

    expected_loads = active.float().sum(dim=0) / (2.0 * batch)
    assert not loads.requires_grad
    assert torch.allclose(loads, expected_loads, atol=0.0, rtol=0.0)
    assert torch.isclose(loads.sum(), torch.tensor(1.0))

    assert aux.shape == ()
    assert aux.requires_grad
    if mode == "flat":
        expected_aux = 8.0 * torch.dot(
            loads, F.softmax(scores.float(), dim=-1).mean(dim=0)
        )
    elif mode == "nested":
        expected_aux = 0.5 * (
            4.0
            * torch.dot(
                2.0 * loads[:4], F.softmax(scores[:, :4].float(), dim=-1).mean(dim=0)
            )
            + 4.0
            * torch.dot(
                2.0 * loads[4:], F.softmax(scores[:, 4:].float(), dim=-1).mean(dim=0)
            )
        )
    else:
        expected_aux = 7.0 * torch.dot(
            2.0 * loads[1:], F.softmax(scores[:, 1:].float(), dim=-1).mean(dim=0)
        )
    assert torch.allclose(aux, expected_aux, atol=1e-6, rtol=1e-6)


def test_changing_x_does_not_affect_nested_first_choice() -> None:
    torch.manual_seed(7)
    dim, hidden, batch = 16, 24, 15
    bank = Bank(dim=dim, hidden=hidden, mode="nested")

    z = torch.randn(batch, dim)
    x_a = torch.randn(batch, dim)
    x_b = -4.0 * x_a + torch.randn(batch, dim)

    out_a = bank(x_a, z)
    out_b = bank(x_b, z)

    expected_p = torch.argmax(bank.router(z)[:, :4], dim=-1)
    p_a = torch.argmax(out_a["weights"][:, :4], dim=-1)
    p_b = torch.argmax(out_b["weights"][:, :4], dim=-1)

    assert torch.equal(p_a, expected_p)
    assert torch.equal(p_b, expected_p)
    assert torch.equal(out_a["weights"][:, :4] > 0, out_b["weights"][:, :4] > 0)
    assert torch.equal(out_a["scores"][:, :4], out_b["scores"][:, :4])


def test_nested_second_stage_and_refine_depend_on_first_stage_output() -> None:
    torch.manual_seed(11)
    dim, hidden = 12, 16
    bank = Bank(dim=dim, hidden=hidden, mode="nested")
    x = torch.randn(1, dim)
    z = torch.randn(1, dim)

    out_before = bank(x, z)
    p = int(torch.argmax(bank.router(z)[0, :4]).item())
    unselected = (p + 1) % 4

    bank_other = Bank(dim=dim, hidden=hidden, mode="nested")
    bank_other.load_state_dict(bank.state_dict())
    with torch.no_grad():
        bank_other.w2[unselected].zero_()
    out_unselected = bank_other(x, z)
    assert torch.equal(out_before["scores"], out_unselected["scores"])
    assert torch.equal(out_before["delta"], out_unselected["delta"])

    bank_zero_p = Bank(dim=dim, hidden=hidden, mode="nested")
    bank_zero_p.load_state_dict(bank.state_dict())
    with torch.no_grad():
        bank_zero_p.w2[p].zero_()
    out_zero_p = bank_zero_p(x, z)
    assert torch.equal(out_before["scores"][:, :4], out_zero_p["scores"][:, :4])
    assert not torch.allclose(
        out_before["scores"][:, 4:], out_zero_p["scores"][:, 4:]
    )


def test_residual_refine_uses_x_while_second_stage_uses_residual() -> None:
    torch.manual_seed(13)
    dim, hidden = 12, 16
    bank = Bank(dim=dim, hidden=hidden, mode="residual")
    x = torch.randn(4, dim)
    z = torch.randn(4, dim)

    out_before = bank(x, z)

    bank_zero_0 = Bank(dim=dim, hidden=hidden, mode="residual")
    bank_zero_0.load_state_dict(bank.state_dict())
    with torch.no_grad():
        bank_zero_0.w2[0].zero_()
    out_zero_0 = bank_zero_0(x, z)

    assert torch.equal(out_before["scores"], out_zero_0["scores"])
    assert not torch.allclose(out_before["delta"], out_zero_0["delta"])


def test_structural_checks() -> None:
    with pytest.raises(ValueError):
        Bank(dim=8, hidden=16, mode="flat", experts=4)
    with pytest.raises(ValueError):
        Bank(dim=8, hidden=16, mode="invalid", experts=8)
