"""CPU unit tests for delta_bank.DeltaBank."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from delta_bank import DeltaBank

ALL_KINDS = ("factor", "full")
ALL_SOURCES = ("innovation", "event", "prediction", "constant")
ALL_ACTIVATIONS = ("tanh", "linear", "relu", "sparse", "positive", "flat")


def _sample_inputs(
    bsz: int, seq_len: int, vocab: int, width: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.long)
    lp = torch.randn(bsz, seq_len, vocab, generator=g).log_softmax(dim=-1)
    u = torch.randn(bsz, seq_len, width, generator=g)
    return x, lp, u


def _step_by_step_reference(
    bank: DeltaBank,
    x: torch.Tensor,
    lp: torch.Tensor,
    u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent per-timestep FP64 reference implementation."""
    bsz, seq_len = x.shape
    q_mat = bank.query.detach().to(torch.float64)
    lags = bank.lags.detach().to(torch.float64)
    mix = bank.mix.detach().to(torch.float64)
    lp_d = lp.detach().to(torch.float64)
    p_d = lp_d.exp()
    u_d = u.detach().to(torch.float64)

    codes = torch.empty((bsz, seq_len, bank.features), dtype=torch.float64)
    deltas = torch.empty((bsz, seq_len, bank.width), dtype=torch.float64)

    for b_idx in range(bsz):
        z_seq: list[torch.Tensor] = []
        for t in range(seq_len):
            a_t = q_mat[x[b_idx, t]]
            if bank.source == "event":
                z_t = a_t
            elif bank.source == "prediction":
                z_t = p_d[b_idx, t] @ q_mat
            elif bank.source == "innovation":
                z_t = a_t if t == 0 else a_t - (p_d[b_idx, t - 1] @ q_mat)
            else:  # "constant"
                z_t = q_mat.mean(dim=0)
            z_seq.append(z_t)

        for t in range(seq_len):
            if bank.activation == "flat":
                c_t = torch.ones(bank.features, dtype=torch.float64)
            else:
                if bank.source == "constant":
                    h_t = 8.0 * lags.sum() * q_mat.mean(dim=0)
                else:
                    h_t = torch.zeros(bank.rank, dtype=torch.float64)
                    for j in range(9):
                        if t - j >= 0:
                            h_t = h_t + lags[j] * z_seq[t - j]
                    h_t = 8.0 * h_t
                b_t = h_t @ mix
                if bank.activation == "tanh":
                    c_t = torch.tanh(b_t)
                elif bank.activation == "linear":
                    c_t = b_t
                elif bank.activation == "relu":
                    c_t = F.relu(b_t)
                elif bank.activation == "sparse":
                    th = torch.tanh(b_t)
                    idx = torch.topk(th.abs(), k=bank.topk).indices
                    c_t = torch.zeros_like(th)
                    c_t[idx] = th[idx]
                    c_t = c_t * math.sqrt(bank.features / bank.topk)
                else:  # "positive"
                    rp = F.relu(b_t)
                    vals, idx = torch.topk(rp, k=bank.topk)
                    c_t = torch.zeros_like(rp)
                    c_t[idx] = vals
                    c_t = c_t * math.sqrt(bank.features / bank.topk)

            codes[b_idx, t] = c_t
            if bank.kind == "factor":
                up_d = bank.up.detach().to(torch.float64)
                down_d = bank.down.detach().to(torch.float64)
                deltas[b_idx, t] = ((u_d[b_idx, t] @ up_d) * c_t) @ down_d
            else:
                bk_d = bank.bank.detach().to(torch.float64)
                acc = torch.zeros(bank.width, dtype=torch.float64)
                for m_idx in range(bank.features):
                    acc = acc + c_t[m_idx] * (u_d[b_idx, t] @ bk_d[m_idx])
                deltas[b_idx, t] = acc

    return deltas.to(torch.float32), codes.to(torch.float32)


def test_parameter_order_seed_parity_zero_start_and_initial_grad() -> None:
    # 1. Exact parameter order, shapes, and seed parity across sources/activations.
    torch.manual_seed(11)
    f_ref = DeltaBank(vocab=23, width=12, features=16, rank=4, kind="factor")
    assert [n for n, _ in f_ref.named_parameters()] == ["query", "lags", "mix", "up", "down"]
    assert f_ref.query.shape == (23, 4)
    assert f_ref.lags.shape == (9,) and torch.allclose(f_ref.lags, torch.full((9,), 1.0 / 3.0))
    assert f_ref.mix.shape == (4, 16)
    assert f_ref.up.shape == (12, 16)
    assert f_ref.down.shape == (16, 12) and torch.equal(f_ref.down, torch.zeros(16, 12))

    for src in ALL_SOURCES:
        for act in ALL_ACTIVATIONS:
            torch.manual_seed(11)
            other = DeltaBank(
                vocab=23, width=12, features=16, rank=4, kind="factor",
                source=src, activation=act, topk=4,
            )
            for (n1, p1), (n2, p2) in zip(f_ref.named_parameters(), other.named_parameters()):
                assert n1 == n2 and torch.equal(p1, p2)

    # 2. Full kind with M=4 and default topk=32 succeeds for non-sparse/positive activations.
    torch.manual_seed(12)
    full_m = DeltaBank(vocab=23, width=12, features=4, rank=4, kind="full")
    assert [n for n, _ in full_m.named_parameters()] == ["query", "lags", "mix", "bank"]
    assert full_m.bank.shape == (4, 12, 12) and torch.equal(full_m.bank, torch.zeros(4, 12, 12))

    # 3. Exact zero output at init, yet down / bank receives non-zero gradient on step 0.
    x, lp, u = _sample_inputs(2, 6, vocab=23, width=12, seed=13)
    target = torch.randn(2, 6, 12, generator=torch.Generator().manual_seed(14))

    for mod, zero_param in ((f_ref, f_ref.down), (full_m, full_m.bank)):
        mod.zero_grad(set_to_none=True)
        d_only = mod(x, lp, u)
        d_pair, codes = mod(x, lp, u, return_codes=True)
        assert torch.equal(d_only, d_pair)
        assert torch.equal(d_only, torch.zeros(2, 6, 12))
        assert d_only.dtype == torch.float32 and codes.dtype == torch.float32
        assert codes.shape == (2, 6, mod.features)
        (d_pair * target).sum().backward()
        assert zero_param.grad is not None and torch.isfinite(zero_param.grad).all()
        assert zero_param.grad.abs().max().item() > 1e-4


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("source", ALL_SOURCES)
@pytest.mark.parametrize("activation", ALL_ACTIVATIONS)
def test_step_by_step_reference_with_nonzero_weights_and_t1(
    kind: str, source: str, activation: str
) -> None:
    features = 10 if kind == "factor" else 4
    topk = 4 if kind == "factor" else 2
    torch.manual_seed(202)
    mod = DeltaBank(
        vocab=19,
        width=8,
        features=features,
        rank=4,
        kind=kind,
        source=source,
        activation=activation,
        topk=topk,
    )
    with torch.no_grad():
        mod.query.normal_(0.0, 0.3)
        mod.lags.copy_(torch.linspace(0.5, -0.3, 9))
        if kind == "factor":
            mod.down.normal_(0.0, 0.25)
        else:
            mod.bank.normal_(0.0, 0.2)

    for seq_len in (1, 13):  # T=1 boundary and T=13 > lag window 9
        x, lp, u = _sample_inputs(2, seq_len, vocab=19, width=8, seed=21 + seq_len)
        delta, code = mod(x, lp, u, return_codes=True)
        ref_d, ref_c = _step_by_step_reference(mod, x, lp, u)

        assert delta.dtype == torch.float32 and code.dtype == torch.float32
        assert torch.allclose(code, ref_c, atol=1e-5, rtol=1e-5)
        assert torch.allclose(delta, ref_d, atol=1e-5, rtol=1e-5)

        if source == "constant" and seq_len > 1:
            for t in range(1, seq_len):
                assert torch.allclose(code[:, t], code[:, 0], atol=1e-6)
        if activation == "sparse":
            assert ((code != 0.0).sum(dim=-1) <= topk).all()
        if activation == "positive":
            assert (code >= 0.0).all()
            assert ((code > 0.0).sum(dim=-1) <= topk).all()


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("activation", ALL_ACTIVATIONS)
def test_gradients_lp_detached_flat_control_and_numerical_check(
    kind: str, activation: str
) -> None:
    features = 8 if kind == "factor" else 4
    topk = 4 if kind == "factor" else 2
    torch.manual_seed(303)
    mod = DeltaBank(
        vocab=17,
        width=6,
        features=features,
        rank=3,
        kind=kind,
        source="innovation",
        activation=activation,
        topk=topk,
    )
    with torch.no_grad():
        mod.query.normal_(0.0, 0.4)
        if kind == "factor":
            mod.down.normal_(0.0, 0.3)
        else:
            mod.bank.normal_(0.0, 0.3)

    x, lp_base, u_base = _sample_inputs(2, 5, vocab=17, width=6, seed=31)
    lp = lp_base.clone().requires_grad_(True)
    u = u_base.clone().requires_grad_(True)
    w_loss = torch.randn(2, 5, 6, generator=torch.Generator().manual_seed(32))

    mod.zero_grad(set_to_none=True)
    delta, code = mod(x, lp, u, return_codes=True)
    (delta * w_loss).sum().backward()

    assert lp.grad is None, "lp must be detached"
    assert u.grad is not None and torch.isfinite(u.grad).all() and u.grad.abs().max() > 0.0

    if kind == "factor":
        assert mod.up.grad is not None and mod.up.grad.abs().max() > 0.0
        assert mod.down.grad is not None and mod.down.grad.abs().max() > 0.0
    else:
        assert mod.bank.grad is not None and mod.bank.grad.abs().max() > 0.0

    if activation == "flat":
        assert mod.query.grad is None and mod.lags.grad is None and mod.mix.grad is None
    else:
        assert mod.query.grad is not None and torch.isfinite(mod.query.grad).all()
        assert mod.lags.grad is not None and torch.isfinite(mod.lags.grad).all()
        assert mod.mix.grad is not None and torch.isfinite(mod.mix.grad).all()
        assert mod.mix.grad.abs().max() > 0.0

    # Independent FP64 einsum analytical gradient check on u (exact linear mapping in u).
    u_ref = u_base.double().requires_grad_(True)
    code_d = code.detach().double()
    if kind == "factor":
        delta_ref = torch.einsum(
            "btk,km,btm,mj->btj",
            u_ref,
            mod.up.detach().double(),
            code_d,
            mod.down.detach().double(),
        )
    else:  # "full"
        delta_ref = torch.einsum(
            "btm,btk,mkj->btj",
            code_d,
            u_ref,
            mod.bank.detach().double(),
        )
    (delta_ref * w_loss.double()).sum().backward()
    assert u_ref.grad is not None
    assert torch.allclose(u.grad, u_ref.grad.float(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("source", ALL_SOURCES)
def test_prefix_causality(kind: str, source: str) -> None:
    torch.manual_seed(404)
    mod = DeltaBank(
        vocab=21, width=8, features=6 if kind == "factor" else 4, rank=4,
        kind=kind, source=source, activation="tanh",
    )
    with torch.no_grad():
        mod.query.normal_(0.0, 0.3)
        if kind == "factor":
            mod.down.normal_(0.0, 0.3)
        else:
            mod.bank.normal_(0.0, 0.3)

    x, lp, u = _sample_inputs(2, 12, vocab=21, width=8, seed=41)
    cut = 6
    x_mut, lp_mut, u_mut = x.clone(), lp.clone(), u.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 5) % 21
    lp_mut[:, cut:] = torch.randn_like(lp_mut[:, cut:]).log_softmax(dim=-1)
    u_mut[:, cut:] += 3.0

    with torch.no_grad():
        d_full, c_full = mod(x, lp, u, return_codes=True)
        d_mut, c_mut = mod(x_mut, lp_mut, u_mut, return_codes=True)
        d_pref, c_pref = mod(x[:, :cut], lp[:, :cut], u[:, :cut], return_codes=True)

    assert torch.allclose(d_full[:, :cut], d_mut[:, :cut], atol=1e-6)
    assert torch.allclose(c_full[:, :cut], c_mut[:, :cut], atol=1e-6)
    assert torch.allclose(d_full[:, :cut], d_pref, atol=1e-6)
    assert torch.allclose(c_full[:, :cut], c_pref, atol=1e-6)

    if source == "innovation":
        # lp[:, cut - 1] only feeds z[:, cut] -> cannot affect positions < cut.
        lp_edge = lp.clone()
        lp_edge[:, cut - 1] = torch.randn_like(lp_edge[:, cut - 1]).log_softmax(dim=-1)
        with torch.no_grad():
            d_edge, c_edge = mod(x, lp_edge, u, return_codes=True)
        assert torch.allclose(c_full[:, :cut], c_edge[:, :cut], atol=1e-6)
        assert torch.allclose(d_full[:, :cut], d_edge[:, :cut], atol=1e-6)


def test_bf16_autocast_and_default_bank_dimensions() -> None:
    configs = (
        dict(kind="factor", features=248, activation="sparse", topk=32),
        dict(kind="full", features=4, activation="tanh", topk=32),
    )
    for cfg in configs:
        torch.manual_seed(505)
        mod = DeltaBank(vocab=31, width=16, rank=8, source="innovation", **cfg)
        with torch.no_grad():
            if cfg["kind"] == "factor":
                mod.down.normal_(0.0, 0.1)
            else:
                mod.bank.normal_(0.0, 0.1)

        x, lp, u = _sample_inputs(2, 7, vocab=31, width=16, seed=51)
        lp_bf = lp.to(torch.bfloat16).requires_grad_(True)
        u_bf = u.to(torch.bfloat16).requires_grad_(True)

        mod.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            delta, code = mod(x, lp_bf, u_bf, return_codes=True)
            loss = delta.pow(2).mean()

        assert delta.dtype == torch.float32 and code.dtype == torch.float32
        assert torch.isfinite(delta).all() and torch.isfinite(code).all()
        loss.backward()
        assert lp_bf.grad is None
        assert u_bf.grad is not None and torch.isfinite(u_bf.grad).all()
        for name, p in mod.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"


def test_invalid_arguments_raise() -> None:
    for kw in (
        dict(vocab=0, width=8),
        dict(vocab=10, width=0),
        dict(vocab=10, width=8, features=0),
        dict(vocab=10, width=8, rank=0),
        dict(vocab=True, width=8),
        dict(vocab=10, width=8, kind="other"),
        dict(vocab=10, width=8, source="other"),
        dict(vocab=10, width=8, activation="other"),
        dict(vocab=10, width=8, features=8, activation="sparse", topk=0),
        dict(vocab=10, width=8, features=8, activation="sparse", topk=9),
        dict(vocab=10, width=8, features=8, activation="positive", topk=9),
        dict(vocab=10, width=8, features=8, activation="tanh", topk=True),
    ):
        with pytest.raises(ValueError):
            DeltaBank(**kw)  # type: ignore[arg-type]

    mod = DeltaBank(vocab=11, width=6, features=4, rank=2, kind="full")
    x, lp, u = _sample_inputs(2, 4, vocab=11, width=6, seed=61)
    with pytest.raises(TypeError):
        mod(x.tolist(), lp, u)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        mod(x, lp, u, return_codes=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mod(x.float(), lp, u)
    with pytest.raises(ValueError):
        mod(x[0], lp, u)
    with pytest.raises(ValueError):
        mod(x, lp.long(), u)
    with pytest.raises(ValueError):
        mod(x, lp[..., :5], u)
    with pytest.raises(ValueError):
        mod(x, lp, u[:, :3])
    with pytest.raises(ValueError):
        mod(x, lp, u[..., :4])
