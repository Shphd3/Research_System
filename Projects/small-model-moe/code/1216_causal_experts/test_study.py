from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from expert import Predictor
from study import Study


def _sample_xy(bsz: int = 2, seq_len: int = 9, vocab: int = 20, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    # Mix repeated tokens (0..4) and novel tokens (5..vocab-1).
    x = torch.randint(0, 6, (bsz, seq_len), generator=g, dtype=torch.long)
    if seq_len > 3 and vocab > 15:
        x[0, 3] = 15  # guaranteed first occurrence
    if seq_len > 6 and vocab > 15:
        x[0, 6] = 15  # guaranteed repeat of 15
    y = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.long)
    return x, y


def _init_nontrivial(m: Study, seed: int = 41) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        m.study_w.weight.copy_(torch.randn(m.study_w.weight.shape, generator=g) * 0.35)
        m.study_w.bias.copy_(torch.randn(m.study_w.bias.shape, generator=g) * 0.4)
        if m.parts > 0:
            m.mem_slope.copy_(torch.randn(m.parts, generator=g) * 0.3 + 0.2)
            m.route_head.bias.copy_(torch.tensor([0.3] + [0.4] * m.parts))
        if m.grid:
            m.offsets.copy_(torch.randn(m.offsets.shape, generator=g) * 0.3)


def test_arm_parsing_init_parity_and_default_gate() -> None:
    kw = dict(vocab=24, dim=16, layers=2, heads=4, span=12, rank=16)

    for sub in ("dense", "gridpast1", "gridpast"):
        saved = torch.get_rng_state()
        try:
            ref = Predictor(sub, **kw)
            torch.set_rng_state(saved)
            m = Study(f"study_post_4_64_{sub}", **kw)
        finally:
            torch.set_rng_state(saved)

        assert isinstance(m, Predictor)
        assert m.arm == f"study_post_4_64_{sub}"
        assert m.parts == ref.parts
        for key, val in ref.state_dict().items():
            assert torch.equal(val, m.state_dict()[key]), f"parent mismatch on {key}"

        assert m.study_u.shape == (24, 64)
        assert torch.equal(m.study_w.weight, torch.zeros((4, 16)))
        assert torch.equal(m.study_w.bias, torch.zeros((4,)))
        assert not hasattr(m, "study_static")

        # Initial W=0 -> reading gate r is exact all 1.0.
        x, _ = _sample_xy(bsz=2, seq_len=5, vocab=24)
        _, _, info = m.traces(x)
        assert torch.equal(info["r"], torch.ones((2, 5, 4)))

    # E in {1, 4, 8} and static creates study_static.
    m1 = Study("study_count_1_16_dense", **kw)
    assert m1.study_experts == 1 and m1.study_group_dim == 16
    m8 = Study("study_static_8_128_gridpast1", **kw)
    assert m8.study_experts == 8 and m8.study_group_dim == 16 and hasattr(m8, "study_static")

    for bad in (
        "study_bad_4_64_dense",
        "study_post_0_64_dense",
        "study_post_4_63_dense",
        "study_post_4_64_one",
        "other_post_4_64_dense",
        "study_post_4_64",
    ):
        with pytest.raises(ValueError):
            Study(bad, **kw)
    with pytest.raises(TypeError):
        Study(123, **kw)  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", ["post", "center", "count", "static"])
@pytest.mark.parametrize("sub", ["dense", "gridpast1", "gridpast"])
def test_independent_step_by_step_formula_and_normalization(kind: str, sub: str) -> None:
    kw = dict(vocab=20, dim=16, layers=2, heads=4, span=12, rank=16)
    m = Study(f"study_{kind}_4_16_{sub}", **kw)
    _init_nontrivial(m, seed=55)
    m.eval()

    x, _ = _sample_xy(bsz=2, seq_len=9, vocab=20, seed=13)
    common, revised, info = m.traces(x)
    pred = m.predict(x)

    # predict() matches traces()[1] identically.
    assert torch.equal(pred[0], revised[0])
    if revised[1] is None:
        assert pred[1] is None and pred[2] is None
    else:
        assert pred[1] is not None and pred[2] is not None
        assert torch.equal(pred[1], revised[1])
        assert torch.equal(pred[2], revised[2])

    # Independent per-position float64 reference.
    h = m.encode(x)
    z64 = m.lm_head(h).detach().double()  # [B, T, V]
    lp64 = z64.log_softmax(dim=-1)
    u64 = m.study_u.detach().double()  # [V, K]
    bsz, seq_len, vocab = z64.shape
    dim_k = m.study_dim
    n_exp = m.study_experts
    g_dim = dim_k // n_exp

    gate64 = common[1].detach().double() if common[1] is not None else None
    addr64 = common[2].detach().double() if common[2] is not None else None

    if kind == "static":
        assert info["D"] is None and info["gamma"] is None
        s_ref = m.study_static(h).detach().double()
    else:
        d_ref = torch.zeros((bsz, seq_len, dim_k), dtype=torch.float64)
        g_ref = torch.ones((bsz, seq_len), dtype=torch.float64)
        for b in range(bsz):
            for t in range(seq_len):
                tok = int(x[b, t].item())
                if kind == "count":
                    d_ref[b, t] = u64[tok]
                elif t == 0:
                    d_ref[b, 0] = u64[tok]
                    g_ref[b, 0] = 1.0
                else:
                    p_prev = lp64[b, t - 1].exp()  # [V]
                    err = u64[tok] - (p_prev @ u64)
                    if kind == "center" or gate64 is None or addr64 is None:
                        gamma_bt = 1.0
                    else:
                        p_pub = float(gate64[b, t - 1, 0].item()) * math.exp(float(lp64[b, t - 1, tok].item()))
                        p_mem = 0.0
                        for e in range(m.parts):
                            mass = sum(
                                float(addr64[b, e, t - 1, j].item())
                                for j in range(t)
                                if int(x[b, j].item()) == tok
                            )
                            p_mem += float(gate64[b, t - 1, 1 + e].item()) * mass
                        gamma_bt = p_pub / (p_pub + p_mem)
                    g_ref[b, t] = gamma_bt
                    d_ref[b, t] = gamma_bt * err

        assert info["D"] is not None
        assert torch.allclose(info["D"], d_ref.float(), atol=1e-5)
        if kind in ("post", "center"):
            assert info["gamma"] is not None
            assert torch.allclose(info["gamma"], g_ref.float(), atol=1e-5)
        s_ref = torch.cumsum(d_ref, dim=1)

    u_ref = s_ref * torch.rsqrt(s_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    r_ref = 2.0 * torch.sigmoid(m.study_w(h).detach().double())
    gated_ref = (u_ref.reshape(bsz, seq_len, n_exp, g_dim) * r_ref.unsqueeze(-1)).reshape(bsz, seq_len, dim_k)
    delta_ref = gated_ref @ u64.T
    lp_prime_ref = (z64 + delta_ref).log_softmax(dim=-1)

    assert torch.allclose(info["u"], u_ref.float(), atol=1e-5)
    assert torch.allclose(info["r"], r_ref.float(), atol=1e-5)
    assert torch.allclose(revised[0], lp_prime_ref.float(), atol=1e-5)

    # Full mixture distribution normalizes to 1 over vocab.
    dist = Predictor.distribution(revised, x)
    assert torch.allclose(dist.sum(dim=-1), torch.ones((bsz, seq_len)), atol=1e-5)

    # Verify repeat vs first-occurrence posterior behavior for post + pointer readout.
    if kind == "post" and sub != "dense":
        assert info["gamma"] is not None
        # Token 15 at t=3 is first occurrence -> gamma == 1.0; at t=6 it repeats -> gamma < 1.0.
        assert torch.allclose(info["gamma"][0, 3], torch.tensor(1.0), atol=1e-6)
        assert float(info["gamma"][0, 6].item()) < 1.0


@pytest.mark.parametrize("kind", ["post", "center", "count", "static"])
def test_prefix_causality_and_t1_edge_case(kind: str) -> None:
    kw = dict(vocab=20, dim=16, layers=2, heads=4, span=12, rank=16)
    m = Study(f"study_{kind}_4_16_gridpast1", **kw)
    _init_nontrivial(m, seed=71)
    m.eval()

    x, y = _sample_xy(bsz=2, seq_len=10, vocab=20, seed=19)
    _, rev_full, info_full = m.traces(x)

    # 1. Prefix truncation equivalence.
    cut = 5
    _, rev_cut, info_cut = m.traces(x[:, :cut])
    assert torch.allclose(rev_cut[0], rev_full[0][:, :cut], atol=1e-5)
    assert torch.allclose(info_cut["u"], info_full["u"][:, :cut], atol=1e-5)
    assert torch.allclose(info_cut["r"], info_full["r"][:, :cut], atol=1e-5)
    if info_full["D"] is not None:
        assert torch.allclose(info_cut["D"], info_full["D"][:, :cut], atol=1e-5)
    if info_full["gamma"] is not None:
        assert torch.allclose(info_cut["gamma"], info_full["gamma"][:, :cut], atol=1e-5)

    # 2. Altering all future tokens x[:, cut:] leaves prefix [:cut] unchanged.
    x_fut = x.clone()
    x_fut[:, cut:] = (x[:, cut:] + 9) % 20
    _, rev_fut, info_fut = m.traces(x_fut)
    assert torch.allclose(rev_fut[0][:, :cut], rev_full[0][:, :cut], atol=1e-5)
    assert torch.allclose(info_fut["u"][:, :cut], info_full["u"][:, :cut], atol=1e-5)

    # 3. T = 1 edge case: valid shapes, normalized distribution, finite gradients.
    m.train()
    x1, y1 = x[:, :1], y[:, :1]
    _, rev1, info1 = m.traces(x1)
    assert rev1[0].shape == (2, 1, 20)
    assert torch.allclose(Predictor.distribution(rev1, x1).sum(dim=-1), torch.ones((2, 1)), atol=1e-5)
    if kind != "static":
        assert info1["D"] is not None
        assert torch.allclose(info1["D"][:, 0], m.study_u[x1[:, 0]], atol=1e-6)
    if kind in ("post", "center"):
        assert info1["gamma"] is not None and torch.equal(info1["gamma"], torch.ones((2, 1)))
    loss1 = m(x1, y1).mean()
    assert torch.isfinite(loss1)
    loss1.backward()
    assert m.study_u.grad is not None and torch.isfinite(m.study_u.grad).all()


def test_disable_branches_and_forced_gating_interventions() -> None:
    kw = dict(vocab=20, dim=16, layers=2, heads=4, span=12, rank=16)
    m = Study("study_post_4_16_gridpast1", **kw)
    _init_nontrivial(m, seed=83)
    m.eval()

    x, _ = _sample_xy(bsz=2, seq_len=8, vocab=20, seed=29)
    common_base, rev_base, info_base = m.traces(x)

    # 'study' disable returns exact unedited common + address.
    p_nostudy = m.predict(x, disable=("study",))
    assert torch.equal(p_nostudy[0], common_base[0])
    assert p_nostudy[1] is not None and common_base[1] is not None and torch.equal(p_nostudy[1], common_base[1])
    assert p_nostudy[2] is not None and common_base[2] is not None and torch.equal(p_nostudy[2], common_base[2])
    assert not torch.allclose(rev_base[0], common_base[0])

    # 'memory' disable drops pointer readout (gamma becomes 1) while study revision still runs.
    c_nomem, r_nomem, info_nomem = m.traces(x, disable=("memory",))
    assert c_nomem[1] is None and c_nomem[2] is None
    assert r_nomem[1] is None and r_nomem[2] is None
    assert info_nomem["gamma"] is not None and torch.equal(info_nomem["gamma"], torch.ones((2, 8)))
    assert not torch.allclose(r_nomem[0], c_nomem[0])

    # 'study' + 'memory' returns pure common vocab distribution.
    p_both = m.predict(x, disable=("study", "memory"))
    assert torch.equal(p_both[0], common_base[0]) and p_both[1] is None and p_both[2] is None

    # 'flatgate': per-position cross-group mean of r.
    _, _, info_flat = m.traces(x, disable=("flatgate",))
    expected_flat = info_base["r"].mean(dim=-1, keepdim=True).expand_as(info_base["r"])
    assert torch.allclose(info_flat["r"], expected_flat, atol=1e-6)

    # 'rollgate': cyclic shift of r along expert axis.
    _, _, info_roll = m.traces(x, disable=("rollgate",))
    assert torch.allclose(info_roll["r"], torch.roll(info_base["r"], shifts=1, dims=-1), atol=1e-6)

    # 'exchange': rolls u along batch axis by 1 while keeping current row's r.
    _, rev_ex, info_ex = m.traces(x, disable=("exchange",))
    assert torch.allclose(info_ex["u"], torch.roll(info_base["u"], shifts=1, dims=0), atol=1e-6)
    assert torch.allclose(info_ex["r"], info_base["r"], atol=1e-6)
    assert not torch.allclose(rev_ex[0], rev_base[0])


@pytest.mark.parametrize("kind", ["post", "center", "count", "static"])
def test_gradients_full_u_detached_gamma_and_bf16_autocast(kind: str) -> None:
    kw = dict(vocab=20, dim=16, layers=2, heads=4, span=12, rank=16)
    m = Study(f"study_{kind}_4_16_gridpast1", **kw)
    _init_nontrivial(m, seed=97)
    x, y = _sample_xy(bsz=2, seq_len=8, vocab=20, seed=37)

    # Check gamma is detached and full loss backprops cleanly to all parameters.
    _, rev, info = m.traces(x)
    if info["gamma"] is not None:
        assert not info["gamma"].requires_grad
    loss = -Predictor.target(rev, x, y).mean()
    loss.backward()

    for name, p in m.named_parameters():
        assert p.grad is not None, f"missing grad on {kind}:{name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad on {kind}:{name}"
    assert m.study_u.grad.abs().sum() > 0
    assert m.study_w.weight.grad.abs().sum() > 0
    assert m.tok_emb.weight.grad.abs().sum() > 0
    if kind == "static":
        assert m.study_static.weight.grad.abs().sum() > 0

    # Verify U receives gradients specifically through D (not only through final U.T projection).
    if kind != "static":
        m.zero_grad(set_to_none=True)
        _, _, info2 = m.traces(x)
        assert info2["D"] is not None
        g = torch.Generator().manual_seed(123)
        w = torch.randn(info2["D"].shape, generator=g)
        (info2["D"] * w).sum().backward()
        assert m.study_u.grad is not None and m.study_u.grad.abs().sum() > 0
        # lp and gamma are detached in D, so tok_emb / lm_head receive NO grad from D alone.
        assert m.tok_emb.weight.grad is None

    # CPU BF16 autocast forward and backward remain finite.
    m.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss_bf16 = m(x, y).mean()
    assert torch.isfinite(loss_bf16)
    loss_bf16.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad BF16 grad on {kind}:{name}"
