"""CPU unit tests for single-lm_head LeanMemory residual document memory."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from expert import Predictor
from lean_memory import LeanMemory, _rms

SMALL_KW = dict(vocab=31, dim=32, layers=2, heads=4, span=20, rank=16)


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 8, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    if seq_len >= 6:
        x[:, 3] = x[:, 1]
        y[:, 2] = x[:, 1]
    return x, y


def _naive_lean_reference(
    model: LeanMemory,
    x: torch.Tensor,
    disable: tuple[str, ...] = (),
):
    """Independent position-by-position reference for LeanMemory."""
    disable_set = set(disable)
    bsz, seq_len = x.shape
    dim = model.dim
    h = model.encode(x)
    e = _rms(model.tok_emb(x))

    hprev = torch.zeros_like(h)
    if seq_len > 1:
        hprev[:, 1:, :] = h[:, :-1, :]
    hprev_det = hprev.detach()
    hprev_rms = _rms(hprev_det)

    s = torch.zeros((bsz, seq_len), dtype=torch.float32)
    for b in range(bsz):
        for t in range(1, seq_len):
            s[b, t] = torch.dot(hprev_rms[b, t], e[b, t].detach()) / math.sqrt(dim)

    wmode = model.lean_write
    w = torch.ones((bsz, seq_len), dtype=torch.float32)
    if wmode != "sum" and "unweighted" not in disable_set:
        a = model.lean_write_a[0].float()
        bv = model.lean_write_b[0].float()
        for b in range(bsz):
            for t in range(1, seq_len):
                w[b, t] = 2.0 * torch.sigmoid(bv - a * s[b, t])

    D = torch.zeros((bsz, seq_len, dim), dtype=torch.float32)
    rawtoken = "rawtoken" in disable_set
    for b in range(bsz):
        for t in range(seq_len):
            vec = e[b, t]
            if not rawtoken and t >= 1:
                if wmode == "error":
                    vec = vec - torch.tanh(model.lean_err_c[0].float()) * hprev_rms[b, t]
                elif wmode == "debias":
                    vec = vec - model.lean_debias_p(hprev_det[b, t]).float()
            D[b, t] = w[b, t] * vec

    u = torch.zeros_like(D)
    for b in range(bsz):
        running = torch.zeros((dim,), dtype=torch.float32)
        for t in range(seq_len):
            running = running + D[b, t]
            u[b, t] = _rms(running)

    if model.lean_read == "lag":
        k_lag = model.lean_lag_k.float()
        lag_sum = torch.zeros_like(e)
        for b in range(bsz):
            for t in range(seq_len):
                acc = torch.zeros((dim,), dtype=torch.float32)
                for lag in range(9):
                    if t - lag >= 0:
                        acc = acc + k_lag[lag] * e[b, t - lag]
                lag_sum[b, t] = acc
        gate_in = (h.float() + _rms(lag_sum)) / math.sqrt(2.0)
    else:
        gate_in = h.float()

    r = 2.0 * torch.sigmoid(model.lean_w(gate_in).float())
    if "flatgate" in disable_set:
        r = r.mean(dim=-1, keepdim=True).expand_as(r)
    if "rollgate" in disable_set:
        r = torch.roll(r, shifts=1, dims=-1)
    if "exchange" in disable_set:
        u = torch.roll(u, shifts=1, dims=0)

    if "lean" in disable_set:
        delta = torch.zeros((bsz, seq_len, dim), dtype=torch.float32)
    else:
        v = (u.reshape(bsz, seq_len, model.lean_groups, -1) * r.unsqueeze(-1)).reshape(
            bsz, seq_len, dim
        )
        if model.lean_read == "direct":
            delta = v * model.lean_beta[0].float()
        elif model.lean_read in ("map", "lag"):
            delta = v @ model.lean_map.weight.float().T
        else:
            delta = 0.10 * v + model.lean_low_out(F.silu(model.lean_low_in(v))).float()

    lp = model.lm_head(h + delta.to(dtype=h.dtype)).float().log_softmax(dim=-1)
    addr_disable = disable_set - {
        "lean", "exchange", "flatgate", "rollgate", "unweighted", "rawtoken"
    }
    if model.parts and "memory" not in disable_set:
        parts = (lp, *model.address(h, x, lp, addr_disable))
    else:
        parts = (lp, None, None)
    return parts, dict(h=h, u=u, r=r, delta=delta, D=D, weight=w, similarity=s)


@pytest.mark.parametrize("sub", ["dense", "gridpast1", "gridpast"])
def test_predictor_parity_single_lm_head_and_no_extra_vocab_table(sub: str) -> None:
    x, y = _sample_xy(2, 9, SMALL_KW["vocab"], seed=5)

    torch.manual_seed(111)
    pred = Predictor(sub, **SMALL_KW)
    torch.manual_seed(111)
    lean = LeanMemory(f"lean_debias_lag_4_{sub}", **SMALL_KW)

    # Backbone + address parameters match Predictor bit-for-bit.
    for name, val in pred.state_dict().items():
        assert torch.equal(lean.state_dict()[name], val), f"Init mismatch on {name}"

    # No extra parameter scales with vocab size (only tied tok_emb/lm_head).
    for name, p in lean.named_parameters():
        if name not in ("tok_emb.weight", "lm_head.weight"):
            assert SMALL_KW["vocab"] not in p.shape, f"Unexpected vocab-sized param {name}: {p.shape}"

    # Forward hook proves lm_head is invoked exactly ONCE per predict / traces / forward.
    call_count = 0

    def _count_hook(_mod, _inp, _out):
        nonlocal call_count
        call_count += 1

    handle = lean.lm_head.register_forward_hook(_count_hook)
    try:
        with torch.no_grad():
            lean.predict(x)
            assert call_count == 1
            call_count = 0
            lean.traces(x)
            assert call_count == 1
        call_count = 0
        lean(x, y)
        assert call_count == 1
    finally:
        handle.remove()

    # Disabling 'lean' matches Predictor.predict numerically bit-for-bit.
    with torch.no_grad():
        p_out = pred.predict(x)
        l_out = lean.predict(x, disable=("lean",))
    for a, b in zip(p_out, l_out):
        if a is None:
            assert b is None
        else:
            assert torch.allclose(a, b, atol=1e-6)

    # Shared initialization order across WRITE modes and map vs lag.
    torch.manual_seed(222)
    m_sum_map = LeanMemory("lean_sum_map_4_dense", **SMALL_KW)
    torch.manual_seed(222)
    m_deb_lag = LeanMemory("lean_debias_lag_4_dense", **SMALL_KW)
    assert torch.equal(m_sum_map.lean_map.weight, m_deb_lag.lean_map.weight)

    # Initial parameter constants.
    assert float(LeanMemory("lean_novel_direct_4_dense", **SMALL_KW).lean_write_a.item()) == pytest.approx(0.25)
    assert float(LeanMemory("lean_free_direct_4_dense", **SMALL_KW).lean_write_a.item()) == 0.0
    assert float(LeanMemory("lean_error_direct_4_dense", **SMALL_KW).lean_err_c.item()) == pytest.approx(0.1)
    assert float(LeanMemory("lean_sum_direct_4_dense", **SMALL_KW).lean_beta.item()) == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("wmode", "rmode", "groups", "sub"),
    [
        ("sum", "direct", 4, "dense"),
        ("novel", "map", 8, "gridpast1"),
        ("free", "low", 4, "gridpast"),
        ("error", "lag", 4, "gridpast1"),
        ("debias", "lag", 1, "gridpast"),
        ("debias", "low", 8, "dense"),
    ],
)
def test_independent_reference_and_revise_arbitrary_leading_dims(
    wmode: str, rmode: str, groups: int, sub: str
) -> None:
    torch.manual_seed(303)
    m = LeanMemory(f"lean_{wmode}_{rmode}_{groups}_{sub}", **SMALL_KW)
    with torch.no_grad():
        if m.grid:
            m.offsets.normal_(0.0, 0.25)
        if m.lean_write_a is not None:
            m.lean_write_a.fill_(0.35)
            m.lean_write_b.fill_(-0.2)
        if m.lean_err_c is not None:
            m.lean_err_c.fill_(0.4)
        if m.lean_lag_k is not None:
            m.lean_lag_k.copy_(torch.linspace(-0.2, 0.6, 9))
        m.lean_w.weight.normal_(0.0, 0.25)
        m.lean_w.bias.normal_(0.0, 0.2)

    x, _ = _sample_xy(2, 12, SMALL_KW["vocab"], seed=19)
    with torch.no_grad():
        parts, info = m.traces(x)
        pred = m.predict(x)
        ref_parts, ref_info = _naive_lean_reference(m, x)

    for a, b in zip(pred, parts):
        if a is None:
            assert b is None
        else:
            assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(parts[0], ref_parts[0], atol=1e-5)
    if parts[1] is not None:
        assert torch.allclose(parts[1], ref_parts[1], atol=1e-5)
        assert torch.allclose(parts[2], ref_parts[2], atol=1e-5)
    assert torch.allclose(Predictor.distribution(parts, x).sum(dim=-1), torch.ones(2, 12), atol=1e-5)

    for key in ("h", "u", "r", "delta", "D", "weight", "similarity"):
        assert torch.allclose(info[key], ref_info[key], atol=1e-5), f"Mismatch in {key}"
    assert torch.all(info["weight"][:, 0] == 1.0)
    assert torch.all(info["similarity"][:, 0] == 0.0)

    # revise(u, r) supports 1D, 2D, 3D, and 4D leading shapes.
    with torch.no_grad():
        assert torch.allclose(m.revise(info["u"][0, 5], info["r"][0, 5]), info["delta"][0, 5], atol=1e-6)
        assert torch.allclose(m.revise(info["u"][:, 5], info["r"][:, 5]), info["delta"][:, 5], atol=1e-6)
        u4 = info["u"].reshape(2, 3, 4, SMALL_KW["dim"])
        r4 = info["r"].reshape(2, 3, 4, groups)
        assert torch.allclose(m.revise(u4, r4), info["delta"].reshape(2, 3, 4, SMALL_KW["dim"]), atol=1e-5)


def test_all_disable_flags_and_single_step_T1() -> None:
    torch.manual_seed(404)
    m = LeanMemory("lean_debias_lag_4_gridpast", **SMALL_KW)
    with torch.no_grad():
        m.offsets.normal_(0.0, 0.2)
        m.lean_write_a.fill_(0.4)
        m.lean_write_b.fill_(0.25)
        m.lean_w.weight.normal_(0.0, 0.3)
        m.lean_w.bias.normal_(0.0, 0.2)

    x, _ = _sample_xy(3, 10, SMALL_KW["vocab"], seed=41)
    with torch.no_grad():
        base_parts, base_info = m.traces(x)
        for flag in ("lean", "memory", "exchange", "flatgate", "rollgate", "unweighted", "rawtoken"):
            parts_f, info_f = m.traces(x, disable=(flag,))
            ref_parts, ref_info = _naive_lean_reference(m, x, disable=(flag,))
            assert torch.allclose(parts_f[0], ref_parts[0], atol=1e-5)
            for key in ("u", "r", "delta", "D", "weight", "similarity"):
                assert torch.allclose(info_f[key], ref_info[key], atol=1e-5)
            if flag == "lean":
                assert torch.all(info_f["delta"] == 0.0)
                assert torch.allclose(info_f["u"], base_info["u"], atol=1e-6)
            elif flag == "memory":
                assert parts_f[1] is None and parts_f[2] is None
            elif flag == "unweighted":
                assert torch.all(info_f["weight"] == 1.0)
            elif flag == "rawtoken":
                assert not torch.allclose(info_f["D"][:, 1:], base_info["D"][:, 1:])
            elif flag == "exchange":
                assert torch.equal(info_f["u"], torch.roll(base_info["u"], 1, 0))
            elif flag == "flatgate":
                assert torch.allclose(
                    info_f["r"], base_info["r"].mean(-1, keepdim=True).expand_as(base_info["r"]), atol=1e-6
                )
            elif flag == "rollgate":
                assert torch.equal(info_f["r"], torch.roll(base_info["r"], 1, -1))

    # T = 1 single-position check across write modes.
    for wmode in ("sum", "novel", "free", "error", "debias"):
        m1 = LeanMemory(f"lean_{wmode}_lag_4_gridpast1", **SMALL_KW)
        with torch.no_grad():
            parts1, info1 = m1.traces(x[:, :1])
            ref1, ref_info1 = _naive_lean_reference(m1, x[:, :1])
        assert torch.allclose(parts1[0], ref1[0], atol=1e-5)
        assert torch.all(info1["weight"] == 1.0)
        assert torch.all(info1["similarity"] == 0.0)
        assert torch.allclose(info1["D"], ref_info1["D"], atol=1e-6)


def test_causality_gradients_detach_bf16_reload_and_validation(tmp_path: Path) -> None:
    torch.manual_seed(505)
    m = LeanMemory("lean_debias_lag_4_gridpast", **SMALL_KW)
    with torch.no_grad():
        m.offsets.normal_(0.0, 0.2)
        m.lean_lag_k.copy_(torch.linspace(0.5, -0.2, 9))
        m.lean_w.weight.normal_(0.0, 0.2)

    x, y = _sample_xy(2, 15, SMALL_KW["vocab"], seed=61)
    cut = 9
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 5) % SMALL_KW["vocab"]

    with torch.no_grad():
        p_full, i_full = m.traces(x)
        p_mut, i_mut = m.traces(x_mut)
        p_trunc, i_trunc = m.traces(x[:, :cut])
    for op, oi in ((p_mut, i_mut), (p_trunc, i_trunc)):
        assert torch.allclose(p_full[0][:, :cut], op[0][:, :cut], atol=1e-5)
        assert torch.allclose(p_full[1][:, :cut], op[1][:, :cut], atol=1e-5)
        assert torch.allclose(p_full[2][:, :, :cut, :cut], op[2][:, :, :cut, :cut], atol=1e-5)
        for key in ("h", "u", "r", "delta", "D", "weight", "similarity"):
            assert torch.allclose(i_full[key][:, :cut], oi[key][:, :cut], atol=1e-5)

    # Full-model finite gradients + CPU BF16 autocast across write/read variants.
    for arm in (
        "lean_debias_lag_4_gridpast",
        "lean_error_low_4_gridpast1",
        "lean_free_direct_8_dense",
        "lean_sum_map_4_dense",
    ):
        torch.manual_seed(606)
        mm = LeanMemory(arm, **SMALL_KW)
        parts, info = mm.traces(x)
        assert not info["similarity"].requires_grad
        loss = -Predictor.target(parts, x, y).mean()
        loss.backward()
        for name, p in mm.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name} ({arm})"

        # Check u alone does not leak gradient into transformer blocks (since hprev and s are detached).
        mm.zero_grad(set_to_none=True)
        _, info_u = mm.traces(x)
        u_loss = (info_u["u"] * torch.linspace(-1.0, 1.0, info_u["u"].numel()).reshape_as(info_u["u"])).sum()
        u_loss.backward()
        for name, p in mm.named_parameters():
            if name.startswith(("blocks.", "norm.")):
                assert p.grad is None, f"hprev/s leaked gradient from u into {name}"

        # CPU BF16 autocast forward + backward.
        mm.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            p_bf, i_bf = mm.traces(x)
            bf_loss = -Predictor.target(p_bf, x, y).mean()
        assert p_bf[0].dtype == torch.float32 and torch.isfinite(p_bf[0]).all()
        assert i_bf["delta"].dtype == torch.float32 and torch.isfinite(i_bf["delta"]).all()
        bf_loss.backward()
        for name, p in mm.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"

    # state_dict save & reload roundtrip.
    ckpt = tmp_path / "lean.pt"
    torch.save(m.state_dict(), ckpt)
    m2 = LeanMemory("lean_debias_lag_4_gridpast", **SMALL_KW)
    m2.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    with torch.no_grad():
        assert torch.equal(m.predict(x)[0], m2.predict(x)[0])

    # Validation errors.
    for bad in (
        "study_post_4_16_dense",
        "lean_bad_direct_4_dense",
        "lean_sum_bad_4_dense",
        "lean_sum_direct_0_dense",
        "lean_sum_direct_3_dense",  # G=3 does not divide dim=32
        "lean_sum_direct_4_one",
    ):
        with pytest.raises(ValueError):
            LeanMemory(bad, **SMALL_KW)
    with pytest.raises(ValueError):
        m.predict(torch.empty((0, 4), dtype=torch.long))
    with pytest.raises(ValueError):
        m.predict(torch.empty((2, 0), dtype=torch.long))
    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, SMALL_KW["dim"] - 1), torch.zeros(2, 4))
    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, SMALL_KW["dim"]), torch.zeros(2, 3))
