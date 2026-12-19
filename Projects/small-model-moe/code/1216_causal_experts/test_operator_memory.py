"""CPU unit tests for OperatorMemory shared-coordinate conditional linear operators."""
from __future__ import annotations

import math

import pytest
import torch

from expert import Predictor
from operator_memory import OperatorMemory

SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=24, rank=16)


def _mixed_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build sequences mixing repeated tokens and strictly first-seen tokens."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 6, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    if seq_len >= 8:
        for b in range(batch):
            x[b, 2] = (10 + b) % vocab  # unseen first occurrence
            x[b, 5] = (14 + b) % vocab  # unseen first occurrence
            x[b, 7] = x[b, 2]           # repeat of previously unseen token
            y[b, 3] = x[b, 1]
    return x, y


def _brute_force_reference(
    model: OperatorMemory,
    x: torch.Tensor,
    disable: tuple[str, ...] = (),
):
    """Independent position-by-position and per-expert brute-force reference."""
    disable_set = set(disable)
    bsz, seq_len = x.shape
    h = model.encode(x)
    z = model.lm_head(h).float()
    lp = z.log_softmax(dim=-1)

    if model.parts and "memory" not in disable_set:
        gate, addr = model.address(h, x, lp, disable_set)
    else:
        gate, addr = None, None
    common = (lp, gate, addr)

    gamma = torch.ones((bsz, seq_len), dtype=torch.float32)
    excess = torch.zeros((bsz, seq_len), dtype=torch.float32)
    p_all = lp.detach().exp()

    for b in range(bsz):
        for i in range(1, seq_len):
            prev_lp_i = lp[b, i - 1].detach()
            prev_p_i = p_all[b, i - 1]
            tok = int(x[b, i].item())
            excess[b, i] = (prev_p_i * prev_lp_i).sum() - prev_lp_i[tok]
            if gate is not None and addr is not None:
                p_pub = gate[b, i - 1, 0].detach() * prev_p_i[tok]
                p_mem = torch.tensor(0.0, dtype=torch.float32)
                for e in range(model.parts):
                    mass = torch.tensor(0.0, dtype=torch.float32)
                    for j in range(i):
                        if int(x[b, j].item()) == tok:
                            mass = mass + addr[b, e, i - 1, j].detach()
                    p_mem = p_mem + gate[b, i - 1, e + 1].detach() * mass
                gamma[b, i] = p_pub / (p_pub + p_mem)

    wmode = model.operator_write
    plain = "plainwrite" in disable_set
    noerror = "noerror" in disable_set
    nosig = "nosig" in disable_set
    dim_k = model.salient_dim
    U = model.salient_u.float()

    weight = torch.ones((bsz, seq_len), dtype=torch.float32)
    u_out = torch.zeros((bsz, seq_len, dim_k), dtype=torch.float32)

    for b in range(bsz):
        running = torch.zeros((dim_k,), dtype=torch.float32)
        for i in range(seq_len):
            tok = int(x[b, i].item())
            if plain or wmode == "flat":
                w_i = torch.tensor(1.0, dtype=torch.float32)
                v_i = U[tok]
            elif wmode == "sig":
                if nosig:
                    w_i = torch.tensor(1.0, dtype=torch.float32)
                else:
                    a_s = model.query_write_a[0].float()
                    b_s = model.query_write_b[0].float()
                    w_i = 2.0 * torch.sigmoid(4.0 * (a_s * excess[b, i] + b_s))
                v_i = U[tok]
            elif wmode == "post":
                w_i = torch.tensor(1.0, dtype=torch.float32) if i == 0 else gamma[b, i]
                v_i = U[tok] if (i == 0 or noerror) else (U[tok] - p_all[b, i - 1] @ U)
            else:  # "gated"
                if i == 0:
                    w_i = torch.tensor(1.0, dtype=torch.float32)
                    v_i = U[tok]
                else:
                    w_i = gamma[b, i]
                    if not nosig:
                        a_s = model.query_write_a[0].float()
                        b_s = model.query_write_b[0].float()
                        w_i = w_i * (2.0 * torch.sigmoid(4.0 * (a_s * excess[b, i] + b_s)))
                    v_i = U[tok] if noerror else (U[tok] - p_all[b, i - 1] @ U)
            weight[b, i] = w_i
            running = running + w_i * v_i
            u_out[b, i] = running * torch.rsqrt(running.pow(2).mean() + 1e-5)

    qmode = model.operator_query
    experts = model.salient_experts
    logits = model.salient_w(h).float()
    if qmode == "base":
        r = logits.softmax(dim=-1)
    else:
        c = torch.sigmoid(-logits[..., :1] + math.log(experts))
        Q = model.query_q.float()
        k = model.query_k.float()
        u_tok = torch.zeros((bsz, seq_len, experts), dtype=torch.float32)
        for b in range(bsz):
            for i in range(seq_len):
                tok = int(x[b, i].item())
                val = Q[tok]
                if qmode in ("diff", "both") and i >= 1:
                    val = val - p_all[b, i - 1] @ Q
                u_tok[b, i] = val
        z_q = torch.zeros((bsz, seq_len, experts), dtype=torch.float32)
        for b in range(bsz):
            for t in range(seq_len):
                acc = torch.zeros((experts,), dtype=torch.float32)
                for lag in range(9):
                    if t - lag >= 0:
                        acc = acc + k[lag] * u_tok[b, t - lag]
                z_q[b, t] = acc
        q_logits = 8.0 * z_q
        if qmode == "both":
            q_logits = q_logits + model.operator_both(h).float()
        q = q_logits.softmax(dim=-1)
        r = torch.cat([1.0 - c, c * q], dim=-1)

    if "flatgate" in disable_set:
        r = torch.cat(
            [r[..., :1], r[..., 1:].mean(dim=-1, keepdim=True).expand_as(r[..., 1:])], dim=-1
        )
    if "rollgate" in disable_set:
        r = torch.cat([r[..., :1], torch.roll(r[..., 1:], shifts=1, dims=-1)], dim=-1)
    if "exchange" in disable_set:
        u_out = torch.roll(u_out, shifts=1, dims=0)

    # Independent brute-force readout: z + 2 * sum_e r[..., 1+e] * ((u @ A_e) @ U.T).
    A = model.operator_a.float()
    delta = torch.zeros_like(z)
    for e in range(experts):
        delta = delta + 2.0 * r[..., e + 1 : e + 2] * ((u_out @ A[e]) @ U.T)
    z_prime = z + delta
    lp_prime = z_prime.log_softmax(dim=-1)
    return common, (lp_prime, gate, addr), z, z_prime, dict(
        r=r, u=u_out, weight=weight, gamma=gamma, excess=excess
    )


def test_arm_parsing_init_modes_and_no_unused_params() -> None:
    eye6 = torch.eye(6).unsqueeze(0).expand(4, 6, 6)

    for init_mode in ("unit", "free", "fixed"):
        torch.manual_seed(11)
        arm = f"operator_gated_both_{init_mode}_4_6_gridpast1"
        m = OperatorMemory(arm, **SMALL_KW)
        assert m.arm == arm
        assert not hasattr(m, "salient_b")
        assert "salient_b" not in m.state_dict()
        assert m.operator_a.shape == (4, 6, 6)
        param_names = {n for n, _ in m.named_parameters()}
        buf_names = {n for n, _ in m.named_buffers()}

        if init_mode == "fixed":
            assert "operator_a" not in param_names and "operator_a" in buf_names
            assert torch.equal(m.operator_a, eye6)
        elif init_mode == "unit":
            assert "operator_a" in param_names
            diff = (m.operator_a - eye6).abs()
            assert diff.max() > 0.0 and diff.max() < 0.25
        else:
            assert "operator_a" in param_names
            assert (m.operator_a - eye6).abs().mean() > 0.2

        # operator_both starts strictly zero -> at init both matches diff identically.
        assert m.operator_both is not None
        assert torch.all(m.operator_both.weight == 0.0)
        assert torch.all(m.operator_both.bias == 0.0)

    # Check exact unused-parameter absence for simpler modes (flat + base + fixed).
    m_min = OperatorMemory("operator_flat_base_fixed_3_7_dense", **SMALL_KW)
    pnames = {n for n, _ in m_min.named_parameters()}
    assert "salient_b" not in pnames
    assert "operator_a" not in pnames
    assert "query_write_a" not in pnames and "query_write_b" not in pnames
    assert "query_q" not in pnames and "query_k" not in pnames
    assert m_min.operator_both is None

    # Invalid arms and revise shape checks.
    for bad in (
        "queries_flat_base_4_6_dense",
        "operator_bad_base_unit_4_6_dense",
        "operator_flat_bad_unit_4_6_dense",
        "operator_flat_base_bad_4_6_dense",
        "operator_flat_base_unit_0_6_dense",
        "operator_flat_base_unit_4_0_dense",
        "operator_flat_base_unit_4_6_one",
        "operator_flat_base_unit_4_6",
    ):
        with pytest.raises(ValueError):
            OperatorMemory(bad, **SMALL_KW)
    with pytest.raises(TypeError):
        OperatorMemory(123, **SMALL_KW)  # type: ignore[arg-type]

    z2 = torch.zeros(2, SMALL_KW["vocab"])
    u2 = torch.zeros(2, 7)
    r2 = torch.zeros(2, 4)
    assert m_min.revise(z2, u2, r2).shape == (2, SMALL_KW["vocab"])
    with pytest.raises(ValueError):
        m_min.revise(torch.zeros(2, 1, 1, SMALL_KW["vocab"]), torch.zeros(2, 1, 1, 7), torch.zeros(2, 1, 1, 4))
    with pytest.raises(ValueError):
        m_min.revise(z2, torch.zeros(2, 6), r2)
    with pytest.raises(ValueError):
        m_min.revise(z2, u2, torch.zeros(2, 3))
    with pytest.raises(ValueError):
        m_min.revise(torch.zeros(2, SMALL_KW["vocab"] + 1), u2, r2)


@pytest.mark.parametrize(
    ("wmode", "qmode", "imode", "experts", "dim_k", "sub"),
    [
        ("flat", "base", "unit", 4, 6, "dense"),
        ("sig", "local", "free", 3, 5, "gridpast1"),
        ("post", "diff", "fixed", 4, 6, "gridpast"),
        ("gated", "both", "unit", 4, 7, "gridpast"),
        ("gated", "diff", "free", 1, 5, "gridpast1"),
        ("post", "both", "unit", 2, 6, "dense"),
        ("sig", "base", "fixed", 1, 4, "dense"),
    ],
)
def test_brute_force_reference_and_revise_2d_3d(
    wmode: str, qmode: str, imode: str, experts: int, dim_k: int, sub: str
) -> None:
    torch.manual_seed(77)
    arm = f"operator_{wmode}_{qmode}_{imode}_{experts}_{dim_k}_{sub}"
    model = OperatorMemory(arm, **SMALL_KW)
    with torch.no_grad():
        if model.grid:
            model.offsets.normal_(0.0, 0.25)
        if model.query_write_a is not None:
            model.query_write_a.fill_(0.22)
        if model.query_write_b is not None:
            model.query_write_b.fill_(-0.18)
        if model.query_q is not None:
            model.query_q.normal_(0.0, 0.2)
        if model.query_k is not None:
            model.query_k.copy_(torch.linspace(-0.3, 0.5, 9))
        if model.operator_both is not None:
            model.operator_both.weight.normal_(0.0, 0.25)
            model.operator_both.bias.normal_(0.0, 0.2)
        model.salient_w.weight.normal_(0.0, 0.25)
        model.salient_w.bias.normal_(0.0, 0.2)

    x, _ = _mixed_xy(2, 13, SMALL_KW["vocab"], seed=19)
    with torch.no_grad():
        common, rev, info = model.traces(x)
        pred = model.predict(x)
        ref_common, ref_rev, z, ref_z_prime, ref_info = _brute_force_reference(model, x)

    for a, b in zip(pred, rev):
        if a is None:
            assert b is None
        else:
            assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(common[0], ref_common[0], atol=1e-6)
    for key in ("r", "u", "weight", "gamma", "excess"):
        assert torch.allclose(info[key], ref_info[key], atol=1e-5), f"Mismatch in {key}"
    assert torch.allclose(rev[0], ref_rev[0], atol=1e-5)
    assert torch.allclose(Predictor.distribution(rev, x).sum(dim=-1), torch.ones(2, 13), atol=1e-5)

    # First-seen vs repeated tokens: gamma[:, 2] (unseen) == 1, repeated token can have gamma < 1.
    if model.parts > 0:
        assert torch.allclose(info["gamma"][:, 2], torch.ones(2), atol=1e-6)

    # Verify 3D and 2D revise() against brute-force reference.
    with torch.no_grad():
        assert torch.allclose(model.revise(z, info["u"], info["r"]), ref_z_prime, atol=1e-5)
        for t in (0, 6, 12):
            assert torch.allclose(
                model.revise(z[:, t, :], info["u"][:, t, :], info["r"][:, t, :]),
                ref_z_prime[:, t, :],
                atol=1e-5,
            )


def test_disable_switches_plainwrite_noerror_nosig_and_routing() -> None:
    torch.manual_seed(42)
    model = OperatorMemory("operator_gated_both_unit_4_6_gridpast", **SMALL_KW)
    with torch.no_grad():
        model.offsets.normal_(0.0, 0.25)
        model.query_write_a.fill_(0.35)
        model.query_write_b.fill_(-0.25)
        model.query_q.normal_(0.0, 0.2)
        model.query_k.copy_(torch.linspace(0.1, 0.8, 9))
        model.operator_both.weight.normal_(0.0, 0.3)
        model.operator_both.bias.normal_(0.0, 0.2)

    x, _ = _mixed_xy(3, 12, SMALL_KW["vocab"], seed=31)
    with torch.no_grad():
        base_common, base_rev, base_info = model.traces(x)

        _, r_off, i_off = model.traces(x, disable="salient")
        assert torch.equal(r_off[0], base_common[0])
        assert all(v is None for v in i_off.values())

        for flags in (
            ("plainwrite",),
            ("noerror",),
            ("nosig",),
            ("noerror", "nosig"),
            ("memory",),
            ("flatgate",),
            ("rollgate",),
            ("exchange",),
        ):
            _, rev_f, info_f = model.traces(x, disable=flags)
            _, ref_f, _, _, ref_info_f = _brute_force_reference(model, x, disable=flags)
            assert torch.allclose(rev_f[0], ref_f[0], atol=1e-5)
            for key in ("r", "u", "weight", "gamma", "excess"):
                assert torch.allclose(info_f[key], ref_info_f[key], atol=1e-5)

        # Verify distinct effects of plainwrite, noerror, and nosig on gated.
        _, rev_pw, info_pw = model.traces(x, disable=("plainwrite",))
        _, rev_ne, info_ne = model.traces(x, disable=("noerror",))
        _, rev_ns, info_ns = model.traces(x, disable=("nosig",))
        assert torch.all(info_pw["weight"] == 1.0)
        assert torch.allclose(info_ne["weight"], base_info["weight"], atol=1e-6)
        assert not torch.allclose(info_ne["u"], base_info["u"])
        assert torch.allclose(info_ns["weight"], base_info["gamma"], atol=1e-6)
        assert not torch.allclose(rev_ns[0], base_rev[0])
        assert not torch.allclose(rev_pw[0], rev_ne[0])

    # nosig on sig collapses weight to all 1s.
    m_sig = OperatorMemory("operator_sig_diff_unit_3_5_dense", **SMALL_KW)
    with torch.no_grad():
        m_sig.query_write_a.fill_(0.4)
        m_sig.query_write_b.fill_(0.3)
        _, _, info_sig_off = m_sig.traces(x, disable=("nosig",))
    assert torch.all(info_sig_off["weight"] == 1.0)


@pytest.mark.parametrize(
    "arm",
    [
        "operator_gated_both_unit_4_6_gridpast",
        "operator_post_diff_free_3_5_dense",
        "operator_sig_local_fixed_4_6_gridpast1",
    ],
)
def test_prefix_causality_and_truncation(arm: str) -> None:
    torch.manual_seed(99)
    model = OperatorMemory(arm, **SMALL_KW)
    with torch.no_grad():
        if model.grid:
            model.offsets.normal_(0.0, 0.2)
        if model.query_write_a is not None:
            model.query_write_a.fill_(0.25)
        if model.query_write_b is not None:
            model.query_write_b.fill_(-0.15)
        if model.query_q is not None:
            model.query_q.normal_(0.0, 0.2)
        if model.query_k is not None:
            model.query_k.copy_(torch.linspace(0.5, -0.2, 9))
        if model.operator_both is not None:
            model.operator_both.weight.normal_(0.0, 0.25)

    x, _ = _mixed_xy(2, 16, SMALL_KW["vocab"], seed=47)
    cut = 10
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 7) % SMALL_KW["vocab"]

    with torch.no_grad():
        _, rev_full, info_full = model.traces(x)
        _, rev_mut, info_mut = model.traces(x_mut)
        _, rev_trunc, info_trunc = model.traces(x[:, :cut])

    for other_rev, other_info in ((rev_mut, info_mut), (rev_trunc, info_trunc)):
        assert torch.allclose(rev_full[0][:, :cut], other_rev[0][:, :cut], atol=1e-5)
        if rev_full[1] is not None:
            assert torch.allclose(rev_full[1][:, :cut], other_rev[1][:, :cut], atol=1e-5)
            assert torch.allclose(
                rev_full[2][:, :, :cut, :cut], other_rev[2][:, :, :cut, :cut], atol=1e-5
            )
        for key in ("r", "u", "weight", "gamma", "excess"):
            assert torch.allclose(info_full[key][:, :cut], other_info[key][:, :cut], atol=1e-5)


@pytest.mark.parametrize("wmode", ["flat", "sig", "post", "gated"])
@pytest.mark.parametrize("sub", ["dense", "gridpast1"])
def test_T1_first_token_and_single_expert(wmode: str, sub: str) -> None:
    torch.manual_seed(27)
    model = OperatorMemory(f"operator_{wmode}_both_unit_1_5_{sub}", **SMALL_KW)
    with torch.no_grad():
        if model.query_write_a is not None:
            model.query_write_a.fill_(0.3)
        if model.query_write_b is not None:
            model.query_write_b.fill_(0.25)
        model.operator_both.weight.normal_(0.0, 0.2)

    x, y = _mixed_xy(2, 1, SMALL_KW["vocab"], seed=51)
    _, rev, info = model.traces(x)
    _, ref_rev, _, _, ref_info = _brute_force_reference(model, x)

    assert info["gamma"].shape == (2, 1) and torch.all(info["gamma"] == 1.0)
    assert info["excess"].shape == (2, 1) and torch.all(info["excess"] == 0.0)
    if wmode in ("flat", "post", "gated"):
        assert torch.all(info["weight"] == 1.0)
    assert torch.allclose(info["weight"], ref_info["weight"], atol=1e-5)
    assert torch.allclose(rev[0], ref_rev[0], atol=1e-5)

    loss = model(x, y).mean()
    loss.backward()
    assert model.salient_u.grad is not None and torch.isfinite(model.salient_u.grad).all()
    assert model.operator_a.grad is not None and torch.isfinite(model.operator_a.grad).all()


@pytest.mark.parametrize(
    "arm",
    [
        "operator_gated_both_unit_4_6_gridpast1",
        "operator_post_diff_free_4_6_dense",
        "operator_sig_local_fixed_4_6_gridpast",
    ],
)
def test_gradients_detach_boundaries_and_bf16_autocast(arm: str) -> None:
    torch.manual_seed(55)
    model = OperatorMemory(arm, **SMALL_KW)
    x, y = _mixed_xy(2, 12, SMALL_KW["vocab"], seed=61)

    loss = model(x, y).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad on {name}"

    assert model.salient_u.grad.abs().max() > 0.0
    if model.operator_init != "fixed":
        assert model.operator_a.grad.abs().max() > 0.0
    if model.query_write_a is not None:
        assert model.query_write_a.grad.abs().max() > 0.0
        assert model.query_write_b.grad.abs().max() > 0.0
    if model.operator_both is not None:
        assert model.operator_both.weight.grad.abs().max() > 0.0
        assert model.operator_both.bias.grad.abs().max() > 0.0

    # Loss on u alone must flow to salient_u (and write gates if used), NEVER into backbone/address.
    model.zero_grad(set_to_none=True)
    _, _, info = model.traces(x)
    assert not info["gamma"].requires_grad
    assert not info["excess"].requires_grad
    u_loss = (info["u"] * torch.linspace(-1.0, 1.0, info["u"].numel()).reshape_as(info["u"])).sum()
    u_loss.backward()
    assert model.salient_u.grad is not None and model.salient_u.grad.abs().max() > 0.0
    for name, param in model.named_parameters():
        if not name.startswith(("salient_", "query_", "operator_")):
            assert param.grad is None, f"Unexpected gradient leak from u into {name}"

    # Detach h into _read_route with live common lp: proves P_public(i-1) is strictly detached.
    if model.operator_query in ("diff", "both"):
        model.zero_grad(set_to_none=True)
        h = model.encode(x)
        lp = model.lm_head(h).float().log_softmax(dim=-1)
        r = model._read_route(h.detach(), x, (lp, None, None), set())
        r_loss = (
            r[..., 1:] * torch.linspace(-1.0, 1.0, r[..., 1:].numel()).reshape_as(r[..., 1:])
        ).sum()
        r_loss.backward()
        assert model.query_q.grad is not None and model.query_q.grad.abs().max() > 0.0
        assert model.query_k.grad is not None and model.query_k.grad.abs().max() > 0.0
        for name, param in model.named_parameters():
            if name.startswith(("blocks.", "norm.", "tok_emb.", "lm_head.")):
                assert param.grad is None, f"P_public leaked gradient into {name}"

    # CPU BF16 autocast forward + backward.
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        _, rev, tr = model.traces(x)
        bf_loss = -Predictor.target(rev, x, y).mean()
    assert rev[0].dtype == torch.float32 and torch.isfinite(rev[0]).all()
    assert tr["r"].dtype == torch.float32 and torch.isfinite(tr["r"]).all()
    assert tr["u"].dtype == torch.float32 and torch.isfinite(tr["u"]).all()
    bf_loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad BF16 grad on {name}"
