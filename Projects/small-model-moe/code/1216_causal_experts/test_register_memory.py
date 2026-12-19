"""CPU unit tests for RegisterMemory per-expert causal write gates."""
from __future__ import annotations

import math

import pytest
import torch

from expert import Predictor
from operator_memory import OperatorMemory
from register_memory import RegisterMemory

SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=24, rank=16)


def _mixed_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 6, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    if seq_len >= 8:
        for b in range(batch):
            x[b, 2] = (10 + b) % vocab
            x[b, 5] = (14 + b) % vocab
            x[b, 7] = x[b, 2]
            y[b, 3] = x[b, 1]
    return x, y


def _naive_register_reference(
    model: RegisterMemory,
    x: torch.Tensor,
    disable: tuple[str, ...] = (),
):
    """Independent per-position, per-expert brute-force reference."""
    disable_set = set(disable)
    bsz, seq_len = x.shape
    experts = model.salient_experts
    dim_k = model.salient_dim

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
    U = model.salient_u.float()
    a_vec = model.query_write_a.float()
    b_vec = model.query_write_b.float()

    w_exp = torch.ones((bsz, seq_len, experts), dtype=torch.float32)
    vec = torch.zeros((bsz, seq_len, dim_k), dtype=torch.float32)

    for b in range(bsz):
        for i in range(seq_len):
            tok = int(x[b, i].item())
            if plain or wmode == "sig" or i == 0 or noerror:
                vec[b, i] = U[tok]
            else:
                vec[b, i] = U[tok] - p_all[b, i - 1] @ U

            if plain:
                w_exp[b, i, :] = 1.0
            elif wmode == "sig":
                if nosig:
                    w_exp[b, i, :] = 1.0
                else:
                    for e in range(experts):
                        w_exp[b, i, e] = 2.0 * torch.sigmoid(
                            4.0 * (a_vec[e] * excess[b, i] + b_vec[e])
                        )
            else:  # "gated"
                if i == 0:
                    w_exp[b, i, :] = 1.0
                else:
                    for e in range(experts):
                        val = gamma[b, i]
                        if not nosig:
                            val = val * (
                                2.0 * torch.sigmoid(4.0 * (a_vec[e] * excess[b, i] + b_vec[e]))
                            )
                        w_exp[b, i, e] = val

    if "sharewrite" in disable_set:
        w_exp = w_exp.mean(dim=-1, keepdim=True).expand_as(w_exp)
    if "swapwrite" in disable_set:
        w_exp = torch.roll(w_exp, shifts=1, dims=-1)

    u_out = torch.zeros((bsz, seq_len, experts, dim_k), dtype=torch.float32)
    for b in range(bsz):
        for e in range(experts):
            running = torch.zeros((dim_k,), dtype=torch.float32)
            for i in range(seq_len):
                running = running + w_exp[b, i, e] * vec[b, i]
                u_out[b, i, e] = running * torch.rsqrt(running.pow(2).mean() + 1e-5)

    r = model._read_route(h, x, common, disable_set)
    if "flatgate" in disable_set:
        r = torch.cat(
            [r[..., :1], r[..., 1:].mean(dim=-1, keepdim=True).expand_as(r[..., 1:])], dim=-1
        )
    if "rollgate" in disable_set:
        r = torch.cat([r[..., :1], torch.roll(r[..., 1:], shifts=1, dims=-1)], dim=-1)
    if "exchange" in disable_set:
        u_out = torch.roll(u_out, shifts=1, dims=0)

    A = model.operator_a.float()
    delta = torch.zeros_like(z)
    for e in range(experts):
        delta = delta + 2.0 * r[..., e + 1 : e + 2] * ((u_out[:, :, e, :] @ A[e]) @ U.T)
    z_prime = z + delta
    lp_prime = z_prime.log_softmax(dim=-1)
    return common, (lp_prime, gate, addr), z, z_prime, dict(
        r=r,
        u=u_out,
        weight=w_exp.mean(dim=-1),
        write_by_expert=w_exp,
        gamma=gamma,
        excess=excess,
    )


def test_arm_parsing_init_modes_and_validation() -> None:
    for init_mode in ("zero", "spread", "positive"):
        for experts in (1, 4):
            arm = f"registers_gated_both_{init_mode}_{experts}_5_gridpast1"
            m = RegisterMemory(arm, **SMALL_KW)
            assert m.arm == arm
            assert not hasattr(m, "salient_b")
            assert m.query_write_a.shape == (experts,)
            assert m.query_write_b.shape == (experts,)
            assert torch.all(m.query_write_b == 0.0)
            if init_mode == "zero":
                assert torch.all(m.query_write_a == 0.0)
            elif init_mode == "spread":
                exp_a = torch.linspace(-0.2, 0.2, experts) if experts > 1 else torch.zeros(1)
                assert torch.allclose(m.query_write_a, exp_a, atol=1e-6)
            else:
                assert torch.allclose(m.query_write_a, torch.full((experts,), 0.2), atol=1e-6)

    for bad in (
        "operator_gated_diff_unit_4_6_dense",
        "registers_flat_diff_zero_4_6_dense",
        "registers_post_diff_zero_4_6_dense",
        "registers_sig_base_zero_4_6_dense",
        "registers_sig_diff_bad_4_6_dense",
        "registers_sig_diff_zero_0_6_dense",
        "registers_sig_diff_zero_4_0_dense",
        "registers_sig_diff_zero_4_6_one",
        "registers_sig_diff_zero_4_6",
    ):
        with pytest.raises(ValueError):
            RegisterMemory(bad, **SMALL_KW)
    with pytest.raises(TypeError):
        RegisterMemory(42, **SMALL_KW)  # type: ignore[arg-type]

    m = RegisterMemory("registers_sig_diff_zero_3_5_dense", **SMALL_KW)
    z2 = torch.zeros(2, SMALL_KW["vocab"])
    u2 = torch.zeros(2, 3, 5)
    r2 = torch.zeros(2, 4)
    assert m.revise(z2, u2, r2).shape == (2, SMALL_KW["vocab"])
    assert m.revise(torch.zeros(0, SMALL_KW["vocab"]), torch.zeros(0, 3, 5), torch.zeros(0, 4)).shape == (
        0,
        SMALL_KW["vocab"],
    )
    with pytest.raises(ValueError):
        m.revise(z2, torch.zeros(2, 5), r2)
    with pytest.raises(ValueError):
        m.revise(z2, torch.zeros(2, 4, 5), r2)
    with pytest.raises(ValueError):
        m.revise(z2, u2, torch.zeros(2, 3))
    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, SMALL_KW["vocab"] + 1), u2, r2)


@pytest.mark.parametrize(
    ("wmode", "qmode", "sub"),
    [
        ("sig", "diff", "gridpast1"),
        ("gated", "both", "gridpast"),
        ("gated", "local", "dense"),
    ],
)
def test_equal_write_parity_with_operator_memory(wmode: str, qmode: str, sub: str) -> None:
    torch.manual_seed(123)
    op = OperatorMemory(f"operator_{wmode}_{qmode}_unit_4_6_{sub}", **SMALL_KW)
    torch.manual_seed(123)
    reg = RegisterMemory(f"registers_{wmode}_{qmode}_zero_4_6_{sub}", **SMALL_KW)

    op_sd = op.state_dict()
    reg_sd = reg.state_dict()
    for name, val in op_sd.items():
        if name in ("query_write_a", "query_write_b"):
            continue
        assert torch.equal(reg_sd[name], val), f"Init mismatch on {name}"

    x, _ = _mixed_xy(2, 11, SMALL_KW["vocab"], seed=17)

    # 1. Exact match at zero init.
    with torch.no_grad():
        _, op_rev0, op_info0 = op.traces(x)
        _, reg_rev0, reg_info0 = reg.traces(x)
    assert torch.allclose(reg_rev0[0], op_rev0[0], atol=1e-5)
    assert torch.allclose(reg_info0["r"], op_info0["r"], atol=1e-6)
    assert torch.allclose(reg_info0["weight"], op_info0["weight"], atol=1e-6)

    # 2. Exact match with non-zero identical per-expert write parameters.
    with torch.no_grad():
        op.query_write_a.fill_(0.27)
        op.query_write_b.fill_(-0.19)
        reg.query_write_a.fill_(0.27)
        reg.query_write_b.fill_(-0.19)
        _, op_rev1, op_info1 = op.traces(x)
        _, reg_rev1, reg_info1 = reg.traces(x)
    assert torch.allclose(reg_rev1[0], op_rev1[0], atol=1e-5)
    assert torch.allclose(reg_info1["weight"], op_info1["weight"], atol=1e-6)
    for e in range(4):
        assert torch.allclose(reg_info1["u"][:, :, e, :], op_info1["u"], atol=1e-5)


@pytest.mark.parametrize(
    ("wmode", "qmode", "imode", "experts", "sub"),
    [
        ("sig", "diff", "spread", 4, "gridpast1"),
        ("gated", "both", "spread", 4, "gridpast"),
        ("gated", "local", "positive", 3, "dense"),
        ("sig", "both", "zero", 1, "gridpast1"),
        ("gated", "diff", "spread", 1, "dense"),
    ],
)
def test_independent_per_expert_reference_and_revise_2d_3d(
    wmode: str, qmode: str, imode: str, experts: int, sub: str
) -> None:
    torch.manual_seed(77)
    model = RegisterMemory(f"registers_{wmode}_{qmode}_{imode}_{experts}_5_{sub}", **SMALL_KW)
    with torch.no_grad():
        if model.grid:
            model.offsets.normal_(0.0, 0.25)
        model.query_write_a.copy_(torch.linspace(-0.35, 0.45, experts))
        model.query_write_b.copy_(torch.linspace(0.25, -0.3, experts))
        model.query_q.normal_(0.0, 0.2)
        model.query_k.copy_(torch.linspace(-0.25, 0.55, 9))
        if model.operator_both is not None:
            model.operator_both.weight.normal_(0.0, 0.25)
            model.operator_both.bias.normal_(0.0, 0.2)
        model.salient_w.weight.normal_(0.0, 0.25)
        model.salient_w.bias.normal_(0.0, 0.2)

    x, _ = _mixed_xy(2, 13, SMALL_KW["vocab"], seed=23)
    with torch.no_grad():
        common, rev, info = model.traces(x)
        pred = model.predict(x)
        ref_common, ref_rev, z, ref_z_prime, ref_info = _naive_register_reference(model, x)

    for a, b in zip(pred, rev):
        if a is None:
            assert b is None
        else:
            assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(common[0], ref_common[0], atol=1e-6)
    for key in ("r", "u", "weight", "write_by_expert", "gamma", "excess"):
        assert info[key].shape == ref_info[key].shape
        assert torch.allclose(info[key], ref_info[key], atol=1e-5), f"Mismatch in {key}"
    assert torch.allclose(info["weight"], info["write_by_expert"].mean(dim=-1), atol=1e-6)
    assert torch.allclose(rev[0], ref_rev[0], atol=1e-5)
    assert torch.allclose(Predictor.distribution(rev, x).sum(dim=-1), torch.ones(2, 13), atol=1e-5)

    with torch.no_grad():
        assert torch.allclose(model.revise(z, info["u"], info["r"]), ref_z_prime, atol=1e-5)
        for t in (0, 6, 12):
            assert torch.allclose(
                model.revise(z[:, t, :], info["u"][:, t, :, :], info["r"][:, t, :]),
                ref_z_prime[:, t, :],
                atol=1e-5,
            )


def test_disable_switches_including_sharewrite_and_swapwrite() -> None:
    torch.manual_seed(42)
    model = RegisterMemory("registers_gated_both_spread_4_6_gridpast", **SMALL_KW)
    with torch.no_grad():
        model.offsets.normal_(0.0, 0.25)
        model.query_write_a.copy_(torch.tensor([-0.4, -0.1, 0.2, 0.5]))
        model.query_write_b.copy_(torch.tensor([0.3, -0.2, 0.1, -0.4]))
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
            ("sharewrite",),
            ("swapwrite",),
            ("memory",),
            ("flatgate",),
            ("rollgate",),
            ("exchange",),
        ):
            _, rev_f, info_f = model.traces(x, disable=flags)
            _, ref_f, _, _, ref_info_f = _naive_register_reference(model, x, disable=flags)
            assert torch.allclose(rev_f[0], ref_f[0], atol=1e-5)
            for key in ("r", "u", "weight", "write_by_expert", "gamma", "excess"):
                assert torch.allclose(info_f[key], ref_info_f[key], atol=1e-5)

        # sharewrite averages w across E -> identical u across all E experts.
        _, rev_sh, info_sh = model.traces(x, disable=("sharewrite",))
        assert torch.allclose(
            info_sh["write_by_expert"],
            base_info["write_by_expert"].mean(dim=-1, keepdim=True).expand_as(
                base_info["write_by_expert"]
            ),
            atol=1e-6,
        )
        for e in range(1, 4):
            assert torch.allclose(info_sh["u"][:, :, e, :], info_sh["u"][:, :, 0, :], atol=1e-6)
        assert not torch.allclose(rev_sh[0], base_rev[0])

        # swapwrite rolls w by 1 along E -> u rolls identically along E.
        _, rev_sw, info_sw = model.traces(x, disable=("swapwrite",))
        assert torch.allclose(
            info_sw["write_by_expert"],
            torch.roll(base_info["write_by_expert"], shifts=1, dims=-1),
            atol=1e-6,
        )
        assert torch.allclose(
            info_sw["u"], torch.roll(base_info["u"], shifts=1, dims=-2), atol=1e-6
        )
        assert not torch.allclose(rev_sw[0], base_rev[0])


@pytest.mark.parametrize(
    "arm",
    [
        "registers_gated_both_spread_4_6_gridpast",
        "registers_sig_local_positive_3_5_dense",
    ],
)
def test_prefix_causality_truncation_and_T1_boundaries(arm: str) -> None:
    torch.manual_seed(99)
    model = RegisterMemory(arm, **SMALL_KW)
    with torch.no_grad():
        if model.grid:
            model.offsets.normal_(0.0, 0.2)
        model.query_write_a.copy_(torch.linspace(-0.3, 0.4, model.salient_experts))
        model.query_write_b.copy_(torch.linspace(0.25, -0.2, model.salient_experts))
        model.query_q.normal_(0.0, 0.2)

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
        for key in ("r", "u", "weight", "write_by_expert", "gamma", "excess"):
            assert torch.allclose(info_full[key][:, :cut], other_info[key][:, :cut], atol=1e-5)

    # T = 1 check: sig applies b at t=0; gated sets w[:, 0, :] = 1.
    with torch.no_grad():
        _, rev1, info1 = model.traces(x[:, :1])
        _, ref1, _, _, ref_info1 = _naive_register_reference(model, x[:, :1])
    assert torch.allclose(rev1[0], ref1[0], atol=1e-5)
    assert torch.allclose(info1["write_by_expert"], ref_info1["write_by_expert"], atol=1e-6)
    if model.operator_write == "gated":
        assert torch.all(info1["write_by_expert"] == 1.0)
    else:
        exp_w0 = 2.0 * torch.sigmoid(4.0 * model.query_write_b)
        assert torch.allclose(info1["write_by_expert"][0, 0], exp_w0, atol=1e-6)


@pytest.mark.parametrize(
    "arm",
    [
        "registers_gated_both_spread_4_6_gridpast1",
        "registers_sig_diff_positive_4_6_dense",
    ],
)
def test_gradients_detach_and_bf16_autocast(arm: str) -> None:
    torch.manual_seed(55)
    model = RegisterMemory(arm, **SMALL_KW)
    x, y = _mixed_xy(2, 12, SMALL_KW["vocab"], seed=61)

    loss = model(x, y).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad on {name}"
    assert model.query_write_a.grad.shape == (4,)
    assert model.query_write_b.grad.shape == (4,)
    assert model.query_write_a.grad.abs().min() > 0.0
    assert model.query_write_b.grad.abs().min() > 0.0
    assert model.operator_a.grad.abs().max() > 0.0

    # Stop-gradient check: loss on u alone must not leak into backbone/address.
    model.zero_grad(set_to_none=True)
    _, _, info = model.traces(x)
    assert not info["gamma"].requires_grad and not info["excess"].requires_grad
    u_loss = (info["u"] * torch.linspace(-1.0, 1.0, info["u"].numel()).reshape_as(info["u"])).sum()
    u_loss.backward()
    assert model.query_write_a.grad.abs().max() > 0.0
    assert model.query_write_b.grad.abs().max() > 0.0
    for name, param in model.named_parameters():
        if not name.startswith(("salient_", "query_", "operator_")):
            assert param.grad is None, f"Unexpected gradient leak from u into {name}"

    # CPU BF16 autocast forward + backward.
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        _, rev, tr = model.traces(x)
        bf_loss = -Predictor.target(rev, x, y).mean()
    assert rev[0].dtype == torch.float32 and torch.isfinite(rev[0]).all()
    assert tr["u"].dtype == torch.float32 and torch.isfinite(tr["u"]).all()
    assert tr["write_by_expert"].dtype == torch.float32 and torch.isfinite(tr["write_by_expert"]).all()
    bf_loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad BF16 grad on {name}"
