"""CPU unit tests for Queries decoupled strength and local-window expert routing."""
from __future__ import annotations

import math

import pytest
import torch

from adaptive import Adaptive
from expert import Predictor
from queries import Queries
from salient import Salient

SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=28, rank=16)


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    if seq_len >= 6:
        x[:, 3] = x[:, 1]
        x[:, 5] = x[:, 0]
        y[:, 2] = x[:, 1]
    return x, y


def _naive_queries_reference(
    model: Queries,
    x: torch.Tensor,
    disable: tuple[str, ...] = (),
):
    """Independent position-by-position direct-sum reference for Queries."""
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

    # Write weights and running state u.
    wmode = model.query_write
    dim_k = model.salient_dim
    weight = torch.ones((bsz, seq_len), dtype=torch.float32)
    u_out = torch.zeros((bsz, seq_len, dim_k), dtype=torch.float32)
    U = model.salient_u.float()

    for b in range(bsz):
        running = torch.zeros((dim_k,), dtype=torch.float32)
        for i in range(seq_len):
            tok = int(x[b, i].item())
            if wmode == "flat" or "plainwrite" in disable_set:
                w_i = torch.tensor(1.0, dtype=torch.float32)
            elif wmode == "fixed":
                w_i = gamma[b, i] * torch.sigmoid(2.0 * (excess[b, i] - 1.5))
            elif wmode == "temp":
                a = model.query_write_a[0].float()
                w_i = torch.exp(torch.clamp(4.0 * a * excess[b, i], -6.0, 6.0))
            else:  # "sig"
                a = model.query_write_a[0].float()
                bv = model.query_write_b[0].float()
                w_i = 2.0 * torch.sigmoid(4.0 * (a * excess[b, i] + bv))
            weight[b, i] = w_i
            running = running + w_i * U[tok]
            u_out[b, i] = running * torch.rsqrt(running.pow(2).mean() + 1e-5)

    # Readout gate r via direct lag sum.
    qmode = model.query_mode
    experts = model.salient_experts
    logits = model.salient_w(h).float()
    if qmode == "base":
        r = logits.softmax(dim=-1)
    else:
        c = torch.sigmoid(-logits[..., :1] + math.log(experts))
        if qmode == "split":
            q = logits[..., 1:].softmax(dim=-1)
        elif qmode in ("local", "diff"):
            Q = model.query_q.float()  # [V, E]
            k = model.query_k.float()  # [9]
            u_tok = torch.zeros((bsz, seq_len, experts), dtype=torch.float32)
            for b in range(bsz):
                for i in range(seq_len):
                    tok = int(x[b, i].item())
                    val = Q[tok]
                    if qmode == "diff" and i >= 1:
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
            q = (8.0 * z_q).softmax(dim=-1)
        else:  # "lag"
            Q_lag = model.query_lag.float().view(model.vocab, 9, experts)
            z_q = torch.zeros((bsz, seq_len, experts), dtype=torch.float32)
            for b in range(bsz):
                for t in range(seq_len):
                    acc = torch.zeros((experts,), dtype=torch.float32)
                    for lag in range(9):
                        if t - lag >= 0:
                            tok = int(x[b, t - lag].item())
                            acc = acc + Q_lag[tok, lag]
                    z_q[b, t] = acc / 3.0
            q = (8.0 * z_q).softmax(dim=-1)
        r = torch.cat([1.0 - c, c * q], dim=-1)

    if "flatgate" in disable_set:
        r = torch.cat(
            [r[..., :1], r[..., 1:].mean(dim=-1, keepdim=True).expand_as(r[..., 1:])], dim=-1
        )
    if "rollgate" in disable_set:
        r = torch.cat([r[..., :1], torch.roll(r[..., 1:], shifts=1, dims=-1)], dim=-1)
    if "exchange" in disable_set:
        u_out = torch.roll(u_out, shifts=1, dims=0)

    B_mat = model.salient_b.float()
    delta = torch.zeros_like(z)
    for e in range(experts):
        delta = delta + 4.0 * r[..., e + 1 : e + 2] * (u_out @ B_mat[e])
    lp_prime = (z + delta).log_softmax(dim=-1)
    return common, (lp_prime, gate, addr), dict(
        r=r, u=u_out, weight=weight, gamma=gamma, excess=excess
    )


def test_arm_parsing_init_parity_and_parameter_layout() -> None:
    x, _ = _sample_xy(2, 10, SMALL_KW["vocab"], seed=5)

    # fixed_base / flat_base match Salient bit-for-bit in params and predictions.
    for wmode in ("fixed", "flat"):
        torch.manual_seed(11)
        parent = Salient(f"salient_{wmode}_4_6_gridpast1", **SMALL_KW)
        torch.manual_seed(11)
        model = Queries(f"queries_{wmode}_base_4_6_gridpast1", **SMALL_KW)
        assert model.arm == f"queries_{wmode}_base_4_6_gridpast1"
        assert set(model.state_dict().keys()) == set(parent.state_dict().keys())
        for k, v in parent.state_dict().items():
            assert torch.equal(model.state_dict()[k], v)
        with torch.no_grad():
            p_rev = parent.predict(x)
            m_rev = model.predict(x)
        for a, b in zip(p_rev, m_rev):
            assert torch.equal(a, b)

    # temp_base and sig_base start at weight=1 and match salient_flat at init.
    for wmode, extra in (("temp", {"query_write_a"}), ("sig", {"query_write_a", "query_write_b"})):
        torch.manual_seed(13)
        flat = Salient("salient_flat_3_5_gridpast1", **SMALL_KW)
        torch.manual_seed(13)
        model = Queries(f"queries_{wmode}_base_3_5_gridpast1", **SMALL_KW)
        assert set(model.state_dict().keys()) - set(flat.state_dict().keys()) == extra
        for name in extra:
            assert torch.all(model.state_dict()[name] == 0.0)
        with torch.no_grad():
            _, f_rev, _ = flat.traces(x)
            _, m_rev, m_info = model.traces(x)
        assert torch.all(m_info["weight"] == 1.0)
        assert torch.allclose(m_rev[0], f_rev[0], atol=1e-6)

    # local/diff/lag replace salient_w with single-output Linear preserving row 0 verbatim.
    for qmode, extra in (
        ("local", {"query_q", "query_k"}),
        ("diff", {"query_q", "query_k"}),
        ("lag", {"query_lag"}),
    ):
        torch.manual_seed(17)
        parent = Salient("salient_fixed_4_6_gridpast1", **SMALL_KW)
        torch.manual_seed(17)
        model = Queries(f"queries_fixed_{qmode}_4_6_gridpast1", **SMALL_KW)
        assert model.salient_w.weight.shape == (1, SMALL_KW["dim"])
        assert model.salient_w.bias.shape == (1,)
        assert torch.equal(model.salient_w.weight, parent.salient_w.weight[:1])
        assert torch.equal(model.salient_w.bias, parent.salient_w.bias[:1])
        assert set(model.state_dict().keys()) - set(parent.state_dict().keys()) == extra
        if qmode in ("local", "diff"):
            assert model.query_q.shape == (SMALL_KW["vocab"], 4)
            assert model.query_k.shape == (9,)
            assert torch.allclose(model.query_k, torch.full((9,), 1.0 / 3.0))
        else:
            assert model.query_lag.shape == (SMALL_KW["vocab"], 36)

    for bad in (
        "salient_fixed_4_6_dense",
        "queries_bad_base_4_6_dense",
        "queries_fixed_bad_4_6_dense",
        "queries_fixed_base_0_6_dense",
        "queries_fixed_base_4_0_dense",
        "queries_fixed_base_4_6_one",
        "queries_fixed_base_4_6",
    ):
        with pytest.raises(ValueError):
            Queries(bad, **SMALL_KW)
    with pytest.raises(TypeError):
        Queries(99, **SMALL_KW)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "wmode,qmode,sub",
    [
        ("fixed", "base", "gridpast1"),
        ("flat", "split", "dense"),
        ("temp", "local", "gridpast"),
        ("sig", "diff", "gridpast1"),
        ("temp", "lag", "gridpast"),
        ("fixed", "diff", "dense"),
        ("sig", "split", "gridpast"),
        ("flat", "lag", "gridpast1"),
    ],
)
def test_direct_lag_sum_and_write_formulas_over_long_sequence(
    wmode: str, qmode: str, sub: str
) -> None:
    torch.manual_seed(77)
    model = Queries(f"queries_{wmode}_{qmode}_4_5_{sub}", **SMALL_KW)
    with torch.no_grad():
        if model.grid:
            model.offsets.normal_(0.0, 0.2)
        if model.query_write_a is not None:
            model.query_write_a.fill_(0.22)
        if model.query_write_b is not None:
            model.query_write_b.fill_(-0.18)
        if model.query_q is not None:
            model.query_q.normal_(0.0, 0.15)
        if model.query_k is not None:
            model.query_k.copy_(torch.linspace(-0.4, 0.6, 9))
        if model.query_lag is not None:
            model.query_lag.normal_(0.0, 0.15)
        model.salient_w.weight.normal_(0.0, 0.25)
        model.salient_w.bias.normal_(0.0, 0.2)

    # T = 14 > 9 covers both boundary padding (t < 9) and sliding window truncation (t >= 9).
    x, _ = _sample_xy(2, 14, SMALL_KW["vocab"], seed=23)
    with torch.no_grad():
        common, rev, info = model.traces(x)
        pred = model.predict(x)
        ref_common, ref_rev, ref_info = _naive_queries_reference(model, x)

    for a, b in zip(pred, rev):
        if a is None:
            assert b is None
        else:
            assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(common[0], ref_common[0], atol=1e-6)
    for key in ("r", "u", "weight", "gamma", "excess"):
        assert torch.allclose(info[key], ref_info[key], atol=1e-5), f"Mismatch in {key}"
    assert torch.allclose(rev[0], ref_rev[0], atol=1e-5)
    assert torch.allclose(info["r"].sum(dim=-1), torch.ones(2, 14), atol=1e-6)
    assert torch.allclose(Predictor.distribution(rev, x).sum(dim=-1), torch.ones(2, 14), atol=1e-5)


@pytest.mark.parametrize("qmode", ["base", "split", "local", "diff", "lag"])
@pytest.mark.parametrize("wmode", ["fixed", "flat", "temp", "sig"])
def test_first_token_T1_and_single_expert_E1(wmode: str, qmode: str) -> None:
    torch.manual_seed(31)
    model = Queries(f"queries_{wmode}_{qmode}_1_4_gridpast1", **SMALL_KW)
    with torch.no_grad():
        if model.query_write_a is not None:
            model.query_write_a.fill_(0.3)
        if model.query_write_b is not None:
            model.query_write_b.fill_(0.15)
        if model.query_k is not None:
            model.query_k.copy_(torch.linspace(0.1, 0.9, 9))

    x, y = _sample_xy(2, 1, SMALL_KW["vocab"], seed=19)
    _, rev, info = model.traces(x)
    _, ref_rev, ref_info = _naive_queries_reference(model, x)

    assert info["excess"].shape == (2, 1) and torch.all(info["excess"] == 0.0)
    assert info["gamma"].shape == (2, 1) and torch.all(info["gamma"] == 1.0)
    assert info["r"].shape == (2, 1, 2)
    assert torch.allclose(info["r"].sum(dim=-1), torch.ones(2, 1), atol=1e-6)
    assert torch.allclose(info["weight"], ref_info["weight"], atol=1e-5)
    assert torch.allclose(info["r"], ref_info["r"], atol=1e-5)
    assert torch.allclose(rev[0], ref_rev[0], atol=1e-5)

    loss = model(x, y).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad T=1 grad on {name}"


@pytest.mark.parametrize(
    "arm",
    [
        "queries_temp_diff_4_6_gridpast",
        "queries_sig_lag_4_6_gridpast",
        "queries_fixed_local_3_5_dense",
        "queries_flat_split_4_6_gridpast1",
    ],
)
def test_long_prefix_causality_and_truncation(arm: str) -> None:
    torch.manual_seed(99)
    model = Queries(arm, **SMALL_KW)
    with torch.no_grad():
        if model.grid:
            model.offsets.normal_(0.0, 0.2)
        if model.query_write_a is not None:
            model.query_write_a.fill_(0.25)
        if model.query_write_b is not None:
            model.query_write_b.fill_(-0.1)
        if model.query_q is not None:
            model.query_q.normal_(0.0, 0.2)
        if model.query_k is not None:
            model.query_k.copy_(torch.linspace(0.5, -0.3, 9))
        if model.query_lag is not None:
            model.query_lag.normal_(0.0, 0.2)

    x, _ = _sample_xy(2, 20, SMALL_KW["vocab"], seed=47)
    cut = 13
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


def test_interventions_and_legacy_models_unchanged() -> None:
    torch.manual_seed(42)
    model = Queries("queries_sig_diff_4_6_gridpast", **SMALL_KW)
    with torch.no_grad():
        model.offsets.normal_(0.0, 0.2)
        model.query_write_a.fill_(0.3)
        model.query_write_b.fill_(-0.2)
        model.query_q.normal_(0.0, 0.2)
        model.query_k.copy_(torch.linspace(0.1, 0.9, 9))

    x, _ = _sample_xy(3, 12, SMALL_KW["vocab"], seed=53)
    with torch.no_grad():
        base_common, base_rev, base_info = model.traces(x)

        _, r_off, i_off = model.traces(x, disable="salient")
        assert torch.equal(r_off[0], base_common[0])
        assert all(v is None for v in i_off.values())

        for flag in ("plainwrite", "memory", "flatgate", "rollgate", "exchange"):
            _, rev_f, info_f = model.traces(x, disable=(flag,))
            _, ref_f, ref_info_f = _naive_queries_reference(model, x, disable=(flag,))
            assert torch.allclose(rev_f[0], ref_f[0], atol=1e-5)
            assert torch.allclose(info_f["r"], ref_info_f["r"], atol=1e-5)
            assert torch.allclose(info_f["u"], ref_info_f["u"], atol=1e-5)
            assert torch.allclose(info_f["weight"], ref_info_f["weight"], atol=1e-5)
            if flag == "plainwrite":
                assert torch.all(info_f["weight"] == 1.0)
            if flag == "flatgate":
                assert torch.allclose(info_f["r"][..., 0], base_info["r"][..., 0], atol=1e-6)
                assert torch.allclose(
                    info_f["r"][..., 1:],
                    ((1.0 - base_info["r"][..., :1]) / 4.0).expand_as(info_f["r"][..., 1:]),
                    atol=1e-6,
                )
            if flag == "rollgate":
                assert torch.allclose(info_f["r"][..., 0], base_info["r"][..., 0], atol=1e-6)
                assert torch.allclose(
                    info_f["r"][..., 1:], torch.roll(base_info["r"][..., 1:], 1, -1), atol=1e-6
                )
            if flag == "exchange":
                assert torch.equal(info_f["r"], base_info["r"])
                assert torch.equal(info_f["u"], torch.roll(base_info["u"], 1, 0))
            if flag == "memory":
                assert rev_f[1] is None and rev_f[2] is None

    # Smoke-check legacy Salient and Adaptive still run cleanly with _read_route hook.
    torch.manual_seed(64)
    sal = Salient("salient_post_4_6_gridpast", **SMALL_KW)
    adap = Adaptive("adaptive_dual_4_6_gridpast", **SMALL_KW)
    with torch.no_grad():
        assert sal.predict(x)[0].shape == (3, 12, SMALL_KW["vocab"])
        assert adap.predict(x)[0].shape == (3, 12, SMALL_KW["vocab"])


@pytest.mark.parametrize(
    "arm",
    [
        "queries_temp_local_4_6_gridpast1",
        "queries_sig_diff_4_6_gridpast1",
        "queries_temp_lag_4_6_gridpast1",
        "queries_sig_split_4_6_gridpast1",
    ],
)
def test_gradients_and_detach_boundaries(arm: str) -> None:
    torch.manual_seed(55)
    model = Queries(arm, **SMALL_KW)
    x, y = _sample_xy(2, 12, SMALL_KW["vocab"], seed=61)

    loss = model(x, y).mean()
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad on {name}"

    assert model.query_write_a.grad.abs().max() > 0.0
    if model.query_write_b is not None:
        assert model.query_write_b.grad.abs().max() > 0.0
    if model.query_q is not None:
        assert model.query_q.grad.abs().max() > 0.0
        assert model.query_k.grad.abs().max() > 0.0
    if model.query_lag is not None:
        assert model.query_lag.grad.abs().max() > 0.0
    assert model.salient_w.weight.grad.abs().max() > 0.0
    assert model.salient_w.bias.grad.abs().max() > 0.0

    # Verify write statistics (excess) are detached: loss on u alone must not reach backbone.
    model.zero_grad(set_to_none=True)
    _, _, info = model.traces(x)
    assert not info["excess"].requires_grad
    assert not info["gamma"].requires_grad
    u_loss = (info["u"] * torch.linspace(-1.0, 1.0, info["u"].numel()).reshape_as(info["u"])).sum()
    u_loss.backward()
    assert model.query_write_a.grad is not None and model.query_write_a.grad.abs().max() > 0.0
    for name, param in model.named_parameters():
        if not name.startswith(("salient_", "query_")):
            assert param.grad is None, f"Unexpected gradient leak from u into {name}"


def test_diff_public_prob_detached_and_bf16_autocast() -> None:
    torch.manual_seed(88)
    model = Queries("queries_flat_diff_4_6_dense", **SMALL_KW)
    x, y = _sample_xy(2, 12, SMALL_KW["vocab"], seed=71)

    # Detach h into _read_route while keeping common lp live: loss on r must flow to
    # query_q and query_k and NOT to backbone/lm_head (proving P_public(i-1) is detached).
    model.zero_grad(set_to_none=True)
    h = model.encode(x)
    lp = model.lm_head(h).float().log_softmax(dim=-1)
    r = model._read_route(h.detach(), x, (lp, None, None), set())
    r_loss = (
        r[..., 1:]
        * torch.linspace(-1.0, 1.0, r[..., 1:].numel()).reshape_as(r[..., 1:])
    ).sum()
    r_loss.backward()
    assert model.query_q.grad is not None and model.query_q.grad.abs().max() > 0.0
    assert model.query_k.grad is not None and model.query_k.grad.abs().max() > 0.0
    assert model.tok_emb.weight.grad is None
    for name, param in model.named_parameters():
        if name.startswith(("blocks.", "norm.", "tok_emb.", "lm_head.")):
            assert param.grad is None, f"P_public leaked gradient into {name}"

    # CPU BF16 autocast check for both diff and lag with gridpast.
    for arm in ("queries_sig_diff_4_8_gridpast", "queries_temp_lag_4_8_gridpast"):
        torch.manual_seed(91)
        m = Queries(arm, **SMALL_KW)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            _, rev, tr = m.traces(x)
            loss = -Predictor.target(rev, x, y).mean()
        assert rev[0].dtype == torch.float32 and torch.isfinite(rev[0]).all()
        assert tr["r"].dtype == torch.float32 and torch.isfinite(tr["r"]).all()
        assert tr["weight"].dtype == torch.float32 and torch.isfinite(tr["weight"]).all()
        loss.backward()
        for name, param in m.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad BF16 grad on {name}"
