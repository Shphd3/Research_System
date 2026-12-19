"""CPU unit tests for Recall query-conditioned causal prefix error selection."""
from __future__ import annotations

import math

import pytest
import torch

from associative import Associative, _rms_last
from expert import Predictor
from recall import Recall, parse_recall_arm
from study import Study

SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=20, rank=16)


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    return x, y


def _naive_recall_reference(
    model: Recall,
    x: torch.Tensor,
    disable: tuple[str, ...] = (),
):
    """Independent position-by-position FP64 reference for Recall."""
    disable_set = set(disable)
    bsz, seq_len = x.shape
    experts = model.assoc_experts
    dim_k = model.assoc_dim
    head_dim = model.recall_head_dim

    h = model.encode(x)
    z = model.lm_head(h).float()
    lp = z.log_softmax(dim=-1)

    addr_disable = disable_set - {
        "study", "branch", "equalread", "rollread", "rollwrite", "equalwrite",
        "fixedhistory", "sharehistory", "exchange", "unweighted",
    }
    if model.parts and "memory" not in disable_set:
        gate, addr = model.address(h, x, lp, addr_disable)
    else:
        gate, addr = None, None
    common = (lp, gate, addr)

    U = model.study_u.double()
    p_all = lp.detach().double().exp()
    gamma = torch.ones((bsz, seq_len), dtype=torch.float64)
    excess = torch.zeros((bsz, seq_len), dtype=torch.float64)
    for b in range(bsz):
        for i in range(1, seq_len):
            prev_lp = lp[b, i - 1].detach().double()
            prev_p = p_all[b, i - 1]
            tok = int(x[b, i].item())
            excess[b, i] = (prev_p * prev_lp).sum() - prev_lp[tok]
            if gate is not None and addr is not None:
                p_pub = gate[b, i - 1, 0].detach().double() * prev_p[tok]
                p_mem = torch.tensor(0.0, dtype=torch.float64)
                for e in range(model.parts):
                    mass = sum(
                        (addr[b, e, i - 1, j].detach().double() for j in range(i) if int(x[b, j].item()) == tok),
                        torch.tensor(0.0, dtype=torch.float64),
                    )
                    p_mem = p_mem + gate[b, i - 1, e + 1].detach().double() * mass
                gamma[b, i] = p_pub / (p_pub + p_mem)

    D = torch.zeros((bsz, seq_len, dim_k), dtype=torch.float64)
    for b in range(bsz):
        for i in range(seq_len):
            tok = int(x[b, i].item())
            ux = U[tok]
            if model.assoc_write == "count" or i == 0:
                D[b, i] = ux
            else:
                err = ux - p_all[b, i - 1] @ U
                if model.assoc_write == "select":
                    st = torch.sigmoid(
                        model.write_slope[0].double() * (excess[b, i] - model.write_threshold[0].double())
                    )
                    if "unweighted" in disable_set:
                        st = torch.tensor(1.0, dtype=torch.float64)
                    err = err * st
                D[b, i] = gamma[b, i] * err

    S = torch.cumsum(D, dim=1)
    u = S * torch.rsqrt(S.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    r = 2.0 * torch.sigmoid(model.study_w(h).double())

    h_prev = torch.zeros_like(h)
    if seq_len > 1:
        h_prev[:, 1:, :] = h[:, :-1, :]
    if model.assoc_key == "prev":
        key_in = h_prev.double()
    elif model.assoc_key == "event":
        key_in = _rms_last(model.tok_emb(x)).double()
    else:
        key_in = (h_prev.double() + _rms_last(model.tok_emb(x)).double()) / math.sqrt(2.0)

    h_d = h.double()
    k_logits = (
        key_in @ model.assoc_knet.weight.double().T + model.assoc_knet.bias.double()
    )
    use_fixed = (model.recall_hist == "fixed") or ("fixedhistory" in disable_set)
    q_in = torch.zeros_like(h_d) if use_fixed else h_d
    q_proj = (
        q_in @ model.recall_qproj.weight.double().T + model.recall_qproj.bias.double()
    ).view(bsz, seq_len, experts, head_dim)
    k_proj = (
        key_in @ model.recall_kproj.weight.double().T + model.recall_kproj.bias.double()
    ).view(bsz, seq_len, experts, head_dim)

    scores = torch.zeros((bsz, experts, seq_len, seq_len), dtype=torch.float64)
    for b in range(bsz):
        for t in range(seq_len):
            for i in range(seq_len):
                for e in range(experts):
                    dot = (q_proj[b, t, e] * k_proj[b, i, e]).sum() / math.sqrt(head_dim)
                    scores[b, e, t, i] = k_logits[b, i, e] + dot

    if model.recall_hist == "shared" or "sharehistory" in disable_set:
        scores = scores.mean(dim=1, keepdim=True).expand_as(scores)
    if model.recall_hist == "mirror":
        scores = scores.flip(dims=(1,))
    if "equalwrite" in disable_set:
        scores = torch.zeros_like(scores)
    if "rollwrite" in disable_set:
        scores = torch.roll(scores, shifts=1, dims=1)

    attention = torch.zeros_like(scores)
    T_mat = torch.zeros((bsz, seq_len, experts, dim_k), dtype=torch.float64)
    for b in range(bsz):
        for t in range(seq_len):
            for e in range(experts):
                a_row = torch.softmax(scores[b, e, t, : t + 1], dim=0)
                attention[b, e, t, : t + 1] = a_row
                acc = sum((a_row[i] * D[b, i] for i in range(t + 1)), torch.zeros(dim_k, dtype=torch.float64))
                if model.assoc_pool == "center":
                    acc = acc - S[b, t] / float(t + 1)
                T_mat[b, t, e] = acc * float(t + 1)

    q_logits = h_d @ model.assoc_qnet.weight.double().T + model.assoc_qnet.bias.double()
    if model.recall_read == "soft":
        q = q_logits.softmax(dim=-1)
    elif model.recall_read == "flat":
        q = torch.full((bsz, seq_len, experts), 1.0 / float(experts), dtype=torch.float64)
    else:
        zc = q_logits - q_logits.mean(dim=-1, keepdim=True)
        if model.recall_read == "sphere":
            zc = zc * torch.rsqrt(zc.pow(2).mean(dim=-1, keepdim=True) + 1e-4)
        q = (1.0 + 1.5 * zc) / float(experts)

    if "equalread" in disable_set:
        q = torch.full_like(q, 1.0 / float(experts))
    if "rollread" in disable_set:
        q = torch.roll(q, shifts=1, dims=-1)

    t_norm = T_mat * torch.rsqrt(T_mat.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-5)
    B_mat = model.assoc_b.double()
    V = torch.zeros_like(t_norm)
    for b in range(bsz):
        for t in range(seq_len):
            for e in range(experts):
                V[b, t, e] = torch.mv(B_mat[e], t_norm[b, t, e])

    if "exchange" in disable_set:
        u = torch.roll(u, shifts=1, dims=0)
        V = torch.roll(V, shifts=1, dims=0)

    if "branch" in disable_set:
        v = r * u
    else:
        mixed = (q.unsqueeze(-1) * V).sum(dim=-2)
        v = r * (u + model.assoc_beta.double() * mixed)

    lp_prime = (z.double() + v @ U.T).log_softmax(dim=-1)
    return common, (lp_prime.float(), gate, addr), dict(
        u=u.float(),
        r=r.float(),
        D=D.float(),
        queries=q.float(),
        values=V.float(),
        delta=v.float(),
        attention=attention.float(),
    )


def test_associative_legacy_path_unchanged() -> None:
    torch.manual_seed(11)
    am = Associative("assoc_select_both_center_4_8_gridpast1", **SMALL_KW).eval()
    assert not hasattr(am, "recall_fit")
    x, _ = _sample_xy(2, 8, SMALL_KW["vocab"], seed=1)
    with torch.no_grad():
        _, _, info = am.traces(x)
    assert "attention" not in info
    with pytest.raises(ValueError):
        Associative("assoc_post_prev_center_1_8_dense", **SMALL_KW)


def test_parent_init_parity_mode_alignment_and_branch_study_fallback() -> None:
    x, _ = _sample_xy(2, 9, SMALL_KW["vocab"], seed=7)

    torch.manual_seed(101)
    st = Study("study_select_1_8_gridpast1", **SMALL_KW).eval()
    torch.manual_seed(101)
    am = Associative("assoc_select_both_center_4_8_gridpast1", **SMALL_KW).eval()
    torch.manual_seed(101)
    rc = Recall("recall_select_both_query_center_soft_4_8_8_gridpast1", **SMALL_KW).eval()

    for name, val in st.state_dict().items():
        assert torch.equal(rc.state_dict()[name], val), f"Study init mismatch on {name}"
    for name, val in am.state_dict().items():
        assert torch.equal(rc.state_dict()[name], val), f"Associative init mismatch on {name}"

    # All hist/read variants share identical parameter names, order, and initial values.
    ref_sd = rc.state_dict()
    for hist in ("query", "fixed", "shared", "mirror"):
        for read in ("soft", "flat", "linear", "sphere"):
            torch.manual_seed(101)
            other = Recall(
                f"recall_select_both_{hist}_center_{read}_4_8_8_gridpast1", **SMALL_KW
            )
            assert list(other.state_dict().keys()) == list(ref_sd.keys())
            for k, v in ref_sd.items():
                assert torch.equal(other.state_dict()[k], v), f"Init mismatch on {k} ({hist}/{read})"

    # disable=('branch',) degenerates to pure Study; disable='study' returns all-None info without state.
    with torch.no_grad():
        st_rev = st.predict(x)
        _, rc_br, info_br = rc.traces(x, disable=("branch",))
        c_off, rev_off, info_off = rc.traces(x, disable="study")
    assert torch.allclose(rc_br[0], st_rev[0], atol=1e-6)
    assert info_br["attention"].shape == (2, 4, 9, 9)
    assert torch.equal(rev_off[0], c_off[0])
    assert all(v is None for v in info_off.values()) and "attention" in info_off


@pytest.mark.parametrize(
    ("write", "key", "hist", "pool", "read", "experts", "dim_k", "head_dim", "sub"),
    [
        ("select", "both", "query", "center", "soft", 4, 8, 8, "gridpast1"),
        ("post", "prev", "fixed", "raw", "flat", 4, 8, 4, "gridpast"),
        ("count", "event", "shared", "center", "linear", 2, 6, 8, "dense"),
        ("select", "both", "mirror", "center", "sphere", 4, 8, 16, "gridpast1"),
        ("post", "event", "query", "center", "soft", 1, 8, 4, "dense"),
        ("select", "prev", "query", "raw", "sphere", 1, 6, 8, "gridpast1"),
    ],
)
def test_naive_loop_reference_including_T1_and_exact_t0_zero(
    write: str,
    key: str,
    hist: str,
    pool: str,
    read: str,
    experts: int,
    dim_k: int,
    head_dim: int,
    sub: str,
) -> None:
    torch.manual_seed(202)
    arm = f"recall_{write}_{key}_{hist}_{pool}_{read}_{experts}_{dim_k}_{head_dim}_{sub}"
    m = Recall(arm, **SMALL_KW).eval()
    with torch.no_grad():
        if m.grid:
            m.offsets.normal_(0.0, 0.2)
        m.study_w.weight.normal_(0.0, 0.3)
        m.assoc_knet.weight.normal_(0.0, 0.4)
        m.assoc_knet.bias.normal_(0.0, 0.2)
        m.assoc_qnet.weight.normal_(0.0, 0.4)
        m.assoc_qnet.bias.normal_(0.0, 0.2)
        m.recall_qproj.weight.normal_(0.0, 0.3)
        m.recall_kproj.weight.normal_(0.0, 0.3)
        m.recall_kproj.bias.normal_(0.0, 0.2)
        m.assoc_b.add_(torch.triu(torch.randn(experts, dim_k, dim_k), diagonal=1) * 0.4)
        m.assoc_beta.fill_(0.35)

    for seq_len in (1, 9):
        x, _ = _sample_xy(2, seq_len, SMALL_KW["vocab"], seed=21 + seq_len)
        with torch.no_grad():
            _, rev, info = m.traces(x)
            _, ref_rev, ref_info = _naive_recall_reference(m, x)
        assert torch.allclose(rev[0], ref_rev[0], atol=1e-5)
        for k_name in ("u", "r", "D", "queries", "values", "delta", "attention"):
            assert torch.allclose(info[k_name], ref_info[k_name], atol=1e-5), f"Mismatch in {k_name}"
        if pool == "center":
            assert torch.equal(info["values"][:, 0], torch.zeros_like(info["values"][:, 0]))
        if read in ("linear", "sphere", "flat", "soft"):
            assert torch.allclose(
                info["queries"].sum(dim=-1), torch.ones(2, seq_len), atol=1e-5
            )


def test_disable_flags_reproduce_control_modes_and_no_double_roll() -> None:
    torch.manual_seed(303)
    m_q = Recall("recall_select_both_query_center_soft_4_8_8_gridpast1", **SMALL_KW).eval()
    with torch.no_grad():
        m_q.assoc_knet.weight.normal_(0.0, 0.4)
        m_q.assoc_qnet.weight.normal_(0.0, 0.5)
        m_q.recall_qproj.weight.normal_(0.0, 0.4)
        m_q.recall_kproj.weight.normal_(0.0, 0.4)
        m_q.assoc_beta.fill_(0.4)
    sd = m_q.state_dict()

    m_fix = Recall("recall_select_both_fixed_center_soft_4_8_8_gridpast1", **SMALL_KW).eval()
    m_sh = Recall("recall_select_both_shared_center_soft_4_8_8_gridpast1", **SMALL_KW).eval()
    m_fl = Recall("recall_select_both_query_center_flat_4_8_8_gridpast1", **SMALL_KW).eval()
    for mod in (m_fix, m_sh, m_fl):
        mod.load_state_dict(sd, strict=True)

    x, _ = _sample_xy(2, 9, SMALL_KW["vocab"], seed=31)
    with torch.no_grad():
        _, rev_q, info_q = m_q.traces(x)
        _, rev_fh, info_fh = m_q.traces(x, disable=("fixedhistory",))
        _, rev_fix, info_fix = m_fix.traces(x)
        assert torch.allclose(rev_fh[0], rev_fix[0], atol=1e-6)
        assert torch.allclose(info_fh["attention"], info_fix["attention"], atol=1e-6)

        _, rev_sh_d, info_sh_d = m_q.traces(x, disable=("sharehistory",))
        _, rev_sh, info_sh = m_sh.traces(x)
        assert torch.allclose(rev_sh_d[0], rev_sh[0], atol=1e-6)
        assert torch.allclose(info_sh_d["attention"], info_sh["attention"], atol=1e-6)

        _, rev_er, info_er = m_q.traces(x, disable=("equalread",))
        _, rev_fl, info_fl = m_fl.traces(x)
        assert torch.allclose(rev_er[0], rev_fl[0], atol=1e-6)
        assert torch.allclose(info_er["queries"], info_fl["queries"], atol=1e-6)

        # equalwrite in center collapses strictly to 0 at every t -> matches branch-off Study.
        _, rev_ew, info_ew = m_q.traces(x, disable=("equalwrite",))
        _, rev_br, _ = m_q.traces(x, disable=("branch",))
        assert torch.equal(info_ew["values"], torch.zeros_like(info_ew["values"]))
        assert torch.equal(rev_ew[0], rev_br[0])

        # rollwrite rolls attention along expert dim 1; mirror flips attention along dim 1.
        _, _, info_rw = m_q.traces(x, disable=("rollwrite",))
        assert torch.allclose(info_rw["attention"], torch.roll(info_q["attention"], 1, dims=1), atol=1e-6)
        m_mir = Recall("recall_select_both_mirror_center_soft_4_8_8_gridpast1", **SMALL_KW).eval()
        m_mir.load_state_dict(sd, strict=True)
        _, _, info_mir = m_mir.traces(x)
        assert torch.allclose(info_mir["attention"], info_q["attention"].flip(dims=(1,)), atol=1e-6)

        # rollread rolls queries exactly once across soft, linear, and sphere.
        for read in ("soft", "linear", "sphere"):
            mr = Recall(f"recall_select_both_query_center_{read}_4_8_8_gridpast1", **SMALL_KW).eval()
            mr.load_state_dict(sd, strict=True)
            _, _, i_base = mr.traces(x)
            _, _, i_rr = mr.traces(x, disable=("rollread",))
            _, _, i_eq = mr.traces(x, disable=("equalread",))
            assert not torch.allclose(i_rr["queries"], i_base["queries"], atol=1e-4)
            assert torch.allclose(i_rr["queries"], torch.roll(i_base["queries"], 1, dims=-1), atol=1e-6)
            assert torch.allclose(i_eq["queries"], torch.full_like(i_base["queries"], 0.25), atol=1e-6)


@pytest.mark.parametrize("hist", ["query", "fixed", "shared", "mirror"])
def test_prefix_causality_no_future_leak(hist: str) -> None:
    torch.manual_seed(404)
    m = Recall(f"recall_select_both_{hist}_center_sphere_4_8_8_gridpast1", **SMALL_KW).eval()
    with torch.no_grad():
        m.recall_qproj.weight.normal_(0.0, 0.3)
        m.recall_kproj.weight.normal_(0.0, 0.3)
        m.assoc_qnet.weight.normal_(0.0, 0.3)
        m.assoc_beta.fill_(0.35)

    x, _ = _sample_xy(2, 11, SMALL_KW["vocab"], seed=41)
    cut = 6
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 5) % SMALL_KW["vocab"]

    with torch.no_grad():
        _, rev_full, info_full = m.traces(x)
        _, rev_mut, info_mut = m.traces(x_mut)
        _, rev_pref, info_pref = m.traces(x[:, :cut])

    upper = torch.triu(torch.ones((11, 11), dtype=torch.bool), diagonal=1)
    assert torch.equal(info_full["attention"][:, :, upper], torch.zeros_like(info_full["attention"][:, :, upper]))
    for o_rev, o_info in ((rev_mut, info_mut), (rev_pref, info_pref)):
        assert torch.allclose(rev_full[0][:, :cut], o_rev[0][:, :cut], atol=1e-5)
        assert torch.allclose(info_full["values"][:, :cut], o_info["values"][:, :cut], atol=1e-5)
        assert torch.allclose(
            info_full["attention"][:, :, :cut, :cut],
            o_info["attention"][:, :, :cut, :cut],
            atol=1e-5,
        )


def test_bf16_large_K_zero_first_position_and_effective_gradients() -> None:
    # Large K=128 under CPU BF16 autocast must still keep t=0 strictly 0 in center mode.
    torch.manual_seed(505)
    m_big = Recall("recall_select_both_query_center_sphere_4_128_16_gridpast1", **SMALL_KW)
    x_bf, y_bf = _sample_xy(2, 9, SMALL_KW["vocab"], seed=51)
    for seq_len in (1, 3, 9):
        m_big.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            _, rev_bf, info_bf = m_big.traces(x_bf[:, :seq_len])
            loss_bf = -Predictor.target(rev_bf, x_bf[:, :seq_len], y_bf[:, :seq_len]).mean()
        assert rev_bf[0].dtype == torch.float32 and torch.isfinite(rev_bf[0]).all()
        assert info_bf["attention"].dtype == torch.float32 and torch.isfinite(info_bf["attention"]).all()
        assert torch.equal(info_bf["values"][:, 0], torch.zeros_like(info_bf["values"][:, 0]))
        assert torch.isfinite(loss_bf)
        loss_bf.backward()
        for name, p in m_big.named_parameters():
            if seq_len == 1 and p.grad is None:
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"

    # Effective gradients across hist, read, and E=1; every parameter must have finite non-None grad.
    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=52)
    for arm, expect_zero in (
        ("recall_select_both_query_center_soft_4_8_8_gridpast1", ()),
        ("recall_select_both_fixed_center_linear_4_8_8_gridpast1", ("recall_qproj.weight",)),
        ("recall_select_both_shared_raw_sphere_4_8_8_gridpast1", ()),
        ("recall_select_both_mirror_center_flat_4_8_8_gridpast1", ("assoc_qnet.weight", "assoc_qnet.bias")),
        ("recall_select_both_query_center_soft_1_8_4_dense", ("assoc_qnet.weight", "assoc_qnet.bias")),
    ):
        torch.manual_seed(506)
        mod = Recall(arm, **SMALL_KW)
        mod.zero_grad(set_to_none=True)
        mod(x, y).mean().backward()
        params = dict(mod.named_parameters())
        for name, p in params.items():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (
                f"Expected explicit finite grad on {name} for {arm}"
            )
        for name in (
            "recall_qproj.bias",
            "recall_kproj.weight",
            "assoc_knet.weight",
            "assoc_b",
            "assoc_beta",
        ):
            g = params[name].grad
            assert g is not None and g.abs().max() > 0.0, (
                f"Expected non-zero grad on {name} for {arm}"
            )
        # recall_kproj.bias shifts scores equally across history i -> zero softmax grad.
        kb_g = params["recall_kproj.bias"].grad
        assert kb_g is not None and kb_g.abs().max() < 1e-6
        for name in expect_zero:
            g = params[name].grad
            assert g is not None and g.abs().max() == 0.0, f"Expected zero grad on {name} for {arm}"


def test_invalid_recall_arms_fail_closed() -> None:
    with pytest.raises(TypeError):
        parse_recall_arm(123)  # type: ignore[arg-type]
    for bad in (
        "assoc_select_both_center_4_8_gridpast1",
        "recall_bad_both_query_center_soft_4_8_8_gridpast1",
        "recall_select_bad_query_center_soft_4_8_8_gridpast1",
        "recall_select_both_bad_center_soft_4_8_8_gridpast1",
        "recall_select_both_query_tied_soft_4_8_8_gridpast1",  # tied invalid for Recall
        "recall_select_both_query_center_bad_4_8_8_gridpast1",
        "recall_select_both_query_center_soft_0_8_8_gridpast1",
        "recall_select_both_query_center_soft_3_8_8_gridpast1",  # E must be in {1,2,4,8,16}
        "recall_select_both_query_center_soft_32_8_8_gridpast1",
        "recall_select_both_query_center_soft_04_8_8_gridpast1",
        "recall_select_both_query_center_soft_4_0_8_gridpast1",
        "recall_select_both_query_center_soft_4_8_2_gridpast1",  # D must be in {4,8,16,32,64}
        "recall_select_both_query_center_soft_4_8_12_gridpast1",
        "recall_select_both_query_center_soft_4_8_128_gridpast1",
        "recall_select_both_query_center_soft_4_8_8_badsub",
        "recall_select_both_query_center_soft_4_8_8",
    ):
        with pytest.raises(ValueError):
            Recall(bad, **SMALL_KW)
