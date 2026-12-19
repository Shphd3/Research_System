"""CPU unit tests for Associative context-routed prediction-error memory."""
from __future__ import annotations

import math

import pytest
import torch

from associative import Associative, _rms_last
from expert import Predictor
from study import Study

SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=20, rank=16)


def _mixed_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 7, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    if seq_len >= 6:
        for b in range(batch):
            x[b, 2] = (12 + b) % vocab
            x[b, 4] = x[b, 2]
            y[b, 3] = x[b, 1]
    return x, y


def _naive_assoc_reference(
    model: Associative,
    x: torch.Tensor,
    disable: tuple[str, ...] = (),
):
    """Independent position-by-position reference with explicit column-vector B_e @ x_e."""
    disable_set = set(disable)
    bsz, seq_len = x.shape
    experts = model.assoc_experts
    dim_k = model.assoc_dim

    h = model.encode(x)
    z = model.lm_head(h).float()
    lp = z.log_softmax(dim=-1)

    addr_disable = disable_set - {
        "study", "branch", "equalread", "rollread", "rollwrite", "equalwrite", "exchange", "unweighted"
    }
    if model.parts and "memory" not in disable_set:
        gate, addr = model.address(h, x, lp, addr_disable)
    else:
        gate, addr = None, None
    common = (lp, gate, addr)

    U = model.study_u.float()
    p_all = lp.detach().exp()
    gamma = torch.ones((bsz, seq_len), dtype=torch.float32)
    excess = torch.zeros((bsz, seq_len), dtype=torch.float32)
    for b in range(bsz):
        for i in range(1, seq_len):
            prev_lp = lp[b, i - 1].detach()
            prev_p = p_all[b, i - 1]
            tok = int(x[b, i].item())
            excess[b, i] = (prev_p * prev_lp).sum() - prev_lp[tok]
            if gate is not None and addr is not None:
                p_pub = gate[b, i - 1, 0].detach() * prev_p[tok]
                p_mem = torch.tensor(0.0)
                for e in range(model.parts):
                    mass = sum(
                        (addr[b, e, i - 1, j].detach() for j in range(i) if int(x[b, j].item()) == tok),
                        torch.tensor(0.0),
                    )
                    p_mem = p_mem + gate[b, i - 1, e + 1].detach() * mass
                gamma[b, i] = p_pub / (p_pub + p_mem)

    D = torch.zeros((bsz, seq_len, dim_k), dtype=torch.float32)
    for b in range(bsz):
        for i in range(seq_len):
            tok = int(x[b, i].item())
            ux = U[tok]
            if model.assoc_write == "count" or i == 0:
                D[b, i] = ux
            else:
                err = ux - p_all[b, i - 1] @ U
                if model.assoc_write == "select":
                    st = torch.sigmoid(model.write_slope[0] * (excess[b, i] - model.write_threshold[0]))
                    if "unweighted" in disable_set:
                        st = torch.tensor(1.0)
                    err = err * st
                D[b, i] = gamma[b, i] * err

    S = torch.cumsum(D, dim=1)
    u = _rms_last(S)
    r = 2.0 * torch.sigmoid(model.study_w(h).float())

    h_prev = torch.zeros_like(h)
    if seq_len > 1:
        h_prev[:, 1:, :] = h[:, :-1, :]
    if model.assoc_key == "prev":
        key_in = h_prev.float()
    elif model.assoc_key == "event":
        key_in = _rms_last(model.tok_emb(x))
    else:
        key_in = (h_prev.float() + _rms_last(model.tok_emb(x))) / math.sqrt(2.0)

    k = float(experts) * model.assoc_knet(key_in).float().softmax(dim=-1)
    q = model.assoc_qnet(h.float()).float().softmax(dim=-1)

    if "equalwrite" in disable_set:
        k = torch.ones_like(k)
    if "rollwrite" in disable_set:
        k = torch.roll(k, shifts=1, dims=-1)
    if "equalread" in disable_set:
        q = torch.full_like(q, 1.0 / float(experts))
    if "rollread" in disable_set:
        q = torch.roll(q, shifts=1, dims=-1)

    T_mat = torch.zeros((bsz, seq_len, experts, dim_k), dtype=torch.float32)
    for b in range(bsz):
        for t in range(seq_len):
            for e in range(experts):
                if model.assoc_pool == "tied":
                    T_mat[b, t, e] = k[b, t, e] * S[b, t]
                else:
                    acc = sum((k[b, i, e] * D[b, i] for i in range(t + 1)), torch.zeros(dim_k))
                    if model.assoc_pool == "center":
                        k_mean = sum((k[b, i, e] for i in range(t + 1)), torch.tensor(0.0)) / float(t + 1)
                        acc = acc - k_mean * S[b, t]
                    T_mat[b, t, e] = acc

    t_norm = torch.zeros_like(T_mat)
    for b in range(bsz):
        for t in range(seq_len):
            ms = T_mat[b, t].pow(2).mean()
            t_norm[b, t] = T_mat[b, t] * torch.rsqrt(ms + 1e-5)

    B_mat = model.assoc_b.float()  # [E, K, K]
    V = torch.zeros_like(t_norm)
    for b in range(bsz):
        for t in range(seq_len):
            for e in range(experts):
                # Column-vector convention: B_e @ RMS(T)_e
                V[b, t, e] = torch.mv(B_mat[e], t_norm[b, t, e])

    if "exchange" in disable_set:
        u = torch.roll(u, shifts=1, dims=0)
        V = torch.roll(V, shifts=1, dims=0)

    if "branch" in disable_set:
        v = r * u
    else:
        mixed = (q.unsqueeze(-1) * V).sum(dim=-2)
        v = r * (u + model.assoc_beta.float() * mixed)

    lp_prime = (z + v @ U.T).log_softmax(dim=-1)
    return common, (lp_prime, gate, addr), dict(
        u=u, r=r, D=D, keys=k, queries=q, values=V, delta=v
    )


@pytest.mark.parametrize("write", ["select", "post", "count"])
@pytest.mark.parametrize("sub", ["gridpast1", "dense"])
def test_parent_seed_parity_disable_branch_and_single_lm_head(write: str, sub: str) -> None:
    x, y = _mixed_xy(2, 9, SMALL_KW["vocab"], seed=5)

    torch.manual_seed(111)
    st = Study(f"study_{write}_1_10_{sub}", **SMALL_KW)
    torch.manual_seed(111)
    am = Associative(f"assoc_{write}_prev_center_4_10_{sub}", **SMALL_KW)

    for name, val in st.state_dict().items():
        assert torch.equal(am.state_dict()[name], val), f"Parent init mismatch on {name}"

    calls = 0

    def _hook(_mod, _inp, _out):
        nonlocal calls
        calls += 1

    handle = am.lm_head.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            am.predict(x)
            assert calls == 1
            calls = 0
            _, rev_br, info_br = am.traces(x, disable=("branch",))
            assert calls == 1
        calls = 0
        am(x, y)
        assert calls == 1
    finally:
        handle.remove()

    # disable=('branch',) reproduces parent Study bit-for-bit while keeping trace shapes.
    with torch.no_grad():
        st_rev = st.predict(x)
    for a, b in zip(st_rev, rev_br):
        if a is None:
            assert b is None
        else:
            assert torch.allclose(a, b, atol=1e-6)
    assert info_br["r"].shape == (2, 9, 1)
    assert info_br["keys"].shape == (2, 9, 4)
    assert info_br["queries"].shape == (2, 9, 4)
    assert info_br["values"].shape == (2, 9, 4, 10)
    assert info_br["delta"].shape == (2, 9, 10)


@pytest.mark.parametrize(
    ("write", "key_mode", "pool", "experts", "dim_k", "sub"),
    [
        ("select", "prev", "center", 4, 7, "gridpast1"),
        ("post", "both", "raw", 3, 6, "gridpast"),
        ("count", "event", "tied", 2, 5, "dense"),
        ("select", "event", "center", 2, 8, "dense"),
        ("post", "prev", "tied", 4, 7, "gridpast1"),
    ],
)
def test_naive_column_vector_reference_and_revise_shapes(
    write: str, key_mode: str, pool: str, experts: int, dim_k: int, sub: str
) -> None:
    torch.manual_seed(202)
    m = Associative(f"assoc_{write}_{key_mode}_{pool}_{experts}_{dim_k}_{sub}", **SMALL_KW)
    with torch.no_grad():
        if m.grid:
            m.offsets.normal_(0.0, 0.25)
        m.study_w.weight.normal_(0.0, 0.3)
        m.study_w.bias.normal_(0.0, 0.2)
        m.assoc_knet.weight.normal_(0.0, 0.4)
        m.assoc_knet.bias.normal_(0.0, 0.3)
        m.assoc_qnet.weight.normal_(0.0, 0.4)
        m.assoc_qnet.bias.normal_(0.0, 0.3)
        # Strongly asymmetric B_e to catch any transpose/column-vector mismatch.
        asym = torch.triu(torch.randn(experts, dim_k, dim_k), diagonal=1) * 0.6
        m.assoc_b.add_(asym)
        m.assoc_beta.fill_(0.35)

    x, _ = _mixed_xy(2, 10, SMALL_KW["vocab"], seed=19)
    with torch.no_grad():
        common, rev, info = m.traces(x)
        pred = m.predict(x)
        ref_common, ref_rev, ref_info = _naive_assoc_reference(m, x)

    for a, b in zip(pred, rev):
        if a is None:
            assert b is None
        else:
            assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(common[0], ref_common[0], atol=1e-6)
    assert torch.allclose(rev[0], ref_rev[0], atol=1e-5)
    assert torch.allclose(Predictor.distribution(rev, x).sum(dim=-1), torch.ones(2, 10), atol=1e-5)

    for k_name in ("u", "r", "D", "keys", "queries", "values", "delta"):
        assert torch.allclose(info[k_name], ref_info[k_name], atol=1e-5), f"Mismatch in {k_name}"

    # Verify revise() across 1D, 2D, 3D, and 4D leading dimensions.
    with torch.no_grad():
        assert torch.allclose(
            m.revise(info["u"][0, 4], info["r"][0, 4], info["queries"][0, 4], info["values"][0, 4]),
            info["delta"][0, 4],
            atol=1e-6,
        )
        assert torch.allclose(
            m.revise(info["u"][:, 4], info["r"][:, 4], info["queries"][:, 4], info["values"][:, 4]),
            info["delta"][:, 4],
            atol=1e-6,
        )
        assert torch.allclose(
            m.revise(
                info["u"].reshape(2, 2, 5, dim_k),
                info["r"].reshape(2, 2, 5, 1),
                info["queries"].reshape(2, 2, 5, experts),
                info["values"].reshape(2, 2, 5, experts, dim_k),
            ),
            info["delta"].reshape(2, 2, 5, dim_k),
            atol=1e-6,
        )


def test_center_collapse_at_uniform_writes_and_all_disable_flags() -> None:
    torch.manual_seed(303)
    m = Associative("assoc_select_both_center_4_8_gridpast", **SMALL_KW)
    with torch.no_grad():
        m.offsets.normal_(0.0, 0.2)
        m.assoc_knet.weight.normal_(0.0, 0.5)
        m.assoc_qnet.weight.normal_(0.0, 0.5)
        m.assoc_beta.fill_(0.4)

    x, _ = _mixed_xy(3, 9, SMALL_KW["vocab"], seed=41)
    with torch.no_grad():
        base_common, base_rev, base_info = m.traces(x)

        # At t=0 in center mode, T[:, 0] == 0 so values[:, 0] == 0.
        assert torch.all(base_info["values"][:, 0] == 0.0)

        # Under equalwrite (k=1 everywhere), center collapses T=0 -> V=0 -> matches disable='branch'.
        _, rev_ew, info_ew = m.traces(x, disable=("equalwrite",))
        _, rev_br, _ = m.traces(x, disable=("branch",))
        assert torch.all(info_ew["keys"] == 1.0)
        assert torch.allclose(info_ew["values"], torch.zeros_like(info_ew["values"]), atol=1e-6)
        assert torch.allclose(rev_ew[0], rev_br[0], atol=1e-6)

        # study off returns common verbatim and all-None trace fields.
        _, rev_off, info_off = m.traces(x, disable="study")
        assert torch.equal(rev_off[0], base_common[0])
        assert all(v is None for v in info_off.values())

        for flag in ("memory", "unweighted", "branch", "equalread", "rollread", "rollwrite", "equalwrite", "exchange"):
            _, rev_f, info_f = m.traces(x, disable=(flag,))
            _, ref_rev, ref_info = _naive_assoc_reference(m, x, disable=(flag,))
            assert torch.allclose(rev_f[0], ref_rev[0], atol=1e-5)
            for key in ("u", "r", "D", "keys", "queries", "values", "delta"):
                assert info_f[key].shape == base_info[key].shape
                assert torch.allclose(info_f[key], ref_info[key], atol=1e-5)
            if flag == "exchange":
                assert torch.equal(info_f["u"], torch.roll(base_info["u"], 1, 0))
                assert torch.equal(info_f["values"], torch.roll(base_info["values"], 1, 0))
                assert torch.equal(info_f["queries"], base_info["queries"])
            if flag == "rollwrite":
                assert torch.equal(info_f["keys"], torch.roll(base_info["keys"], 1, -1))
            if flag == "rollread":
                assert torch.equal(info_f["queries"], torch.roll(base_info["queries"], 1, -1))
            if flag == "equalread":
                assert torch.allclose(info_f["queries"], torch.full_like(base_info["queries"], 0.25))


@pytest.mark.parametrize(
    "arm",
    [
        "assoc_select_prev_center_4_8_gridpast",
        "assoc_post_both_raw_3_7_dense",
        "assoc_count_event_tied_4_8_gridpast1",
    ],
)
def test_prefix_causality_truncation_and_T1(arm: str) -> None:
    torch.manual_seed(404)
    m = Associative(arm, **SMALL_KW)
    with torch.no_grad():
        if m.grid:
            m.offsets.normal_(0.0, 0.2)
        m.assoc_knet.weight.normal_(0.0, 0.3)
        m.assoc_qnet.weight.normal_(0.0, 0.3)

    x, _ = _mixed_xy(2, 12, SMALL_KW["vocab"], seed=53)
    cut = 7
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 5) % SMALL_KW["vocab"]

    with torch.no_grad():
        _, rev_full, info_full = m.traces(x)
        _, rev_mut, info_mut = m.traces(x_mut)
        _, rev_trunc, info_trunc = m.traces(x[:, :cut])
    for o_rev, o_info in ((rev_mut, info_mut), (rev_trunc, info_trunc)):
        assert torch.allclose(rev_full[0][:, :cut], o_rev[0][:, :cut], atol=1e-5)
        for key in ("u", "r", "D", "keys", "queries", "values", "delta"):
            assert torch.allclose(info_full[key][:, :cut], o_info[key][:, :cut], atol=1e-5)

    # T = 1 boundary check.
    with torch.no_grad():
        _, rev1, _ = m.traces(x[:, :1])
        _, ref1, _ = _naive_assoc_reference(m, x[:, :1])
    assert torch.allclose(rev1[0], ref1[0], atol=1e-5)


@pytest.mark.parametrize("key_mode", ["prev", "both", "event"])
@pytest.mark.parametrize("pool", ["center", "raw", "tied"])
def test_gradients_to_all_learned_params_and_bf16(key_mode: str, pool: str) -> None:
    torch.manual_seed(505)
    m = Associative(f"assoc_select_{key_mode}_{pool}_4_8_gridpast1", **SMALL_KW)
    x, y = _mixed_xy(2, 9, SMALL_KW["vocab"], seed=67)

    loss = m(x, y).mean()
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
    for name in (
        "assoc_knet.weight",
        "assoc_knet.bias",
        "assoc_qnet.weight",
        "assoc_qnet.bias",
        "assoc_b",
        "assoc_beta",
        "study_u",
        "study_w.weight",
    ):
        grad = dict(m.named_parameters())[name].grad
        assert grad is not None and grad.abs().max() > 0.0, f"Zero grad on {name} ({key_mode}/{pool})"

    # For key='prev', confirm shifted h_prev is trainable (keys carry gradient into backbone).
    if key_mode == "prev" and pool == "center":
        m.zero_grad(set_to_none=True)
        _, _, info = m.traces(x)
        k_loss = (info["keys"] * torch.linspace(-1.0, 1.0, info["keys"].numel()).reshape_as(info["keys"])).sum()
        k_loss.backward()
        assert m.blocks[0].attn.qkv.weight.grad is not None
        assert m.blocks[0].attn.qkv.weight.grad.abs().max() > 0.0

    # CPU BF16 autocast check.
    if key_mode == "both" and pool in ("center", "tied"):
        m.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            _, rev_bf, info_bf = m.traces(x)
            bf_loss = -Predictor.target(rev_bf, x, y).mean()
        assert rev_bf[0].dtype == torch.float32 and torch.isfinite(rev_bf[0]).all()
        assert info_bf["delta"].dtype == torch.float32 and torch.isfinite(info_bf["delta"]).all()
        bf_loss.backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"


def test_malformed_arms_and_revise_validation() -> None:
    for bad in (
        "study_post_1_8_dense",
        "assoc_bad_prev_center_4_8_dense",
        "assoc_post_bad_center_4_8_dense",
        "assoc_post_prev_bad_4_8_dense",
        "assoc_post_prev_center_1_8_dense",  # E must be >= 2
        "assoc_post_prev_center_0_8_dense",
        "assoc_post_prev_center_4_0_dense",
        "assoc_post_prev_center_4_8_one",
        "assoc_post_prev_center_4_8",
    ):
        with pytest.raises(ValueError):
            Associative(bad, **SMALL_KW)
    with pytest.raises(TypeError):
        Associative(123, **SMALL_KW)  # type: ignore[arg-type]

    m = Associative("assoc_post_prev_center_3_6_dense", **SMALL_KW)
    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, 5), torch.zeros(2, 1), torch.zeros(2, 3), torch.zeros(2, 3, 6))
    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, 6), torch.zeros(2, 2), torch.zeros(2, 3), torch.zeros(2, 3, 6))
    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, 6), torch.zeros(2, 1), torch.zeros(2, 4), torch.zeros(2, 3, 6))
    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, 6), torch.zeros(2, 1), torch.zeros(2, 3), torch.zeros(2, 4, 6))
