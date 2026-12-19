"""CPU unit tests for BindingOperator orthogonal write-routing and conditional-read memory."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from binding_operator import BindingOperator, _parse_binding_arm, _rms_last
from operator_memory import OperatorMemory
from salient import _RMS_EPS

SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=16, rank=16)


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    return x, y


def _stepwise_reference(
    m: BindingOperator,
    D: torch.Tensor,
    u: torch.Tensor,
    h: torch.Tensor,
    x: torch.Tensor,
    z: torch.Tensor,
    r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent time-step loop reference for keys, route_writes, and revise."""
    bsz, seq_len, dim_k = D.shape
    experts = m.salient_experts
    emb = m.tok_emb(x).float()

    k_list = []
    state_list = []
    rev_list = []

    S_t = torch.zeros((bsz, dim_k), dtype=torch.float32)
    A_t = torch.zeros((bsz, experts, dim_k), dtype=torch.float32)
    k_sum_t = torch.zeros((bsz, experts), dtype=torch.float32)

    for t in range(seq_len):
        h_prev_t = torch.zeros((bsz, m.dim), dtype=torch.float32) if t == 0 else h[:, t - 1].float()
        emb_rms_t = _rms_last(emb[:, t])
        if m.bind_key == "prev":
            key_in = h_prev_t
        elif m.bind_key == "event":
            key_in = emb_rms_t
        else:  # "both"
            key_in = (h_prev_t + emb_rms_t) / math.sqrt(2.0)
        k_t = float(experts) * m.bind_keys(key_in.to(dtype=m.bind_keys.weight.dtype)).float().softmax(dim=-1)
        k_list.append(k_t)

        d_t = D[:, t].float()
        S_t = S_t + d_t
        A_t = A_t + k_t.unsqueeze(-1) * d_t.unsqueeze(-2)
        k_sum_t = k_sum_t + k_t

        if m.bind_pool == "tied":
            T_t = k_t.unsqueeze(-1) * S_t.unsqueeze(-2)
        elif m.bind_pool == "raw":
            T_t = A_t
        else:  # "center"
            T_t = A_t - (k_sum_t / float(t + 1)).unsqueeze(-1) * S_t.unsqueeze(-2)

        t_norm = T_t * torch.rsqrt(T_t.pow(2).mean(dim=(-2, -1), keepdim=True) + _RMS_EPS)
        st_t = u[:, t].float().unsqueeze(-2) + m.bind_scale.float() * t_norm
        state_list.append(st_t)

        r_exp = r[:, t, 1:].float()
        if m.bind_read == "uniform":
            r_exp = r_exp.mean(dim=-1, keepdim=True).expand_as(r_exp)
        v_t = torch.zeros((bsz, dim_k), dtype=torch.float32)
        for e in range(experts):
            v_t = v_t + r_exp[:, e : e + 1] * torch.matmul(st_t[:, e], m.operator_a[e].float())
        rev_t = z[:, t].float() + 2.0 * torch.matmul(v_t, m.salient_u.float().T)
        rev_list.append(rev_t)

    return (
        torch.stack(k_list, dim=1),
        torch.stack(state_list, dim=1),
        torch.stack(rev_list, dim=1),
    )


def test_parser_validation_and_seed_init_parity() -> None:
    assert _parse_binding_arm("binding_gated_both_center_adaptive_4_16_gridpast1") == (
        "gated",
        "both",
        "center",
        "adaptive",
        4,
        16,
        "gridpast1",
    )

    with pytest.raises(TypeError):
        _parse_binding_arm(42)  # type: ignore[arg-type]

    for bad in (
        "operator_gated_both_unit_4_16_gridpast1",
        "binding_flat_both_center_adaptive_4_16_gridpast1",
        "binding_sig_both_center_adaptive_4_16_gridpast1",
        "binding_gated_bad_center_adaptive_4_16_gridpast1",
        "binding_gated_both_bad_adaptive_4_16_gridpast1",
        "binding_gated_both_center_bad_4_16_gridpast1",
        "binding_gated_both_center_adaptive_1_16_gridpast1",
        "binding_gated_both_center_adaptive_04_16_gridpast1",
        "binding_gated_both_center_adaptive_4_0_gridpast1",
        "binding_gated_both_center_adaptive_4_16_badsub",
        "binding_gated_both_center_adaptive_4_16",
    ):
        with pytest.raises(ValueError):
            BindingOperator(bad, **SMALL_KW)

    # Exact bit-for-bit shared init parity with parent OperatorMemory (m13) AND across all modes.
    torch.manual_seed(101)
    m_parent = OperatorMemory("operator_gated_both_unit_4_16_gridpast1", **SMALL_KW)
    parent_sd = m_parent.state_dict()

    variants = []
    for key_m in ("prev", "both", "event"):
        for pool_m in ("raw", "center", "tied"):
            for read_m in ("adaptive", "uniform"):
                torch.manual_seed(101)
                mb = BindingOperator(
                    f"binding_gated_{key_m}_{pool_m}_{read_m}_4_16_gridpast1", **SMALL_KW
                )
                variants.append(mb)
                assert mb.bind_keys.weight.shape == (4, SMALL_KW["dim"])
                assert mb.bind_keys.bias is not None and torch.all(mb.bind_keys.bias == 0.0)
                assert torch.allclose(mb.bind_scale, torch.tensor(0.1))
                for k, v in parent_sd.items():
                    assert torch.equal(mb.state_dict()[k], v), f"Shared init mismatch on {k}"

    ref_sd = variants[0].state_dict()
    for mb in variants[1:]:
        assert list(mb.state_dict().keys()) == list(ref_sd.keys())
        for k, v in ref_sd.items():
            assert torch.equal(mb.state_dict()[k], v), f"Mode init mismatch on {k}"


@pytest.mark.parametrize("write_m", ["gated", "post"])
@pytest.mark.parametrize("key_m", ["prev", "both", "event"])
@pytest.mark.parametrize("pool_m", ["raw", "center", "tied"])
@pytest.mark.parametrize("read_m", ["adaptive", "uniform"])
def test_stepwise_reference_all_modes_first_token_and_2d_3d(
    write_m: str, key_m: str, pool_m: str, read_m: str
) -> None:
    torch.manual_seed(202)
    m = BindingOperator(
        f"binding_{write_m}_{key_m}_{pool_m}_{read_m}_4_16_gridpast1", **SMALL_KW
    ).eval()
    with torch.no_grad():
        m.bind_keys.weight.normal_(0.0, 0.3)
        m.bind_keys.bias.normal_(0.0, 0.2)
        m.bind_scale.fill_(0.35)

    for seq_len in (1, 7):  # test T=1 (first token) and multi-step T=7
        x, _ = _sample_xy(2, seq_len, SMALL_KW["vocab"], seed=21 + seq_len)
        gen = torch.Generator().manual_seed(31 + seq_len)
        h = torch.randn(2, seq_len, SMALL_KW["dim"], generator=gen)
        D = torch.randn(2, seq_len, 16, generator=gen)
        u = torch.randn(2, seq_len, 16, generator=gen)
        z = torch.randn(2, seq_len, SMALL_KW["vocab"], generator=gen)
        r = torch.softmax(torch.randn(2, seq_len, 5, generator=gen), dim=-1)

        with torch.no_grad():
            k_act = m.keys(h, x)
            st_act = m.route_writes(D, u, h, x, set())
            rev_act = m.revise(z, st_act, r)
            k_ref, st_ref, rev_ref = _stepwise_reference(m, D, u, h, x, z, r)

        assert k_act.shape == (2, seq_len, 4)
        assert st_act.shape == (2, seq_len, 4, 16)
        assert rev_act.shape == (2, seq_len, SMALL_KW["vocab"])
        assert torch.allclose(k_act.sum(dim=-1), torch.full((2, seq_len), 4.0), atol=1e-5)
        assert torch.allclose(k_act, k_ref, atol=1e-6)
        assert torch.allclose(st_act, st_ref, atol=1e-5)
        assert torch.allclose(rev_act, rev_ref, atol=1e-5)

        if pool_m == "center":
            # At t=0, centered deviation T_0 == 0 so state[:, 0] == u[:, 0, None, :].
            assert torch.allclose(st_act[:, 0], u[:, 0:1].expand(2, 4, 16), atol=1e-6)

        # 2D revise matches 3D slice.
        with torch.no_grad():
            rev_2d = m.revise(z[:, -1], st_act[:, -1], r[:, -1])
        assert rev_2d.shape == (2, SMALL_KW["vocab"])
        assert torch.allclose(rev_2d, rev_act[:, -1], atol=1e-6)

    # Shape error checks.
    with pytest.raises(ValueError):
        m.keys(torch.zeros(2, 3, SMALL_KW["dim"] - 1), torch.zeros(2, 3, dtype=torch.long))
    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, SMALL_KW["vocab"]), torch.zeros(2, 4, 15), torch.zeros(2, 5))
    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, SMALL_KW["vocab"]), torch.zeros(2, 4, 16), torch.zeros(2, 4))


def test_extras_restores_parent_disables_uniform_and_transfer() -> None:
    torch.manual_seed(303)
    m_parent = OperatorMemory("operator_gated_both_unit_4_16_gridpast1", **SMALL_KW).eval()
    torch.manual_seed(303)
    m_ad = BindingOperator("binding_gated_both_center_adaptive_4_16_gridpast1", **SMALL_KW).eval()
    torch.manual_seed(303)
    m_un = BindingOperator("binding_gated_both_center_uniform_4_16_gridpast1", **SMALL_KW).eval()

    with torch.no_grad():
        m_parent.operator_both.weight.normal_(0.0, 0.3)
        m_ad.operator_both.weight.copy_(m_parent.operator_both.weight)
        m_un.operator_both.weight.copy_(m_parent.operator_both.weight)
        m_ad.bind_keys.weight.normal_(0.0, 0.5)
        m_ad.bind_scale.fill_(0.5)
        m_un.bind_keys.weight.copy_(m_ad.bind_keys.weight)
        m_un.bind_scale.copy_(m_ad.bind_scale)

    x, _ = _sample_xy(2, 9, SMALL_KW["vocab"], seed=33)
    with torch.no_grad():
        _, rev_p, info_p = m_parent.traces(x)
        _, rev_ex, info_ex = m_ad.traces(x, disable=("extras",))
        _, rev_eq, _ = m_ad.traces(x, disable=("equalwrite",))
        _, rev_ad, info_ad = m_ad.traces(x)
        _, rev_flat, _ = m_ad.traces(x, disable=("flatgate",))
        _, rev_un, _ = m_un.traces(x)
        _, rev_roll_w, _ = m_ad.traces(x, disable=("rollwrite",))
        _, rev_roll_g, _ = m_ad.traces(x, disable=("rollgate",))

        # extras restores parent OperatorMemory exactly.
        assert torch.allclose(rev_ex[0], rev_p[0], atol=1e-5)
        assert torch.equal(info_ex["u"], info_p["u"].unsqueeze(-2).expand_as(info_ex["u"]))
        # For POOL=center, equalwrite (k=1) makes T_mat=0 -> also restores parent OperatorMemory.
        assert torch.allclose(rev_eq[0], rev_p[0], atol=1e-5)
        # Adaptive with flatgate equals uniform read.
        assert torch.allclose(rev_flat[0], rev_un[0], atol=1e-5)
        # Adaptive full differs from extras, uniform, rollwrite, and rollgate.
        assert not torch.allclose(rev_ad[0], rev_ex[0], atol=1e-5)
        assert not torch.allclose(rev_ad[0], rev_un[0], atol=1e-5)
        assert not torch.allclose(rev_ad[0], rev_roll_w[0], atol=1e-5)
        assert not torch.allclose(rev_ad[0], rev_roll_g[0], atol=1e-5)

        # keys() disables check + external state/r transfer into revise().
        h = m_ad.encode(x)
        k_base = m_ad.keys(h, x)
        k_eq = m_ad.keys(h, x, {"equalwrite"})
        k_rw = m_ad.keys(h, x, {"rollwrite"})
        assert torch.equal(k_eq, torch.ones_like(k_base))
        assert torch.equal(k_rw, torch.roll(k_base, shifts=1, dims=-1))

        z = m_ad.lm_head(h).float()
        assert torch.allclose(
            m_un.revise(z, info_ad["u"], info_ad["r"]),
            m_ad.revise(z, info_ad["u"], torch.cat([info_ad["r"][..., :1], info_ad["r"][..., 1:].mean(-1, keepdim=True).expand_as(info_ad["r"][..., 1:])], dim=-1)),
            atol=1e-5,
        )


def test_prefix_causality_gradients_bf16_and_state_dict_replay(tmp_path: Path) -> None:
    x, y = _sample_xy(2, 11, SMALL_KW["vocab"], seed=41)
    cut = 6
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 4) % SMALL_KW["vocab"]

    # 1. Prefix causality across KEY and POOL combinations.
    for key_m, pool_m in (("prev", "raw"), ("both", "center"), ("event", "tied")):
        torch.manual_seed(401)
        m = BindingOperator(f"binding_gated_{key_m}_{pool_m}_adaptive_4_16_gridpast1", **SMALL_KW).eval()
        with torch.no_grad():
            m.bind_keys.weight.normal_(0.0, 0.4)
            m.bind_scale.fill_(0.4)
            _, rev_full, info_full = m.traces(x)
            _, rev_mut, info_mut = m.traces(x_mut)
            _, rev_pref, _ = m.traces(x[:, :cut])
            h_full = m.encode(x)
            h_mut = m.encode(x_mut)
            assert torch.allclose(rev_full[0][:, :cut], rev_mut[0][:, :cut], atol=1e-5)
            assert torch.allclose(rev_full[0][:, :cut], rev_pref[0], atol=1e-5)
            assert torch.allclose(info_full["u"][:, :cut], info_mut["u"][:, :cut], atol=1e-5)
            assert torch.allclose(m.keys(h_full, x)[:, :cut], m.keys(h_mut, x_mut)[:, :cut], atol=1e-5)

    # 2. Gradients across raw/center/tied and adaptive/uniform.
    for pool_m, read_m in (("raw", "adaptive"), ("center", "adaptive"), ("tied", "uniform")):
        torch.manual_seed(402)
        mg = BindingOperator(f"binding_gated_both_{pool_m}_{read_m}_4_16_gridpast1", **SMALL_KW)
        with torch.no_grad():
            mg.bind_keys.weight.normal_(0.0, 0.3)
            mg.operator_both.weight.normal_(0.0, 0.25)
        mg.zero_grad(set_to_none=True)
        loss = mg(x, y).mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert mg.bind_keys.weight.grad is not None and mg.bind_keys.weight.grad.abs().max() > 0.0
        assert mg.bind_keys.bias.grad is not None and mg.bind_keys.bias.grad.abs().max() > 0.0
        assert mg.bind_scale.grad is not None and mg.bind_scale.grad.abs() > 0.0
        assert mg.operator_a.grad is not None and mg.operator_a.grad.abs().max() > 0.0
        if read_m == "uniform":
            assert mg.operator_both.weight.grad is not None
            assert mg.operator_both.weight.grad.abs().max() < 1e-6

    # 3. CPU BF16 autocast preserves FP32 keys/route_writes/revise and finite gradients.
    torch.manual_seed(409)
    m_bf = BindingOperator("binding_gated_both_center_adaptive_4_16_gridpast1", **SMALL_KW)
    m_bf.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        h_bf = m_bf.encode(x)
        k_bf = m_bf.keys(h_bf, x)
        d_bf = torch.randn(2, 11, 16, dtype=torch.bfloat16)
        u_bf = torch.randn(2, 11, 16, dtype=torch.bfloat16)
        st_bf = m_bf.route_writes(d_bf, u_bf, h_bf, x, set())
        r_bf = torch.softmax(torch.randn(2, 11, 5), dim=-1).to(torch.bfloat16)
        rev_bf = m_bf.revise(torch.randn(2, 11, SMALL_KW["vocab"], dtype=torch.bfloat16), st_bf, r_bf)
        bf_loss = m_bf(x, y).mean()
    assert k_bf.dtype == torch.float32 and st_bf.dtype == torch.float32 and rev_bf.dtype == torch.float32
    assert torch.isfinite(bf_loss)
    bf_loss.backward()
    for name, p in m_bf.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"

    # 4. state_dict save & strict reload reproduces bit-identical eval outputs.
    m_bf.eval()
    ckpt = tmp_path / "binding_op.pt"
    torch.save(m_bf.state_dict(), ckpt)
    m_re = BindingOperator("binding_gated_both_center_adaptive_4_16_gridpast1", **SMALL_KW)
    m_re.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    m_re.eval()
    with torch.no_grad():
        _, rev1, info1 = m_bf.traces(x)
        _, rev2, info2 = m_re.traces(x)
        assert torch.equal(rev1[0], rev2[0])
        assert torch.equal(info1["u"], info2["u"])
        assert torch.equal(m_bf.keys(m_bf.encode(x), x), m_re.keys(m_re.encode(x), x))
