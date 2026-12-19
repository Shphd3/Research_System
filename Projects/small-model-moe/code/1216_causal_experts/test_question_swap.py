"""Standalone CPU unit tests for paired question-swap interventions in question_swap.py."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from expert import Predictor
from operator_controls import SharedOperator
from operator_memory import OperatorMemory
from question_swap import paired

EXPECTED_KEYS = frozenset(
    {
        "original",
        "alternative",
        "keep_memory",
        "only_memory",
        "early",
        "early_alt",
        "only_ratio",
        "only_carrier",
        "only_strength",
        "fixed_only",
    }
)
SMALL_KW = dict(vocab=24, dim=24, layers=2, heads=4, span=20, rank=12)


def _randomize_model(m: OperatorMemory, seed: int = 41) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if m.parts > 0:
            m.mem_slope.copy_(torch.randn(m.parts, generator=g) * 0.3 + 0.25)
            m.route_head.bias.copy_(torch.randn(m.parts + 1, generator=g) * 0.4)
        if m.grid:
            m.offsets.copy_(torch.randn(m.offsets.shape, generator=g) * 0.3)
        if m.feedback:
            m.gain.copy_(torch.linspace(0.6, 1.3, m.parts))
            m.trust.copy_(torch.linspace(0.4, 0.9, m.parts))
        if m.sharp:
            m.reliability.copy_(torch.linspace(0.3, 0.7, m.parts))
        m.salient_u.copy_(torch.randn(m.salient_u.shape, generator=g) * 0.3)
        m.salient_w.weight.copy_(torch.randn(m.salient_w.weight.shape, generator=g) * 0.3)
        m.salient_w.bias.copy_(torch.randn(m.salient_w.bias.shape, generator=g) * 0.3)
        if m.query_write_a is not None:
            m.query_write_a.fill_(0.3)
            m.query_write_b.fill_(-0.1)
        if m.query_q is not None:
            m.query_q.copy_(torch.randn(m.query_q.shape, generator=g) * 0.3)
            m.query_k.copy_(torch.linspace(-0.2, 0.5, 9))
        if m.operator_both is not None:
            m.operator_both.weight.copy_(torch.randn(m.operator_both.weight.shape, generator=g) * 0.3)
            m.operator_both.bias.copy_(torch.randn(m.operator_both.bias.shape, generator=g) * 0.25)
        m.operator_a.copy_(torch.randn(m.operator_a.shape, generator=g) * 0.35)


def _make_pair(
    bsz: int = 3,
    seq_len: int = 12,
    t: int = 9,
    first: int = 7,
    vocab: int = 24,
    seed: int = 17,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(1, 10, (bsz, seq_len), generator=g, dtype=torch.long)
    alt = x.clone()
    alt[:, first] = (x[:, first] + 3) % (vocab - 2) + 1
    # Future tokens from t + 1 onward differ (full sentence including answer at t + 1).
    alt[:, t + 1 :] = (x[:, t + 1 :] + 5) % (vocab - 2) + 1
    return x, alt


@pytest.mark.parametrize(
    ("cls", "arm", "is_shared"),
    [
        (OperatorMemory, "operator_gated_both_unit_4_8_gridpast1", False),
        (OperatorMemory, "operator_post_diff_free_4_6_dense", False),
        (SharedOperator, "nonlinear_gated_both_unit_4_8_gridpast1", True),
        (SharedOperator, "average_gated_both_unit_4_8_gridpast1", True),
    ],
)
def test_paired_cpu_operator_and_nonlinear_gridpast1_and_future_invariance(
    cls, arm: str, is_shared: bool
) -> None:
    torch.manual_seed(23)
    m = cls(arm, **SMALL_KW)
    _randomize_model(m, seed=29)
    m.eval()

    x, alt = _make_pair(bsz=3, seq_len=12, t=9, first=7, vocab=m.vocab, seed=31)
    out = paired(m, x, alt, t=9, first=7)

    assert set(out.keys()) == EXPECTED_KEYS
    for k, v in out.items():
        assert isinstance(v, torch.Tensor), k
        assert v.dtype == torch.long and v.shape == (3,) and v.device == x.device
    # Hook must be cleaned up.
    assert len(m.lm_head._forward_hooks) == 0

    # On SharedOperator, revise ignores relative expert ratios so only_ratio matches original.
    if is_shared:
        assert torch.equal(out["only_ratio"], out["original"])

    # Future tokens at t + 1 and beyond must have zero effect on all 10 predictions.
    x_fut = x.clone()
    alt_fut = alt.clone()
    x_fut[:, 10:] = (x_fut[:, 10:] + 7) % m.vocab
    alt_fut[:, 10:] = (alt_fut[:, 10:] + 11) % m.vocab
    out_fut = paired(m, x_fut, alt_fut, t=9, first=7)
    for k in EXPECTED_KEYS:
        assert torch.equal(out[k], out_fut[k]), f"future token leaked into {k}"

    # Outer CPU BF16 autocast is preserved cleanly without error.
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = paired(m, x, alt, t=9, first=7)
    assert set(out_bf.keys()) == EXPECTED_KEYS
    assert len(m.lm_head._forward_hooks) == 0


class _MechanismDouble(OperatorMemory):
    """Handcrafted OperatorMemory test double with exact orthogonal control of each factor."""

    def __init__(
        self,
        *,
        first: int,
        alt_tok: int,
        z1: torch.Tensor,
        z2: torch.Tensor,
        u1: torch.Tensor,
        u2: torch.Tensor,
        r1: torch.Tensor,
        r2: torch.Tensor,
        gate1: torch.Tensor | None = None,
        gate2: torch.Tensor | None = None,
        addr1: torch.Tensor | None = None,
        addr2: torch.Tensor | None = None,
        sub: str = "gridpast1",
    ) -> None:
        super().__init__(
            f"operator_flat_local_unit_4_4_{sub}",
            vocab=16,
            dim=8,
            layers=1,
            heads=2,
            span=12,
            rank=8,
        )
        self.lm_head = nn.Identity()
        self._first = first
        self._alt_tok = alt_tok
        self._z1, self._z2 = z1, z2
        self._u1, self._u2 = u1, u2
        self._r1, self._r2 = r1, r2
        self._gate1, self._gate2 = gate1, gate2
        self._addr1, self._addr2 = addr1, addr2

    def traces(self, x: torch.Tensor, disable=()):
        is_alt = bool(torch.all(x[:, self._first] == self._alt_tok).item())
        z_in = self._z2 if is_alt else self._z1
        u_in = self._u2 if is_alt else self._u1
        r_in = self._r2 if is_alt else self._r1
        gate = self._gate2 if is_alt else self._gate1
        addr = self._addr2 if is_alt else self._addr1

        z = self.lm_head(z_in).float()
        lp_pub = z.log_softmax(dim=-1)
        lp_rev = self.revise(z, u_in, r_in).log_softmax(dim=-1)
        pub = (lp_pub, gate, addr)
        rev = (lp_rev, gate, addr)
        return pub, rev, {"u": u_in, "r": r_in}


def _const_seq(bsz: int, seq_len: int, first: int, orig_q: int = 1, alt_q: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.full((bsz, seq_len), 3, dtype=torch.long)
    x[:, first] = orig_q
    x[:, -1] = 10
    alt = x.clone()
    alt[:, first] = alt_q
    alt[:, -1] = 11
    return x, alt


def _unit_gates_and_addrs(bsz: int, seq_len: int, copy_prob: float, target_pos: int):
    gate = torch.zeros((bsz, seq_len, 2), dtype=torch.float32)
    gate[:, :, 0] = 1.0 - copy_prob
    gate[:, :, 1] = copy_prob
    addr = torch.zeros((bsz, 1, seq_len, seq_len), dtype=torch.float32)
    addr[:, 0, :, target_pos] = 1.0
    return gate, addr


def test_handcrafted_discriminative_doubles_verify_all_ten_interventions() -> None:
    bsz, seq_len, first, t = 2, 8, 4, 6
    x, alt = _const_seq(bsz, seq_len, first, orig_q=1, alt_q=2)
    gate_pub, addr_zero = _unit_gates_and_addrs(bsz, seq_len, copy_prob=0.0, target_pos=0)

    def _expect(out: dict[str, torch.Tensor], expected: dict[str, int]) -> None:
        for k, tok in expected.items():
            assert torch.equal(out[k], torch.full((bsz,), tok, dtype=torch.long)), (
                f"{k}: got {out[k].tolist()}, expected {tok}"
            )

    # A. Memory-only (u) mechanism: distinguishes original/alternative/only_memory/keep_memory/early/early_alt.
    z0 = torch.zeros((bsz, seq_len, 16))
    u1 = torch.zeros((bsz, seq_len, 4))
    u1[:, :first, 2] = 1.0
    u1[:, first:, 0] = 1.0
    u2 = torch.zeros((bsz, seq_len, 4))
    u2[:, :first, 2] = 1.0
    u2[:, first:, 1] = 1.0
    r_same = torch.zeros((bsz, seq_len, 5))
    r_same[:, :, 0] = 0.2
    r_same[:, :, 1] = 0.8

    m_mem = _MechanismDouble(
        first=first, alt_tok=2, z1=z0, z2=z0, u1=u1, u2=u2, r1=r_same, r2=r_same,
        gate1=gate_pub, gate2=gate_pub, addr1=addr_zero, addr2=addr_zero,
    )
    with torch.no_grad():
        m_mem.operator_a.copy_(torch.eye(4).unsqueeze(0).expand(4, 4, 4))
        m_mem.salient_u.zero_()
        m_mem.salient_u[10, 0] = 5.0
        m_mem.salient_u[11, 1] = 5.0
        m_mem.salient_u[12, 2] = 5.0
    m_mem.eval()
    _expect(
        paired(m_mem, x, alt, t=t, first=first),
        dict(
            original=10, alternative=11, only_memory=11, keep_memory=10,
            early=12, early_alt=12, only_ratio=10, only_carrier=10,
            only_strength=10, fixed_only=11,
        ),
    )

    # B. Ratio-only mechanism: same mass, different relative r[..., 1:].
    u_const = torch.zeros((bsz, seq_len, 4))
    u_const[:, :, 0] = 1.0
    r1 = torch.zeros((bsz, seq_len, 5))
    r1[:, :, 0] = 0.2
    r1[:, :, 1] = 0.8
    r2 = torch.zeros((bsz, seq_len, 5))
    r2[:, :, 0] = 0.2
    r2[:, :, 2] = 0.8

    m_ratio = _MechanismDouble(
        first=first, alt_tok=2, z1=z0, z2=z0, u1=u_const, u2=u_const, r1=r1, r2=r2,
        gate1=gate_pub, gate2=gate_pub, addr1=addr_zero, addr2=addr_zero,
    )
    with torch.no_grad():
        m_ratio.operator_a.zero_()
        m_ratio.operator_a[0] = torch.eye(4)
        m_ratio.operator_a[1, 0, 1] = 1.0
        m_ratio.salient_u.zero_()
        m_ratio.salient_u[10, 0] = 5.0
        m_ratio.salient_u[11, 1] = 5.0
    m_ratio.eval()
    _expect(
        paired(m_ratio, x, alt, t=t, first=first),
        dict(
            original=10, alternative=11, only_ratio=11, only_memory=10,
            only_carrier=10, only_strength=10, keep_memory=11, early=10,
            early_alt=11, fixed_only=11,
        ),
    )

    # C. Ratio + Strength simultaneous separation:
    #    base favors 10 (+3); weak mass (0.1) adds +1 -> stays 10; strong mass (0.9) adds +9 ->
    #    expert 0 flips to 12 (only_strength), expert 1 flips to 13 (alternative & fixed_only),
    #    while only_ratio keeps weak mass -> stays 10.
    z_base = torch.zeros((bsz, seq_len, 16))
    z_base[:, :, 10] = 3.0
    r_weak_e0 = torch.zeros((bsz, seq_len, 5))
    r_weak_e0[:, :, 0] = 0.9
    r_weak_e0[:, :, 1] = 0.1
    r_strong_e1 = torch.zeros((bsz, seq_len, 5))
    r_strong_e1[:, :, 0] = 0.1
    r_strong_e1[:, :, 2] = 0.9

    m_rs = _MechanismDouble(
        first=first, alt_tok=2, z1=z_base, z2=z_base, u1=u_const, u2=u_const,
        r1=r_weak_e0, r2=r_strong_e1, gate1=gate_pub, gate2=gate_pub,
        addr1=addr_zero, addr2=addr_zero,
    )
    with torch.no_grad():
        m_rs.operator_a.zero_()
        m_rs.operator_a[0] = torch.eye(4)
        m_rs.operator_a[1, 0, 1] = 1.0
        m_rs.salient_u.zero_()
        m_rs.salient_u[12, 0] = 5.0
        m_rs.salient_u[13, 1] = 5.0
    m_rs.eval()
    _expect(
        paired(m_rs, x, alt, t=t, first=first),
        dict(
            original=10, alternative=13, only_ratio=10, only_strength=12,
            only_memory=10, only_carrier=10, keep_memory=13, early=10,
            early_alt=13, fixed_only=13,
        ),
    )

    # D. Carrier-only (pointer copy on gridpast1) using original vs alt sequence tokens.
    x_ptr, alt_ptr = _const_seq(bsz, seq_len, first, orig_q=10, alt_q=11)
    gate_copy, addr_first = _unit_gates_and_addrs(bsz, seq_len, copy_prob=0.95, target_pos=first)
    u_zero = torch.zeros((bsz, seq_len, 4))
    m_car = _MechanismDouble(
        first=first, alt_tok=11, z1=z0, z2=z0, u1=u_zero, u2=u_zero, r1=r_same, r2=r_same,
        gate1=gate_copy, gate2=gate_copy, addr1=addr_first, addr2=addr_first,
    )
    m_car.eval()
    _expect(
        paired(m_car, x_ptr, alt_ptr, t=t, first=first),
        dict(
            original=10, alternative=11, only_carrier=11, keep_memory=11,
            early=10, early_alt=11, only_memory=10, only_ratio=10,
            only_strength=10, fixed_only=10,
        ),
    )

    # E. Zero-mass fallback in r1 keeps only_ratio / only_strength finite with no NaN.
    r_zero_mass = torch.zeros((bsz, seq_len, 5))
    r_zero_mass[:, :, 0] = 1.0
    m_zmass = _MechanismDouble(
        first=first, alt_tok=2, z1=z_base, z2=z_base, u1=u_const, u2=u_const,
        r1=r_zero_mass, r2=r_strong_e1, gate1=gate_pub, gate2=gate_pub,
        addr1=addr_zero, addr2=addr_zero,
    )
    m_zmass.eval()
    out_zm = paired(m_zmass, x, alt, t=t, first=first)
    assert set(out_zm.keys()) == EXPECTED_KEYS
    assert len(m_zmass.lm_head._forward_hooks) == 0


def test_paired_invalid_inputs_and_hook_cleanup() -> None:
    m = OperatorMemory("operator_gated_both_unit_4_8_gridpast1", **SMALL_KW)
    x, alt = _make_pair(bsz=2, seq_len=12, t=9, first=7, vocab=m.vocab)

    # Train mode rejected.
    with pytest.raises(RuntimeError):
        paired(m, x, alt, t=9, first=7)
    m.eval()

    # Non-OperatorMemory model rejected.
    with pytest.raises(TypeError):
        paired(Predictor("gridpast1", **SMALL_KW).eval(), x, alt, t=9, first=7)  # type: ignore[arg-type]

    # Invalid dtypes / shapes / bounds.
    with pytest.raises(ValueError):
        paired(m, x.float(), alt, t=9, first=7)
    with pytest.raises(ValueError):
        paired(m, x[0], alt[0], t=9, first=7)
    with pytest.raises(ValueError):
        paired(m, x, alt[:, :-1], t=9, first=7)
    with pytest.raises(ValueError):
        paired(m, x[:0], alt[:0], t=9, first=7)
    with pytest.raises(ValueError):
        paired(m, x, alt, t=9, first=0)
    with pytest.raises(ValueError):
        paired(m, x, alt, t=6, first=7)
    with pytest.raises(ValueError):
        paired(m, x, alt, t=12, first=7)
    with pytest.raises(ValueError):
        paired(m, x, alt, t=True, first=7)  # type: ignore[arg-type]

    # Prefix before first differs.
    alt_pre = alt.clone()
    alt_pre[0, 3] = (alt_pre[0, 3] + 1) % m.vocab
    with pytest.raises(ValueError):
        paired(m, x, alt_pre, t=9, first=7)

    # Position first not replaced in a row.
    alt_same_q = alt.clone()
    alt_same_q[1, 7] = x[1, 7]
    with pytest.raises(ValueError):
        paired(m, x, alt_same_q, t=9, first=7)

    # Position in (first, t] differs.
    alt_mid = alt.clone()
    alt_mid[0, 8] = (alt_mid[0, 8] + 1) % m.vocab
    with pytest.raises(ValueError):
        paired(m, x, alt_mid, t=9, first=7)

    # Non-causal divergence of u before first rejected and hooks cleaned up.
    bsz, seq_len, first, t = 2, 8, 4, 6
    x_c, alt_c = _const_seq(bsz, seq_len, first)
    z0 = torch.zeros((bsz, seq_len, 16))
    u1 = torch.zeros((bsz, seq_len, 4))
    u2 = torch.zeros((bsz, seq_len, 4))
    u2[:, first - 1, 0] = 1.0  # illegal pre-first divergence
    r = torch.zeros((bsz, seq_len, 5))
    r[:, :, 0] = 0.5
    r[:, :, 1] = 0.5
    gate_pub, addr_zero = _unit_gates_and_addrs(bsz, seq_len, 0.0, 0)
    m_bad = _MechanismDouble(
        first=first, alt_tok=2, z1=z0, z2=z0, u1=u1, u2=u2, r1=r, r2=r,
        gate1=gate_pub, gate2=gate_pub, addr1=addr_zero, addr2=addr_zero,
    ).eval()
    with pytest.raises(ValueError):
        paired(m_bad, x_c, alt_c, t=t, first=first)
    assert len(m_bad.lm_head._forward_hooks) == 0
    assert len(m.lm_head._forward_hooks) == 0
