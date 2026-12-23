import math

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

import e116_calibrate as cal


class _ToyLM(nn.Module):
    def __init__(self, vocab=16, dim=8, hidden=12, seed=1160):
        super().__init__()
        g = torch.Generator(device='cpu').manual_seed(seed)
        self.tok_emb = nn.Embedding(vocab, dim)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.w1 = nn.Parameter(torch.randn((2, dim, hidden), generator=g) / math.sqrt(dim))
        self.w2 = nn.Parameter(torch.randn((2, hidden, dim), generator=g) / math.sqrt(hidden))
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        with torch.no_grad():
            self.tok_emb.weight.copy_(torch.randn((vocab, dim), generator=g) * 0.25)
            self.v_proj.weight.copy_(torch.randn((dim, dim), generator=g) / math.sqrt(dim))
            self.o_proj.weight.copy_(torch.randn((dim, dim), generator=g) / math.sqrt(dim))
            self.lm_head.weight.copy_(torch.randn((vocab, dim), generator=g) / math.sqrt(dim))

    def forward(self, x, last=False):
        h = self.tok_emb(x)
        h = h + self.o_proj(self.v_proj(h))
        b, t, d = h.shape
        x_exp = h.reshape(b * t, d).unsqueeze(0).expand(2, b * t, d)
        ffn = torch.bmm(F.gelu(torch.bmm(x_exp, self.w1)), self.w2).mean(dim=0).reshape(b, t, d)
        h = h + ffn
        logits = self.lm_head(h[:, -1, :] if last else h)
        return dict(logits=logits)


def _vo_ffn_names():
    return ('v_proj.weight', 'o_proj.weight', 'w1', 'w2')


def test_tail_u_distinct_from_e99_four_class_nll_and_within_invariant():
    groups = np.array([0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3], dtype=np.int64)
    tail = torch.as_tensor(groups >= 2, dtype=torch.bool)
    seq = torch.tensor([[0, 4, 5, 1, 4, 5, 2, 6, 3, 4]], dtype=torch.long)
    x, y = seq[:, :-1], seq[:, 1:]

    g = torch.Generator(device='cpu').manual_seed(17)
    logits = torch.randn((1, x.shape[1], len(groups)), generator=g, dtype=torch.float64)

    _, _, gap, u_pos = cal.tail_logmass_gap(logits, tail)
    probs = torch.softmax(logits, dim=-1)
    expected_u = -torch.log(probs[..., tail].sum(dim=-1))
    assert torch.allclose(u_pos, expected_u, atol=1e-13, rtol=1e-13)

    bias = 1.35
    biased = logits + bias * tail.double()
    _, _, _, u_pos_biased = cal.tail_logmass_gap(biased, tail)
    assert abs(float(u_pos_biased.mean().item()) - cal.u_at_bias(gap, bias)) < 1e-13

    m_base, cat_base = cal.e99.decompose(logits.float(), x, y, tail)
    m_bias, cat_bias = cal.e99.decompose(biased.float(), x, y, tail)
    assert torch.equal(cat_base, cat_bias)
    assert set(cat_base.flatten().tolist()) == {0, 1, 2, 3}

    # Within-class NLL is strictly invariant to adding a constant bias across all tail tokens.
    assert torch.allclose(m_bias[..., 2], m_base[..., 2], atol=1e-5, rtol=1e-5)

    # 4-way class_nll (A/B/C/common) is NOT binary tail NLL: at t=0 no tail token has
    # appeared yet so A == tail, whereas for t>=3 tail is split across A/B/C and class_nll
    # strictly exceeds binary -log P(tail). Under a uniform +b on all tail logits, the
    # shared denominator and exp(b) numerator factor make class_shift equal binary_shift.
    tail_targets = cat_base < 3
    assert torch.allclose(m_base[0, 0, 1].double(), u_pos[0, 0], atol=1e-5, rtol=1e-5)
    split_tail = tail_targets & (torch.arange(x.shape[1])[None, :] >= 3)
    assert set(cat_base[split_tail].tolist()) == {0, 1, 2}
    assert (m_base[..., 1][split_tail].double() > u_pos[split_tail] + 1e-3).all()
    class_shift = (m_bias[..., 1] - m_base[..., 1])[split_tail].double()
    binary_shift = (u_pos_biased - u_pos)[split_tail]
    assert (class_shift.abs() > 1e-3).all()
    assert torch.allclose(class_shift, binary_shift, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    'gap_vals,target_u',
    [
        ([-2.0, 0.5, 3.0, 5.5], 0.4),
        ([-2.0, 0.5, 3.0, 5.5], 4.5),
        ([-40.0, 0.0, 40.0], 1e-5),
        ([-10.0, -5.0, 1.0], 25.0),
    ],
)
def test_solve_tail_bias_stable_and_exact(gap_vals, target_u):
    gap = torch.tensor(gap_vals, dtype=torch.float64)
    b, info = cal.solve_tail_bias(gap, target_u)
    assert math.isfinite(b)
    assert abs(cal.u_at_bias(gap, b) - target_u) < 1e-12
    assert abs(info['residual']) < 1e-12
    assert cal.u_at_bias(gap, b - 1e-4) > target_u > cal.u_at_bias(gap, b + 1e-4)

    u0 = cal.u_at_bias(gap, 0.0)
    b0, info0 = cal.solve_tail_bias(gap, u0)
    assert b0 == 0.0 and info0['residual'] == 0.0 and info0['iterations'] == 0


def test_project_and_random_orthogonality_equal_dose_angle_and_zero_change():
    names = ('v', 'o', 'w1', 'w2')
    shapes = dict(v=(8, 8), o=(8, 8), w1=(2, 8, 12), w2=(2, 12, 8))
    g_rng = torch.Generator(device='cpu').manual_seed(202)
    delta = {name: torch.randn(shape, generator=g_rng, dtype=torch.float64) for name, shape in shapes.items()}
    grad = {name: torch.randn(shape, generator=g_rng, dtype=torch.float64) for name, shape in shapes.items()}

    p, r, m = cal.project_and_random(delta, grad, names, seed=cal.RANDOM_SEED)

    assert abs(m['g_dot_p_raw']) < 1e-12
    assert abs(m['g_dot_p']) < 1e-12
    assert abs(m['p_norm'] - m['d_norm']) < 1e-12
    assert abs(m['r_norm'] - m['d_norm']) < 1e-12
    assert abs(m['removed_energy'] - (m['d_squared_norm'] - m['p_raw_squared_norm'])) < 1e-12
    assert abs(m['removed_energy'] - (m['g_dot_d'] ** 2) / m['g_squared_norm']) < 1e-12
    assert 0.0 <= m['phi'] <= math.pi
    assert abs(m['v_dot_d']) < 1e-12
    assert abs(m['d_dot_r'] - m['d_dot_p']) < 1e-12
    assert abs(m['r_cos_d'] - m['cos_phi']) < 1e-12
    assert abs(m['g_dot_r']) > 1e-4

    # Deterministic for fixed seed 116 and distinct for another seed.
    p2, r2, _ = cal.project_and_random(delta, grad, names, seed=cal.RANDOM_SEED)
    _, r_other, _ = cal.project_and_random(delta, grad, names, seed=cal.RANDOM_SEED + 1)
    for name in names:
        assert torch.equal(p[name], p2[name])
        assert torch.equal(r[name], r2[name])
    assert any(not torch.equal(r[name], r_other[name]) for name in names)

    # Zero-change cases: D == 0, G == 0, and <G, D> == 0 all yield R == D.
    zeros = {name: torch.zeros_like(delta[name]) for name in names}
    p_z, r_z, m_z = cal.project_and_random(zeros, grad, names)
    assert m_z['phi'] == 0.0 and all(torch.equal(p_z[n], zeros[n]) and torch.equal(r_z[n], zeros[n]) for n in names)

    p_g0, r_g0, m_g0 = cal.project_and_random(delta, zeros, names)
    assert m_g0['phi'] == 0.0 and all(torch.equal(p_g0[n], delta[n]) and torch.equal(r_g0[n], delta[n]) for n in names)

    # Exact orthogonal G (<G, D> == 0 bitwise) and projected orthogonal G both yield P == D, R == D.
    d_split = {name: torch.zeros_like(delta[name]) for name in names}
    g_split = {name: torch.zeros_like(grad[name]) for name in names}
    d_split['v'] = delta['v'].clone()
    g_split['o'] = grad['o'].clone()
    p_ex, r_ex, m_ex = cal.project_and_random(d_split, g_split, names)
    assert m_ex['phi'] == 0.0 and m_ex['g_dot_d'] == 0.0
    for name in names:
        assert torch.equal(p_ex[name], d_split[name])
        assert torch.equal(r_ex[name], d_split[name])

    coeff = cal._dot(grad, delta, names) / cal._dot(delta, delta, names)
    g_orth = {name: grad[name] - coeff * delta[name] for name in names}
    p_o, r_o, m_o = cal.project_and_random(delta, g_orth, names)
    assert abs(m_o['phi']) < 1e-7
    for name in names:
        assert torch.allclose(p_o[name], delta[name], atol=1e-12, rtol=1e-12)
        assert torch.allclose(r_o[name], delta[name], atol=1e-12, rtol=1e-12)


def test_tail_objective_grad_eval_mode_and_no_grad_side_effects():
    model = _ToyLM(vocab=16, dim=8, hidden=12, seed=303)
    tail = torch.tensor([False] * 6 + [True] * 10, dtype=torch.bool)
    names = _vo_ffn_names()
    g_rng = torch.Generator(device='cpu').manual_seed(304)
    tokens = torch.randint(0, 16, (8, 10), generator=g_rng, dtype=torch.int64).numpy().astype(np.uint16)

    sentinel = torch.full_like(model.tok_emb.weight, 7.0)
    model.tok_emb.weight.grad = sentinel.clone()
    model.train(True)

    grad_full, sum_full, gap_full = cal.tail_objective_grad(model, tokens, tail, names, batch=8)
    assert model.training is True
    assert torch.equal(model.tok_emb.weight.grad, sentinel)
    for name, param in model.named_parameters():
        if name != 'tok_emb.weight':
            assert param.grad is None

    # Chunked accumulation must match single-batch gradient and summary.
    model.eval()
    grad_chunked, sum_chunked, gap_chunked = cal.tail_objective_grad(model, tokens, tail, names, batch=3)
    assert model.training is False
    assert torch.allclose(gap_full, gap_chunked, atol=1e-12, rtol=1e-12)
    assert abs(sum_full['u'] - sum_chunked['u']) < 1e-12
    for name in names:
        assert torch.allclose(grad_full[name], grad_chunked[name], atol=1e-6, rtol=1e-6)

    # End-to-end bias roundtrip on W + D matches U(W) on calibration slice.
    w = {name: val.detach().clone() for name, val in model.state_dict().items()}
    delta = {name: torch.randn(w[name].shape, generator=g_rng, dtype=torch.float64) * 0.15 for name in names}
    w_direct = cal.apply_delta(w, delta)
    model.load_state_dict(w_direct, strict=True)
    _, gap_d = cal.measure_tail_u(model, tokens, tail, batch=8)
    b, _ = cal.solve_tail_bias(gap_d, sum_full['u'])
    with cal.tail_logit_bias(model, tail, b):
        sum_corr, _ = cal.measure_tail_u(model, tokens, tail, batch=8)
    assert abs(sum_corr['u'] - sum_full['u']) < 1e-6


def test_tail_logit_bias_hook_fp32_under_bf16_and_restores_on_exception():
    model = _ToyLM(vocab=16, dim=8, hidden=12, seed=404).eval()
    tail = torch.tensor([False] * 5 + [True] * 11, dtype=torch.bool)
    x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)
    state_before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        raw_bf16 = model(x)['logits']
    assert raw_bf16.dtype == torch.bfloat16

    bias = -0.875
    with cal.tail_logit_bias(model, tail, bias):
        assert len(model.lm_head._forward_hooks) == 1
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            biased_logits = model(x)['logits']
    assert len(model.lm_head._forward_hooks) == 0
    assert biased_logits.dtype == torch.float32
    expected = raw_bf16.float() + tail.to(dtype=torch.float32) * bias
    assert torch.equal(biased_logits, expected)

    # Exception inside scope still removes the hook and leaves weights untouched.
    with pytest.raises(RuntimeError, match='boom'):
        with cal.tail_logit_bias(model, tail, bias):
            assert len(model.lm_head._forward_hooks) == 1
            raise RuntimeError('boom')
    assert len(model.lm_head._forward_hooks) == 0
    for k, v in model.state_dict().items():
        assert torch.equal(v, state_before[k])
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        assert torch.equal(model(x)['logits'], raw_bf16)


def test_unlabeled_slices_preserve_order_and_ignore_targets_and_dev():
    total_rows, span = 33000, 256
    rows = np.empty((total_rows, span + 1), dtype=np.uint16)
    base = np.arange(span + 1, dtype=np.uint32)[None, :]
    row_ids = np.arange(total_rows, dtype=np.uint32)[:, None]
    rows[:] = ((row_ids * 7 + base) % 8192).astype(np.uint16)

    cal_rows, val_rows = cal.unlabeled_slices(rows)
    assert cal_rows.shape == (32, 256) and cal_rows.size == 8192
    assert val_rows.shape == (64, 256) and val_rows.size == 16384
    np.testing.assert_array_equal(cal_rows, rows[0:32, :256])
    np.testing.assert_array_equal(val_rows, rows[32768:32832, :256])

    # Mutating target column (col 256) and all rows outside calibration/validation slices
    # must not affect unlabeled calibration/validation inputs or fitted G, P, R, b.
    mutated = rows.copy()
    mutated[:, 256] ^= 1
    mutated[32:32768, :] = 0
    mutated[32832:, :] = 0
    cal_mut, val_mut = cal.unlabeled_slices(mutated)
    np.testing.assert_array_equal(cal_mut, cal_rows)
    np.testing.assert_array_equal(val_mut, val_rows)

    # Verify unlabeled fitting uses only cal_rows (no dev/labels) on a small prefix.
    model = _ToyLM(vocab=16, dim=8, hidden=12, seed=505).eval()
    tail = torch.tensor([False] * 6 + [True] * 10, dtype=torch.bool)
    names = _vo_ffn_names()
    small_a = (rows[:4, :17] % 16).astype(np.uint16)
    small_b = small_a.copy()
    small_b[:, 16] = (small_b[:, 16] + 3) % 16  # flip target column only
    cal_a, _ = cal.unlabeled_slices(small_a, span=16, cal_slice=(0, 2), val_slice=(2, 4))
    cal_b, _ = cal.unlabeled_slices(small_b, span=16, cal_slice=(0, 2), val_slice=(2, 4))
    g_a, u_a, _ = cal.tail_objective_grad(model, cal_a, tail, names, batch=2)
    g_b, u_b, _ = cal.tail_objective_grad(model, cal_b, tail, names, batch=2)
    assert u_a == u_b
    for name in names:
        assert torch.equal(g_a[name], g_b[name])

    with pytest.raises(AssertionError):
        cal.unlabeled_slices(rows, cal_slice=(0, 64), val_slice=(32, 96))
    with pytest.raises(AssertionError):
        cal.unlabeled_slices(rows[:, :256])
