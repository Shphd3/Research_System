import math

import pytest
import torch
from torch import nn

import e102_train as e102
import e119_train as e119


class _ToyPerLayer(nn.Module):
    def __init__(self, vocab=12, dim=8, seed=1190):
        super().__init__()
        self.depth = 1
        self.experts = 2
        g = torch.Generator(device='cpu').manual_seed(seed)
        self.tok_emb = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        with torch.no_grad():
            self.tok_emb.weight.copy_(torch.randn((vocab, dim), generator=g) * 0.3)
            self.proj.weight.copy_(torch.randn((dim, dim), generator=g) / math.sqrt(dim))
            self.lm_head.weight.copy_(torch.randn((vocab, dim), generator=g) / math.sqrt(dim))

    def forward(self, x, last=False):
        h = self.tok_emb(x)
        h = h + torch.tanh(self.proj(h))
        normed = self.final_norm(h[:, -1, :] if last else h)
        logits = self.lm_head(normed)
        aux = (h * h).mean() * 0.01
        loads = torch.tensor([[0.5, 0.5]], dtype=h.dtype, device=h.device)
        return dict(logits=logits, aux=aux, loads=loads)

    def update_balance(self, loads):
        return None


def _make_system(at=512, seed=1190, lr_val=0.002, decay=0.1):
    model = _ToyPerLayer(seed=seed).train()
    groups = [
        dict(
            params=list(model.parameters()),
            scale=1.0,
            lr=torch.tensor(lr_val, dtype=torch.float32),
            weight_decay=decay,
        )
    ]
    opt = torch.optim.AdamW(groups, lr=lr_val, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    # Initialize optimizer state to simulate post-pulse step = at + 1 with non-zero varied moments.
    g = torch.Generator(device='cpu').manual_seed(seed + 1)
    for param in model.parameters():
        opt.state[param] = dict(
            step=torch.tensor(float(at + 1), dtype=torch.float32),
            exp_avg=torch.randn(param.shape, generator=g, dtype=torch.float32) * 0.01,
            exp_avg_sq=torch.rand(param.shape, generator=g, dtype=torch.float32).clamp_min(1e-4) * 1e-4,
        )
    cfg = dict(bf16=False, lb=0.01, decay=decay)
    return model, opt, cfg


def _batches(steps=6, batch=4, span=6, vocab=12, seed=1199):
    g = torch.Generator(device='cpu').manual_seed(seed)
    xs = [torch.randint(0, vocab, (batch, span), generator=g, dtype=torch.long) for _ in range(steps)]
    ys = [torch.randint(0, vocab, (batch, span), generator=g, dtype=torch.long) for _ in range(steps)]
    return list(zip(xs, ys, strict=True))


def _run_steps(mode, *, at=512, gain=1.0, along=1.0, start=0, steps=6, lr_val=0.002, decay=0.1, direction=None):
    model, opt, cfg = _make_system(at=at, lr_val=lr_val, decay=decay)
    data = _batches(steps=steps)
    if direction == 'mean':
        v, _ = e119.compute_mean_direction(model, data[0][0])
    elif direction == 'random':
        v, _ = e119.make_random_direction(model.lm_head.weight.shape[1], seed=e119.RANDOM_SEED)
    else:
        v = direction
    step_fn, read_stats = e119.make_iteration(
        model,
        opt,
        at=at,
        mode=mode,
        gain=gain,
        along=along,
        start=start,
        direction=v,
        base_iteration=e102.shared_iteration,
    )
    lr = torch.tensor(lr_val, dtype=torch.float32)
    outs = [step_fn(cfg, model, opt, x, y, lr) for x, y in data]
    expected_active = max(0, steps - start)
    stats = read_stats(expected_active)
    return model, opt, outs, stats, v


def test_native_passthrough_and_unit_identity_modes():
    m_nat, opt_nat, out_nat, stats_nat, _ = _run_steps('native', start=0, steps=5)
    assert stats_nat['native_passthrough'] is True

    # Confirm native returns shared_iteration directly with zero wrapper.
    model0, opt0, _ = _make_system()
    fn, _ = e119.make_iteration(model0, opt0, at=512, mode='native', base_iteration=e102.shared_iteration)
    assert fn is e102.shared_iteration

    for mode, kwargs in (
        ('scale', dict(gain=1.0, along=1.0)),
        ('mean', dict(gain=1.0, along=1.0, direction='mean')),
        ('eps', dict(gain=1e-8, along=1.0)),
    ):
        m, opt, outs, stats, _ = _run_steps(mode, start=0, steps=5, **kwargs)
        assert stats['active_steps'] == 5 and stats['diff_squared_norm'] == 0.0 and not stats['nonfinite']
        for a, b in zip(outs, out_nat, strict=True):
            assert torch.equal(a, b)
        for (k1, p1), (k2, p2) in zip(m.named_parameters(), m_nat.named_parameters(), strict=True):
            assert k1 == k2 and torch.equal(p1, p2)
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                assert torch.equal(opt.state[p1][key], opt_nat.state[p2][key])


def test_gate_threshold_blocks_first_start_steps_and_activates_at_at_plus_2_plus_start():
    at, start, steps = 512, 3, 6
    m_nat, opt_nat, cfg_nat = _make_system(at=at)
    m_int, opt_int, cfg_int = _make_system(at=at)
    step_fn, read_stats = e119.make_iteration(
        m_int, opt_int, at=at, mode='scale', gain=0.25, start=start, base_iteration=e102.shared_iteration
    )
    lr = torch.tensor(0.002, dtype=torch.float32)
    for idx, (x, y) in enumerate(_batches(steps=steps), 1):
        e102.shared_iteration(cfg_nat, m_nat, opt_nat, x, y, lr)
        step_fn(cfg_int, m_int, opt_int, x, y, lr)
        live_step = int(opt_int.state[m_int.lm_head.weight]['step'].item())
        assert live_step == at + 1 + idx
        if idx <= start:
            assert torch.equal(m_int.lm_head.weight, m_nat.lm_head.weight)
        else:
            assert live_step >= at + 2 + start
            assert not torch.equal(m_int.lm_head.weight, m_nat.lm_head.weight)
    stats = read_stats(steps - start)
    assert stats['active_steps'] == 3 and stats['diff_squared_norm'] > 0.0
    with pytest.raises(AssertionError):
        read_stats(steps)


def test_weight_decay_preserved_and_optimizer_state_and_other_params_untouched():
    at, lr_val, decay = 512, 0.002, 0.1
    m0, _, _ = _make_system(at=at, lr_val=lr_val, decay=decay)
    old_w = m0.lm_head.weight.detach().clone()

    m_nat, opt_nat, _, _, _ = _run_steps('native', at=at, start=0, steps=1, lr_val=lr_val, decay=decay)
    m_zero, opt_zero, _, stats_zero, _ = _run_steps(
        'scale', at=at, gain=0.0, start=0, steps=1, lr_val=lr_val, decay=decay
    )
    m_half, opt_half, _, stats_half, _ = _run_steps(
        'scale', at=at, gain=0.5, start=0, steps=1, lr_val=lr_val, decay=decay
    )

    # Non-lm_head parameters and ALL optimizer moments remain bitwise identical to native.
    for (name, p_nat), (_, p_zero), (_, p_half) in zip(
        m_nat.named_parameters(), m_zero.named_parameters(), m_half.named_parameters(), strict=True
    ):
        for key in ('step', 'exp_avg', 'exp_avg_sq'):
            assert torch.equal(opt_zero.state[p_zero][key], opt_nat.state[p_nat][key])
            assert torch.equal(opt_half.state[p_half][key], opt_nat.state[p_nat][key])
        if name != 'lm_head.weight':
            assert torch.equal(p_zero, p_nat)
            assert torch.equal(p_half, p_nat)

    # Decoupled weight decay is NEVER scaled: gain=0 leaves exact decayed old_w.
    decayed = old_w * (1.0 - lr_val * decay)
    assert torch.allclose(m_zero.lm_head.weight, decayed, atol=1e-6, rtol=1e-6)
    u_nat = m_nat.lm_head.weight - decayed
    assert torch.allclose(m_half.lm_head.weight - decayed, 0.5 * u_nat, atol=1e-6, rtol=1e-6)
    assert stats_zero['u_new_squared_norm'] == 0.0
    assert abs(stats_half['dose_ratio'] - 0.5) < 1e-6


def test_mean_and_random_decomposition_parallel_and_orthogonal_controls():
    m_nat, _, _, _, _ = _run_steps('native', start=0, steps=1)
    m0, _, _ = _make_system()
    decayed = m0.lm_head.weight.detach() * (1.0 - 0.002 * 0.1)
    u_nat = m_nat.lm_head.weight.detach() - decayed

    # along=1.0, gain=0.5 keeps parallel component intact and halves perpendicular component.
    m_perp, _, _, stats_perp, v = _run_steps('mean', gain=0.5, along=1.0, start=0, steps=1, direction='mean')
    u_perp_mod = m_perp.lm_head.weight.detach() - decayed
    u_par = (u_nat @ v).unsqueeze(1) * v.unsqueeze(0)
    u_orth = u_nat - u_par
    assert torch.allclose(u_perp_mod, u_par + 0.5 * u_orth, atol=1e-6, rtol=1e-6)
    assert abs(stats_perp['u_new_squared_norm'] - float((u_par + 0.5 * u_orth).double().square().sum())) < 1e-10

    # along=0.5, gain=1.0 halves parallel component and keeps perpendicular component intact.
    m_par, _, _, _, v2 = _run_steps('mean', gain=1.0, along=0.5, start=0, steps=1, direction='mean')
    assert torch.equal(v, v2)
    u_par_mod = m_par.lm_head.weight.detach() - decayed
    assert torch.allclose(u_par_mod, 0.5 * u_par + u_orth, atol=1e-6, rtol=1e-6)

    # random direction uses same algebra with isolated seed 119.
    m_rand, _, _, _, vr = _run_steps('random', gain=0.5, along=1.0, start=0, steps=1, direction='random')
    u_rand = m_rand.lm_head.weight.detach() - decayed
    r_par = (u_nat @ vr).unsqueeze(1) * vr.unsqueeze(0)
    assert torch.allclose(u_rand, r_par + 0.5 * (u_nat - r_par), atol=1e-6, rtol=1e-6)


def test_eps_and_coupled_match_analytical_adamw_shift_without_mutating_state():
    at, lr_val, decay = 512, 0.002, 0.1
    m0, _, _ = _make_system(at=at, lr_val=lr_val, decay=decay)
    decayed = m0.lm_head.weight.detach().double() * (1.0 - lr_val * decay)

    m_nat, opt_nat, _, _, _ = _run_steps('native', at=at, start=0, steps=1, lr_val=lr_val, decay=decay)
    state_nat = opt_nat.state[m_nat.lm_head.weight]
    step = float(state_nat['step'].item())
    mhat = state_nat['exp_avg'].double() / (1.0 - 0.9 ** step)
    vhat = state_nat['exp_avg_sq'].double() / (1.0 - 0.95 ** step)

    new_eps = 1e-3
    m_eps, opt_eps, _, stats_eps, _ = _run_steps(
        'eps', at=at, gain=new_eps, start=0, steps=1, lr_val=lr_val, decay=decay
    )
    expected_u_eps = -lr_val * mhat / (torch.sqrt(vhat) + new_eps)
    assert torch.allclose(m_eps.lm_head.weight.double() - decayed, expected_u_eps, atol=1e-6, rtol=1e-5)
    assert stats_eps['active_steps'] == 1 and not stats_eps['nonfinite']
    for key in ('step', 'exp_avg', 'exp_avg_sq'):
        assert torch.equal(opt_eps.state[m_eps.lm_head.weight][key], state_nat[key])

    gain_c = 0.7
    m_cpl, opt_cpl, _, stats_cpl, _ = _run_steps(
        'coupled', at=at, gain=gain_c, start=0, steps=1, lr_val=lr_val, decay=decay
    )
    row_mean_vhat = vhat.mean(dim=0, keepdim=True)
    expected_u_cpl = -lr_val * mhat * (gain_c / (torch.sqrt(row_mean_vhat) + 1e-8))
    assert torch.allclose(m_cpl.lm_head.weight.double() - decayed, expected_u_cpl, atol=1e-6, rtol=1e-5)
    assert stats_cpl['active_steps'] == 1 and not stats_cpl['nonfinite']
    for key in ('step', 'exp_avg', 'exp_avg_sq'):
        assert torch.equal(opt_cpl.state[m_cpl.lm_head.weight][key], state_nat[key])


def test_mean_and_random_direction_isolation_and_rng_safety():
    model, _, _ = _make_system()
    model.train(True)
    x = _batches(steps=1, batch=4, span=6)[0][0]
    v, meta = e119.compute_mean_direction(model, x)
    assert model.training is True and not model.final_norm._forward_hooks
    assert abs(float(v.norm().item()) - 1.0) < 1e-6 and meta['positions'] == x.numel()

    with torch.no_grad():
        h = model.tok_emb(x)
        h = h + torch.tanh(model.proj(h))
        ref_mean = model.final_norm(h).float().mean(dim=(0, 1))
        ref_v = ref_mean / ref_mean.norm()
    assert torch.allclose(v, ref_v, atol=1e-6, rtol=1e-6)

    rng_before = torch.get_rng_state()
    r1, meta1 = e119.make_random_direction(8, seed=119)
    r2, _ = e119.make_random_direction(8, seed=119)
    r3, _ = e119.make_random_direction(8, seed=120)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert torch.equal(r1, r2) and not torch.equal(r1, r3)
    assert abs(float(r1.norm().item()) - 1.0) < 1e-6 and meta1['seed'] == 119


def test_run_patches_restore_after_failure_and_cli_defaults(monkeypatch):
    args = e119.parse_args(['demo_tag', '--mode', 'mean'])
    assert (args.tag, args.at, args.mode, args.gain, args.along, args.start, args.pilot) == (
        'demo_tag', 2048, 'mean', 1.0, 1.0, 32, False
    )

    original = (
        e119.base.ARMS,
        e119.base.prepare.open_prepared,
        e119.pulse._evaluation_inputs,
        e119.pulse.VARIANTS,
        e119.base.snapshot_code,
        e119.base.continue_arm,
        e119.base.review.common.iteration_for,
        e119.u.seal,
    )

    def stop(tag, pair_tag, at, pilot):
        assert (tag, pair_tag, at, pilot) == ('out', 'e115', 2048, True)
        assert e119.base.ARMS == ('X', 'Y', 'skip')
        assert e119.base.prepare.open_prepared is e119.e115.open_prepared
        assert e119.pulse._evaluation_inputs is e119.e115.evaluation_inputs
        assert e119.pulse.VARIANTS == e119.e115.VARIANTS
        assert e119.base.snapshot_code is e119.snapshot_code
        assert e119.base.continue_arm is not original[5]
        assert e119.u.seal is not original[7]
        raise RuntimeError('stop')

    monkeypatch.setattr(e119.base, 'run', stop)
    with pytest.raises(RuntimeError, match='stop'):
        e119.run('out', at=2048, mode='mean', gain=0.5, along=1.0, start=32, pilot=True)

    restored = (
        e119.base.ARMS,
        e119.base.prepare.open_prepared,
        e119.pulse._evaluation_inputs,
        e119.pulse.VARIANTS,
        e119.base.snapshot_code,
        e119.base.continue_arm,
        e119.base.review.common.iteration_for,
        e119.u.seal,
    )
    assert restored == original

    with pytest.raises(AssertionError):
        e119.run('out', at=2048, mode='eps', gain=0.0, start=32, pilot=True)
