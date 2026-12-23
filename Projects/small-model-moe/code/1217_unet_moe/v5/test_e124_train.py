import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import e70_train as e70
import e124_train as e124
import engine
from test_e70_train import template


class _TinyProjectionLM(nn.Module):
    def __init__(self, vocab=12, dim=16, seed=1240):
        super().__init__()
        g = torch.Generator(device='cpu').manual_seed(seed)
        self.tok_emb = nn.Embedding(vocab, dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        with torch.no_grad():
            self.tok_emb.weight.copy_(torch.randn((vocab, dim), generator=g) * 0.3)
            self.lm_head.weight.copy_(torch.randn((vocab, dim), generator=g) / math.sqrt(dim))

    def forward(self, x):
        h = self.tok_emb(x)
        logits = self.lm_head(h)
        aux = (h * h).mean() * 0.01
        loads = torch.tensor([[0.5, 0.5]], dtype=h.dtype, device=h.device)
        return dict(logits=logits, aux=aux, loads=loads)

    def update_balance(self, loads):
        return None


def _cpu_iteration(cfg, model, opt, x, y, lr, guard=None):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group['lr'].copy_(lr * group['scale'])
    out = model(x)
    loss = F.cross_entropy(out['logits'].flatten(0, -2), y.reshape(-1), ignore_index=-100)
    total = loss + cfg['lb'] * out['aux']
    total.backward()
    grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    opt.step()
    model.update_balance(out['loads'])
    return torch.stack((loss.detach(), out['aux'].detach(), grad.detach(), total.detach()))


def _make_system(vocab=12, dim=16, seed=1240, lr_val=0.002, decay=0.1):
    model = _TinyProjectionLM(vocab=vocab, dim=dim, seed=seed).train()
    groups = [
        dict(
            params=list(model.parameters()),
            scale=1.0,
            lr=torch.tensor(lr_val, dtype=torch.float32),
            weight_decay=decay,
        )
    ]
    # Fresh AdamW with empty state to test lazy first-step initialization.
    opt = torch.optim.AdamW(groups, lr=lr_val, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    cfg = dict(bf16=False, lb=0.01, decay=decay)
    return model, opt, cfg


def _batches(steps=5, batch=2, span=4, seen_tokens=(0, 1, 2, 3), vocab=12, seed=1241):
    g = torch.Generator(device='cpu').manual_seed(seed)
    xs = [torch.randint(0, vocab, (batch, span), generator=g, dtype=torch.long) for _ in range(steps)]
    pool = torch.tensor(seen_tokens, dtype=torch.long)
    n_tok = batch * span
    assert n_tok >= len(pool)
    ys = []
    for _ in range(steps):
        extra = pool[torch.randint(0, len(pool), (n_tok - len(pool),), generator=g)]
        flat = torch.cat((pool, extra))
        perm = torch.randperm(n_tok, generator=g)
        ys.append(flat[perm].reshape(batch, span))
    return list(zip(xs, ys, strict=True))


def test_synthetic_2d_modes_direction_dose_shuffle_eps_and_zero_row():
    g = torch.Generator(device='cpu').manual_seed(77)
    V, D = 8, 128
    u = torch.randn((V, D), generator=g, dtype=torch.float32) * 1e-3
    u[5] = 0.0  # all-zero absent row
    old_v = torch.rand((V, D), generator=g, dtype=torch.float32).pow(3) * 1e-4
    post_v = torch.rand((V, D), generator=g, dtype=torch.float32).clamp_min(1e-6) * 1e-4
    seen = torch.tensor([True, True, False, False, False, False, True, False])
    absent = ~seen
    step = torch.tensor(10.0, dtype=torch.float32)

    # scale
    u_sc, m_sc = e124.compute_modified_step(mode='scale', u_step=u, gain=0.4)
    assert m_sc is None and torch.allclose(u_sc, 0.4 * u, atol=1e-8)

    # eps
    u_eps, m_eps = e124.compute_modified_step(mode='eps', u_step=u, gain=1e-3, post_v=post_v, step=step)
    sv = torch.sqrt(post_v / (1.0 - 0.95 ** 10.0))
    assert m_eps is None and torch.allclose(u_eps, u * (sv + 1e-8) / (sv + 1e-3), atol=1e-7)
    u_eps_id, _ = e124.compute_modified_step(mode='eps', u_step=u, gain=1e-8, post_v=post_v, step=step)
    assert torch.equal(u_eps_id, u)

    # absent
    u_ab, m_ab = e124.compute_modified_step(mode='absent', u_step=u, gain=0.25, seen=seen)
    assert torch.equal(m_ab.squeeze(1), absent)
    assert torch.allclose(u_ab, 0.25 * u, atol=1e-8)

    # coord & allcoord
    gain = 0.8
    row_mean = old_v.mean(dim=-1, keepdim=True)
    r = torch.sqrt(((row_mean + 1e-16) / (old_v + 1e-16)).clamp_max(1.0))
    b = 1.0 - gain * (1.0 - r)
    u_coord, m_coord = e124.compute_modified_step(mode='coord', u_step=u, gain=gain, old_v=old_v, seen=seen)
    u_all, m_all = e124.compute_modified_step(mode='allcoord', u_step=u, gain=gain, old_v=old_v, seen=seen)
    assert torch.equal(m_coord.squeeze(1), absent) and m_all is None
    assert torch.allclose(u_coord, b * u, atol=1e-8) and torch.equal(u_all, u_coord)

    # dose: preserves u direction per row, matches coord row norm, zero row stays zero
    u_dose, m_dose = e124.compute_modified_step(mode='dose', u_step=u, gain=gain, old_v=old_v, seen=seen)
    assert torch.equal(m_dose.squeeze(1), absent)
    assert torch.equal(u_dose[5], torch.zeros(D))
    for i in (2, 3, 4, 7):
        assert torch.allclose(u_dose[i].norm(), u_coord[i].norm(), atol=1e-7, rtol=1e-6)
        cos = float(F.cosine_similarity(u_dose[i].unsqueeze(0), u[i].unsqueeze(0)).item())
        assert abs(cos - 1.0) < 1e-6

    # shuffle: rolls b by 97 along dim=-1, matches coord row norm, zero row stays zero
    u_shuf, m_shuf = e124.compute_modified_step(mode='shuffle', u_step=u, gain=gain, old_v=old_v, seen=seen)
    assert torch.equal(m_shuf.squeeze(1), absent)
    assert torch.equal(u_shuf[5], torch.zeros(D))
    b_rolled = torch.roll(b, shifts=97, dims=-1)
    for i in (2, 3, 4, 7):
        assert torch.allclose(u_shuf[i].norm(), u_coord[i].norm(), atol=1e-7, rtol=1e-6)
        cos = float(F.cosine_similarity(u_shuf[i].unsqueeze(0), (b_rolled[i] * u[i]).unsqueeze(0)).item())
        assert abs(cos - 1.0) < 1e-6


def test_lazy_first_step_native_identity_and_moments_untouched():
    data = _batches(steps=4)
    lr = torch.tensor(0.002, dtype=torch.float32)

    m_nat, opt_nat, cfg_nat = _make_system()
    fn_nat, _ = e124.make_iteration(m_nat, opt_nat, mode='native', gain=1.0, start=0, base_iteration=_cpu_iteration)
    assert fn_nat is _cpu_iteration
    for x, y in data:
        fn_nat(cfg_nat, m_nat, opt_nat, x, y, lr)

    # Identity modes must be bitwise identical to native across all steps including lazy step 1.
    for mode, gain in (('scale', 1.0), ('eps', 1e-8), ('absent', 1.0), ('coord', 0.0), ('dose', 0.0),
                       ('shuffle', 0.0), ('allcoord', 0.0)):
        m, opt, cfg = _make_system()
        assert len(opt.state) == 0
        fn, read_stats = e124.make_iteration(m, opt, mode=mode, gain=gain, start=0, base_iteration=_cpu_iteration)
        for x, y in data:
            fn(cfg, m, opt, x, y, lr)
        assert read_stats(4)['active_steps'] == 4
        for (k1, p1), (k2, p2) in zip(m.named_parameters(), m_nat.named_parameters(), strict=True):
            assert k1 == k2 and torch.equal(p1, p2)
            for slot in ('step', 'exp_avg', 'exp_avg_sq'):
                assert torch.equal(opt.state[p1][slot], opt_nat.state[p2][slot])

    # Non-identity coord/dose/shuffle/allcoord on lazy step 1: old_v=0 -> step 1 matches native,
    # step 2 modifies weights while leaving AdamW moments m/v/step and tok_emb bitwise identical to native.
    for mode in ('coord', 'dose', 'shuffle', 'allcoord'):
        m1, o1, c1 = _make_system()
        mn, on, cn = _make_system()
        fn, read_stats = e124.make_iteration(m1, o1, mode=mode, gain=0.75, start=0, base_iteration=_cpu_iteration)
        # Step 1 (lazy empty state before step)
        x0, y0 = data[0]
        fn(c1, m1, o1, x0, y0, lr)
        _cpu_iteration(cn, mn, on, x0, y0, lr)
        assert torch.equal(m1.lm_head.weight, mn.lm_head.weight)
        # Step 2 (old_v now populated from step 1)
        x1, y1 = data[1]
        fn(c1, m1, o1, x1, y1, lr)
        _cpu_iteration(cn, mn, on, x1, y1, lr)
        assert torch.equal(m1.tok_emb.weight, mn.tok_emb.weight)
        for slot in ('step', 'exp_avg', 'exp_avg_sq'):
            assert torch.equal(o1.state[m1.lm_head.weight][slot], on.state[mn.lm_head.weight][slot])
        if mode == 'allcoord':
            assert not torch.equal(m1.lm_head.weight[:4], mn.lm_head.weight[:4])
        else:
            # Positive rows 0..3 strictly preserved; absent rows 4..11 modified.
            assert torch.equal(m1.lm_head.weight[:4], mn.lm_head.weight[:4])
            assert not torch.equal(m1.lm_head.weight[4:], mn.lm_head.weight[4:])
        assert read_stats(2)['active_steps'] == 2

    # Absent mode with gain=0.0 preserves decoupled weight decay on absent rows and exact native step on seen rows.
    m0, o0, c0 = _make_system(lr_val=0.002, decay=0.1)
    mn, on, cn = _make_system(lr_val=0.002, decay=0.1)
    old_w = m0.lm_head.weight.detach().clone()
    fn0, _ = e124.make_iteration(m0, o0, mode='absent', gain=0.0, start=0, base_iteration=_cpu_iteration)
    x0, y0 = data[0]
    fn0(c0, m0, o0, x0, y0, lr)
    _cpu_iteration(cn, mn, on, x0, y0, lr)
    assert torch.equal(m0.lm_head.weight[:4], mn.lm_head.weight[:4])
    assert torch.allclose(m0.lm_head.weight[4:], old_w[4:] * (1.0 - 0.002 * 0.1), atol=1e-6, rtol=1e-6)


def test_start_gate_and_seen_row_isolation():
    data = _batches(steps=5, seen_tokens=(0, 1, 2, 3))
    lr = torch.tensor(0.002, dtype=torch.float32)

    for mode, gain in (('absent', 0.2), ('coord', 0.8), ('dose', 0.8), ('shuffle', 0.8), ('scale', 0.5), ('eps', 1e-3)):
        m, opt, cfg = _make_system()
        mn, on, cn = _make_system()
        fn, read_stats = e124.make_iteration(m, opt, mode=mode, gain=gain, start=2, base_iteration=_cpu_iteration)
        for step_idx, (x, y) in enumerate(data, 1):
            fn(cfg, m, opt, x, y, lr)
            _cpu_iteration(cn, mn, on, x, y, lr)
            if step_idx <= 2:
                assert torch.equal(m.lm_head.weight, mn.lm_head.weight)
            elif step_idx == 3:
                assert not torch.equal(m.lm_head.weight, mn.lm_head.weight)
                if mode in e124.ROW_MODES:
                    seen_set = set(y.reshape(-1).tolist())
                    for row_i in seen_set:
                        assert torch.equal(m.lm_head.weight[row_i], mn.lm_head.weight[row_i])
        assert read_stats(3)['active_steps'] == 3


def test_config_lr_schedule_patch_integration_and_invalid_inputs(monkeypatch):
    args = e124.parse_args(['demo_run', '--mode', 'coord'])
    assert (args.tag, args.seed, args.mode, args.gain, args.start, args.lr) == (
        'demo_run', 2841, 'coord', 1.0, 0, 0.002
    )

    base_cfg = e124.config_for(template(), 2841, mode='native', gain=1.0, start=0, lr=0.002)
    half_cfg = e124.config_for(template(), 2841, mode='native', gain=1.0, start=0, lr=0.001)
    assert half_cfg['lr'] == 0.001 and half_cfg['e124']['mode'] == 'native'
    for step in (1, 32, 512, 2048):
        assert math.isclose(engine.rate(half_cfg, step, 2048), 0.5 * engine.rate(base_cfg, step, 2048), rel_tol=1e-12)

    original = (e70.config_for, e70.snapshot, engine.iteration, e124.u.seal)

    # Native must NOT patch engine.iteration.
    def stop_native(tag, seed):
        assert (tag, seed) == ('run_nat', 2841)
        assert engine.iteration is original[2]
        assert e70.config_for is not original[0]
        assert e70.snapshot is e124.snapshot_code
        assert e124.u.seal is not original[3]
        raise RuntimeError('stop_nat')

    monkeypatch.setattr(e70, 'run', stop_native)
    with pytest.raises(RuntimeError, match='stop_nat'):
        e124.run('run_nat', seed=2841, mode='native', gain=1.0, start=0, lr=0.0015)
    assert (e70.config_for, e70.snapshot, engine.iteration, e124.u.seal) == original

    # Non-native patches engine.iteration and restores cleanly on failure.
    def stop_coord(tag, seed):
        assert (tag, seed) == ('run_c', 2842)
        assert engine.iteration is not original[2]
        raise RuntimeError('stop_c')

    monkeypatch.setattr(e70, 'run', stop_coord)
    with pytest.raises(RuntimeError, match='stop_c'):
        e124.run('run_c', seed=2842, mode='coord', gain=0.5, start=128, lr=0.002)
    assert (e70.config_for, e70.snapshot, engine.iteration, e124.u.seal) == original

    # Invalid inputs rejected
    for kwargs in (
        dict(mode='unknown', gain=1.0, start=0, lr=0.002),
        dict(mode='native', gain=0.5, start=0, lr=0.002),
        dict(mode='scale', gain=0.0, start=0, lr=0.002),
        dict(mode='eps', gain=-1e-5, start=0, lr=0.002),
        dict(mode='absent', gain=1.2, start=0, lr=0.002),
        dict(mode='coord', gain=-0.1, start=0, lr=0.002),
        dict(mode='dose', gain=float('nan'), start=0, lr=0.002),
        dict(mode='shuffle', gain=1.5, start=0, lr=0.002),
        dict(mode='allcoord', gain=-0.01, start=0, lr=0.002),
        dict(mode='coord', gain=0.5, start=-1, lr=0.002),
        dict(mode='coord', gain=0.5, start=2049, lr=0.002),
        dict(mode='coord', gain=0.5, start=True, lr=0.002),
        dict(mode='native', gain=1.0, start=0, lr=0.0),
    ):
        with pytest.raises(ValueError):
            e124.validate_options(**kwargs)
