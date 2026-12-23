import math

import pytest
import torch
from torch.nn import functional as F

import e70_train as e70
import e137_path as path_mod
import e137_train as train
import engine
import universal as u
from per_layer import _MoELayer
from test_e70_train import template


def _small_arch(e137_spec=None, *, dim=16, hidden=16, heads=4, span=8, vocab=32):
    cfg = e70.config_for(template(), 2841)
    arch = dict(cfg['arch'], vocab=vocab, dim=dim, hidden=hidden, heads=heads, span=span)
    if e137_spec is not None:
        arch['e137'] = e137_spec
    return arch


def _build_seeded(arch, seed=1370, *, dtype=torch.float32):
    torch.manual_seed(seed)
    model = path_mod.build(arch)
    return model.to(dtype=dtype)


def _sample_xy(seed=1371, batch=2, span=8, vocab=32):
    g = torch.Generator(device='cpu').manual_seed(seed)
    x = torch.randint(0, vocab, (batch, span), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, span), generator=g, dtype=torch.long)
    return x, y


def _forward_backward(model, x, y, *, trace=True):
    out = model(x, trace=trace)
    ce = F.cross_entropy(out['logits'].float().flatten(0, 1), y.flatten())
    loss = ce + 0.01 * out['aux']
    loss.backward()
    return out, loss


def _set_deterministic_gates(model, scale=0.25):
    with torch.no_grad():
        for idx in model.e137_spec['layer_indices']:
            gate = model.layers[idx].e137_gate
            vals = torch.linspace(-scale, scale, gate.numel(), dtype=gate.dtype).reshape_as(gate)
            gate.copy_(vals * (1.0 + 0.1 * idx))


def test_rotate_hand_calc_indexing_orthogonality_inverse_and_shuffle():
    B, T, H, head_dim = 2, 5, 4, 8
    block = head_dim // 4
    z = torch.linspace(-1.7, 2.3, B * T * H * head_dim, dtype=torch.float64).reshape(B, T, H, head_dim)
    t = torch.linspace(-0.9, 0.85, B * T * 8, dtype=torch.float64).reshape(B, T, 8)

    # Hand-calculated cross: (head 0 <-> head 1) and (head 2 <-> head 3) blockwise.
    ref_cross = torch.empty_like(z)
    ref_gain = torch.empty_like(z)
    for b in range(B):
        for pos in range(T):
            for g in range(2):
                h0, h1 = 2 * g, 2 * g + 1
                for k in range(4):
                    sl = slice(k * block, (k + 1) * block)
                    tv = t[b, pos, 4 * g + k]
                    inv = 1.0 / math.sqrt(1.0 + float(tv) ** 2)
                    a, bv = z[b, pos, h0, sl], z[b, pos, h1, sl]
                    ref_cross[b, pos, h0, sl] = (a - tv * bv) * inv
                    ref_cross[b, pos, h1, sl] = (bv + tv * a) * inv
                    ref_gain[b, pos, h0, sl] = a * (1.0 - tv) * inv
                    ref_gain[b, pos, h1, sl] = bv * (1.0 + tv) * inv

    out_cross = path_mod.rotate(z, t, 'cross')
    out_gain = path_mod.rotate(z, t, 'gain')
    assert torch.allclose(out_cross, ref_cross, atol=1e-14, rtol=1e-14)
    assert torch.allclose(out_gain, ref_gain, atol=1e-14, rtol=1e-14)

    # Gain must not mix across heads: perturbing head 1 leaves head 0 identical.
    z_pert = z.clone()
    z_pert[:, :, 1, :] += 5.0
    assert torch.equal(path_mod.rotate(z_pert, t, 'gain')[:, :, 0, :], out_gain[:, :, 0, :])

    # Hand-calculated within: inside each head, block 0 <-> 2 and block 1 <-> 3.
    ref_within = torch.empty_like(z)
    for b in range(B):
        for pos in range(T):
            for h in range(4):
                for k in range(2):
                    sl_a = slice(k * block, (k + 1) * block)
                    sl_b = slice((k + 2) * block, (k + 3) * block)
                    tv = t[b, pos, 2 * h + k]
                    inv = 1.0 / math.sqrt(1.0 + float(tv) ** 2)
                    a, bv = z[b, pos, h, sl_a], z[b, pos, h, sl_b]
                    ref_within[b, pos, h, sl_a] = (a - tv * bv) * inv
                    ref_within[b, pos, h, sl_b] = (bv + tv * a) * inv

    out_within = path_mod.rotate(z, t, 'within')
    assert torch.allclose(out_within, ref_within, atol=1e-14, rtol=1e-14)

    # Orthogonality (per-position squared norm preserved) and exact inverse with -t.
    z_norm2 = z.pow(2).sum(dim=(-2, -1))
    for mode, out in (('cross', out_cross), ('within', out_within)):
        assert torch.allclose(out.pow(2).sum(dim=(-2, -1)), z_norm2, atol=1e-13, rtol=1e-13)
        inv_back = path_mod.rotate(out, -t, mode)
        assert torch.allclose(inv_back, z, atol=1e-14, rtol=1e-14)

    # Shuffle uses previous position's t with zero at position 0 (no future leakage).
    out_shuf = path_mod.rotate(z, t, 'shuffle')
    assert torch.equal(out_shuf[:, 0], z[:, 0])
    t_prev = torch.cat((torch.zeros_like(t[:, :1]), t[:, :-1]), dim=1)
    assert torch.allclose(out_shuf, path_mod.rotate(z, t_prev, 'cross'), atol=1e-14, rtol=1e-14)
    assert torch.allclose(out_shuf.pow(2).sum(dim=(-2, -1)), z_norm2, atol=1e-13, rtol=1e-13)

    # Zero t is bitwise identical to z for every mode; identity returns z unchanged.
    zeros = torch.zeros_like(t)
    for mode in path_mod.MODES:
        assert torch.equal(path_mod.rotate(z, zeros, mode), z)
    assert torch.equal(path_mod.rotate(z, t, 'identity'), z)

    with pytest.raises(ValueError):
        path_mod.rotate(z, t, 'bad')
    with pytest.raises(ValueError):
        path_mod.rotate(z[:, :, :2, :], t, 'cross')
    with pytest.raises(ValueError):
        path_mod.rotate(z, t[:, :, :4], 'cross')


def test_zero_gate_native_equivalence_rng_bf16_and_nonzero_gate_grad():
    nat_arch = _small_arch()
    id_arch = _small_arch(path_mod.options('identity', 1.0, 'all', 0))

    # Native engine.build must explicitly reject arch['e137'].
    with pytest.raises(TypeError):
        engine.build(id_arch)

    torch.manual_seed(1372)
    m_nat = path_mod.build(nat_arch).to(dtype=torch.float64)
    rng_nat = torch.get_rng_state()

    x, y = _sample_xy(seed=1373)
    out_nat, _ = _forward_backward(m_nat, x, y, trace=True)
    nat_grads = {k: p.grad.clone() for k, p in m_nat.named_parameters()}

    # Identity builds the untouched native model without altering RNG.
    torch.manual_seed(1372)
    m_id = path_mod.build(id_arch).to(dtype=torch.float64)
    assert torch.equal(torch.get_rng_state(), rng_nat)
    assert m_id.state_dict().keys() == m_nat.state_dict().keys()
    assert all(layer.forward.__func__ is _MoELayer.forward for layer in m_id.layers)
    out_id, _ = _forward_backward(m_id, x, y, trace=True)
    for key in ('logits', 'aux', 'loads', 'weights', 'scores', 'values'):
        assert torch.equal(out_id[key], out_nat[key])

    # Every non-identity mode at zero gate preserves RNG, bitwise forward, native grads, and gets nonzero gate grad.
    for mode in ('cross', 'within', 'gain', 'shuffle'):
        for old_write in (0, 1):
            arch = _small_arch(path_mod.options(mode, 1.0, 'all', old_write))
            torch.manual_seed(1372)
            m = path_mod.build(arch).to(dtype=torch.float64)
            assert torch.equal(torch.get_rng_state(), rng_nat)
            out, _ = _forward_backward(m, x, y, trace=True)
            for key in ('logits', 'aux', 'loads', 'weights', 'scores', 'values'):
                assert torch.equal(out[key], out_nat[key]), (mode, old_write, key)
            for name, param in m.named_parameters():
                if name.endswith('.e137_gate'):
                    assert torch.isfinite(param.grad).all()
                    assert param.grad.abs().sum().item() > 0.0, (mode, old_write, name)
                else:
                    assert torch.allclose(param.grad, nat_grads[name], atol=1e-12, rtol=1e-12), (mode, old_write, name)

    # CPU BF16 autocast compatibility for both zero gate and nonzero gate with old_write=0/1.
    m_nat_bf = _build_seeded(nat_arch, seed=1374)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out_nbf = m_nat_bf(x)
        loss_nbf = F.cross_entropy(out_nbf['logits'].float().flatten(0, 1), y.flatten()) + 0.01 * out_nbf['aux']
    loss_nbf.backward()
    for old_write in (0, 1):
        m_bf = _build_seeded(_small_arch(path_mod.options('cross', 1.0, 'all', old_write)), seed=1374)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out_bf = m_bf(x)
            loss_bf = F.cross_entropy(out_bf['logits'].float().flatten(0, 1), y.flatten()) + 0.01 * out_bf['aux']
        loss_bf.backward()
        assert torch.equal(out_bf['logits'], out_nbf['logits'])
        for name, param in m_bf.named_parameters():
            assert torch.isfinite(param.grad).all()
            if not name.endswith('.e137_gate'):
                ref_p = dict(m_nat_bf.named_parameters())[name]
                assert torch.allclose(param.grad, ref_p.grad, atol=1e-5, rtol=1e-5), (old_write, name)

        m_nz = _build_seeded(_small_arch(path_mod.options('cross', 1.0, 'all', old_write)), seed=1374)
        _set_deterministic_gates(m_nz, scale=0.2)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out_nz = m_nz(x)
            loss_nz = F.cross_entropy(out_nz['logits'].float().flatten(0, 1), y.flatten()) + 0.01 * out_nz['aux']
        loss_nz.backward()
        assert torch.isfinite(out_nz['logits']).all()
        assert all(torch.isfinite(p.grad).all() for p in m_nz.parameters())


def test_old_write_changes_only_o_proj_grad_and_matches_hand_calc():
    x, y = _sample_xy(seed=1375)
    for mode in ('cross', 'within', 'gain', 'shuffle'):
        arch_new = _small_arch(path_mod.options(mode, 1.0, 'last', 0))
        arch_old = _small_arch(path_mod.options(mode, 1.0, 'last', 1))
        m_new = _build_seeded(arch_new, seed=1376, dtype=torch.float64)
        m_old = _build_seeded(arch_old, seed=1376, dtype=torch.float64)
        _set_deterministic_gates(m_new, scale=0.35)
        _set_deterministic_gates(m_old, scale=0.35)

        out_new, _ = _forward_backward(m_new, x, y, trace=True)
        out_old, _ = _forward_backward(m_old, x, y, trace=True)

        for key in ('logits', 'aux', 'loads', 'weights', 'scores', 'values'):
            assert torch.allclose(out_old[key], out_new[key], atol=1e-14, rtol=1e-14), (mode, key)

        for (name, p_old), (_, p_new) in zip(m_old.named_parameters(), m_new.named_parameters(), strict=True):
            if name == 'layers.5.attn.o_proj.weight':
                assert not torch.allclose(p_old.grad, p_new.grad, atol=1e-6, rtol=1e-6), mode
            else:
                assert torch.allclose(p_old.grad, p_new.grad, atol=1e-12, rtol=1e-12), (mode, name)

        # Inference under no_grad matches identically.
        with torch.no_grad():
            assert torch.equal(m_old(x)['logits'], m_new(x)['logits'])

    # Hand-check layer 5 o_proj.weight.grad for cross + old_write=1 against detached pre-rotation z.
    arch_old = _small_arch(path_mod.options('cross', 1.0, 'last', 1))
    m_check = _build_seeded(arch_old, seed=1376, dtype=torch.float64)
    _set_deterministic_gates(m_check, scale=0.35)
    layer = m_check.layers[5]
    saved = {}

    def cap_layer_in(_mod, inp):
        saved['h_in'] = inp[0].detach().clone()

    def cap_norm2_in(_mod, inp):
        inp[0].register_hook(lambda g: saved.setdefault('dh_post', g.detach().clone()))

    h1 = layer.register_forward_pre_hook(cap_layer_in)
    h2 = layer.norm2.register_forward_pre_hook(cap_norm2_in)
    try:
        _forward_backward(m_check, x, y, trace=False)
    finally:
        h1.remove()
        h2.remove()

    # Recompute exact pre-rotation z_old and d(readback) from saved h_in and d(h_in + readback).
    # Since h_post = h_in + readback and h_post feeds norm2 + residual skip, capture d(readback) via direct replay.
    m_replay = _build_seeded(_small_arch(path_mod.options('cross', 1.0, 'last', 0)), seed=1376, dtype=torch.float64)
    _set_deterministic_gates(m_replay, scale=0.35)
    layer_r = m_replay.layers[5]
    cap_o = {}

    def cap_oproj(_mod, _inp, out_rb):
        out_rb.register_hook(lambda g: cap_o.setdefault('d_readback', g.detach().clone()))

    hr = layer_r.attn.o_proj.register_forward_hook(cap_oproj)
    try:
        _forward_backward(m_replay, x, y, trace=False)
    finally:
        hr.remove()

    with torch.no_grad():
        h_in = saved['h_in']
        B, T, D = h_in.shape
        H, head_dim = layer.heads, layer.head_dim
        h_norm = layer.norm1(h_in)
        q = layer.attn.q_proj(h_norm).reshape(B, T, H, head_dim).transpose(1, 2)
        k = layer.attn.k_proj(h_norm).reshape(B, T, H, head_dim).transpose(1, 2)
        v = layer.attn.v_proj(h_norm).reshape(B, T, H, head_dim).transpose(1, 2)
        cos, sin = m_check._rope_cos[:T], m_check._rope_sin[:T]
        q = path_mod._apply_rotary(q, cos, sin)
        k = path_mod._apply_rotary(k, cos, sin)
        read = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
        z_old_2d = read.transpose(1, 2).reshape(B * T, D)
        d_rb_2d = cap_o['d_readback'].reshape(B * T, D)
        manual_dwo = d_rb_2d.transpose(0, 1) @ z_old_2d

    assert torch.allclose(m_check.layers[5].attn.o_proj.weight.grad, manual_dwo, atol=1e-12, rtol=1e-12)


def test_layers_groups_causality_and_checkpoint_reload():
    expected_layers = {
        'all': (0, 1, 2, 3, 4, 5),
        'early': (0, 1, 2),
        'late': (3, 4, 5),
        'first': (0,),
        'last': (5,),
    }
    for name, expected in expected_layers.items():
        m = _build_seeded(_small_arch(path_mod.options('cross', 1.0, name, 0)), seed=1377)
        assert path_mod.layer_indices(name) == expected
        for idx, layer in enumerate(m.layers):
            if idx in expected:
                assert hasattr(layer, 'e137_gate') and layer.e137_gate.shape == (8, 16)
                assert layer.forward.__func__ is not _MoELayer.forward
            else:
                assert not hasattr(layer, 'e137_gate')
                assert layer.forward.__func__ is _MoELayer.forward

        # groups() partitions all model.parameters() exactly once, with e137_gate inside router.
        gp = m.groups()
        ids = [id(p) for block in gp.values() for p in block]
        assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in m.parameters()}
        router_ids = {id(p) for p in gp['router']}
        for idx in expected:
            assert id(m.layers[idx].e137_gate) in router_ids

    # Prefix causality for every non-identity mode with nonzero deterministic gates.
    x, y = _sample_xy(seed=1378)
    x_fut = x.clone()
    x_fut[:, 4:] = (x_fut[:, 4:] + 9) % 32
    for mode in ('cross', 'within', 'gain', 'shuffle'):
        m = _build_seeded(_small_arch(path_mod.options(mode, 1.5, 'all', 0)), seed=1379).eval()
        _set_deterministic_gates(m, scale=0.3)
        with torch.no_grad():
            a = m(x, trace=True)
            b = m(x_fut, trace=True)
        for key in ('logits', 'scores', 'weights'):
            assert torch.allclose(a[key][:, :4], b[key][:, :4], atol=1e-6, rtol=1e-6), (mode, key)

    # Checkpoint reload preserves exact weights, gate parameters, forward, and gradients.
    arch = _small_arch(path_mod.options('within', 1.2, 'late', 1))
    m1 = _build_seeded(arch, seed=1380)
    _set_deterministic_gates(m1, scale=0.25)
    sd = {k: v.clone() for k, v in m1.state_dict().items()}
    m2 = _build_seeded(arch, seed=9999)
    m2.load_state_dict(sd, strict=True)
    out1, _ = _forward_backward(m1, x, y, trace=True)
    out2, _ = _forward_backward(m2, x, y, trace=True)
    assert torch.equal(out1['logits'], out2['logits'])
    for (k1, p1), (k2, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
        assert k1 == k2 and torch.equal(p1.grad, p2.grad)


def test_e137_train_cli_config_snapshot_patches_and_validation(tmp_path, monkeypatch):
    args = train.parse_args(['demo_e137', '--mode', 'cross'])
    assert (args.tag, args.mode, args.strength, args.layers, args.old_write, args.seed, args.lr) == (
        'demo_e137', 'cross', 1.0, 'all', 0, 2841, 0.002
    )
    args2 = train.parse_args([
        'demo_e137_b', '--mode', 'shuffle', '--strength', '0.5', '--layers', 'first',
        '--old-write', '1', '--seed', '2842', '--lr', '0.001',
    ])
    assert (args2.tag, args2.mode, args2.strength, args2.layers, args2.old_write, args2.seed, args2.lr) == (
        'demo_e137_b', 'shuffle', 0.5, 'first', 1, 2842, 0.001
    )

    cfg = train.config_for(template(), 2842, lr=0.0015, mode='within', strength=0.8, layers='early', old_write=1)
    assert cfg['seed'] == 2842 and cfg['lr'] == 0.0015
    assert cfg['arch']['e137'] == dict(mode='within', strength=0.8, layers='early', old_write=1)

    # Snapshot copies and hashes e137_path, e137_train, test_e137_path, e125_route alongside e70 sources.
    out = tmp_path / 'snap'
    out.mkdir()
    hashes = train.snapshot_code(out, u, (engine,))
    names = {p.name for p in (out / 'src').iterdir()}
    assert {
        'e137_path.py', 'e137_train.py', 'test_e137_path.py', 'e125_route.py',
        'e70_train.py', 'test_e70_train.py', 'engine.py',
    } <= names
    assert all(len(h) == 64 for h in hashes.values())

    # Scoped patches apply inside run() and restore cleanly after error; engine.objective stays untouched.
    original = (e70.config_for, e70.snapshot, engine.build, engine.objective, u.seal)
    sealed = {}

    def fake_seal(dst, meta):
        sealed['dst'] = dst
        sealed['meta'] = meta
        return meta

    monkeypatch.setattr(u, 'seal', fake_seal)
    original_with_fake_seal = (e70.config_for, e70.snapshot, engine.build, engine.objective, fake_seal)

    def stop(tag, seed):
        assert (tag, seed) == ('e137_tag', 2841)
        assert e70.config_for is not original_with_fake_seal[0]
        assert e70.snapshot is train.snapshot_code
        assert engine.build is path_mod.build
        assert engine.objective is original_with_fake_seal[3]
        assert u.seal is not fake_seal
        out_dir = tmp_path / 'run_out'
        out_dir.mkdir()
        run_cfg = e70.config_for(template(), seed)
        u.seal(out_dir, dict(kind='v5_e70_train', config=run_cfg, command=['python']))
        assert (out_dir / 'settings.json').exists()
        assert sealed['meta']['kind'] == train.KIND
        assert sealed['meta']['settings']['layer_indices'] == [3, 4, 5]
        raise RuntimeError('stop')

    monkeypatch.setattr(e70, 'run', stop)
    with pytest.raises(RuntimeError, match='stop'):
        train.run('e137_tag', mode='gain', strength=1.2, layers='late', old_write=1, seed=2841, lr=0.002)
    assert (e70.config_for, e70.snapshot, engine.build, engine.objective, u.seal) == original_with_fake_seal
    monkeypatch.setattr(u, 'seal', original[4])

    # Validation errors on options, arch, seed, and lr.
    for bad in (
        dict(mode='unknown', strength=1.0, layers='all', old_write=0),
        dict(mode='cross', strength=0.0, layers='all', old_write=0),
        dict(mode='cross', strength=-1.0, layers='all', old_write=0),
        dict(mode='cross', strength=float('nan'), layers='all', old_write=0),
        dict(mode='cross', strength=True, layers='all', old_write=0),
        dict(mode='cross', strength=1.0, layers='middle', old_write=0),
        dict(mode='cross', strength=1.0, layers='all', old_write=2),
        dict(mode='cross', strength=1.0, layers='all', old_write=-1),
    ):
        with pytest.raises(ValueError):
            path_mod.options(**bad)

    with pytest.raises(ValueError):
        train.config_for(template(), 2843, lr=0.002, mode='cross', strength=1.0, layers='all', old_write=0)
    with pytest.raises(ValueError):
        train.config_for(template(), 2841, lr=0.0, mode='cross', strength=1.0, layers='all', old_write=0)
    with pytest.raises(ValueError):
        path_mod.build(_small_arch(path_mod.options('cross'), dim=24, heads=4))
    with pytest.raises(ValueError):
        path_mod.build(_small_arch(path_mod.options('cross'), dim=16, heads=2))
    with pytest.raises(ValueError):
        path_mod.build(_small_arch(dict(mode='cross', strength=1.0)))
