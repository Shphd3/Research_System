import math

import pytest
import torch
from torch.nn import functional as F

import e70_train as e70
import e125_route as route
import e125_train as train
import engine
import universal as u
from per_layer import _MoELayer
from test_e70_train import template


def _small_arch(e125_spec=None):
    cfg = e70.config_for(template(), 2841)
    arch = dict(cfg['arch'], vocab=32, dim=16, hidden=16, heads=4, span=8)
    if e125_spec is not None:
        arch['e125'] = e125_spec
    return arch


def _build_seeded(arch, seed=1250, *, dtype=torch.float32):
    torch.manual_seed(seed)
    model = route.build(arch)
    return model.to(dtype=dtype)


def _sample_xy(seed=1251, batch=2, span=8, vocab=32):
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


def test_build_contract_and_native_identity_and_flatwrite1():
    nat_arch = _small_arch()
    id_arch = _small_arch(dict(mode='identity', value=1.0, layers='all'))
    fw1_arch = _small_arch(dict(mode='flatwrite', value=1.0, layers='all'))
    t1_arch = _small_arch(dict(mode='temperature', value=1.0, layers='all'))
    a1_arch = _small_arch(dict(mode='attenuate', value=1.0, layers='all'))

    # External native engine.build must explicitly fail on extended arch.
    with pytest.raises(TypeError):
        engine.build(id_arch)

    x, y = _sample_xy()
    m_nat = _build_seeded(nat_arch, seed=77)
    out_nat, _ = _forward_backward(m_nat, x, y, trace=True)

    for arch in (id_arch, fw1_arch, t1_arch, a1_arch):
        m = _build_seeded(arch, seed=77)
        assert m.state_dict().keys() == m_nat.state_dict().keys()
        assert list(m.groups().keys()) == list(m_nat.groups().keys())
        out, _ = _forward_backward(m, x, y, trace=True)
        for key in ('logits', 'aux', 'loads', 'weights', 'scores', 'values'):
            assert torch.equal(out[key], out_nat[key]), (arch['e125'], key)
        for (k1, p1), (k2, p2) in zip(m.named_parameters(), m_nat.named_parameters(), strict=True):
            assert k1 == k2 and torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-6), (arch['e125'], k1)

    # CPU autocast BF16 consistency for flatwrite=1 and write.
    m_nat_bf = _build_seeded(nat_arch, seed=78)
    m_fw1_bf = _build_seeded(fw1_arch, seed=78)
    m_wr_bf = _build_seeded(_small_arch(dict(mode='write', value=0.5, layers='all')), seed=78)
    for model in (m_nat_bf, m_fw1_bf, m_wr_bf):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out = model(x, trace=False)
            loss = F.cross_entropy(out['logits'].float().flatten(0, 1), y.flatten()) + 0.01 * out['aux']
        loss.backward()
        assert torch.isfinite(out['logits']).all()
    for (k1, p1), (_, p2) in zip(m_fw1_bf.named_parameters(), m_nat_bf.named_parameters(), strict=True):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), k1
    for (k1, p1), (_, p2) in zip(m_wr_bf.named_parameters(), m_nat_bf.named_parameters(), strict=True):
        assert torch.isfinite(p1.grad).all()
        if not k1.endswith('.expert_w2'):
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), k1


def test_write_inverse_flatwrite0_trunk_grads_and_per_position_w2_hand_calc():
    x, y = _sample_xy(seed=1252)
    nat_arch = _small_arch()
    m_nat = _build_seeded(nat_arch, seed=88, dtype=torch.float64)
    m_wr = _build_seeded(_small_arch(dict(mode='write', value=0.5, layers='all')), seed=88, dtype=torch.float64)
    m_inv = _build_seeded(_small_arch(dict(mode='inverse', value=0.5, layers='all')), seed=88, dtype=torch.float64)
    m_fw0 = _build_seeded(_small_arch(dict(mode='flatwrite', value=0.0, layers='all')), seed=88, dtype=torch.float64)

    out_nat, _ = _forward_backward(m_nat, x, y, trace=True)
    out_wr, _ = _forward_backward(m_wr, x, y, trace=True)
    out_inv, _ = _forward_backward(m_inv, x, y, trace=True)
    out_fw0, _ = _forward_backward(m_fw0, x, y, trace=True)

    # All write modes match native forward and all non-expert_w2 gradients.
    for out_m, mod in ((out_wr, m_wr), (out_inv, m_inv), (out_fw0, m_fw0)):
        for key in ('logits', 'aux', 'loads', 'weights', 'scores'):
            assert torch.allclose(out_m[key], out_nat[key], atol=1e-13, rtol=1e-13)
        for (name, p), (_, pn) in zip(mod.named_parameters(), m_nat.named_parameters(), strict=True):
            if not name.endswith('.expert_w2'):
                assert torch.allclose(p.grad, pn.grad, atol=1e-12, rtol=1e-12), name

    # flatwrite=0 gives exact zero raw gradient on every expert_w2.
    for idx in range(6):
        assert torch.equal(m_fw0.layers[idx].expert_w2.grad, torch.zeros_like(m_fw0.layers[idx].expert_w2))
        # write + inverse == native on expert_w2 because q + (1 - q) == 1.
        assert torch.allclose(
            m_wr.layers[idx].expert_w2.grad + m_inv.layers[idx].expert_w2.grad,
            m_nat.layers[idx].expert_w2.grad,
            atol=1e-12,
            rtol=1e-12,
        )

    # Independent per-position hand calculation of layer 5's expert_w2 gradient.
    m_hand = _build_seeded(nat_arch, seed=88, dtype=torch.float64)
    layer = m_hand.layers[5]
    saved = {}

    def cap_norm2(_mod, _inp, out_x):
        saved['X'] = out_x.detach().clone()

    def cap_out(_mod, _inp, out_tuple):
        out_tuple[0].register_hook(lambda g: saved.setdefault('dh_out', g.detach().clone()))

    h1 = layer.norm2.register_forward_hook(cap_norm2)
    h2 = layer.register_forward_hook(cap_out)
    try:
        out_h, _ = _forward_backward(m_hand, x, y, trace=True)
    finally:
        h1.remove()
        h2.remove()

    X = saved['X']
    dh_out = saved['dh_out']
    B, T, D = X.shape
    E = 4
    scores = F.linear(X, layer.router.weight)
    top_idx = torch.topk(scores, k=2, dim=-1, largest=True, sorted=False).indices
    z = torch.gather(scores, dim=-1, index=top_idx)
    sel = torch.zeros_like(scores).scatter(-1, top_idx, 1.0).bool()
    s3 = scores.masked_fill(sel, -torch.inf).amax(dim=-1, keepdim=True)
    q_top = 1.0 - torch.exp(-(z - s3).clamp_min(0.0) / 0.5)
    weights = torch.zeros_like(scores).scatter(-1, top_idx, F.softmax(z, dim=-1))
    coeff = torch.zeros_like(scores).scatter(-1, top_idx, q_top)
    x_exp = X.reshape(B * T, D).unsqueeze(0).expand(E, B * T, D)
    h_exp = F.gelu(torch.bmm(x_exp, layer.expert_w1)).transpose(0, 1).reshape(B, T, E, -1)

    manual_dw2 = torch.zeros_like(layer.expert_w2)
    for b in range(B):
        for t in range(T):
            for e in range(E):
                manual_dw2[e] += coeff[b, t, e] * weights[b, t, e] * torch.outer(h_exp[b, t, e], dh_out[b, t])
    assert torch.allclose(m_wr.layers[5].expert_w2.grad, manual_dw2, atol=1e-12, rtol=1e-12)

    # No-grad inference matches native bitwise without needing s3.
    with torch.no_grad():
        assert torch.equal(m_wr(x)['logits'], m_nat(x)['logits'])


def test_boundary_jump_three_way_tie_and_margin_gradcheck():
    # Direct boundary swap test on 4 logits: swapping 2nd and 3rd expert around tie.
    def gate_out(scores, *, mode, value):
        top_idx = torch.topk(scores, k=2, dim=-1, largest=True, sorted=False).indices
        z = torch.gather(scores, dim=-1, index=top_idx)
        sel = torch.zeros_like(scores).scatter(-1, top_idx, 1.0).bool()
        if mode == 'margin':
            s3 = route._third_score(scores, sel)
            tw = F.softmax(z, dim=-1) * route._margin_factor(z, s3, value)
        else:
            tw = F.softmax(z, dim=-1)
        return torch.zeros_like(scores).scatter(-1, top_idx, tw)

    eps = 1e-4
    s_left = torch.tensor([[[3.0, 1.0 + eps, 1.0 - eps, -2.0]]], dtype=torch.float64)
    s_right = torch.tensor([[[3.0, 1.0 - eps, 1.0 + eps, -2.0]]], dtype=torch.float64)
    jump_native = (gate_out(s_left, mode='native', value=0.5) - gate_out(s_right, mode='native', value=0.5)).norm().item()
    jump_margin = (gate_out(s_left, mode='margin', value=0.5) - gate_out(s_right, mode='margin', value=0.5)).norm().item()
    assert jump_native > 0.1
    assert jump_margin < 1e-3 * jump_native

    # Exact 3-way tie: margin outputs exact zero weights and finite gradients.
    s_tie = torch.tensor([[[2.0, 2.0, 2.0, -1.0]]], dtype=torch.float64, requires_grad=True)
    w_tie = gate_out(s_tie, mode='margin', value=0.5)
    assert torch.equal(w_tie, torch.zeros_like(w_tie))
    (w_tie * torch.tensor([[[1.0, -2.0, 3.0, 0.5]]], dtype=torch.float64)).sum().backward()
    assert torch.isfinite(s_tie.grad).all()

    # Gradcheck verifies true gradient through both q and s3 on non-tie scores.
    s_ok = torch.tensor([[[2.5, 1.2, 0.4, -1.0], [0.9, -0.2, 1.7, 0.1]]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda s: gate_out(s, mode='margin', value=0.6),
        (s_ok,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_late_layers_and_prefix_causality():
    x, y = _sample_xy(seed=1253)
    m_nat = _build_seeded(_small_arch(), seed=99)
    m_late_fw0 = _build_seeded(_small_arch(dict(mode='flatwrite', value=0.0, layers='late')), seed=99)
    m_late_margin = _build_seeded(_small_arch(dict(mode='margin', value=0.5, layers='late')), seed=99)

    for idx in range(4):
        assert m_late_fw0.layers[idx].forward.__func__ is _MoELayer.forward
    for idx in (4, 5):
        assert m_late_fw0.layers[idx].forward.__func__ is not _MoELayer.forward

    out_nat, _ = _forward_backward(m_nat, x, y, trace=True)
    _forward_backward(m_late_fw0, x, y, trace=True)
    out_lm, _ = _forward_backward(m_late_margin, x, y, trace=True)

    for idx in range(4):
        assert torch.allclose(m_late_fw0.layers[idx].expert_w2.grad, m_nat.layers[idx].expert_w2.grad, atol=1e-6)
        assert torch.equal(out_lm['weights'][:, :, idx, :], out_nat['weights'][:, :, idx, :])
    for idx in (4, 5):
        assert torch.equal(m_late_fw0.layers[idx].expert_w2.grad, torch.zeros_like(m_late_fw0.layers[idx].expert_w2))
        assert not torch.equal(out_lm['weights'][:, :, idx, :], out_nat['weights'][:, :, idx, :])

    # Prefix causality: changing future tokens t>=4 cannot alter logits, scores, or weights for t<4.
    x_fut = x.clone()
    x_fut[:, 4:] = (x_fut[:, 4:] + 7) % 32
    for mode, val in (('margin', 0.5), ('temperature', 2.0), ('attenuate', 0.5), ('write', 0.5), ('inverse', 0.5)):
        m = _build_seeded(_small_arch(dict(mode=mode, value=val, layers='all')), seed=100).eval()
        with torch.no_grad():
            a = m(x, trace=True)
            b = m(x_fut, trace=True)
        for key in ('logits', 'scores', 'weights'):
            assert torch.allclose(a[key][:, :4], b[key][:, :4], atol=1e-6, rtol=1e-6), (mode, key)


def test_e125_train_patches_snapshot_and_validation(tmp_path, monkeypatch):
    args = train.parse_args(['demo_e125', '--mode', 'write', '--value', '0.5'])
    assert (args.tag, args.seed, args.lr, args.mode, args.value, args.layers) == (
        'demo_e125', 2841, 0.002, 'write', 0.5, 'all'
    )

    cfg = train.config_for(template(), 2841, lr=0.001, mode='margin', value=0.4, layers='late')
    assert cfg['lr'] == 0.001 and cfg['arch']['e125'] == dict(mode='margin', value=0.4, layers='late')

    # Snapshot seals e125_route.py, e125_train.py, test_e125_route.py alongside e70 files.
    out = tmp_path / 'snap'
    out.mkdir()
    hashes = train.snapshot_code(out, u, (engine,))
    names = {p.name for p in (out / 'src').iterdir()}
    assert {'e125_route.py', 'e125_train.py', 'test_e125_route.py', 'e70_train.py', 'test_e70_train.py', 'engine.py'} <= names
    assert all(len(h) == 64 for h in hashes.values())

    original = (e70.config_for, e70.snapshot, engine.build, u.seal)

    def stop(tag, seed):
        assert (tag, seed) == ('out_tag', 2841)
        assert e70.config_for is not original[0]
        assert e70.snapshot is train.snapshot_code
        assert engine.build is route.build
        assert u.seal is not original[3]
        raise RuntimeError('stop')

    monkeypatch.setattr(e70, 'run', stop)
    with pytest.raises(RuntimeError, match='stop'):
        train.run('out_tag', seed=2841, lr=0.002, mode='write', value=0.5, layers='late')
    assert (e70.config_for, e70.snapshot, engine.build, u.seal) == original

    for bad in (
        dict(mode='unknown', value=1.0, layers='all'),
        dict(mode='identity', value=0.5, layers='all'),
        dict(mode='margin', value=0.0, layers='all'),
        dict(mode='attenuate', value=1.5, layers='all'),
        dict(mode='attenuate', value=0.0, layers='all'),
        dict(mode='flatwrite', value=-0.1, layers='all'),
        dict(mode='write', value=0.5, layers='early'),
    ):
        with pytest.raises(ValueError):
            route.validate_spec(**bad)
