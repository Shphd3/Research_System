from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

import e153_role as role
from per_layer import _apply_rotary
from test_e145_stage import ARCH, CFG, RATE, X, Y, exact, make_model, prime_parent


read, base, e99, engine, u = role.read, role.base, role.e99, role.engine, role.u


def attach(model, opt, **kwargs):
    with role._role_scope():
        return read.attach(model, opt, role.options(**kwargs))


def manual_attention(layer, h, phase, gate, mode):
    x = layer.norm1(h)
    shape = (*x.shape[:-1], layer.heads, layer.head_dim)
    q, k, v = (p(x).reshape(shape) for p in (layer.attn.q_proj, layer.attn.k_proj, layer.attn.v_proj))
    score = gate[:, -1] if mode == 'static' else x.detach() @ gate[:, :-1].T + gate[:, -1]
    a = score.tanh().unsqueeze(-1)
    if mode in ('source', 'agree', 'oppose'):
        v = v * (1. - a if mode == 'oppose' else 1. + a)
    if mode == 'sharp':
        q = q * (1. + a)
    q, k = (_apply_rotary(t.transpose(1, 2), *phase) for t in (q, k))
    scores = (q @ k.transpose(-1, -2)) / layer.head_dim ** .5
    future = torch.ones(h.shape[1], h.shape[1], dtype=torch.bool).triu(1)
    z = (scores.masked_fill(future, -torch.inf).softmax(-1) @ v.transpose(1, 2)).transpose(1, 2)
    if mode != 'source':
        z = z * (1. + a)
    return layer.attn.o_proj(z.flatten(-2))


@pytest.mark.parametrize('mode', role.MODES)
def test_nonzero_formula_gradient_and_single_role_projection(mode, monkeypatch):
    torch.manual_seed(153)
    model, opt = make_model(CFG)
    model.double()
    layer = model.layers[4]
    reference = deepcopy(layer)
    gate, = attach(model, opt, mode=mode, layers='fifth')
    with torch.no_grad():
        gate.copy_(torch.linspace(-.3, .4, gate.numel(), dtype=gate.dtype).reshape_as(gate))
    oracle_gate = gate.detach().clone().requires_grad_()
    h = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    oracle_h = h.detach().clone().requires_grad_()
    phase = model._rope_cos[:4], model._rope_sin[:4]
    expected = manual_attention(reference, oracle_h, phase, oracle_gate, mode)
    calls = []
    alpha_fn, sdpa = role._alpha, F.scaled_dot_product_attention

    def alpha(*args, **kwargs):
        calls.append('role')
        return alpha_fn(*args, **kwargs)

    def attention(*args, **kwargs):
        assert kwargs['is_causal']
        calls.append('attention')
        return sdpa(*args, **kwargs)

    monkeypatch.setattr(role, '_alpha', alpha)
    monkeypatch.setattr(F, 'scaled_dot_product_attention', attention)
    outputs = []
    with layer.attn.o_proj.register_forward_hook(lambda _m, _a, out: outputs.append(out)):
        layer(h, model.topk, None, rotary=phase)
        changed = h.detach().clone()
        changed[:, 2:] = -changed[:, 2:]
        layer(changed, model.topk, None, rotary=phase)
        layer(h.detach(), model.topk, None, rotary=phase)
    actual, alternate, repeated = outputs
    order = ['attention', 'role'] if mode == 'static' else ['role', 'attention']
    assert calls == order * 3
    exact(actual[:, :2], alternate[:, :2])
    exact(actual, repeated)
    torch.testing.assert_close(actual, expected, atol=2.e-14, rtol=2.e-13)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    for got, want in ((h.grad, oracle_h.grad), (gate.grad, oracle_gate.grad),
                      *((p.grad, q.grad) for p, q in zip(layer.attn.parameters(),
                                                        reference.attn.parameters(), strict=True))):
        torch.testing.assert_close(got, want, atol=2.e-14, rtol=2.e-13)
    assert gate.grad[:, -1].count_nonzero() > 0
    if mode == 'static':
        assert gate.grad[:, :-1].count_nonzero() == 0


@pytest.mark.parametrize('mode', role.MODES)
@pytest.mark.parametrize('strength', [0., 1.])
def test_bf16_identity_and_closed_gate_gradient(mode, strength):
    torch.manual_seed(1531)
    model, opt = make_model(CFG)
    inherited = dict(model.named_parameters())

    def forward_backward():
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out = model(X)
            loss = F.cross_entropy(out['logits'].flatten(0, 1), Y.flatten()) + .01 * out['aux']
        loss.backward()
        return out

    expected = forward_backward()
    gradients = {name: p.grad.clone() for name, p in inherited.items()}
    opt.zero_grad(set_to_none=True)
    gate, = attach(model, opt, mode=mode, layers='fifth', strength=strength)
    exact(gate, torch.zeros_like(gate))
    if strength == 0.:
        with torch.no_grad():
            gate.fill_(.4)
    e99.exact_tree(forward_backward(), expected)
    for name, p in inherited.items():
        exact(p.grad, gradients[name])
    assert (gate.grad.count_nonzero().item() == 0) == (strength == 0.)


@pytest.mark.parametrize('mode,layers,strength', [('static', 'all', 1.), ('agree', 'late', 1.),
                                                   ('source', 'early', 0.)])
def test_fork_counts_group_and_checkpoint(tmp_path, monkeypatch, mode, layers, strength):
    torch.manual_seed(1532)
    model, opt = make_model(CFG)
    prime_parent(model, opt)
    groups = tuple(opt.param_groups)
    inherited = dict(opt.state)
    monkeypatch.setattr(engine, 'make_model', make_model)
    monkeypatch.setattr(engine, 'snapshot', lambda state: state)
    store_rng = engine.store_rng
    monkeypatch.setattr(engine, 'store_rng', lambda _device: store_rng('cpu'))
    cfg = dict(CFG, e149_balance='aux')
    policy = role.options(mode=mode, layers=layers, strength=strength)
    path = tmp_path / 'final.pt'
    with role.continuation_scope(policy, True):
        fork = base.options('e70a2', 430000, RATE, 'native', 1., 0, 'identity', 0., 'all', True)
        receipt = e99.fork_copy(model, opt, fork, X, None, None)
        selected = read.LAYERS[layers]
        assert tuple(receipt['gate_layers']) == selected
        assert receipt['exact_logits'] and receipt['exact_rng']
        assert receipt['gate_parameters'] == len(selected) * ARCH['heads'] * (ARCH['dim'] + 1)
        expected_live = len(selected) * ARCH['heads'] * (1 if mode == 'static' else ARCH['dim'] + 1)
        assert receipt['effective_gate_parameters'] == (expected_live if strength else 0)
        assert all(now is before for now, before in zip(opt.param_groups[:-1], groups, strict=True))
        assert all(opt.state[p] is slot for p, slot in inherited.items())
        gates = [model.layers[i].e149_gate for i in selected]
        assert [id(p) for p in opt.param_groups[-1]['params']] == list(map(id, gates))
        assert [id(p) for p in model.groups()['router'][-len(gates):]] == list(map(id, gates))
        assert all(p not in opt.state and p.count_nonzero() == 0 for p in gates)
        assert [i for i, layer in enumerate(model.layers) if hasattr(layer, 'e149_gate')] == list(selected)
        with base.training_scope(fork['e129']):
            stop = base.schedule(base.START, True)[0]
            assert stop == 2056
            for _ in range(stop - base.START):
                engine.iteration(cfg, model, opt, X, Y, torch.tensor(RATE))
            e99.save_checkpoint(path, model, opt, cfg, fork, stop, None)
            audit = e99.audit_reload(path, u.sha(path), model, opt, X.flip(1), None, fork, None, stop)
            assert audit['exact'] and audit['gate_optimizer_step'] == 8
    digest = u.sha(path)
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match='Invalid E149 family'):
        read.load_checkpoint(path, sha256=digest)
    exact(torch.get_rng_state(), rng)
    torch.rand(4)
    restored, restored_opt, saved = role.load_checkpoint(path, sha256=digest)
    exact(torch.get_rng_state(), rng)
    e99.exact_tree(restored(X.flip(1)), model(X.flip(1)))
    e99.exact_tree(restored_opt.state_dict(), opt.state_dict())
    assert saved['config'] == dict(cfg, arch=dict(ARCH, e145=policy))
    with pytest.raises(AssertionError):
        role.load_checkpoint(path, sha256='wrong')
    key = saved['optimizer']['param_groups'][-1]['params'][0]
    saved['optimizer']['state'][key]['step'].add_(1)
    torch.save(saved, path)
    with pytest.raises(AssertionError):
        role.load_checkpoint(path, sha256=u.sha(path))


def test_cli_snapshot_manifest_and_scope(tmp_path, monkeypatch):
    assert vars(role.parse_args(['demo'])) == dict(tag='demo', parent='e70a2', stream_start=430000,
        lr=RATE, head='beta', mode='static', balance='aux', lb=.01, layers='all', strength=1., pilot=False)
    args = role.parse_args(['demo', '--parent', 'e70b', '--mode', 'sharp', '--layers', 'fifth',
                            '--strength', '0', '--pilot'])
    assert (args.parent, args.mode, args.layers, args.strength, args.pilot) == ('e70b', 'sharp', 'fifth', 0., True)
    for flag, value in (('--mode', 'delta'), ('--head', 'native'), ('--balance', 'bal'), ('--lb', '0')):
        with pytest.raises(SystemExit):
            role.parse_args(['demo', flag, value])

    def upstream(out):
        (out / 'src').mkdir()
        return {}

    monkeypatch.setattr(base, 'snapshot_code', upstream)
    original = read.options, read._install_hooks, read.KIND, u.seal
    policy = role.options()
    with role.continuation_scope(policy, True):
        code = base.snapshot_code(tmp_path)
        assert {'e145_stage.py', 'test_e145_stage.py', 'e149_read.py', 'test_e149_read.py',
                'e153_role.py', 'test_e153_role.py'} <= {Path(path).name for path in code}
        for path, digest in code.items():
            assert u.sha(tmp_path / 'src' / Path(path).name) == digest
        u.seal(tmp_path, dict(kind='v5_e129_continue_pilot', settings=dict(fork=dict(e145=policy, pilot=True))))
    assert (read.options, read._install_hooks, read.KIND, u.seal) == original
    manifest = u.read(tmp_path / 'manifest.json')
    assert manifest['kind'] == role.KIND + '_pilot' and manifest['settings']['fork'] == dict(e145=policy, pilot=True)
    u.check_files(tmp_path, manifest['files'])
