from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

import e159_match as match
from test_e145_stage import ARCH, CFG, RATE, X, Y, exact, make_model, prime_parent


read, base, e99, engine, u = match.read, match.base, match.e99, match.engine, match.u


@pytest.mark.parametrize('mode', match.MODES)
def test_formula_and_gradients(mode):
    rng = torch.Generator().manual_seed(159)
    x, v, z, upstream = (torch.randn(2, 3, 4, dtype=torch.float64, generator=rng) for _ in range(4))
    v_norm = v / (v.square().sum(dim=-1, keepdim=True) / 4 + 1.e-6).sqrt()
    z_norm = z / (z.square().sum(dim=-1, keepdim=True) / 4 + 1.e-6).sqrt()
    features = {'pair': v_norm * z_norm, 'read': z_norm, 'local': v_norm.square(),
                'roll': v_norm[..., [3, 0, 1, 2]] * z_norm}
    inputs = x if mode == 'query' else torch.cat((x, features[mode]), dim=-1)
    gate = torch.randn(2, inputs.shape[-1] + 1, dtype=x.dtype, generator=rng, requires_grad=True)
    score = inputs @ gate[:, :-1].detach().T + gate[:, -1].detach()
    alpha = score.tanh().unsqueeze(-1)
    for item in (x, v, z):
        item.requires_grad_()
    heads = z.detach().reshape(2, 3, 2, 2)
    grad = upstream.reshape_as(heads)
    actual = match.read_correction(x, v, z, gate, mode=mode, strength=1.)
    torch.testing.assert_close(actual, (heads + alpha * heads).reshape_as(z), atol=1.e-14, rtol=1.e-14)
    dx, dv, dz, dg = torch.autograd.grad(actual, (x, v, z, gate), upstream, allow_unused=True)
    assert dx is None and dv is None
    torch.testing.assert_close(dz, (grad + alpha * grad).reshape_as(z), atol=1.e-14, rtol=1.e-14)
    dscore = ((grad * heads).sum(-1) * (1. - score.tanh().square())).flatten(0, 1)
    expected_gate = torch.cat((dscore.T @ inputs.flatten(0, 1), dscore.sum(0)[:, None]), dim=-1)
    torch.testing.assert_close(dg, expected_gate, atol=1.e-14, rtol=1.e-14)


@pytest.mark.parametrize('active', [False, True])
def test_query_matches_e149_output_exactly_under_bf16(active):
    torch.manual_seed(1591)
    model, opt = make_model(CFG)
    reference, ref_opt = deepcopy((model, opt))
    gate, = match.attach(model, opt, match.options(mode='query', layers='fifth'))
    ref_gate, = read.attach(reference, ref_opt, read.options(mode='output', layers='fifth'))
    assert gate.shape == ref_gate.shape == (ARCH['heads'], ARCH['dim'] + 1)
    if active:
        with torch.no_grad():
            gate.copy_(torch.linspace(-.3, .4, gate.numel()).reshape_as(gate))
            ref_gate.copy_(gate)
    for net in (model, reference):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            result = net(X, trace=True)
        (result['logits'].float().square().mean() + .01 * result['aux']).backward()
        if net is model:
            actual = result
    e99.exact_tree(actual, result)
    for (name, param), (ref_name, ref) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        assert name == ref_name
        exact(param.grad, ref.grad)


@pytest.mark.parametrize('mode', match.MODES[:-1])
def test_active_gate_is_causal_and_reuses_the_native_read(mode, monkeypatch):
    torch.manual_seed(1592)
    model, opt = make_model(CFG)
    with torch.no_grad():
        native = model(X)['logits']
    gate, = match.attach(model, opt, match.options(mode=mode, layers='fifth'))
    calls = []
    sdpa = F.scaled_dot_product_attention

    def attention(*args, **kwargs):
        calls.append(kwargs['is_causal'])
        return sdpa(*args, **kwargs)

    monkeypatch.setattr(F, 'scaled_dot_product_attention', attention)
    changed = X.clone()
    changed[:, 2:] = 12
    with torch.no_grad(), model.lm_head.register_forward_hook(lambda *_: calls.append('lm_head')):
        gate.copy_(torch.linspace(-.3, .5, gate.numel()).reshape_as(gate))
        factual, alternative = (model(tokens)['logits'] for tokens in (X, changed))
    assert calls == ([True] * ARCH['depth'] + ['lm_head']) * 2
    assert not torch.equal(factual, native)
    exact(factual[:, :2], alternative[:, :2])


@pytest.mark.parametrize('mode,layers,strength', [('pair', 'all', 1.), ('read', 'late', 0.),
                                                   ('query', 'early', 1.)])
def test_fork_receipt_and_strict_multilayer_reload(tmp_path, monkeypatch, mode, layers, strength):
    torch.manual_seed(1593)
    model, opt = make_model(CFG)
    prime_parent(model, opt)
    inherited_groups, inherited_slots = tuple(opt.param_groups), dict(opt.state)
    inherited_buffers = dict(model.named_buffers())
    store_rng = engine.store_rng
    monkeypatch.setattr(engine, 'make_model', make_model)
    monkeypatch.setattr(engine, 'snapshot', lambda state: state)
    monkeypatch.setattr(engine, 'store_rng', lambda _device: store_rng('cpu'))
    cfg = dict(CFG, e149_balance='aux')
    policy = match.options(mode=mode, layers=layers, strength=strength)
    path = tmp_path / 'final.pt'
    with match.continuation_scope(policy, True):
        fork = base.options('e70a2', 430000, RATE, 'native', 1., 0, 'identity', 0., 'all', True)
        receipt = e99.fork_copy(model, opt, fork, X, None, None)
        indices = read.LAYERS[layers]
        assert receipt['gate_layers'] == list(indices)
        assert receipt['exact_logits'] and receipt['exact_aux_and_loads'] and receipt['exact_rng']
        assert receipt['gate_optimizer_step'] == 0
        width = ARCH['dim'] * (1 if mode == 'query' else 2) + 1
        allocated = len(indices) * ARCH['heads'] * width
        assert receipt['gate_parameters'] == allocated
        assert receipt['effective_gate_parameters'] == (allocated if strength else 0)
        assert all(current is original for current, original in zip(opt.param_groups[:-1], inherited_groups, strict=True))
        assert all(opt.state[p] is slot for p, slot in inherited_slots.items())
        assert dict(model.named_buffers()).keys() == inherited_buffers.keys()
        gates = [model.layers[i].e149_gate for i in indices]
        assert list(map(id, gates)) == list(map(id, opt.param_groups[-1]['params']))
        assert list(map(id, gates)) == list(map(id, model.groups()['router'][-len(gates):]))
        assert all(g.shape == (ARCH['heads'], width) and g not in opt.state and g.count_nonzero() == 0 for g in gates)
        with base.training_scope(fork['e129']):
            stop, _, _ = base.schedule(base.START, True)
            for _ in range(stop - base.START):
                engine.iteration(cfg, model, opt, X, Y, torch.tensor(RATE))
            audit_rate = opt.state[model.lm_head.weight]['step'].item()
            assert audit_rate == stop
            assert all(opt.state[g]['step'].item() == 8 for g in gates)
            assert all(bool(g.grad.count_nonzero()) == bool(strength) for g in gates)
            e99.save_checkpoint(path, model, opt, cfg, fork, stop, None)
            audit = e99.audit_reload(path, u.sha(path), model, opt, X.flip(1), None, fork, None, stop)
            assert audit['exact'] and audit['gate_optimizer_step'] == 8

    digest = u.sha(path)
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match='Invalid E149 family'):
        read.load_checkpoint(path, sha256=digest)
    torch.rand(4)
    restored, restored_opt, saved = match.load_checkpoint(path, sha256=digest)
    exact(torch.get_rng_state(), rng)
    e99.exact_tree(restored(X.flip(1)), model(X.flip(1)))
    e99.exact_tree(restored_opt.state_dict(), opt.state_dict())
    with pytest.raises(AssertionError):
        match.load_checkpoint(path, sha256='wrong')
    key = saved['optimizer']['param_groups'][-1]['params'][-1]
    for field, value in [('step', torch.tensor(7.)), ('exp_avg', torch.zeros(1))]:
        damaged = deepcopy(saved)
        damaged['optimizer']['state'][key][field] = value
        torch.save(damaged, path)
        with pytest.raises(AssertionError):
            match.load_checkpoint(path, sha256=u.sha(path))


def test_cli_policy_snapshot_and_seal(tmp_path, monkeypatch):
    args = match.parse_args(['demo', '--parent', 'e70a2', '--stream-start', '430000', '--lr', '.0004',
                             '--mode', 'roll', '--strength', '0', '--layers', 'fifth', '--pilot'])
    assert vars(args) == dict(tag='demo', parent='e70a2', stream_start=430000, lr=RATE,
                              mode='roll', strength=0., layers='fifth', pilot=True)
    assert match.parse_args(['demo']).layers == 'all'
    for changes in (dict(mode='output'), dict(layers='first'), dict(strength=.5),
                    dict(head='native'), dict(balance='bal'), dict(lb=0.)):
        with pytest.raises(ValueError):
            match.options(**changes)

    def upstream(out):
        (out / 'src').mkdir()
        return {}

    monkeypatch.setattr(base, 'snapshot_code', upstream)
    original = read.options, read.attach, read._install_hooks, read._stage_load, read.KIND, e99.fork_copy
    policy = match.options()
    with match.continuation_scope(policy, True):
        assert base.schedule(base.START, False)[0] == 4096
        code = base.snapshot_code(tmp_path)
        for path, digest in code.items():
            assert u.sha(tmp_path / 'src' / Path(path).name) == digest
        assert {'e149_read.py', 'e159_match.py', 'test_e159_match.py'} <= {Path(path).name for path in code}
        u.seal(tmp_path, dict(kind='v5_e129_continue_pilot', settings=dict(fork=dict(e145=policy))))
    assert (read.options, read.attach, read._install_hooks, read._stage_load, read.KIND, e99.fork_copy) == original
    manifest = u.read(tmp_path / 'manifest.json')
    assert manifest['kind'] == match.KIND + '_pilot'
    assert manifest['settings']['fork']['e145'] == policy
    u.check_files(tmp_path, manifest['files'])
