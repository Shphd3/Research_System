from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

import e149_read as read
from test_e145_stage import ARCH, CFG, RATE, X, Y, exact, make_model, prime_parent


base, e99, engine, stage, u = read.base, read.e99, read.engine, read.stage, read.u


@pytest.mark.parametrize('mode', read.MODES[1:])
def test_read_formula_and_gradients(mode):
    rng = torch.Generator().manual_seed(149)
    x, v, z, upstream = [torch.randn(2, 3, 4, generator=rng, dtype=torch.float64)
                         for _ in range(4)]
    for tensor in (x, v, z):
        tensor.requires_grad_()
    gate = torch.randn(2, 5, generator=rng, dtype=torch.float64, requires_grad=True)
    got = read.read_correction(x, v, z, gate, mode=mode, strength=1.)
    zh, vh, grad = (t.reshape(2, 3, 2, 2) for t in (z, v, upstream))
    bias = gate[:, -1]
    score = bias.expand(2, 3, 2) if mode == 'static' else x @ gate[:, :-1].T + bias
    alpha = score.tanh()
    direction = {'output': zh, 'local': vh, 'delta': zh - vh, 'static': zh - vh}[mode]
    torch.testing.assert_close(got, (zh + alpha[..., None] * direction).reshape_as(z),
                               atol=1.e-14, rtol=1.e-14)
    dx, dv, dz, dg = torch.autograd.grad(got, (x, v, z, gate), upstream, allow_unused=True)
    assert dx is None
    expected_z = grad if mode == 'local' else grad + alpha[..., None] * grad
    torch.testing.assert_close(dz, expected_z.reshape_as(z), atol=1.e-14, rtol=1.e-14)
    if mode == 'output':
        assert dv is None
    else:
        sign = 1 if mode == 'local' else -1
        torch.testing.assert_close(dv, (sign * alpha[..., None] * grad).reshape_as(v),
                                   atol=1.e-14, rtol=1.e-14)
    dscore = (grad * direction).sum(-1) * (1. - alpha.square())
    dw = (torch.zeros_like(gate[:, :-1]) if mode == 'static' else
          dscore.flatten(0, 1).T @ x.flatten(0, 1))
    expected_gate = torch.cat((dw, dscore.sum((0, 1)).unsqueeze(-1)), dim=-1)
    torch.testing.assert_close(dg, expected_gate, atol=1.e-14, rtol=1.e-14)
    assert dg[:, -1].count_nonzero() > 0
    if mode == 'static':
        exact(dg[:, :-1], dw)


@pytest.mark.parametrize('mode', read.MODES[1:])
def test_bf16_rounds_gate_before_multiply(mode):
    x = torch.tensor([[[.123, .371, -.445, .892]]])
    v = torch.tensor([[[.72, -.1, -.15, .69]]], dtype=torch.bfloat16)
    z = torch.tensor([[[-.6, .45, .88, -.19]]], dtype=torch.bfloat16)
    gate = torch.arange(10, dtype=torch.float32).reshape(2, 5) / 7 - .4
    score = gate[:, -1] if mode == 'static' else F.linear(x, gate[:, :-1], gate[:, -1])
    alpha = score.tanh().to(z.dtype).unsqueeze(-1)
    zh, vh = z.unflatten(-1, (2, 2)), v.unflatten(-1, (2, 2))
    direction = {'output': zh, 'local': vh, 'delta': zh - vh, 'static': zh - vh}[mode]
    expected = (zh + alpha * direction).flatten(-2)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        got = read.read_correction(x, v, z, gate, mode=mode, strength=1.)
    exact(got, expected)


@pytest.mark.parametrize('layers,selected', [('all', (0, 1, 2, 3, 4, 5)), ('early', (0, 1, 2)),
                                             ('late', (3, 4, 5)), ('fifth', (4,))])
def test_attachment_layout(layers, selected):
    model, opt = make_model(CFG)
    prime_parent(model, opt)
    inherited = dict(model.named_parameters())
    groups = tuple(opt.param_groups)
    slots = dict(opt.state)
    rng = torch.get_rng_state()
    gates = read.attach(model, opt, read.options(layers=layers))
    exact(torch.get_rng_state(), rng)
    assert read.layer_indices(read.options(mode='native', layers=layers)) == ()
    assert len(gates) == len(selected)
    assert [name for name, p in model.named_parameters() if name in inherited] == list(inherited)
    assert all(model.get_parameter(name) is p and opt.state[p] is slots[p] for name, p in inherited.items())
    assert all(actual is old for actual, old in zip(opt.param_groups[:-1], groups, strict=True))
    assert [id(p) for p in opt.param_groups[-1]['params']] == [id(p) for p in gates]
    for idx, layer in enumerate(model.layers):
        assert bool(layer.attn.v_proj._forward_hooks) == (idx in selected)
        assert bool(layer.attn.o_proj._forward_pre_hooks) == (idx in selected)
    for idx, gate in zip(selected, gates, strict=True):
        assert model.layers[idx].e149_gate is gate and gate not in opt.state
        assert gate.shape == (ARCH['heads'], ARCH['dim'] + 1)
        exact(gate, torch.zeros_like(gate))


@pytest.mark.parametrize('mode', read.MODES[1:])
def test_zero_gate_preserves_bf16_forward_and_parent_gradients(mode):
    torch.manual_seed(1491)
    model, opt = make_model(CFG)
    inherited = dict(model.named_parameters())

    def forward():
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out = model(X)
            loss = F.cross_entropy(out['logits'].flatten(0, 1), Y.flatten()) + .01 * out['aux']
        loss.backward()
        return out

    expected = forward()
    grads = {name: p.grad.clone() for name, p in inherited.items()}
    opt.zero_grad(set_to_none=True)
    gate, = read.attach(model, opt, read.options(mode=mode, layers='fifth'))
    e99.exact_tree(forward(), expected)
    for name, p in inherited.items():
        exact(p.grad, grads[name])
    assert gate.grad.count_nonzero() > 0


def test_active_hooks_use_one_attention_per_layer_and_release_each_forward(monkeypatch):
    torch.manual_seed(1492)
    model, opt = make_model(CFG)
    model.double()
    with torch.no_grad():
        native = model(X, trace=True)
    gate, = read.attach(model, opt, read.options(layers='fifth'))
    calls = []
    attention = F.scaled_dot_product_attention

    def sdpa(*args, **kwargs):
        calls.append(kwargs['is_causal'])
        return attention(*args, **kwargs)

    monkeypatch.setattr(F, 'scaled_dot_product_attention', sdpa)
    changed = X.clone()
    changed[:, 2:] = 12
    with torch.no_grad():
        gate.copy_(torch.linspace(-.3, .5, gate.numel(), dtype=gate.dtype).reshape_as(gate))
        model.eval()
        first = model(X, trace=True)
        alternate = model(changed, trace=True)
        model.train()
        second = model(X, trace=True)
        single = model(X[:1])
    assert calls == [True] * (4 * ARCH['depth'])
    assert not torch.equal(first['logits'], native['logits'])
    exact(first['values'][:, :, :5], native['values'][:, :, :5])
    exact(first['logits'][:, :2], alternate['logits'][:, :2])
    e99.exact_tree(first, second)
    torch.testing.assert_close(single['logits'], first['logits'][:1], atol=1.e-13, rtol=1.e-13)


def test_zero_strength_preserves_inherited_optimizer_trajectory():
    torch.manual_seed(1493)
    native, native_opt = make_model(CFG)
    torch.manual_seed(1493)
    model, opt = make_model(CFG)
    prime_parent(native, native_opt)
    prime_parent(model, opt)
    gates = read.attach(model, opt, read.options(strength=0., layers='all'))
    with torch.no_grad():
        for gate in gates:
            gate.fill_(.25)
    rate = torch.tensor(RATE)
    cfg = dict(CFG, bf16=True)
    for x in (X, X.flip(1), X.flip(0)):
        y = (x + 1) % ARCH['vocab']
        exact(stage.gate_iteration(cfg, model, opt, x, y, rate),
              engine.iteration(cfg, native, native_opt, x, y, rate))
        for name, p in native.named_parameters():
            exact(model.get_parameter(name), p)
            exact(model.get_parameter(name).grad, p.grad)
        state = opt.state_dict()
        for key in state['param_groups'].pop()['params']:
            del state['state'][key]
        e99.exact_tree(state, native_opt.state_dict())
    for gate in gates:
        exact(gate.grad, torch.zeros_like(gate))
        assert opt.state[gate]['step'].item() == 3


@pytest.mark.parametrize('mode,balance,head', [('native', 'aux', 'native'), ('native', 'bal', 'beta'),
                                               ('delta', 'none', 'native'), ('static', 'bal', 'native')])
def test_training_entry_parent_load_and_independent_reload(tmp_path, monkeypatch, mode, balance, head):
    torch.manual_seed(1494)
    parent_cfg = dict(CFG, registry=dict(
        balance=dict(coefficient=.01, selection_bias_step=0., target=.25), source='fixture'))
    model, opt = make_model(parent_cfg)
    prime_parent(model, opt)
    parent_path, final = tmp_path / 'parent.pt', tmp_path / 'final.pt'
    torch.save(dict(config=parent_cfg, model=model.state_dict(), optimizer=opt.state_dict()), parent_path)
    fingerprint = engine.fingerprint(model)
    before_load = engine.load_state
    before_copy = e99.fork_copy
    native_step = engine.iteration
    store_rng = engine.store_rng
    monkeypatch.setattr(engine, 'make_model', make_model)
    monkeypatch.setattr(engine, 'snapshot', lambda state: state)
    monkeypatch.setattr(engine, 'store_rng', lambda _device: store_rng('cpu'))
    monkeypatch.setattr(base, 'open_inputs', lambda parent, start: (parent_cfg, parent_path, fingerprint))

    def parent_load(cfg, path, m, optimizer):
        assert cfg is parent_cfg and path == parent_path and m.balance == 'aux'
        assert 'balance_bias' not in m.state_dict()
        assert all(not hasattr(layer, 'e149_gate') for layer in m.layers)
        saved = torch.load(path, map_location='cpu', weights_only=False)
        assert saved['config'] == cfg
        m.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        return base.START, base.START * e99.TOKENS_PER_STEP

    monkeypatch.setattr(engine, 'load_state', parent_load)
    lb = .001 if balance == 'aux' else 0.
    expected_registry = dict(balance=dict(coefficient=lb, selection_bias_step=.001 if balance == 'bal' else 0.,
                                          target=.25), source='fixture')

    def fake_run(tag, *, parent, stream_start, lr, mode, gain, delay, gate, pilot):
        assert (tag, parent, stream_start, lr, mode, gain, delay, gate, pilot) == (
            'demo', 'e70a2', 430000, RATE, 'native', 1., 0, 'identity', True)
        cfg, checkpoint, expected_fp = base.open_inputs(parent, stream_start)
        assert cfg == dict(CFG, lb=lb, e149_balance=balance, registry=expected_registry)
        assert cfg['arch'] == ARCH
        assert parent_cfg == dict(CFG, registry=dict(
            balance=dict(coefficient=.01, selection_bias_step=0., target=.25), source='fixture'))
        assert engine.load_state(cfg, checkpoint, model, opt) == (base.START, base.START * e99.TOKENS_PER_STEP)
        assert engine.fingerprint(model) == expected_fp
        fork = base.options(parent, stream_start, lr, mode, gain, delay, gate, 0., 'all', pilot)
        gate_mode = fork['e145']['gate']['mode']
        assert fork['e145'] == read.options(head, mode=gate_mode, balance=balance, lb=lb, layers='fifth')
        receipt = e99.fork_copy(model, opt, fork, X, None, None)
        assert receipt['exact_logits'] and receipt['exact_aux_and_loads']
        assert receipt['effective_gate_parameters'] == {
            'native': 0, 'static': ARCH['heads'], 'delta': ARCH['heads'] * (ARCH['dim'] + 1),
        }[gate_mode]
        assert model.balance == ('bal' if balance == 'bal' else 'aux')
        if balance == 'bal':
            exact(model.balance_bias, torch.zeros(6, 4))
        else:
            assert 'balance_bias' not in model.state_dict()
        if gate_mode == 'native':
            assert all(not layer.attn.v_proj._forward_hooks and not layer.attn.o_proj._forward_pre_hooks
                       for layer in model.layers)
        stop, _, _ = base.schedule(base.START, pilot)
        with base.training_scope(fork['e129']):
            assert e99.load_checkpoint is read._load_checked
            if head == 'native':
                assert engine.iteration is (native_step if gate_mode == 'native' else stage.gate_iteration)
            else:
                assert engine.iteration is not native_step
            for _ in range(stop - base.START):
                if balance == 'bal':
                    before = model.balance_bias.clone()
                stats = engine.iteration(cfg, model, opt, X, Y, torch.tensor(lr))
                exact(stats[3], stats[0] + lb * stats[1])
                if balance == 'bal':
                    loads = stats[4:].reshape(6, 4)
                    before.add_(.001 * (.25 - loads).sign())
                    before.sub_(before.mean(-1, keepdim=True))
                    exact(model.balance_bias, before)
            if balance == 'bal':
                assert model.balance_bias.count_nonzero() > 0
            e99.save_checkpoint(final, model, opt, cfg, fork, stop, None)
            return e99.audit_reload(final, u.sha(final), model, opt, X.flip(1), None, fork, None, stop)

    monkeypatch.setattr(base, 'run', fake_run)
    receipt = read.run('demo', mode=mode, balance=balance, lb=lb, head=head, layers='fifth', pilot=True)
    assert receipt['exact'] and receipt['inherited_optimizer_step'] == base.START + 8
    assert receipt['gate_optimizer_step'] == (None if mode == 'native' else 8)
    assert engine.load_state is parent_load and engine.load_state is not before_load
    assert e99.fork_copy is before_copy and engine.iteration is native_step
    digest, rng = u.sha(final), torch.get_rng_state()
    with pytest.raises(TypeError, match="unexpected keyword argument 'balance'"):
        stage.load_checkpoint(final, sha256=digest)
    exact(torch.get_rng_state(), rng)
    torch.rand(4)
    restored, restored_opt, saved = read.load_checkpoint(final, sha256=digest)
    exact(torch.get_rng_state(), rng)
    assert saved['config']['registry'] == expected_registry
    e99.exact_tree(restored.state_dict(), model.state_dict())
    e99.exact_tree(restored_opt.state_dict(), opt.state_dict())
    e99.exact_tree(restored(X.flip(1)), model(X.flip(1)))
    with pytest.raises(AssertionError):
        read.load_checkpoint(final, sha256='wrong')
    bad_registry_path = tmp_path / 'bad_registry.pt'
    for field in ('coefficient', 'selection_bias_step'):
        wrong_balance = dict(expected_registry['balance'], **{field: .03})
        wrong_cfg = dict(saved['config'], registry=dict(expected_registry, balance=wrong_balance))
        torch.save(dict(saved, config=wrong_cfg), bad_registry_path)
        with pytest.raises(AssertionError, match='E149 registry balance does not match the saved policy'):
            read.load_checkpoint(bad_registry_path, sha256=u.sha(bad_registry_path))
    key = saved['optimizer']['param_groups'][-1]['params'][0]
    saved['optimizer']['state'][key]['step'].add_(1)
    torch.save(saved, final)
    with pytest.raises(AssertionError):
        read.load_checkpoint(final, sha256=u.sha(final))


def test_cli_snapshot_and_seal(tmp_path, monkeypatch):
    assert vars(read.parse_args(['demo'])) == dict(tag='demo', parent='e70a2', stream_start=430000,
        lr=RATE, head='beta', mode='delta', balance='aux', lb=.01, layers='all', strength=1., pilot=False)
    cli = read.parse_args(['demo', '--parent', 'e70b', '--mode', 'native', '--balance', 'bal', '--lb', '0',
                           '--layers', 'early', '--strength', '0', '--pilot'])
    assert (cli.parent, cli.mode, cli.balance, cli.lb, cli.layers, cli.strength, cli.pilot) == (
        'e70b', 'native', 'bal', 0., 'early', 0., True)
    for args in (['--balance', 'none'], ['--lb', '0'], ['--lb', '.02'], ['--strength', '.5'], ['--layers', 'last']):
        with pytest.raises(SystemExit):
            read.parse_args(['demo', *args])
    for kwargs in (dict(balance='bal'), dict(lb=0.), dict(strength=2.), dict(head='floor')):
        with pytest.raises(ValueError):
            read.options(**kwargs)

    def upstream_snapshot(out):
        (out / 'src').mkdir()
        return {}

    monkeypatch.setattr(base, 'snapshot_code', upstream_snapshot)
    settings = read.options()
    with read.continuation_scope(settings, True):
        code = base.snapshot_code(tmp_path)
        assert {'e145_stage.py', 'test_e145_stage.py', 'e149_read.py', 'test_e149_read.py'} <= {
            Path(path).name for path in code}
        for path, digest in code.items():
            assert u.sha(tmp_path / 'src' / Path(path).name) == digest
        u.seal(tmp_path, dict(kind='v5_e129_continue_pilot', settings=dict(fork=dict(e145=settings))))
    manifest = u.read(tmp_path / 'manifest.json')
    assert manifest['kind'] == 'v5_e149_read_pilot' and manifest['settings']['fork']['e145'] == settings
    u.check_files(tmp_path, manifest['files'])
