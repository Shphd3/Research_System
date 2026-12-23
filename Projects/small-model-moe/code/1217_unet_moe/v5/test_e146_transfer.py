import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

import e146_transfer as transfer
from test_e145_stage import CFG, RATE, X, Y, exact, make_model, prime_parent


stage = transfer.stage
engine = stage.engine


def policy(**kwargs):
    return transfer.options(**dict({'width': 8}, **kwargs))


def loss(model, x=X, y=Y):
    out = model(x)
    return F.cross_entropy(out['logits'].flatten(0, 1), y.flatten()) + .01 * out['aux']


@pytest.mark.parametrize('mode', transfer.MODES)
def test_folded_read_and_write_formulas(mode):
    rng = torch.Generator().manual_seed(146)
    x, router, read = (torch.randn(shape, generator=rng, dtype=torch.float64)
                       for shape in ((2, 3, 4), (4, 4), (4, 4)))
    proj = torch.eye(4, dtype=torch.float64)[:, :2]
    write = torch.randn(4, 2, generator=rng, dtype=torch.float64).requires_grad_()
    table = torch.randn(2, 4, generator=rng, dtype=torch.float64)
    x.requires_grad_()
    read.requires_grad_()
    memory = math.sqrt(4) * proj.T if mode == 'static' else table / (table.square().mean() + 1.e-12).sqrt()
    chosen_write = router @ proj if mode == 'nowrite' else write
    if mode == 'nowrite':
        chosen_write = chosen_write / chosen_write.norm(dim=-1, keepdim=True)
    directions = transfer.folded_directions(write, router, proj, table, mode)
    torch.testing.assert_close(directions, chosen_write @ memory / math.sqrt(2), atol=1.e-14, rtol=1.e-14)
    weights = transfer.read_weights(x, read, router, mode)
    expected = (x.detach() @ (router + read).T).softmax(-1) - .25
    if mode == 'unconditional':
        expected = x.new_tensor([.75, -.25, -.25, -.25]).expand_as(weights)
    exact(weights, expected)
    (weights @ directions).square().sum().backward()
    assert x.grad is None
    assert (read.grad.count_nonzero() == 0) == (mode == 'unconditional')
    assert (write.grad.count_nonzero() == 0) == (mode == 'nowrite')


@pytest.mark.parametrize('mode', ['transfer', 'raw', 'mismatch', 'static'])
def test_written_covariance_and_document_swap(mode):
    x = torch.tensor([[[1., 2.], [3., 4.]], [[5., 1.], [-1., 2.]]])
    grad = torch.tensor([[[.5, 2.], [-1., 3.]], [[4., -2.], [1., 4.]]])
    proj = torch.tensor([[.6], [.8]])
    table = torch.ones(1, 2)
    steps = torch.tensor(3)
    z = x.flatten(0, 1) @ proj
    if mode != 'raw':
        z = z - z.mean(0)
    docs = grad.flip(0) if mode == 'mismatch' else grad
    covariance = sum(-z[i, :, None] * row for i, row in enumerate(docs.flatten(0, 1)))
    expected = .5 * (table + covariance / (covariance.square().mean() + 1.e-12).sqrt())
    transfer.write_history(x, grad, proj, table, steps, mode=mode, decay=.5)
    torch.testing.assert_close(table, torch.ones_like(table) if mode == 'static' else expected)
    assert steps.item() == 4
    if mode == 'mismatch':
        ordinary = torch.ones_like(table)
        transfer.write_history(x, grad, proj, ordinary, torch.tensor(3), mode='transfer', decay=.5)
        assert not torch.equal(table, ordinary)


@pytest.mark.parametrize('site', transfer.SITES)
@pytest.mark.parametrize('mode', transfer.MODES)
def test_attach_zero_gate_keeps_forward_and_base_gradients(site, mode):
    torch.manual_seed(146)
    model, opt = make_model(CFG)
    rng = torch.get_rng_state()
    native = dict(model.named_parameters())
    inherited_groups = tuple(opt.param_groups)
    expected = model(X, trace=True)
    (expected['logits'].square().mean() + expected['aux']).backward()
    grads = {key: value.grad.clone() for key, value in native.items()}
    opt.zero_grad(set_to_none=True)
    extra, = transfer.attach(model, opt, policy(site=site, mode=mode))
    layer = model.layers[4]
    exact(torch.get_rng_state(), rng)
    assert tuple(name for name, _ in model.named_parameters() if name in native) == tuple(native)
    assert all(model.get_parameter(name) is param for name, param in native.items())
    assert all(current is original for current, original in zip(opt.param_groups[:-1], inherited_groups, strict=True))
    assert opt.param_groups[-1]['params'][0] is extra and extra not in opt.state
    exact(layer.e146_router, layer.router.weight)
    assert layer.e146_router.data_ptr() != layer.router.weight.data_ptr()
    projection = layer.e146_projection
    torch.testing.assert_close(projection.T @ projection, torch.eye(8), atol=5.e-7, rtol=5.e-7)
    actual = model(X, trace=True)
    stage.e99.exact_tree(actual, expected)
    assert layer.e146_steps.item() == 0 and layer.e146_table.count_nonzero() == 0
    (actual['logits'].square().mean() + actual['aux']).backward()
    for key, value in native.items():
        exact(value.grad, grads[key])
    assert extra.grad is not None and layer.e146_steps.item() == 1
    assert (layer.e146_table.count_nonzero() == 0) == (mode == 'static')
    table = layer.e146_table.clone()
    with torch.no_grad():
        model(X)
    loss(model.eval()).backward()
    exact(layer.e146_table, table)
    assert layer.e146_steps.item() == 1


def test_second_document_gradient_uses_previous_table():
    torch.manual_seed(1461)
    model, opt = make_model(CFG)
    gate, = transfer.attach(model, opt, policy(decay=.5, strength=1.25))
    layer = model.layers[4]
    loss(model).backward()
    previous = layer.e146_table.clone()
    assert previous.count_nonzero() > 0
    opt.zero_grad(set_to_none=True)
    next_x = X.flip(1)
    next_y = (next_x + 2) % CFG['arch']['vocab']
    captured = {}

    def capture(_module, args, result):
        captured['x'] = args[0].detach()

        def save_grad(grad):
            captured['grad'] = grad.detach()

        result.register_hook(save_grad)

    with layer.attn.k_proj.register_forward_hook(capture):
        next_loss = loss(model, next_x, next_y)
        exact(layer.e146_table, previous)
        next_loss.backward()
    local_x, grad = captured['x'], captured['grad']
    norm = (previous.square().mean() + 1.e-12).sqrt()
    read = (local_x @ layer.e146_router.T).softmax(-1) - .25
    expected = 1.25 * (read.flatten(0, 1).T @ grad.flatten(0, 1)) @ (previous / norm).T / math.sqrt(8)
    torch.testing.assert_close(gate.grad[:, 8:], expected, atol=5.e-8, rtol=2.e-6)
    assert expected.count_nonzero() > 0
    exact(gate.grad[:, :8], torch.zeros_like(gate.grad[:, :8]))
    assert layer.e146_steps.item() == 2 and not torch.equal(layer.e146_table, previous)


@pytest.mark.parametrize('site', transfer.SITES)
def test_active_correction_is_prefix_causal_and_label_free(site):
    torch.manual_seed(1462)
    model, opt = make_model(CFG)
    gate, = transfer.attach(model, opt, policy(site=site))
    layer = model.layers[4]
    changed = X.clone()
    changed[:, 2:] = 12
    with torch.no_grad():
        model.eval()
        native = model(X)['logits']
        layer.e146_table.copy_(torch.arange(64.).reshape(8, 8) - 15.)
        gate.copy_(torch.linspace(-.2, .3, gate.numel()).reshape_as(gate))
        expected = model(X)['logits']
        actual = model(changed)['logits']
        assert not torch.equal(expected, native)
        exact(actual[:, :2], expected[:, :2])
        exact(model.train()(X)['logits'], expected)
        assert layer.e146_steps.item() == 0


def test_omit_exact_inherited_optimizer_trajectory():
    torch.manual_seed(1463)
    native, native_opt = make_model(CFG)
    torch.manual_seed(1463)
    model, opt = make_model(CFG)
    prime_parent(native, native_opt)
    prime_parent(model, opt)
    gate, = transfer.attach(model, opt, policy(mode='omit'))
    rate = torch.tensor(RATE)
    for x in (X, X.flip(1), X.flip(0)):
        y = (x + 1) % CFG['arch']['vocab']
        expected = engine.iteration(CFG, native, native_opt, x, y, rate)
        actual = stage.gate_iteration(CFG, model, opt, x, y, rate)
        exact(actual, expected)
        for name, param in native.named_parameters():
            exact(model.get_parameter(name), param)
            exact(model.get_parameter(name).grad, param.grad)
        state = opt.state_dict()
        new_group = state['param_groups'].pop()
        for key in new_group['params']:
            del state['state'][key]
        stage.e99.exact_tree(state, native_opt.state_dict())
    exact(gate, torch.zeros_like(gate))
    assert model.layers[4].e146_steps.item() == 3 and opt.state[gate]['step'].item() == 3


@pytest.mark.parametrize('mode', ['transfer', 'static'])
def test_e145_training_hooks_and_independent_checkpoint_reload(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(engine, 'make_model', make_model)
    monkeypatch.setattr(engine, 'snapshot', lambda state: state)
    store_rng = engine.store_rng
    monkeypatch.setattr(engine, 'store_rng', lambda _device: store_rng('cpu'))
    model, opt = make_model(CFG)
    prime_parent(model, opt)
    settings = policy(mode=mode)
    path = tmp_path / 'final.pt'
    with transfer.continuation_scope(settings, True):
        fork = transfer.base.options('e70a2', 430000, RATE, 'native', 1., 0, 'identity', 0., 'all', True)
        transfer.e99.fork_copy(model, opt, fork, X, None, None)
        assert model.layers[4].e146_steps.item() == 0
        with transfer.base.training_scope(fork['e129']):
            stop = transfer.base.schedule(fork['start'], True)[0]
            assert engine.iteration is stage.gate_iteration
            for _ in range(stop - fork['start']):
                engine.iteration(CFG, model, opt, X, Y, torch.tensor(RATE))
            transfer.e99.save_checkpoint(path, model, opt, CFG, fork, stop, None)
            audit = transfer.e99.audit_reload(path, transfer.u.sha(path), model, opt,
                                              X.flip(1), None, fork, None, stop)
            assert audit['exact'] and audit['gate_optimizer_step'] == 8
    digest = transfer.u.sha(path)
    before = torch.get_rng_state()
    with pytest.raises(TypeError, match="unexpected keyword argument 'decay'"):
        stage.load_checkpoint(path, sha256=digest)
    exact(torch.get_rng_state(), before)
    torch.rand(4)
    assert not torch.equal(torch.get_rng_state(), before)
    restored, restored_opt, saved = transfer.load_checkpoint(path, sha256=digest)
    exact(saved['rng'][0], before)
    exact(torch.get_rng_state(), before)
    stage.e99.exact_tree(restored(X.flip(1)), model(X.flip(1)))
    stage.e99.exact_tree(restored_opt.state_dict(), opt.state_dict())
    for name, value in model.state_dict().items():
        exact(restored.state_dict()[name], value)
    assert not torch.equal(restored.layers[4].e146_router, restored.layers[4].router.weight)
    saved['model']['layers.4.e146_steps'].sub_(1)
    torch.save(saved, path)
    with pytest.raises(AssertionError):
        transfer.load_checkpoint(path, sha256=transfer.u.sha(path))


def test_cli_layer_sets_width_and_seal(tmp_path, monkeypatch):
    assert vars(transfer.parse_args(['demo', '--parent', 'e70a2'])) == dict(
        tag='demo', parent='e70a2', stream_start=430000, lr=RATE, head='native', mode='transfer',
        site='k', layers='fifth', strength=1., decay=.9375, width=32, pilot=False)
    for mode in transfer.MODES:
        args = transfer.parse_args(['demo', '--parent', 'e70b', '--head', 'beta', '--mode', mode,
                                    '--site', 'ffn', '--layers', 'all', '--width', '8', '--pilot'])
        assert (args.head, args.mode, args.site, args.layers, args.width, args.pilot) == (
            'beta', mode, 'ffn', 'all', 8, True)
    for layers, expected in [('fifth', (4,)), ('all', tuple(range(6))), ('late', (3, 4, 5)),
                             ('first', (0,)), ('last', (5,))]:
        assert transfer.layer_indices(policy(layers=layers)) == expected
    for bad in ({'strength': 17.}, {'decay': 1.}, {'width': 12}, {'version': 2}):
        with pytest.raises(ValueError):
            policy(**bad)
    model, opt = make_model(CFG)
    with pytest.raises(ValueError):
        transfer.attach(model, opt, policy(width=16))

    def mock_snapshot(out):
        (out / 'src').mkdir()
        return {}

    monkeypatch.setattr(transfer.base, 'snapshot_code', mock_snapshot)
    settings = policy(head='beta')
    with transfer.continuation_scope(settings, True):
        hashes = transfer.base.snapshot_code(tmp_path)
        assert {'e145_stage.py', 'e146_transfer.py', 'test_e146_transfer.py'} <= {Path(path).name for path in hashes}
        for path, digest in hashes.items():
            assert transfer.u.sha(tmp_path / 'src' / Path(path).name) == digest
        transfer.u.seal(tmp_path, dict(kind='v5_e129_continue_pilot', settings=dict(fork=dict(e145=settings))))
    manifest = transfer.u.read(tmp_path / 'manifest.json')
    assert manifest['kind'] == 'v5_e146_transfer_pilot'
    assert manifest['settings']['fork']['e145'] == settings
    transfer.u.check_files(tmp_path, manifest['files'])
