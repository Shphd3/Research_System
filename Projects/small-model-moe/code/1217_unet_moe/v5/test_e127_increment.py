from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e70_train as e70
import e127_increment as increment
import e127_train as train
import engine
from per_layer import _MoELayer
from test_e70_train import template


WORDS = torch.tensor([[1, 2, 3, 4], [5, 2, 0, 7]])
TARGET = torch.tensor([[2, 3, 4, 8], [2, 0, 7, 9]])
TRACE = ('logits', 'aux', 'loads', 'weights', 'scores', 'values')


def arch():
    return dict(e70.config_for(template(), 2841)['arch'], vocab=16, dim=16, heads=4, hidden=12, span=4)


def pair(mode, value, layers='all', dtype=torch.float64):
    native_arch = arch()
    torch.manual_seed(127)
    native = increment.build(native_arch).to(dtype)
    spec = dict(mode=mode, value=value, layers=layers)
    modified = increment.build(dict(native_arch, e127=spec)).to(dtype)
    modified.load_state_dict(native.state_dict(), strict=True)
    return native, modified


def evaluate(model, bf16=False):
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        out = model(WORDS, trace=True)
        loss = F.cross_entropy(out['logits'].float().flatten(0, 1), TARGET.flatten()) + .01 * out['aux']
    loss.backward()
    return out


def exact(left, right):
    torch.testing.assert_close(left, right, atol=0, rtol=0)


@pytest.mark.parametrize('mode,value', [('identity', 0), ('write', 0), ('rotate', 0), ('lag', 0),
                                       ('route', 0), ('route_rotate', 0), ('scalar', 1), ('route_temp', 1)])
def test_native_path_and_exact_identity(mode, value):
    native, modified = pair(mode, value, 'early')
    assert modified.e127_spec['layer_indices'] == [1, 2, 3]
    assert all(layer.forward.__func__ is not _MoELayer.forward for layer in modified.layers[:3])
    assert all(layer.forward.__func__ is _MoELayer.forward for layer in modified.layers[3:])
    with patch.object(increment, '_increment_forward', wraps=increment._increment_forward) as called:
        expected, actual = evaluate(native), evaluate(modified)
        assert called.call_count == (3 if mode == 'identity' else 0)
    for key in TRACE:
        exact(actual[key], expected[key])
    for (name, param), (other, ref) in zip(modified.named_parameters(), native.named_parameters(), strict=True):
        assert name == other
        exact(param.grad, ref.grad)


def hand_input(x, p, mode, value):
    delta = x - p
    if mode in ('rotate', 'route_rotate'):
        order = (torch.arange(x.shape[-1]) - 97) % x.shape[-1]
        delta = delta[..., order]
    if mode == 'lag':
        shifted = torch.zeros_like(delta)
        shifted[:, 1:] = delta[:, :-1]
        delta = shifted
    if mode == 'scalar':
        return value * x
    if mode == 'route_temp':
        return x / value
    raw = x + value * delta
    return raw / raw.square().sum(-1, keepdim=True).sqrt() * x.square().sum(-1, keepdim=True).sqrt()


@pytest.mark.parametrize('mode,value', [('write', -.4), ('rotate', .6), ('lag', .8), ('scalar', 1.3)])
@pytest.mark.parametrize('bf16', [False, True])
def test_weight_vjp_and_all_other_gradients(mode, value, bf16):
    dtype = torch.float32 if bf16 else torch.float64
    native, modified = pair(mode, value, 'late', dtype=dtype)
    layers = {i: native.layers[i] for i in range(3, 6)}
    weights = {id(layer.expert_w1): i for i, layer in layers.items()}
    h, r, first = {}, {}, {}
    bmm = torch.bmm

    def capture_bmm(x, w):
        out = bmm(x, w)
        if id(w) in weights:
            out.retain_grad()
            first[weights[id(w)]] = out
        return out

    with ExitStack() as stack:
        for i, layer in layers.items():
            def capture_h(_layer, args, i=i):
                h[i] = args[0].detach()

            def capture_r(_proj, _args, result, i=i):
                r[i] = result.detach()

            stack.callback(layer.register_forward_pre_hook(capture_h).remove)
            stack.callback(layer.attn.o_proj.register_forward_hook(capture_r).remove)
        with patch.object(torch, 'bmm', capture_bmm):
            expected = evaluate(native, bf16)
    actual = evaluate(modified, bf16)
    for key in TRACE:
        exact(actual[key], expected[key])
    changed = {f'layers.{i}.expert_w1' for i in layers}
    reference = dict(native.named_parameters())
    for name, param in modified.named_parameters():
        if name not in changed:
            exact(param.grad, reference[name].grad)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        for i, layer in layers.items():
            x, p = layer.norm2(h[i] + r[i]), layer.norm2(h[i])
            dy = first[i].grad
            z = hand_input(x.to(dtype), p.to(dtype), mode, value).to(dy.dtype)
            left = z.flatten(0, 1).to(torch.float64)
            right = dy.to(torch.float64)
            manual = (left[None, :, :, None] * right[:, :, None, :]).sum(dim=1)
            manual = manual.to(dy.dtype).to(dtype)
            got = modified.layers[i].expert_w1.grad
            if bf16:
                torch.testing.assert_close(got, manual, atol=2e-5, rtol=.01)
            else:
                torch.testing.assert_close(got, manual, atol=1e-13, rtol=1e-12)
            assert not torch.equal(got, layer.expert_w1.grad)


@pytest.mark.parametrize('mode,value', [('route', .75), ('route_rotate', -.5), ('route_temp', 1.7)])
def test_route_logits_and_prefix_causality(mode, value):
    native, model = pair(mode, value, 'late')
    layer = model.layers[3]
    inputs, outputs = [], []

    def capture_norm(_mod, _args, out):
        inputs.append(out)

    def capture_layer(_mod, _args, out):
        outputs.append(out)

    with ExitStack() as stack:
        stack.callback(layer.norm2.register_forward_hook(capture_norm).remove)
        stack.callback(layer.register_forward_hook(capture_layer).remove)
        trace = model(WORDS, trace=True)
    x = inputs[0]
    p = inputs[1] if mode != 'route_temp' else x
    z = hand_input(x, p, mode, value)
    scores = z @ layer.router.weight.T
    top = scores.topk(2, dim=-1, sorted=False).indices
    weights = torch.zeros_like(scores).scatter(-1, top, scores.gather(-1, top).softmax(-1))
    loads = (weights != 0).sum((0, 1)).to(scores.dtype) / (2 * WORDS.numel())
    _, aux, actual_loads, actual_weights, actual_scores, _ = outputs[0]
    torch.testing.assert_close(actual_scores, scores, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(actual_weights, weights, atol=1e-13, rtol=1e-13)
    exact(actual_loads, loads)
    torch.testing.assert_close(aux, 4 * (loads * scores.softmax(-1).mean((0, 1))).sum())
    if mode != 'route_temp':
        actual_grad, = torch.autograd.grad(actual_scores.square().sum(), p, retain_graph=True)
        expected_grad, = torch.autograd.grad(scores.square().sum(), p)
        assert actual_grad.norm() > 0
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)
    with torch.no_grad():
        ref = native(WORDS, trace=True)
        exact(trace['scores'][:, :, :3], ref['scores'][:, :, :3])
        changed = WORDS.clone()
        changed[:, 2:] = (changed[:, 2:] + 5) % 16
        alternate = model(changed, trace=True)
        for key in ('logits', 'scores', 'weights'):
            torch.testing.assert_close(trace[key][:, :2], alternate[key][:, :2], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('mode,value', [('write', 1), ('rotate', 1), ('lag', 1), ('scalar', 2)])
def test_inference_calls_native_norm2_once(mode, value):
    native, model = pair(mode, value)
    with torch.no_grad(), patch.object(increment, '_first_projection', side_effect=AssertionError('write during inference')):
        with patch.object(model.layers[0].norm2, 'forward', wraps=model.layers[0].norm2.forward) as norm:
            expected, actual = native(WORDS, trace=True), model(WORDS, trace=True)
        assert norm.call_count == 1
        for key in TRACE:
            exact(actual[key], expected[key])


def test_position_norm_degenerate_direction_and_document_local_lag():
    x = torch.tensor([[[1., 2.], [2., 1.]], [[3., 1.], [0., 0.]]], dtype=torch.float64)
    p = torch.tensor([[[2., 4.], [0., 1.]], [[0., 1.], [0., 0.]]], dtype=torch.float64)
    z = increment.increment_input(x, p, 1., 'route')
    exact(z[0, 0], x[0, 0])
    exact(z[1, 1], x[1, 1])
    near = increment.increment_input(torch.ones(1, 1, 2), torch.full((1, 1, 2), 5e-9), -1., 'route')
    exact(near, torch.ones_like(near))
    torch.testing.assert_close(z.norm(dim=-1), x.norm(dim=-1))
    lag = increment.increment_input(x, p, .5, 'lag')
    exact(lag[:, 0], x[:, 0])
    p_future = p.clone()
    p_future[:, 1] += 7
    exact(increment.increment_input(x, p_future, .5, 'lag'), lag)
    half = increment.increment_input(x.half(), p.half(), .5, 'rotate')
    assert half.dtype == torch.float32
    torch.testing.assert_close(half.norm(dim=-1), x.float().norm(dim=-1))


@pytest.mark.parametrize('mode,value,layers', [('bad', 0, 'all'), ('identity', 1, 'all'),
                                              ('write', -1.1, 'all'), ('route', 3.1, 'late'),
                                              ('scalar', 0, 'all'), ('route_temp', -1, 'all'),
                                              ('lag', float('nan'), 'all'), ('rotate', 1, 'middle')])
def test_invalid_spec(mode, value, layers):
    with pytest.raises(ValueError):
        increment.validate_spec(mode=mode, value=value, layers=layers)


def test_builder_rejects_incompatible_architecture():
    wrapped = dict(arch(), e127=dict(mode='identity', value=0, layers='all'))
    with pytest.raises(TypeError):
        engine.build(wrapped)
    with pytest.raises(ValueError):
        increment.build(dict(wrapped, topk=1))
    with pytest.raises(TypeError):
        increment.build(dict(wrapped, e127=dict(mode='identity', value=0)))


@pytest.mark.parametrize('fail', [False, True])
def test_e70_snapshot_receipt_and_scope(tmp_path, monkeypatch, fail):
    sealed = []
    monkeypatch.setattr(train.u, 'seal', lambda out, meta: sealed.append((out, meta)))
    original = (e70.config_for, e70.snapshot, engine.build, train.u.seal)
    spec = dict(mode='route', value=.5, layers='late')
    command = ['python', '-u', 'v5/e127_train.py', 'trial']

    def native_run(tag, seed):
        assert (tag, seed) == ('trial', 2841)
        cfg = e70.config_for(template(), seed)
        assert cfg['lr'] == .001 and cfg['arch']['e127'] == spec
        assert cfg['e70_protocol'] == original[0](template(), seed)['e70_protocol']
        assert engine.build is increment.build
        code = e70.snapshot(tmp_path, train.u, (engine,))
        assert {name.rsplit('/', 1)[-1] for name in code} == {
            'e70_train.py', 'test_e70_train.py', 'engine.py', 'e125_route.py',
            'e127_increment.py', 'e127_train.py', 'test_e127_increment.py',
        }
        for path, digest in code.items():
            name = path.rsplit('/', 1)[-1]
            assert train.u.sha(tmp_path / 'src' / name) == digest
        if fail:
            raise RuntimeError('probe')
        train.u.seal(tmp_path, dict(kind='v5_e70_train', command=command, config=cfg, code=code))
        return tmp_path

    monkeypatch.setattr(e70, 'run', native_run)
    args = dict(seed=2841, lr=.001, **spec)
    if fail:
        with pytest.raises(RuntimeError, match='probe'):
            train.run('trial', **args)
        assert sealed == []
    else:
        assert train.run('trial', **args) == tmp_path
        (out, receipt), = sealed
        assert out == tmp_path and receipt['kind'] == 'v5_e127_train'
        assert receipt['settings'] == train.u.read(tmp_path / 'settings.json')
        assert receipt['settings'] == dict(command=command, seed=2841, lr=.001, e127=spec,
                                           layer_indices=[4, 5, 6], total_steps=2048)
    assert (e70.config_for, e70.snapshot, engine.build, train.u.seal) == original
