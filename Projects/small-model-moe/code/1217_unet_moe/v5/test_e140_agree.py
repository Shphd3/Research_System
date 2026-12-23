import math

import pytest
import torch
import torch.nn.functional as F

import e140_agree as agree
import e140_train as train
import engine
from per_layer import _MoELayer
from test_e70_train import template


ARCH = dict(engine='per_layer', vocab=24, dim=8, hidden=12, heads=2, span=6,
            experts=4, depth=6, balance='aux', rotary=True)
X = torch.tensor([[1, 2, 3, 4, 5, 6], [2, 3, 4, 6, 7, 9]])
Y = (X + 1) % ARCH['vocab']


def exact(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def build(dtype=torch.float64, **options):
    torch.manual_seed(140)
    return agree.build(dict(ARCH, e140=agree.options(**options))).to(dtype=dtype)


def set_gates(model):
    with torch.no_grad():
        for idx in model.e140_layers:
            gate = model.layers[idx].e140_gate
            gate.copy_(torch.linspace(-.8, .7, gate.numel(), dtype=gate.dtype).reshape_as(gate))


def backward(model, out):
    loss = F.cross_entropy(out['logits'].flatten(0, 1), Y.flatten()) + .01 * out['aux']
    loss.backward()


@pytest.mark.parametrize('mode', agree.MODES[1:])
def test_pair_formula_exchange_and_detached_features(mode):
    dtype = torch.float64
    x = torch.tensor([2., -1., 3., 1.], dtype=dtype, requires_grad=True)
    pair = torch.tensor([[1., 0., 3., 2.], [3., 2., 1., 0.]], dtype=dtype, requires_grad=True)
    logits = torch.tensor([1., -1.], dtype=dtype, requires_grad=True)
    gate = torch.tensor([[1., 2., -1., 1.], [-2., 1., 3., .5]], dtype=dtype, requires_grad=True)

    def norm(z):
        length = math.sqrt(sum(a * a for a in z) / len(z) + 1.e-6)
        return [a / length for a in z]

    r = norm(x.tolist())
    a, b = pair.tolist()
    d = [(ai - bi) / 2 for ai, bi in zip(a, b, strict=True)]
    c = norm([(ai + bi) / 2 for ai, bi in zip(a, b, strict=True)])
    u, v = gate.tolist()
    if mode != 'raw':
        d = norm(d)
    if mode == 'roll':
        d = d[2:] + d[:2]
    if mode == 'prefix':
        terms = [rj * uj + (rj ** 2 - 1.) * vj for rj, uj, vj in zip(r, u, v, strict=True)]
    else:
        terms = [dj * ((rj * uj if mode != 'disagree' else 0.) + (cj * vj if mode != 'context' else 0.))
                 for dj, rj, cj, uj, vj in zip(d, r, c, u, v, strict=True)]
    kw = dict(mode=mode, strength=.7)
    used_pair = None if mode == 'prefix' else pair
    s = agree.pair_correction(x, used_pair, logits, gate, **kw)
    expected = sum(terms) * .7 / 2
    torch.testing.assert_close(s, torch.tensor(expected, dtype=dtype), atol=1.e-14, rtol=1.e-14)
    reversed_pair = None if used_pair is None else used_pair.flip(0)
    exact(agree.pair_correction(x, reversed_pair, logits.flip(0), gate, **kw), -s)
    q = agree.pair_weights(x, used_pair, logits, gate, **kw)
    torch.testing.assert_close(q, (logits + logits.new_tensor([expected / 2, -expected / 2])).softmax(0),
                               atol=1.e-14, rtol=1.e-14)
    exact(agree.pair_weights(x, reversed_pair, logits.flip(0), gate, **kw), q.flip(0))
    s.backward()
    assert x.grad is pair.grad is logits.grad is None
    assert torch.count_nonzero(gate.grad) > 0
    if mode == 'prefix':
        exact(agree.pair_correction(x, None, logits.new_zeros(2), gate, **kw), s.new_zeros(()))
    else:
        exact(agree.pair_weights(x, pair[0].expand_as(pair), logits, gate, **kw), logits.softmax(0))
    exact(agree.pair_weights(x, used_pair, logits, gate, mode=mode, strength=0.), logits.softmax(0))


@pytest.mark.parametrize('mode', agree.MODES[1:])
@pytest.mark.parametrize('dtype,old_write', [(torch.float32, 0), (torch.float32, 1),
                                            (torch.float64, 0), (torch.float64, 1)])
def test_zero_gate_native_parameters_and_gate_gradient(mode, dtype, old_write):
    native = build(dtype, mode='identity', old_write=old_write)
    rng = torch.get_rng_state()
    model = build(dtype, mode=mode, layers='last', old_write=old_write)
    exact(torch.get_rng_state(), rng)
    assert all(layer.forward.__func__ is _MoELayer.forward for layer in native.layers)
    assert len(list(model.parameters())) == len(list(native.parameters())) + 1
    for name, value in native.named_parameters():
        exact(model.get_parameter(name), value)
    reference, actual = native(X, trace=True), model(X, trace=True)
    for name in ('logits', 'aux', 'loads', 'weights', 'scores', 'values'):
        exact(actual[name], reference[name])
    backward(native, reference)
    backward(model, actual)
    for name, value in native.named_parameters():
        exact(model.get_parameter(name).grad, value.grad)
    assert torch.count_nonzero(model.layers[5].e140_gate.grad) > 0


@pytest.mark.parametrize('mode', agree.MODES[1:])
def test_nonzero_gate_prefix_causality_and_inference(mode):
    model = build(mode=mode, layers='all', old_write=1)
    set_gates(model)
    trained = model(X, trace=True)
    changed = X.clone()
    changed[:, 3:] += 10
    with torch.no_grad():
        actual = model.eval()(X, trace=True)
        future = model(changed, trace=True)
    for key in ('logits', 'weights', 'scores', 'values'):
        exact(trained[key], actual[key])
        exact(actual[key][:, :3], future[key][:, :3])


def test_unselected_expert_outputs_do_not_affect_correction():
    model = build(layers='last')
    set_gates(model)
    with torch.no_grad():
        expected = model(X[:1, :1], trace=True)
        unused = expected['weights'][0, 0, -1] == 0
        layer = model.layers[5]
        layer.expert_w1[unused] = 8.
        layer.expert_w2[unused] = -9.
        actual = model(X[:1, :1], trace=True)
    exact(actual['weights'], expected['weights'])
    exact(actual['logits'], expected['logits'])


def test_old_write_ratio_uses_rounded_weights_and_zero_fallback():
    p = torch.tensor([[[.61, .39], [0., 1.]]])
    q = torch.tensor([[[.71, .29], [1., 0.]]])
    indices = torch.tensor([[[2, 0], [0, 2]]])
    scores = torch.zeros(1, 2, 4)
    actual = agree._write_ratio(p, q, indices, scores, torch.bfloat16)
    expected = torch.ones(4, 2, 1)
    expected[[2, 0], 0, 0] = p[0, 0].bfloat16().float() / q[0, 0].bfloat16().float()
    exact(actual, expected)


def test_old_write_vjp_matches_explicit_base_weights():
    normal = build(layers='last')
    old = build(layers='last', old_write=1)
    set_gates(normal)
    old.load_state_dict(normal.state_dict(), strict=True)
    layer = normal.layers[5]
    saved = {}

    def capture_input(_module, _args, value):
        saved['x'] = value.detach()

    def capture_layer(_module, _args, output):
        def capture_grad(dy):
            saved['dy'] = dy.detach()
        output[0].register_hook(capture_grad)

    with layer.norm2.register_forward_hook(capture_input), layer.register_forward_hook(capture_layer):
        out = normal(X, trace=True)
        backward(normal, out)
    actual = old(X, trace=True)
    exact(actual['logits'], out['logits'])
    exact(actual['weights'], out['weights'])
    backward(old, actual)
    targets = {'layers.5.expert_w1', 'layers.5.expert_w2'}
    for name, value in old.named_parameters():
        ref = normal.get_parameter(name).grad
        if name in targets:
            assert not torch.equal(value.grad, ref)
        else:
            exact(value.grad, ref)

    scores = out['scores'][:, :, -1].detach()
    indices = scores.topk(2, dim=-1, sorted=False).indices
    base = scores.gather(-1, indices).softmax(-1)
    dense = torch.zeros_like(scores).scatter(-1, indices, base)
    assert not torch.equal(dense, out['weights'][:, :, -1])
    expanded = saved['x'].reshape(-1, ARCH['dim']).unsqueeze(0).expand(4, -1, -1)
    outputs = torch.bmm(F.gelu(torch.bmm(expanded, layer.expert_w1)), layer.expert_w2)
    mixed = (outputs.transpose(0, 1).reshape(*X.shape, 4, ARCH['dim']) * dense.unsqueeze(-1)).sum(-2)
    oracle = torch.autograd.grad(mixed, (layer.expert_w1, layer.expert_w2), saved['dy'])
    # The intervention uses an FP32 ratio even in this FP64 hand oracle.
    for target, expected in zip((old.layers[5].expert_w1, old.layers[5].expert_w2), oracle, strict=True):
        scale = expected.abs().max()
        assert (target.grad - expected).abs().max() <= 5.e-7 * scale


def test_two_outstanding_forwards_keep_independent_ratios():
    shared = build(layers='last', old_write=1)
    set_gates(shared)
    ref = build(layers='last', old_write=1)
    ref.load_state_dict(shared.state_dict(), strict=True)
    first, second = shared(X), shared(X.flip(1))
    backward(shared, first)
    backward(ref, ref(X))
    for name, param in shared.named_parameters():
        exact(param.grad, ref.get_parameter(name).grad)
    shared.zero_grad(set_to_none=True)
    ref.zero_grad(set_to_none=True)
    backward(shared, second)
    backward(ref, ref(X.flip(1)))
    for name, param in shared.named_parameters():
        exact(param.grad, ref.get_parameter(name).grad)


@pytest.mark.parametrize('layers,indices', [('all', (0, 1, 2, 3, 4, 5)), ('early', (0, 1, 2)),
                                            ('late', (3, 4, 5)), ('first', (0,)), ('last', (5,))])
def test_layer_sets_and_parameter_groups(layers, indices):
    model = build(layers=layers)
    assert model.e140_layers == indices
    groups = model.groups()
    ids = [id(param) for group in groups.values() for param in group]
    assert len(ids) == len(set(ids)) and set(ids) == {id(param) for param in model.parameters()}
    for idx, layer in enumerate(model.layers):
        assert (layer.forward.__func__ is _MoELayer.forward) == (idx not in indices)
        if idx in indices:
            assert layer.e140_gate.shape == (2, ARCH['dim'])
            assert sum(param is layer.e140_gate for param in groups['router']) == 1


def test_checkpoint_config_rebuild(tmp_path):
    arch = dict(ARCH, e140=agree.options('roll', .8, 'late', 1))
    model = agree.build(arch)
    set_gates(model)
    path = tmp_path / 'state.pt'
    torch.save(dict(config=dict(arch=arch), model=model.state_dict()), path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    restored = agree.build(saved['config']['arch'])
    restored.load_state_dict(saved['model'], strict=True)
    expected, actual = model(X), restored(X)
    exact(actual['logits'], expected['logits'])
    backward(model, expected)
    backward(restored, actual)
    for name, param in restored.named_parameters():
        exact(param.grad, model.get_parameter(name).grad)


def test_cli_and_native_training_scope(tmp_path):
    assert vars(train.parse_args(['demo'])) == dict(tag='demo', mode='response', strength=1., layers='all',
                                                    old_write=0, seed=2841, lr=.002)
    spec = agree.options('raw', 0., 'early', 1)
    original = train.e70.config_for, train.e70.snapshot, engine.build, engine.objective, train.u.seal
    with train.patched_e70(2842, .001, spec):
        cfg = train.e70.config_for(template(), 2842)
        native = original[0](template(), 2842)
        assert cfg == dict(native, lr=.001, arch=dict(native['arch'], e140=spec))
        assert engine.build is agree.build and engine.objective is original[3]
        hashes = train.e70.snapshot(tmp_path, train.u, (engine,))
        src = tmp_path / 'src'
        assert {'e140_agree.py', 'e140_train.py', 'test_e140_agree.py', 'e125_route.py',
                'e137_path.py', 'e138_response.py'} <= {path.name for path in src.iterdir()}
        for name, digest in hashes.items():
            assert train.u.sha(src / name.rsplit('/', 1)[-1]) == digest
        train.u.seal(tmp_path, dict(kind='v5_e70_train', config=cfg, command=['python', 'demo']))
        manifest = train.u.read(tmp_path / 'manifest.json')
        assert manifest['kind'] == train.KIND and manifest['settings']['layer_indices'] == [0, 1, 2]
        train.u.check_files(tmp_path, manifest['files'])
    assert (train.e70.config_for, train.e70.snapshot, engine.build, engine.objective, train.u.seal) == original
    for kwargs in ({'mode': 'other'}, {'strength': -1.}, {'strength': float('nan')},
                   {'layers': 'middle'}, {'old_write': 2}):
        with pytest.raises(ValueError):
            agree.options(**kwargs)
    for args in (['--seed', '2843'], ['--old-write', '2'], ['--layers', 'middle']):
        with pytest.raises(SystemExit):
            train.parse_args(['demo', *args])
    with pytest.raises(ValueError):
        train.run('demo', lr=0.)
