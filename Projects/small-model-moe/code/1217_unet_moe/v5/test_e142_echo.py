import math

import pytest
import torch
from torch.nn import functional as F

import e142_echo as echo
import e142_train as train
import engine
from per_layer import PerLayer
from test_e70_train import template


ARCH = dict(engine='per_layer', vocab=32, dim=16, hidden=12, heads=4, span=6,
            experts=4, depth=6, balance='aux', rotary=True)
X = torch.tensor([[1, 2, 3, 4, 5, 6], [2, 3, 4, 6, 7, 9]])
Y = (X + 1) % ARCH['vocab']


def exact(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def build(dtype=torch.float64, **kwargs):
    torch.manual_seed(142)
    return echo.build(dict(ARCH, e142=echo.options(**kwargs))).to(dtype=dtype)


def set_scales(model):
    with torch.no_grad():
        for idx in model.e142_layers:
            scale = model.layers[idx].e142_scale
            scale.copy_(torch.linspace(-.65, .7, scale.numel(), dtype=scale.dtype))


def backward(out):
    (F.cross_entropy(out['logits'].flatten(0, 1), Y.flatten()) + .01 * out['aux']).backward()


@pytest.mark.parametrize('mode', echo.MODES[1:])
def test_feedback_matches_scalar_oracle_and_never_wraps(mode):
    dtype = torch.float64
    h = torch.tensor([[[1., 2.], [3., -4.], [4., 1.]], [[-2., 1.], [1., 3.], [2., 7.]]],
                     dtype=dtype, requires_grad=True)
    pair = torch.stack((h + 2., h.flip(-1) - 2.), dim=-2)
    ids = torch.tensor([[0, 1, 2], [2, 1, 0]])
    table = torch.tensor([[1., 1.], [-2., 3.], [3., 1.]], dtype=dtype, requires_grad=True)
    words = echo._visible_words(ids, table, mode)
    actual = echo.feedback(mode, h, pair, words)

    def norm(row):
        denom = math.sqrt(sum(value * value for value in row) / 2. + 1.e-6)
        return [value / denom for value in row]

    expected = torch.zeros_like(h)
    for b in range(len(h)):
        for t in (1, 2):
            first, second = pair[b, t - 1].tolist()
            d = norm([(a - c) / 2. for a, c in zip(first, second, strict=True)])
            c = norm([(a + c) / 2. for a, c in zip(first, second, strict=True)])
            u = norm(table[ids[b, t - int(mode == 'prev')]].tolist())
            if mode == 'turn':
                u = u[::-1]
            if mode in ('align', 'turn', 'prev'):
                gain = math.tanh(sum(a * c for a, c in zip(d, u, strict=True)) / math.sqrt(2))
                row = [value * gain for value in d]
            else:
                row = dict(gap=d, average=c, word=u, input=norm(h[b, t - 1].tolist()),
                           current=norm(h[b, t].tolist()))[mode]
            expected[b, t] = torch.tensor(row, dtype=dtype)
    torch.testing.assert_close(actual, expected, atol=1.e-14, rtol=1.e-14)
    exact(actual[:, 0], torch.zeros_like(actual[:, 0]))
    assert not actual.requires_grad and not words.requires_grad
    swapped = echo.feedback(mode, h, pair.flip(-2), words)
    exact(swapped, -actual if mode == 'gap' else actual)
    scale = torch.ones(2, dtype=dtype, requires_grad=True)
    z = h.detach().requires_grad_()
    echo._condition(z, scale, actual, 1.).square().sum().backward()
    assert torch.count_nonzero(scale.grad) > 0
    assert h.grad is table.grad is None


def test_source_pair_is_ordered_by_native_logits():
    outputs = torch.arange(16.).reshape(1, 2, 4, 2).requires_grad_()
    logits = torch.tensor([[[1., 2., 3., 4.], [1., 2., 4., 3.]]])
    indices = torch.tensor([[[2, 3], [2, 3]]])
    actual = echo._ordered_pair(outputs, logits, indices)
    expected = torch.stack((outputs[0, 0, [3, 2]], outputs[0, 1, [2, 3]])).unsqueeze(0)
    exact(actual, expected)
    assert not actual.requires_grad


@pytest.mark.parametrize('site,old_write', [('k', 0), ('q', 0), ('v', 0), ('router', 0),
                                           ('k', 1), ('q', 1), ('v', 1)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_zero_scale_matches_native_forward_and_gradients(site, old_write, dtype):
    native = build(dtype, mode='identity', site=site, old_write=old_write)
    rng = torch.get_rng_state()
    model = build(dtype, site=site, old_write=old_write)
    exact(torch.get_rng_state(), rng)
    assert native.forward.__func__ is PerLayer.forward
    for name, param in native.named_parameters():
        exact(param, model.get_parameter(name))
    expected, actual = native(X, trace=True), model(X, trace=True)
    assert actual.keys() == expected.keys()
    for key in expected:
        exact(actual[key], expected[key])
    backward(expected)
    backward(actual)
    for name, param in native.named_parameters():
        exact(model.get_parameter(name).grad, param.grad)
    for idx in range(1, 6):
        assert torch.count_nonzero(model.layers[idx].e142_scale.grad) > 0


@pytest.mark.parametrize('mode', echo.MODES[1:])
@pytest.mark.parametrize('site', echo.SITES)
def test_prefix_causality_with_nonzero_scales(mode, site):
    model = build(mode=mode, site=site).eval()
    set_scales(model)
    future = X.clone()
    future[:, 3:] += 11
    with torch.no_grad():
        a, b = model(X, trace=True), model(future, trace=True)
        last = model(X, last=True, trace=True)
    for key in ('logits', 'fine', 'context', 'q_input', 'k_input', 'weights', 'scores', 'values'):
        exact(a[key][:, :3], b[key][:, :3])
    # Projecting only the final positions can select a different CPU GEMM.
    torch.testing.assert_close(last['logits'], a['logits'][:, -1], atol=1.e-14, rtol=1.e-14)
    for key in a.keys() - {'logits'}:
        exact(a[key], last[key])


@pytest.mark.parametrize('site', ['q', 'k', 'v'])
def test_old_write_changes_only_target_weight_and_matches_original_input(site):
    normal = build(torch.float32, site=site, layers='last')
    old = build(torch.float32, site=site, layers='last', old_write=1)
    set_scales(normal)
    old.load_state_dict(normal.state_dict(), strict=True)
    layer = normal.layers[5]
    saved = {}

    def save_input(_module, _args, output):
        saved['z'] = output.detach()

    def save_projection(_module, _args, output):
        def save_gradient(dy):
            saved['dy'] = dy.detach()
        output.register_hook(save_gradient)

    projection = getattr(layer.attn, f'{site}_proj')
    with layer.norm1.register_forward_hook(save_input), projection.register_forward_hook(save_projection):
        expected = normal(X, trace=True)
        backward(expected)
    actual = old(X, trace=True)
    for key in expected:
        exact(actual[key], expected[key])
    backward(actual)
    target = f'layers.5.attn.{site}_proj.weight'
    for name, param in normal.named_parameters():
        got = old.get_parameter(name).grad
        if name == target:
            z = saved['z'].flatten(0, 1)
            dy = saved['dy'].flatten(0, 1)
            exact(got, dy.T @ z)
            assert not torch.equal(got, param.grad)
        else:
            exact(got, param.grad)


@pytest.mark.parametrize('layers,indices', [('all', (1, 2, 3, 4, 5)), ('early', (1, 2)),
                                            ('late', (3, 4, 5)), ('fifth', (4,)), ('last', (5,))])
def test_scales_and_router_groups(layers, indices):
    model = build(layers=layers)
    assert model.e142_layers == indices
    assert model.e142_sources == tuple(i - 1 for i in indices)
    groups = model.groups()
    ids = [id(param) for group in groups.values() for param in group]
    assert len(ids) == len(set(ids)) and set(ids) == {id(param) for param in model.parameters()}
    for idx, layer in enumerate(model.layers):
        assert hasattr(layer, 'e142_scale') == (idx in indices)
        if idx in indices:
            assert layer.e142_scale.shape == (ARCH['dim'],)
            exact(layer.e142_scale, torch.zeros_like(layer.e142_scale))
            assert sum(param is layer.e142_scale for param in groups['router']) == 1


def test_checkpoint_trace_and_gradient_rebuild(tmp_path):
    arch = dict(ARCH, e142=echo.options('prev', 'v', 'fifth', .9, 1))
    model = echo.build(arch)
    set_scales(model)
    path = tmp_path / 'state.pt'
    torch.save(dict(config=dict(arch=arch), model=model.state_dict()), path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    restored = echo.build(saved['config']['arch'])
    restored.load_state_dict(saved['model'], strict=True)
    expected, actual = model(X, trace=True), restored(X, trace=True)
    for key in expected:
        exact(actual[key], expected[key])
    backward(expected)
    backward(actual)
    for name, param in model.named_parameters():
        exact(param.grad, restored.get_parameter(name).grad)


def test_cli_config_snapshot_and_seal(tmp_path):
    assert vars(train.parse_args(['demo'])) == dict(tag='demo', mode='align', site='k', layers='all',
                                                    strength=1., old_write=0, seed=2841, lr=.002)
    spec = echo.options('average', 'v', 'fifth', 0., 1)
    original = train.e70.config_for, train.e70.snapshot, engine.build, engine.objective, train.u.seal
    with train.patched_e70(2842, .001, spec):
        cfg = train.e70.config_for(template(), 2842)
        native = original[0](template(), 2842)
        assert cfg == dict(native, lr=.001, arch=dict(native['arch'], e142=spec))
        assert engine.build is echo.build and engine.objective is original[3]
        hashes = train.e70.snapshot(tmp_path, train.u, (engine,))
        src = tmp_path / 'src'
        assert {'e142_echo.py', 'e142_train.py', 'test_e142_echo.py', 'e125_route.py',
                'e137_path.py', 'e138_response.py'} <= {path.name for path in src.iterdir()}
        for name, digest in hashes.items():
            assert train.u.sha(src / name.rsplit('/', 1)[-1]) == digest
        train.u.seal(tmp_path, dict(kind='v5_e70_train', config=cfg, command=['python', 'demo']))
        manifest = train.u.read(tmp_path / 'manifest.json')
        assert manifest['kind'] == train.KIND and manifest['settings']['layer_indices'] == [4]
        train.u.check_files(tmp_path, manifest['files'])
    assert (train.e70.config_for, train.e70.snapshot, engine.build, engine.objective, train.u.seal) == original
    for bad in ({'strength': -1.}, {'strength': 4.1}, {'strength': float('nan')},
                {'site': 'router', 'old_write': 1}, {'mode': 'other'}, {'layers': 'first'}):
        with pytest.raises(ValueError):
            echo.options(**bad)
    for args in (['--seed', '2843'], ['--old-write', '2'], ['--layers', 'first']):
        with pytest.raises(SystemExit):
            train.parse_args(['demo', *args])
    with pytest.raises(ValueError):
        train.run('demo', lr=0.)
