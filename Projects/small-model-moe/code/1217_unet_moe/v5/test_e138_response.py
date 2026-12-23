import pytest
import torch

import e138_response as response
import e138_train as train
import engine
from test_e70_train import template


ARCH = dict(engine='per_layer', dim=16, heads=4, experts=4, hidden=12, vocab=32, span=8,
            depth=6, rotary=True, balance='aux')


def spec(**changes):
    values = dict(mode='actual', site='w1', layer=5, strength=.5, write=1, teach=0., start=0, decay=0.)
    return response.options(**dict(values, **changes))


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_conflict_trigger_conservation_and_controls():
    weights = torch.tensor([[.75, .75, 0., .75, .75, .75], [.25, .25, .75, .25, .25, 0.],
                            [0., 0., .25, 0., 0., .25], [0., 0., 0., 0., 0., 0.]])
    scores = torch.tensor([[2., 1., -99., 0., -3., -2.], [-1., 2., -1., 1., 0., -99.],
                           [99., 0., -2., 0., 0., 1.], [99., 99., 99., 99., 99., 99.]])
    step = torch.tensor(7)
    selected = weights > 0

    def allocate(mode, active=True):
        return response.transfer(scores, weights, selected, step, torch.tensor(active), mode=mode, strength=.5)

    dq, positive, negative, conflict, first = allocate('actual')
    expected = torch.zeros_like(weights)
    expected[0, 0], expected[1, 0] = .125, -.125
    expected[0, 5], expected[2, 5] = -.125, .125
    exact(dq, expected)
    exact(positive, torch.tensor([1, 2, 0, 1, 0, 1]))
    exact(negative, torch.tensor([1, 0, 2, 0, 1, 1]))
    exact(conflict, torch.tensor([True, False, False, False, False, True]))
    exact(first, weights.argmax(0))
    exact(allocate('reverse')[0], -dq)
    rng = torch.get_rng_state()
    coin = allocate('coin')[0]
    exact(coin.abs(), dq.abs())
    exact(coin, allocate('coin')[0])
    exact(response._coin_sign(6, step).sum(), torch.tensor(0))
    random = allocate('random')[0]
    exact(random.abs(), selected.float() * .125)
    exact(torch.get_rng_state(), rng)
    for move in (dq, coin, random):
        exact(move.sum(0), torch.zeros(weights.shape[1]))
        assert ((weights + move) >= 0).all()
    for mode in ('actual', 'reverse', 'coin', 'random', 'current'):
        exact(allocate(mode, active=False)[0], torch.zeros_like(dq))


@pytest.mark.parametrize('write, teach', [(1, 0.), (0, .5), (1, .5), (0, 0.)])
def test_bmm_vjp_matches_hand_calculation_and_gate_isolation(write, teach):
    x = torch.tensor([[[1.], [2.]], [[1.], [2.]], [[1.], [2.]], [[1.], [2.]]], requires_grad=True)
    weight = torch.tensor([[[2.]], [[3.]], [[4.]], [[5.]]], requires_grad=True)
    delta = torch.tensor([[[-2.]], [[1.]], [[-1.]], [[1.]]])
    weights = torch.tensor([[.75, .25], [.25, 0.], [0., .75], [0., 0.]])
    dy = torch.tensor([[[1.], [1.]], [[2.], [0.]], [[0.], [3.]], [[0.], [0.]]])
    router_x = torch.tensor([[2., 1.], [1., 3.]], requires_grad=True)
    router = torch.nn.Linear(2, 4, bias=False)
    local_scores = router(router_x.detach()) if teach else None
    totals = torch.zeros(len(response.TOTALS))
    finite = torch.tensor(True)
    out = response._ResponseBMM.apply(x, weight, delta, weights, weights > 0, local_scores,
                                      torch.tensor(1), torch.tensor(True), totals, finite,
                                      spec(write=write, teach=teach))
    exact(out, x * weight)
    out.backward(dy)
    exact(x.grad, dy * weight)
    expected_dw = torch.tensor([[[3.]], [[2.]], [[6.]], [[0.]]])
    if write:
        first_coeff = torch.tensor(1.0) + torch.tensor(0.125) / torch.tensor(0.75)
        expected_dw[0, 0, 0] = first_coeff + 2.0
        expected_dw[1, 0, 0] = 1.0
    exact(weight.grad, expected_dw)
    assert router_x.grad is None
    if teach:
        expected_gate = torch.tensor([[-.0625, -.03125], [.0625, .03125], [0., 0.], [0., 0.]])
        exact(router.weight.grad, expected_gate)
    else:
        assert router.weight.grad is None
    exact(totals, torch.tensor([2., 1., 0., 1., 1., .125, 0., 10., .5]))
    assert bool(finite)


@pytest.mark.parametrize('mode', ['actual', 'mismatch', 'current'])
def test_history_read_before_ema_and_first_forward_is_inactive(monkeypatch, mode):
    cfg = {'bf16': False, 'lb': .01, 'arch': dict(ARCH, e138=spec(mode=mode, decay=.5))}
    model = response.build(cfg['arch'])
    layer = model.layers[5]
    x = torch.arange(16).reshape(2, 8)
    original = layer.expert_w1.detach().clone()
    exact(layer.e138_prev, original)
    calls = []
    apply = response._ResponseBMM.apply

    def capture(x, weight, delta, weights, selected, local_scores, step, active, totals, finite, spec):
        calls.append((delta.clone(), step.clone(), active.clone()))
        return apply(x, weight, delta, weights, selected, local_scores, step, active, totals, finite, spec)

    monkeypatch.setattr(response._ResponseBMM, 'apply', staticmethod(capture))
    engine.objective(cfg, model, x, x)[0].backward()
    before = layer.e138_prev.clone()
    with torch.no_grad():
        layer.expert_w1.add_(torch.arange(1., 5.)[:, None, None] / 8.)
    changed = layer.expert_w1.detach().clone()
    engine.objective(cfg, model, x, x)[0].backward()
    expected_delta = changed - before
    if mode == 'mismatch':
        expected_delta = expected_delta.roll(1, dims=0)
    elif mode == 'current':
        expected_delta = changed
    exact(calls[0][0], original if mode == 'current' else torch.zeros_like(original))
    exact(calls[1][0], expected_delta)
    exact(layer.e138_prev, before.lerp(changed, .5))
    assert [int(step) for _, step, _ in calls] == [0, 1]
    assert [bool(active) for _, _, active in calls] == [False, True]
    assert int(layer.e138_active_steps) == 1


@pytest.mark.parametrize('site', response.SITES)
@pytest.mark.parametrize('bf16', [False, True])
@pytest.mark.parametrize('write, teach, enabled', [(1, 0., True), (0, .5, True), (1, .5, False)])
def test_native_forward_and_gradient_isolation(site, bf16, write, teach, enabled):
    torch.manual_seed(138)
    native = engine.build(ARCH)
    settings = spec(mode='random', site=site, layer=2, write=write, teach=teach, start=1 if enabled else 2)
    cfg = dict(bf16=bf16, lb=.01, arch=dict(ARCH, e138=settings))
    torch.manual_seed(138)
    model = response.build(cfg['arch'])
    assert list(dict(model.named_parameters())) == list(dict(native.named_parameters()))
    for name, param in model.named_parameters():
        exact(param, native.get_parameter(name))
    with torch.no_grad():
        model.layers[2].e138_steps.fill_(1)
    x = torch.randint(0, 32, (3, 8))
    y = torch.randint(0, 32, x.shape)
    # The native objective uses CUDA autocast. Apply the same CPU context to both paths.
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        expected = engine.objective(cfg, native, x, y)
        actual = engine.objective(cfg, model, x, y)
    for observed, reference in zip(actual[:4], expected[:4], strict=True):
        exact(observed, reference)
    expected[0].backward()
    actual[0].backward()
    changed = set()
    if enabled and write:
        changed.add(f'layers.2.expert_{site}')
    if enabled and teach:
        changed.add('layers.2.router.weight')
    for name, param in model.named_parameters():
        reference = native.get_parameter(name).grad
        if name in changed:
            assert not torch.equal(param.grad, reference), name
        else:
            exact(param.grad, reference)
    assert int(model.layers[2].e138_active_steps) == int(enabled)


@pytest.mark.parametrize('site', response.SITES)
def test_eval_is_native_and_history_roundtrips(tmp_path, site):
    cfg = dict(bf16=False, lb=.01, arch=dict(ARCH, e138=spec(site=site)))
    model = response.build(cfg['arch'])
    x = torch.arange(16).reshape(2, 8)
    engine.objective(cfg, model, x, x)[0].backward()
    with torch.no_grad():
        getattr(model.layers[5], f'expert_{site}').add_(.125)
    path = tmp_path / 'state.pt'
    torch.save(dict(config=cfg, model=model.state_dict()), path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    restored = response.build(saved['config']['arch'])
    restored.load_state_dict(saved['model'], strict=True)
    native = engine.build(ARCH).eval()
    native.load_state_dict({key: value for key, value in saved['model'].items() if '.e138_' not in key})
    expected = native(x, trace=True)
    actual = restored.eval()(x, trace=True)
    for key in expected:
        exact(actual[key], expected[key])
    with torch.no_grad():
        exact(restored.train()(x)['logits'], expected['logits'])
    for key, value in restored.state_dict().items():
        exact(value, saved['model'][key])
    for candidate in (model, restored):
        candidate.zero_grad(set_to_none=True)
        candidate.train()
        engine.objective(cfg, candidate, x, x)[0].backward()
    for key, value in model.state_dict().items():
        exact(value, restored.state_dict()[key])
    for name, param in model.named_parameters():
        exact(param.grad, restored.get_parameter(name).grad)


@pytest.mark.parametrize('mode', ['identity', 'actual'])
def test_e70_scope_snapshot_and_native_objective(tmp_path, mode):
    settings = spec(mode=mode)
    original = train.e70.config_for, train.e70.snapshot, engine.build, engine.objective, train.u.seal
    with train.patched_e70(2841, .002, settings):
        cfg = train.e70.config_for(template(), 2841)
        expected = original[0](template(), 2841)
        assert cfg == dict(expected, arch=dict(expected['arch'], e138=settings))
        assert engine.objective is original[3]
        model = engine.build(dict(ARCH, e138=settings))
        assert any('.e138_' in name for name, _ in model.named_buffers()) == (mode != 'identity')
        hashes = train.e70.snapshot(tmp_path, train.u, (engine,))
        sources = tmp_path / 'src'
        assert {'e125_route.py', 'e138_response.py', 'e138_train.py', 'test_e138_response.py'} <= {
            path.name for path in sources.iterdir()}
        for path, digest in hashes.items():
            assert train.u.sha(sources / path.rsplit('/', 1)[-1]) == digest
    assert (train.e70.config_for, train.e70.snapshot, engine.build, engine.objective, train.u.seal) == original
