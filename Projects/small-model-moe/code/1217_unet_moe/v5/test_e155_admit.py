import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

import e155_admit as admit
from per_layer import _MoELayer
from test_e145_stage import CFG as PARENT_CFG, RATE, X, Y, exact, make_model, prime_parent


ARCH = dict(PARENT_CFG['arch'], heads=4)
CFG = dict(PARENT_CFG, arch=ARCH)
read, base, e99, engine, u = admit.read, admit.base, admit.e99, admit.engine, admit.u


def attach(model, opt, **kwargs):
    with admit._admit_scope():
        return read.attach(model, opt, admit.options(**kwargs))


def oracle(scores, a, mode):
    gain = 1. + a.tanh()
    dispatch = scores + gain.log() if mode in ('admit', 'rank') else scores
    indices = dispatch.argsort(dim=-1, descending=True)[..., :2]
    logits = (dispatch if mode == 'rank' else scores).gather(-1, indices)
    p = logits.exp() / logits.exp().sum(dim=-1, keepdim=True)
    if mode == 'common':
        p = p * (1. + a.mean(-1, keepdim=True).tanh())
    elif mode != 'rank':
        p = p * gain.gather(-1, indices)
    support = F.one_hot(indices, scores.shape[-1]).sum(dim=-2)
    weights = (F.one_hot(indices, scores.shape[-1]) * p.unsqueeze(-1)).sum(dim=-2)
    loads = support.to(scores).mean(dim=(0, 1)) / 2
    aux = scores.shape[-1] * (dispatch.softmax(-1).mean(dim=(0, 1)) * loads).sum()
    return dispatch, weights, loads, aux


@pytest.mark.parametrize('mode', admit.MODES)
def test_hand_routing_mixture_aux_and_gradients(mode):
    scores = torch.tensor([[[math.log(3.), 0., -.1, -4.], [1.3, .2, .1, -.7]]], dtype=torch.float64,
                          requires_grad=True)
    gain = scores.new_tensor([[[1.2, .4, 1.8, 1.], [.7, 1.4, 1.5, .8]]])
    gate = torch.atanh(gain - 1.).requires_grad_()
    expected = oracle(scores, gate, mode)
    actual = admit.routing(scores, gate, mode)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=1.e-14, rtol=1.e-13)
    if mode == 'amplitude':
        torch.testing.assert_close(actual[1][0, 0], scores.new_tensor([.9, .1, 0., 0.]))
    if mode in ('admit', 'rank'):
        assert actual[1][0, 0, 2] > 0 and actual[1][0, 0, 1] == 0
    if mode == 'rank':
        torch.testing.assert_close(actual[1].sum(-1), torch.ones_like(scores[..., 0]))
    probe = scores.new_tensor([.4, -.5, .9, -.8])
    out = lambda fields: (fields[1] * probe).sum() + .3 * fields[3]
    actual_grad = torch.autograd.grad(out(actual), (scores, gate))
    expected_grad = torch.autograd.grad(out(expected), (scores, gate))
    for got, want in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(got, want, atol=1.e-14, rtol=1.e-13)
    if mode == 'common':
        exact(actual_grad[1], actual_grad[1][..., :1].expand_as(gate))


@pytest.mark.parametrize('mode', admit.MODES)
def test_uniform_amplitude_and_extreme_scores(mode):
    scores = torch.tensor([[[2., 1., 0., -1.]]])
    a = torch.full_like(scores, math.atanh(.2))
    _, w, _, _ = admit.routing(scores, a, mode)
    torch.testing.assert_close(w.sum(), scores.new_tensor(1. if mode == 'rank' else 1.2))
    zero, _, _, _ = admit.routing(scores, torch.zeros_like(scores), mode)
    exact(zero, scores)
    extreme = torch.tensor([[[-10000., -20000., -30000., -40000.]]], requires_grad=True)
    dispatch, weights, loads, aux = admit.routing(scores, extreme, mode)
    assert all(torch.isfinite(t).all() for t in (dispatch, weights, loads, aux))
    assert loads.sum() == 1 and loads.count_nonzero() == 2
    if mode != 'rank':
        assert weights.count_nonzero() == 0
    (weights.sum() + aux).backward()
    assert torch.isfinite(extreme.grad).all()


@pytest.mark.parametrize('mode', admit.MODES)
@pytest.mark.parametrize('dtype,bf16', [(torch.float64, False), (torch.float32, True)])
@pytest.mark.parametrize('strength', [0., 1.])
def test_native_identity_and_gate_gradient(mode, dtype, bf16, strength):
    torch.manual_seed(155)
    model, opt = make_model(CFG)
    model.to(dtype)
    inherited = dict(model.named_parameters())

    def evaluate():
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            out = model(X, trace=True)
            loss = F.cross_entropy(out['logits'].flatten(0, 1), Y.flatten()) + .01 * out['aux']
        loss.backward()
        return out

    expected = evaluate()
    gradients = {name: p.grad.clone() for name, p in inherited.items()}
    opt.zero_grad(set_to_none=True)
    gate, = attach(model, opt, mode=mode, layers='fifth', strength=strength)
    exact(gate, torch.zeros_like(gate))
    if strength == 0.:
        with torch.no_grad():
            gate.fill_(.23)
    e99.exact_tree(evaluate(), expected)
    for name, param in inherited.items():
        exact(param.grad, gradients[name])
    assert (gate.grad.count_nonzero().item() == 0) == (strength == 0.)


@pytest.mark.parametrize('mode', admit.MODES)
def test_nonzero_layer_uses_post_attention_input_and_is_causal(mode, monkeypatch):
    torch.manual_seed(1551)
    model, opt = make_model(CFG)
    model.double()
    layer = model.layers[4]
    gate, = attach(model, opt, mode=mode, layers='fifth')
    assert all(other.forward.__func__ is _MoELayer.forward for i, other in enumerate(model.layers) if i != 4)
    captures, calls = [], []
    sdpa = F.scaled_dot_product_attention

    def attention(*args, **kwargs):
        calls.append(kwargs['is_causal'])
        return sdpa(*args, **kwargs)

    monkeypatch.setattr(F, 'scaled_dot_product_attention', attention)
    with torch.no_grad():
        gate.copy_(torch.linspace(-.45, .6, gate.numel(), dtype=gate.dtype).reshape_as(gate))
        with layer.norm2.register_forward_hook(lambda _m, _a, out: captures.append(out)):
            actual = model(X, trace=True)
        x, = captures
        expected = oracle(x @ layer.router.weight.T, x @ gate[:, :-1].T + gate[:, -1], mode)
        for got, want in zip((actual['scores'][:, :, 4], actual['weights'][:, :, 4], actual['loads'][4]),
                             expected[:3], strict=True):
            torch.testing.assert_close(got, want, atol=1.e-14, rtol=1.e-13)
        changed = X.clone()
        changed[:, 2:] = 12
        future = model(changed, trace=True)
        for field in ('logits', 'scores', 'weights', 'values'):
            exact(actual[field][:, :2], future[field][:, :2])
    assert calls == [True] * (2 * ARCH['depth'])


@pytest.mark.parametrize('mode', admit.MODES)
def test_pilot_optimizer_clocks_counts_and_reload(tmp_path, monkeypatch, mode):
    torch.manual_seed(1552)
    model, opt = make_model(CFG)
    prime_parent(model, opt)
    inherited = dict(opt.state)
    groups = tuple(opt.param_groups)
    monkeypatch.setattr(engine, 'make_model', make_model)
    monkeypatch.setattr(engine, 'snapshot', lambda state: state)
    store_rng = engine.store_rng
    monkeypatch.setattr(engine, 'store_rng', lambda _device: store_rng('cpu'))
    cfg = dict(CFG, e149_balance='aux')
    policy = admit.options(mode=mode)
    path = tmp_path / 'final.pt'
    with admit.continuation_scope(policy, True):
        fork = base.options('e70a2', 430000, RATE, 'native', 1., 0, 'identity', 0., 'all', True)
        receipt = e99.fork_copy(model, opt, fork, X, None, None)
        dim, experts, layers = ARCH['dim'], ARCH['experts'], ARCH['depth']
        assert receipt['gate_parameters'] == layers * experts * (dim + 1)
        assert receipt['effective_gate_parameters'] == layers * (dim + 1) * (1 if mode == 'common' else experts)
        extra = [layer.e149_gate for layer in model.layers]
        assert all(g.shape == (experts, dim + 1) and g not in opt.state for g in extra)
        assert [id(p) for p in opt.param_groups[-1]['params']] == list(map(id, extra))
        assert all(now is before for now, before in zip(opt.param_groups[:-1], groups, strict=True))
        assert all(opt.state[p] is slot for p, slot in inherited.items())
        with base.training_scope(fork['e129']):
            stop = base.schedule(base.START, True)[0]
            for _ in range(stop - base.START):
                engine.iteration(cfg, model, opt, X, Y, torch.tensor(RATE))
            e99.save_checkpoint(path, model, opt, cfg, fork, stop, None)
            report = e99.audit_reload(path, u.sha(path), model, opt, X.flip(1), None, fork, None, stop)
            assert report['exact'] and report['gate_optimizer_step'] == 8
    rng, digest = torch.get_rng_state(), u.sha(path)
    with pytest.raises(ValueError, match='Invalid E149 family'):
        read.load_checkpoint(path, sha256=digest)
    exact(torch.get_rng_state(), rng)
    torch.rand(4)
    restored, restored_opt, saved = admit.load_checkpoint(path, sha256=digest)
    exact(torch.get_rng_state(), rng)
    e99.exact_tree(restored(X), model(X))
    e99.exact_tree(restored_opt.state_dict(), opt.state_dict())
    assert saved['config'] == dict(cfg, arch=dict(ARCH, e145=policy))
    with pytest.raises(AssertionError):
        admit.load_checkpoint(path, sha256='wrong')
    broken = tmp_path / 'broken.pt'
    missing = dict(saved['model'])
    del missing['layers.0.e149_gate']
    torch.save(dict(saved, model=missing), broken)
    with pytest.raises(RuntimeError, match='layers.0.e149_gate'):
        admit.load_checkpoint(broken, sha256=u.sha(broken))
    key = saved['optimizer']['param_groups'][-1]['params'][0]
    saved['optimizer']['state'][key]['step'].add_(1)
    torch.save(saved, broken)
    with pytest.raises(AssertionError):
        admit.load_checkpoint(broken, sha256=u.sha(broken))


@pytest.mark.parametrize('pilot', [False, True])
def test_entry_snapshot_and_scope(tmp_path, monkeypatch, pilot):
    def snapshot(out):
        (out / 'src').mkdir()
        return {}

    monkeypatch.setattr(base, 'snapshot_code', snapshot)
    original = read.options, read._install_hooks, read.KIND, base.snapshot_code, u.seal
    suffix = '_pilot' if pilot else ''

    def upstream(tag, *, parent, stream_start, lr, mode, gain, delay, gate, pilot):
        assert (tag, parent, stream_start, lr, mode, gain, delay, gate) == (
            'demo', 'e70a2', 430000, RATE, 'native', 1., 0, 'identity')
        fork = base.options(parent, stream_start, lr, mode, gain, delay, gate, 0., 'all', pilot)
        assert fork['e145'] == admit.options(mode='rank')
        code = base.snapshot_code(tmp_path)
        assert {'e145_stage.py', 'e149_read.py', 'e155_admit.py', 'test_e155_admit.py'} <= {
            Path(name).name for name in code}
        for path, digest in code.items():
            assert u.sha(tmp_path / 'src' / Path(path).name) == digest
        u.seal(tmp_path, dict(kind='v5_e129_continue' + suffix, settings=dict(fork=fork)))
        return tmp_path

    monkeypatch.setattr(base, 'run', upstream)
    assert admit.run('demo', mode='rank', pilot=pilot) == tmp_path
    manifest = u.read(tmp_path / 'manifest.json')
    assert manifest['kind'] == admit.KIND + suffix
    u.check_files(tmp_path, manifest['files'])
    assert (read.options, read._install_hooks, read.KIND, base.snapshot_code, u.seal) == original


def test_invalid_inputs_and_cli():
    args = admit.parse_args(['demo', '--mode', 'admit', '--layers', 'early', '--strength', '0', '--pilot'])
    assert (args.mode, args.layers, args.strength, args.head, args.lb, args.pilot) == ('admit', 'early', 0., 'beta', .01, True)
    for flag, value in (('--mode', 'static'), ('--head', 'native'), ('--lb', '0'), ('--strength', '.5')):
        with pytest.raises(SystemExit):
            admit.parse_args(['demo', flag, value])
    for kwargs in (dict(mode='other'), dict(strength=.5), dict(balance='bal'), dict(layers='other')):
        with pytest.raises(ValueError):
            admit.options(**kwargs)
    model, opt = make_model(PARENT_CFG)
    with pytest.raises(AssertionError):
        attach(model, opt)
