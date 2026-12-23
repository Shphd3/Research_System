from contextlib import ExitStack
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

import e162_between as between
from test_e145_stage import CFG, RATE, X, Y, exact, make_model, prime_parent


read, base, e99, stage, u = between.read, between.base, between.e99, between.stage, between.u
engine = read.engine


def reference(p, x, d):
    p, x, d = (value.flatten(0, 1).double() for value in (p, x, d))
    pairs = sum(torch.outer(column, column) / column.sum() for column in p.T if column.sum() > 0)
    return (d - d.mean(0)).T @ pairs @ (x - x.mean(0))


@pytest.mark.parametrize('shuffle', [False, True])
def test_between_matrix_matches_explicit_pairs(shuffle):
    rng = torch.Generator().manual_seed(162)
    p = torch.tensor([[[.75, .25, 0., 0.], [.5, .5, 0., 0.]],
                      [[0., 1., 0., 1.e-12], [1., 0., 0., 0.]],
                      [[.2, .8, 0., 0.], [.1, .9, 0., 0.]]])
    x = torch.randn(3, 2, 4, generator=rng)
    d = torch.randn(3, 2, 5, generator=rng)
    permutation = [(i - 13) % len(p) for i in range(len(p))]
    expected = reference(p[permutation] if shuffle else p, x, d)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual = between.between_matrix(p, x, d, shuffle=shuffle)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.double(), expected, atol=7.e-7, rtol=2.e-6)
    if shuffle:
        assert not torch.allclose(actual, between.between_matrix(p, x, d))
    tiny = p[..., 3:4]
    expected_tiny = reference(tiny, x, d)
    assert expected_tiny.count_nonzero() == expected_tiny.numel()
    tiny_actual = between.between_matrix(tiny, x, d)
    torch.testing.assert_close(tiny_actual.double(), expected_tiny, atol=0., rtol=3.e-6)
    aligned = [2, 0, 1]
    torch.testing.assert_close(between.between_matrix(p[aligned], x[aligned], d[aligned]),
                               between.between_matrix(p, x, d), atol=7.e-7, rtol=2.e-6)


def test_constant_expert_mixture_has_zero_between_term():
    x = torch.arange(24.).reshape(3, 2, 4)
    d = x[..., :2].flip(0)
    p = torch.tensor([.75, .25, 0.]).expand(3, 2, 3)
    exact(between.between_matrix(p, x, d), torch.zeros(2, 4))


@pytest.mark.parametrize('kind', between.KINDS)
def test_rewrite_uses_live_gradient_and_preserves_frobenius_norm(kind):
    p = torch.eye(2).view(1, 2, 2)
    x = torch.tensor([[[1., 3.], [3., 1.]]])
    d = torch.tensor([[[2., 1.], [0., 1.]]])
    old = torch.tensor([[3., 4.], [-2., 5.]])
    grad = old.clone()
    between.rewrite_gradient(grad, p, x, d, kind=kind)
    if kind == 'identity':
        exact(grad, old)
    else:
        expected = old.double() + (1. if kind.endswith('plus') else -1.) * reference(p, x, d)
        expected *= old.double().norm() / expected.norm()
        torch.testing.assert_close(grad, expected.float())
        torch.testing.assert_close(grad.norm(), old.norm())
    correction = between.between_matrix(p, x, d)
    zero = torch.zeros_like(correction)
    between.rewrite_gradient(zero, p, x, d, kind='plus')
    exact(zero, torch.zeros_like(zero))
    cancels = -correction
    expected = cancels.clone()
    between.rewrite_gradient(cancels, p, x, d, kind='plus')
    exact(cancels, expected)


@pytest.mark.parametrize('site', between.SITES)
def test_hooks_capture_real_linear_input_gradient_and_ffn_mix(site, monkeypatch):
    torch.manual_seed(1621)
    model, opt = make_model(CFG)
    read.attach(model, opt, read.options(mode='output'))
    layer = model.layers[4]
    with torch.no_grad():
        layer.e149_gate[:, -1].fill_(.4)
    capture = between._Capture(between.options(site, 'late', 'plus'))
    layer_output, raw_o, observed = [], [], {}

    def observe_projection(name, _module, args, output):
        def save(d):
            observed[name] = (args[0].detach(), d.detach())
        output.register_hook(save)

    rewrites = []
    rewrite = between.rewrite_gradient

    def record(grad, p, x, d, *, kind):
        rewrites.append((grad, p, x, d))
        rewrite(grad, p, x, d, kind=kind)

    monkeypatch.setattr(between, 'rewrite_gradient', record)
    with ExitStack() as scope:
        raw = layer.attn.o_proj.register_forward_pre_hook(lambda _m, args: raw_o.append(args[0].detach()), prepend=True)
        scope.callback(raw.remove)
        handle = layer.register_forward_hook(lambda _m, _a, result: layer_output.append(result[3].detach()))
        scope.callback(handle.remove)
        for name in between.SITES[site]:
            projection = getattr(layer.attn, f'{name}_proj')
            handle = projection.register_forward_hook(lambda m, a, o, name=name: observe_projection(name, m, a, o))
            scope.callback(handle.remove)
        capture.install(model, scope)
        capture.active = True
        model.eval()
        model(X)['logits'].sum().backward()
        assert not capture.projections and not capture.mixtures
        model.train().zero_grad(set_to_none=True)
        model(X)['logits'].square().mean().backward()
        assert {key[0] for key in capture.projections} == {4, 5}
        originals = {name: p.grad.clone() for name, p in model.named_parameters()}
        targets = {id(weight) for _, weight in capture.targets}
        capture.consume()
        assert not capture.projections and not capture.mixtures
        assert len(rewrites) == 2 * len(between.SITES[site])
        for name, (grad, p, x, d) in zip(between.SITES[site], rewrites):
            assert grad is getattr(layer.attn, f'{name}_proj').weight.grad
            exact(p, layer_output[-1])
            exact(x, observed[name][0])
            exact(d, observed[name][1])
            assert not any(value.requires_grad for value in (p, x, d))
            if name == 'o':
                assert not torch.equal(x, raw_o[-1])
        for name, param in model.named_parameters():
            if id(param) not in targets:
                exact(param.grad, originals[name])
    assert len(layer._forward_hooks) == 0
    assert len(layer.attn.o_proj._forward_pre_hooks) == 1


@pytest.mark.parametrize('kind', ['identity', 'shuffle_minus'])
def test_continuation_seal_and_plain_e149_reload(tmp_path, monkeypatch, kind):
    torch.manual_seed(1622)
    model, opt = make_model(CFG)
    prime_parent(model, opt)
    cpu_rng = engine.store_rng
    monkeypatch.setattr(engine, 'store_rng', lambda _device: cpu_rng('cpu'))
    monkeypatch.setattr(engine, 'snapshot', lambda state: state)
    monkeypatch.setattr(engine, 'make_model', make_model)
    monkeypatch.setattr(base, 'snapshot_code', lambda out: (out / 'src').mkdir() or {})
    original = stage.clip_grad, stage.gate_iteration, e99.fork_copy, u.seal
    cfg = dict(CFG, e149_balance='aux')
    path = tmp_path / 'final.pt'
    policy = between.options('qk', 'early', kind)
    with between.continuation_scope(policy, True):
        assert (stage.clip_grad is original[0]) == (kind == 'identity')
        fork = base.options('e70a2', 430000, RATE, 'native', 1., 0, 'identity', 0., 'all', True)
        assert fork['e145'] == read.options(mode='output')
        assert e99.fork_copy(model, opt, fork, X, None, None)['exact_logits']
        with base.training_scope(fork['e129']):
            stop = base.schedule(base.START, True)[0]
            for _ in range(stop - base.START):
                engine.iteration(cfg, model, opt, X, Y, torch.tensor(RATE))
            e99.save_checkpoint(path, model, opt, cfg, fork, stop, None)
            audit = e99.audit_reload(path, u.sha(path), model, opt, X, None, fork, None, stop)
            assert audit['exact'] and audit['gate_optimizer_step'] == 8
        code = base.snapshot_code(tmp_path)
        u.seal(tmp_path, dict(kind='v5_e129_continue_pilot', settings=dict(fork=fork), code=code))
    assert (stage.clip_grad, stage.gate_iteration, e99.fork_copy, u.seal) == original
    manifest = u.read(tmp_path / 'manifest.json')
    assert manifest['kind'] == between.KIND + '_pilot'
    assert manifest['settings'] == u.read(tmp_path / 'settings.json')
    assert manifest['settings']['e162'] == policy
    assert {'e162_between.py', 'test_e162_between.py'} <= {Path(name).name for name in code}
    u.check_files(tmp_path, manifest['files'])
    restored, restored_opt, saved = read.load_checkpoint(path, sha256=manifest['files']['final.pt'])
    assert saved['fork_config'] == fork
    e99.exact_tree(restored(X), model(X))
    e99.exact_tree(restored_opt.state_dict(), opt.state_dict())


def test_cli_and_partitions():
    args = between.parse_args(['demo', '--site', 'o', '--part', 'late', '--kind', 'plus', '--pilot'])
    assert vars(args) == dict(tag='demo', site='o', part='late', kind='plus', parent='e70a2',
                              stream_start=430000, lr=.0004, pilot=True)
    assert between.PARTS == {'late': (4, 5), 'early': (0, 1), 'all': tuple(range(6))}
    with pytest.raises(ValueError):
        between.options('q', 'early', 'plus')
