from contextlib import ExitStack
from pathlib import Path

import pytest
import torch

import e163_credit as credit
from test_e145_stage import CFG, RATE, X, exact, make_model


read, base, e99, stage, u = credit.read, credit.base, credit.e99, credit.stage, credit.u


def test_head_credit_sign_centering_and_batch_only_shuffle():
    z = torch.tensor([[[1., -2.], [2., 3.]], [[-1., 2.], [0., -3.]], [[3., 1.], [-4., 0.]]])
    v = torch.tensor([[[3., 0.], [1., 2.]], [[0., 1.], [0., -5.]], [[1., 1.], [-5., 2.]]])
    dz = torch.ones_like(z)
    expected = torch.tensor([[[0., 0.], [0., 0.]], [[-.25, .25], [-.125, .125]],
                             [[.125, -.125], [.25, -.25]]])
    exact(credit.head_delta(z, v, dz, 2, kind='forward'), expected)
    exact(credit.head_delta(z, v, dz, 2, kind='reverse'), -expected)
    exact(credit.head_delta(z, v, dz, 2, kind='shuffle'), expected[[2, 0, 1]])
    exact(expected.sum(dim=-1), torch.zeros(3, 2))
    drop = credit.head_delta(z, v, dz, 2, kind='drop')
    exact(drop[0, 0], torch.tensor([.25, -.25]))
    assert not torch.equal(drop, expected)
    for kind in ('joint', 'q', 'o'):
        exact(credit.head_delta(z, v, dz, 2, kind=kind), expected)


@pytest.mark.parametrize('site,kind', [('q', 'forward'), ('q', 'q'), ('o', 'o'), ('o', 'joint')])
def test_increment_matches_explicit_outer_products_and_preserves_norm(site, kind):
    rng = torch.Generator().manual_seed(163)
    x = torch.randn(2, 3, 4, generator=rng).bfloat16()
    d = torch.randn(2, 3, 4, generator=rng).bfloat16()
    old = torch.randn(4, 4, generator=rng)
    delta = torch.tensor([.25, -.25]).expand(2, 3, 2)
    factors = delta.double().repeat_interleave(2, dim=-1)
    oracle = torch.zeros(4, 4, dtype=torch.float64)
    for i in range(2):
        for j in range(3):
            a, b = d[i, j].double(), x[i, j].double()
            if site == 'q':
                a = a * factors[i, j]
            else:
                b = b * factors[i, j] * (1 if kind == 'joint' else -1)
            oracle += torch.outer(a, b)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual = credit.weight_increment(x, d, delta, site=site, kind=kind)
        grad = old.clone()
        credit.rewrite_gradient(grad, x, d, delta, site=site, kind=kind)
    torch.testing.assert_close(actual.double(), oracle)
    expected = old.double() + oracle
    torch.testing.assert_close(grad, (expected * (old.double().norm() / expected.norm())).float())
    torch.testing.assert_close(grad.norm(), old.norm())
    assert not torch.equal(grad, old)
    for initial, change in ((old, torch.zeros_like(delta)), (torch.zeros_like(old), delta), (-actual, delta)):
        unchanged = initial.clone()
        credit.rewrite_gradient(unchanged, x, d, change, site=site, kind=kind)
        exact(unchanged, initial)


@pytest.mark.parametrize('bf16', [False, True])
@pytest.mark.parametrize('kind', ['forward', 'q', 'o'])
def test_actual_layer_captures_both_sides_of_gate_and_only_rewrites_selected_weights(kind, bf16):
    torch.manual_seed(1631)
    model, opt = make_model(CFG)
    read.attach(model, opt, read.options(mode='output'))
    layer = model.layers[4]
    with torch.no_grad():
        layer.e149_gate[:, -1].copy_(torch.tensor([.4, -.6]))
    s = credit.options('late', kind)
    capture = credit._Capture(s)
    observed = {}

    def observe_z(_module, args):
        z = args[0]
        z.retain_grad()
        observed['z'] = z

    def observe_o(_module, args, output):
        output.retain_grad()
        observed['xo'], observed['o'] = args[0], output

    def backward():
        model.zero_grad(set_to_none=True)
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            result = model(X)
        result['logits'].float().square().mean().backward()
        return result['logits']

    native = backward()
    native_grads = {name: p.grad.clone() for name, p in model.named_parameters()}
    with ExitStack() as scope:
        capture.install(model, scope)
        scope.callback(layer.attn.o_proj.register_forward_pre_hook(observe_z, prepend=True).remove)
        scope.callback(layer.attn.o_proj.register_forward_hook(observe_o).remove)
        capture.active = True
        model.eval()
        backward()
        assert not capture.local and not capture.reads and not capture.projections
        model.train()
        exact(backward(), native)
        for name, param in model.named_parameters():
            exact(param.grad, native_grads[name])
        z, dz = capture.reads[4]
        exact(z, observed['z'])
        exact(dz, observed['z'].grad)
        assert not torch.equal(z, observed['xo'])
        if 'o' in s['projections']:
            xo, do = capture.projections[4, 'o']
            exact(xo, observed['xo'])
            exact(do, observed['o'].grad)
        assert all(not tensor.requires_grad for item in capture.projections.values() for tensor in item)
        assert set(capture.projections) == {(index, site) for index in (4, 5) for site in s['projections']}
        selected = {id(weight) for _, targets in capture.targets.values() for _, weight in targets}
        capture.consume()
        assert not capture.local and not capture.reads and not capture.projections
        for name, param in model.named_parameters():
            original = native_grads[name]
            if id(param) in selected:
                torch.testing.assert_close(param.grad.norm(), original.norm())
            else:
                exact(param.grad, original)
    assert len(layer.attn.o_proj._forward_pre_hooks) == 1
    assert len(layer.attn.o_proj._forward_hooks) == 0


@pytest.mark.parametrize('kind', ['identity', 'joint'])
def test_scope_seal_snapshot_and_original_read_policy(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(base, 'snapshot_code', lambda out: (out / 'src').mkdir() or {})
    original = stage.gate_iteration, stage.clip_grad, e99.fork_copy, read.KIND, u.seal
    policy = credit.options('early', kind)
    with credit.continuation_scope(policy, True):
        assert (stage.gate_iteration is original[0]) == (kind == 'identity')
        assert (stage.clip_grad is original[1]) == (kind == 'identity')
        fork = base.options('e70a2', 430000, RATE, 'native', 1., 0, 'identity', 0., 'all', True)
        assert fork['e145'] == read.options(mode='output')
        assert base.schedule(base.START, False)[0] == 4096
        code = base.snapshot_code(tmp_path)
        u.seal(tmp_path, dict(kind='v5_e129_continue_pilot', settings=dict(fork=fork), code=code))
    assert (stage.gate_iteration, stage.clip_grad, e99.fork_copy, read.KIND, u.seal) == original
    meta = u.read(tmp_path / 'manifest.json')
    assert meta['kind'] == credit.KIND + '_pilot'
    assert meta['settings'] == u.read(tmp_path / 'settings.json') == dict(fork=fork, e163=policy)
    assert {'e162_between.py', 'e163_credit.py', 'test_e163_credit.py'} <= {Path(name).name for name in code}
    for name, sha in code.items():
        assert u.sha(tmp_path / 'src' / Path(name).name) == sha
    u.check_files(tmp_path, meta['files'])


def test_cli_defaults_and_invalid_policy():
    args = credit.parse_args(['trial', '--kind', 'drop', '--pilot'])
    assert vars(args) == dict(tag='trial', part='late', kind='drop', parent='e70a2', stream_start=430000,
                              lr=RATE, pilot=True)
    assert credit.PARTS == {'late': (4, 5), 'early': (0, 1), 'all': tuple(range(6))}
    with pytest.raises(ValueError):
        credit.options('early', 'other')
