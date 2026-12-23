from pathlib import Path

import pytest
import torch

import e145_stage as stage


ARCH = dict(engine='per_layer', vocab=16, dim=8, hidden=8, heads=2, span=4,
            experts=4, depth=6, balance='aux', rotary=True)
CFG = dict(arch=ARCH, bf16=False, lb=.01)
X = torch.tensor([[1, 2, 3, 4], [2, 3, 7, 8]])
Y = (X + 1) % ARCH['vocab']
RATE = .0004


def exact(left, right):
    torch.testing.assert_close(left, right, rtol=0, atol=0)


def policy(family, head='native', **changes):
    defaults = dict(mode=None, site='k', layers='last', strength=1., old_write=0)
    return stage.options(head, family, **dict(defaults, **changes))


def make_model(cfg):
    model = stage.engine.build(cfg['arch'])
    groups = model.groups()
    router = groups.pop('router')
    opt = torch.optim.AdamW([
        dict(params=[p for group in groups.values() for p in group], lr=torch.tensor(RATE), scale=1.),
        dict(params=router, lr=torch.tensor(RATE), scale=1., weight_decay=.1),
    ], betas=stage.base.BETAS, eps=stage.base.EPS, foreach=False)
    return model, opt


def prime_parent(model, opt):
    sum(p.square().sum() for p in model.parameters()).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    for slot in opt.state.values():
        slot['step'].fill_(stage.base.START)


@pytest.mark.parametrize('family', stage.FAMILIES)
def test_attach_preserves_parent_objects_rng_bf16_forward_and_native_gradients(family):
    torch.manual_seed(145)
    model, opt = make_model(CFG)
    prime_parent(model, opt)
    params = dict(model.named_parameters())
    old_groups = tuple(opt.param_groups)
    old_group_params = tuple(tuple(group['params']) for group in old_groups)
    slots = {p: (state, dict(state)) for p, state in opt.state.items()}
    rng = torch.get_rng_state()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        expected = model(X)
        ce = torch.nn.functional.cross_entropy(expected['logits'].flatten(0, 1), Y.flatten())
    (ce + .01 * expected['aux']).backward()
    grads = {name: p.grad.clone() for name, p in params.items()}
    opt.zero_grad(set_to_none=True)
    extra = stage.attach(model, opt, policy(family))
    exact(torch.get_rng_state(), rng)
    assert [id(p) for p in params.values()] == [id(p) for name, p in model.named_parameters() if name in params]
    for group, original, old_params in zip(opt.param_groups[:len(old_groups)], old_groups, old_group_params, strict=True):
        assert group is original and tuple(map(id, group['params'])) == tuple(map(id, old_params))
    for p, (state, fields) in slots.items():
        assert opt.state[p] is state
        assert all(state[key] is value for key, value in fields.items())
        assert state['step'] == stage.base.START
    assert len(extra) == int(family != 'native')
    if extra:
        new_group = opt.param_groups[-1]
        for key in old_groups[-1].keys() - {'params', 'lr'}:
            assert new_group[key] == old_groups[-1][key]
        exact(new_group['lr'], old_groups[-1]['lr'])
        assert new_group['lr'].data_ptr() != old_groups[-1]['lr'].data_ptr()
        assert new_group['params'][0] is extra[0] and extra[0] not in opt.state
        exact(extra[0], torch.zeros_like(extra[0]))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual = model(X)
        ce = torch.nn.functional.cross_entropy(actual['logits'].flatten(0, 1), Y.flatten())
    stage.e99.exact_tree(actual, expected)
    (ce + .01 * actual['aux']).backward()
    for name, p in params.items():
        exact(p.grad, grads[name])
    if extra:
        assert torch.count_nonzero(extra[0].grad) > 0


@pytest.mark.parametrize('gate_grad', [None, 0., .5])
def test_joint_clipping_preserves_native_reduction_order(gate_grad):
    model = torch.nn.Module()
    model.params = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(i % 5 + 1)) for i in range(57)])
    generator = torch.Generator().manual_seed(145)
    native = [torch.nn.Parameter(torch.zeros_like(p)) for p in model.params]
    for p, ref in zip(model.params, native, strict=True):
        p.grad = torch.randn(p.shape, generator=generator)
        ref.grad = p.grad.clone()
    originals = [p.grad.clone() for p in model.params]
    extra = ()
    if gate_grad is not None:
        model.extra = torch.nn.Parameter(torch.zeros(3))
        model.extra.grad = torch.full_like(model.extra, gate_grad)
        extra = (model.extra,)
    norm = stage.clip_grad(model, extra)
    ref_norm = torch.nn.utils.clip_grad_norm_(native, 1., foreach=True)
    if not gate_grad:
        exact(norm, ref_norm)
        for p, ref in zip(model.params, native, strict=True):
            exact(p.grad, ref.grad)
    else:
        oracle = torch.cat([*originals, torch.full((3,), gate_grad)]).double().norm()
        torch.testing.assert_close(norm.double(), oracle)
        factor = (1. / (norm + 1.e-6)).clamp(max=1.)
        for p, old in zip(model.params, originals, strict=True):
            exact(p.grad, old * factor)
        exact(extra[0].grad, torch.full_like(extra[0], gate_grad) * factor)


@pytest.mark.parametrize('family', stage.FAMILIES)
def test_checkpoint_restores_both_clocks_next_forward_and_rng(tmp_path, monkeypatch, family):
    monkeypatch.setattr(stage.engine, 'make_model', make_model)
    monkeypatch.setattr(stage.engine, 'snapshot', lambda state: state)
    # engine.pack_rng explicitly requests CUDA. The test optimizer and model are on CPU.
    _store_rng = stage.engine.store_rng
    monkeypatch.setattr(stage.engine, 'store_rng', lambda _device: _store_rng('cpu'))
    torch.manual_seed(1450)
    model, opt = make_model(CFG)
    prime_parent(model, opt)
    settings = policy(family)
    stop, evals, saves = stage.base.schedule(stage.base.START, True)
    assert (stop, evals, saves) == (2056, (2048, 2056), (2056,))
    path = tmp_path / 'final.pt'
    with stage.continuation_scope(settings, True):
        spec = stage.base.options('e70a2', 430000, RATE, 'native', 1., 0, 'identity', 0., 'all', True)
        stage.e99.fork_copy(model, opt, spec, X, None, None)
        native = stage.engine.iteration
        with stage.base.training_scope(spec['e129']):
            assert stage.e99.load_checkpoint is stage.load_checkpoint
            assert stage.engine.iteration is (native if family == 'native' else stage.gate_iteration)
            for _ in range(stop - stage.base.START):
                stage.engine.iteration(CFG, model, opt, X, Y, torch.tensor(RATE))
            stage.e99.save_checkpoint(path, model, opt, CFG, spec, stop, None)
            receipt = stage.e99.audit_reload(path, stage.u.sha(path), model, opt, X.flip(1), None, spec, None, stop)
            assert CFG['arch'] == ARCH and 'e145' not in CFG['arch']
            saved = torch.load(path, map_location='cpu', weights_only=False)
            assert saved['config'] == dict(CFG, arch=dict(ARCH, e145=settings))
            assert saved['fork_config'] == spec
            saved['fork_config']['e129']['gain'] = 2.
            bad_path = tmp_path / 'wrong_policy.pt'
            torch.save(saved, bad_path)
            with pytest.raises(AssertionError):
                stage.e99.load_checkpoint(bad_path, sha256=stage.u.sha(bad_path))
    assert receipt['exact'] and receipt['inherited_optimizer_step'] == stop
    assert receipt['gate_optimizer_step'] == (None if family == 'native' else 8)
    rng = torch.get_rng_state()
    torch.rand(3)
    restored, restored_opt, saved = stage.load_checkpoint(path, sha256=stage.u.sha(path))
    exact(torch.get_rng_state(), rng)
    stage.e99.exact_tree(restored(X.flip(1)), model(X.flip(1)))
    stage.e99.exact_tree(restored_opt.state_dict(), opt.state_dict())
    with pytest.raises(TypeError):
        stage.engine.build(saved['config']['arch'])
    with pytest.raises(AssertionError):
        stage.load_checkpoint(path, sha256='wrong')
    last = saved['optimizer']['param_groups'][-1]['params'][0]
    saved['optimizer']['state'][last]['step'].add_(1)
    torch.save(saved, path)
    with pytest.raises(AssertionError):
        stage.load_checkpoint(path, sha256=stage.u.sha(path))


def test_scope_wraps_beta_only_and_preserves_e129_timeline(monkeypatch):
    calls = []
    monkeypatch.setattr(stage.pool, 'corrected_iteration', lambda fn, **spec: calls.append((fn, spec)) or fn)
    original = stage.base.options, stage.base.load_checkpoint, stage.e99.audit_reload, stage.engine.iteration
    for head in stage.HEADS:
        with stage.continuation_scope(policy('native', head), False):
            fork = stage.base.options('e70b', 430000, RATE, 'native', 1., 0, 'identity', 0., 'all', False)
            assert fork['e145']['head'] == head and fork['rule'] == 'shared'
            with stage.base.training_scope(fork['e129']):
                end, evals, saves = stage.e99.schedule(fork['start'], False)
                assert end == 4096 and saves == (3072, 4096)
                assert evals == (2048, 2176, 2304, 2560, 3072, 3584, 3840, 4096)
                assert stage.e99.END == end and stage.e99.audit_reload is stage.audit_reload
                assert stage.engine.iteration is original[3]
    assert calls == [(original[3], dict(site='head', rule='beta', mix=.999, delay=0, layers='all'))]
    assert (stage.base.options, stage.base.load_checkpoint, stage.e99.audit_reload, stage.engine.iteration) == original


def test_snapshot_and_distinct_seal(tmp_path, monkeypatch):
    placeholder = tmp_path / 'ancestor.py'
    placeholder.write_text('ancestor\n')
    out = tmp_path / 'run'
    out.mkdir()

    def upstream_snapshot(out):
        src = out / 'src'
        src.mkdir()
        (src / placeholder.name).write_bytes(placeholder.read_bytes())
        return {str(placeholder): stage.u.sha(placeholder)}

    monkeypatch.setattr(stage.base, 'snapshot_code', upstream_snapshot)
    settings = policy('echo')
    with stage.continuation_scope(settings, True):
        hashes = stage.base.snapshot_code(out)
        assert {'ancestor.py', 'e145_stage.py', 'test_e145_stage.py', 'e131_pool.py', 'test_e131_pool.py',
                'e140_agree.py', 'e142_echo.py', 'e137_path.py', 'e138_response.py'} == {
                    path.name for path in (out / 'src').iterdir()}
        for path, digest in hashes.items():
            assert stage.u.sha(out / 'src' / Path(path).name) == digest
        stage.u.seal(out, dict(kind='v5_e129_continue_pilot', settings=dict(fork=dict(e145=settings))))
    manifest = stage.u.read(out / 'manifest.json')
    assert manifest['kind'] == 'v5_e145_stage_pilot'
    stage.u.check_files(out, manifest['files'])


def test_cli_and_family_constraints():
    defaults = stage.parse_args(['demo', '--parent', 'e70a2'])
    assert (defaults.stream_start, defaults.lr, defaults.head, defaults.family, defaults.mode,
            defaults.site, defaults.layers, defaults.strength, defaults.old_write, defaults.pilot) == (
                430000, RATE, 'native', 'echo', 'align', 'k', 'all', 1., 0, False)
    assert stage.parse_args(['demo', '--parent', 'e70b', '--family', 'agree', '--pilot']).mode == 'response'
    assert stage.parse_args(['demo', '--parent', 'e70b', '--family', 'native']).mode == 'identity'
    assert policy('echo', strength=0.)['gate']['strength'] == 0.
    for family, changes in [('echo', dict(mode='response')), ('echo', dict(site='router', old_write=1)),
                            ('echo', dict(layers='first')), ('echo', dict(strength=5.)),
                            ('agree', dict(mode='align')), ('agree', dict(layers='fifth')),
                            ('native', dict(mode='align'))]:
        with pytest.raises(ValueError):
            policy(family, **changes)
    for arg in (['--parent', 'other'], ['--head', 'floor'], ['--old-write', '2']):
        with pytest.raises(SystemExit):
            stage.parse_args(['demo', '--parent', 'e70a2', *arg])
    for changes in (dict(stream_start=0), dict(lr=0.)):
        with pytest.raises(AssertionError):
            stage.run('demo', parent='e70a2', **changes)
