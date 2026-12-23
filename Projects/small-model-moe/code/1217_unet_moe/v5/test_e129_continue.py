from copy import deepcopy

import numpy as np
import pytest
import torch

import e129_continue as run


@pytest.mark.parametrize('mode', run.MODES)
def test_formula_and_delay(mode):
    moment = torch.tensor([[.08, -.17], [0., 0.], [.3, .07]])
    variance = torch.tensor([[.02, .05], [0., 0.], [.4, .003]])
    lr, gain, delay = .002, .3, 3
    if mode == 'eps':
        gain = .05
    initial = torch.tensor([[.01, -.02], [.3, .4], [-.1, .06]])
    state = dict(step=torch.tensor(float(run.START + delay)), exp_avg=moment, exp_avg_sq=variance)
    weight = initial.clone()
    run.correct_head(weight, state, torch.tensor(lr), mode, gain, delay)
    assert torch.equal(weight, initial)
    state['step'].add_(1)
    before = deepcopy(state)
    step = int(state['step'].item())
    m = moment.double() / (1. - .9 ** step)
    v = variance.double() / (1. - .95 ** step)
    average = v.mean(0)
    native = -lr * m / (v.sqrt() + 1e-8)
    coupled = -lr * m / (average.sqrt() + 1e-8)
    expected = {'native': native, 'scale': gain * native, 'eps': -lr * m / (v.sqrt() + gain),
                'coupled': gain * coupled,
                'floor': -lr * m / (torch.maximum(v, gain * average).sqrt() + 1e-8)}
    for name, direction, target in (('dose', native, coupled), ('orient', coupled, native)):
        value = torch.zeros_like(direction)
        for i in (0, 2):
            value[i] = gain * direction[i] / direction[i].norm() * target[i].norm()
        expected[name] = value
    run.correct_head(weight, state, torch.tensor(lr), mode, gain, delay)
    torch.testing.assert_close(weight, (initial + expected[mode] - native).float())
    assert torch.equal(weight[1], initial[1])
    run.e99.exact_tree(state, before)


def test_native_iteration_first_then_only_head_correction():
    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(2, 3, bias=False)
    model.other = torch.nn.Linear(2, 2, bias=False)
    opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(.01), betas=run.BETAS, weight_decay=.2)
    opt.param_groups[0]['scale'] = 1.

    def native(cfg, model, opt, x, y, lr, guard=None):
        opt.zero_grad(set_to_none=True)
        (model.lm_head(x).square().sum() + model.other(x).square().sum()).backward()
        opt.param_groups[0]['lr'].copy_(lr)
        opt.step()
        return y

    x, y, lr = torch.tensor([[.1, .3], [1., -.2]]), torch.tensor(7), torch.tensor(.002)
    native({}, model, opt, x, y, lr)
    for state in opt.state.values():
        state['step'].fill_(run.START)
    original, original_opt = deepcopy((model, opt))
    assert run.corrected_iteration(native, 'scale', 1., 0) is native
    assert run.corrected_iteration(native, 'native', 1., 0) is native
    step = run.corrected_iteration(native, 'scale', 1.5, 1)
    for i in (1, 2):
        assert step({}, model, opt, x, y, lr) is y
        native({}, original, original_opt, x, y, lr)
        run.e99.exact_tree(opt.state_dict(), original_opt.state_dict())
        run.e99.exact_tree(model.other.state_dict(), original.other.state_dict())
        assert torch.equal(model.lm_head.weight, original.lm_head.weight) == (i == 1)


@pytest.mark.parametrize('pilot,stop,checks', [(False, 4096, (3072, 4096)), (True, 2056, (2056,))])
def test_schedule(pilot, stop, checks):
    end, evaluates, saves = run.schedule(2048, pilot)
    assert (end, saves) == (stop, checks)
    assert evaluates == ((2048, 2056) if pilot else (2048, 2176, 2304, 2560, 3072, 3584, 3840, 4096))


def test_certificate_rejects_wrong_population_and_changed_content():
    rows = np.zeros((4, 3), dtype=np.uint16)
    start = 430000
    cert = dict(start=start, stop=start + run.e70.ROWS, rows=run.e70.ROWS, parent_rows=run.e70.ROWS,
                dev_rows=run.e70.DEV_ROWS, disjoint=True, corpus_manifest='a' * 64,
                extended_manifest='b' * 64, continuation_sha256=run.u.digest(rows), dev_sha256='c' * 64)
    args = (start, cert['corpus_manifest'], cert['extended_manifest'], rows, cert['dev_sha256'])
    run.check_certificate(cert, *args)
    for key, value in cert.items():
        with pytest.raises(AssertionError):
            run.check_certificate(dict(cert, **{key: None}), *args)
    rows[0, 0] = 7
    with pytest.raises(AssertionError):
        run.check_certificate(cert, *args)


def spec(gate='identity', value=0.):
    return run.options('e70a2', 430000, .002, 'scale', 1.5, 0, gate, value, 'late', True)


@pytest.mark.parametrize('key,value', [('lr', 0.), ('gain', float('nan')), ('delay', -1), ('value', 1.)])
def test_invalid_options(key, value):
    knobs = dict(parent='e70a2', stream_start=430000, lr=.002, mode='scale', gain=1., delay=0,
                 gate='identity', value=0., layers='all', pilot=True)
    with pytest.raises((AssertionError, ValueError)):
        run.options(**dict(knobs, **{key: value}))


@pytest.mark.parametrize('device', [
    'cpu',
    pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')),
])
def test_checkpoint_restores_recorded_gate_and_scope(tmp_path, monkeypatch, device):
    arch = dict(engine='per_layer', vocab=16, dim=8, heads=2, hidden=8, span=4, experts=4,
                depth=6, balance='aux', rotary=True)
    cfg = dict(arch=arch)
    fork = spec('route', .5)
    gate = fork['e129']['gate']
    policy = fork['e129']
    native_build = run.engine.build

    def make_model(config):
        model = run.engine.build(config['arch']).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(.002, device=device),
                                betas=run.BETAS, capturable=device == 'cuda')
        opt.param_groups[0]['scale'] = 1.
        return model, opt

    monkeypatch.setattr(run.engine, 'make_model', make_model)
    snapshot = deepcopy if device == 'cpu' else run.engine.snapshot
    snapshots = []

    def record_snapshot(state):
        result = snapshot(state)
        snapshots.append(result)
        return result

    monkeypatch.setattr(run.engine, 'snapshot', record_snapshot)
    original = (run.e99.END, run.e99.schedule, run.e99.load_checkpoint, run.engine.build,
                run.engine.rate, run.engine.iteration)
    with run.gate_scope(gate):
        model, opt = make_model(cfg)
    assert run.engine.build is native_build
    sum(p.square().sum() for p in model.parameters()).backward()
    opt.step()
    stop = 2056
    for slot in opt.state.values():
        slot['step'].fill_(stop)
    tokens = stop * run.e99.TOKENS_PER_STEP
    path = tmp_path / 'final.pt'
    torch.save(dict(config=cfg, model=model.state_dict(), optimizer=opt.state_dict(), fork_config=fork,
                    perm=None, rng=run.engine.store_rng(device), step=stop, data_cursor=stop,
                    coordinate=run.e70.COORDINATE, tokens=tokens), path)
    sha = run.u.sha(path)
    torch.rand(4)
    torch.rand(4, device=device)
    restored, restored_opt, receipt = run.load_checkpoint(path, sha256=sha)
    assert restored.e127_spec['mode'] == 'route' and receipt['config'] == cfg
    assert restored.lm_head.weight.device.type == device
    assert restored_opt.state[restored.lm_head.weight]['exp_avg'].device.type == device
    actual, = snapshots
    run.e99.exact_tree(actual, (receipt['model'], receipt['optimizer'], receipt['rng']))
    with torch.no_grad():
        x = torch.tensor([[1, 2, 3, 4]], device=device)
        run.e99.exact_tree(model(x, trace=True), restored(x, trace=True))
    with pytest.raises(AssertionError):
        run.load_checkpoint(path, sha256='wrong')
    with pytest.raises(RuntimeError, match='probe'):
        with run.training_scope(policy):
            assert run.e99.load_checkpoint is run.load_checkpoint and run.e99.END == 4096
            assert run.e99.schedule is run.schedule and run.engine.rate(cfg, stop, 4096) == policy['lr']
            assert run.engine.build(arch).e127_spec['mode'] == 'route'
            raise RuntimeError('probe')
    assert (run.e99.END, run.e99.schedule, run.e99.load_checkpoint, run.engine.build,
            run.engine.rate, run.engine.iteration) == original
    with run.training_scope(spec()['e129']):
        assert run.engine.build is native_build
