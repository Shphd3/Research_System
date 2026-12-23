from copy import deepcopy
from pathlib import Path

import pytest
import torch

import e154_frontier as frontier
import e156_rates as rates
from test_e145_stage import CFG, RATE, X, Y, exact, make_model, prime_parent
from test_e154_frontier import inputs


read, base, engine, e99, u = rates.read, rates.base, rates.engine, rates.e99, rates.u


def membership(opt):
    return {p: group for group in opt.param_groups for p in group['params']}


def test_group_split_keeps_parent_slots_and_inherited_order():
    model, _ = make_model(CFG)
    groups = model.groups()
    opt = torch.optim.AdamW([
        dict(params=groups['qk'], lr=torch.tensor(RATE), scale=1., weight_decay=.1),
        dict(params=groups['vo'], lr=torch.tensor(RATE), scale=1., weight_decay=.2),
        dict(params=groups['rest'], lr=torch.tensor(RATE), scale=1.),
        dict(params=groups['router'] + groups['experts'], lr=torch.tensor(RATE), scale=1.),
    ], betas=base.BETAS, eps=base.EPS, foreach=False)
    prime_parent(model, opt)
    old = tuple(opt.param_groups)
    original = {p: (slot, dict(slot)) for p, slot in opt.state.items()}
    rng = torch.get_rng_state()
    scales = rates.options(.5, 2., 1.)
    rates.split_groups(model, opt, scales)
    gates = read.attach(model, opt, read.options(mode='output'))
    assert len(opt.param_groups) == 6
    assert opt.param_groups[0] is old[2] and opt.param_groups[1] is old[3]
    assert membership(opt)[model.lm_head.weight] is old[2]
    assert list(map(id, opt.param_groups[-1]['params'])) == list(map(id, gates))
    assert all(p not in opt.state for p in gates)
    for p, (slot, fields) in original.items():
        assert opt.state[p] is slot and all(slot[key] is value for key, value in fields.items())
    for group, site, source, params in zip(opt.param_groups[2:5], rates.SITES, (old[0], old[1], old[1]),
                                            (groups['qk'], groups['vo'][::2], groups['vo'][1::2]), strict=True):
        assert group['e156_site'] == site
        assert list(map(id, group['params'])) == list(map(id, params))
        assert group['weight_decay'] == source['weight_decay']
        assert group['scale'] == scales[site + '_scale']
        exact(group['lr'], torch.tensor(RATE * group['scale']))
    assert len({g['lr'].data_ptr() for g in opt.param_groups}) == len(opt.param_groups)
    exact(rng, torch.get_rng_state())


@pytest.mark.parametrize('mode', rates.MODES)
@pytest.mark.parametrize('multipliers', [(1., 1., 1.), (.5, 2., 1.), (1., .5, 2.)])
def test_split_updates_match_parameterwise_rate(mode, multipliers):
    torch.manual_seed(156)
    reference, native_opt = make_model(CFG)
    prime_parent(reference, native_opt)
    model, opt = deepcopy((reference, native_opt))
    rates.split_groups(model, opt, rates.options(*multipliers))
    policy = read.options(mode=mode)
    read.attach(reference, native_opt, policy)
    read.attach(model, opt, policy)
    stage = read.stage
    native_step = engine.iteration if mode == 'native' else stage.gate_iteration
    first = stage.pool.corrected_iteration(native_step, **stage.head_policy('beta'))
    second = stage.pool.corrected_iteration(native_step, **stage.head_policy('beta'))
    start = {name: p.detach().clone() for name, p in reference.named_parameters()}
    stats = first(CFG, reference, native_opt, X, Y, torch.tensor(RATE))
    actual = second(CFG, model, opt, X, Y, torch.tensor(RATE))
    exact(actual, stats)
    groups = membership(opt)
    for name, ref in reference.named_parameters():
        param = model.get_parameter(name)
        exact(param.grad, ref.grad)
        e99.exact_tree(opt.state[param], native_opt.state[ref])
        scale = groups[param]['scale']
        if scale == 1.:
            exact(param, ref)
        else:
            expected = (ref.detach() - start[name]) * scale
            assert expected.count_nonzero() > 0
            torch.testing.assert_close(param.detach() - start[name], expected, atol=1.e-7, rtol=0)


@pytest.mark.parametrize('mode', rates.MODES)
def test_parent_load_audit_and_independent_checkpoint(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(engine, 'make_model', make_model)
    monkeypatch.setattr(engine, 'snapshot', lambda state: state)
    store_rng = engine.store_rng
    monkeypatch.setattr(engine, 'store_rng', lambda _device: store_rng('cpu'))
    model, opt = make_model(CFG)
    prime_parent(model, opt)
    parent, final = tmp_path / 'parent.pt', tmp_path / 'final.pt'
    slots = dict(opt.state)
    monkeypatch.setattr(base, 'open_inputs', lambda *_: (CFG, parent))

    def load(cfg, path, live_model, live_opt):
        assert cfg is CFG and path == parent and live_model is model and live_opt is opt
        assert len(opt.param_groups) == 2
        return base.START, base.START * e99.TOKENS_PER_STEP

    monkeypatch.setattr(engine, 'load_state', load)
    original = engine.load_state, engine.make_model, read._stage_load, read._continuation_config, read.KIND
    scales = rates.options(.5, 2., 1.)

    def run(tag, *, parent, stream_start, lr, mode, gain, delay, gate, pilot):
        cfg, path = base.open_inputs(parent, stream_start)
        assert cfg['e156'] == scales and 'e156' not in CFG
        assert engine.load_state(cfg, path, model, opt) == (base.START, base.START * e99.TOKENS_PER_STEP)
        assert all(opt.state[p] is state for p, state in slots.items())
        spec = base.options(parent, stream_start, lr, mode, gain, delay, gate, 0., 'all', pilot)
        receipt = e99.fork_copy(model, opt, spec, X, None, None)
        assert receipt['exact_logits']
        stop, _, _ = base.schedule(base.START, pilot)
        with base.training_scope(spec['e129']):
            for _ in range(stop - base.START):
                engine.iteration(cfg, model, opt, X, Y, torch.tensor(lr))
            e99.save_checkpoint(final, model, opt, cfg, spec, stop, None)
            return e99.audit_reload(final, u.sha(final), model, opt, X, None, spec, None, stop)

    monkeypatch.setattr(base, 'run', run)
    receipt = rates.run('trial', mode=mode, qk_scale=.5, v_scale=2., pilot=True)
    assert receipt['exact'] and receipt['gate_optimizer_step'] == (8 if mode == 'output' else None)
    assert (engine.load_state, engine.make_model, read._stage_load, read._continuation_config, read.KIND) == original
    digest = u.sha(final)
    with pytest.raises(AssertionError):
        rates.load_checkpoint(final, sha256='wrong')
    rng = torch.get_rng_state()
    torch.rand(3)
    restored, optimizer, saved = rates.load_checkpoint(final, sha256=digest)
    exact(rng, torch.get_rng_state())
    assert saved['config']['e156'] == scales
    e99.exact_tree(model(X), restored(X))
    e99.exact_tree(opt.state_dict(), optimizer.state_dict())

    groups = saved['optimizer']['param_groups']
    pos = next(i for i, group in enumerate(groups) if group['e156_site'] == 'qk') if False else -3 - (mode == 'output')
    assert groups[pos]['e156_site'] == 'qk'
    bad_policy = deepcopy(saved)
    bad_policy['config']['e156']['qk_scale'] = 2.
    wrong_rate = deepcopy(saved)
    wrong_rate['optimizer']['param_groups'][pos]['lr'].mul_(2.)
    wrong_order = deepcopy(saved)
    wrong_order['optimizer']['param_groups'][pos]['params'].reverse()
    wrong_slot = deepcopy(saved)
    key = groups[pos]['params'][0]
    wrong_slot['optimizer']['state'][key]['exp_avg'] = torch.zeros(1)
    for damaged in (bad_policy, wrong_rate, wrong_order, wrong_slot):
        path = tmp_path / 'damaged.pt'
        torch.save(damaged, path)
        with pytest.raises(AssertionError):
            rates.load_checkpoint(path, sha256=u.sha(path))
        assert engine.make_model is original[1] and read._stage_load is original[2]


@pytest.mark.parametrize('panel,pilot', [(None, False), (None, True), ('early', False), ('late', True)])
def test_snapshot_seal_and_optional_frontier(tmp_path, monkeypatch, inputs, panel, pilot):
    out = tmp_path / 'trial'
    out.mkdir()

    def snapshot(folder):
        (folder / 'src').mkdir()
        return {}

    monkeypatch.setattr(base, 'snapshot_code', snapshot)
    scope = base.schedule, base.open_inputs, base.snapshot_code, u.seal
    upstream = base.schedule(base.START, pilot)

    def run(tag, *, parent, stream_start, lr, mode, gain, delay, gate, pilot):
        _, _, fingerprint, *_ = base.open_inputs(parent, stream_start)
        fork = base.options(parent, stream_start, lr, mode, gain, delay, gate, 0., 'all', pilot)
        _, coords, _ = base.schedule(fork['start'], pilot)
        assert (coords == upstream[1]) == (pilot or panel is None)
        settings = dict(fork=fork, evaluation_coordinates=coords, origin_fingerprint=fingerprint)
        suffix = '_pilot' if pilot else ''
        u.seal(out, dict(kind='v5_e129_continue' + suffix, settings=settings, code=base.snapshot_code(out)))
        return out

    monkeypatch.setattr(base, 'run', run)
    assert rates.run('trial', stream_start=303970, qk_scale=2., panel=panel, pilot=pilot) == out
    manifest = u.read(out / 'manifest.json')
    suffix = '_pilot' if pilot else ''
    assert manifest['e156'] == rates.options(qk_scale=2.)
    assert manifest['kind'] == (rates.KIND if panel is None else frontier.KIND) + suffix
    assert ('panel.json' in manifest['files']) == (panel is not None)
    if panel is not None:
        assert manifest['upstream_kind'] == rates.KIND + suffix
        assert {'e154_frontier.py', 'test_e154_frontier.py'} <= {Path(path).name for path in manifest['code']}
    assert {'e156_rates.py', 'test_e156_rates.py'} <= {Path(path).name for path in manifest['code']}
    for path, digest in manifest['code'].items():
        assert u.sha(out / 'src' / Path(path).name) == digest
    u.check_files(out, manifest['files'])
    assert (base.schedule, base.open_inputs, base.snapshot_code, u.seal) == scope


def test_cli_and_invalid_rates():
    assert vars(rates.parse_args(['trial'])) == dict(tag='trial', parent='e70a2', stream_start=430000,
        lr=RATE, mode='native', qk_scale=1., v_scale=1., o_scale=1., panel=None, pilot=False)
    for flag in ('--qk-scale', '--v-scale', '--o-scale'):
        with pytest.raises(SystemExit):
            rates.parse_args(['trial', flag, '1.5'])
    with pytest.raises(ValueError):
        rates.run('trial', mode='delta')
    with pytest.raises(ValueError):
        rates.run('trial', v_scale=0.)
