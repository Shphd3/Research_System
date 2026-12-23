"""Continue one sealed E70 parent with a newly attached response gate."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
from types import MethodType
from unittest.mock import patch

import torch
from torch import nn

import e129_continue as base
import e131_pool as pool
import e137_path
import e138_response
import e140_agree as agree
import e142_echo as echo
from e125_route import _check_base_arch


e99, e70, engine, u = base.e99, base.e70, base.engine, base.u
FAMILIES = ('echo', 'agree', 'native')
HEADS = ('native', 'beta')
KINDS = {'echo': echo, 'agree': agree}
DEFAULT_MODES = {'echo': 'align', 'agree': 'response', 'native': 'identity'}
_native_build = engine.build
_native_options = base.options


def options(head, family, mode, site, layers, strength, old_write):
    if head not in HEADS or family not in FAMILIES:
        raise ValueError('Invalid E145 head or gate family')
    if mode is None:
        mode = DEFAULT_MODES[family]
    if family == 'echo':
        gate = echo.options(mode, site, layers, strength, old_write)
    elif family == 'agree':
        gate = agree.options(mode, strength, layers, old_write)
    else:
        if mode != 'identity':
            raise ValueError('The native family requires identity mode')
        gate = None
    return dict(head=head, family=family, gate=gate)


def head_policy(head):
    return dict(site='head', rule=head, mix=.999 if head == 'beta' else 0., delay=0, layers='all')


def _layers(policy):
    family, gate = policy['family'], policy['gate']
    if family == 'native' or gate['mode'] == 'identity':
        return ()
    if family == 'echo':
        return echo.LAYERS[gate['layers']]
    return agree.layer_indices(gate['layers'])


def attach(model, opt, policy):
    """Attach zero gates to the live parent and append one separate AdamW group."""
    indices = _layers(policy)
    if not indices:
        return ()
    family, gate = policy['family'], policy['gate']
    router_ids = {id(model.layers[i].router.weight) for i in indices}
    parent_group, = (group for group in opt.param_groups
                     if router_ids <= {id(p) for p in group['params']})
    params = []
    if family == 'echo':
        model.e142_spec = gate
        model.e142_layers = indices
        model.e142_sources = tuple(i - 1 for i in indices) if gate['mode'] in echo._PAIR_MODES else ()
        for i in indices:
            layer = model.layers[i]
            layer.e142_scale = nn.Parameter(layer.router.weight.new_zeros(model.dim))
            params.append(layer.e142_scale)
        model.forward = MethodType(echo._forward, model)
        model.groups = MethodType(echo._groups, model)
    else:
        model.e140_layers = indices
        forward = agree._make_forward(gate['mode'], gate['strength'], gate['old_write'])
        for i in indices:
            layer = model.layers[i]
            layer.e140_gate = nn.Parameter(layer.router.weight.new_zeros(2, model.dim))
            layer.forward = MethodType(forward, layer)
            params.append(layer.e140_gate)
        model.groups = MethodType(agree._groups, model)
    group = {key: value for key, value in parent_group.items() if key != 'params'}
    group.update(params=params, lr=parent_group['lr'].clone())
    opt.add_param_group(group)
    return tuple(params)


def _norm(grads):
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, 2.)), 2.)


@torch.no_grad()
def clip_grad(model, extra):
    """Use the original reduction order for the inherited parameter norm."""
    extra_ids = {id(p) for p in extra}
    base_grads = [p.grad for p in model.parameters() if id(p) not in extra_ids and p.grad is not None]
    extra_grads = [p.grad for p in extra if p.grad is not None]
    native = _norm(base_grads)
    norm = native
    if extra_grads:
        added = _norm(extra_grads)
        norm = torch.where(added == 0, native, (native.square() + added.square()).sqrt())
    factor = (1. / (norm + 1.e-6)).clamp(max=1.)
    torch._foreach_mul_(base_grads + extra_grads, factor)
    return norm


def gate_iteration(cfg, model, opt, x, y, lr, guard=None):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group['lr'].copy_(lr * group['scale'])
    total, ce, aux, loads, teaching = engine.objective(cfg, model, x, y)
    total.backward()
    norm = clip_grad(model, opt.param_groups[-1]['params'])
    opt.step()
    if guard is not None:
        guard.apply(model)
    model.update_balance(loads)
    return torch.stack([ce.detach(), aux.detach(), norm.detach(), total.detach(),
                        *loads.detach().flatten().unbind(), *teaching])


def _verify_clocks(optimizer, step, extra_count):
    groups, state = optimizer['param_groups'], optimizer['state']
    ids = [key for group in groups for key in group['params']]
    assert len(ids) == len(set(ids)) and set(ids) == set(state)
    new_ids = set(groups[-1]['params']) if extra_count else set()
    assert len(new_ids) == extra_count
    for key in ids:
        assert state[key]['step'].item() == step - (base.START if key in new_ids else 0)


def _snapshot(model, opt):
    device = model.lm_head.weight.device.type
    state = (model.state_dict(), opt.state_dict(), engine.store_rng(device))
    return engine.snapshot(state) if device == 'cuda' else state


def load_checkpoint(path, *, sha256):
    """Reload a sealed E145 payload, including both clocks and RNG."""
    assert u.sha(path) == sha256
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg, spec = saved['config'], saved['fork_config']
    policy = spec['e145']
    arch = dict(cfg['arch'])
    assert arch.pop('e145') == policy
    family, gate = policy['family'], policy['gate']
    assert options(policy['head'], family, **(
        dict(mode=None, site='k', layers='all', strength=1., old_write=0) if family == 'native' else
        dict(site='k', **gate) if family == 'agree' else gate)) == policy
    assert spec['start'] == base.START and spec['rule'] == 'shared' and saved['perm'] is None
    upstream = spec['e129']
    expected_fork = _native_options(spec['parent'], upstream['stream_start'], upstream['lr'],
                                    'native', 1., 0, 'identity', 0., 'all', spec['pilot'])
    assert expected_fork == {key: value for key, value in spec.items() if key != 'e145'}
    stop, _, saves = base.schedule(spec['start'], spec['pilot'])
    step = saved['step']
    assert step in saves and base.START < step <= stop and step == saved['data_cursor']
    assert saved['coordinate'] == e70.COORDINATE and saved['tokens'] == step * e99.TOKENS_PER_STEP
    _check_base_arch(arch)
    with patch.object(engine, 'build', _native_build):
        model, opt = engine.make_model(dict(cfg, arch=arch))
    extra = attach(model, opt, policy)
    _verify_clocks(saved['optimizer'], step, len(extra))
    model.load_state_dict(saved['model'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    for group in opt.param_groups:
        group['lr'] = group['lr'].to(group['params'][0].device)
    engine.load_rng(saved['rng'])
    e99.exact_tree(_snapshot(model, opt), (saved['model'], saved['optimizer'], saved['rng']))
    assert u.sha(path) == sha256
    return model, opt, saved


def audit_reload(path, digest, model, opt, x, tail, spec, perm, stop):
    expected_model, expected_opt, expected_rng = _snapshot(model, opt)
    restored, restored_opt, saved = load_checkpoint(path, sha256=digest)
    assert saved['step'] == stop and saved['fork_config'] == spec
    e99.exact_tree(saved['perm'], perm)
    actual_model, actual_opt, actual_rng = _snapshot(restored, restored_opt)
    e99.exact_tree(actual_model, expected_model)
    e99.exact_tree(actual_opt, expected_opt)
    e99.exact_tree(actual_rng, expected_rng)
    extra_count = len(_layers(spec['e145']))
    _verify_clocks(actual_opt, stop, extra_count)
    assert set(restored_opt.state) == set(restored.parameters())
    for p in restored.parameters():
        state = restored_opt.state[p]
        assert all(torch.isfinite(state[key]).all() for key in ('exp_avg', 'exp_avg_sq'))
        assert torch.isfinite(p).all()
    lr = spec['e129']['lr']
    for group in restored_opt.param_groups:
        expected_lr = group['lr'].new_tensor(lr).mul_(group['scale'])
        torch.testing.assert_close(group['lr'], expected_lr, atol=0, rtol=0)
    with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16):
        expected = e99.predict(model, x, tail, spec, perm)
        actual = e99.predict(restored, x, tail, spec, saved['perm'])
    e99.exact_tree(actual, expected)
    return dict(step=stop, tokens=saved['tokens'], data_cursor=saved['data_cursor'], exact=True,
                logits_batch='next_train' if stop < base.END else 'first_dev',
                inherited_optimizer_step=stop, gate_optimizer_step=stop - base.START if extra_count else None)


@contextmanager
def continuation_scope(policy, pilot):
    native_options, native_snapshot, native_seal = base.options, base.snapshot_code, u.seal
    native_copy, native_save = e99.fork_copy, e99.save_checkpoint
    indices = _layers(policy)
    suffix = '_pilot' if pilot else ''

    def continuation_options(*args, **kwargs):
        return dict(native_options(*args, **kwargs), e145=policy)

    def fork_copy(model, opt, spec, x, tail, perm):
        assert spec['start'] == base.START and spec['rule'] == 'shared' and perm is None
        assert spec['e145'] == policy
        if not indices:
            return native_copy(model, opt, spec, x, tail, perm)
        rng = engine.store_rng(x.device.type)
        with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16):
            expected = model(x)
        extra = attach(model, opt, policy)
        with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16):
            actual = model(x)
        e99.exact_tree(actual, expected)
        e99.exact_tree(engine.store_rng(x.device.type), rng)
        assert all(torch.count_nonzero(p) == 0 and p not in opt.state for p in extra)
        return dict(exact_logits=True, exact_aux_and_loads=True, exact_rng=True, copied={},
                    gate_layers=list(indices), gate_optimizer_step=0)

    def save_checkpoint(path, model, opt, cfg, spec, step, perm):
        marked = dict(cfg, arch=dict(cfg['arch'], e145=spec['e145']))
        native_save(path, model, opt, marked, spec, step, perm)
        saved = torch.load(path, map_location='cpu', weights_only=False)
        assert saved['step'] == saved['data_cursor'] == step and saved['fork_config'] == spec
        assert saved['config'] == marked and saved['tokens'] == step * e99.TOKENS_PER_STEP
        _verify_clocks(saved['optimizer'], step, len(indices))

    def snapshot(out):
        code = native_snapshot(out)
        script = Path(__file__).resolve()
        paths = [script, script.with_name('test_e145_stage.py'), script.with_name('test_e131_pool.py')]
        paths.extend(Path(module.__file__).resolve() for module in (pool, agree, echo, e137_path, e138_response))
        for path in paths:
            code[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return code

    def seal(out, metadata):
        if metadata['kind'] == 'v5_e129_continue' + suffix:
            assert metadata['settings']['fork']['e145'] == policy
            metadata = dict(metadata, kind='v5_e145_stage' + suffix)
        return native_seal(out, metadata)

    def wrap(native, mode, gain, delay):
        assert (mode, gain, delay) == ('native', 1., 0)
        iteration = gate_iteration if indices else native
        if policy['head'] == 'beta':
            return pool.corrected_iteration(iteration, **head_policy('beta'))
        return iteration

    # E129 reads base.load_checkpoint on entering its inner training scope.
    with patch.object(base, 'options', continuation_options), patch.object(base, 'snapshot_code', snapshot), \
            patch.object(base, 'load_checkpoint', load_checkpoint), patch.object(base, 'corrected_iteration', wrap), \
            patch.object(e99, 'fork_copy', fork_copy), patch.object(e99, 'save_checkpoint', save_checkpoint), \
            patch.object(e99, 'audit_reload', audit_reload), patch.object(u, 'seal', seal):
        yield


def run(tag, *, parent, stream_start=430000, lr=.0004, head='native', family='echo', mode=None,
        site='k', layers='all', strength=1., old_write=0, pilot=False):
    policy = options(head, family, mode, site, layers, strength, old_write)
    with continuation_scope(policy, pilot):
        return base.run(tag, parent=parent, stream_start=stream_start, lr=lr, mode='native',
                        gain=1., delay=0, gate='identity', pilot=pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', choices=e99.PARENTS, required=True)
    parser.add_argument('--stream-start', type=int, default=430000)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--head', choices=HEADS, default='native')
    parser.add_argument('--family', choices=FAMILIES, default='echo')
    parser.add_argument('--mode', choices=tuple(dict.fromkeys((*echo.MODES, *agree.MODES))))
    parser.add_argument('--site', choices=echo.SITES, default='k')
    parser.add_argument('--layers', choices=tuple(dict.fromkeys((*echo.LAYERS, *agree.LAYER_SETS))), default='all')
    parser.add_argument('--strength', type=float, default=1.)
    parser.add_argument('--old-write', type=int, choices=(0, 1), default=0)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    if args.mode is None:
        args.mode = DEFAULT_MODES[args.family]
    return args


def main(argv=None):
    args = vars(parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
