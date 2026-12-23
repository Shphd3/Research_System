"""Compare native Top-2 balancing and per-head attention read corrections."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
from types import MethodType
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import e145_stage as stage
from per_layer import PerLayer
from pyramid import _disable_autocast


base, e99, engine, u = stage.base, stage.e99, stage.engine, stage.u
MODES = ('native', 'delta', 'output', 'local', 'static')
BALANCES = ('aux', 'none', 'bal')
LB = (0., .001, .01, .03)
LAYERS = {'all': tuple(range(6)), 'early': (0, 1, 2), 'late': (3, 4, 5), 'fifth': (4,)}
KIND = 'v5_e149_read'
_stage_load = stage.load_checkpoint


def options(head='beta', family='read', *, mode='delta', balance='aux', lb=.01,
            layers='all', strength=1.):
    if family != 'read' or head not in stage.HEADS or mode not in MODES or layers not in LAYERS:
        raise ValueError('Invalid E149 family, head, mode or layer selection')
    if balance not in BALANCES or lb not in LB or (balance == 'aux') != (lb > 0.):
        raise ValueError('E149 requires positive lb for aux and lb=0 for none or bal')
    if strength not in (0., 1.):
        raise ValueError('E149 strength must be 0 or 1')
    return dict(head=head, family=family, gate=dict(mode=mode, balance=balance, lb=lb,
                                                   layers=layers, strength=strength))


def layer_indices(policy):
    spec = policy['gate']
    return () if spec['mode'] == 'native' else LAYERS[spec['layers']]


def read_correction(x, v, z, gate, *, mode, strength):
    """Modify the merged head input to O using the actual input and output of V."""
    with _disable_autocast(z.device):
        dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        weight, bias = gate[:, :-1].to(dtype), gate[:, -1].to(dtype)
        score = bias if mode == 'static' else F.linear(x.detach().to(dtype), weight, bias)
        alpha = (strength * score.tanh()).to(z.dtype).unsqueeze(-1)
    heads = bias.numel()
    read = z.unflatten(-1, (heads, -1))
    if mode == 'output':
        direction = read
    else:
        local = v.unflatten(-1, (heads, -1))
        direction = local if mode == 'local' else read - local
    return (read + alpha * direction).flatten(-2)


def _install_hooks(layer, mode, strength):
    pending = None

    def remember(_module, args, output):
        nonlocal pending
        pending = args[0], output

    def correct(_module, args):
        nonlocal pending
        x, v = pending
        pending = None
        return (read_correction(x, v, args[0], layer.e149_gate, mode=mode, strength=strength),)

    layer.attn.v_proj.register_forward_hook(remember)
    layer.attn.o_proj.register_forward_pre_hook(correct)


def _groups(self):
    groups = PerLayer.groups(self)
    groups['router'].extend(self.layers[i].e149_gate for i in self.e149_layers)
    return groups


def attach(model, opt, policy):
    """Switch balancing on the loaded parent and allocate one AdamW group for the read gates."""
    spec = policy['gate']
    if spec['balance'] == 'bal':
        model.balance = 'bal'
        model.register_buffer('balance_bias', model.lm_head.weight.new_zeros(model.depth, model.experts))
    indices = layer_indices(policy)
    if not indices:
        return ()
    routers = {id(model.layers[i].router.weight) for i in indices}
    parent_group, = (group for group in opt.param_groups
                     if routers <= {id(p) for p in group['params']})
    added = []
    for i in indices:
        layer = model.layers[i]
        layer.e149_gate = nn.Parameter(layer.router.weight.new_zeros(layer.heads, layer.dim + 1))
        _install_hooks(layer, spec['mode'], spec['strength'])
        added.append(layer.e149_gate)
    model.e149_layers = indices
    model.groups = MethodType(_groups, model)
    group = {key: value for key, value in parent_group.items() if key != 'params'}
    group.update(params=added, lr=parent_group['lr'].clone())
    opt.add_param_group(group)
    return tuple(added)


@contextmanager
def _gate_scope():
    with patch.object(stage, 'options', options), patch.object(stage, '_layers', layer_indices), \
            patch.object(stage, 'attach', attach):
        yield


def _continuation_config(cfg, spec):
    derived = dict(cfg, lb=spec['lb'], e149_balance=spec['balance'])
    if 'registry' in cfg and 'balance' in cfg['registry']:
        registry = cfg['registry']
        balance = dict(registry['balance'], coefficient=derived['lb'],
                       selection_bias_step=.001 if spec['balance'] == 'bal' else 0.)
        derived['registry'] = dict(registry, balance=balance)
    return derived


def _load_checked(path, *, sha256):
    model, opt, saved = _stage_load(path, sha256=sha256)
    spec, cfg = saved['fork_config']['e145']['gate'], saved['config']
    assert (cfg['e149_balance'], cfg['lb']) == (spec['balance'], spec['lb'])
    assert cfg == _continuation_config(cfg, spec), 'E149 registry balance does not match the saved policy'
    return model, opt, saved


def load_checkpoint(path, *, sha256):
    """Rebuild the read gates and balancing state before the E145 strict load and clock checks."""
    with _gate_scope():
        return _load_checked(path, sha256=sha256)


@contextmanager
def continuation_scope(policy, pilot):
    native_inputs, native_load_state = base.open_inputs, engine.load_state
    native_snapshot, native_seal = base.snapshot_code, u.seal
    parent_cfg = parent_path = None
    spec = policy['gate']
    indices = layer_indices(policy)
    suffix = '_pilot' if pilot else ''

    def open_inputs(parent, start):
        nonlocal parent_cfg, parent_path
        parent_cfg, parent_path, *rest = native_inputs(parent, start)
        return (_continuation_config(parent_cfg, spec), parent_path, *rest)

    def load_parent(cfg, path, model, opt):
        assert path == parent_path
        assert cfg == _continuation_config(parent_cfg, spec)
        return native_load_state(parent_cfg, path, model, opt)

    def snapshot(out):
        hashes = native_snapshot(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e149_read.py')):
            hashes[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return hashes

    def seal(out, metadata):
        if metadata['kind'] == 'v5_e145_stage' + suffix:
            assert metadata['settings']['fork']['e145'] == policy
            metadata = dict(metadata, kind=KIND + suffix)
        return native_seal(out, metadata)

    with _gate_scope(), patch.object(stage, 'load_checkpoint', _load_checked), \
            patch.object(base, 'open_inputs', open_inputs), patch.object(engine, 'load_state', load_parent), \
            patch.object(base, 'snapshot_code', snapshot), patch.object(u, 'seal', seal), \
            stage.continuation_scope(policy, pilot):
        stage_copy = e99.fork_copy

        def fork_copy(model, opt, fork, x, tail, perm):
            receipt = stage_copy(model, opt, fork, x, tail, perm)
            if not indices and spec['balance'] == 'bal':
                rng = engine.store_rng(x.device.type)
                with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16):
                    expected = model(x)
                    attach(model, opt, policy)
                    actual = model(x)
                e99.exact_tree(actual, expected)
                e99.exact_tree(engine.store_rng(x.device.type), rng)
            allocated = len(indices) * model.heads * (model.dim + 1)
            active_per_head = 1 if spec['mode'] == 'static' else model.dim + 1
            active = len(indices) * model.heads * active_per_head if spec['strength'] else 0
            return dict(receipt, gate_parameters=allocated, effective_gate_parameters=active)

        with patch.object(e99, 'fork_copy', fork_copy):
            yield


def run(tag, *, parent='e70a2', stream_start=430000, lr=.0004, head='beta', mode='delta',
        balance='aux', lb=.01, layers='all', strength=1., pilot=False):
    policy = options(head, mode=mode, balance=balance, lb=lb, layers=layers, strength=strength)
    with continuation_scope(policy, pilot):
        return base.run(tag, parent=parent, stream_start=stream_start, lr=lr, mode='native',
                        gain=1., delay=0, gate='identity', pilot=pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', choices=e99.PARENTS, default='e70a2')
    parser.add_argument('--stream-start', type=int, default=430000)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--head', choices=stage.HEADS, default='beta')
    parser.add_argument('--mode', choices=MODES, default='delta')
    parser.add_argument('--balance', choices=BALANCES, default='aux')
    parser.add_argument('--lb', type=float, choices=LB, default=.01)
    parser.add_argument('--layers', choices=LAYERS, default='all')
    parser.add_argument('--strength', type=float, choices=(0., 1.), default=1.)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    if (args.balance == 'aux') != (args.lb > 0.):
        parser.error('aux requires positive --lb and none or bal requires --lb 0')
    return args


def main(argv=None):
    args = vars(parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
