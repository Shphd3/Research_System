"""Compare local value and realized attention read features for head writeback."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import e149_read as read
from pyramid import _disable_autocast


base, e99, engine, u = read.base, read.e99, read.engine, read.u
MODES = ('pair', 'read', 'local', 'roll', 'query')
KIND = 'v5_e159_match'
_read_attach = read.attach
_read_hooks = read._install_hooks


def options(head='beta', family='match', *, mode='pair', balance='aux', lb=.01,
            layers='all', strength=1.):
    if (head, family, balance, lb) != ('beta', 'match', 'aux', .01):
        raise ValueError('E159 requires family match, head beta and aux balance with lb=.01')
    if mode not in MODES or layers not in read.LAYERS or strength not in (0., 1.):
        raise ValueError('Invalid E159 mode, layer selection or strength')
    return dict(head=head, family=family, gate=dict(mode=mode, balance=balance, lb=lb,
                                                  layers=layers, strength=strength))


def _normalize(value, dtype):
    value = value.detach().to(dtype)
    return value / (value.square().mean(dim=-1, keepdim=True) + 1.e-6).sqrt()


def read_correction(x, v, z, gate, *, mode, strength):
    """Gate each head at the input of O using detached per-position features."""
    if mode == 'query':
        return read.read_correction(x, v, z, gate, mode='output', strength=strength)
    with _disable_autocast(z.device):
        dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        if mode == 'read':
            feature = _normalize(z, dtype)
        else:
            local = _normalize(v, dtype)
            if mode == 'local':
                feature = local.square()
            else:
                if mode == 'roll':
                    local = local.roll(1, dims=-1)
                feature = local * _normalize(z, dtype)
        inputs = torch.cat((x.detach().to(dtype), feature), dim=-1)
        score = F.linear(inputs, gate[:, :-1].to(dtype), gate[:, -1].to(dtype))
        alpha = (strength * score.tanh()).to(z.dtype).unsqueeze(-1)
    heads = z.unflatten(-1, (gate.shape[0], -1))
    return (heads + alpha * heads).flatten(-2)


def _install_hooks(layer, mode, strength):
    if mode == 'query':
        _read_hooks(layer, 'output', strength)
        return

    # E149 adds the current parameter to the optimizer after installing hooks.
    layer.e149_gate = nn.Parameter(layer.e149_gate.new_zeros(layer.heads, 2 * layer.dim + 1))
    pending = None

    def remember(_module, args, output):
        nonlocal pending
        pending = args[0].detach(), output.detach()

    def correct(_module, args):
        nonlocal pending
        x, v = pending
        pending = None
        return (read_correction(x, v, args[0], layer.e149_gate, mode=mode, strength=strength),)

    layer.attn.v_proj.register_forward_hook(remember)
    layer.attn.o_proj.register_forward_pre_hook(correct)


def attach(model, opt, policy):
    with patch.object(read, '_install_hooks', _install_hooks):
        return _read_attach(model, opt, policy)


@contextmanager
def _match_scope():
    stage_load = read._stage_load

    def restore(path, *, sha256):
        model, opt, saved = stage_load(path, sha256=sha256)
        for gate in opt.param_groups[-1]['params']:
            slot = opt.state[gate]
            assert slot['exp_avg'].shape == slot['exp_avg_sq'].shape == gate.shape
        return model, opt, saved

    with patch.object(read, 'options', options), patch.object(read, 'attach', attach), \
            patch.object(read, '_stage_load', restore):
        yield


def load_checkpoint(path, *, sha256):
    """Rebuild the recorded gate layout and restore the model, AdamW and RNG."""
    with _match_scope():
        return read.load_checkpoint(path, sha256=sha256)


@contextmanager
def continuation_scope(policy, pilot):
    native_snapshot = base.snapshot_code

    def snapshot(out):
        hashes = native_snapshot(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e159_match.py')):
            hashes[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return hashes

    with _match_scope(), patch.object(read, 'KIND', KIND), \
            patch.object(base, 'snapshot_code', snapshot), read.continuation_scope(policy, pilot):
        read_copy = e99.fork_copy

        def fork_copy(model, opt, fork, x, tail, perm):
            receipt = read_copy(model, opt, fork, x, tail, perm)
            allocated = sum(model.layers[i].e149_gate.numel() for i in receipt['gate_layers'])
            active = allocated if policy['gate']['strength'] else 0
            return dict(receipt, gate_parameters=allocated, effective_gate_parameters=active)

        with patch.object(e99, 'fork_copy', fork_copy):
            yield


def run(tag, *, parent='e70a2', stream_start=430000, lr=.0004, mode='pair',
        layers='all', strength=1., pilot=False):
    policy = options(mode=mode, layers=layers, strength=strength)
    with continuation_scope(policy, pilot):
        return base.run(tag, parent=parent, stream_start=stream_start, lr=lr, mode='native',
                        gain=1., delay=0, gate='identity', pilot=pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', choices=e99.PARENTS, default='e70a2')
    parser.add_argument('--stream-start', type=int, default=430000)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--mode', choices=MODES, default='pair')
    parser.add_argument('--layers', choices=read.LAYERS, default='all')
    parser.add_argument('--strength', type=float, choices=(0., 1.), default=1.)
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = vars(parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
