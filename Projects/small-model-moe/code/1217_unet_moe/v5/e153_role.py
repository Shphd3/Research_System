"""Share one per-token, per-head role between attention projection and readout."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
from unittest.mock import patch

import torch
from torch.nn import functional as F

import e149_read as read
from pyramid import _disable_autocast


base, e99, engine, u = read.base, read.e99, read.engine, read.u
MODES = ('static', 'source', 'oppose', 'agree', 'sharp')
KIND = 'v5_e153_role'


def options(head='beta', family='role', *, mode='static', balance='aux', lb=.01,
            layers='all', strength=1.):
    if (head, family, balance, lb) != ('beta', 'role', 'aux', .01):
        raise ValueError('E153 requires family role, head beta and aux balance with lb=.01')
    if mode not in MODES or layers not in read.LAYERS or strength not in (0., 1.):
        raise ValueError('Invalid E153 mode, layer selection or strength')
    return dict(head=head, family=family, gate=dict(mode=mode, balance=balance, lb=lb,
                                                  layers=layers, strength=strength))


def _alpha(x, output, gate, strength, *, static=False):
    with _disable_autocast(output.device):
        dtype = torch.float64 if output.dtype == torch.float64 else torch.float32
        bias = gate[:, -1].to(dtype)
        score = bias if static else F.linear(x.detach().to(dtype), gate[:, :-1].to(dtype), bias)
        return (strength * score.tanh()).to(output.dtype).unsqueeze(-1)


def _scale(value, alpha, heads, *, subtract=False):
    grouped = value.unflatten(-1, (heads, -1))
    change = alpha.to(value.dtype) * grouped
    return (grouped - change if subtract else grouped + change).flatten(-2)


def _install_hooks(layer, mode, strength):
    attn = layer.attn
    heads = layer.heads
    if mode == 'static':
        def static_output(_module, args):
            z, = args
            alpha = _alpha(z, z, layer.e149_gate, strength, static=True)
            return (_scale(z, alpha, heads),)

        attn.o_proj.register_forward_pre_hook(static_output)
        return

    pending = None
    share = mode != 'source'
    subtract = mode == 'oppose'

    def scale_projection(_module, args, output):
        nonlocal pending
        alpha = _alpha(args[0], output, layer.e149_gate, strength)
        if share:
            pending = alpha
        return _scale(output, alpha, heads, subtract=subtract)

    projection = attn.q_proj if mode == 'sharp' else attn.v_proj
    projection.register_forward_hook(scale_projection)
    if share:
        def scale_output(_module, args):
            nonlocal pending
            alpha, pending = pending, None
            return (_scale(args[0], alpha, heads),)

        def clear_pending(_module, _args, _output):
            nonlocal pending
            pending = None

        attn.o_proj.register_forward_pre_hook(scale_output)
        layer.register_forward_hook(clear_pending, always_call=True)


@contextmanager
def _role_scope():
    with patch.object(read, 'options', options), patch.object(read, '_install_hooks', _install_hooks):
        yield


def load_checkpoint(path, *, sha256):
    """Reattach the recorded E153 hooks and restore both E145 optimizer clocks."""
    with _role_scope():
        return read.load_checkpoint(path, sha256=sha256)


@contextmanager
def continuation_scope(policy, pilot):
    native_snapshot, native_seal = base.snapshot_code, u.seal
    suffix = '_pilot' if pilot else ''

    def snapshot(out):
        code = native_snapshot(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e153_role.py')):
            code[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return code

    def seal(out, metadata):
        assert metadata['kind'] == KIND + suffix
        return native_seal(out, dict(metadata, kind=KIND + suffix))

    with _role_scope(), patch.object(read, 'KIND', KIND), \
            patch.object(base, 'snapshot_code', snapshot), patch.object(u, 'seal', seal), \
            read.continuation_scope(policy, pilot):
        yield


def run(tag, *, parent='e70a2', stream_start=430000, lr=.0004, head='beta', mode='static',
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
    parser.add_argument('--head', choices=('beta',), default='beta')
    parser.add_argument('--mode', choices=MODES, default='static')
    parser.add_argument('--balance', choices=('aux',), default='aux')
    parser.add_argument('--lb', type=float, choices=(.01,), default=.01)
    parser.add_argument('--layers', choices=read.LAYERS, default='all')
    parser.add_argument('--strength', type=float, choices=(0., 1.), default=1.)
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = vars(parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
