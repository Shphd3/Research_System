"""Allocate Q and O weight credit from the current attention read gradient."""
import argparse
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
import shutil
from unittest.mock import patch

import torch

import e149_read as read
from e162_between import PARTS, SHUFFLE_SHIFT
from pyramid import _disable_autocast


base, e99, stage, u = read.base, read.e99, read.stage, read.u
KIND = 'v5_e163_credit'
SCALE = .25
PROJECTIONS = {
    'forward': ('q', 'o'), 'reverse': ('q', 'o'), 'shuffle': ('q', 'o'),
    'joint': ('q', 'o'), 'identity': (), 'q': ('q',), 'o': ('o',), 'drop': ('q', 'o'),
}


def options(part, kind):
    if part not in PARTS or kind not in PROJECTIONS:
        raise ValueError('Invalid E163 layer partition or credit policy')
    return dict(part=part, kind=kind, layers=list(PARTS[part]), projections=list(PROJECTIONS[kind]),
                delta_scale=SCALE, shuffle_batch_shift=SHUFFLE_SHIFT)


@torch.no_grad()
def head_delta(z, v, dz, heads, *, kind):
    """Compute detached credit by token and head, using z before the output gate."""
    with _disable_autocast(z.device):
        residual = z.float() if kind == 'drop' else z.float() - v.float()
        products = (dz.float() * residual).unflatten(-1, (heads, -1))
        signs = products.sum(dim=-1).sign()
        delta = SCALE * (signs - signs.mean(dim=-1, keepdim=True))
        if kind == 'reverse':
            return -delta
        if kind == 'shuffle':
            return delta.roll(SHUFFLE_SHIFT, dims=0)
        return delta


@torch.no_grad()
def weight_increment(x, d, delta, *, site, kind):
    """Use the captured Linear arguments and output VJP to form one FP32 increment."""
    with _disable_autocast(x.device):
        x, d = x.float(), d.float()
        heads = delta.shape[-1]
        if site == 'q':
            d = (d.unflatten(-1, (heads, -1)) * delta.unsqueeze(-1)).flatten(-2)
        else:
            coefficient = delta if kind == 'joint' else -delta
            x = (x.unflatten(-1, (heads, -1)) * coefficient.unsqueeze(-1)).flatten(-2)
        return d.flatten(0, 1).T @ x.flatten(0, 1)


@torch.no_grad()
def rewrite_gradient(grad, x, d, delta, *, site, kind):
    with _disable_autocast(grad.device):
        increment = weight_increment(x, d, delta, site=site, kind=kind)
        original = grad.float()
        candidate = original + increment
        old_norm = torch.linalg.vector_norm(original)
        new_norm = torch.linalg.vector_norm(candidate)
        use = (old_norm != 0) & (new_norm != 0) & increment.ne(0).any()
        divisor = torch.where(use, new_norm, 1.)
        replacement = (candidate * (old_norm / divisor)).to(grad.dtype)
        grad.copy_(torch.where(use, replacement, grad))


class _Capture:
    def __init__(self, policy):
        self.kind = policy['kind']
        self.layers = policy['layers']
        self.sites = policy['projections']
        self.active = False
        self.local = {}
        self.reads = {}
        self.projections = {}
        self.targets = {}

    def install(self, model, scope):
        for index in self.layers:
            layer = model.layers[index]
            attn = layer.attn
            targets = []
            for site in self.sites:
                projection = getattr(attn, f'{site}_proj')
                handle = projection.register_forward_hook(partial(self.record_projection, (index, site)))
                scope.callback(handle.remove)
                targets.append((site, projection.weight))
            self.targets[index] = (layer.heads, targets)
            handle = attn.o_proj.register_forward_pre_hook(partial(self.record_read, index), prepend=True)
            scope.callback(handle.remove)
            handle = attn.v_proj.register_forward_hook(partial(self.record_local, index))
            scope.callback(handle.remove)

    def recording(self, module):
        return self.active and module.training and torch.is_grad_enabled()

    def record_local(self, index, module, _args, output):
        if self.recording(module):
            self.local[index] = output.detach()

    def record_read(self, index, module, args):
        if self.recording(module):
            z = args[0].detach()

            def save(dz):
                self.reads[index] = z, dz.detach()

            args[0].register_hook(save)

    def record_projection(self, key, module, args, output):
        if self.recording(module):
            x = args[0].detach()

            def save(d):
                self.projections[key] = x, d.detach()

            output.register_hook(save)

    def consume(self):
        for index, (heads, targets) in self.targets.items():
            z, dz = self.reads.pop(index)
            delta = head_delta(z, self.local.pop(index), dz, heads, kind=self.kind)
            for site, weight in targets:
                x, d = self.projections.pop((index, site))
                rewrite_gradient(weight.grad, x, d, delta, site=site, kind=self.kind)

    def clear(self):
        self.active = False
        self.local.clear()
        self.reads.clear()
        self.projections.clear()


@contextmanager
def _training_credit(policy):
    if policy['kind'] == 'identity':
        yield
        return

    capture = _Capture(policy)
    native_copy, native_clip, native_iteration = e99.fork_copy, stage.clip_grad, stage.gate_iteration
    with ExitStack() as scope:
        def fork_copy(model, opt, fork, x, tail, perm):
            receipt = native_copy(model, opt, fork, x, tail, perm)
            capture.install(model, scope)
            return receipt

        def clip(model, extra):
            capture.consume()
            return native_clip(model, extra)

        def iteration(cfg, model, opt, x, y, lr, guard=None):
            # During graph capture the hooks supply tensors for recorded kernels.
            # Graph replay then executes those kernels without Python hook state.
            capture.active = True
            try:
                return native_iteration(cfg, model, opt, x, y, lr, guard)
            finally:
                capture.clear()

        scope.enter_context(patch.object(e99, 'fork_copy', fork_copy))
        scope.enter_context(patch.object(stage, 'clip_grad', clip))
        scope.enter_context(patch.object(stage, 'gate_iteration', iteration))
        yield


@contextmanager
def continuation_scope(policy, pilot):
    native_snapshot, native_seal = base.snapshot_code, u.seal
    output_policy = read.options(mode='output')
    kind = KIND + ('_pilot' if pilot else '')

    def snapshot(out):
        code = native_snapshot(out)
        script = Path(__file__).resolve()
        for name in (script.name, 'test_e163_credit.py', 'e162_between.py'):
            path = script.with_name(name)
            code[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / name)
        return code

    def seal(out, metadata):
        assert metadata['kind'] == kind and metadata['settings']['fork']['e145'] == output_policy
        settings = dict(metadata['settings'], e163=policy)
        u.save(out / 'settings.json', settings)
        return native_seal(out, dict(metadata, settings=settings))

    with patch.object(base, 'snapshot_code', snapshot), patch.object(u, 'seal', seal), \
            patch.object(read, 'KIND', KIND), read.continuation_scope(output_policy, pilot), \
            _training_credit(policy):
        yield


def run(tag, *, kind, part='late', parent='e70a2', stream_start=430000, lr=.0004, pilot=False):
    with continuation_scope(options(part, kind), pilot):
        return base.run(tag, parent=parent, stream_start=stream_start, lr=lr, mode='native',
                        gain=1., delay=0, gate='identity', pilot=pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--part', choices=PARTS, default='late')
    parser.add_argument('--kind', choices=PROJECTIONS, required=True)
    parser.add_argument('--parent', choices=e99.PARENTS, default='e70a2')
    parser.add_argument('--stream-start', type=int, default=430000)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    return run(**vars(parse_args(argv)))


if __name__ == '__main__':
    main()
