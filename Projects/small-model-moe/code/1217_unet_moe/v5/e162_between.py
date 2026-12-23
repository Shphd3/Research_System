"""Steer attention weight gradients using realized FFN mixture weights."""
import argparse
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
import shutil
from unittest.mock import patch

import torch

import e149_read as read
from pyramid import _disable_autocast


base, e99, stage, u = read.base, read.e99, read.stage, read.u
KIND = 'v5_e162_between'
SITES = {'o': ('o',), 'v': ('v',), 'qk': ('q', 'k')}
PARTS = {'late': (4, 5), 'early': (0, 1), 'all': tuple(range(6))}
KINDS = ('plus', 'minus', 'shuffle_plus', 'shuffle_minus', 'identity')
SHUFFLE_SHIFT = 13


def options(site, part, kind):
    if site not in SITES or part not in PARTS or kind not in KINDS:
        raise ValueError('Invalid E162 site, layer partition or intervention')
    return dict(site=site, part=part, kind=kind, layers=list(PARTS[part]),
                projections=list(SITES[site]), shuffle_batch_shift=SHUFFLE_SHIFT)


@torch.no_grad()
def between_matrix(p, x, d, *, shuffle=False):
    """Return the FP32 between-expert term in [out, in] layout."""
    with _disable_autocast(x.device):
        if shuffle:
            p = p.roll(SHUFFLE_SHIFT, dims=0)
        p, x, d = (value.flatten(0, 1).float() for value in (p, x, d))
        mass = p.sum(dim=0).unsqueeze(-1)
        centered_x = p.T @ x - mass * x.mean(dim=0)
        centered_d = p.T @ d - mass * d.mean(dim=0)
        # Only zero-mass columns use a substitute divisor. Their numerators are zero.
        divisor = torch.where(mass == 0, 1., mass)
        return centered_d.T @ (centered_x / divisor)


@torch.no_grad()
def rewrite_gradient(grad, p, x, d, *, kind):
    if kind == 'identity':
        return
    with _disable_autocast(grad.device):
        sign = 1. if kind.endswith('plus') else -1.
        candidate = grad + sign * between_matrix(p, x, d, shuffle=kind.startswith('shuffle_'))
        old_norm = torch.linalg.vector_norm(grad)
        new_norm = torch.linalg.vector_norm(candidate)
        use = (old_norm != 0) & (new_norm != 0)
        denominator = torch.where(use, new_norm, 1.)
        grad.copy_(torch.where(use, candidate * (old_norm / denominator), grad))


class _Capture:
    """Hold detached tensors between the live training forward and its clip call."""

    def __init__(self, policy):
        self.policy = policy
        self.active = False
        self.mixtures = {}
        self.projections = {}
        self.targets = []

    def install(self, model, scope):
        for index in self.policy['layers']:
            layer = model.layers[index]
            mixture = layer.register_forward_hook(partial(self.record_mixture, index))
            scope.callback(mixture.remove)
            for name in self.policy['projections']:
                projection = getattr(layer.attn, f'{name}_proj')
                key = (index, name)
                self.targets.append((key, projection.weight))
                # Linear's forward hook sees the arguments after all pre-hooks, including E149 O gating.
                handle = projection.register_forward_hook(partial(self.record_projection, key))
                scope.callback(handle.remove)

    def record_mixture(self, index, layer, _args, result):
        if self.active and layer.training and torch.is_grad_enabled():
            self.mixtures[index] = result[3].detach()

    def record_projection(self, key, projection, args, output):
        if self.active and projection.training and torch.is_grad_enabled():
            x = args[0].detach()

            def record_gradient(d):
                self.projections[key] = (x, d.detach())

            output.register_hook(record_gradient)

    def consume(self):
        for key, weight in self.targets:
            x, d = self.projections.pop(key)
            rewrite_gradient(weight.grad, self.mixtures[key[0]], x, d, kind=self.policy['kind'])
        self.mixtures.clear()

    def clear(self):
        self.active = False
        self.mixtures.clear()
        self.projections.clear()


@contextmanager
def continuation_scope(policy, pilot):
    native_snapshot, native_seal = base.snapshot_code, u.seal
    suffix = '_pilot' if pilot else ''
    output_policy = read.options(mode='output')

    def snapshot(out):
        code = native_snapshot(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e162_between.py')):
            code[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return code

    def seal(out, metadata):
        assert metadata['kind'] == KIND + suffix
        assert metadata['settings']['fork']['e145'] == output_policy
        settings = dict(metadata['settings'], e162=policy)
        u.save(out / 'settings.json', settings)
        return native_seal(out, dict(metadata, settings=settings))

    with patch.object(base, 'snapshot_code', snapshot), patch.object(u, 'seal', seal), \
            patch.object(read, 'KIND', KIND), read.continuation_scope(output_policy, pilot), ExitStack() as scope:
        if policy['kind'] != 'identity':
            capture = _Capture(policy)
            native_copy, native_clip, native_iteration = e99.fork_copy, stage.clip_grad, stage.gate_iteration

            def fork_copy(model, opt, fork, x, tail, perm):
                receipt = native_copy(model, opt, fork, x, tail, perm)
                capture.install(model, scope)
                return receipt

            def clip(model, extra):
                capture.consume()
                return native_clip(model, extra)

            def iteration(cfg, model, opt, x, y, lr, guard=None):
                # Python hooks run while CUDA captures the tensor operations. Replay needs no Python state.
                capture.active = True
                try:
                    return native_iteration(cfg, model, opt, x, y, lr, guard)
                finally:
                    capture.clear()

            scope.enter_context(patch.object(e99, 'fork_copy', fork_copy))
            scope.enter_context(patch.object(stage, 'clip_grad', clip))
            scope.enter_context(patch.object(stage, 'gate_iteration', iteration))
        yield


def run(tag, *, site, part, kind, parent='e70a2', stream_start=430000, lr=.0004, pilot=False):
    policy = options(site, part, kind)
    with continuation_scope(policy, pilot):
        return base.run(tag, parent=parent, stream_start=stream_start, lr=lr, mode='native',
                        gain=1., delay=0, gate='identity', pilot=pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--site', choices=SITES, required=True)
    parser.add_argument('--part', choices=PARTS, required=True)
    parser.add_argument('--kind', choices=KINDS, required=True)
    parser.add_argument('--parent', choices=e99.PARENTS, default='e70a2')
    parser.add_argument('--stream-start', type=int, default=430000)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    return run(**vars(parse_args(argv)))


if __name__ == '__main__':
    main()
