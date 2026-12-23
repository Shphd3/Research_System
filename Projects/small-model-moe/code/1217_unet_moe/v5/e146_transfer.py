"""Learn to reuse completed batches' residual corrections during E70 continuation."""
import argparse
from contextlib import contextmanager
import math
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


base, e99, u = stage.base, stage.e99, stage.u
MODES = ('transfer', 'mismatch', 'static', 'unconditional', 'raw', 'nowrite', 'omit')
SITES = ('k', 'q', 'v', 'ffn')
LAYERS = {'fifth': (4,), 'all': (0, 1, 2, 3, 4, 5), 'late': (3, 4, 5), 'first': (0,), 'last': (5,)}
WIDTHS = (8, 16, 32, 64, 128, 256)
VERSION = 1
KIND = 'v5_e146_transfer'
_stage_load = stage.load_checkpoint


def options(head='native', family='transfer', *, mode='transfer', site='k', layers='fifth',
            strength=1., decay=.9375, width=32, version=VERSION):
    if head not in stage.HEADS or family != 'transfer' or version != VERSION:
        raise ValueError('Invalid E146 head, family or policy version')
    if mode not in MODES or site not in SITES or layers not in LAYERS:
        raise ValueError('Invalid E146 mode, site or layer selection')
    if not 0. <= strength <= 16. or not 0. <= decay < 1. or width not in WIDTHS:
        raise ValueError('E146 requires strength in [0, 16], decay in [0, 1) and a supported width')
    return dict(head=head, family=family, gate=dict(mode=mode, site=site, layers=layers,
                strength=strength, decay=decay, width=width, version=version))


def layer_indices(policy):
    return LAYERS[policy['gate']['layers']]


def _dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _rms_unit(x):
    return x * torch.rsqrt(x.square().mean() + 1.e-12)


def read_weights(x, read_offset, router, mode):
    """Compute the four centered read weights from detached local features."""
    with _disable_autocast(x.device):
        dtype = _dtype(x)
        read = F.linear(x.detach().to(dtype), router.to(dtype) + read_offset.to(dtype)).softmax(dim=-1) - .25
        if mode == 'unconditional':
            read = read * 0. + read.new_tensor([.75, -.25, -.25, -.25])
        return read


def folded_directions(write, router, projection, table, mode):
    """Return the four directions that can be held fixed for deployment."""
    with _disable_autocast(write.device):
        dtype = _dtype(write)
        width, dim = table.shape
        if mode == 'static':
            memory = math.sqrt(dim) * projection.to(dtype).T
        else:
            # Allocate a distinct tensor before backward can mutate the table.
            memory = _rms_unit(table.to(dtype))
        write = write.to(dtype)
        if mode == 'nowrite':
            write = write * 0. + F.normalize(router.to(dtype) @ projection.to(dtype), dim=-1)
        return (write @ memory) / math.sqrt(width)


@torch.no_grad()
def write_history(x, grad, projection, table, steps, *, mode, decay):
    with _disable_autocast(grad.device):
        if mode != 'static':
            z = x.detach().float().flatten(0, 1) @ projection.float()
            if mode != 'raw':
                z = z - z.mean(dim=0, keepdim=True)
            if mode == 'mismatch':
                grad = grad.roll(1, dims=0)
            change = -(z.T @ grad.flatten(0, 1).float())
            table.mul_(decay).add_(_rms_unit(change), alpha=1. - decay)
        steps.add_(1)


def _projection_hook(layer, spec):
    mode, strength, decay = (spec[key] for key in ('mode', 'strength', 'decay'))
    ffn = spec['site'] == 'ffn'

    def apply(_module, args, output):
        x = (output if ffn else args[0]).detach()
        read, write = layer.e146_gate.split((layer.dim, spec['width']), dim=-1)
        with _disable_autocast(output.device):
            weights = read_weights(x, read, layer.e146_router, mode)
            directions = folded_directions(write, layer.e146_router, layer.e146_projection,
                                           layer.e146_table, mode)
            correction = (weights @ directions) * strength
            if mode == 'omit':
                correction = correction * 0.
            result = output + correction.to(output.dtype)
        if layer.training and torch.is_grad_enabled():
            def update(grad):
                write_history(x, grad, layer.e146_projection, layer.e146_table,
                              layer.e146_steps, mode=mode, decay=decay)
            result.register_hook(update)
        return result

    return apply


def _groups(self):
    groups = PerLayer.groups(self)
    groups['router'].extend(self.layers[idx].e146_gate for idx in self.e146_layers)
    return groups


def attach(model, opt, policy):
    """Attach one parameter per target layer and preserve the parent's optimizer groups."""
    spec = policy['gate']
    dim, width = model.dim, spec['width']
    if width > dim:
        raise ValueError('E146 width must not exceed the model width')
    indices = layer_indices(policy)
    router_ids = {id(model.layers[idx].router.weight) for idx in indices}
    router_group, = (group for group in opt.param_groups
                     if router_ids <= {id(p) for p in group['params']})
    added = []
    for idx in indices:
        layer = model.layers[idx]
        router = layer.router.weight
        generator = torch.Generator(device='cpu').manual_seed(146017 + idx)
        matrix = torch.randn((dim, width), generator=generator, device='cpu', dtype=torch.float32)
        projection = torch.linalg.qr(matrix, mode='reduced').Q.to(router.device)
        layer.e146_gate = nn.Parameter(router.new_zeros(4, dim + width))
        layer.register_buffer('e146_projection', projection)
        layer.register_buffer('e146_router', router.detach().clone())
        layer.register_buffer('e146_table', torch.zeros((width, dim), device=router.device, dtype=torch.float32))
        layer.register_buffer('e146_steps', torch.zeros((), device=router.device, dtype=torch.int64))
        target = layer.norm2 if spec['site'] == 'ffn' else getattr(layer.attn, spec['site'] + '_proj')
        target.register_forward_hook(_projection_hook(layer, spec))
        added.append(layer.e146_gate)
    model.e146_layers = indices
    model.groups = MethodType(_groups, model)
    group = {key: value for key, value in router_group.items() if key != 'params'}
    group.update(params=added, lr=router_group['lr'].clone())
    opt.add_param_group(group)
    return tuple(added)


def _check_table_clocks(saved):
    policy = saved['fork_config']['e145']
    completed = saved['step'] - base.START
    for idx in layer_indices(policy):
        prefix = f'layers.{idx}.e146_'
        model = saved['model']
        assert model[prefix + 'steps'].item() == completed
        assert torch.isfinite(model[prefix + 'table']).all()


def _load_checked(path, *, sha256):
    model, opt, saved = _stage_load(path, sha256=sha256)
    _check_table_clocks(saved)
    return model, opt, saved


@contextmanager
def _gate_scope():
    # The E145 loader calls its module's options and attach at reload time.
    with patch.object(stage, 'options', options), patch.object(stage, '_layers', layer_indices), \
            patch.object(stage, 'attach', attach):
        yield


def load_checkpoint(path, *, sha256):
    """Restore the E146 model, optimizer and RNG through the E145 verifier."""
    with _gate_scope():
        return _load_checked(path, sha256=sha256)


@contextmanager
def continuation_scope(policy, pilot):
    snapshot_base, seal_base = base.snapshot_code, u.seal
    suffix = '_pilot' if pilot else ''

    def snapshot(out):
        hashes = snapshot_base(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e146_transfer.py')):
            hashes[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return hashes

    def seal(out, metadata):
        if metadata['kind'] == 'v5_e145_stage' + suffix:
            assert metadata['settings']['fork']['e145'] == policy
            metadata = dict(metadata, kind=KIND + suffix)
        return seal_base(out, metadata)

    with _gate_scope(), patch.object(stage, 'load_checkpoint', _load_checked), \
            patch.object(base, 'snapshot_code', snapshot), patch.object(u, 'seal', seal), \
            stage.continuation_scope(policy, pilot):
        save_e145 = e99.save_checkpoint

        def save_checkpoint(path, model, opt, cfg, spec, step, perm):
            save_e145(path, model, opt, cfg, spec, step, perm)
            _check_table_clocks(torch.load(path, map_location='cpu', weights_only=False))

        with patch.object(e99, 'save_checkpoint', save_checkpoint):
            yield


def run(tag, *, parent, stream_start=430000, lr=.0004, head='native', mode='transfer',
        site='k', layers='fifth', strength=1., decay=.9375, width=32, pilot=False):
    policy = options(head, mode=mode, site=site, layers=layers, strength=strength, decay=decay, width=width)
    with continuation_scope(policy, pilot):
        return base.run(tag, parent=parent, stream_start=stream_start, lr=lr, mode='native',
                        gain=1., delay=0, gate='identity', pilot=pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', choices=e99.PARENTS, required=True)
    parser.add_argument('--stream-start', type=int, default=430000)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--head', choices=stage.HEADS, default='native')
    parser.add_argument('--mode', choices=MODES, default='transfer')
    parser.add_argument('--site', choices=SITES, default='k')
    parser.add_argument('--layers', choices=LAYERS, default='fifth')
    parser.add_argument('--strength', type=float, default=1.)
    parser.add_argument('--decay', type=float, default=.9375)
    parser.add_argument('--width', type=int, choices=WIDTHS, default=32)
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = vars(parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
