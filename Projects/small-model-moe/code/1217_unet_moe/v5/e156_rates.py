"""Compare native and output-gated attention with independent AdamW rates."""
import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import shutil
from unittest.mock import patch

import torch

import e149_read as read


base, engine, e99, u = read.base, read.engine, read.e99, read.u
KIND = 'v5_e156_rates'
MODES = ('native', 'output')
SCALES = (.5, 1., 2.)
SITES = ('qk', 'v', 'o')


def options(qk_scale=1., v_scale=1., o_scale=1.):
    scales = (qk_scale, v_scale, o_scale)
    if any(scale not in SCALES for scale in scales):
        raise ValueError('E156 rate multipliers must be 0.5, 1, or 2')
    return dict(qk_scale=qk_scale, v_scale=v_scale, o_scale=o_scale)


def split_groups(model, opt, scales):
    """Move existing parameters in their original optimizer order, keeping their Adam slots."""
    inherited = tuple(opt.param_groups)
    additions = []
    moved = set()
    for site in SITES:
        weights = {id(getattr(layer.attn, part + '_proj').weight)
                   for layer in model.layers for part in site}
        source, = (group for group in inherited if weights <= {id(p) for p in group['params']})
        multiplier = scales[site + '_scale']
        group = dict(source, params=[p for p in source['params'] if id(p) in weights],
                     scale=source['scale'] * multiplier, lr=source['lr'].mul(multiplier),
                     e156_site=site)
        additions.append(group)
        moved.update(weights)

    for group in inherited:
        group['params'][:] = [p for p in group['params'] if id(p) not in moved]
    # Dedicated inherited QK or VO groups can be empty after the split.
    opt.param_groups[:] = [group for group in inherited if group['params']]
    for group in additions:
        opt.add_param_group(group)


def _check_group_layout(opt, saved):
    # E145 has already attached the gate when AdamW starts loading its state.
    expected_groups = opt.state_dict()['param_groups']
    for expected, recorded in zip(expected_groups, saved['param_groups'], strict=True):
        e99.exact_tree({key: val for key, val in expected.items() if key != 'lr'},
                       {key: val for key, val in recorded.items() if key != 'lr'})


@contextmanager
def _checkpoint_scope(expected_scales=None):
    stage_load = read._stage_load

    def restore(path, *, sha256):
        native_make = engine.make_model

        def make_model(cfg):
            scales = options(**cfg['e156'])
            assert expected_scales is None or scales == expected_scales
            model, opt = native_make(cfg)
            split_groups(model, opt, scales)
            opt.register_load_state_dict_pre_hook(_check_group_layout)
            return model, opt

        with patch.object(engine, 'make_model', make_model):
            model, opt, saved = stage_load(path, sha256=sha256)
        policy = saved['fork_config']['e145']
        mode = policy['gate']['mode']
        assert mode in MODES and policy == read.options(mode=mode)
        lr = saved['fork_config']['e129']['lr']
        for group in opt.param_groups:
            rate = group['lr']
            torch.testing.assert_close(rate, rate.new_tensor(lr).mul_(group['scale']), atol=0, rtol=0)
        for param, slot in opt.state.items():
            assert slot['exp_avg'].shape == slot['exp_avg_sq'].shape == param.shape
        return model, opt, saved

    with patch.object(read, '_stage_load', restore):
        yield


def load_checkpoint(path, *, sha256):
    """Use E149 strict restore after rebuilding the E156 optimizer layout."""
    with _checkpoint_scope():
        return read.load_checkpoint(path, sha256=sha256)


@contextmanager
def continuation_scope(scales, pilot):
    native_config = read._continuation_config
    native_load = engine.load_state
    native_snapshot, native_seal = base.snapshot_code, u.seal
    kind = KIND + ('_pilot' if pilot else '')

    def config(cfg, spec):
        return dict(native_config(cfg, spec), e156=scales)

    def load_parent(cfg, path, model, opt):
        result = native_load(cfg, path, model, opt)
        split_groups(model, opt, scales)
        return result

    def snapshot(out):
        hashes = native_snapshot(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e156_rates.py')):
            hashes[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return hashes

    def seal(out, metadata):
        if metadata['kind'] == kind:
            metadata = dict(metadata, e156=scales)
        return native_seal(out, metadata)

    with _checkpoint_scope(scales), patch.object(read, '_continuation_config', config), \
            patch.object(engine, 'load_state', load_parent), patch.object(read, 'KIND', KIND), \
            patch.object(base, 'snapshot_code', snapshot), patch.object(u, 'seal', seal):
        yield


def run(tag, *, parent='e70a2', stream_start=430000, lr=.0004, mode='native',
        qk_scale=1., v_scale=1., o_scale=1., panel=None, pilot=False):
    if mode not in MODES:
        raise ValueError('E156 mode must be native or output')
    scales = options(qk_scale, v_scale, o_scale)
    scope = nullcontext()
    if panel is not None:
        from e154_frontier import frontier_scope

        scope = frontier_scope(panel, pilot)
    with scope, continuation_scope(scales, pilot):
        return read.run(tag, parent=parent, stream_start=stream_start, lr=lr, mode=mode,
                        head='beta', balance='aux', lb=.01, layers='all', pilot=pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', choices=e99.PARENTS, default='e70a2')
    parser.add_argument('--stream-start', type=int, default=430000)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--mode', choices=MODES, default='native')
    for site in SITES:
        parser.add_argument(f'--{site}-scale', type=float, choices=SCALES, default=1.)
    parser.add_argument('--panel', choices=('early', 'late'))
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = vars(parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
