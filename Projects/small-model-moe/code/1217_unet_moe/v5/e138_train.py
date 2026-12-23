"""Run and seal E138 with the native E70 training protocol."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import shutil
from unittest.mock import patch

import torch

import e70_train as e70
import e125_route
import e138_response as response
import engine
import universal as u


KIND = 'v5_e138_train'
SEEDS = (2841, 2842)


def read_stats(path, spec):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['config']['arch']['e138'] == spec and saved['step'] == e70.MARKS[-1]
    if spec['mode'] == 'identity':
        return dict(mode='identity', completed_steps=saved['step'], active_steps=0, positions=0)
    prefix = f'layers.{spec["layer"]}.e138_'
    state = saved['model']
    steps = int(state[prefix + 'steps'])
    active_steps = int(state[prefix + 'active_steps'])
    values = state[prefix + 'totals']
    finite = bool(state[prefix + 'finite'])
    assert steps == saved['step'] and active_steps == steps - max(1, spec['start'])
    assert finite and torch.isfinite(values).all() and torch.isfinite(state[prefix + 'prev']).all()
    sums = dict(zip(response.TOTALS, values.tolist(), strict=True))
    positions = int(sums['positions'])
    assert sums['positions'] == positions == active_steps * e70.BATCH * e70.SPAN
    return dict(mode=spec['mode'], completed_steps=steps, active_steps=active_steps,
                positions=positions, finite=finite, sums=sums,
                per_active_position={name: sums[name] / positions if positions else None
                                     for name in response.TOTALS[1:]})


@contextmanager
def patched_e70(seed, lr, spec):
    config_for, snapshot, seal = e70.config_for, e70.snapshot, u.seal

    def configure(parent, run_seed):
        assert run_seed == seed
        cfg = config_for(parent, run_seed)
        return dict(cfg, lr=lr, arch=dict(cfg['arch'], e138=spec))

    def snapshot_code(out, utils, modules):
        code = snapshot(out, utils, (*modules, e125_route, response))
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e138_response.py')):
            code[str(path)] = utils.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return code

    def seal_run(out, metadata):
        assert metadata['kind'] == 'v5_e70_train'
        cfg = metadata['config']
        assert (cfg['seed'], cfg['lr'], cfg['arch']['e138']) == (seed, lr, spec)
        settings = dict(command=metadata['command'], seed=seed, lr=lr, e138=spec,
                        total_steps=e70.MARKS[-1], stats='stats.json',
                        transfer_statistics='Proposed transfer before applying write or teach switches.')
        u.save(out / 'settings.json', settings)
        u.save(out / 'stats.json', read_stats(out / 'train' / 'final.pt', spec))
        return seal(out, dict(metadata, kind=KIND, settings=settings))

    with patch.object(e70, 'config_for', configure), patch.object(e70, 'snapshot', snapshot_code), \
            patch.object(engine, 'build', response.build), patch.object(u, 'seal', seal_run):
        yield


def run(tag, *, mode='actual', site='w1', layer=5, strength=.25, write=1, teach=0.,
        start=512, decay=0., seed=2841, lr=.002):
    assert tag.isidentifier() and seed in SEEDS and math.isfinite(lr) and lr > 0.
    spec = response.options(mode, site, layer, strength, write, teach, start, decay)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    side = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(side), patched_e70(seed, lr, spec):
        out = e70.run(tag, seed)
    torch.cuda.synchronize(device)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--mode', choices=response.MODES, default='actual')
    parser.add_argument('--site', choices=response.SITES, default='w1')
    parser.add_argument('--layer', type=int, default=5)
    parser.add_argument('--strength', type=float, default=.25)
    parser.add_argument('--write', type=int, choices=(0, 1), default=1)
    parser.add_argument('--teach', type=float, default=0.)
    parser.add_argument('--start', type=int, default=512)
    parser.add_argument('--decay', type=float, default=0.)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=2841)
    parser.add_argument('--lr', type=float, default=.002)
    args = vars(parser.parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
