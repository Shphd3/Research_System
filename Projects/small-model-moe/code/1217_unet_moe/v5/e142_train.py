"""Train E142 using the sealed E70 next-token protocol."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import shutil
from time import perf_counter
from unittest.mock import patch

import torch

import e70_train as e70
import e125_route
import e137_path
import e138_response
import e142_echo as echo
import engine
import universal as u


KIND = 'v5_e142_train'
SEEDS = (2841, 2842)


@contextmanager
def patched_e70(seed, lr, spec):
    config_for, snapshot, seal = e70.config_for, e70.snapshot, u.seal
    started = perf_counter()

    def configure(parent, run_seed):
        assert run_seed == seed
        cfg = config_for(parent, run_seed)
        return dict(cfg, lr=lr, arch=dict(cfg['arch'], e142=spec))

    def snapshot_code(out, utils, modules):
        hashes = snapshot(out, utils, (*modules, e125_route, e137_path, e138_response, echo))
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e142_echo.py')):
            hashes[str(path)] = utils.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return hashes

    def seal_run(out, metadata):
        assert metadata['kind'] == 'v5_e70_train'
        cfg = metadata['config']
        assert (cfg['seed'], cfg['lr'], cfg['arch']['e142']) == (seed, lr, spec)
        indices = () if spec['mode'] == 'identity' else echo.LAYERS[spec['layers']]
        settings = dict(command=metadata['command'], seed=seed, lr=lr, e142=spec,
                        layer_indices=list(indices), total_steps=e70.MARKS[-1],
                        total_wall_seconds=perf_counter() - started)
        u.save(out / 'settings.json', settings)
        return seal(out, dict(metadata, kind=KIND, settings=settings))

    with patch.object(e70, 'config_for', configure), patch.object(e70, 'snapshot', snapshot_code), \
            patch.object(engine, 'build', echo.build), patch.object(u, 'seal', seal_run):
        yield


def run(tag, *, mode='align', site='k', layers='all', strength=1., old_write=0, seed=2841, lr=.002):
    assert tag.isidentifier()
    if seed not in SEEDS or not math.isfinite(lr) or lr <= 0.:
        raise ValueError('E142 requires seed 2841 or 2842 and a finite positive learning rate')
    spec = echo.options(mode, site, layers, strength, old_write)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    side = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(side), patched_e70(seed, lr, spec):
        out = e70.run(tag, seed)
    torch.cuda.synchronize(device)
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--mode', choices=echo.MODES, default='align')
    parser.add_argument('--site', choices=echo.SITES, default='k')
    parser.add_argument('--layers', choices=echo.LAYERS, default='all')
    parser.add_argument('--strength', type=float, default=1.)
    parser.add_argument('--old-write', type=int, choices=(0, 1), default=0)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=2841)
    parser.add_argument('--lr', type=float, default=.002)
    return parser.parse_args(argv)


def main(argv=None):
    args = vars(parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
