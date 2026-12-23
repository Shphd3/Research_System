"""Run sealed E70 pretraining with E137 value-to-O routing rotation."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import torch

import e70_train as e70
import e125_route
import e137_path as path_mod
import engine
import universal as u


KIND = 'v5_e137_train'
SEEDS = (2841, 2842)
DEFAULT_SEED = 2841
DEFAULT_LR = 0.002
DEFAULT_STRENGTH = 1.0
DEFAULT_LAYERS = 'all'
DEFAULT_OLD_WRITE = 0
_original_config_for = e70.config_for
_original_snapshot = e70.snapshot


def _validate_run_args(seed: int, lr: float) -> None:
    if isinstance(seed, bool) or seed not in SEEDS:
        raise ValueError(f'seed must be one of {SEEDS}, got {seed!r}')
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f'lr must be finite and > 0, got {lr!r}')


def config_for(parent, seed, *, lr, mode, strength, layers, old_write):
    _validate_run_args(seed, lr)
    spec = path_mod.options(mode, strength, layers, old_write)
    cfg = _original_config_for(parent, seed)
    return dict(cfg, lr=float(lr), arch=dict(cfg['arch'], e137=spec))


def snapshot_code(out, u_mod, modules):
    hashes = _original_snapshot(out, u_mod, (*modules, path_mod, e125_route))
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e137_path.py')):
        hashes[str(path)] = u_mod.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return hashes


@contextmanager
def patched_e70(*, seed, lr, mode, strength, layers, old_write):
    _validate_run_args(seed, lr)
    spec = path_mod.options(mode, strength, layers, old_write)
    original_seal = u.seal
    t_start = perf_counter()

    def wrapped_config_for(parent, run_seed):
        assert run_seed == seed
        return config_for(parent, run_seed, lr=lr, **spec)

    def seal_e137(out, metadata):
        assert metadata['kind'] == 'v5_e70_train'
        cfg = metadata['config']
        assert (cfg['seed'], cfg['lr'], cfg['arch']['e137']) == (seed, float(lr), spec)
        indices = [] if spec['mode'] == 'identity' else list(path_mod.layer_indices(spec['layers']))
        settings = dict(
            command=sys.orig_argv,
            seed=int(seed),
            lr=float(lr),
            e137=spec,
            layer_indices=indices,
            total_steps=int(e70.MARKS[-1]),
            total_wall_seconds=perf_counter() - t_start,
        )
        u.save(out / 'settings.json', settings)
        return original_seal(out, dict(metadata, kind=KIND, settings=settings))

    with patch.object(e70, 'config_for', wrapped_config_for), \
            patch.object(e70, 'snapshot', snapshot_code), \
            patch.object(engine, 'build', path_mod.build), \
            patch.object(u, 'seal', seal_e137):
        yield


def run(
    tag,
    *,
    mode,
    strength=DEFAULT_STRENGTH,
    layers=DEFAULT_LAYERS,
    old_write=DEFAULT_OLD_WRITE,
    seed=DEFAULT_SEED,
    lr=DEFAULT_LR,
):
    assert tag.isidentifier()
    _validate_run_args(seed, lr)
    spec = path_mod.options(mode, strength, layers, old_write)
    if torch.cuda.is_available():
        device = torch.device('cuda', 0)
        torch.cuda.set_device(device)
        side = torch.cuda.Stream(device=device)
        torch.cuda.synchronize(device)
        with torch.cuda.stream(side), patched_e70(seed=seed, lr=lr, **spec):
            out = e70.run(tag, seed)
        torch.cuda.synchronize(device)
        return out
    with patched_e70(seed=seed, lr=lr, **spec):
        return e70.run(tag, seed)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--mode', required=True, choices=path_mod.MODES)
    parser.add_argument('--strength', type=float, default=DEFAULT_STRENGTH)
    parser.add_argument('--layers', default=DEFAULT_LAYERS, choices=path_mod.LAYER_SETS)
    parser.add_argument('--old-write', type=int, choices=(0, 1), default=DEFAULT_OLD_WRITE)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=DEFAULT_SEED)
    parser.add_argument('--lr', type=float, default=DEFAULT_LR)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return run(
        args.tag,
        mode=args.mode,
        strength=args.strength,
        layers=args.layers,
        old_write=args.old_write,
        seed=args.seed,
        lr=args.lr,
    )


if __name__ == '__main__':
    main()
