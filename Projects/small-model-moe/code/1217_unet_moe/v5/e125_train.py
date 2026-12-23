"""Run E125 native DCLM pretraining with forward boundary gating or W2-only write control."""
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
import e125_route as route
import engine
import universal as u


KIND = 'v5_e125_train'
DEFAULT_SEED = 2841
DEFAULT_LR = 0.002
DEFAULT_LAYERS = 'all'
DEFAULT_VALUE = 1.0
_original_config_for = e70.config_for
_original_snapshot = e70.snapshot


def config_for(parent, seed, *, lr, mode, value, layers):
    spec = route.validate_spec(mode=mode, value=value, layers=layers)
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f'lr must be finite and > 0, got {lr!r}')
    cfg = _original_config_for(parent, seed)
    cfg['lr'] = float(lr)
    cfg['arch'] = dict(cfg['arch'], e125=spec)
    return cfg


def snapshot_code(out, u_mod, modules):
    hashes = _original_snapshot(out, u_mod, modules)
    script = Path(__file__).resolve()
    route_path = Path(route.__file__).resolve()
    for path in (route_path, script, script.with_name('test_e125_route.py')):
        hashes[str(path)] = u_mod.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return hashes


@contextmanager
def patched_e70(*, seed, lr, mode, value, layers):
    spec = route.validate_spec(mode=mode, value=value, layers=layers)
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f'lr must be finite and > 0, got {lr!r}')
    original_seal = u.seal
    t_start = perf_counter()

    def wrapped_config_for(parent, s):
        assert s == seed
        return config_for(parent, s, lr=lr, **spec)

    def seal_e125(out, metadata):
        assert metadata['kind'] == 'v5_e70_train'
        settings = dict(
            command=sys.orig_argv,
            seed=int(seed),
            lr=float(lr),
            e125=spec,
            layer_indices=list(route.layer_indices(spec['layers'])),
            total_steps=int(e70.MARKS[-1]),
            total_wall_seconds=perf_counter() - t_start,
        )
        u.save(out / 'settings.json', settings)
        original_seal(out, dict(metadata, kind=KIND, settings=settings))

    with patch.object(e70, 'config_for', wrapped_config_for), \
            patch.object(e70, 'snapshot', snapshot_code), \
            patch.object(engine, 'build', route.build), \
            patch.object(u, 'seal', seal_e125):
        yield


def run(tag, *, seed=DEFAULT_SEED, lr=DEFAULT_LR, mode='identity', value=DEFAULT_VALUE, layers=DEFAULT_LAYERS):
    assert tag.isidentifier()
    with patched_e70(seed=seed, lr=lr, mode=mode, value=value, layers=layers):
        return e70.run(tag, seed)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--lr', type=float, default=DEFAULT_LR)
    parser.add_argument('--mode', required=True, choices=route.MODES)
    parser.add_argument('--value', type=float, default=DEFAULT_VALUE)
    parser.add_argument('--layers', default=DEFAULT_LAYERS, choices=route.LAYER_SETS)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if torch.cuda.is_available():
        device = torch.device('cuda', 0)
        torch.cuda.set_device(device)
        side = torch.cuda.Stream(device=device)
        torch.cuda.synchronize(device)
        with torch.cuda.stream(side):
            out = run(
                args.tag,
                seed=args.seed,
                lr=args.lr,
                mode=args.mode,
                value=args.value,
                layers=args.layers,
            )
        torch.cuda.synchronize(device)
        return out
    return run(
        args.tag,
        seed=args.seed,
        lr=args.lr,
        mode=args.mode,
        value=args.value,
        layers=args.layers,
    )


if __name__ == '__main__':
    main()
