"""Train and audit E127 on the sealed E70 next-token stream."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import torch

import e70_train as e70
import e125_route
import e127_increment as increment
import engine
import universal as u


KIND = 'v5_e127_train'
_original_config_for = e70.config_for
_original_snapshot = e70.snapshot


def snapshot_code(out, u_mod, modules):
    hashes = _original_snapshot(out, u_mod, (*modules, e125_route, increment))
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e127_increment.py')):
        hashes[str(path)] = u_mod.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return hashes


@contextmanager
def patched_e70(*, seed, lr, mode, value, layers):
    spec = increment.validate_spec(mode=mode, value=value, layers=layers)
    if isinstance(lr, bool) or not math.isfinite(lr) or lr <= 0:
        raise ValueError('E127 learning rate must be finite and positive')
    original_seal = u.seal

    def config_for(parent, run_seed):
        assert run_seed == seed
        cfg = _original_config_for(parent, run_seed)
        return dict(cfg, lr=float(lr), arch=dict(cfg['arch'], e127=spec))

    def seal(out, metadata):
        assert metadata['kind'] == 'v5_e70_train'
        cfg = metadata['config']
        assert (cfg['seed'], cfg['lr'], cfg['arch']['e127']) == (seed, lr, spec)
        settings = dict(command=metadata['command'], seed=seed, lr=float(lr), e127=spec,
                        layer_indices=list(increment.LAYER_SETS[spec['layers']]),
                        total_steps=e70.MARKS[-1])
        u.save(out / 'settings.json', settings)
        original_seal(out, dict(metadata, kind=KIND, settings=settings))

    with patch.object(e70, 'config_for', config_for), patch.object(e70, 'snapshot', snapshot_code), \
            patch.object(engine, 'build', increment.build), patch.object(u, 'seal', seal):
        yield


def run(tag, *, seed, lr, mode, value, layers):
    assert tag.isidentifier()
    with patched_e70(seed=seed, lr=lr, mode=mode, value=value, layers=layers):
        return e70.run(tag, seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--lr', type=float, required=True)
    parser.add_argument('--mode', choices=increment.MODES, required=True)
    parser.add_argument('--value', type=float, required=True)
    parser.add_argument('--layers', choices=increment.LAYER_SETS, required=True)
    args = parser.parse_args(argv)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    side = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(side):
        out = run(args.tag, seed=args.seed, lr=args.lr, mode=args.mode, value=args.value, layers=args.layers)
    torch.cuda.synchronize(device)
    return out


if __name__ == '__main__':
    main()
