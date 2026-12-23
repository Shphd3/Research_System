"""Run sealed E70 pretraining with E134 past-batch expert credit."""
import argparse
from contextlib import ExitStack, contextmanager
import math
from pathlib import Path
import shutil
from unittest.mock import patch

import torch

import e70_train as e70
import e125_route
import e134_credit as credit
import engine
import universal as u


KIND = 'v5_e134_train'
SEEDS = (2841, 2842)


def read_stats(path, spec):
    if spec['mode'] == 'identity':
        return dict(mode='identity', active_steps=0, active_tokens=0)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['config']['arch']['e134'] == spec
    state = saved['model']
    steps = int(state['e134_steps'])
    active_steps = int(state['e134_active_steps'])
    active_tokens = int(state['e134_active_tokens'])
    assert steps == saved['step'] == e70.MARKS[-1]
    assert active_steps == steps - max(1, spec['start'])
    assert active_tokens == active_steps * e70.BATCH * e70.SPAN
    observed, predicted = (state[f'e134_{name}'] for name in ('observed', 'predicted'))
    assert bool(state['e134_finite']) and torch.isfinite(state['e134_totals']).all()
    sums = dict(zip(credit.TOTALS, state['e134_totals'].tolist(), strict=True))
    return dict(mode=spec['mode'], completed_steps=steps, active_steps=active_steps, active_tokens=active_tokens,
                sums=sums, per_active_token={key: value / active_tokens if active_tokens else None
                                             for key, value in sums.items()},
                finite=True, observed_mass=observed.sum().item(), predicted_mass=predicted.sum().item(),
                observed_mass_by_expert=observed.sum(dim=1).tolist(), predicted_mass_by_expert=predicted.sum(dim=1).tolist())


@contextmanager
def patched_e70(seed, lr, spec):
    config_for, snapshot, seal = e70.config_for, e70.snapshot, u.seal

    def configure(parent, run_seed):
        assert seed == run_seed
        cfg = config_for(parent, run_seed)
        return dict(cfg, lr=lr, arch=dict(cfg['arch'], e134=spec))

    def snapshot_code(out, utils, modules):
        code = snapshot(out, utils, (*modules, credit, e125_route))
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e134_credit.py')):
            code[str(path)] = utils.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return code

    def seal_run(out, metadata):
        assert metadata['kind'] == 'v5_e70_train'
        cfg = metadata['config']
        assert (cfg['seed'], cfg['lr'], cfg['arch']['e134']) == (seed, lr, spec)
        settings = dict(command=metadata['command'], seed=seed, lr=lr, e134=spec,
                        stats='stats.json', decay=credit.DECAY, total_steps=e70.MARKS[-1])
        u.save(out / 'settings.json', settings)
        u.save(out / 'stats.json', read_stats(out / 'train' / 'final.pt', spec))
        return seal(out, dict(metadata, kind=KIND, settings=settings))

    with ExitStack() as stack:
        stack.enter_context(patch.object(e70, 'config_for', configure))
        stack.enter_context(patch.object(e70, 'snapshot', snapshot_code))
        stack.enter_context(patch.object(engine, 'build', credit.build))
        stack.enter_context(patch.object(u, 'seal', seal_run))
        if spec['mode'] != 'identity':
            stack.enter_context(patch.object(engine, 'objective', credit.objective))
        yield


def run(tag, *, mode, seed=2841, lr=.002, strength=1., start=512, layer=5, write=1., teach=0.):
    assert tag.isidentifier() and seed in SEEDS and math.isfinite(lr) and lr > 0.
    spec = credit.options(mode, strength, start, layer, write, teach)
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
    parser.add_argument('--mode', choices=credit.MODES, required=True)
    parser.add_argument('--seed', choices=SEEDS, type=int, default=2841)
    parser.add_argument('--lr', type=float, default=.002)
    parser.add_argument('--strength', type=float, default=1.)
    parser.add_argument('--start', type=int, default=512)
    parser.add_argument('--layer', type=int, default=5)
    parser.add_argument('--write', type=float, default=1.)
    parser.add_argument('--teach', type=float, default=0.)
    args = vars(parser.parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
