"""Unseen worlds for the four-way training-only acceptance test."""
from task import ROOT, write_json, sha
from admit_data import generate
from stress_data import make_world
import numpy as np

SEEDS = {'dev': list(range(421601,421604)), 'confirm': list(range(422001,422025))}
PANELS = ('four', 'vote', 'noisy', 'unstable', 'unequal')


def sample(seed, case):
    if case != 'unequal':
        return generate(seed, case)
    train, test, _, _ = make_world(seed,'rewire',4,[4,8,16,32])
    return {k: v[:, :4] for k,v in train.items()}, test


if __name__ == '__main__':
    root = ROOT / 'rotate_inputs'
    root.mkdir(exist_ok=False)
    for seeds in SEEDS.values():
        for seed in seeds:
            for case in PANELS:
                for part, vals in zip(('train','test'), sample(seed, case)):
                    np.savez(root/f'{seed}_{case}_{part}.npz', **vals)
    files = {p.name: sha(p) for p in sorted(root.glob('*.npz'))}
    write_json(root/'manifest.json',dict(seeds=SEEDS, panels=PANELS, files=files,
               sources={name:sha(__file__.replace('rotate_data.py',name))
                        for name in ('rotate_data.py', 'admit_data.py', 'stress_data.py')}))
    print(len(files), sha(root/'manifest.json'))
