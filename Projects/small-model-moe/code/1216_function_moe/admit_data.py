"""Fresh training-only acceptance panels with varying rule counts and corrupted labels."""
import numpy as np
from task import ROOT, sha, write_json
from stress_data import make_world, ITEMS

SEEDS = {'dev': list(range(321601, 321604)), 'confirm': list(range(322001, 322013))}
PANELS = {'two': ('rewire', 2), 'four': ('rewire', 4), 'eight': ('rewire', 8),
          'vote': ('majority', 4), 'unstable': ('random', 4), 'noisy': ('rewire', 4)}


def generate(seed, panel):
    task, rules = PANELS[panel]
    train, test, _, _ = make_world(seed, task, rules)
    train = {key: val[:, :4].copy() for key, val in train.items()}
    if panel == 'noisy':
        rng = np.random.default_rng(seed + 9911)
        mask = rng.random(train['y'].shape) < .05
        train['y'][mask] = (train['y'][mask] + rng.integers(1, ITEMS, mask.sum())) % ITEMS
    return train, test


if __name__ == '__main__':
    root = ROOT / 'admit_inputs'
    root.mkdir(exist_ok=False)
    for seeds in SEEDS.values():
        for seed in seeds:
            for panel in PANELS:
                for part, values in zip(('train','test'), generate(seed, panel)):
                    np.savez(root/f'{seed}_{panel}_{part}.npz', **values)
    files = {p.name: sha(p) for p in sorted(root.glob('*.npz'))}
    write_json(root/'manifest.json', dict(seeds=SEEDS, panels=PANELS, files=files, code=sha(__file__),
                                         generator=sha(__file__.replace('admit_data.py','stress_data.py'))))
    print(len(files), sha(root/'manifest.json'))
