"""Generate independent worlds. Only public training records enter optimization."""
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
BASE = HERE.parent / '1216_function_moe'
ROOT = Path(os.environ.get('LEARNED_ROUTE_ROOT','/data/250010109/MoE_Router/experiments/1216_learned_router'))
sys.path.insert(0, str(BASE))
from task import sha, write_json
from stress_data import make_world, CODES, encode, ITEMS
sys.path.remove(str(BASE))  # Never shadow local analysis modules with sibling scripts.

SEEDS = {'dev': range(521601,521605), 'confirm': range(522001,522017)}
CASES = ('rewire','majority','random')


def public_codes(j,y):
    """Common prediction for use on other addresses, and excluding each address's own labels."""
    n, k = j.shape
    assert y.shape == j.shape and not (np.diff(np.sort(j,axis=1),axis=1)==0).any()
    hist = np.zeros((ITEMS,ITEMS), dtype=np.int32)
    np.add.at(hist,(j,y),1)
    own = hist[j].copy()
    own[np.arange(n)[:,None],np.arange(k),y] -= 1
    assert np.all(own.sum(2)>0)
    return hist.argmax(1), own.argmax(-1)


def read(seed,case,part,source='inputs'):
    root = ROOT / source
    file = f'{seed}_{case}_{part}.npz'
    assert json.loads((root/'manifest.json').read_text())['files'][file] == sha(root/file)
    with np.load(root/file,allow_pickle=False) as data:
        return {key:data[key] for key in data.files}


def assemble(seed,case):
    train, test, support, query = make_world(seed,case)
    train={k:v[:,:4].copy() for k,v in train.items()}
    # Prevent any split sharing a rare-address question with the training/support records.
    assert not np.intersect1d(test['hold'],train['j'][test['g']>0]).size
    assert not np.intersect1d(query['j'], support['j']).size
    assert not (train['j'][:,:,None] == test['j'][:,None,:]).any()
    assert set(train)==set(support)=={'j','y'}
    return dict(train=train,test=test,support=support,query=query)


def prepare(name, seeds, cases, generator, sources):
    root = ROOT / name
    root.mkdir(exist_ok=False,parents=True)
    for phase in seeds:
        for seed in seeds[phase]:
            for case in cases:
                parts = generator(seed,case)
                for suffix, data in parts.items():
                    np.savez(root/f'{seed}_{case}_{suffix}.npz', **data)
    files={p.name:sha(p) for p in sorted(root.glob('*.npz'))}
    write_json(root/'manifest.json',dict(seeds={k:list(v) for k,v in seeds.items()},cases=cases,
               sources={Path(s).name:sha(s) for s in sources},files=files))
    print(root, len(files),sha(root/'manifest.json'))


if __name__ == '__main__':
    prepare('inputs',SEEDS, CASES,assemble,[__file__,BASE/'stress_data.py',BASE/'task.py'])
