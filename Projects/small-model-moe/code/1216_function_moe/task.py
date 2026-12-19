"""Synthetic one-token task. Training and evaluation live in separate files."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
ROOT = Path(os.environ.get('FNMOE_ROOT', '/data/250010109/MoE_Router/experiments/1216_function_moe'))
D, C = 16, 256
SEEDS = {'dev': list(range(121601, 121604)), 'confirm': list(range(122001, 122013))}
CASES = {'shared': (2, 4, 6, 8), 'partial': (4, 8), 'separate': (4, 8)}
TOOLS = '锤子 剪刀 扳手 温度计 画笔 铁锹 卷尺 放大镜 钳子 扫帚 手电筒 水桶 刷子 计算器 相机 望远镜'.split()
ROLES = ('木工 裁缝 汽修工 护士 画家 园丁 测量员 珠宝匠 电工 清洁工 巡夜员 消防员 油漆工 会计 摄影师 观鸟员 '
         '铁匠 理发师 水管工 化验员 插画师 铲雪工 室内设计师 钟表匠 装配工 保洁员 探洞员 花农 粉刷工 出纳 记者 领航员').split()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def shuffle_different(rng, selected):
    while True:
        new = rng.permutation(selected)
        if (new != selected).all():
            return new


def generate(seed, case):
    """IDs are random. Only evaluation knows the named tools, base or rule index."""
    rng = np.random.default_rng(seed)
    symbols = rng.permutation(D)
    base = np.tile(symbols, 2)
    job = rng.permutation(2 * D)
    names = np.array(ROLES)[job]
    base = base[job]
    tools = np.array(TOOLS)[symbols.argsort()]
    aliases = np.array([np.flatnonzero(base == u) for u in range(D)])
    # A different address permutation in every world prevents arithmetic routing.
    grid = (rng.permutation(D)[:, None] + rng.permutation(D)[None, :]) % D
    address = rng.permutation(C)
    group = np.where(grid < 4, grid + 1, 0).reshape(-1)[address]
    order = np.array([rng.permutation(D) for _ in range(C)])
    train_job = aliases[order[:, :8], rng.integers(0, 2, (C, 8))]
    test_job = aliases[order[:, 8:]].reshape(C, -1)
    table = np.tile(np.arange(D), (C, 1))
    for g in (np.flatnonzero(group) if case == 'separate' else range(1, 5)):
        chosen = rng.choice(D, 8, replace=False) if case == 'partial' else np.arange(D)
        transform = np.arange(D)
        transform[chosen] = shuffle_different(rng, chosen)
        table[g if case == 'separate' else (group == g)] = transform
    idx = np.arange(C)[:, None]
    assert not (base[train_job][:, :, None] == base[test_job][:, None, :]).any()
    assert np.array_equal(np.bincount(group), [192, 16, 16, 16, 16])
    assert (np.sort(table, axis=1) == np.arange(D)).all()
    assert ((table != np.arange(D)).sum(1) == (group > 0) * (8 if case == 'partial' else 16)).all()
    train = dict(j=train_job, y=table[idx, base[train_job]])
    test = dict(j=test_job, y=table[idx, base[test_job]], base=base, group=group, address=address,
                tools=tools, names=names, table=table)
    return train, test


def dataset(seed, case, part, folder='inputs'):
    root = ROOT / folder
    manifest = json.loads((root / 'manifest.json').read_text())
    file = f'{seed}_{case}_{part}.npz'
    assert manifest['files'][file] == sha(root / file), 'data hash mismatch'
    with np.load(root / file, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def prepare():
    root = ROOT / 'inputs'
    root.mkdir(parents=True, exist_ok=False)
    for seeds in SEEDS.values():
        for seed in seeds:
            for case in CASES:
                for part, values in zip(('train', 'test'), generate(seed, case)):
                    np.savez(root / f'{seed}_{case}_{part}.npz', **values)
    files = {p.name: sha(p) for p in sorted(root.glob('*.npz'))}
    write_json(root / 'manifest.json', dict(seeds=SEEDS, cases=CASES, files=files,
                                           code=sha(__file__), generator=str(Path(__file__).resolve())))
    print(root, len(files), sha(root / 'manifest.json'))


if __name__ == '__main__':
    prepare()
