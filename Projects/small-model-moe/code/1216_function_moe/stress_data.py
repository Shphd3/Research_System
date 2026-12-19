"""No low-frequency address, including new-address support, sees a held-out SKU."""
import numpy as np
from task import ROOT, sha, write_json

N, BITS, ITEMS, TEST = 1024, 8, 256, 64
STRESS_SEEDS = {'dev': list(range(221601, 221604)), 'confirm': list(range(222001, 222013))}
TASKS = {'rewire': (4, 8), 'majority': (4, 8), 'random': (4,)}
CODES = (((np.arange(ITEMS)[:, None] >> np.arange(BITS)) & 1) * 2 - 1).astype(float)


def encode(x):
    return ((x > 0).astype(int) * (1 << np.arange(BITS))).sum(-1)


def transformations(rng, case, rules=4):
    tables = [np.arange(ITEMS)]
    for _ in range(rules):
        bits = rng.choice(BITS, 4, replace=False)
        y = CODES.copy()
        if case == 'rewire':
            while True:
                src = rng.permutation(bits)
                if (src != bits).all():
                    break
            y[:, bits] = CODES[:, src] * rng.choice([-1, 1], 4)
        elif case == 'majority':
            for b in bits:
                src = rng.choice(BITS, 3, replace=False)
                y[:, b] = np.sign(CODES[:, src] @ rng.choice([-1, 1], 3))
        elif case == 'random':
            y[:, bits] = rng.choice([-1, 1], (ITEMS, 4))
        else:
            raise ValueError(case)
        tables.append(encode(y))
    return np.array(tables)


def make_world(seed, case, rules=4, sizes=None):
    rng = np.random.default_rng(seed)
    base = rng.permutation(ITEMS)
    roles = rng.permutation(ITEMS)
    hold = roles[-TEST:]
    special_train = roles[:-TEST]
    sizes = [16]*rules if sizes is None else list(sizes)
    assignments = rng.permutation(np.repeat(np.arange(rules+1), [N-sum(sizes)]+sizes))
    fresh = rng.permutation(np.repeat(np.arange(rules+1), [64]+[16]*rules))
    train = np.empty((N, 8), dtype=int)
    test = np.empty((N, TEST), dtype=int)
    # Balance public examples across item IDs. No public labels or group IDs enter training.
    pool = rng.permutation(ITEMS)
    ix = 0
    for c, g in enumerate(assignments):
        if g == 0:
            train[c] = pool[(ix + np.arange(8)) % ITEMS]
            test[c] = rng.choice(np.setdiff1d(pool, train[c]), TEST, replace=False)
            ix += 1
        else:
            train[c] = rng.choice(special_train, 8, replace=False)
            test[c] = hold
    support = np.stack([rng.choice(special_train, 4, replace=False) for _ in fresh])
    query = np.tile(hold, (len(fresh), 1))
    assert not (train[:, :, None] == test[:, None, :]).any()
    assert len(np.intersect1d(train[assignments != 0], hold)) == 0
    assert len(np.intersect1d(support, hold)) == 0
    table = transformations(rng, case, rules)
    def labels(g, j):
        return table[g[:, None], base[j]]
    return (dict(j=train, y=labels(assignments, train)),
            dict(j=test, y=labels(assignments, test), g=assignments, base=base, hold=hold, table=table),
            dict(j=support, y=labels(fresh, support)),
            dict(j=query, y=labels(fresh, query), g=fresh, base=base))


def prepare():
    root = ROOT / 'stress_inputs'
    root.mkdir(parents=True, exist_ok=False)
    for seeds in STRESS_SEEDS.values():
        for seed in seeds:
            for case in TASKS:
                for part, arrays in zip(('train', 'test', 'support', 'query'), make_world(seed, case)):
                    np.savez(root / f'{seed}_{case}_{part}.npz', **arrays)
    files = {p.name: sha(p) for p in sorted(root.glob('*.npz'))}
    write_json(root / 'manifest.json', dict(seeds=STRESS_SEEDS, cases=TASKS, files=files, code=sha(__file__)))
    print(len(files), sha(root / 'manifest.json'))


if __name__ == '__main__':
    prepare()
