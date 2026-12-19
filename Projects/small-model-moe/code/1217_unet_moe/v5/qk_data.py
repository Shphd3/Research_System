"""Build V5 E15 evidence-selection data from frozen four-row tables."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

SOURCE_ROWS = {'train': 65536, 'old': 12288, 'tail': 8192}
BATCH, WARM, MIX, REVIEW = 64, 384, 384, 128
STEPS = WARM + MIX + REVIEW
SEGMENT = 12
MIX_COUNTS = np.array([52, 6, 4, 2])
EVAL_ROWS = 384
NOISE = .10
COLORS, PAIR_WORDS, VOCAB = 16, 12, 95
FUNCTIONS = ('same_place_same_item', 'other_place_same_item',
             'same_place_other_item', 'other_place_other_item')
A_WORDS = [f'<v5-a{i:02}>' for i in range(PAIR_WORDS)]
B_WORDS = [f'<v5-b{i:02}>' for i in range(PAIR_WORDS)]


def records(x):
    return x[..., 2:32:8], x[..., 4:32:8], x[..., 7:32:8]


def table_keys(x):
    place, item, color = (field.astype(np.int64) for field in records(x))
    canonical = np.sort((place * 71 + item) * 71 + color, axis=-1)
    return np.ascontiguousarray(canonical).view(np.dtype('V32')).reshape(-1)


def verify_disjoint_tables(splits):
    keys = {name: np.unique(table_keys(x)) for name, (x, _) in splits.items()}
    for first, second in (('train', 'old'), ('train', 'tail'), ('old', 'tail')):
        assert not np.intersect1d(keys[first], keys[second], assume_unique=True).size, (first, second)


def learn_aliases(x, original_y):
    places, _, colors = records(x)
    matching = colors == original_y[:, None]
    assert (matching.sum(1) == 1).all()
    aliases = x[:, 40]
    known = np.unique(np.column_stack((aliases, places[matching])), axis=0)
    np.testing.assert_array_equal(known[:, 0], np.arange(23, 39))
    return known[:, 1]


def select_rows(x, aliases, function):
    """Select a record using the original question and a metadata function ID."""
    place, item, color = records(x)
    same_place = place == aliases[x[..., 40] - 23][..., None]
    same_item = item == x[..., 37, None]
    relative = (~same_place).astype(np.uint8) + 2 * (~same_item).astype(np.uint8)
    chosen = relative == np.asarray(function)[..., None]
    assert (chosen.sum(-1) == 1).all()
    pos = chosen.argmax(-1).astype(np.uint8)
    target = np.take_along_axis(color, pos[..., None], axis=-1).squeeze(-1) - 55
    return pos, target


def verify_source_panel(name, x, y):
    """Check source dimensions and the whole-table blocks retained upstream."""
    n = len(x)
    assert x.shape == (n, 45) and y.shape == (n,), (name, 'input and label shapes')
    assert x.dtype == y.dtype == np.uint8
    capacity = SOURCE_ROWS[name]
    if name == 'train':
        assert n == capacity, (name, 'training rows', n)
        return
    assert n % 16 == 0, (name, 'incomplete table block', n)
    assert 98 * capacity < 100 * n <= 100 * capacity, (name, 'retained rows', n)
    assert n // 16 >= EVAL_ROWS, (name, 'too few table blocks', n // 16)
    keys = table_keys(x)
    blocks = keys.view(np.uint8).reshape(-1, 16, keys.itemsize)
    assert (blocks == blocks[:, :1]).all(), (name, 'mixed tables within a block')


def verify_source(splits):
    for name, (x, y) in splits.items():
        verify_source_panel(name, x, y)
        place, item, color = records(x)
        assert ((15 <= place) & (place <= 22)).all()
        assert ((39 <= item) & (item <= 54)).all()
        assert ((55 <= color) & (color <= 70)).all()
        assert ((23 <= x[:, 40]) & (x[:, 40] <= 38)).all()
        assert ((39 <= x[:, 37]) & (x[:, 37] <= 54)).all()
        assert (x[:, 44] == 14).all()
        for field in (place, item):
            ordered = np.sort(field, axis=1)
            assert (ordered[:, 0] == ordered[:, 1]).all() and (ordered[:, 2] == ordered[:, 3]).all()
            assert (ordered[:, 1] < ordered[:, 2]).all()
        for field in (place.astype(np.int64) * 71 + item, color):
            assert (np.diff(np.sort(field, axis=1), axis=1) > 0).all()
    aliases = learn_aliases(*splits['train'])
    for x, y in splits.values():
        np.testing.assert_array_equal(select_rows(x, aliases, 0)[1] + 55, y)
    verify_disjoint_tables(splits)
    return aliases


def make_pairs(rng):
    class_a, class_b = [rng.permutation(np.repeat(np.arange(4, dtype=np.uint8), 3)) for _ in range(2)]
    pair_e = class_a[:, None] ^ class_b[None, :]
    held = np.zeros_like(pair_e, dtype=bool)
    for a in range(4):
        left = np.flatnonzero(class_a == a)
        for b in range(4):
            right = np.flatnonzero(class_b == b)
            held[left, rng.permutation(right)] = True
    perm = pair_e.copy()
    for e in range(1, 4):
        for is_held in (False, True):
            positions = rng.permutation(np.flatnonzero((pair_e == e) & (held == is_held)))
            perm.ravel()[positions] = np.repeat(np.arange(1, 4), len(positions) // 3)
    return dict(class_a=class_a, class_b=class_b, pair_e=pair_e, pair_held=held, pair_perm=perm)


def verify_pairs(pairs):
    a, b, e, held, perm = (pairs[key] for key in ('class_a', 'class_b', 'pair_e', 'pair_held', 'pair_perm'))
    for classes in (a, b):
        np.testing.assert_array_equal(np.sort(classes), np.repeat(np.arange(4), 3))
    np.testing.assert_array_equal(e, a[:, None] ^ b[None, :])
    assert held.dtype == np.bool_ and held.shape == e.shape == perm.shape
    for function in range(4):
        for is_held, per_word in ((False, 2), (True, 1)):
            use = (e == function) & (held == is_held)
            np.testing.assert_array_equal(use.sum(0), np.full(PAIR_WORDS, per_word))
            np.testing.assert_array_equal(use.sum(1), np.full(PAIR_WORDS, per_word))
            observed = np.bincount(perm[use], minlength=4)
            n = PAIR_WORDS * per_word
            expected = [n, 0, 0, 0] if function == 0 else [0, n // 3, n // 3, n // 3]
            np.testing.assert_array_equal(observed, expected)


def pool(pairs, e, held):
    return np.flatnonzero((pairs['pair_e'] == e) & (pairs['pair_held'] == held))


def train_schedule(pairs, rng):
    seen = [pool(pairs, e, False) for e in range(4)]

    def common(steps):
        balanced = np.resize(rng.permutation(seen[0]), steps * BATCH)
        return rng.permutation(balanced).reshape(steps, BATCH)

    warm = common(WARM)
    segments = []
    for _ in range(MIX // SEGMENT):
        columns = [rng.permutation(np.tile(ids, SEGMENT * count // len(ids))).reshape(SEGMENT, count)
                   for ids, count in zip(seen, MIX_COUNTS, strict=True)]
        segments.append(rng.permuted(np.concatenate(columns, axis=1), axis=1))
    return np.concatenate((warm, *segments, common(REVIEW)))


def eval_indices(size, rng, count=EVAL_ROWS):
    candidates = np.arange(size // 16) * 16 + rng.integers(16, size=size // 16)
    return rng.permutation(candidates)[:count]


def eval_pairs(pairs, held, rng, count=EVAL_ROWS):
    rows = []
    for e in range(4):
        ids = pool(pairs, e, held)
        assert count % len(ids) == 0
        rows.append(rng.permutation(np.tile(ids, count // len(ids))))
    return np.stack(rows)


def oracle_function(x, pair_e):
    """Metadata lookup keyed by the two visible anonymous tokens. For oracle controls only."""
    return pair_e[x[..., 42] - 71, x[..., 43] - 83]


def pair_ids(x):
    a, b = x[..., 42].astype(np.int64) - 71, x[..., 43].astype(np.int64) - 83
    assert ((0 <= a) & (a < PAIR_WORDS) & (0 <= b) & (b < PAIR_WORDS)).all()
    return a * PAIR_WORDS + b


def encode(original, ids, aliases, pairs):
    x = original.copy()
    a, b = np.divmod(ids, PAIR_WORDS)
    x[..., 42], x[..., 43] = a + 71, b + 83
    function = pairs['pair_e'].ravel()[ids]
    pos, clean = select_rows(x, aliases, function)
    return dict(x=x, y=clean, e=function, perm=pairs['pair_perm'].ravel()[ids], pos=pos)


def corrupt(clean, rng):
    mask = rng.random(clean.shape) < NOISE
    redraw = rng.integers(COLORS, size=clean.shape, dtype=np.uint8)
    return np.where(mask, redraw, clean), mask


def expected_nll(logits, clean):
    """Exact per-example CE under the training target distribution."""
    scores = np.asarray(logits, dtype=np.float64)
    shifted = scores - scores.max(axis=-1, keepdims=True)
    negative_logp = np.logaddexp.reduce(shifted, axis=-1, keepdims=True) - shifted
    gold = np.take_along_axis(negative_logp, clean[..., None], axis=-1).squeeze(-1)
    return (1. - NOISE) * gold + NOISE * negative_logp.mean(axis=-1)


def expected_accuracy(pred, clean):
    return (1. - NOISE) * (pred == clean) + NOISE / COLORS


def verify_encoded(data, key, originals, aliases, pairs, clean):
    x = data[key + '_x']
    assert x.dtype == np.uint8 and x.shape == originals.shape
    np.testing.assert_array_equal(x[..., :42], originals[..., :42])
    np.testing.assert_array_equal(x[..., 44], originals[..., 44])
    ids = pair_ids(x)
    a, b = np.divmod(ids, PAIR_WORDS)
    e = pairs['class_a'][a] ^ pairs['class_b'][b]
    np.testing.assert_array_equal(oracle_function(x, pairs['pair_e']), e)
    np.testing.assert_array_equal(data[key + '_e'], e)
    np.testing.assert_array_equal(data[key + '_perm'], pairs['pair_perm'].ravel()[ids])
    pos, target = select_rows(originals, aliases, e)
    np.testing.assert_array_equal(data[key + '_pos'], pos)
    np.testing.assert_array_equal(clean, target)
    return ids


def verify_world(data, splits, noise_state):
    verify_pairs(data)
    aliases = data['alias_to_place']
    np.testing.assert_array_equal(aliases, learn_aliases(*splits['train']))
    idx = data['train_idx']
    assert idx.shape == (STEPS, BATCH) and np.unique(idx).size == STEPS * BATCH == 57344
    assert ((0 <= idx) & (idx < len(splits['train'][0]))).all()
    clean = data['train_clean']
    train = verify_encoded(data, 'train', splits['train'][0][idx], aliases, data, clean)
    assert not data['pair_held'].ravel()[train].any()
    function = data['train_e']
    assert (function[:WARM] == 0).all() and (function[WARM + MIX:] == 0).all()
    seen = [pool(data, e, False) for e in range(4)]
    for part in (train[:WARM], train[WARM + MIX:]):
        counts = np.bincount(part.ravel(), minlength=PAIR_WORDS**2)[seen[0]]
        assert counts.max() - counts.min() <= 1
    mixed = function[WARM:WARM + MIX]
    np.testing.assert_array_equal(np.stack([(mixed == e).sum(1) for e in range(4)], axis=1),
                                  np.broadcast_to(MIX_COUNTS, (MIX, 4)))
    segments = train[WARM:WARM + MIX].reshape(-1, SEGMENT * BATCH)
    for segment in segments:
        counts = np.bincount(segment, minlength=PAIR_WORDS**2)
        for e, ids in enumerate(seen):
            np.testing.assert_array_equal(counts[ids], np.full(24, SEGMENT * MIX_COUNTS[e] // 24))
    noise_rng = np.random.default_rng(0)
    noise_rng.bit_generator.state = noise_state
    observed, noise = corrupt(clean, noise_rng)
    assert data['train_noise'].dtype == np.bool_ and data['train_y'].dtype == np.uint8
    np.testing.assert_array_equal(data['train_noise'], noise)
    np.testing.assert_array_equal(data['train_y'], observed)

    for split in ('old', 'tail'):
        source = splits[split][0]
        shared = data[split + '_seen_idx']
        assert shared.shape == (4, EVAL_ROWS)
        assert ((0 <= shared) & (shared < len(source))).all()
        assert np.unique(shared[0] // 16).size == EVAL_ROWS
        np.testing.assert_array_equal(shared, np.broadcast_to(shared[0], shared.shape))
        for name, held in (('seen', False), ('held', True)):
            key = split + '_' + name
            np.testing.assert_array_equal(data[key + '_idx'], shared)
            clean = data[key + '_y']
            ids = verify_encoded(data, key, source[shared], aliases, data, clean)
            np.testing.assert_array_equal(data[key + '_e'], np.broadcast_to(np.arange(4)[:, None], shared.shape))
            assert np.all(data['pair_held'].ravel()[ids] == held)
            for e in range(4):
                pairs = pool(data, e, held)
                counts = np.bincount(ids[e], minlength=PAIR_WORDS**2)
                np.testing.assert_array_equal(counts[pairs], np.full(len(pairs), EVAL_ROWS // len(pairs)))
            for values in (clean, data[key + '_pos']):
                assert (np.diff(np.sort(values.astype(np.int64), axis=0), axis=0) > 0).all()


def make_world(world, splits):
    aliases = verify_source(splits)
    rng = np.random.default_rng([world, 121715])
    pairs = make_pairs(rng)
    data = dict(**pairs, alias_to_place=aliases)
    train_ids = train_schedule(pairs, rng)
    idx = rng.permutation(len(splits['train'][0]))[:STEPS * BATCH].reshape(STEPS, BATCH)
    train = encode(splits['train'][0][idx], train_ids, aliases, pairs)
    data.update({'train_' + key: value for key, value in train.items()})
    data['train_idx'] = idx
    data['train_clean'] = train['y']
    noise_state = rng.bit_generator.state
    data['train_y'], data['train_noise'] = corrupt(train['y'], rng)
    for split in ('old', 'tail'):
        source = splits[split][0]
        idx = np.broadcast_to(eval_indices(len(source), rng), (4, EVAL_ROWS)).copy()
        for panel, held in (('seen', False), ('held', True)):
            key = split + '_' + panel
            values = encode(source[idx], eval_pairs(pairs, held, rng), aliases, pairs)
            data.update({key + '_' + field: value for field, value in values.items()})
            data[key + '_idx'] = idx.copy()
    verify_world(data, splits, noise_state)
    return data, noise_state


def generate(tag, worlds):
    import universal as u
    import registry

    assert tag.isidentifier() and len(worlds) == len(set(worlds))
    rel = 'inputs/' + tag
    out = u.ROOT / rel
    out.mkdir(parents=True)
    assets = [f'um1217_inputs_e15w{world}' for world in worlds]
    flags = [arg for asset in assets for arg in ('--asset', asset)]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output',
                    str((out / 'access.json').resolve())], cwd=u.REPO, check=True)
    entries, vocabulary = [], None
    for world, asset in zip(worlds, assets, strict=True):
        source = u.ROOT / 'inputs' / f'e15w{world}'
        manifest_path = source / 'manifest.json'
        manifest_hash = u.sha(manifest_path)
        manifest = u.read(manifest_path)
        assert manifest['id'] == asset
        u.check_files(source, manifest['files'])
        words = u.read(source / 'vocab.json')
        assert len(words) == 71
        if vocabulary is None:
            vocabulary = words + A_WORDS + B_WORDS
            assert len(set(vocabulary)) == len(vocabulary) == VOCAB
        assert words == vocabulary[:71]
        with np.load(source / 'arrays.npz') as original:
            splits = {key: (original[key + '_x'], original[key + '_y']) for key in SOURCE_ROWS}
        data, noise_state = make_world(world, splits)
        filename = f'w{world}.npz'
        np.savez_compressed(out / filename, **data)
        input_hashes = {key: u.digest(x, y) for key, (x, y) in splits.items()}
        index_hashes = {key: u.digest(value) for key, value in data.items() if key.endswith('_idx')}
        assert u.sha(manifest_path) == manifest_hash
        u.check_files(source, {name: manifest['files'][name] for name in ('arrays.npz', 'vocab.json')})
        entries.append(dict(world=world, asset=asset, source_manifest=manifest_hash, file=filename,
                            sha=u.sha(out / filename), input_hashes=input_hashes,
                            index_hashes=index_hashes, noise_state=noise_state))
        print('verified', world, filename, flush=True)
    u.save(out / 'vocab.json', vocabulary)
    u.save(out / 'metadata.json', dict(functions=list(FUNCTIONS), query_token_positions=[42, 43],
           oracle_only=['pair_e', 'class_a', 'class_b', 'alias_to_place'],
           verification_only=['pair_held', 'pair_perm'], learned_input='x only',
           training_target='train_y', evaluation_target='panel_y is clean',
           target_distribution=dict(clean_mass=1. - NOISE, uniform_mass=NOISE, classes=COLORS),
           panels=['old_seen', 'old_held', 'tail_seen', 'tail_held']))
    shutil.copyfile(__file__, out / Path(__file__).name)
    u.seal(out, dict(id=u.registry_id(rel), kind='v5_qk_evidence', worlds=worlds, records=entries,
                     vocab=VOCAB, span=45, batch=BATCH, warm=WARM, mix=MIX, review=REVIEW,
                     mix_counts=MIX_COUNTS.tolist(), eval_rows=EVAL_ROWS, noise=NOISE))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    registry.register(rel)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--worlds', nargs='+', type=int, required=True)
    args = parser.parse_args()
    generate(args.tag, args.worlds)
