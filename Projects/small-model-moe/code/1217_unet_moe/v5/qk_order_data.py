"""Build matched symmetric, directional and randomized Q17 cue datasets."""
import argparse
from itertools import combinations
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

import qk_data as data


CLASSES = 4
STRIDE = 6
SEED = 121717
CONDITIONS = ('symmetric', 'directional', 'randomized')
PANELS = ('old_seen', 'old_held', 'tail_seen', 'tail_held')
MIX = slice(data.WARM, data.WARM + data.MIX)
MIX_COUNTS = (52, 4, 4, 4)
EDGES = tuple(a * CLASSES + b for a in range(CLASSES) for b in range(CLASSES) if a != b)


def partitions(symmetric, directional):
    """Enumerate exact covers by triples containing each rare function in both maps."""
    triples = [triple for triple in combinations(EDGES, 3)
               if len(set(symmetric[list(triple)])) == len(set(directional[list(triple)])) == 3]

    def cover(remaining):
        if not remaining:
            yield ()
            return
        first = min(remaining)
        for triple in triples:
            if triple[0] == first and remaining.issuperset(triple):
                for rest in cover(remaining.difference(triple)):
                    yield (triple, *rest)

    return tuple(cover(set(EDGES)))


def class_design(rng):
    a, b = np.indices((CLASSES, CLASSES), dtype=np.int64)
    symmetric = (a ^ b).ravel().astype(np.uint8)
    directional = ((b - a) % CLASSES).ravel().astype(np.uint8)
    covers = partitions(symmetric, directional)
    triples = np.asarray(covers[rng.integers(len(covers))])
    randomized = np.zeros(CLASSES ** 2, dtype=np.uint8)
    for triple in triples:
        randomized[triple] = rng.permutation(np.arange(1, CLASSES, dtype=np.uint8))
    return (symmetric, directional, randomized), triples


def cue_classes(raw):
    a, b = (raw[name].astype(np.int64) for name in ('class_a', 'class_b'))
    return (CLASSES * a[:, None] + b[None, :]).ravel()


def rare_pools(classes, held, want_held):
    pools = {edge: np.flatnonzero((classes == edge) & (held == want_held)) for edge in EDGES}
    assert all(len(ids) == (3 if want_held else STRIDE) for ids in pools.values())
    return pools


def training_ids(original, rare_positions, pools, rng):
    """Place twelve ordered class edges at the original rare coordinates each step."""
    ids = original.copy()
    ordered = np.empty((data.MIX, len(EDGES)), dtype=ids.dtype)
    for column, edge in enumerate(EDGES):
        pool = pools[edge]
        ordered[:, column] = np.concatenate([rng.permutation(pool) for _ in range(data.MIX // STRIDE)])
    for step, choices in enumerate(ordered):
        ids[MIX][step, rare_positions[step]] = rng.permutation(choices)
    return ids


def evaluation_ids(triples, pools, rng):
    """Assign the same three rare cue IDs to each table before function rebucketing."""
    order = np.concatenate([rng.permutation(len(triples)) for _ in range(data.EVAL_ROWS // len(triples))])
    edges = triples[order]
    cues = np.empty_like(edges)
    for edge, pool in pools.items():
        rows, slots = np.nonzero(edges == edge)
        draws = np.concatenate([rng.permutation(pool) for _ in range(len(rows) // len(pool))])
        cues[rows, slots] = draws
    return cues


def rebucket(public_ids, rare_ids, function):
    """Reorder each table's common cue and three matched rare cues into function rows."""
    columns = np.arange(len(public_ids))
    rows = function[rare_ids]
    np.testing.assert_array_equal(np.sort(rows, axis=1), np.broadcast_to([1, 2, 3], rows.shape))
    ids = np.empty((CLASSES, len(columns)), dtype=rare_ids.dtype)
    ids[0] = public_ids
    ids[rows, columns[:, None]] = rare_ids
    return ids


def verify_encoded(result, key, original_x, aliases, clean, classes, lookup):
    """Verify cue encoding against the selected condition's ordered class map."""
    x = result[key + '_x']
    assert x.dtype == np.uint8 and x.shape == original_x.shape
    np.testing.assert_array_equal(x[..., :42], original_x[..., :42])
    np.testing.assert_array_equal(x[..., 44], original_x[..., 44])
    ids = data.pair_ids(x)
    function = lookup[classes[ids]]
    np.testing.assert_array_equal(data.oracle_function(x, result['pair_e']), function)
    np.testing.assert_array_equal(result[key + '_e'], function)
    np.testing.assert_array_equal(result[key + '_perm'], result['pair_perm'].ravel()[ids])
    pos, target = data.select_rows(original_x, aliases, function)
    np.testing.assert_array_equal(result[key + '_pos'], pos)
    np.testing.assert_array_equal(clean, target)
    return ids


def verify_world(original, result, train_ids, eval_ids, classes, lookup):
    """Check the fixed sample, supervision and evaluation contracts for one condition."""
    old_e, e = original['train_e'], result['train_e']
    rare = old_e > 0
    np.testing.assert_array_equal(e > 0, rare)
    for key in ('train_idx', 'train_noise', 'alias_to_place', 'class_a', 'class_b', 'pair_held', 'pair_perm'):
        np.testing.assert_array_equal(result[key], original[key])
    for key in ('train_x', 'train_y', 'train_clean', 'train_e', 'train_perm', 'train_pos'):
        np.testing.assert_array_equal(result[key][~rare], original[key][~rare], err_msg=key)
    ids = verify_encoded(result, 'train', original['train_x'], original['alias_to_place'],
                         result['train_clean'], classes, lookup)
    np.testing.assert_array_equal(ids, train_ids)
    assert not result['pair_held'].ravel()[ids].any()
    noisy = original['train_noise']
    np.testing.assert_array_equal(result['train_y'][noisy], original['train_y'][noisy])
    np.testing.assert_array_equal(result['train_y'][~noisy], result['train_clean'][~noisy])
    counts = np.stack([(e[MIX] == k).sum(axis=1) for k in range(CLASSES)], axis=1)
    np.testing.assert_array_equal(counts, np.broadcast_to(MIX_COUNTS, counts.shape))
    train_rare = ids[MIX][rare[MIX]].reshape(data.MIX, len(EDGES))
    np.testing.assert_array_equal(np.sort(classes[train_rare], axis=1), np.broadcast_to(EDGES, train_rare.shape))
    held = result['pair_held'].ravel()
    active_rare = np.sort(np.concatenate(tuple(rare_pools(classes, held, False).values())))
    for start in range(0, data.MIX, STRIDE):
        np.testing.assert_array_equal(np.sort(train_rare[start:start + STRIDE].ravel()), active_rare)
    assert np.unique(result['train_idx']).size == data.STEPS * data.BATCH
    for panel in PANELS:
        key = panel + '_'
        is_held = panel.endswith('_held')
        np.testing.assert_array_equal(result[key + 'idx'], original[key + 'idx'])
        for field in ('x', 'y', 'e', 'perm', 'pos'):
            np.testing.assert_array_equal(result[key + field][0], original[key + field][0])
        observed = verify_encoded(result, panel, original[key + 'x'], original['alias_to_place'],
                                  result[key + 'y'], classes, lookup)
        assert observed.shape == (CLASSES, data.EVAL_ROWS)
        np.testing.assert_array_equal(np.sort(observed[1:].T, axis=1), np.sort(eval_ids[panel], axis=1))
        np.testing.assert_array_equal(result[key + 'e'], np.broadcast_to(np.arange(CLASSES)[:, None], observed.shape))
        assert (held[observed] == is_held).all()
        for function, row in enumerate(observed):
            expected_ids = data.pool(result, function, is_held)
            actual_ids, counts = np.unique(row, return_counts=True)
            np.testing.assert_array_equal(actual_ids, expected_ids)
            np.testing.assert_array_equal(counts, np.full(len(expected_ids), data.EVAL_ROWS // len(expected_ids)))
        for field in ('y', 'pos'):
            assert (np.diff(np.sort(result[key + field].astype(np.int64), axis=0), axis=0) > 0).all()


def build_world(original, world):
    """Build three conditions with one training stream and one cue multiset per table."""
    data.verify_pairs(original)
    classes = cue_classes(original)
    held = original['pair_held'].ravel()
    maps, triples = class_design(np.random.default_rng([SEED, world, 0]))
    np.testing.assert_array_equal(maps[0][classes].reshape(original['pair_e'].shape), original['pair_e'])
    original_ids = data.pair_ids(original['train_x'])
    np.testing.assert_array_equal(original['train_e'], original['pair_e'].ravel()[original_ids])
    rare = original['train_e'][MIX] > 0
    assert (rare.sum(1) == len(EDGES)).all()
    assert not original['train_e'][:data.WARM].any() and not original['train_e'][data.WARM + data.MIX:].any()
    train_ids = training_ids(original_ids, rare, rare_pools(classes, held, False),
                             np.random.default_rng([SEED, world, 1]))
    eval_ids, public_ids = {}, {}
    for stream, panel in enumerate(PANELS, 2):
        x, idx = (original[panel + '_' + field] for field in ('x', 'idx'))
        np.testing.assert_array_equal(idx, np.broadcast_to(idx[0], idx.shape))
        assert len(np.unique(idx[0] // 16)) == data.EVAL_ROWS
        for tokens in (x[..., :42], x[..., 44:]):
            np.testing.assert_array_equal(tokens, np.broadcast_to(tokens[0], tokens.shape))
        public_ids[panel] = data.pair_ids(x[0])
        pools = rare_pools(classes, held, panel.endswith('_held'))
        eval_ids[panel] = evaluation_ids(triples, pools, np.random.default_rng([SEED, world, stream]))
    data.verify_disjoint_tables({name: (original[key], None) for name, key in (
        ('train', 'train_x'), ('old', 'old_seen_x'), ('tail', 'tail_seen_x'))})
    for split in ('old', 'tail'):
        np.testing.assert_array_equal(original[f'{split}_seen_idx'], original[f'{split}_held_idx'])
        for part in (slice(0, 42), slice(44, 45)):
            np.testing.assert_array_equal(original[f'{split}_seen_x'][..., part], original[f'{split}_held_x'][..., part])

    outputs = []
    for lookup in maps:
        pair_e = lookup[classes].reshape(original['pair_e'].shape)
        result = dict(original, pair_e=pair_e)
        train = data.encode(original['train_x'], train_ids, original['alias_to_place'], result)
        result.update({f'train_{key}': value for key, value in train.items()})
        result['train_clean'] = train['y']
        result['train_y'] = np.where(original['train_noise'], original['train_y'], train['y'])
        for panel in PANELS:
            ids = rebucket(public_ids[panel], eval_ids[panel], lookup[classes])
            values = data.encode(original[panel + '_x'], ids, original['alias_to_place'], result)
            result.update({f'{panel}_{key}': value for key, value in values.items()})
        verify_world(original, result, train_ids, eval_ids, classes, lookup)
        outputs.append(result)
    for result in outputs[1:]:
        np.testing.assert_array_equal(result['train_x'], outputs[0]['train_x'])
    construction = dict(world=world, seed=[SEED, world], triples=triples.tolist(),
                        ordered_edge_functions={name: values.reshape(CLASSES, CLASSES).tolist()
                                                for name, values in zip(CONDITIONS, maps, strict=True)})
    return outputs, construction


def generate(source, targets, u, registry):
    source_rel = 'inputs/' + source
    target_rels = ['inputs/' + name for name in targets]
    assert len(set(targets)) == len(CONDITIONS) and source not in targets
    assert all(name.isidentifier() for name in targets)
    source_id = u.registry_id(source_rel)
    folders = [u.ROOT / rel for rel in target_rels]
    for path in folders:
        if path.exists():
            raise FileExistsError(path)
    for path in folders:
        path.mkdir(parents=True, exist_ok=False)
    receipt = folders[0] / 'access.json'
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', '--asset', source_id,
                    '--output', str(receipt.resolve())], cwd=u.REPO, check=True)
    for path in folders[1:]:
        shutil.copyfile(receipt, path / receipt.name)
    root = u.ROOT / source_rel
    manifest_path = root / 'manifest.json'
    digest = u.sha(manifest_path)
    manifest = u.read(manifest_path)
    assert manifest['id'] == source_id and manifest['kind'] == 'v5_qk_evidence'
    assert (manifest['span'], manifest['vocab'], manifest['batch'], manifest['warm'], manifest['mix'],
            manifest['review'], manifest['eval_rows'], manifest['noise']) == (
                45, data.VOCAB, data.BATCH, data.WARM, data.MIX, data.REVIEW, data.EVAL_ROWS, data.NOISE)
    records = {row['world']: row for row in manifest['records']}
    worlds = manifest['worlds']
    assert len(records) == len(manifest['records']) == len(worlds) and records.keys() == set(worlds)
    used = {name: manifest['files'][name] for name in ('vocab.json', 'metadata.json')}
    for world, row in records.items():
        name = f'w{world}.npz'
        assert row['file'] == name and row['sha'] == manifest['files'][name]
        used[name] = row['sha']
    u.check_files(root, used)
    source_identity = dict(id=source_id, manifest=str(manifest_path), sha256=digest, files=used)
    entries = [[] for _ in folders]
    construction = []
    for world in worlds:
        row = records[world]
        name = row['file']
        with np.load(root / name, allow_pickle=False) as archive:
            variants, design = build_world(dict(archive), world)
        construction.append(design)
        for folder, variant, index in zip(folders, variants, entries, strict=True):
            np.savez_compressed(folder / name, **variant)
            index.append(dict(row, sha=u.sha(folder / name), source_world_sha256=row['sha']))
    assert u.sha(manifest_path) == digest
    u.check_files(root, used)
    metadata = u.read(root / 'metadata.json')
    for condition, relative, folder, index in zip(CONDITIONS, target_rels, folders, entries, strict=True):
        shutil.copyfile(root / 'vocab.json', folder / 'vocab.json')
        shutil.copyfile(__file__, folder / Path(__file__).name)
        shutil.copyfile(data.__file__, folder / Path(data.__file__).name)
        design = dict(condition=condition, source=source_identity, cohort_outputs=dict(zip(CONDITIONS, target_rels, strict=True)),
                      seed=SEED, rare_per_step=list(MIX_COUNTS[1:]),
                      training='One example per ordered off-diagonal class pair per mixed update. Each block of six updates consumes all six original training cues per edge in a fresh permutation.',
                      directional='B class minus A class modulo four, computed in signed arithmetic.',
                      randomized='Choose uniformly among exact covers by four triples balanced under XOR and directed difference. Independently permute labels 1 through 3 within each triple, fixing that map across synonyms, splits and updates. The null is conditional on this balancing constraint.',
                      evaluation='Each table has one cue per edge of its assigned triple, plus its original public cue. Rotate triples equally and exhaust the synonym pool in shuffled cycles. Rebucket the exact same cue and table pairs by each condition function.',
                      noise='Reuse original train_noise flags and original train_y at those flags. Recompute clean targets from the matched table.',
                      permutation='pair_perm is inherited. Sample perm indexes it at the actual cue for provenance only and is never used as a label or model input for these controls.',
                      worlds=construction)
        u.save(folder / 'construction.json', design)
        u.save(folder / 'metadata.json', dict(metadata, condition=condition, verification_only=['pair_held', 'pair_perm', 'perm']))
        u.seal(folder, dict(id=u.registry_id(relative), kind='v5_qk_evidence', worlds=worlds, records=index,
                            vocab=data.VOCAB, span=45, batch=data.BATCH, warm=data.WARM, mix=data.MIX,
                            review=data.REVIEW, mix_counts=list(MIX_COUNTS), eval_rows=data.EVAL_ROWS,
                            noise=data.NOISE, source=source_identity, condition=condition))
        u.check_files(folder, u.read(folder / 'manifest.json')['files'])
    for relative in target_rels:
        registry.register(relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=('v5a2', 'v5b2', 'v5d4'), required=True)
    parser.add_argument('--targets', nargs=3, metavar=('SYM', 'DIR', 'RND'), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import registry
    import universal as u

    generate(args.source, args.targets, u, registry)


if __name__ == '__main__':
    main()
