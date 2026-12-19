"""Freeze held-out DCLM triples matched on words, position bin and prefix x count."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from lex_pairs import (BINS, END, FIRST, SPLITS, START, STOP, VOCAB,
                       _input_identity, _load_inputs, token_blocks, verify_samples as verify_pairs)


KINDS = 3
BATCH = 800
POSITION_BINS = 4
COUNT_BASE = 256
LINE_POS_BITS = (STOP - 1).bit_length() + 8
LINE_POS_MASK = (1 << LINE_POS_BITS) - 1


class SupportError(ValueError):
    def __init__(self, audit):
        self.audit = audit
        super().__init__(f"Insufficient disjoint triples. Shortfall by block: {audit['shortfall']}")


def deduplicated_lines(train, index, *, start=START, stop=STOP):
    """Apply the same four document identities and first-retained order as T2."""
    def identity(line):
        row = index[line]
        return (row['text'].tobytes(), row['tokens'].tobytes(),
                (row['shard'].item(), row['line'].item()), train[line].tobytes())

    known = tuple(set() for _ in range(4))
    for line in range(start):
        for key, seen in zip(identity(line), known, strict=True):
            seen.add(key)
    training = tuple(seen.copy() for seen in known)
    matches = np.zeros(4, dtype=np.int64)
    retained = []
    train_overlap = 0
    for line in range(start, stop):
        keys = identity(line)
        hits = [key in seen for key, seen in zip(keys, known, strict=True)]
        if any(hits):
            matches += hits
            train_overlap += any(key in seen for key, seen in zip(keys, training, strict=True))
        else:
            retained.append(line)
            for key, seen in zip(keys, known, strict=True):
                seen.add(key)
    audit = dict(input=stop - start, retained=len(retained), excluded=stop - start - len(retained),
                 train_overlap=train_overlap, matches=dict(zip(('text', 'tokens', 'shard_line', 'row'),
                                                             matches.tolist(), strict=True)))
    return np.asarray(retained, dtype=np.int64), audit


def prefix_counts(words, pos, x, y):
    """Recompute stored counts directly from original tokens and absolute positions."""
    positions = np.arange(words.shape[1])
    before_y = (words == y[:, None]) & (positions <= pos[:, None])
    nx = ((words == x[:, None]) & (positions < pos[:, None])).sum(1)
    ny = before_y.sum(1)
    nxy = ((words[:, :-1] == x[:, None]) & before_y[:, 1:]).sum(1)
    previous_y = np.where(before_y, positions, -1).max(1)
    return nx, ny, nxy, previous_y


def candidate_records(train, lines, groups, width):
    """Pack eligible positions as uint64 records sorted by cell, kind, line and pos."""
    chunks = []
    for begin in range(0, len(lines), BATCH):
        ids = lines[begin:begin + BATCH]
        words = train[ids]
        row = np.arange(len(ids))
        count = np.zeros((len(ids), VOCAB), dtype=np.uint16)
        last = np.full((len(ids), VOCAB), -1, dtype=np.int16)
        for pos in range(END):
            current = words[:, pos]
            if pos >= FIRST:
                target = words[:, pos + 1]
                nx, ny = count[row, current], count[row, target]
                use = (nx >= 1) & (ny <= 1) & np.isin(groups[current], (0, 1)) & (groups[target] >= 2)
                use &= current != target
                take = row[use]
                if len(take):
                    previous = last[take, target[take]]
                    linked = (previous > 0) & (words[take, np.maximum(previous - 1, 0)] == current[take])
                    kind = (ny[take] + linked).astype(np.uint64)
                    x, y = current[take].astype(np.uint64), target[take].astype(np.uint64)
                    cell = ((x * VOCAB + y) * POSITION_BINS + (pos - FIRST) // width) * COUNT_BASE + nx[take]
                    key = KINDS * cell + kind
                    packed = (ids[take].astype(np.uint64) << 8) | pos
                    chunks.append((key << LINE_POS_BITS) | packed)
            count[row, current] += 1
            last[row, current] = pos
    records = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint64)
    records.sort()
    return records


def candidate_cells(records, assignment):
    keys, at = np.unique(records >> LINE_POS_BITS, return_index=True)
    first = np.flatnonzero((keys[:-2] % KINDS == 0) & (keys[1:-1] == keys[:-2] + 1)
                           & (keys[2:] == keys[:-2] + 2))
    cell = (keys[first] // (KINDS * COUNT_BASE * POSITION_BINS)).astype(np.int64)
    x, y = cell // VOCAB, cell % VOCAB
    return dict(first=first, bounds=np.r_[at, len(records)], x=x, y=y, block=assignment[x])


def cell_options(records, cells, cell):
    first, bounds = cells['first'][cell], cells['bounds']
    return tuple((records[bounds[i]:bounds[i + 1]] & LINE_POS_MASK).astype(np.int64)
                 for i in range(first, first + KINDS))


def closest(options, rng=None):
    """Minimize the position range over three supports, with random ties when drawing."""
    # Within a cell, a document can contribute at most once: its exact nx
    # identifies a unique occurrence of x, which then fixes the target and kind.
    if any(not len(values) for values in options):
        return None
    if rng is not None:
        options = tuple(rng.permutation(values) for values in options)
    ordered = [values[np.argsort(values & 255, kind='stable')] for values in options]
    positions = [values & 255 for values in ordered]
    anchors = np.unique(np.concatenate(positions))
    offsets = [np.searchsorted(pos, anchors) for pos in positions]
    valid = np.logical_and.reduce([at < len(pos) for at, pos in zip(offsets, positions, strict=True)])
    offsets = [at[valid] for at in offsets]
    picked = np.stack([values[at] for values, at in zip(ordered, offsets, strict=True)], axis=1)
    spread = np.ptp(picked & 255, axis=1)
    best = np.flatnonzero(spread == spread.min())
    where = best[0] if rng is None else rng.choice(best)
    return picked[where], int(spread[where])


def sample_triples(records, cells, blocks, n, lines_count, rng):
    y, by_block = cells['y'], cells['block']
    quota = len(SPLITS) * n
    support = np.zeros((blocks, VOCAB), dtype=bool)
    support[by_block, y] = True
    targets = support.sum(1)
    candidate_counts = np.bincount(by_block, minlength=blocks)
    spread = np.asarray([closest(cell_options(records, cells, i))[1] for i in range(len(y))], dtype=np.int64)
    order = np.argsort(targets, kind='stable')
    selected = np.empty((blocks, len(SPLITS), n, KINDS), dtype=np.int64)
    used_lines, used_y = np.zeros(lines_count, dtype=bool), np.zeros(VOCAB, dtype=bool)
    filled, attempted = np.zeros(blocks, dtype=np.int64), np.zeros(blocks, dtype=np.int64)
    available_at_start = np.zeros(blocks, dtype=np.int64)
    for visit, block in enumerate(order):
        available_at_start[block] = (support[block] & ~used_y).sum()
        choices = rng.permutation(np.flatnonzero((by_block == block) & ~used_y[y]))
        scarcity = support[order[visit:]].sum(0)[y[choices]]
        picked = []
        for cell in choices[np.lexsort((spread[choices], scarcity))]:
            target = y[cell]
            if used_y[target]:
                continue
            attempted[block] += 1
            options = tuple(values[~used_lines[values >> 8]] for values in cell_options(records, cells, cell))
            match = closest(options, rng)
            if match is None:
                continue
            triple, _ = match
            assert np.unique(triple >> 8).size == KINDS
            picked.append(triple)
            used_lines[triple >> 8] = True
            used_y[target] = True
            if len(picked) == quota:
                selected[block] = np.asarray(picked)[rng.permutation(quota)].reshape(len(SPLITS), n, KINDS)
                break
        filled[block] = len(picked)
    audit = dict(candidate_cells=candidate_counts.tolist(), candidate_targets=targets.tolist(),
                 available_targets_at_start=available_at_start.tolist(), block_order=order.tolist(),
                 attempted_cells=attempted.tolist(), selected=filled.tolist(), shortfall=(quota - filled).tolist(),
                 requested_per_block=quota)
    if (filled != quota).any():
        raise SupportError(audit)
    return selected, audit


def split_columns(train, index, groups, counts, line, pos, blocks, n, width):
    words = train[line]
    row = np.arange(len(line))
    x, y = words[row, pos], words[row, pos + 1]
    kind = np.tile(np.repeat(np.arange(KINDS), n), blocks)
    nx, ny, nxy, previous_y = prefix_counts(words, pos, x, y)
    return dict(line=line, index=index[line], block=np.repeat(np.arange(blocks), KINDS * n),
                repeated=kind > 0, sample=np.tile(np.arange(n), blocks * KINDS), pos=pos,
                token=x, target=y, token_count=counts[x], target_count=counts[y],
                token_bucket=groups[x], target_bucket=groups[y], position_bin=(pos - FIRST) // width,
                kind=kind, nx=nx, ny=ny, nxy=nxy, previous_y=previous_y)


def make_splits(selected, train, index, groups, counts, width):
    blocks, _, n, _ = selected.shape
    result = {}
    for i, name in enumerate(SPLITS):
        packed = selected[:, i].transpose(0, 2, 1).reshape(-1)
        result[name] = split_columns(train, index, groups, counts, packed >> 8, packed & 255, blocks, n, width)
    return result


def verify_samples(splits, train, index, groups, counts, eligible, excluded, assignment, blocks, n, width):
    assert splits.keys() == set(SPLITS)
    assert all(splits[name]['line'].shape == (blocks * KINDS * n,) for name in SPLITS)
    lines = np.concatenate([splits[name]['line'] for name in SPLITS])
    assert np.unique(lines).size == len(lines), 'document reused'
    assert not np.isin(lines, excluded).any(), 'T2 document reused'
    assert np.isin(lines, eligible).all(), 'document outside the deduplicated pool'
    targets = []
    for name in SPLITS:
        data = splits[name]
        line, pos = data['line'], data['pos']
        assert pos.shape == line.shape and ((FIRST <= pos) & (pos < END)).all()
        expected = split_columns(train, index, groups, counts, line, pos, blocks, n, width)
        assert data.keys() == expected.keys()
        for key, value in expected.items():
            np.testing.assert_array_equal(data[key], value, err_msg=f'{name}.{key}')
        x, y, kind = expected['token'], expected['target'], expected['kind']
        assert np.isin(groups[x], (0, 1)).all() and (groups[y] >= 2).all() and (x != y).all()
        np.testing.assert_array_equal(assignment[x], expected['block'], err_msg=f'{name}.token block')
        assert (expected['nx'] >= 1).all()
        np.testing.assert_array_equal(expected['ny'], kind > 0, err_msg=f'{name}.y count by kind')
        np.testing.assert_array_equal(expected['nxy'], kind == 2, err_msg=f'{name}.xy count by kind')
        keys = np.stack([expected[k] for k in ('token', 'target', 'position_bin', 'nx')], axis=-1)
        keys = keys.reshape(blocks, KINDS, n, 4)
        np.testing.assert_array_equal(keys, np.repeat(keys[:, :1], KINDS, axis=1), err_msg=f'{name}.matched keys')
        targets.append(keys[:, 0, :, 1].ravel())
    assert np.unique(np.concatenate(targets)).size == blocks * len(SPLITS) * n, 'target reused between triples'


def distance_audit(splits, blocks, n):
    result = {}
    for name in SPLITS:
        data = splits[name]
        pos = data['pos'].reshape(blocks, KINDS, n)
        previous = data['previous_y'].reshape(pos.shape)
        distance_b, distance_c = (pos - previous).transpose(1, 0, 2)[1:]
        delta = distance_b - distance_c
        result[name] = dict(n_per_block=n, mean_B=distance_b.mean(1).tolist(), mean_C=distance_c.mean(1).tolist(),
                            mean_B_minus_C=delta.mean(1).tolist(), mean_abs_B_minus_C=np.abs(delta).mean(1).tolist(),
                            max_abs_B_minus_C=np.abs(delta).max(1).tolist(),
                            mean_position_range=np.ptp(pos, axis=1).mean(1).tolist())
    return result


def load_splits(root):
    result = {}
    for name in SPLITS:
        with np.load(root / (name + '.npz'), allow_pickle=False) as archive:
            result[name] = {key: archive[key] for key in archive.files}
    return result


def sealed(root, kind, required, u):
    path = root / 'manifest.json'
    sha = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == kind and set(required) <= manifest['files'].keys()
    u.check_files(root, manifest['files'])
    assert u.sha(path) == sha
    return manifest, sha


def t2_exclusion(root, inputs, arrays, eligible, dedup, u):
    manifest, sha = sealed(root, 'v5_lexical_pairs',
                           ('config.json', 'token_blocks.npy', *(s + '.npz' for s in SPLITS)), u)
    cfg = u.read(root / 'config.json')
    assert cfg == manifest['config'] and tuple(cfg['line_range']) == (START, STOP)
    assert manifest['input'] == inputs and manifest['deduplication'] == dedup
    rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], 0]))
    assignment = token_blocks(cfg['blocks'], rng)
    np.testing.assert_array_equal(np.load(root / 'token_blocks.npy', allow_pickle=False), assignment)
    pairs = load_splits(root)
    verify_pairs(pairs, *arrays, eligible, assignment, cfg['blocks'], cfg['n'], cfg['bin'])
    excluded = np.sort(np.concatenate([pairs[name]['line'] for name in SPLITS]))
    assert u.sha(root / 'manifest.json') == sha
    return excluded, dict(tag=root.name, manifest_sha256=sha, lines=len(excluded))


def check_tag(name):
    assert Path(name).name == name and name not in ('', '.', '..')


def verify(root, dclm):
    """Recheck the sealed triples against the original corpus and T2 exclusion."""
    import universal as u

    root, dclm = Path(root), Path(dclm)
    required = ('config.json', 'token_blocks.npy', 'excluded_lines.npy', 'distance.json',
                'sampling.json', 'deduplication.json', *(s + '.npz' for s in SPLITS))
    manifest, sha = sealed(root, 'v5_lexical_triples', required, u)
    for name, source_sha in manifest['sources'].items():
        assert manifest['files']['src/' + name] == source_sha
    cfg = u.read(root / 'config.json')
    assert cfg == manifest['config'] and tuple(cfg['line_range']) == (START, STOP)
    blocks, n, width = cfg['blocks'], cfg['n'], cfg['bin']
    assert 1 <= blocks <= VOCAB and n > 0 and width in BINS
    assert manifest['split_rows'] == blocks * KINDS * n
    check_tag(cfg['exclude'])
    inputs = _input_identity(dclm, u)
    assert inputs == manifest['input']
    arrays = _load_inputs(dclm)
    eligible, dedup = deduplicated_lines(*arrays[:2])
    assert dedup == manifest['deduplication'] == u.read(root / 'deduplication.json')
    excluded, exclusion = t2_exclusion(root.parent / cfg['exclude'], inputs, arrays, eligible, dedup, u)
    assert exclusion == manifest['exclusion']
    np.testing.assert_array_equal(np.load(root / 'excluded_lines.npy', allow_pickle=False), excluded)
    assignment = token_blocks(blocks, np.random.default_rng(cfg['seed']))
    np.testing.assert_array_equal(np.load(root / 'token_blocks.npy', allow_pickle=False), assignment)
    splits = load_splits(root)
    verify_samples(splits, *arrays, eligible, excluded, assignment, blocks, n, width)
    assert distance_audit(splits, blocks, n) == u.read(root / 'distance.json')
    assert u.sha(root / 'manifest.json') == sha
    return splits


def run(tag, blocks, n, seed, width, exclude):
    import universal as u
    import lex_pairs

    for name in (tag, exclude):
        check_tag(name)
    assert tag != exclude and 1 <= blocks <= VOCAB and n > 0 and width in BINS
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(blocks=blocks, n=n, seed=seed, bin=width, exclude=exclude, line_range=[START, STOP],
               command=[sys.executable, *sys.argv], numpy=np.__version__, python=sys.version)
    u.save(out / 'config.json', cfg)
    src = out / 'src'
    src.mkdir()
    sources = {}
    for name in (__file__, lex_pairs.__file__, u.__file__):
        path = Path(name).resolve()
        sources[path.name] = u.sha(path)
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == sources[path.name]
    asset = u.registry_id('inputs/dclm')
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', '--asset', asset,
                    '--output', str((out / 'access.json').resolve())], cwd=u.REPO, check=True)
    dclm = u.ROOT / 'inputs/dclm'
    inputs = _input_identity(dclm, u)
    arrays = _load_inputs(dclm)
    eligible, dedup = deduplicated_lines(*arrays[:2])
    u.save(out / 'deduplication.json', dedup)
    excluded, exclusion = t2_exclusion(out.parent / exclude, inputs, arrays, eligible, dedup, u)
    np.save(out / 'excluded_lines.npy', excluded)
    pool = eligible[~np.isin(eligible, excluded)]
    assert len(eligible) - len(pool) == len(excluded)
    rng = np.random.default_rng(seed)
    assignment = token_blocks(blocks, rng)
    np.save(out / 'token_blocks.npy', assignment)
    train, _, groups, _ = arrays
    records = candidate_records(train, pool, groups, width)
    cells = candidate_cells(records, assignment)
    support = dict(candidate_records=len(records), eligible_after_T2=len(pool))
    try:
        selected, audit = sample_triples(records, cells, blocks, n, len(train), rng)
    except SupportError as error:
        u.save(out / 'sampling.json', dict(error.audit, **support))
        raise
    u.save(out / 'sampling.json', dict(audit, **support))
    splits = make_splits(selected, *arrays, width)
    verify_samples(splits, *arrays, eligible, excluded, assignment, blocks, n, width)
    for name, data in splits.items():
        np.savez_compressed(out / (name + '.npz'), **data)
    u.save(out / 'distance.json', distance_audit(splits, blocks, n))
    assert u.sha(dclm / 'manifest.json') == inputs['manifest_sha256']
    assert u.sha(out.parent / exclude / 'manifest.json') == exclusion['manifest_sha256']
    u.seal(out, dict(kind='v5_lexical_triples', config=cfg, input=inputs, sources=sources,
                     deduplication=dedup, exclusion=exclusion, split_rows=blocks * KINDS * n,
                     row_order='block, kind (A=0, B=1, C=2), sample',
                     prefix='nx strictly before pos; ny through pos; nxy counts transitions ending through pos',
                     distance='pos minus previous_y; reported B minus C within each matched triple',
                     allocation='Blocks ordered by distinct target support. Within a block, prioritize target scarcity then initial minimum position range. Draw the minimum-range surviving triple and shuffle completed triples across splits.'))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('--n', type=int, default=24)
    cli.add_argument('--blocks', type=int, default=12)
    cli.add_argument('--seed', type=int, default=121703)
    cli.add_argument('--bin', type=int, choices=BINS, default=60)
    cli.add_argument('--exclude', required=True)
    args = cli.parse_args()
    run(args.tag, args.blocks, args.n, args.seed, args.bin, args.exclude)
