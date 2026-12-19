"""Sample document-disjoint lexical first/repeat sextuples without a model."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

VOCAB = 8192
START, STOP = 65536, 155536
FIRST, END = 16, 256
SPLITS = ('fit', 'source', 'target')
INPUTS = ('train.npy', 'train_index.npy', 'groups.npy', 'counts.npy')
BINS = (60, 120, 240)


class SupportError(ValueError):
    def __init__(self, audit):
        self.audit = audit
        super().__init__(f"Insufficient disjoint sextuples. Shortfall by block: {audit['shortfall']}")


def eligible_lines(train, index, source, *, start=START, stop=STOP):
    import sae_collect

    runtime = Path(sae_collect.__file__)
    assert sha256(runtime.read_bytes()).digest() == sha256(source.read_bytes()).digest(), (
        f'Runtime collector {runtime} differs from {source}'
    )
    kept, audit = sae_collect.disjoint_documents(
        train[:start], index[:start], {'pool': (train[start:stop], index[start:stop])}
    )
    return kept['pool'] + start, audit['pool']


def token_blocks(blocks, rng):
    order = rng.permutation(VOCAB)
    assignment = np.empty(VOCAB, dtype=np.int64)
    assignment[order] = np.arange(VOCAB) % blocks
    return assignment


def _position_seen(words, pos, target):
    return ((words == target[:, None]) & (np.arange(words.shape[1]) <= pos[:, None])).any(1)


def candidate_records(train, lines, groups, width, *, batch=1024):
    """Sort compact (word pair, bucket, repeat, line, position) records."""
    chunks = []
    for begin in range(0, len(lines), batch):
        ids = lines[begin:begin + batch]
        words = train[ids]
        row = np.arange(len(words))
        seen = np.zeros((len(words), VOCAB), dtype=bool)
        seen[row[:, None], words[:, :FIRST]] = True
        pieces = []
        for pos in range(FIRST, END):
            current, target = words[:, pos], words[:, pos + 1]
            seen[row, current] = True
            use = (groups[current] <= 1) & (groups[current] >= 0) & (groups[target] >= 2) & (current != target)
            if not use.any():
                continue
            x, y = current[use].astype(np.uint64), target[use].astype(np.uint64)
            cell = (x * VOCAB + y) * 4 + (pos - FIRST) // width
            key = 2 * cell + seen[row[use], target[use]]
            line_pos = (ids[use].astype(np.uint64) << 8) | pos
            pieces.append((key << 32) | line_pos)
        if pieces:
            chunks.append(np.concatenate(pieces))
    records = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint64)
    records.sort()
    # Keep the earliest occurrence of each condition in each document.
    return records[np.r_[True, (records[1:] >> 8) != (records[:-1] >> 8)]] if len(records) else records


def candidate_cells(records, assignment):
    keys, offsets, counts = np.unique(records >> 32, return_index=True, return_counts=True)
    first = np.flatnonzero((keys[:-1] % 2 == 0) & (keys[1:] == keys[:-1] + 1)
                           & (counts[:-1] >= 3) & (counts[1:] >= 3))
    cell = (keys[first] >> 1).astype(np.int64)
    x, y = cell // (4 * VOCAB), (cell // 4) % VOCAB
    return dict(first=first, offsets=offsets, counts=counts, x=x, y=y, block=assignment[x])


def _choose_documents(first, repeat, used, rng):
    first = first[~used[first >> 8]]
    repeat = repeat[~used[repeat >> 8]]
    if len(first) < 3 or len(repeat) < 3:
        return None
    # First-only documents preserve as many repeat candidates as possible.
    overlap = np.isin(first >> 8, repeat >> 8, assume_unique=True)
    order = rng.permutation(len(first))
    order = order[np.argsort(overlap[order], kind='stable')]
    first = first[order[:3]]
    repeat = repeat[~np.isin(repeat >> 8, first >> 8, assume_unique=True)]
    if len(repeat) < 3:
        return None
    repeat = rng.choice(repeat, 3, replace=False)
    # Monotone matching minimizes the sum of absolute position gaps for the chosen documents.
    first = first[np.argsort(first & 255, kind='stable')]
    repeat = repeat[np.argsort(repeat & 255, kind='stable')]
    return np.stack((first, repeat), axis=1)[rng.permutation(len(SPLITS))]


def sample_sextuples(records, cells, blocks, n, lines_count, rng):
    """Allocate scarce blocks first and reserve targets available to fewer other blocks."""
    xblock, y = cells['block'], cells['y']
    offsets, counts = cells['offsets'], cells['counts']
    support = np.zeros((blocks, VOCAB), dtype=bool)
    support[xblock, y] = True
    initial_targets = support.sum(1)
    candidate_count = np.bincount(xblock, minlength=blocks)
    selected = np.empty((blocks, n, len(SPLITS), 2), dtype=np.int64)
    filled = np.zeros(blocks, dtype=np.int64)
    attempted = np.zeros(blocks, dtype=np.int64)
    used_lines = np.zeros(lines_count, dtype=bool)
    used_y = np.zeros(VOCAB, dtype=bool)
    remaining = np.ones(blocks, dtype=bool)
    while remaining.any():
        available = support[:, ~used_y].sum(1)
        pending = np.flatnonzero(remaining)
        block = pending[np.argmin(available[pending])]
        candidates = np.flatnonzero((xblock == block) & ~used_y[y])
        candidates = rng.permutation(candidates)
        versatility = support[remaining].sum(0)[y[candidates]]
        # Among equally scarce targets try cells with stronger support first.
        first = cells['first'][candidates]
        order = np.lexsort((-np.minimum(counts[first], counts[first + 1]), versatility))
        for ci in candidates[order]:
            target = y[ci]
            if used_y[target]:
                continue
            attempted[block] += 1
            at = cells['first'][ci]
            options = [(records[offsets[k]:offsets[k] + counts[k]] & np.uint64(0xffffffff)).astype(np.int64)
                       for k in (at, at + 1)]
            picks = _choose_documents(*options, used_lines, rng)
            if picks is None:
                continue
            selected[block, filled[block]] = picks
            filled[block] += 1
            used_lines[picks >> 8] = True
            used_y[target] = True
            if filled[block] == n:
                break
        remaining[block] = False
    audit = dict(candidate_cells=candidate_count.tolist(), candidate_targets=initial_targets.tolist(),
                 attempted_cells=attempted.tolist(), selected=filled.tolist(), shortfall=(n - filled).tolist(),
                 requested_per_block=n, allocation='Greedy by remaining target support, then target scarcity and cell support')
    if (filled != n).any():
        raise SupportError(audit)
    return selected, audit


def make_splits(selected, train, index, groups, counts, width):
    blocks, n = selected.shape[:2]
    block = np.repeat(np.arange(blocks), 2 * n)
    repeated = np.tile(np.repeat(np.arange(2, dtype=bool), n), blocks)
    sample = np.tile(np.arange(n), 2 * blocks)
    result = {}
    for number, split in enumerate(SPLITS):
        packed = selected[:, :, number, :].transpose(0, 2, 1).reshape(-1)
        line, pos = packed >> 8, packed & 255
        x, y = train[line, pos], train[line, pos + 1]
        result[split] = dict(line=line, index=index[line], block=block, repeated=repeated,
                             sample=sample, pos=pos, token=x, target=y,
                             token_count=counts[x], target_count=counts[y], token_bucket=groups[x],
                             target_bucket=groups[y], position_bin=(pos - FIRST) // width)
    return result


def verify_samples(splits, train, index, groups, counts, eligible, assignment, blocks, n, width):
    """Recompute identities, labels, balance and pairing from the original words."""
    lines = np.concatenate([splits[key]['line'] for key in SPLITS])
    assert np.unique(lines).size == len(lines) == 6 * blocks * n, 'document reused'
    assert np.isin(lines, eligible).all(), 'document outside the deduplicated pool'
    shape = (blocks, 2, n)
    paired = None
    for name in SPLITS:
        split = splits[name]
        line, pos = split['line'], split['pos']
        assert ((FIRST <= pos) & (pos < END)).all()
        x, y = train[line, pos], train[line, pos + 1]
        repeated = _position_seen(train[line], pos, y)
        expected = dict(index=index[line], block=np.repeat(np.arange(blocks), 2 * n),
                        repeated=np.tile(np.repeat(np.arange(2, dtype=bool), n), blocks),
                        sample=np.tile(np.arange(n), 2 * blocks), token=x, target=y,
                        token_count=counts[x], target_count=counts[y], token_bucket=groups[x],
                        target_bucket=groups[y], position_bin=(pos - FIRST) // width)
        for key, value in expected.items():
            np.testing.assert_array_equal(split[key], value, err_msg=f'{name}.{key}')
        np.testing.assert_array_equal(split['repeated'], repeated, err_msg=f'{name}.prefix membership')
        np.testing.assert_array_equal(split['block'], assignment[x], err_msg=f'{name}.fixed token block')
        assert np.isin(groups[x], (0, 1)).all() and (groups[y] >= 2).all()
        assert (x != y).all()
        triples = np.stack((x, y, expected['position_bin']), axis=-1).reshape(*shape, 3)
        np.testing.assert_array_equal(triples[:, 0], triples[:, 1], err_msg=f'{name}.paired fields')
        if paired is None:
            paired = triples[:, 0]
        else:
            np.testing.assert_array_equal(triples[:, 0], paired, err_msg=f'{name}.cross-fold pairing')
    assert np.unique(paired[..., 1]).size == blocks * n, 'target reused between sextuples'
    assert not np.intersect1d(paired[..., 0], paired[..., 1]).size
    first = np.stack([splits[name]['pos'].reshape(shape)[:, 0] for name in SPLITS], axis=-1)
    repeat = np.stack([splits[name]['pos'].reshape(shape)[:, 1] for name in SPLITS], axis=-1)
    assert not (((first[..., :, None] - first[..., None, :]) *
                 (repeat[..., :, None] - repeat[..., None, :])) < 0).any(), 'nonmonotone position pairing'


def _input_identity(dclm, u):
    path = dclm / 'manifest.json'
    manifest_sha = u.sha(path)
    manifest = u.read(path)
    assert manifest['id'] == u.registry_id('inputs/dclm')
    hashes = {name: manifest['files'][name] for name in INPUTS}
    u.check_files(dclm, hashes)
    assert u.sha(path) == manifest_sha
    return dict(id=manifest['id'], manifest_sha256=manifest_sha, files=hashes)


def _load_inputs(dclm):
    train, index, groups, counts = (np.load(dclm / name, mmap_mode='r', allow_pickle=False) for name in INPUTS)
    assert train[:STOP].shape == (STOP, 257) and train.dtype == np.uint16
    assert len(index) == len(train) and groups.shape == counts.shape == (VOCAB,)
    return train, index, groups, counts


def verify(root, dclm):
    """Verify a sealed output against DCLM and return the three checked split dicts."""
    import universal as u

    root, dclm = Path(root), Path(dclm)
    manifest = u.read(root / 'manifest.json')
    assert manifest['kind'] == 'v5_lexical_pairs'
    u.check_files(root, manifest['files'])
    cfg = u.read(root / 'config.json')
    assert cfg == manifest['config'] and tuple(cfg['line_range']) == (START, STOP)
    assert _input_identity(dclm, u) == manifest['input']
    arrays = _load_inputs(dclm)
    eligible, audit = eligible_lines(*arrays[:2], root / 'src/sae_collect.py')
    assert audit == manifest['deduplication']
    block_rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], 0]))
    assignment = token_blocks(cfg['blocks'], block_rng)
    np.testing.assert_array_equal(np.load(root / 'token_blocks.npy', allow_pickle=False), assignment)
    splits = {}
    for name in SPLITS:
        with np.load(root / (name + '.npz'), allow_pickle=False) as archive:
            splits[name] = {key: archive[key] for key in archive.files}
    verify_samples(splits, *arrays, eligible, assignment, cfg['blocks'], cfg['n'], cfg['bin'])
    return splits


def run(tag, blocks, n, seed, width):
    import universal as u

    assert Path(tag).name == tag and tag not in ('', '.', '..')
    assert 1 <= blocks <= VOCAB and n > 0 and width in BINS
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(blocks=blocks, n=n, seed=seed, bin=width, line_range=[START, STOP],
               command=[sys.executable, *sys.argv], numpy=np.__version__, python=sys.version)
    u.save(out / 'config.json', cfg)
    src = out / 'src'
    src.mkdir()
    sources = {}
    for source in (Path(__file__).resolve(), Path(__file__).with_name('sae_collect.py').resolve(), Path(u.__file__).resolve()):
        sources[source.name] = u.sha(source)
        shutil.copyfile(source, src / source.name)
        assert u.sha(src / source.name) == sources[source.name]
    asset = u.registry_id('inputs/dclm')
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', '--asset', asset,
                    '--output', str((out / 'access.json').resolve())], cwd=u.REPO, check=True)
    dclm = u.ROOT / 'inputs/dclm'
    identity = _input_identity(dclm, u)
    u.save(out / 'inputs.json', identity)
    arrays = _load_inputs(dclm)
    train, index, groups, counts = arrays
    lines, dedup = eligible_lines(train, index, src / 'sae_collect.py')
    u.save(out / 'deduplication.json', dedup)
    block_rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    sample_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    assignment = token_blocks(blocks, block_rng)
    np.save(out / 'token_blocks.npy', assignment)
    records = candidate_records(train, lines, groups, width)
    cells = candidate_cells(records, assignment)
    try:
        chosen, audit = sample_sextuples(records, cells, blocks, n, len(train), sample_rng)
    except SupportError as error:
        u.save(out / 'sampling.json', dict(error.audit, unique_document_condition_records=len(records)))
        raise
    u.save(out / 'sampling.json', dict(audit, unique_document_condition_records=len(records)))
    splits = make_splits(chosen, *arrays, width)
    verify_samples(splits, *arrays, lines, assignment, blocks, n, width)
    for name, split in splits.items():
        np.savez_compressed(out / (name + '.npz'), **split)
    assert u.sha(dclm / 'manifest.json') == identity['manifest_sha256']
    u.seal(out, dict(kind='v5_lexical_pairs', config=cfg, input=identity, sources=sources,
                    deduplication=dedup, sampling=audit, split_rows=2 * blocks * n,
                    row_order='2*block+repeated, then sample',
                    prefix='words through pos inclusive, excluding the target position',
                    positions='Sorted matching within each sextuple, with pairs assigned randomly to fit/source/target'))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('--blocks', type=int, default=12)
    cli.add_argument('--n', type=int, default=96)
    cli.add_argument('--seed', type=int, default=121702)
    cli.add_argument('--bin', type=int, choices=BINS, default=60)
    args = cli.parse_args()
    run(args.tag, args.blocks, args.n, args.seed, args.bin)
