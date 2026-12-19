"""Select T7 matched triples using corpus eligibility alone."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

import lex_pairs
import lex_triples as triples
from sae_predict import load_arrays


T3 = 't3triples'
KIND = 'v5_lexical_fresh_triples'
BLOCKS, WIDTH, SEED = 12, 60, 121819
QUOTAS = tuple(range(8, 0, -1))


def identity(root, u):
    path = root / 'manifest.json'
    return dict(path=str(path), sha256=u.sha(path))


def check_identity(record, u):
    assert u.sha(record['path']) == record['sha256']


def exclusions(t2_lines, old):
    lines = np.concatenate([t2_lines, *(old[name]['line'] for name in triples.SPLITS)])
    targets = np.concatenate([old[name]['target'] for name in triples.SPLITS])
    return lines, np.unique(targets)


def eligible_cells(cells, excluded_targets):
    keep = ~np.isin(cells['y'], excluded_targets)
    return dict(bounds=cells['bounds'], **{key: cells[key][keep] for key in ('first', 'x', 'y', 'block')})


def combined_target(selected, arrays, width):
    blocks, partitions, n, _ = selected.shape
    packed = selected.transpose(0, 3, 1, 2).reshape(-1)
    return triples.split_columns(*arrays, packed >> 8, packed & 255, blocks, partitions * n, width)


def original(pair_root, dclm, u):
    pair = identity(pair_root, u)
    old = triples.verify(pair_root, dclm)
    manifest = u.read(pair['path'])
    check_identity(pair, u)
    cfg = manifest['config']
    assert (cfg['blocks'], cfg['bin']) == (BLOCKS, WIDTH)
    t2_lines = np.load(pair_root / 'excluded_lines.npy', allow_pickle=False)
    assignment = np.load(pair_root / 'token_blocks.npy', allow_pickle=False)
    excluded, targets = exclusions(t2_lines, old)
    t2 = manifest['exclusion']
    inputs = dict(t3=pair, t2=dict(path=str(pair_root.parent / t2['tag'] / 'manifest.json'),
                                  sha256=t2['manifest_sha256']), dclm=manifest['input'])
    return old, manifest, inputs, excluded, targets, assignment


def selected_target(selected, arrays, eligible, excluded, targets, assignment, n):
    assert selected.shape == (BLOCKS, len(triples.SPLITS), n, triples.KINDS)
    parts = triples.make_splits(selected, *arrays, WIDTH)
    triples.verify_samples(parts, *arrays, eligible, excluded, assignment, BLOCKS, n, WIDTH)
    target = combined_target(selected, arrays, WIDTH)
    assert not np.isin(target['target'], targets).any(), 'T3 target word reused'
    return target


def verify(root, dclm):
    """Verify T7 row identities and return the new target and its checked T3 inputs."""
    import universal as u

    root, dclm = Path(root), Path(dclm)
    required = ('access.json', 'config.json', 'inputs.json', 'sampling.json', 'selected.npy', 'target.npz')
    manifest, sha = triples.sealed(root, KIND, required, u)
    for name, digest in manifest['sources'].items():
        assert manifest['files']['src/' + name] == digest
    cfg = u.read(root / 'config.json')
    assert cfg == manifest['config']
    assert (cfg['blocks'], cfg['bin'], cfg['seed'], cfg['t3']) == (BLOCKS, WIDTH, SEED, T3)
    assert cfg['line_range'] == [lex_pairs.START, lex_pairs.STOP]
    old, pair_manifest, inputs, excluded, targets, assignment = original(root.parent / T3, dclm, u)
    assert inputs == manifest['inputs'] == u.read(root / 'inputs.json')
    arrays = lex_pairs._load_inputs(dclm)
    eligible, dedup = triples.deduplicated_lines(*arrays[:2])
    sampling = u.read(root / 'sampling.json')
    assert dedup == sampling['deduplication'] == pair_manifest['deduplication']
    n = cfg['partition_n']
    assert n in QUOTAS and cfg['n'] == len(triples.SPLITS) * n
    attempts = sampling['attempts']
    assert [a['n'] for a in attempts] == list(range(QUOTAS[0], n - 1, -1))
    assert all(any(a['shortfall']) for a in attempts[:-1]) and not any(attempts[-1]['shortfall'])
    assert attempts[-1]['selected'] == [cfg['n']] * BLOCKS
    packed = np.load(root / 'selected.npy', allow_pickle=False)
    expected = selected_target(packed, arrays, eligible, excluded, targets, assignment, n)
    target = load_arrays(root / 'target.npz')
    assert target.keys() == expected.keys() and len(target['line']) == manifest['rows']
    for key, value in expected.items():
        np.testing.assert_array_equal(target[key], value, err_msg=key)
    check_identity(inputs['t3'], u)
    check_identity(inputs['t2'], u)
    assert u.sha(dclm / 'manifest.json') == inputs['dclm']['manifest_sha256']
    assert u.sha(root / 'manifest.json') == sha
    return target, cfg, old, pair_manifest, inputs, dict(path=str(root / 'manifest.json'), sha256=sha)


def snapshot(out, paths, u):
    src = out / 'src'
    src.mkdir()
    sources = {path.name: u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
    check_snapshot(out, paths, sources, u)
    return sources


def check_snapshot(out, paths, sources, u):
    for path in paths:
        assert u.sha(path) == u.sha(out / 'src' / path.name) == sources[path.name]


def check_assets(out, paths, u):
    flags = [arg for path in paths for arg in ('--asset', u.registry_id(path))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags,
                    '--output', str((out / 'access.json').resolve())], cwd=u.REPO, check=True)


def run(tag):
    import sae_predict
    import universal as u

    triples.check_tag(tag)
    root, dclm = u.ROOT / 'analysis', u.ROOT / 'inputs/dclm'
    out = root / tag
    out.mkdir(exist_ok=False)
    check_assets(out, ('inputs/dclm',), u)
    paths = [Path(name).resolve() for name in (__file__, triples.__file__, lex_pairs.__file__,
                                              sae_predict.__file__, u.__file__)]
    sources = snapshot(out, paths, u)
    _, pair_manifest, inputs, excluded, targets, assignment = original(root / T3, dclm, u)
    u.save(out / 'inputs.json', inputs)
    arrays = lex_pairs._load_inputs(dclm)
    train, index, groups, _ = arrays
    eligible, dedup = triples.deduplicated_lines(train, index)
    assert dedup == pair_manifest['deduplication']
    pool = eligible[~np.isin(eligible, excluded)]
    assert len(eligible) - len(pool) == len(excluded)
    records = triples.candidate_records(train, pool, groups, WIDTH)
    all_cells = triples.candidate_cells(records, assignment)
    cells = eligible_cells(all_cells, targets)
    attempts = []
    sampling = dict(deduplication=dedup, excluded_documents=len(excluded), eligible_documents=len(pool),
                    excluded_target_words=len(targets), candidate_records=len(records),
                    cells_before_target_exclusion=len(all_cells['y']), eligible_cells=len(cells['y']),
                    attempts=attempts)
    for n in QUOTAS:
        try:
            selected, audit = triples.sample_triples(records, cells, BLOCKS, n, len(train),
                                                     np.random.default_rng(SEED))
        except triples.SupportError as error:
            attempts.append(dict(n=n, **error.audit))
            u.save(out / f'quota_{n}.json', attempts[-1])
            if n == QUOTAS[-1]:
                u.save(out / 'sampling.json', sampling)
                raise
        else:
            attempts.append(dict(n=n, **audit))
            break
    u.save(out / 'sampling.json', sampling)
    target = selected_target(selected, arrays, eligible, excluded, targets, assignment, n)
    cfg = dict(t3=T3, blocks=BLOCKS, partition_n=n, n=len(triples.SPLITS) * n, seed=SEED, bin=WIDTH,
               line_range=[lex_pairs.START, lex_pairs.STOP], command=[sys.executable, *sys.argv], numpy=np.__version__)
    u.save(out / 'config.json', cfg)
    np.save(out / 'selected.npy', selected)
    np.savez_compressed(out / 'target.npz', **target)
    check_identity(inputs['t3'], u)
    check_identity(inputs['t2'], u)
    assert lex_pairs._input_identity(dclm, u) == inputs['dclm']
    check_snapshot(out, paths, sources, u)
    u.seal(out, dict(kind=KIND, config=cfg, inputs=inputs, sources=sources, rows=len(target['line']),
                     row_order='Block, kind, then sample. Sample concatenates all three sampler partitions in order.'))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    run(cli.parse_args().tag)
