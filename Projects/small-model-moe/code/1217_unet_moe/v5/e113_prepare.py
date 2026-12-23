"""Build and seal E113 natural cue pairs and preregistered B controls."""
import argparse
from itertools import combinations
from pathlib import Path
import shutil
import sys

import numpy as np

import e113_pairs as pairs
import universal as u
import util


FILES = ('train.npy', 'train_index.npy', 'groups.npy', 'tokenizer.json')
INDEX_DTYPE = np.dtype([('shard', '<i4'), ('line', '<i4'), ('text', 'V32'), ('tokens', 'V32')])
PARENT_ROWS = 65536
WIDTH, DISTANCES, LIMIT, MATCH_RADIUS = 96, (8, 64), 256, 12


def open_corpus(root, total):
    manifest = root / 'manifest.json'
    digest = u.sha(manifest)
    recorded = u.read(manifest)['files']
    files = {name: recorded[name] for name in FILES}
    u.check_files(root, files)
    assert u.sha(manifest) == digest
    rows, index, groups = (np.load(root / name, mmap_mode='r', allow_pickle=False) for name in FILES[:3])
    assert rows.shape == (total, 257) and rows.dtype == np.uint16
    assert index.shape == (total,) and index.dtype == INDEX_DTYPE
    assert groups.shape == (8192,)
    return rows, index, groups, u.read(root / 'tokenizer.json'), dict(
        path=str(root.resolve()), manifest_sha256=digest, files=files)


def split_isolation(indices):
    """Compare physical coordinates and the two independent hashes across splits."""
    unique = {}
    for name, index in indices.items():
        physical = (index['shard'].astype(np.uint64) << 32) | index['line'].astype(np.uint32)
        unique[name] = dict(physical=np.unique(physical), text=np.unique(index['text']),
                            tokens=np.unique(index['tokens']))
    audit = {}
    for left, right in combinations(unique, 2):
        overlap = {key: int(np.intersect1d(values, unique[right][key], assume_unique=True).size)
                   for key, values in unique[left].items()}
        audit[f'{left}_vs_{right}'] = overlap
    assert not any(count for overlap in audit.values() for count in overlap.values()), audit
    return audit


def audit_positions(panel, rows, lexicon, *, spans=pairs.SPANS, width=WIDTH, distances=DISTANCES):
    y, cues = panel['y'], panel['cues']
    source, target, cue = (panel[key] for key in ('source_row', 'target_pos', 'cue_pos'))
    start = target - width
    np.testing.assert_array_equal(panel['prefix_start'], start)
    np.testing.assert_array_equal(panel['cue_offset'], cue - start)
    np.testing.assert_array_equal(panel['cue_distance'], target - cue)
    np.testing.assert_array_equal(rows[source, target], np.broadcast_to(y[:, None, None], target.shape))
    np.testing.assert_array_equal(rows[source, cue], np.broadcast_to(cues[:, None, :], cue.shape))
    assert ((distances[0] <= target - cue) & (target - cue <= distances[1])).all()
    for split, (lo, hi) in enumerate(spans[:2]):
        assert ((lo <= source[:, split]) & (source[:, split] < hi)).all()
    partial = np.empty(source.shape, dtype=np.int32)
    for group, split, context in np.ndindex(source.shape):
        key = group, split, context
        row = rows[source[key]]
        document = lexicon.document(row)
        whole = document[2]
        assert whole[target[key]] == y[group] and whole[cue[key]] == cues[group, context]
        other = cues[group, 1 - context]
        prefix = row[start[key]:target[key]]
        assert other not in prefix and other not in pairs._prefix_words(document, target[key], width)
        assert pairs._prefix_words(document, target[key], width)[cues[group, context]] == 1
        partial[key] = sum(token == cues[group, context] and whole.get(pos) != token
                           for pos, token in enumerate(prefix, int(start[key])))
    np.testing.assert_array_equal(panel['prefixes'], rows[source[..., None], start[..., None] + np.arange(width)])
    return partial


def matched_controls(panel, rows, lexicon, *, distances=DISTANCES):
    """Swap B distractors in the cue bucket, matched to each side's cue position."""
    base = panel['prefixes'][:, 1]
    swapped = base.copy()
    count = len(base)
    valid = np.zeros(count, dtype=bool)
    offsets = np.full((count, 2), -1, dtype=np.int64)
    word_ids = np.full((count, 2), -1, dtype=np.int64)
    delta = np.zeros((count, 2), dtype=np.int64)
    near, far = distances
    for i, (answer, cues) in enumerate(zip(panel['y'], panel['cues'], strict=True)):
        excluded = {answer, *cues}
        bucket = lexicon.groups[cues[0]]
        assert lexicon.groups[cues[1]] == bucket
        choices = []
        for row_id, target, cue in zip(panel['source_row'][i, 1], panel['target_pos'][i, 1],
                                       panel['cue_pos'][i, 1], strict=True):
            _, _, whole = lexicon.document(rows[row_id])
            choices.append([(pos, token, int(cue - pos)) for pos, token in whole.items()
                            if near <= target - pos <= far and abs(pos - cue) <= MATCH_RADIUS
                            and token not in excluded and lexicon.groups[token] == bucket])
        matches = ((max(abs(d0), abs(d1)), abs(d0) + abs(d1), p0, p1, w0, w1, d0, d1)
                   for p0, w0, d0 in choices[0] for p1, w1, d1 in choices[1] if w0 != w1)
        best = min(matches, default=None)
        if best is None:
            continue
        _, _, p0, p1, w0, w1, d0, d1 = best
        offsets[i] = np.asarray((p0, p1)) - panel['prefix_start'][i, 1]
        word_ids[i] = w0, w1
        delta[i] = d0, d1
        swapped[i, np.arange(2), offsets[i]] = w1, w0
        valid[i] = True
    return dict(b_matched_swap=swapped, b_matched_valid=valid, b_matched_offset=offsets,
                b_matched_distance_delta=delta, b_matched_word_ids=word_ids)


def control_counts(panel):
    base = panel['prefixes'][:, 1]
    denominator = len(base)
    target = panel['b_target_swap'] != base
    np.testing.assert_array_equal(target.sum(axis=-1), np.ones((denominator, 2), dtype=int))
    ii, jj = np.arange(denominator)[:, None], np.arange(2)
    offsets = panel['cue_offset'][:, 1]
    assert target[ii, jj, offsets].all()
    np.testing.assert_array_equal(panel['b_target_swap'][ii, jj, offsets], panel['cues'][:, ::-1])
    counts = dict(target=dict(groups=denominator, valid_groups=denominator, changed_positions=int(target.sum())))
    for name in ('unrelated', 'matched'):
        valid = panel[f'b_{name}_valid']
        offsets = panel[f'b_{name}_offset']
        changed = panel[f'b_{name}_swap'] != base
        np.testing.assert_array_equal(changed.sum(axis=-1), np.repeat(valid[:, None], 2, axis=1))
        assert (offsets[~valid] == -1).all()
        rows = np.flatnonzero(valid)[:, None]
        assert changed[rows, jj, offsets[valid]].all()
        counts[name] = dict(groups=denominator, valid_groups=int(valid.sum()), changed_positions=int(changed.sum()))
    return counts


def examples(panel, rows, lexicon):
    def decode(tokens):
        return b''.join(lexicon.pieces[token] for token in tokens).decode('utf-8', errors='replace').strip()

    result = []
    for i in range(min(6, len(panel['y']))):
        sites = []
        for split, context in np.ndindex(2, 2):
            key = i, split, context
            row_id, cue, target = (int(panel[name][key]) for name in ('source_row', 'cue_pos', 'target_pos'))
            row = rows[row_id]
            sites.append(dict(split=('A', 'B')[split], context=context, source_row=row_id,
                              cue_excerpt=decode(row[cue - 4:cue + 4]),
                              answer_excerpt=decode(row[target - 12:target + 1])))
        result.append(dict(index=i, y=decode([panel['y'][i]]), cues=[decode([token]) for token in panel['cues'][i]],
                           sites=sites))
    return result


def schema(panel):
    source_fields = ('source_row', 'target_pos', 'cue_pos', 'prefix_start', 'cue_offset', 'cue_distance',
                     'partial_cue_id_count')
    axes = {key: ['group', 'split', 'context'] for key in source_fields}
    axes.update({key: ['group', 'context'] for key in ('cues', 'cue_group', 'parent_pair_docs',
                'continuation_pair_docs', 'parent_cue_docs', 'continuation_cue_docs', 'b_unrelated_offset',
                'b_matched_offset', 'b_matched_distance_delta', 'b_matched_word_ids')})
    axes.update({key: ['group', 'context', 'position'] for key in ('b_target_swap', 'b_unrelated_swap', 'b_matched_swap')})
    axes.update(prefixes=['group', 'split', 'context', 'position'], arm_context=['group', 'arm'])
    return {key: dict(shape=list(value.shape), dtype=str(value.dtype), axes=axes.get(key, ['group']))
            for key, value in panel.items()}


def open_prepared(out):
    """Verify the seal and reopen its two array tables without pickle."""
    out = Path(out)
    manifest_path = out / 'manifest.json'
    digest = u.sha(manifest_path)
    manifest = u.read(manifest_path)
    assert manifest['kind'] == 'v5_e113_prepare'
    u.check_files(out, manifest['files'])
    assert u.sha(manifest_path) == digest
    summary = u.read(out / 'summary.json')
    assert summary == manifest['summary']
    arrays = {}
    for name in ('pairs', 'evidence'):
        filename = f'{name}.npz'
        assert summary['artifacts'][name] == dict(file=filename, sha256=manifest['files'][filename])
        with np.load(out / filename, allow_pickle=False) as raw:
            arrays[name] = {key: raw[key] for key in raw.files}
        assert schema(arrays[name]) == summary['schema'][name]
    return arrays['pairs'], arrays['evidence'], summary


def write_outputs(out, panel, evidence, summary):
    out.mkdir(exist_ok=False)
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    pair_script = Path(pairs.__file__).resolve()
    paths = (script, script.with_name('test_e113_prepare.py'), pair_script,
             pair_script.with_name('test_e113_pairs.py'), Path(u.__file__).resolve(), Path(util.__file__).resolve())
    code = {}
    for path in paths:
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, src / path.name)
    artifacts = {}
    for name, values in (('pairs', panel), ('evidence', evidence)):
        filename = f'{name}.npz'
        np.savez_compressed(out / filename, **values)
        artifacts[name] = dict(file=filename, sha256=u.sha(out / filename))
    summary = dict(summary, artifacts=artifacts, code=code, schema=dict(pairs=schema(panel), evidence=schema(evidence)))
    u.save(out / 'summary.json', summary)
    for binding in summary['sources'].values():
        root = Path(binding['path'])
        u.check_files(root, binding['files'])
        assert u.sha(root / 'manifest.json') == binding['manifest_sha256']
    for path in paths:
        assert u.sha(path) == u.sha(src / path.name) == code[str(path)]
    u.seal(out, dict(kind='v5_e113_prepare', summary=summary))
    open_prepared(out)
    return out


def run(tag):
    import scipy

    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    data = u.ROOT / 'inputs'
    parent, parent_index, parent_groups, parent_tokenizer, parent_source = open_corpus(data / 'dclm', 205666)
    rows, index, groups, tokenizer, source = open_corpus(data / 'dclm_e2e', 648034)
    parent, parent_index = parent[:PARENT_ROWS], parent_index[:PARENT_ROWS]
    np.testing.assert_array_equal(parent, rows[:PARENT_ROWS])
    np.testing.assert_array_equal(parent_index, index[:PARENT_ROWS])
    assert parent_groups.dtype == groups.dtype
    np.testing.assert_array_equal(parent_groups, groups)
    assert parent_tokenizer == tokenizer
    spans = dict(parent=(0, PARENT_ROWS), **dict(zip(('A', 'B', 'C'), pairs.SPANS, strict=True)))
    indices = dict(parent=parent_index, **{name: index[slice(*spans[name])] for name in ('A', 'B', 'C')})
    isolation = split_isolation(indices)
    panel, evidence, audit = pairs.build(tokenizer, groups, parent, rows, index)
    selection = audit['selection']
    if selection['selected'] != LIMIT:
        print(audit, flush=True)
        raise RuntimeError(f"E113 matched {selection['selected']} of {LIMIT} required groups")
    lexicon = pairs.Lexicon(tokenizer, groups)
    panel['partial_cue_id_count'] = audit_positions(panel, rows, lexicon)
    panel.update(matched_controls(panel, rows, lexicon))
    controls = control_counts(panel)
    summary = dict(command=sys.orig_argv, versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__),
                   sources=dict(parent=parent_source, extended=source), spans=spans,
                   split_sources=dict(parent='parent', A='extended', B='extended', C='extended'),
                   parent_prefix_equal=True, isolation=isolation, audit=audit, controls=controls,
                   group_count=LIMIT, candidate_groups=len(evidence['y']), seeds=dict(selection=pairs.SELECT_SEED, arm=pairs.ARM_SEED),
                   axis_values=dict(split=['A', 'B'], context=['c0', 'c1'], arm=['X', 'Y']),
                   coordinates='Zero-based token offsets and absolute source rows. Span ends are exclusive.',
                   constraints=dict(prefix_width=WIDTH, cue_distance=DISTANCES, frequency_groups=[2, 3, 4],
                                    parent_pair_docs=[0, 3], continuation_pair_docs=0, cue_group_cap=2,
                                    target_positions=[96, 255], forbidden_shared_ngram=5,
                                    lexical_counts='Case-folded complete words, counted once per document.',
                                    matched='Different complete words in the cue bucket, excluding y and both cues. Minimize maximum absolute distance delta, then total delta, then absolute positions.',
                                    matched_radius=MATCH_RADIUS,
                                    matched_distance_delta='Replacement distance minus cue distance, per B context. Use b_matched_valid to select observations.',
                                    matched_invalid='Original B prefix, offset and word IDs -1, distance delta unused.'),
                   examples=examples(panel, rows, lexicon))
    return write_outputs(out, panel, evidence, summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    return run(parser.parse_args(argv).tag)


if __name__ == '__main__':
    main()
