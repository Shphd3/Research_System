"""Build and seal the E115 adjacent-word transfer panel."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np

import e113_pairs as shared_pairs
import e113_prepare as shared
import e115_pairs as pairs
import universal as u
import util


FILES = shared.FILES
WIDTH, LIMIT = pairs.WIDTH, 256
KIND = 'v5_e115_prepare'


def audit_sites(table, rows, index, lexicon, *, spans=pairs.SPANS, width=WIDTH):
    """Recover each prefix and verify both occurrences of each lexical cue."""
    source, target, cue = (table[key] for key in ('source_row', 'target_pos', 'cue_pos'))
    starts = target - width
    np.testing.assert_array_equal(table['prefix_start'], starts)
    np.testing.assert_array_equal(table['cue_offset'], cue - starts)
    np.testing.assert_array_equal(target - cue, np.broadcast_to(table['cue_bpe_width'][:, None, :], target.shape))
    np.testing.assert_array_equal(rows[source, target], np.broadcast_to(table['y'][:, None, None], target.shape))
    np.testing.assert_array_equal(lexicon.groups[table['y']], table['y_group'])
    assert np.unique(table['y']).size == len(table['y'])
    assert (table['cues'][:, 0] < table['cues'][:, 1]).all()
    assert (table['cue_bpe_width'][:, 0] == table['cue_bpe_width'][:, 1]).all()
    assert ((1 <= table['cue_bpe_width']) & (table['cue_bpe_width'] <= pairs.MAX_CUE_BPE)).all()
    for split, (lo, hi) in enumerate(spans[:2]):
        assert ((lo <= source[:, split]) & (source[:, split] < hi)).all()
    prefixes = rows[source[..., None], starts[..., None] + np.arange(width)]
    preceding = rows[source, cue - 1]
    assert (preceding[:, 0] != preceding[:, 1]).all()
    for i, (answer, cues) in enumerate(zip(table['y'], table['cues'], strict=True)):
        keys = []
        for split, context in np.ndindex(2, 2):
            cell = i, split, context
            row_id, y_pos, c_pos = (int(values[cell]) for values in (source, target, cue))
            hit = pairs.Hit(row_id, y_pos, c_pos)
            row = rows[row_id]
            word = bytes(cues[context])
            assert ((word, int(answer)), y_pos, c_pos) in pairs.occurrences(row, lexicon, width)
            assert bytes(cues[1 - context]) not in pairs._visible_words(rows, hit, lexicon, width)
            size = y_pos - c_pos
            np.testing.assert_array_equal(row[c_pos:y_pos], table['cue_bpe'][i, context, :size])
            assert (table['cue_bpe'][i, context, size:] == -1).all()
            assert row[y_pos - 1] == table['cue_last_bpe'][i, context]
            keys.extend(shared_pairs._document_keys(rows, index, row_id))
        assert len(keys) == len(set(keys))
    np.testing.assert_array_equal(table['cue_last_bpe_equal'], table['cue_last_bpe'][:, 0] == table['cue_last_bpe'][:, 1])
    return prefixes, preceding


def audit_cross(panel, prefixes, rows, index):
    np.testing.assert_array_equal(panel['prefixes'], prefixes)
    np.testing.assert_array_equal(panel['b_cross_offset'], panel['cue_offset'][:, 1])
    assert (panel['b_cross_offset'] + panel['cue_bpe_width'] == prefixes.shape[-1]).all()
    expected = prefixes[:, 1].copy()
    for i, size in enumerate(panel['cue_bpe_width'][:, 0]):
        expected[i, :, -size:] = prefixes[i, 1, ::-1, -size:]
    np.testing.assert_array_equal(panel['b_cross'], expected)
    assert (expected != prefixes[:, 1]).any(axis=-1).all()
    assert not (expected == panel['y'][:, None, None]).any()
    np.testing.assert_array_equal(panel['arm_context'], pairs.arm_contexts(len(prefixes)))
    counts = Counter(panel['cues'].ravel())
    assert all(count <= 2 for count in counts.values())
    keys = [key for row_id in panel['source_row'].flat
            for key in shared_pairs._document_keys(rows, index, int(row_id))]
    assert len(keys) == len(set(keys))


def audit_exposure(panel, evidence, parent_rows, continuation_rows, lexicon):
    """Recount just the exported lexical keys from source rows before sealing."""
    keys = {(bytes(cue), int(y)) for y, cues in zip(evidence['y'], evidence['cues'], strict=True) for cue in cues}
    evidence_rows = np.searchsorted(evidence['y'], panel['y'])
    for key, value in evidence.items():
        np.testing.assert_array_equal(panel[key], value[evidence_rows], err_msg=key)
    for scope, corpus in (('parent', parent_rows), ('continuation', continuation_rows)):
        counts = pairs.exposure(corpus, lexicon, keys)
        cues, y = evidence['cues'], evidence['y']
        for channel in ('adjacent', 'together'):
            expected = np.asarray([[counts[channel][bytes(c), int(answer)] for c in pair]
                                   for answer, pair in zip(y, cues, strict=True)], dtype=np.int32).reshape(-1, 2)
            np.testing.assert_array_equal(evidence[f'{scope}_{channel}_docs'], expected)
        cue_docs = np.asarray([[counts['documents'][bytes(c)] for c in pair] for pair in cues], dtype=np.int32).reshape(-1, 2)
        y_docs = np.asarray([counts['documents'][lexicon.pieces[answer][1:]] for answer in y], dtype=np.int32)
        np.testing.assert_array_equal(evidence[f'{scope}_cue_docs'], cue_docs)
        np.testing.assert_array_equal(evidence[f'{scope}_y_docs'], y_docs)
    adjacent = evidence['parent_adjacent_docs']
    assert ((0 <= adjacent) & (adjacent <= 3)).all() and (adjacent[:, 0] == adjacent[:, 1]).all()
    assert not evidence['continuation_adjacent_docs'].any()
    freq = evidence['parent_cue_docs'].astype(np.int64)
    assert (freq.max(axis=1) + 1 <= 3 * (freq.min(axis=1) + 1)).all()


def distributions(table):
    fields = ('y_group', 'cue_bpe_width', 'cue_last_bpe', 'pre_cue_token', 'parent_adjacent_docs',
              'continuation_adjacent_docs', 'parent_together_docs', 'continuation_together_docs',
              'parent_y_docs', 'continuation_y_docs', 'parent_cue_docs', 'continuation_cue_docs')
    result = {}
    for name in fields:
        values = table[name]
        keys, counts = np.unique(values, return_counts=True)
        result[name] = dict(denominator=int(values.size), counts=dict(zip(map(str, keys.tolist()), counts.tolist(), strict=True)))
    equal = table['cue_last_bpe_equal']
    result['same_last_bpe'] = dict(groups=len(equal), same=int(equal.sum()), fraction=float(equal.mean()) if len(equal) else None)
    return result


def examples(panel, rows, lexicon):
    result = []
    for i in range(min(6, len(panel['y']))):
        sites = []
        for split, context in np.ndindex(2, 2):
            row = int(panel['source_row'][i, split, context])
            pos = int(panel['target_pos'][i, split, context])
            text = b''.join(lexicon.pieces[token] for token in rows[row, pos - min(pos, 12):pos + 1])
            sites.append(dict(split=('A', 'B')[split], context=context, source_row=row,
                              excerpt=text.decode('utf-8', errors='replace').strip()))
        result.append(dict(y=lexicon.pieces[panel['y'][i]][1:].decode('ascii'),
                           cues=[bytes(cue).decode('ascii') for cue in panel['cues'][i]], sites=sites))
    return result


def schema(table):
    details = shared.schema(table)
    for name in ('cue_bpe_width', 'cue_last_bpe', 'parent_adjacent_docs', 'continuation_adjacent_docs',
                 'parent_together_docs', 'continuation_together_docs'):
        details[name]['axes'] = ['group', 'context']
    details['cue_bpe']['axes'] = ['group', 'context', 'cue_piece']
    details['pre_cue_token']['axes'] = ['group', 'split', 'context']
    if 'b_cross' in table:
        details['b_cross']['axes'] = ['group', 'context', 'position']
        details['b_cross_offset']['axes'] = ['group', 'context']
    return details


def open_prepared(root):
    """Verify the E115 seal and return (panel, evidence, summary)."""
    root = Path(root)
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == KIND
    u.check_files(root, manifest['files'])
    summary = u.read(root / 'summary.json')
    assert summary == manifest['summary']
    tables = []
    for name in ('pairs', 'evidence'):
        filename = f'{name}.npz'
        assert summary['artifacts'][name] == dict(file=filename, sha256=manifest['files'][filename])
        with np.load(root / filename, allow_pickle=False) as raw:
            table = {key: raw[key] for key in raw.files}
        assert schema(table) == summary['schema'][name]
        tables.append(table)
    assert u.sha(path) == digest
    return *tables, summary


def write_outputs(out, panel, evidence, summary):
    out.mkdir(exist_ok=False)
    src = out / 'src'
    src.mkdir()
    code = {}
    modules = (Path(__file__).resolve(), *(Path(module.__file__).resolve() for module in (pairs, shared, shared_pairs)))
    tests = tuple(path.with_name(f'test_{path.name}') for path in modules)
    for path in (*modules, *tests, Path(u.__file__).resolve(), Path(util.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, src / path.name)
    artifacts = {}
    for name, table in (('pairs', panel), ('evidence', evidence)):
        filename = f'{name}.npz'
        np.savez_compressed(out / filename, **table)
        artifacts[name] = dict(file=filename, sha256=u.sha(out / filename))
    summary = dict(summary, artifacts=artifacts, code=code, schema=dict(pairs=schema(panel), evidence=schema(evidence)))
    u.save(out / 'summary.json', summary)
    for binding in summary['sources'].values():
        root = Path(binding['path'])
        u.check_files(root, binding['files'])
        assert u.sha(root / 'manifest.json') == binding['manifest_sha256']
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(src / path.name) == digest
    u.seal(out, dict(kind=KIND, summary=summary))
    open_prepared(out)
    return out


def run(tag):
    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    inputs = u.ROOT / 'inputs'
    parent, parent_index, parent_groups, parent_tokenizer, parent_source = shared.open_corpus(inputs / 'dclm', 205666)
    rows, index, groups, tokenizer, extended_source = shared.open_corpus(inputs / 'dclm_e2e', 648034)
    n = shared.PARENT_ROWS
    parent, parent_index = parent[:n], parent_index[:n]
    np.testing.assert_array_equal(parent, rows[:n])
    np.testing.assert_array_equal(parent_index, index[:n])
    assert parent_groups.dtype == groups.dtype and parent_tokenizer == tokenizer
    np.testing.assert_array_equal(parent_groups, groups)
    spans = dict(parent=(0, n), **dict(zip(('A', 'B', 'C'), pairs.SPANS, strict=True)))
    isolation = shared.split_isolation(dict(parent=parent_index, **{
        name: index[slice(*spans[name])] for name in ('A', 'B', 'C')}))
    panel, evidence, audit = pairs.build(tokenizer, groups, parent, rows, index)
    selected = audit['selection']['selected']
    if selected != LIMIT:
        print(audit, flush=True)
        raise RuntimeError(f'E115 matched {selected} of {LIMIT} required groups')
    lexicon = pairs.Lexicon(tokenizer, groups)
    prefixes, panel['pre_cue_token'] = audit_sites(panel, rows, index, lexicon)
    _, evidence['pre_cue_token'] = audit_sites(evidence, rows, index, lexicon)
    audit_cross(panel, prefixes, rows, index)
    audit_exposure(panel, evidence, parent, rows[slice(*spans['C'])], lexicon)
    summary = dict(command=sys.orig_argv, versions=dict(python=sys.version, numpy=np.__version__),
                   sources=dict(parent=parent_source, extended=extended_source), parent_prefix_equal=True,
                   spans=spans, isolation=isolation, split_sources=dict(parent='parent', A='extended', B='extended', C='extended'),
                   axis_values=dict(split=['A', 'B'], context=['c0', 'c1'], arm=['X', 'Y']),
                   group_count=selected, candidate_groups=len(evidence['y']), audit=audit,
                   seeds=dict(selection=pairs.SELECT_SEED, arm=pairs.ARM_SEED),
                   distributions=dict(selected=distributions(panel), candidates=distributions(evidence)),
                   constraints=dict(prefix_width=WIDTH, max_cue_bpe=pairs.MAX_CUE_BPE, target_positions=[96, 255],
                                    parent_adjacent_docs=[0, 3], continuation_adjacent_docs=0, frequency_groups=[2, 3, 4],
                                    cue_frequency_ratio=3, cue_group_cap=2, forbidden_shared_ngram=5,
                                    adjacent_exposure='Case-folded adjacent lexical words separated only by whitespace, counted once per document.',
                                    together_exposure='Case-folded words in the same document in either order, counted once per document.'),
                   control=dict(groups=selected, eligible_groups=selected, changed_token_positions=int(
                       (panel['b_cross'] != panel['prefixes'][:, 1]).sum())),
                   training='Only original A prefixes supply pulse supervision. B and B_cross are evaluation inputs.',
                   examples=examples(panel, rows, lexicon))
    return write_outputs(out, panel, evidence, summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    return run(parser.parse_args(argv).tag)


if __name__ == '__main__':
    main()
