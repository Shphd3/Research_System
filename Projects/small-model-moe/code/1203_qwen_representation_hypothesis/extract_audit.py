"""Record document-level provenance and validate paired activation arrays."""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


ROOT = Path('/data/250010109/MoE_Router/experiments')
OUT = ROOT / '1203_qwen_representation_hypothesis'
OLD = ROOT / '1126_sae_feature_clusters'
SAMPLING = ROOT / '1126_qwen_dclm_last_scaling'
SPLITS = ('build', 'replicate', 'fresh', 'fresh_independent')


def sha(a):
    return hashlib.sha256(np.asarray(a, dtype='<i4').tobytes()).hexdigest()


def input_record_rows(directory, raw_rows, legacy, cohorts, native35):
    seen_docs = set()
    seen_prefixes = [set(), set()]
    seen_source_rows = set()
    extended = directory != OUT
    split_manifest = (json.loads((directory / 'extraction_manifest.json').read_text())['splits']
                      if extended else {})
    for split in SPLITS:
        f = directory / f'input_{split}.npz'
        if not f.is_file():
            continue
        with np.load(f) as inputs:
            docs = inputs['docs']
            tokens3 = inputs['ids3']
            tokens35 = inputs['ids35'] if 'ids35' in inputs else native35[docs, :64]
        assert np.array_equal(native35[docs, :64], tokens35)
        pilot = set()
        initial = OUT / f'input_{split}.npz'
        if initial.is_file():
            with np.load(initial) as frozen:
                pilot = set(frozen['docs'])
        for i, (doc, a, b) in enumerate(zip(docs, tokens3, tokens35)):
            source, row, _, old_sha = raw_rows[doc]
            assert int(doc) not in seen_docs and (source, row) not in seen_source_rows
            seen_docs.add(int(doc))
            seen_source_rows.add((source, row))
            a_sha, b_sha = sha(a), sha(b)
            assert a_sha not in seen_prefixes[0] and b_sha not in seen_prefixes[1]
            seen_prefixes[0].add(a_sha)
            seen_prefixes[1].add(b_sha)
            memberships = [name for name, population in cohorts.items() if doc in population]
            legacy_split = ('build' if doc in legacy['build'] else
                            'test' if doc in legacy['test'] else 'outside_1126_split')
            assert split != 'fresh_independent' or legacy_split == 'outside_1126_split'
            assert split != 'fresh_independent' or not memberships
            if extended:
                signed = split_manifest[split][i]
                assert signed['doc'] == doc and signed['source'] == source and signed['row'] == row
                assert signed['qwen3_prefix_sha256'] == a_sha
                assert signed['qwen35_prefix_sha256'] == b_sha
            yield {'split': split, 'position': i, 'doc': int(doc),
                   'source_index': source, 'source_line': row,
                   'catalogued_1126_split': legacy_split,
                   'known_1126_cohorts': '|'.join(memberships),
                   'is_pilot_repeat': bool(doc in pilot), 'qwen3_prefix_sha256': a_sha,
                   'qwen35_prefix_sha256': b_sha, 'old_qwen35_document_token_sha256': old_sha,
                   'dclm_text_sha256': split_manifest[split][i]['text_sha256'] if extended else ''}


def audit(directory):
    with (SAMPLING / 'docs.jsonl').open() as f:
        raw_rows = [json.loads(line) for line in f]
    with np.load(SAMPLING / 'split.npz') as raw:
        legacy = {split: set(raw[split]) for split in ('build', 'test')}
    cohorts = {}
    for split in ('build', 'replicate', 'test', 'fresh'):
        with np.load(OLD / f'qwen_{split}.npz') as raw:
            cohorts[split] = set(raw['doc'])
    cohorts['rebuild_16000'] = set(np.load(OLD / 'rebuild_16000/docs.npy'))
    cohorts['tree16000'] = set(np.load(OLD / 'tree16000/build_doc.npy'))
    native35 = np.load(SAMPLING / 'tokens.npy', mmap_mode='r')
    records = list(input_record_rows(directory, raw_rows, legacy, cohorts, native35))
    path = directory / 'document_provenance.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {}
    for split, _ in Counter(row['split'] for row in records).items():
        group = [r for r in records if r['split'] == split]
        docs = [r['doc'] for r in group]
        checks = {}
        for model, k, width in (('qwen3', 32, 30000), ('qwen35', 50, 32768)):
            file = directory / f'{model}_{split}.npz'
            if not file.is_file():
                continue
            with np.load(file) as activations:
                ids, coefficients = activations['j'], activations['v']
                assert np.array_equal(activations['docs'], docs), file
                assert ids.shape == coefficients.shape == (len(docs), 64, k), file
                assert ids.min() >= 0 and ids.max() < width, file
                assert np.isfinite(coefficients).all() and coefficients.min() >= 0., file
                unique_per_position = np.diff(np.sort(ids, axis=-1), axis=-1) > 0
                assert unique_per_position.all(), file
                checks[model] = {'shape': list(ids.shape), 'k': k, 'feature_count': width,
                                 'positive_activations': int((coefficients > 0).sum())}
        summary[split] = {'documents': len(group), 'source_distribution': dict(Counter(r['source_index'] for r in group)),
                          'outside_1126_split': sum(r['catalogued_1126_split'] == 'outside_1126_split' for r in group),
                          'seen_in_named_1126_cohorts': sum(bool(r['known_1126_cohorts']) for r in group),
                          'pilot_repeats': sum(r['is_pilot_repeat'] for r in group), 'activation_checks': checks}
    (directory / 'paired_activation_audit.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({directory.name: summary}, indent=2), flush=True)


def frequencies(activations):
    indices, values = activations['j'], activations['v']
    tok = np.bincount(indices[values > 0], minlength=32768)
    docs = np.zeros(32768, dtype=np.int64)
    for ids, coeffs in zip(indices, values):
        docs[np.unique(ids[coeffs > 0])] += 1
    eligible = np.flatnonzero((tok >= 20) & (docs >= 10) & (docs <= len(indices)*.2))
    tier = np.lexsort((eligible, tok[eligible]))[:len(eligible)//2]
    return tok, docs, set(eligible[tier])


def audit_replay():
    dest = OUT / 'qwen35_uniform_pilot_replay'
    result = {}
    for split in SPLITS[:3]:
        name = f'qwen35_{split}.npz'
        with np.load(OUT / name) as old, np.load(dest / name) as new:
            assert np.array_equal(old['docs'], new['docs'])
            old_token, old_doc, old_tail = frequencies(old)
            new_token, new_doc, new_tail = frequencies(new)
        result[split] = {'feature_token_frequency_spearman': float(spearmanr(old_token, new_token).statistic),
                         'feature_document_frequency_spearman': float(spearmanr(old_doc, new_doc).statistic),
                         'legacy_tail_features': len(old_tail), 'fresh_runtime_tail_features': len(new_tail),
                         'tail_jaccard': len(old_tail & new_tail)/len(old_tail | new_tail)}
    (dest / 'frequency_robustness.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    for name in sys.argv[1:] or ['.']:
        if name == '--replay':
            audit_replay()
        else:
            audit(OUT / name)
