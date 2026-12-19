"""Count sealed training-document exposure for E91 development targets."""
import argparse
from itertools import combinations, islice
from pathlib import Path
import shutil
import sys

import numpy as np


TRAIN_ROWS, MIX_ROWS, BATCH = 65536, 16384, 16
DEV_START, DEV_STOP = 566114, 567138
BLOCK = 512
SEED, DRAWS = 9601, 4096
MIN_Y, MIN_DOCS, MIN_GAIN = 100, 300, .003
RUNS = ('e84vf', 'e84hf', 'e82df', 'e82qf', 'e82qf', 'e82qf', 'e82qf', 'e80da', 'e82qb')
POLICIES = ('factual', 'factual', 'factual', 'factual', 'noq', 'nok', 'off', 'factual', 'factual')
CONTRASTS = {'qf_minus_df': (3, 2), 'qf_minus_qb': (3, 8), 'df_minus_vf': (2, 0), 'df_minus_hf': (2, 1)}
METRICS = ('ce', 'F', 'T', 'S', 'Y', 'within_frequency')
COLUMNS = tuple(f'{contrast}_{metric}' for contrast in CONTRASTS for metric in METRICS)
BUCKETS = {'all': 'all', 'common': 'common', 'A': 'tail_first', 'B': 'tail_separate', 'C': 'tail_linked'}


def window_keys(words, vocab):
    words = words.astype(np.int64, copy=False)
    xy = words[:, :-1] * vocab + words[:, 1:]
    return xy, words[:, :-2] * vocab**2 + xy[:, 1:]


def document_frequency(words, queries, vocab, *, batch=None, block=BLOCK):
    """Restrict aggregates to sorted unique DEV keys and deduplicate per document."""
    counts = [np.zeros(len(keys), dtype=np.int64) for keys in queries]
    first = [np.full(len(keys), len(words) + 1, dtype=np.int64) for keys in queries]
    for start in range(0, len(words), block):
        windows = window_keys(words[start:start + block], vocab)
        for corpus_keys, wanted, count, earliest in zip(windows, queries, counts, first, strict=True):
            flat = corpus_keys.ravel()
            # A sentinel makes the search result indexable at the upper bound.
            lookup = np.append(wanted, np.iinfo(np.int64).max)
            slots = np.searchsorted(wanted, flat)
            hits = lookup[slots] == flat
            doc = np.flatnonzero(hits) // corpus_keys.shape[1]
            n_keys = len(wanted)
            pairs = np.unique(doc * n_keys + slots[hits])
            if not pairs.size:
                continue
            doc, slots = np.divmod(pairs, n_keys)
            np.add.at(count, slots, 1)
            if batch is not None:
                np.minimum.at(earliest, slots, (start + doc) // batch + 1)
    for earliest, count in zip(first, counts, strict=True):
        earliest[(count == 0) | (batch is None)] = -1
    return counts, first


def exposures(held, parent, mix, vocab, batch):
    xy, wxy = window_keys(held, vocab)
    layouts = (xy, wxy)
    queries = tuple(np.unique(key) for key in layouts)
    parent_counts, _ = document_frequency(parent, queries, vocab)
    mix_counts, first = document_frequency(mix, queries, vocab, batch=batch)
    result = {}
    for i, name in enumerate(('xy', 'wxy')):
        slots = np.searchsorted(queries[i], layouts[i])
        for field, values in (('key', queries), ('parent_docs', parent_counts), ('mix_docs', mix_counts),
                              ('first_mix_step', first)):
            array = values[i][slots]
            if i == 1:
                array = np.pad(array, ((0, 0), (1, 0)), constant_values=-1)
            result[f'{name}_{field}'] = array
    return result


def tokenizer_edges(tokenizer, size):
    assert tokenizer['model']['type'] == 'BPE' and tokenizer['decoder']['type'] == 'ByteLevel'
    vocab = tokenizer['model']['vocab']
    assert sorted(vocab.values()) == list(range(size))
    specials = {item['id'] for item in tokenizer['added_tokens'] if item['special']}
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    decoder = {chr(value): value for value in direct}
    decoder.update({chr(256 + i): value for i, value in enumerate(sorted(set(range(256)) - set(direct)))})
    letters = set(b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
    starts, ends = np.zeros(size, bool), np.zeros(size, bool)
    for piece, token in vocab.items():
        if piece and token not in specials:
            starts[token] = decoder[piece[0]] in letters
            ends[token] = decoder[piece[-1]] in letters
    return starts, ends


def tokenizer_source(u, root, manifest, sources):
    if 'tokenizer.json' not in manifest['files']:
        source_files = {'source.json': manifest['files']['source.json']}
        u.check_files(root, source_files)
        sources['parent_tokens']['files'].update(source_files)
        link = u.read(root / 'source.json')
        root = Path(link['root'])
        manifest = u.read(root / 'manifest.json')
        assert u.sha(root / 'manifest.json') == link['manifest']
        sources['tokenizer'] = dict(root=str(root), manifest_sha256=link['manifest'], files={})
        binding = sources['tokenizer']
    else:
        binding = sources['parent_tokens']
    files = {'tokenizer.json': manifest['files']['tokenizer.json']}
    u.check_files(root, files)
    binding['files'].update(files)
    return u.read(root / 'tokenizer.json')


def coordinates(index):
    return np.rec.fromarrays((index['shard'], index['line']), names=('shard', 'line'))


def isolation(disjoint_documents, spans):
    """Use the corpus deduplication audit with disjoint cross-corpus shard namespaces."""
    audits = {}
    for (left, (left_words, left_index, left_corpus)), (right, (right_words, right_index, right_corpus)) in combinations(spans.items(), 2):
        same_corpus = left_corpus == right_corpus
        coordinate_overlap = len(np.intersect1d(coordinates(left_index), coordinates(right_index)))
        left_tokens = np.ascontiguousarray(left_words).view(np.dtype((np.void, left_words.dtype.itemsize * left_words.shape[1]))).ravel()
        right_tokens = np.ascontiguousarray(right_words).view(left_tokens.dtype).ravel()
        token_overlap = len(np.intersect1d(left_tokens, right_tokens))
        assert token_overlap == 0, (left, right, 'token overlap', token_overlap)
        if same_corpus:
            assert coordinate_overlap == 0, (left, right, 'shard+line overlap', coordinate_overlap)
        else:
            # The two seals do not establish that numerical shard IDs identify the same physical file.
            left_index, right_index = left_index.copy(), right_index.copy()
            left_index['shard'], right_index['shard'] = 0, 1
        _, checked = disjoint_documents(left_words, left_index, {right: (right_words, right_index)})
        audit = checked[right]
        assert audit['train_overlap'] == 0, (left, right, audit)
        audits[f'{left}_vs_{right}'] = dict(token_overlap=token_overlap, raw_shard_line_overlap=coordinate_overlap,
                                             comparable_shard_namespace=same_corpus,
                                             physical_shard_line_overlap=coordinate_overlap if same_corpus else None,
                                             corpus_deduplication=audit)
    return audits


def deltas(values):
    changed = np.stack([values[a] - values[b] for a, b in CONTRASTS.values()], axis=-2)
    within = changed[..., 2:5].sum(axis=-1, keepdims=True)
    return np.concatenate((changed, within), axis=-1).reshape(*values.shape[1:3], len(COLUMNS))


def coverage(masks, joined, exposure, scores):
    for window in ('xy', 'wxy'):
        parent, mix = (exposure[f'{window}_{name}_docs'] for name in ('parent', 'mix'))
        bands = {'all': np.ones_like(joined), '0': parent == 0, '1': parent == 1,
                 '2–3': (parent >= 2) & (parent <= 3), '4+': parent >= 4}
        if window == 'wxy':
            bands['no_window'] = parent == -1
        for group, mask_name in BUCKETS.items():
            for edge, edge_mask in (('all', bands['all']), ('joined', joined), ('nonjoined', ~joined)):
                base = masks[mask_name] & edge_mask
                n_base = int(base.sum())
                for band, band_mask in bands.items():
                    for status, mix_mask in (('all', bands['all']), ('0', mix == 0), ('1+', mix > 0)):
                        take = base & band_mask & mix_mask
                        n = int(take.sum())
                        means = scores[take].mean(0).tolist() if n else [None] * len(COLUMNS)
                        yield dict(window=window, group=group, boundary=edge, parent_band=band, mix=status,
                                   positions=n, documents=int(take.any(1).sum()), denominator_positions=n_base,
                                   denominator_documents=int(base.any(1).sum()),
                                   fraction=n / n_base if n_base else None, **dict(zip(COLUMNS, means, strict=True)))


def matched(x, y, w, a_mask, parent, mix, scores):
    """Compute each exact cell using document means, then equal weights per distinct w."""
    doc, pos = np.nonzero(a_mask & (parent >= 0) & (parent <= 3))
    keys = np.column_stack((y[doc, pos], x[doc, pos], parent[doc, pos]))
    unique, cell = np.unique(keys, axis=0, return_inverse=True)
    cell_ids = np.full(x.shape, -1, dtype=np.int64)
    cell_ids[doc, pos] = cell
    order = np.argsort(cell, kind='stable')
    boundaries = np.r_[0, np.cumsum(np.bincount(cell, minlength=len(unique)))]
    rows, displacements, support = [], [], [set(), set()]
    for i, (target, current, count) in enumerate(unique):
        sites = order[boundaries[i]:boundaries[i + 1]]
        d, t = doc[sites], pos[sites]
        context = w[d, t]
        exposed = mix[d, t] > 0
        # Collapse repeated occurrences of one w in the same document first.
        pairs, inverse, repeats = np.unique(np.column_stack((context, d)), axis=0,
                                             return_inverse=True, return_counts=True)
        inverse = inverse.ravel()
        per_doc = np.zeros((len(pairs), len(COLUMNS)))
        np.add.at(per_doc, inverse, scores[d, t])
        per_doc /= repeats[:, None]
        w_keys, w_group, doc_counts = np.unique(pairs[:, 0], return_inverse=True, return_counts=True)
        w_side = np.empty(len(w_keys), dtype=bool)
        w_side[np.searchsorted(w_keys, context)] = exposed
        np.testing.assert_array_equal(w_side[np.searchsorted(w_keys, context)], exposed)
        per_w = np.zeros((len(w_keys), len(COLUMNS)))
        np.add.at(per_w, w_group, per_doc)
        per_w /= doc_counts[:, None]
        side_docs = [np.unique(d[exposed == side]) for side in (False, True)]
        overlap = len(np.unique(pairs[:, 1])) != len(pairs)
        missing = not w_side.any() or w_side.all()
        reason = 'shared_document' if overlap else 'missing_side' if missing else 'matched'
        row = dict(cell=i, y=int(target), x=int(current), parent_docs=int(count), status=reason)
        side_values = []
        for side, label in enumerate(('unexposed', 'exposed')):
            n_w = int((w_side == side).sum())
            estimates = per_w[w_side == side].mean(0) if n_w else None
            side_values.append(estimates)
            row.update({f'{label}_positions': int((exposed == side).sum()), f'{label}_w': n_w,
                        f'{label}_documents': len(side_docs[side])})
            row.update({f'{label}_{key}': float(estimates[j]) if n_w else None for j, key in enumerate(COLUMNS)})
        effect = side_values[1] - side_values[0] if reason == 'matched' else None
        row.update({key: float(effect[j]) if effect is not None else None for j, key in enumerate(COLUMNS)})
        rows.append(row)
        if effect is not None:
            displacements.append((int(target), effect, side_docs))
            for side in range(2):
                support[side].update(side_docs[side].tolist())
    return rows, displacements, support, cell_ids


def summarize(cells, support, *, draws=DRAWS):
    by_y = {}
    for y, delta, docs in cells:
        by_y.setdefault(y, []).append((delta, docs))
    rows, estimates = [], []
    for y, entries in sorted(by_y.items()):
        estimate = np.mean([delta for delta, _ in entries], axis=0)
        estimates.append(estimate)
        documents = [len(np.unique(np.concatenate([docs[side] for _, docs in entries]))) for side in range(2)]
        rows.append(dict(y=y, cells=len(entries), unexposed_documents=documents[0], exposed_documents=documents[1],
                         **dict(zip(COLUMNS, estimate.tolist(), strict=True))))
    n = len(rows)
    sufficient = n >= MIN_Y and min(map(len, support)) >= MIN_DOCS
    if n:
        estimates = np.stack(estimates)
        rng = np.random.default_rng(SEED)
        boot = np.empty((draws, len(COLUMNS)))
        for start in range(0, draws, 64):
            size = min(64, draws - start)
            boot[start:start + size] = estimates[rng.integers(n, size=(size, n))].mean(axis=1)
        point = estimates.mean(0)
        low, high = np.quantile(boot, (.025, .975), axis=0)
    table = {key: dict(estimate=float(point[i]), ci95=[float(low[i]), float(high[i])]) if n else
             dict(estimate=None, ci95=None) for i, key in enumerate(COLUMNS)}
    primary = table['qf_minus_df_ce']['estimate']
    within = table['qf_minus_df_within_frequency']['estimate']
    result = dict(y_count=n, cells=len(cells), unexposed_documents=len(support[0]), exposed_documents=len(support[1]),
                  sufficient_coverage=sufficient, evidence='directional' if sufficient else 'descriptive_only',
                  priority_pass=bool(primary <= -MIN_GAIN and within < 0.) if sufficient else None,
                  estimates=table)
    return rows, result


def bind(u, sources, name, root, filenames, expected=None):
    path = root / 'manifest.json'
    digest = u.sha(path)
    if expected is not None:
        assert digest == expected
    manifest = u.read(path)
    files = {key: manifest['files'][key] for key in filenames}
    u.check_files(root, files)
    sources[name] = dict(root=str(root), manifest_sha256=digest, files=files)
    return manifest


def run(tag):
    import e91_partition as partition
    import universal as u

    report, trainer, nr = partition.report, partition.trainer, partition.nr
    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    arm = report.open_arm(u, 'e82qf')
    cfg = arm['cfg']
    assert (cfg['lm'], cfg['corpus'], cfg['batch'], cfg['mix'], cfg['review']) == ('e70a2', 'dclm_e2e', BATCH, 1024, 64)
    assert arm['stream']['test']['span'] == [DEV_START, DEV_STOP]
    assert arm['finish']['progress']['answers'] == 4194304 + 208198
    upstream, sources = {}, {}
    arch = report.verify_inputs(u, arm, upstream)
    assert (arch['depth'], arch['vocab'], arch['span']) == (6, 8192, 256)
    stream, train, groups, line, index, counts = report.shared_data(u, arm)
    mixed = train[:MIX_ROWS]
    assert mixed.shape == (MIX_ROWS, 257)
    for step, x, y, keep, exposure in islice(trainer.data.updates(train, groups, cfg), cfg['mix']):
        words = mixed[(step - 1) * BATCH:step * BATCH]
        np.testing.assert_array_equal(x, words[:, :-1])
        np.testing.assert_array_equal(y, words[:, 1:])
        assert keep.all() and exposure['answers'] == BATCH * 256
    assert step == 1024
    all_words, all_index, _ = report.load_corpus(u, arm)
    train_start, train_stop = stream['train']['span']
    original_train = all_words[train_start:train_stop]
    original_index = all_index[train_start:train_stop]
    assert u.digest(original_train, original_index) == stream['train']['sha256']
    np.testing.assert_array_equal(train, original_train)
    mix_index = original_index[:MIX_ROWS]
    held = all_words[DEV_START:DEV_STOP]
    np.testing.assert_array_equal(index, all_index[DEV_START:DEV_STOP])
    assert held.shape == (1024, 257) and u.digest(held, index) == stream['test']['sha256']
    masks = trainer.data.test_masks(held, groups, batch=BATCH)
    assert int(masks['all'].sum()) == 262144

    refs = arm['refs']['inputs']
    parent_path = 'analysis/e70a2'
    parent_root = u.ROOT / parent_path
    parent_meta = bind(u, sources, 'parent_run', parent_root, ('row_order.npy', 'stream.json'),
                       refs[parent_path]['manifest_sha256'])
    parent_stream = u.read(parent_root / 'stream.json')
    assert parent_meta['stream'] == parent_stream
    assert parent_stream['protocol']['train_span'] == [0, TRAIN_ROWS]
    assert parent_stream['row_order_sha256'] == sources['parent_run']['files']['row_order.npy']
    order = np.load(parent_root / 'row_order.npy', allow_pickle=False)
    np.testing.assert_array_equal(np.sort(order), np.arange(TRAIN_ROWS))
    original = 'inputs/dclm'
    root = u.ROOT / original
    parent_corpus = bind(u, sources, 'parent_tokens', root, ('train.npy', 'train_index.npy'),
                         refs[original]['manifest_sha256'])
    assert parent_meta['input']['manifest_sha256'] == sources['parent_tokens']['manifest_sha256']
    parent, parent_index = (np.load(root / name, mmap_mode='r', allow_pickle=False)[:TRAIN_ROWS][order]
                            for name in ('train.npy', 'train_index.npy'))
    assert parent.shape == (TRAIN_ROWS, 257) and u.digest(parent) == parent_stream['train_sha256']
    assert held.dtype == mixed.dtype == parent.dtype == np.uint16
    isolated = isolation(trainer.sae.disjoint_documents, dict(parent=(parent, parent_index, original),
                         mix=(mixed, mix_index, cfg['corpus']), dev=(held, index, cfg['corpus'])))
    tokenizer = tokenizer_source(u, root, parent_corpus, sources)
    starts, ends = tokenizer_edges(tokenizer, arch['vocab'])
    x, y = held[:, :-1], held[:, 1:]
    joined = ends[x] & starts[y]

    e91 = u.ROOT / 'analysis' / 'e91'
    manifest = bind(u, sources, 'e91', e91, ('positions.npz',))
    assert manifest['kind'] == 'v5_e91_partition' and manifest['settings']['held'] == stream['test']
    source = manifest['sources']['e82qf']
    assert (source['path'], source['sha256'], source['config'], source['references']) == (
        str(arm['root'] / 'manifest.json'), arm['manifest_sha256'], cfg, arm['refs'])
    assert source['files']['mix.pt'] == arm['finish']['checkpoints']['mix.pt']
    assert source['files']['stream.json'] == arm['refs']['stream_sha256']
    bind(u, sources, 'e82qf', arm['root'], ('stream.json', 'config.json', 'document_sums.npz'), arm['manifest_sha256'])
    assert source['files']['document_sums.npz'] == sources['e82qf']['files']['document_sums.npz']
    gold = groups[y]
    with np.load(e91 / 'positions.npz', allow_pickle=False) as panel:
        mask_names = tuple(panel['mask_names'])
        assert set(mask_names) == set(masks) and len(mask_names) == len(masks)
        for name, expected in dict(line=line, index=index, x=x, y=y, mask_names=tuple(masks),
                                   masks=np.stack(list(masks.values())), document_bucket_counts=counts,
                                   bucket_count_names=trainer.data.BUCKETS, runs=RUNS, policies=POLICIES,
                                   metric_names=partition.METRICS, frequency_group=gold, is_common=gold <= 1,
                                   regime_names=partition.REGIMES, position=np.arange(256)).items():
            np.testing.assert_array_equal(panel[name], expected, err_msg=name)
        partition.verify_buckets({'regime': panel['regime']}, gold <= 1, masks)
        values = panel['values']
        assert values.shape == (9, 1024, 256, 5)
        partition.verify_terms(values)
        partition.sealed.verify_normal(arm, nr.document_sums(values[3, ..., 0], masks), counts, line, index)
        scores = deltas(values)
    del values
    measured = exposures(held, parent, mixed, arch['vocab'], BATCH)
    w = np.pad(x[:, :-1].astype(np.int64), ((0, 0), (1, 0)), constant_values=-1)
    cells, eligible, support, cell_ids = matched(x, y, w, masks['tail_first'], measured['wxy_parent_docs'],
                                                 measured['wxy_mix_docs'], scores)
    y_rows, result = summarize(eligible, support)
    result.update(candidate_cells=len(cells), excluded_shared_document=sum(r['status'] == 'shared_document' for r in cells),
                  excluded_missing_side=sum(r['status'] == 'missing_side' for r in cells),
                  candidate_positions=int((cell_ids >= 0).sum()))
    settings = dict(command=[sys.executable, *sys.argv], numpy=np.__version__, seed=SEED, draws=DRAWS,
                    parent_rows=TRAIN_ROWS, parent_ordered_sha256=parent_stream['train_sha256'], mix_rows=MIX_ROWS,
                    mix_sha256=u.digest(mixed, mix_index), held=stream['test'], held_positions=262144,
                    mix_targets=4194304, excluded_review_targets=208198, contrasts=CONTRASTS,
                    windows='Document frequency counts each genuine adjacent window once per document. Missing windows and unseen first steps use -1. Valid unseen windows have frequency zero.',
                    boundary='Joined when the final byte of x and initial byte of y are both ASCII English letters. The tokenizer is bound through the parent corpus seal.',
                    matching='Tail A with valid wxy and exact parent count 0 to 3. Fix y, x, and parent count. Average within document for each w, then across its documents, then equally across w by mix exposure. Exclude the entire cell if a document contributes to more than one w. Compute exposed minus unexposed, average cells equally per y and then average y equally.',
                    interval='Percentile bootstrap over eligible y, shared draws across all contrasts. Cells and per-y rows are point estimates. Training sampling uncertainty is outside these intervals.',
                    priority=dict(min_y=MIN_Y, min_documents_per_side=MIN_DOCS, min_ce_reduction=MIN_GAIN,
                                  within_frequency='T + S + Y must also decrease'),
                    evidence='Development-set diagnostic of short-window exposure. Short token windows are a proxy. Physical shard coordinates are comparable within a corpus seal. Cross-corpus physical mapping is unverified. Text and token isolation use corpus deduplication plus exact token-row comparison.')
    out.mkdir(exist_ok=False)
    code = partition.sealed.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e96_exposure.py'), Path(partition.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    np.savez_compressed(out / 'positions.npz', **measured, w=w, x=x, y=y, line=line, index=index,
                        frequency_group=gold, joined=joined, mask_names=tuple(masks), masks=np.stack(list(masks.values())),
                        contrast_metric_names=COLUMNS, deltas=scores, matched_cell=cell_ids)
    nr.write_csv(out / 'coverage.csv', list(coverage(masks, joined, measured, scores)))
    result_receipt = dict(cells=cells, by_y=y_rows)
    u.save(out / 'matched.json', result_receipt)
    nr.verify_upstream(u, upstream, {})
    for entry in sources.values():
        root = Path(entry['root'])
        u.check_files(root, entry['files'])
        assert u.sha(root / 'manifest.json') == entry['manifest_sha256']
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    receipt = dict(settings=settings, sources=sources, upstream=upstream, isolation=isolated, code=code, result=result)
    u.save(out / 'summary.json', receipt)
    u.seal(out, dict(kind='v5_e96_exposure', **receipt))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    print('contrast           metric                estimate        ci95')
    for contrast in CONTRASTS:
        for metric in ('ce', 'within_frequency'):
            row = result['estimates'][f'{contrast}_{metric}']
            print(f'{contrast:18} {metric:20} {str(row["estimate"]):15} {row["ci95"]}')
    print({key: value for key, value in result.items() if key != 'estimates'})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    return run(parser.parse_args(argv).out)


if __name__ == '__main__':
    main()
