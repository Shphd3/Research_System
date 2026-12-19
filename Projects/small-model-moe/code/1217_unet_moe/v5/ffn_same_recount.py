"""Recount the sealed F11 decisions against the original F09 token metrics."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

import ffn_same as s


history, mass, nr, route, capture = s.history, s.mass, s.nr, s.route, s.capture
N_TEST = 131072
SITE_TOTALS = (26528, 25427)
SUMMARY_KEY = ('run', 'anchor', 'scope', 'policy', 'population', 'bucket')
PAIRED_KEY = ('anchor', 'scope', 'population', 'policy', 'reference', 'metric', 'bucket')


def member(u, root, manifest, name):
    path = route.report.member(root, manifest, name)
    assert path.resolve() == root.resolve() / name
    assert u.sha(path) == manifest['files'][name]
    return path


def equal(actual, expected, name):
    assert actual.dtype == np.asarray(expected).dtype, name
    np.testing.assert_array_equal(actual, expected, err_msg=name)


def recount_documents(values, masks, sites, actions, flags):
    """Gather both assigned outcomes and independently reduce every archived row."""
    def score_scope(site, action):
        uniform = action == s.UNIFORM
        first = np.where(uniform, 1, action)
        second = np.where(uniform, 2, action)
        left, right = (np.take_along_axis(values[None], chosen[..., None, None], axis=-2)[..., 0, :]
                       for chosen in (first, second))
        selected = (left + right) * .5
        native_nll = values[..., 0, 0]
        hurt = .5 * ((left[..., 0] > native_nll).astype(np.float64) + (right[..., 0] > native_nll))
        f10 = action[s.POLICIES.index('f10')]
        agree = np.where(uniform, .5, site & (action == f10))
        placement = nr.document_sums(np.stack((action != 0, hurt, agree), axis=1), masks)
        within = {bucket: mask & site for bucket, mask in masks.items()}
        totals = [nr.document_sums(selected.transpose(0, 3, 1, 2), group).transpose(0, 2, 1, 3)
                  for group in (masks, within)]
        return np.stack(totals, axis=1), placement

    rows = [score_scope(sites[a, k], actions[a, k])
            for a in range(len(s.ANCHORS)) for k in range(len(s.SCOPES))]
    sums, placement = (np.stack(field).reshape(*sites.shape[:2], *field[0].shape)
                       for field in zip(*rows, strict=True))
    site_counts = nr.document_sums(sites, masks).astype(np.int64)
    full_counts = nr.document_sums(masks['all'], masks).astype(np.int64)
    counts = np.stack((np.broadcast_to(full_counts, site_counts.shape), site_counts), axis=2)
    return sums, placement, nr.document_sums(flags, masks).astype(np.int64), counts


def read_positions(path, f10_path, coords, shape):
    fields = ('sites', 'actions', 'f10_action', 'f10_donor', 'f10_same_input', 'f10_confidence',
              'support', 'ordered_support', 'donors', 'choices', 'suffix_length', 'rank3_votes', 'ranks')
    labels = dict(**coords, rank_pairs=mass.PAIRS, anchors=s.ANCHORS, scopes=s.SCOPES,
                  policies=s.POLICIES, donor_rules=s.DONOR_RULES)
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == labels.keys() | set(fields)
        for key, expected in labels.items():
            equal(saved[key], expected, key)
        positions = {key: saved[key] for key in fields}
    with np.load(f10_path, allow_pickle=False) as old:
        for key, expected in dict(**coords, methods=history.METHODS, policies=history.ACTIONS).items():
            equal(old[key], expected, key)
        methods = [history.METHODS.index(anchor.removesuffix('_tuned')) for anchor in s.ANCHORS]
        policies = [history.ACTIONS.index(anchor) for anchor in s.ANCHORS]
        for key in ('donor', 'same_input', 'confidence'):
            equal(positions['f10_' + key], old[key][methods], key)
        equal(positions['f10_action'], old['actions'][policies], 'f10_action')

    f10 = positions['f10_action']
    recent = positions['choices'][0]
    same = (f10 != 0) & positions['f10_same_input']
    doc_axis, query_axis = np.arange(shape[0]), np.arange(shape[1])
    anchors, docs, queries = np.nonzero(same)
    donors = positions['f10_donor'][anchors, docs, queries]
    assert ((0 <= donors) & (donors < queries)).all()
    ranks = positions['ranks']
    equal(ranks[docs, queries, :2], ranks[docs, donors, :2], 'F10 ordered Top-2')
    assert np.isfinite(positions['f10_confidence'][same]).all()
    assert (positions['support'][docs, queries] > 0).all()
    multiple = positions['support'] >= 2
    different = positions['f10_donor'] != positions['donors'][0]
    sites = np.stack((same, same & multiple, same & multiple & different), axis=1)
    equal(positions['sites'], sites, 'sites')
    actions = positions['actions']
    assert actions.shape == (len(s.ANCHORS), len(s.SCOPES), len(s.POLICIES), len(doc_axis), len(query_axis))
    choices = np.stack((np.zeros_like(f10), f10, 3 - f10, np.full_like(f10, s.UNIFORM),
                        np.ones_like(f10), np.full_like(f10, 2),
                        *np.broadcast_to(positions['choices'][:, None], (len(s.DONOR_RULES) + 1, *f10.shape))), axis=1)
    equal(actions, np.where(sites[:, :, None], choices[:, None], 0), 'actions')
    assert np.isin(actions[:, :, 1:, :, :][np.broadcast_to(sites[:, :, None], actions[:, :, 1:].shape)],
                   (1, 2, s.UNIFORM)).all()
    assert ((actions == s.UNIFORM).sum(axis=2) == sites).all()
    flags = np.stack((sites, sites & multiple, sites & different[:, None], sites & (f10 != recent)[:, None]), axis=2)
    return ranks, sites, actions, flags


def read_values(path, coords, ranks, masks):
    counts = np.stack([masks[key].sum(-1) for key in nr.BUCKETS], axis=-1)
    labels = dict(**coords, ranks=ranks, counts=counts, rank_pairs=mass.PAIRS, rank_orders=mass.ORDERS,
                  buckets=nr.BUCKETS, metrics=mass.METRICS, policies=mass.POLICIES,
                  action_policies=mass.ORIGINAL, placebo_policies=mass.PLACEBOS)
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == labels.keys() | {'target_group', 'strata', 'actions', 'placebo_counts', 'values', 'document_sums'}
        for key, expected in labels.items():
            equal(saved[key], expected, key)
        equal(saved['target_group'] <= 1, masks['common'], 'common')
        equal(saved['target_group'] > 1, masks['tail'], 'tail')
        values = saved['values']
        assert values.shape == (*ranks.shape[:2], len(mass.PAIRS), len(mass.METRICS)) and values.dtype == np.float64
        mass.check_additivity(values)
        hits = values[..., mass.METRICS.index('within_acc')]
        assert ((hits == 0) | (hits == 1)).all()
        native = nr.document_sums(values[..., 0, :].transpose(2, 0, 1), masks).transpose(1, 0, 2)
        equal(saved['document_sums'][mass.POLICIES.index('native')], native, 'F09 native sums')
    return values


def verify_document_sums(path, coords, result):
    members = dict(**coords, anchors=s.ANCHORS, scopes=s.SCOPES, policies=s.POLICIES, populations=s.POPULATIONS,
                   buckets=nr.BUCKETS, metrics=mass.METRICS, placement_fields=s.PLACEMENT, site_fields=s.SITE_FIELDS,
                   **dict(zip(('sums', 'placement', 'site_stats', 'counts'), result, strict=True)))
    with np.load(path, allow_pickle=False) as archived:
        assert set(archived.files) == members.keys()
        for key, expected in members.items():
            equal(archived[key], expected, key)


def indexed(rows, fields):
    result = {tuple(row[field] for field in fields): row for row in rows}
    assert len(result) == len(rows)
    return result


def discrepancies(path, corrected):
    old, new = (indexed(rows, SUMMARY_KEY) for rows in (nr.csv_rows(path), corrected))
    assert old.keys() == new.keys()
    changed_rows = 0
    columns = dict.fromkeys(corrected[0], 0)
    for key, row in new.items():
        assert row.keys() == old[key].keys()
        changed = [field for field, value in row.items() if old[key][field] != ('' if value is None else str(value))]
        changed_rows += bool(changed)
        for field in changed:
            columns[field] += 1
    return dict(rows=len(new), changed_rows=changed_rows, changed_cells=sum(columns.values()),
                by_field={field: count for field, count in columns.items() if count})


def verify_paired(path, pooled):
    summaries = indexed(pooled, SUMMARY_KEY)
    rows = indexed(nr.csv_rows(path), PAIRED_KEY)
    pairs = set((p, 'native') for p in s.POLICIES[1:]) | set(('f10', p) for p in s.POLICIES if p != 'f10')
    expected = {(a, scope, pop, p, ref, metric, bucket)
                for a in s.ANCHORS for scope in s.SCOPES for pop in s.POPULATIONS for p, ref in pairs
                for metric in mass.METRICS for bucket in nr.BUCKETS}
    assert rows.keys() == expected
    for (a, scope, pop, p, ref, metric, bucket), row in rows.items():
        left, right = (summaries['pooled', a, scope, policy, pop, bucket] for policy in (p, ref))
        n = left['n']
        assert int(row['n']) == right['n'] == n and int(row['n_models']) == left['n_models']
        assert int(row['draws']) == nr.DRAWS
        if n:
            np.testing.assert_allclose(float(row['point']), left[metric] - right[metric], atol=1e-12, rtol=1e-12)
        else:
            assert row['point'] == '' and int(row['valid_draws']) == 0
    return len(rows)


def run(name, source_tag):
    import universal as u

    assert name.isidentifier() and source_tag == 'f11dev' and name != source_tag
    root = u.ROOT / 'analysis' / source_tag
    out = root.parent / name
    out.mkdir(exist_ok=False)
    receipt = out / 'access.json'
    assets = (*capture.nt.ASSETS, capture.sae_collect.EXTRA_CORPUS)
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    path = root / 'manifest.json'
    frozen = dict(path=str(path), sha256=u.sha(path))
    source = u.read(path)
    assert source['kind'] == 'v5_ffn_same'
    u.check_files(root, source['files'])
    settings = u.read(member(u, root, source, 'settings.json'))
    assert settings == source['settings'] and source['files']['access.json'] == source['access_sha256']
    for filename, digest in source['code'].items():
        assert source['files']['src/' + Path(filename).name] == digest
    tags = settings['runs']
    assert len(tags) == 4 and set(tags) == set(mass.v.d.anchor.TAGS)
    expected_arrays = {f'{tag}/{file}.npz' for tag in tags for file in ('test_positions', 'document_sums')}
    assert settings['arrays'].keys() == expected_arrays
    assert all(source['files'][file] == digest for file, digest in settings['arrays'].items())
    for field in ('prior', 'history'):
        assert settings[field] == source[field]
    prior_root, prior, prior_binding = history.archive_input(u, Path(source['prior']['path']).parent.name, tags)
    f10_root, f10, f10_binding = s.open_history(u, Path(source['history']['path']).parent.name, tags, prior, prior_binding)
    assert (prior_binding, f10_binding) == (source['prior'], source['history'])
    assert source['sources'] == f10['sources'] == prior['sources']
    assert source['upstream'] == f10['upstream'] == prior['upstream']
    assert settings['split_hashes'] == f10['settings']['split_hashes']
    assert settings['split_hashes']['test'] == prior['settings']['split_sha256']

    audited, model_rows, labels = [], [], []
    test = mass.TEST
    for tag in tags:
        identity = source['sources'][tag]
        for binding in (identity, identity['source'], identity['source']['source']):
            mass.verify_binding(u, binding)
        opportunity = u.read(Path(identity['path']))
        provenance = identity['source']
        assert opportunity['source'] == provenance
        capture_path = Path(provenance['path'])
        capture_manifest = u.read(capture_path)
        assert capture_manifest['source'] == provenance['source']
        assert capture_manifest['files']['documents.npz'] == provenance['documents_sha256']
        doc_path = member(u, capture_path.parent, capture_manifest, 'documents.npz')
        docs = nr.read_masks(doc_path, dict(test_start=capture.SPLITS['fit'][0], test_rows=test.stop))
        coords = {key: docs[key][test] for key in ('line', 'index')}
        masks = {key: docs[key][test] for key in nr.BUCKETS}
        if audited:
            for key, expected in reference.items():
                equal((coords | masks)[key], expected, f'{tag}/{key}')
        else:
            reference = coords | masks
        assert masks['all'].sum() == N_TEST
        old_positions = member(u, f10_root, f10, f'{tag}/test_positions.npz')
        positions = member(u, root, source, f'{tag}/test_positions.npz')
        ranks, sites, actions, site_flags = read_positions(positions, old_positions, coords, masks['all'].shape)
        values = read_values(member(u, prior_root, prior, f'{tag}/test_metrics.npz'), coords, ranks, masks)
        result = recount_documents(values, masks, sites, actions, site_flags)
        verify_document_sums(member(u, root, source, f'{tag}/document_sums.npz'), coords, result)
        label = dict(run=tag, capture=capture_path.parent.name, lm=provenance['source']['lm'])
        labels.append((label['capture'], label['lm'], provenance['source']['fingerprint']))
        model_rows.extend(s.summary_rows(label, *result, 1))
        audited.append(result)
    captures, lms, fingerprints = map(set, zip(*labels, strict=True))
    assert captures == set(s.o.CAPTURES) and len(lms) == len(fingerprints) == len(tags)
    totals = tuple(np.stack(items).sum(axis=0) for items in zip(*audited, strict=True))
    counts = totals[-1]
    assert (counts[:, :, 0, :, 0].sum(-1) == len(tags) * N_TEST).all()
    equal(counts[:, 0, 1, :, 0].sum(-1), SITE_TOTALS, 'known same-token site totals')
    pooled = list(s.summary_rows(dict(run='pooled', capture='pooled', lm='pooled'), *totals, len(tags)))
    diagnostics = dict(full_test_model_positions=len(tags) * N_TEST, same_sites=dict(zip(s.ANCHORS, SITE_TOTALS, strict=True)),
                       models_verified=len(tags), document_sum_files_with_discrepancies=0)
    for filename, rows in (('model_summary.csv', model_rows), ('pooled.csv', pooled)):
        diagnostics[filename] = discrepancies(member(u, root, source, filename), rows)
        nr.write_csv(out / filename, rows)
    paired = member(u, root, source, 'paired.csv')
    diagnostics['paired_rows_verified'] = verify_paired(paired, pooled)
    shutil.copyfile(paired, out / paired.name)
    assert u.sha(out / paired.name) == source['files'][paired.name]
    u.save(out / 'diagnostics.json', diagnostics)

    code = s.o.snapshot_sources(u, out)
    modules = (s, history, mass, mass.review_mass, mass.v, mass.v.d, mass.v.d.anchor, mass.v.teacher,
               mass.v.teacher.allocation, s.f, sys.modules['v06_cost'])
    for code_path in (Path(__file__).resolve(), *(Path(m.__file__).resolve() for m in modules), u.REPO / 'tools/check_assets.py'):
        code[str(code_path)] = u.sha(code_path)
        shutil.copyfile(code_path, out / 'src' / code_path.name)
    for filename, digest in code.items():
        assert u.sha(Path(filename)) == u.sha(out / 'src' / Path(filename).name) == digest
    for binding in (frozen, f10_binding, prior_binding):
        mass.verify_binding(u, binding)
    assert u.sha(receipt) == access
    recount_settings = dict(command=[sys.executable, *sys.argv], runs=tags, source=frozen, history=f10_binding,
                            prior=prior_binding, numpy=np.__version__, paired='sealed F11 intervals with recounted points and denominators')
    u.save(out / 'settings.json', recount_settings)
    u.seal(out, dict(kind='v5_ffn_same_recount', source=frozen, history=f10_binding, prior=prior_binding,
                     sources=source['sources'], upstream=source['upstream'], code=code, access_sha256=access,
                     settings=recount_settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--source', required=True)
    args = parser.parse_args(argv)
    return run(args.name, args.source)


if __name__ == '__main__':
    main()
