"""Compare replacement experts at fixed same-token F10 swap sites."""
import argparse
from itertools import islice
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import ffn_history as history


mass, f, o, nr, capture, route = history.mass, history.f, history.o, history.nr, history.capture, history.route
ANCHORS = ('X_tuned', 'H_tuned')
DONOR_RULES = ('recent', 'suffix', 'strongest')
POLICIES = ('native', 'f10', 'reverse', 'uniform', 'rank3', 'rank4', *DONOR_RULES, 'vote')
SCOPES = ('same', 'multiple', 'multiple_different')
POPULATIONS = ('full_test', 'sites')
PLACEMENT = ('switched', 'hurt', 'agree_f10')
SITE_FIELDS = ('sites', 'support_ge2', 'different_donor', 'different_action_recent')
UNIFORM = 3


def latest_max(score, eligible, supported):
    reversed_score = np.where(eligible, score, -np.inf)[..., ::-1]
    return np.where(supported, eligible.shape[-1] - 1 - reversed_score.argmax(-1), -1).astype(np.int16)


def suffix_lengths(same):
    """Length of the matching input suffix ending at each pair of positions."""
    length = same.astype(np.uint16)
    for query in range(1, same.shape[1]):
        length[:, query, 1:] += same[:, query, 1:] * length[:, query - 1, :-1]
    return length


def donor_choices(words, ranks, ce):
    """Use only a donor's already observed outcome and the two visible prefixes."""
    position = np.arange(words.shape[1])
    same = words[:, :, None] == words[:, None, :]
    top = ranks[..., :2]
    ordered = (position[:, None] > position) & (top[:, :, None] == top[:, None, :]).all(-1)
    eligible = ordered & same
    support = eligible.sum(-1).astype(np.uint16)
    supported = support > 0
    suffix = suffix_lengths(same)
    past_ce = ce.astype(np.float64)
    best = past_ce[..., 1:].argmin(-1)
    partner = np.take_along_axis(ranks[..., 2:], best[..., None], axis=-1)[..., 0]
    effect = past_ce[..., 0] - past_ce[..., 1:].min(-1)
    donors = np.stack([latest_max(score, eligible, supported)
                       for score in (position, suffix, effect[:, None, :])])
    actions = np.zeros((len(DONOR_RULES) + 1, *words.shape), dtype=np.uint8)
    docs, queries = np.nonzero(supported)
    for i, index in enumerate(donors):
        prior = index[docs, queries]
        assert (prior < queries).all() and eligible[docs, queries, prior].all()
        expert = partner[docs, prior]
        match = ranks[docs, queries, 2:] == expert[:, None]
        assert (match.sum(-1) == 1).all()
        actions[i, docs, queries] = 1 + match.argmax(-1)
    rank3_votes = (eligible & (ranks[..., 2, None] == partner[:, None, :])).sum(-1).astype(np.uint16)
    actions[-1, supported] = np.where(2 * rank3_votes[supported] >= support[supported], 1, 2)
    suffix_length = np.zeros_like(support)
    suffix_length[docs, queries] = suffix[docs, queries, donors[1, docs, queries]]
    return dict(support=support, ordered_support=ordered.sum(-1).astype(np.uint16), donors=donors,
                choices=actions, suffix_length=suffix_length, rank3_votes=rank3_votes)


def audit_prefix(words, ranks, ce, original, stop):
    changed_words, changed_ranks, changed_ce = words.copy(), ranks.copy(), ce.copy()
    changed_words[:, stop:] ^= 1
    changed_ranks[:, stop:] = np.roll(changed_ranks[:, stop:], 1, axis=-1)
    # The final retained query's target is already outside the known prefix.
    changed_ce[:, stop - 1:] = changed_ce[:, stop - 1:, ::-1] + 1
    other = donor_choices(changed_words, changed_ranks, changed_ce)
    for key, value in original.items():
        np.testing.assert_array_equal(value[..., :stop], other[key][..., :stop], err_msg=key)


def retrieve(words, ranks, ce):
    started = perf_counter()
    chunks = []
    for start in range(0, len(words), history.BATCH):
        part = slice(start, start + history.BATCH)
        inputs = words[part], ranks[part], ce[part]
        result = donor_choices(*inputs)
        if start == 0:
            audit_prefix(*inputs, result, words.shape[1] // 2)
        chunks.append(result)
    combined = {key: np.concatenate([block[key] for block in chunks], axis=-2) for key in chunks[0]}
    return combined, perf_counter() - started


def open_history(u, tag, tags, prior, prior_binding):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    sha, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_ffn_history'
    u.check_files(root, manifest['files'])
    settings = u.read(root / 'settings.json')
    assert settings == manifest['settings']
    assert manifest['prior'] == settings['prior'] == prior_binding
    assert manifest['sources'] == prior['sources'] and manifest['upstream'] == prior['upstream']
    assert set(settings['runs']) == set(tags) and len(settings['runs']) == len(tags)
    assert settings['methods'] == list(history.METHODS) and settings['policies'] == list(history.POLICIES)
    assert settings['rank_pairs'] == [list(pair) for pair in mass.PAIRS] and settings['metrics'] == list(mass.METRICS)
    assert settings['split_ranges'] == {name: list(span) for name, span in capture.SPLITS.items()}
    assert settings['position_axes'] == ['method_or_policy', 'document', 'position']
    assert manifest['files']['access.json'] == manifest['access_sha256']
    for name, digest in manifest['code'].items():
        assert manifest['files']['src/' + Path(name).name] == digest
    for name, digest in settings['arrays'].items():
        assert manifest['files'][name] == digest
    assert u.sha(path) == sha
    return root, manifest, dict(path=str(path), sha256=sha)


def history_sites(u, root, manifest, tag, coords, words, ranks, ce, candidates, thresholds):
    name = f'{tag}/test_positions.npz'
    digest = manifest['settings']['arrays'][name]
    path = route.report.member(root, manifest, name)
    assert path.resolve() == root.resolve() / name and u.sha(path) == digest == manifest['files'][name]
    with np.load(path, allow_pickle=False) as saved:
        for key, expected in dict(**coords, methods=history.METHODS, policies=history.ACTIONS).items():
            actual = saved[key]
            assert actual.dtype == np.asarray(expected).dtype, key
            np.testing.assert_array_equal(actual, expected, err_msg=key)
        assert set(saved.files) == {*coords, 'methods', 'policies', 'actions', 'switched', 'hurt',
                                    'recommended', 'confidence', 'donor', 'support', 'same_input'}
        method_fields = ('recommended', 'confidence', 'donor', 'support', 'same_input')
        fields = {key: saved[key] for key in method_fields}
        actions, switched = saved['actions'], saved['switched']
    assert actions.shape == switched.shape == (len(history.ACTIONS), *words.shape)
    assert actions.dtype == np.uint8 and switched.dtype == np.bool_ and (actions <= 2).all()
    np.testing.assert_array_equal(switched, actions != 0)
    for key, dtype in zip(method_fields, (np.uint8, np.float64, np.int16, np.uint16, np.bool_), strict=True):
        assert fields[key].shape == (len(history.METHODS), *words.shape) and fields[key].dtype == dtype, key
    recent = history.METHODS.index('recent_same')
    np.testing.assert_array_equal(fields['donor'][recent], candidates['donors'][0])
    np.testing.assert_array_equal(fields['support'][recent], candidates['support'])
    records = {}
    for anchor in ANCHORS:
        view = anchor.removesuffix('_tuned')
        m, p = history.METHODS.index(view), history.ACTIONS.index(anchor)
        record = {key: fields[key][m] for key in method_fields}
        donor = record['donor']
        supported = record['support'] > 0
        np.testing.assert_array_equal(record['support'], candidates['ordered_support'])
        assert (donor[~supported] == -1).all() and np.isneginf(record['confidence'][~supported]).all()
        docs, query = np.nonzero(supported)
        prior = donor[docs, query]
        assert ((0 <= prior) & (prior < query)).all() and np.isfinite(record['confidence'][supported]).all()
        np.testing.assert_array_equal(ranks[docs, query, :2], ranks[docs, prior, :2])
        same_input = np.zeros_like(supported)
        same_input[docs, query] = words[docs, query] == words[docs, prior]
        np.testing.assert_array_equal(record['same_input'], same_input)
        recommendation = history.transport(torch.from_numpy(ranks.copy()), torch.from_numpy(ce.copy()),
                                           torch.from_numpy(donor.astype(np.int64)))
        np.testing.assert_array_equal(record['recommended'], recommendation.numpy())
        np.testing.assert_array_equal(actions[p], history.apply_threshold(record, thresholds[view]))
        np.testing.assert_array_equal(actions[history.ACTIONS.index(view + '_all')], record['recommended'])
        records[anchor] = dict(action=actions[p], donor=donor, same_input=same_input, confidence=record['confidence'])
    return records, digest


def frozen_decisions(record, candidates):
    f10 = record['action']
    same = (f10 != 0) & record['same_input']
    recent = candidates['choices'][0]
    assert (candidates['support'][same] > 0).all()
    different_donor = record['donor'] != candidates['donors'][0]
    multiple = same & (candidates['support'] >= 2)
    sites = np.stack((same, multiple, multiple & different_donor))
    choices = np.stack((np.zeros_like(f10), f10, 3 - f10, np.full_like(f10, UNIFORM),
                        np.ones_like(f10), np.full_like(f10, 2), *candidates['choices']))
    actions = np.where(sites[:, None], choices[None], 0)
    assert (actions[:, 0] == 0).all()
    np.testing.assert_array_equal(actions[:, 1:] != 0, np.broadcast_to(sites[:, None], actions[:, 1:].shape))
    flags = np.stack((sites, sites & (candidates['support'] >= 2), sites & different_donor, sites & (f10 != recent)), axis=1)
    return sites, actions, flags


def score(values, masks, sites, actions, flags):
    """Keep original bucket totals and separate denominators for the fixed sites."""
    counts = np.stack([masks[key].sum(-1) for key in nr.BUCKETS], axis=-1)
    site_counts = nr.document_sums(sites, masks).astype(np.int64)
    site_stats = nr.document_sums(flags, masks).astype(np.int64)
    native = values[..., 0, :]
    uniform_value = .5 * (values[..., 1, :] + values[..., 2, :])
    worse = values[..., 1:, 0] > native[..., 0, None]
    sums, placement = [], []
    for site, block in zip(sites, actions, strict=True):
        by_policy, diagnostics = [], []
        for policy, action in zip(POLICIES, block, strict=True):
            switched = action != 0
            if policy == 'uniform':
                selected = np.where(site[..., None], uniform_value, native)
                hurt = site * worse.mean(-1)
                agree = .5 * site
            else:
                selected = np.take_along_axis(values, action[..., None, None], axis=-2).squeeze(-2)
                hurt = switched & (selected[..., 0] > native[..., 0])
                agree = site & (action == block[POLICIES.index('f10')])
            within = {bucket: mask & site for bucket, mask in masks.items()}
            metric_first = np.moveaxis(selected, -1, 0)
            by_policy.append(np.stack([nr.document_sums(metric_first, group).transpose(1, 0, 2)
                                       for group in (masks, within)]))
            diagnostics.append(nr.document_sums(np.stack((switched, hurt, agree)), masks))
        sums.append(np.stack(by_policy))
        placement.append(np.stack(diagnostics))
    return np.stack(sums), np.stack(placement), site_stats, np.stack((np.broadcast_to(counts, site_counts.shape), site_counts), axis=1)


def summary_rows(label, sums, placement, site_stats, counts, n_models):
    totals, stats, denoms = sums.sum(axis=4), site_stats.sum(axis=3), counts.sum(axis=3)
    pos = placement.sum(axis=-2)
    for a, anchor in enumerate(ANCHORS):
        for s, scope in enumerate(SCOPES):
            for p, policy in enumerate(POLICIES):
                for k, population in enumerate(POPULATIONS):
                    for b, bucket in enumerate(nr.BUCKETS):
                        n = int(denoms[a, s, k, b])
                        support = int(stats[a, s, 0, b])
                        row = dict(**label, anchor=anchor, scope=scope, policy=policy, population=population,
                                   bucket=bucket, n=n, n_models=n_models, n_sites=support,
                                   **{name: int(stats[a, s, i, b]) for i, name in enumerate(SITE_FIELDS) if i})
                        row.update({name: float(pos[a, s, p, j, b]) for j, name in enumerate(PLACEMENT)})
                        row['agreement_on_sites'] = row['agree_f10'] / support if support else None
                        for m, metric in enumerate(mass.METRICS):
                            total = float(totals[a, s, p, k, m, b])
                            row[metric + '_sum'] = total
                            row[metric] = total / n if n else None
                        yield row


def paired_rows(sums, counts, *, draws=nr.DRAWS):
    pairs = tuple(dict.fromkeys([*((p, 'native') for p in POLICIES[1:]),
                                *(('f10', p) for p in POLICIES if p != 'f10')]))
    models = len(sums)
    for a, anchor in enumerate(ANCHORS):
        for s, scope in enumerate(SCOPES):
            for k, population in enumerate(POPULATIONS):
                panel = sums[:, a, s, :, k]
                # Site masks differ by model. Sum model-position counts and use the
                # same document multiplicities for every model in numerator and denominator.
                denominator = counts[:, a, s, k].sum(axis=0)
                pending = iter(pairs)
                while batch := list(islice(pending, 4)):
                    delta = np.concatenate([panel[:, POLICIES.index(p)] - panel[:, POLICIES.index(r)]
                                            for p, r in batch], axis=2)
                    keys = (dict(anchor=anchor, scope=scope, population=population, policy=p, reference=r,
                                 metric=metric, bucket=bucket)
                            for p, r in batch for metric in mass.METRICS for bucket in nr.BUCKETS)
                    stats = nr.bootstrap(models * delta, denominator, seed=f.SEED, draws=draws)
                    yield from (dict(**key, **stat) for key, stat in zip(keys, stats, strict=True))


def run(name, tags, history_tag, prior_tag, threads):
    import universal as u

    names = (name, history_tag, prior_tag, *tags)
    assert len(set(names)) == len(names) and all(tag.isidentifier() and tag != 'pooled' for tag in names)
    assert len(tags) == 4 and set(tags) == set(mass.v.d.anchor.TAGS)
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (*capture.nt.ASSETS, capture.sae_collect.EXTRA_CORPUS)
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    code = o.snapshot_sources(u, out)
    modules = (history, mass, mass.review_mass, mass.v, mass.v.d, mass.v.d.anchor, mass.v.teacher,
               mass.v.teacher.allocation, f, sys.modules['v06_cost'])
    for path in (Path(__file__).resolve(), *(Path(m.__file__).resolve() for m in modules), u.REPO / 'tools/check_assets.py'):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    prior_root, prior, prior_binding = history.archive_input(u, prior_tag, tags)
    history_root, archive, history_binding = open_history(u, history_tag, tags, prior, prior_binding)
    verification_path = route.report.member(history_root, archive, 'verification.json')
    assert u.sha(verification_path) == archive['files']['verification.json']
    verified = u.read(verification_path)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    checked, sources, audits = {}, {}, {}
    captures, fingerprints, lms = set(), set(), set()
    results, model_rows = [], []
    test = mass.TEST
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for tag in tags:
            source, arrays, rank_ce, identity = f.open_run(u, tag, checked)
            assert identity == archive['sources'][tag] == prior['sources'][tag]
            assert source['spans']['test'] == test and source['split_hashes'] == archive['settings']['split_hashes']
            assert source['split_hashes']['test'] == prior['settings']['split_sha256']
            mass.v.teacher.allocation.check_splits(source)
            pools, vocab = o.verified_pools(u, source, checked)
            provenance = source['provenance']
            capture_name = Path(provenance['path']).parent.name
            fingerprint, lm = (provenance['source'][key] for key in ('fingerprint', 'lm'))
            assert capture_name not in captures and fingerprint not in fingerprints and lm not in lms
            captures.add(capture_name)
            fingerprints.add(fingerprint)
            lms.add(lm)
            source_audit = verified[tag]
            assert source_audit['prefix_audit_passed'] is True and source_audit['model_sha256'] == fingerprint
            assert source_audit['test_metrics_sha256'] == prior['files'][f'{tag}/test_metrics.npz']
            docs = {key: value[test] for key, value in source['docs'].items()}
            if not sources:
                reference = docs
            else:
                for key, expected in reference.items():
                    assert docs[key].dtype == expected.dtype, key
                    np.testing.assert_array_equal(docs[key], expected, err_msg=key)
            sources[tag] = identity
            coords = {key: docs[key] for key in ('line', 'index')}
            masks = {key: docs[key] for key in nr.BUCKETS}
            counts = np.stack([mask.sum(-1) for mask in masks.values()], axis=-1)
            words, ids = pools['test']
            np.testing.assert_array_equal(ids, coords['index'])
            ranks, ce = arrays['ranks'][test], rank_ce[test, ..., :len(mass.PAIRS)]
            retrieval, seconds = retrieve(words[:, :-1], ranks, ce)
            records, positions_sha = history_sites(u, history_root, archive, tag, coords, words[:, :-1], ranks,
                                                  ce, retrieval, source_audit['thresholds'])
            decisions = [frozen_decisions(records[anchor], retrieval) for anchor in ANCHORS]
            group_root = u.ROOT / capture.sae_collect.EXTRA_CORPUS
            group_sha = checked[str(group_root)]['files']['groups.npy']
            assert u.sha(group_root / 'groups.npy') == group_sha == source_audit['groups_sha256']
            groups = np.load(group_root / 'groups.npy', mmap_mode='r', allow_pickle=False)
            assert groups.shape == (vocab,)
            target_groups = groups[words[:, 1:]]
            values, _, checks = history.archived_metrics(prior_root, prior, tag, coords, masks, counts, ranks,
                                                         arrays['feature_current'][test], target_groups, ce)
            started = perf_counter()
            result = tuple(np.stack(items) for items in zip(*(score(values, masks, *d) for d in decisions), strict=True))
            scoring_seconds = perf_counter() - started
            results.append(result)
            label = dict(run=tag, capture=capture_name, lm=lm)
            model_rows.extend(summary_rows(label, *result, 1))
            dest = out / tag
            dest.mkdir()
            np.savez_compressed(dest / 'test_positions.npz', **coords, ranks=ranks, rank_pairs=mass.PAIRS,
                                anchors=ANCHORS, scopes=SCOPES, policies=POLICIES, donor_rules=DONOR_RULES,
                                sites=np.stack([d[0] for d in decisions]), actions=np.stack([d[1] for d in decisions]),
                                f10_action=np.stack([records[a]['action'] for a in ANCHORS]),
                                f10_donor=np.stack([records[a]['donor'] for a in ANCHORS]),
                                f10_same_input=np.stack([records[a]['same_input'] for a in ANCHORS]),
                                f10_confidence=np.stack([records[a]['confidence'] for a in ANCHORS]), **retrieval)
            np.savez_compressed(dest / 'document_sums.npz', **coords, anchors=ANCHORS, scopes=SCOPES,
                                policies=POLICIES, populations=POPULATIONS, buckets=nr.BUCKETS, metrics=mass.METRICS,
                                placement_fields=PLACEMENT, site_fields=SITE_FIELDS, sums=result[0], placement=result[1],
                                site_stats=result[2], counts=result[3])
            positions, length = words.shape[0], ranks.shape[1]
            audits[tag] = dict(**label, fingerprint=fingerprint, history_positions_sha256=positions_sha,
                               prior_values_sha256=prior['files'][f'{tag}/test_metrics.npz'], groups_sha256=group_sha,
                               prefix_audit_passed=True, prior_values=checks, retrieval_seconds_including_audit=seconds,
                               scoring_seconds=scoring_seconds, evaluated_documents=positions,
                               token_equality_cells=int(positions * length**2),
                               eligible_donor_pairs=int(retrieval['support'].sum()),
                               retrieval_payload_bytes=sum(v.nbytes for v in retrieval.values()),
                               archived_rank_ce_bytes=ce.nbytes, executed_model_forward_mac=0,
                               eager_extra_vocab_head_mac=2 * positions * length * mass.v.DIM * vocab)
            history.write_model_complete(progress, tag)
            del source, arrays, rank_ce, ce, values, retrieval, records, decisions
    assert captures == set(o.CAPTURES) and checked == archive['upstream'] == prior['upstream']
    sums, placement, site_stats, counts = (np.stack(items) for items in zip(*results, strict=True))
    pooled = summary_rows(dict(run='pooled', capture='pooled', lm='pooled'), sums.sum(0), placement.sum(0),
                          site_stats.sum(0), counts.sum(0), len(tags))
    for filename, rows in (('model_summary', model_rows), ('pooled', list(pooled)), ('paired', list(paired_rows(sums, counts)))):
        nr.write_csv(out / f'{filename}.csv', rows)
    u.save(out / 'verification.json', audits)
    output_arrays = {path.relative_to(out).as_posix(): u.sha(path) for path in sorted(out.glob('*/*.npz'))}
    settings = dict(command=[sys.executable, *sys.argv], runs=tags, history=history_binding, prior=prior_binding,
                    split_ranges=capture.SPLITS, split_hashes=archive['settings']['split_hashes'], device='cpu', threads=threads,
                    numpy=np.__version__, torch=str(torch.__version__), python=sys.version, arrays=output_arrays,
                    anchors=ANCHORS, primary='X_tuned', scopes=SCOPES, policies=POLICIES, populations=POPULATIONS,
                    rank_pairs=mass.PAIRS, metrics=mass.METRICS, buckets=nr.BUCKETS,
                    sites='Use archived F10 tuned swaps whose donor shares input token and ordered physical top two. Multiple requires at least two causal same-word donors. Multiple different additionally requires F10 donor different from the most recent.',
                    choices='Every nonnative policy swaps at every selected site. Donor CE ties choose donor rank 3 and donor selection ties choose the latest position. Suffix matches consecutive known input tokens and may overlap. Vote totals are by physical expert, with query rank 3 winning ties.',
                    action_codes=['native', 'rank3', 'rank4', 'uniform_expected'],
                    scoring='Use archived F09 metrics. Uniform averages the two candidate outcomes and the corresponding indicator values. Hurt means higher total NLL than native. Agreement is evaluated on sites.',
                    bootstrap=dict(seed=f.SEED, draws=nr.DRAWS, unit='shared paired documents, fixed models',
                                   denominator='Sum sampled model-position counts. Site support may differ by model.', sign='policy minus reference'),
                    accounting='Dense token-equality cells exclude the prefix audit. Time covers retrieval and prefix audit separately from scoring. Eager hypothetical head cost assumes native CE is available and evaluates both alternate outcomes at every position. No model forward is executed.',
                    axes=dict(actions=['anchor', 'scope', 'policy', 'document', 'position'],
                              sums=['anchor', 'scope', 'policy', 'population', 'document', 'metric', 'bucket'],
                              counts=['anchor', 'scope', 'population', 'document', 'bucket']))
    u.save(out / 'settings.json', settings)
    for binding in (history_binding, prior_binding, prior['baseline'], prior['teacher'], prior['direction']):
        mass.verify_binding(u, binding)
    for identity in sources.values():
        for binding in (identity, identity['source'], identity['source']['source']):
            mass.verify_binding(u, binding)
    nr.verify_upstream(u, checked, {})
    assert u.sha(receipt) == access
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_ffn_same', sources=sources, upstream=checked, history=history_binding,
                     prior=prior_binding, code=code, access_sha256=access, settings=settings))
    sealed = u.read(out / 'manifest.json')['files']
    assert all(sealed[key] == digest for key, digest in output_arrays.items())
    u.check_files(out, sealed)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--history', required=True)
    parser.add_argument('--prior', required=True)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.history, args.prior, args.threads)


if __name__ == '__main__':
    main()
