"""Transfer observed FFN swap outcomes to later positions in the same text."""
import argparse
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import ffn_mass as mass


f, o, nr, capture, route = mass.f, mass.o, mass.nr, mass.capture, mass.v.route
VIEWS = ('X', 'R', 'H', 'C', 'D', 'Z')
DIFFERENT = ('X', 'H', 'D', 'Z')
METHODS = ('recent', 'recent_same', *VIEWS, *(view + '_different' for view in DIFFERENT))
QUANTILES = (0., .5, .9, .99)
ACTIONS = tuple(f'{method}_{mode}' for mode in ('tuned', 'all') for method in METHODS)
PLACEBOS = tuple(policy + '_placebo' for policy in ACTIONS)
POLICIES = ('native', *ACTIONS, *PLACEBOS)
PLACEMENT = ('switched', 'hurt')
BATCH = 4


def donors(ranks, words, features):
    """Return scores, donor positions and support, using only causal inputs."""
    position = torch.arange(words.shape[1], device=words.device)
    distance = position[:, None] - position
    past = distance > 0
    top = ranks[..., :2]
    eligible = past & (top[:, :, None] == top[:, None, :]).all(-1)
    same = words[:, :, None] == words[:, None, :]
    all_support = eligible.sum(-1)
    same_support = (eligible & same).sum(-1)

    def select(score, mask, support):
        # Reverse the donor axis so a score tie selects the latest position.
        confidence, offset = score.masked_fill(~mask, -torch.inf).flip(-1).max(-1)
        index = (len(position) - 1 - offset).masked_fill(support == 0, -1)
        assert ((index < position) & ((index >= 0) == (support > 0))).all()
        return confidence, index, support

    yield 'recent', select(-distance.double(), eligible, all_support)
    yield 'recent_same', select(-distance.double(), eligible & same, same_support)
    for view, x in features:
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        unit = x / norm.masked_fill(norm == 0, 1.)
        cosine = unit @ unit.transpose(-1, -2)
        yield view, select(cosine, eligible, all_support)
        if view in DIFFERENT:
            mask = eligible & ~same
            yield view + '_different', select(cosine, mask, all_support - same_support)


def transport(ranks, ce, index):
    """Translate the observed donor's best partner ID into the query rank."""
    doc, position = (axis.expand_as(index) for axis in (
        torch.arange(len(index), device=index.device)[:, None],
        torch.arange(index.shape[-1], device=index.device)))
    supported = index >= 0
    assert (index[supported] < position[supported]).all()
    doc, donor = doc[supported], index[supported]
    # Argmin selects the native template on a tie and otherwise the first rank.
    partner_rank = ce[doc, donor].argmin(-1) + 1
    partner = ranks[doc, donor, partner_rank]
    match = ranks[..., 1:][supported] == partner[:, None]
    assert (match.sum(-1) == 1).all()
    action = torch.zeros_like(index, dtype=torch.uint8)
    action[supported] = match.long().argmax(-1).to(torch.uint8)
    return action


def recommendations(ranks, words, ce, features, *, audit_prefix=False):
    """Perturb the current unknown answer and suffix in the first batch audit."""
    chosen = {}
    if audit_prefix:
        stop = words.shape[1] // 2
        altered_words, altered_ranks, altered_ce = words.clone(), ranks.clone(), ce.clone()
        altered_words[:, stop:] += 1
        altered_ranks[:, stop:] = (altered_ranks[:, stop:] + 1) % f.EXPERTS
        altered_ce[:, stop - 1:] = altered_ce[:, stop - 1:].flip(-1) + 1

        def changed_features():
            for view, feature in features():
                feature[:, stop:] = feature[:, stop:].flip(-1) + 1
                yield view, feature

        other = donors(altered_ranks, altered_words, changed_features())
    for method, (score, index, support) in donors(ranks, words, features()):
        action = transport(ranks, ce, index)
        same_input = (index >= 0) & (words.gather(-1, index.masked_fill(index < 0, 0)) == words)
        if audit_prefix:
            name, (other_score, other_index, other_support) = next(other)
            assert name == method
            other_action = transport(altered_ranks, altered_ce, other_index)
            for left, right in zip((score, index, support, action),
                                   (other_score, other_index, other_support, other_action), strict=True):
                torch.testing.assert_close(left[:, :stop], right[:, :stop], atol=0, rtol=0)
        chosen[method] = dict(recommended=action.cpu().numpy(), confidence=score.cpu().numpy(),
                              donor=index.cpu().numpy().astype(np.int16),
                              support=support.cpu().numpy().astype(np.uint16), same_input=same_input.cpu().numpy())
    return chosen


def apply_threshold(record, threshold):
    request = record['recommended']
    if threshold is None:
        return np.zeros_like(request)
    return np.where((request != 0) & (record['confidence'] >= threshold), request, 0)


def select_ce(ce, actions):
    return np.take_along_axis(ce, actions[..., None], axis=-1)[..., 0]


def tune_threshold(record, ce):
    request = record['recommended'] != 0
    scores = record['confidence'][request]
    has_support = bool(np.any(record['support']))
    thresholds = np.quantile(scores, QUANTILES, method='higher').tolist() if scores.size else [None] * len(QUANTILES)
    candidates = []
    for quantile, threshold in zip((None, *QUANTILES), (None, *thresholds), strict=True):
        abstain = quantile is None
        available = abstain or threshold is not None
        action = apply_threshold(record, threshold)
        selected = select_ce(ce, action)
        candidates.append(dict(quantile=quantile, threshold=threshold, abstain=abstain, available=available,
                               positions=ce[..., 0].size, supported=int(np.count_nonzero(record['support'])),
                               recommended_switches=int(scores.size), switched=int(np.count_nonzero(action)),
                               hurt=int(np.count_nonzero(selected > ce[..., 0])),
                               ce_sum=float(selected.sum(dtype=np.float64)) if available else None,
                               status='no_support' if not has_support else 'no_switch_requests' if not scores.size else 'ok'))
    best = min((i for i, row in enumerate(candidates) if row['available']),
               key=lambda i: (candidates[i]['ce_sum'], i != 0,
                              -candidates[i]['threshold'] if i else 0, i))
    for i, row in enumerate(candidates):
        row['selected'] = i == best
    return candidates[best]['threshold'], candidates


def retrieve(source, arrays, span, words, ce, device):
    records = {method: {} for method in METHODS}
    started = perf_counter()
    width = dict(X=arrays['feature_ffn'].shape[-1], R=arrays['feature_current'].shape[-1],
                 **{view: source['widths'][route.VIEWS[view]] for view in 'HCDZ'})
    n_docs, length = words.shape
    for lo in range(span.start, span.stop, BATCH):
        part = slice(lo, min(lo + BATCH, span.stop))
        local = mass.v.local_part(part, span)
        rank = torch.tensor(arrays['ranks'][part], device=device, dtype=torch.long)
        x = capture.nt.ids(words[local], device)
        archived = torch.as_tensor(ce[local], device=device)

        def features():
            for view in VIEWS:
                if view in ('X', 'R'):
                    key = 'feature_ffn' if view == 'X' else 'feature_current'
                    value = torch.tensor(arrays[key][part], device=device, dtype=torch.float64)
                else:
                    value = route.feature_batch(source['arrays'], source['widths'], view, part, device)
                yield view, value.reshape(*x.shape, width[view])

        for method, record in recommendations(rank, x, archived, features, audit_prefix=lo == span.start).items():
            fields = records[method]
            for key, value in record.items():
                if lo == span.start:
                    fields[key] = np.empty(words.shape, dtype=value.dtype)
                fields[key][local] = value
    positions = words.size
    accounting = dict(seconds_including_transfer_and_prefix_audit=perf_counter() - started,
                      prefix_audit_positions=min(n_docs, BATCH) * (length // 2),
                      ordered_past_pairs=n_docs * length * (length - 1) // 2,
                      dense_similarity_mac={view: n_docs * length**2 * dim for view, dim in width.items()},
                      dense_normalized_feature_bytes_per_full_segment={view: length * dim * 8 for view, dim in width.items()},
                      input_rank_ce_bytes_per_segment=words[0].nbytes + arrays['ranks'][span.start].nbytes + ce[0].nbytes,
                      retrieval_payload_bytes=sum(value.nbytes for fields in records.values() for value in fields.values()),
                      positions=positions)
    return records, accounting


def archive_input(u, tag, tags):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_ffn_mass'
    u.check_files(root, manifest['files'])
    assert u.sha(path) == digest
    settings = u.read(root / 'settings.json')
    assert settings == manifest['settings']
    assert set(settings['runs']) == manifest['sources'].keys() == set(tags) and len(settings['runs']) == len(tags)
    assert settings['split'] == 'test' and settings['split_range'] == list(capture.SPLITS['test'])
    assert settings['metrics'] == list(mass.METRICS) and settings['rank_pairs'] == [list(pair) for pair in mass.PAIRS]
    assert settings['metric_axes'] == ['document', 'position', 'rank_pair', 'metric']
    assert settings['policies'] == list(mass.POLICIES)
    placebo = settings['placebo']
    assert (placebo['draws'], placebo['seed'], placebo['quantiles'], placebo['possible_bins']) == (
        mass.PERMUTATIONS, f.SEED, list(mass.QUARTILES), mass.N_BINS)
    assert placebo['counts_axes'] == ['placebo_policy', 'document', 'position', 'rank_pair']
    assert manifest['files']['access.json'] == manifest['access_sha256']
    assert settings['arrays'].keys() == {f'{run}/test_metrics.npz' for run in tags}
    for name, sha in settings['arrays'].items():
        assert manifest['files'][name] == sha
    for name, sha in manifest['code'].items():
        assert manifest['files']['src/' + Path(name).name] == sha
    return root, manifest, dict(path=str(path), sha256=digest)


def archived_metrics(root, manifest, tag, coords, masks, counts, ranks, scores, target_groups, ce):
    path = route.report.member(root, manifest, f'{tag}/test_metrics.npz')
    bins = mass.strata(scores, ranks)
    expected = dict(**coords, ranks=ranks, counts=counts, target_group=target_groups, strata=bins,
                    rank_pairs=mass.PAIRS, rank_orders=mass.ORDERS, buckets=nr.BUCKETS, metrics=mass.METRICS,
                    action_policies=mass.ORIGINAL, placebo_policies=mass.PLACEBOS, policies=mass.POLICIES)
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == expected.keys() | {'actions', 'placebo_counts', 'values', 'document_sums'}
        for key, value in expected.items():
            assert saved[key].dtype == np.asarray(value).dtype, key
            np.testing.assert_array_equal(saved[key], value, err_msg=key)
        values, stored_bins = saved['values'], saved['strata']
        assert values.dtype == np.float64 and values.shape == (*ce.shape, len(mass.METRICS))
        decomposition = mass.check_additivity(values)
        error = np.abs(values[..., 0] - ce).max(axis=(0, 1))
        assert (error <= o.CE_ATOL).all()
        hits = values[..., mass.METRICS.index('within_acc')]
        assert ((hits == 0) | (hits == 1)).all()
        assert not saved['actions'][mass.ORIGINAL.index('native')].any()
        native = nr.document_sums(values[..., 0, :].transpose(2, 0, 1), masks).transpose(1, 0, 2)
        np.testing.assert_array_equal(native, saved['document_sums'][mass.POLICIES.index('native')])
    return values, stored_bins, dict(max_decomposition_error=decomposition, max_rank_ce_error=error.tolist())


def score_documents(values, masks, *, actions=None, weights=None):
    """Reduce outcomes and placement over the original bucket denominators."""
    native = values[..., :1, 0]
    if weights is None:
        selected = np.take_along_axis(values, actions[..., None, None], axis=-2).squeeze(-2)
        switched = actions != 0
        hurt = switched & (selected[..., 0] > native[..., 0])
    else:
        probability = weights / mass.PERMUTATIONS
        selected = (values * probability[..., None]).sum(-2)
        switched = probability[..., 1:].sum(-1)
        hurt = (probability * (values[..., 0] > native)).sum(-1)
    sums = nr.document_sums(selected.transpose(2, 0, 1), masks).transpose(1, 0, 2)
    placement = nr.document_sums(np.stack((switched, hurt)), masks).transpose(1, 0, 2)
    return sums, placement


def test_results(values, masks, bins, actions, dest):
    native = np.zeros(bins.shape, dtype=np.uint8)
    measured = [score_documents(values, masks, actions=action) for action in (native, *actions)]
    placebo, audit = [], {}
    for start in range(0, len(actions), 2):
        block = slice(start, start + 2)
        # The fixed seed and identical strata reproduce the same donor draws for every block.
        weights, detail = mass.matched_counts(bins, actions[block])
        for policy, weight, overlap in zip(PLACEBOS[block], weights, detail['mean_same_action'], strict=True):
            placebo.append(score_documents(values, masks, weights=weight))
            audit[policy] = overlap
            np.savez_compressed(dest / f'{policy}.npz', counts=weight.astype(np.uint8))
    detail['mean_same_action'] = audit
    sums, placement = zip(*measured, *placebo, strict=True)
    return np.stack(sums), np.stack(placement), detail


def summary_rows(label, sums, placement, counts, models):
    metrics, positions = sums.sum(1), placement.sum(1)
    for i, policy in enumerate(POLICIES):
        for j, bucket in enumerate(nr.BUCKETS):
            n = int(counts[:, j].sum())
            denominator = models * n
            row = dict(**label, policy=policy, bucket=bucket, n=n, n_models=models,
                       model_token_count=denominator, documents=int(np.count_nonzero(counts[:, j])),
                       nondeployable=policy in PLACEBOS)
            for name, total, ref in zip(mass.METRICS, metrics[i, :, j], metrics[0, :, j], strict=True):
                row[name + '_sum'] = float(total)
                row[name] = float(total / denominator) if denominator else None
                row['delta_vs_native_' + name] = float((total - ref) / denominator) if denominator else None
            row.update(zip(PLACEMENT, map(float, positions[i, :, j]), strict=True))
            yield row


def paired_rows(sums, counts, *, draws=nr.DRAWS):
    comparisons = [(policy, 'native') for policy in POLICIES[1:]]
    comparisons.extend(zip(ACTIONS, PLACEBOS, strict=True))
    for mode in ('tuned', 'all'):
        for method in METHODS:
            if method != 'X':
                comparisons.append((f'X_{mode}', f'{method}_{mode}'))
        comparisons.extend((f'D_{mode}', f'{view}_{mode}') for view in ('Z', 'H', 'C'))
        comparisons.extend((f'X_different_{mode}', f'{view}_different_{mode}') for view in ('D', 'H', 'Z'))
        comparisons.extend((f'D_different_{mode}', f'{view}_different_{mode}') for view in ('H', 'Z'))
    pending = iter(comparisons)
    while batch := list(islice(pending, 4)):
        delta = np.concatenate([sums[:, POLICIES.index(a)] - sums[:, POLICIES.index(b)] for a, b in batch], axis=2)
        keys = (dict(policy=a, reference=b, metric=metric, bucket=bucket)
                for a, b in batch for metric in mass.METRICS for bucket in nr.BUCKETS)
        yield from (dict(**key, **stat) for key, stat in
                    zip(keys, nr.bootstrap(delta, counts, seed=f.SEED, draws=draws), strict=True))


def save_positions(path, coords, records, actions, policies, ce):
    selected = np.stack([select_ce(ce, action) for action in actions])
    np.savez_compressed(path, **coords, methods=METHODS, policies=policies, actions=actions,
                        switched=actions != 0, hurt=(actions != 0) & (selected > ce[..., 0]),
                        **{key: np.stack([records[method][key] for method in METHODS])
                           for key in records[METHODS[0]]})


def write_model_complete(progress, tag):
    progress.write(json.dumps(dict(run=tag, event='model_complete')) + '\n')


def run(name, tags, prior, device_name='cpu', threads=1):
    import universal as u

    names = (name, prior, *tags)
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
    modules = (mass, mass.review_mass, mass.v, mass.v.d, mass.v.d.anchor, mass.v.teacher,
               mass.v.teacher.allocation, f, sys.modules['v06_cost'])
    for path in (Path(__file__).resolve(), *(Path(m.__file__).resolve() for m in modules), u.REPO / 'tools/check_assets.py'):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    root, archive, prior_binding = archive_input(u, prior, tags)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device(device_name)
    if device.type == 'cuda':
        assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
        torch.cuda.set_device(device)
        device = torch.device('cuda', torch.cuda.current_device())
        torch.backends.cuda.matmul.allow_tf32 = False
    checked, sources, audits = {}, {}, {}
    captures, fingerprints, lms = set(), set(), set()
    results, placements, tuning, model_rows = [], [], [], []
    test, tune = mass.TEST, f.SPLITS['tune']
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for tag in tags:
            source, arrays, rank_ce, identity = f.open_run(u, tag, checked)
            assert identity == archive['sources'][tag]
            mass.v.teacher.allocation.check_splits(source)
            assert source['spans']['test'] == test and source['spans']['tune'] == tune
            assert source['split_hashes']['test'] == archive['settings']['split_sha256']
            pools, vocab = o.verified_pools(u, source, checked)
            provenance = source['provenance']
            capture_name = Path(provenance['path']).parent.name
            fingerprint, lm = (provenance['source'][key] for key in ('fingerprint', 'lm'))
            assert capture_name not in captures and fingerprint not in fingerprints and lm not in lms
            captures.add(capture_name)
            fingerprints.add(fingerprint)
            lms.add(lm)
            docs = source['docs']
            if not sources:
                reference, split_hashes = docs, source['split_hashes']
                masks = {bucket: docs[bucket][test] for bucket in nr.BUCKETS}
                counts = np.stack([mask.sum(-1) for mask in masks.values()], axis=-1)
            else:
                assert source['split_hashes'] == split_hashes
                for key, value in reference.items():
                    assert docs[key].dtype == value.dtype
                    np.testing.assert_array_equal(docs[key], value, err_msg=f'{tag}/{key}')
            sources[tag] = identity
            label = dict(run=tag, capture=capture_name, lm=lm)
            dest = out / tag
            dest.mkdir()
            ce = rank_ce[..., :len(mass.PAIRS)]
            tune_records, tune_cost = retrieve(source, arrays, tune, pools['tune'][0][:, :-1], ce[tune], device)
            thresholds = {}
            for method in METHODS:
                thresholds[method], candidates = tune_threshold(tune_records[method], ce[tune])
                tuning.extend(dict(**label, method=method, **row) for row in candidates)
            tune_coords = {key: docs[key][tune] for key in ('line', 'index')}
            tuned = np.stack([apply_threshold(tune_records[m], thresholds[m]) for m in METHODS])
            save_positions(dest / 'tune_positions.npz', tune_coords, tune_records, tuned, ACTIONS[:len(METHODS)], ce[tune])
            del tune_records, tuned
            test_words = pools['test'][0]
            records, test_cost = retrieve(source, arrays, test, test_words[:, :-1], ce[test], device)
            # The all-supported control uses no estimated TEST threshold.
            actions = np.stack([*[apply_threshold(records[m], thresholds[m]) for m in METHODS],
                                *[records[m]['recommended'] for m in METHODS]])
            coords = {key: docs[key][test] for key in ('line', 'index')}
            save_positions(dest / 'test_positions.npz', coords, records, actions, ACTIONS, ce[test])
            for cost in (tune_cost, test_cost):
                cost['counterfactual_extra_head_mac_eager'] = (len(mass.PAIRS) - 1) * cost['positions'] * mass.v.DIM * vocab
                cost['executed_extra_head_mac'] = 0
            extra = u.ROOT / capture.sae_collect.EXTRA_CORPUS
            group_path = extra / 'groups.npy'
            groups_sha = checked[str(extra)]['files']['groups.npy']
            assert u.sha(group_path) == groups_sha
            target_groups = np.load(group_path, mmap_mode='r', allow_pickle=False)[test_words[:, 1:]]
            np.testing.assert_array_equal(target_groups <= 1, masks['common'])
            values, bins, check = archived_metrics(root, archive, tag, coords, masks, counts, arrays['ranks'][test],
                                                    arrays['feature_current'][test], target_groups, ce[test])
            sums, placement, matching = test_results(values, masks, bins, actions, dest)
            np.savez_compressed(dest / 'document_sums.npz', **coords, counts=counts, strata=bins, policies=POLICIES,
                                metrics=mass.METRICS, buckets=nr.BUCKETS, placement_fields=PLACEMENT,
                                rank_pairs=mass.PAIRS, sums=sums, placement=placement)
            results.append(sums)
            placements.append(placement)
            model_rows.extend(summary_rows(label, sums, placement, counts, 1))
            audits[tag] = dict(**label, model_sha256=fingerprint, thresholds=thresholds, tune=tune_cost, test=test_cost,
                               matching=matching, groups_sha256=groups_sha, prior_values=check,
                               test_metrics_sha256=archive['settings']['arrays'][f'{tag}/test_metrics.npz'],
                               prefix_audit_passed=True)
            write_model_complete(progress, tag)
            del records, values, source, arrays, rank_ce, ce
        assert captures == set(o.CAPTURES) and checked == archive['upstream']
        sums = np.stack(results)
        pooled = list(summary_rows(dict(run='pooled', capture='pooled', lm='pooled'), sums.sum(0),
                                   np.stack(placements).sum(0), counts, len(tags)))
        for filename, rows in (('model_summary', model_rows), ('pooled', pooled), ('tune', tuning),
                               ('paired', list(paired_rows(sums, counts)))):
            nr.write_csv(out / f'{filename}.csv', rows)
    u.save(out / 'verification.json', audits)
    arrays = {path.relative_to(out).as_posix(): u.sha(path) for path in sorted(out.glob('*/*.npz'))}
    settings = dict(command=[sys.executable, *sys.argv], runs=tags, prior=prior_binding, split_ranges=capture.SPLITS,
                    split_hashes=split_hashes, arrays=arrays, methods=METHODS, policies=POLICIES,
                    rank_pairs=mass.PAIRS, metrics=mass.METRICS, quantiles=QUANTILES, batch_documents=BATCH,
                    device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                    threads=threads, deterministic=True, retrieval_dtype='float64', torch=str(torch.__version__),
                    numpy=np.__version__, python=sys.version, cuda=torch.version.cuda,
                    retrieval='Match ordered physical Top-2 and strictly earlier positions in the same segment. Cosine ties select the latest donor. Recent uses negative distance. Transport the donor partner by physical ID. Zero vectors have zero cosine. No donor uses position -1 and confidence -inf.',
                    selection='TUNE higher quantiles over supported switch requests. Minimize full TUNE rank CE, with abstain then higher threshold winning ties. Null selected threshold means abstain. All variants accept every recommended switch.',
                    scoring='TEST uses sealed F09 rank-pair values. Hurt counts switched tokens with higher full NLL. Placebo placement averages the corresponding event indicators over assignments.',
                    accounting='Dense similarity MACs count executed full document products before masks and exclude the prefix audit. Both exclusion settings share the product. Head MACs estimate two extra vocabulary projections per position if all three outcomes are collected eagerly and native is reused.',
                    position_axes=['method_or_policy', 'document', 'position'],
                    sums_axes=['policy', 'document', 'metric', 'bucket'],
                    placement_axes=['policy', 'document', 'placement_field', 'bucket'],
                    placebo=dict(draws=mass.PERMUTATIONS, seed=f.SEED, strata='sealed F09', counts_axes=['document', 'position', 'rank_pair']),
                    bootstrap=dict(seed=f.SEED, draws=nr.DRAWS, unit='paired document with fixed models', sign='policy minus reference'))
    u.save(out / 'settings.json', settings)
    for binding in (prior_binding, archive['baseline'], archive['teacher'], archive['direction']):
        mass.verify_binding(u, binding)
    for identity in sources.values():
        for binding in (identity, identity['source'], identity['source']['source']):
            mass.verify_binding(u, binding)
    nr.verify_upstream(u, checked, {})
    assert u.sha(receipt) == access
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_ffn_history', prior=prior_binding, sources=sources, upstream=checked,
                     code=code, access_sha256=access, settings=settings))
    sealed = u.read(out / 'manifest.json')['files']
    assert all(sealed[key] == digest for key, digest in arrays.items())
    u.check_files(out, sealed)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--prior', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.prior, args.device, args.threads)


if __name__ == '__main__':
    main()
