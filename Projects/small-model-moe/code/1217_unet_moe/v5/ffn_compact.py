"""Compare causal FFN donor scores using frozen native replay and archived outcomes."""
import argparse
from itertools import islice
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import ffn_history as history
import ffn_same as same
from ffn_vectors import dot, swap_vectors


mass, f, o, nr, capture, route = same.mass, same.f, same.o, same.nr, same.capture, same.route
RULES = ('suffix', 'recent', 'X', 'H')
SIGNALS = ('target', 'centered', 'grad', 'exact')
METHODS = tuple(f'{rule}_{signal}' for rule in RULES for signal in SIGNALS)
PRIMARY = 'suffix_target'
CONTROLS = ('suffix_target_rank3', 'suffix_target_flipped', 'suffix_target_uniform')
POLICIES = ('native', *METHODS, *(m + '_all' for m in METHODS), *same.ANCHORS, *CONTROLS)
METRICS = ('nll', 'within_nll')
N_TEST = 512 * 256
BATCH = history.BATCH
GPU_STAGES = ('native_prefix_and_dense_pair_contents', 'native_ce_and_ranks', 'swap_vectors',
              'target', 'centered', 'grad')


def target_terms(weight, target, z):
    rows, delta = weight[target].double(), z.double()
    return rows, delta, dot(rows, delta)


def centered_gain(rows, delta, mean):
    return dot(rows - mean, delta)


def gradient_gain(rows, delta, logits, weight):
    return dot(rows - logits.double().softmax(-1) @ weight, delta)


def exact_gain(ce):
    ce = ce.astype(np.float64)
    return ce[..., :1] - ce[..., 1:]


def donor_indices(words, ranks, cosine):
    pos = np.arange(words.shape[1])
    equal = words[:, :, None] == words[:, None, :]
    top = ranks[..., :2]
    ordered = (pos[:, None] > pos) & (top[:, :, None] == top[:, None, :]).all(-1)
    eligible = ordered & equal
    support = eligible.sum(-1).astype(np.uint16)
    donors = np.stack([same.latest_max(score, eligible, support > 0)
                       for score in (same.suffix_lengths(equal), pos, *cosine)])
    return donors, support, ordered.sum(-1).astype(np.uint16)


def recommend(ranks, donors, gains):
    """Gather only observed donor gains and transfer the chosen physical expert."""
    recommended = np.zeros((len(METHODS), *ranks.shape[:2]), dtype=np.uint8)
    confidence = np.zeros(recommended.shape, dtype=np.float64)
    for rule, indices in enumerate(donors):
        doc, query = np.nonzero(indices >= 0)
        prior = indices[doc, query]
        assert (prior < query).all()
        alternatives = gains[:, doc, prior]
        scores = np.concatenate((np.zeros((*alternatives.shape[:-1], 1)), alternatives), axis=-1)
        action = scores.argmax(-1)
        partner = ranks[doc, prior, 1 + action]
        match = ranks[doc, query, 1:] == partner[..., None]
        assert (match.sum(-1) == 1).all()
        block = slice(rule * len(SIGNALS), (rule + 1) * len(SIGNALS))
        recommended[block, doc, query] = match.argmax(-1)
        confidence[block, doc, query] = scores.max(-1)
    return recommended, confidence


def cosine_matrix(feature):
    norm = torch.linalg.vector_norm(feature, dim=-1, keepdim=True)
    unit = feature / norm.masked_fill(norm == 0, 1.)
    return (unit @ unit.transpose(-1, -2)).cpu().numpy()


def decisions(words, ranks, features, gains):
    donors, support, ordered_support = donor_indices(words, ranks, map(cosine_matrix, features))
    recommended, confidence = recommend(ranks, donors, gains)
    return dict(donors=donors, support=support, ordered_support=ordered_support,
                recommended=recommended, confidence=confidence)


def audit_prefix(words, ranks, features, gains, original, stop):
    changed_words, changed_ranks, changed_gains = words.copy(), ranks.copy(), gains.copy()
    changed_words[:, stop:] ^= 1
    changed_ranks[:, stop:] = np.roll(ranks[:, stop:], 1, axis=-1)
    changed_gains[:, :, stop - 1:] = -gains[:, :, stop - 1:, ::-1] + 1.
    changed_features = [torch.cat((feature[:, :stop], 1. - feature[:, stop:]), dim=1) for feature in features]
    changed = decisions(changed_words, changed_ranks, changed_features, changed_gains)
    for key, value in original.items():
        np.testing.assert_array_equal(changed[key][..., :stop], value[..., :stop], err_msg=key)


@torch.no_grad()
def native_batch(arm, tokens, weight, mean, mark):
    model = arm.model
    read = o.read_prefix(arm, tokens[:, :-1])
    mark()
    logits = read['logits']
    assert logits.dtype == model.lm_head.weight.dtype == torch.float32
    chosen = read['chosen']
    ranks = o.rank_order(read['feature_current'], chosen)
    pairs = o.pair_ids(chosen)
    targets = tokens[:, 1:]
    native = capture.nt.per_position_ce(logits, targets)
    mark()
    z = swap_vectors(read, ranks, model.final_norm)
    pair_bytes = read['pair_contents'].numel() * read['pair_contents'].element_size()
    del read
    mark()
    rows, delta, target = target_terms(weight, targets, z)
    mark()
    centered = centered_gain(rows, delta, mean)
    mark()
    grad = gradient_gain(rows, delta, logits, weight)
    mark()
    return ranks, pairs, native, torch.stack((target, centered, grad)), pair_bytes


def nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def replay_split(arm, source, arrays, words, ce, span, device, weight, mean):
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    clocks = np.zeros(len(GPU_STAGES))
    retrieval_seconds = exact_seconds = audit_seconds = 0.
    max_u7 = max_rank12 = 0.
    pair_peak = feature_peak = logits_bytes = 0
    blocks, gains_by_batch = [], []
    for lo in range(span.start, span.stop, BATCH):
        part = slice(lo, min(lo + BATCH, span.stop))
        local = mass.v.local_part(part, span)
        tokens = capture.nt.ids(words[local], device)
        events = iter(torch.cuda.Event(enable_timing=True) for _ in range(len(GPU_STAGES) + 1))
        marks = []

        def mark():
            event = next(events)
            event.record()
            marks.append(event)

        mark()
        ranks, pair, native, compact, pair_bytes = native_batch(arm, tokens, weight, mean, mark)
        marks[-1].synchronize()
        clocks += [a.elapsed_time(b) / 1000 for a, b in zip(marks[:-1], marks[1:], strict=True)]
        ranks = ranks.cpu().numpy()
        np.testing.assert_array_equal(ranks, arrays['ranks'][part])
        np.testing.assert_array_equal(pair.cpu(), arrays['native_pair'][part])
        native = native.cpu().numpy()
        max_u7 = max(max_u7, float(np.abs(native - source['arrays']['loss_native'][part]).max()))
        max_rank12 = max(max_rank12, float(np.abs(native - ce[local, :, 0]).max()))
        pair_peak = max(pair_peak, pair_bytes)
        logits_bytes = max(logits_bytes, tokens[:, 1:].numel() * weight.shape[0] * 4)
        tick = perf_counter()
        gains = np.concatenate((compact.cpu().numpy(), exact_gain(ce[local])[None]), axis=0)
        assert np.isfinite(gains).all()
        gains_by_batch.append(gains)
        exact_seconds += perf_counter() - tick

        tick = perf_counter()
        x = words[local, :-1]
        features = (torch.tensor(arrays['feature_ffn'][part], device=device, dtype=torch.float64).reshape(*x.shape, -1),
                    route.feature_batch(source['arrays'], source['widths'], 'H', part, device).reshape(*x.shape, -1))
        block = decisions(x, ranks, features, gains)
        blocks.append(block)
        feature_peak = max(feature_peak, sum(nbytes(feature) for feature in features))
        retrieval_seconds += perf_counter() - tick
        if lo == span.start:
            tick = perf_counter()
            stop = x.shape[1] // 2
            changed = tokens.clone()
            changed[:, stop:] = (changed[:, stop:] + 1) % arm.model.vocab
            other_ranks, other_pair, other_ce, other_gain, _ = native_batch(arm, changed, weight, mean, lambda: None)
            np.testing.assert_array_equal(other_ranks[:, :stop].cpu(), ranks[:, :stop])
            torch.testing.assert_close(other_pair[:, :stop], pair[:, :stop], atol=0, rtol=0)
            # Donor j's next token is visible to queries strictly after j.
            np.testing.assert_allclose(other_ce[:, :stop - 1].cpu(), native[:, :stop - 1], atol=o.CE_ATOL, rtol=0)
            torch.testing.assert_close(other_gain[:, :, :stop - 1], compact[:, :, :stop - 1], atol=mass.v.ATOL, rtol=0)
            audit_prefix(x, ranks, features, gains, block, stop)
            audit_seconds += perf_counter() - tick
        del compact, tokens, features

    assert max_u7 <= o.CE_ATOL and max_rank12 <= o.CE_ATOL, (max_u7, max_rank12)
    combined = {key: np.concatenate([block[key] for block in blocks], axis=-2) for key in blocks[0]}
    gains = np.concatenate(gains_by_batch, axis=1)
    docs, length = ce.shape[:2]
    positions = docs * length
    vocab, dim = weight.shape
    widths = dict(X=arrays['feature_ffn'].shape[-1], H=source['widths'][route.VIEWS['H']])
    audit = dict(positions=positions, batches=len(blocks), max_u7_ce_error=max_u7, max_rank12_ce_error=max_rank12,
                 gpu_seconds=dict(zip(GPU_STAGES, clocks.tolist(), strict=True)),
                 wall_seconds=perf_counter() - started, gain_transfer_and_exact_seconds=exact_seconds,
                 retrieval_seconds=retrieval_seconds, prefix_audit_seconds=audit_seconds,
                 prefix_audit_native_positions=min(docs, BATCH) * length,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved(device), pair_contents_batch_peak_bytes=pair_peak,
                 retrieval_feature_batch_peak_bytes=feature_peak, native_logits_batch_peak_bytes=logits_bytes,
                 gain_payload_bytes=gains.nbytes, retrieval_payload_bytes=sum(field.nbytes for field in combined.values()),
                 same_token_ordered_donor_edges=int(combined['support'].sum()),
                 dense_retrieval_cells=docs * length**2,
                 dense_cosine_mac={key: docs * length**2 * width for key, width in widths.items()},
                 native_top2_expert_positions=2 * positions, additional_dense_expert_positions=2 * positions,
                 additional_final_norm_positions=2 * positions, native_vocab_projection_rows=positions,
                 native_vocab_projection_mac=positions * dim * vocab, alternate_vocab_projection_rows=0,
                 alternate_vocab_projection_mac=0, eager_two_alternate_vocab_projection_mac=2 * positions * dim * vocab,
                 grad_vocab_to_hidden_rows=positions, grad_vocab_to_hidden_mac=positions * vocab * dim,
                 gain_dot_mac={key: 2 * positions * dim for key in SIGNALS[:-1]},
                 exact_archived_ce_bytes=ce.nbytes)
    return combined, gains, audit


def threshold_record(records, method):
    i = METHODS.index(method)
    return dict(recommended=records['recommended'][i], confidence=records['confidence'][i], support=records['support'])


def fixed_controls(primary):
    sites = primary != 0
    return dict(zip(CONTROLS, (sites.astype(np.uint8), np.where(sites, 3 - primary, 0).astype(np.uint8),
                               sites.astype(np.uint8) * same.UNIFORM), strict=True))


def score_documents(values, masks, actions):
    """Reduce full-bucket outcomes and check each reduction against raw positions."""
    metric_ids = [mass.METRICS.index(metric) for metric in METRICS]
    sums, placement = [], []
    native = values[..., 0, 0]
    for policy in POLICIES:
        action = actions[policy]
        if policy == CONTROLS[-1]:
            sites = action == same.UNIFORM
            weights = np.stack((2 * (~sites), sites, sites), axis=-1) * (mass.PERMUTATIONS // 2)
            measured, diagnostics = history.score_documents(values, masks, weights=weights)
            left, right = sites.astype(np.uint8), 2 * sites.astype(np.uint8)
        else:
            measured, diagnostics = history.score_documents(values, masks, actions=action)
            left = right = action
        measured = measured[:, metric_ids]
        pair = [np.take_along_axis(values, rank[..., None, None], axis=-2).squeeze(-2) for rank in (left, right)]
        averaged = (pair[0][..., metric_ids] + pair[1][..., metric_ids]) * .5
        hurt = .5 * ((pair[0][..., 0] > native).astype(np.float64) + (pair[1][..., 0] > native))
        for b, bucket in enumerate(nr.BUCKETS):
            mask = masks[bucket]
            np.testing.assert_allclose(measured[:, :, b].sum(axis=0), averaged[mask].sum(axis=0), rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(diagnostics[:, :, b].sum(axis=0),
                                          [np.count_nonzero(action[mask]), hurt[mask].sum()])
        sums.append(measured)
        placement.append(diagnostics)
    return np.stack(sums), np.stack(placement)


def summary_rows(label, sums, placement, counts, models):
    totals = sums.sum(axis=1)
    events = placement.sum(axis=1)
    denominators = counts.sum(axis=0) * models
    for p, policy in enumerate(POLICIES):
        for b, bucket in enumerate(nr.BUCKETS):
            n = int(denominators[b])
            row = dict(**label, population='full_test', policy=policy, bucket=bucket, n=n, n_models=models,
                       documents=int(np.count_nonzero(counts[:, b])), switched=int(events[p, 0, b]),
                       hurt=float(events[p, 1, b]))
            for m, metric in enumerate(METRICS):
                total = totals[p, m, b]
                row[metric + '_sum'] = float(total)
                row[metric] = float(total / n) if n else None
                row['delta_vs_native_' + metric] = float((total - totals[0, m, b]) / n) if n else None
            yield row


def paired_rows(sums, counts, *, draws=nr.DRAWS):
    comparisons = iter((*((p, 'native') for p in POLICIES if p != 'native'),
                        *((p, PRIMARY) for p in POLICIES if p != PRIMARY)))
    models = len(sums)
    while batch := list(islice(comparisons, 4)):
        delta = np.concatenate([sums[:, POLICIES.index(p)] - sums[:, POLICIES.index(r)] for p, r in batch], axis=2)
        rows = (dict(population='full_test', policy=p, reference=r, metric=m, bucket=b)
                for p, r in batch for m in METRICS for b in nr.BUCKETS)
        stats = nr.bootstrap(models * delta, models * counts, seed=f.SEED, draws=draws)
        yield from (dict(**row, **stat) for row, stat in zip(rows, stats, strict=True))


def snapshot(u, out):
    code = o.snapshot_sources(u, out)
    modules = (same, history, mass, mass.review_mass, mass.v, mass.v.d, mass.v.d.anchor, mass.v.teacher,
               mass.v.teacher.allocation, f, nr, sys.modules['v06_cost'])
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_ffn_compact.py'), *(Path(m.__file__).resolve() for m in modules),
             u.REPO / 'tools/check_assets.py')
    for path in dict.fromkeys(paths):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run(name, tags, history_tag, prior_tag, threads):
    import engine
    import probe_capture
    import universal as u

    names = (name, history_tag, prior_tag, *tags)
    assert len(set(names)) == len(names) and all(tag.isidentifier() and tag != 'pooled' for tag in names)
    assert len(tags) == 4 and set(tags) == set(mass.v.d.anchor.TAGS)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)

    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (*capture.nt.ASSETS, capture.sae_collect.EXTRA_CORPUS)
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    code = snapshot(u, out)
    prior_root, prior, prior_binding = history.archive_input(u, prior_tag, tags)
    history_root, archive, history_binding = same.open_history(u, history_tag, tags, prior, prior_binding)
    verification = route.report.member(history_root, archive, 'verification.json')
    assert u.sha(verification) == archive['files']['verification.json']
    verified = u.read(verification)
    checked, sources, audits = {}, {}, {}
    captures, fingerprints, lms = set(), set(), set()
    results, placements, tuning, model_rows = [], [], [], []
    tune, test = f.SPLITS['tune'], mass.TEST
    split_hashes = archive['settings']['split_hashes']

    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for tag in tags:
            source, arrays, rank_ce, identity = f.open_run(u, tag, checked)
            assert identity == archive['sources'][tag] == prior['sources'][tag]
            mass.v.teacher.allocation.check_splits(source)
            assert (source['spans']['tune'], source['spans']['test']) == (tune, test)
            assert source['split_hashes'] == split_hashes
            assert split_hashes['test'] == prior['settings']['split_sha256']
            pools, vocab = o.verified_pools(u, source, checked)
            provenance = source['provenance']
            capture_name = Path(provenance['path']).parent.name
            fingerprint, lm = (provenance['source'][key] for key in ('fingerprint', 'lm'))
            assert capture_name not in captures and fingerprint not in fingerprints and lm not in lms
            captures.add(capture_name)
            fingerprints.add(fingerprint)
            lms.add(lm)
            old_audit = verified[tag]
            assert old_audit['prefix_audit_passed'] is True and old_audit['model_sha256'] == fingerprint
            prior_name = f'{tag}/test_metrics.npz'
            assert old_audit['test_metrics_sha256'] == prior['files'][prior_name]
            docs = source['docs']
            if not sources:
                reference = docs
                masks = {bucket: docs[bucket][test] for bucket in nr.BUCKETS}
                counts = np.stack([masks[b].sum(-1) for b in nr.BUCKETS], axis=-1)
                assert masks['all'].shape == (512, 256) and masks['all'].all()
                assert counts[:, nr.BUCKETS.index('all')].sum() == N_TEST
            else:
                for key, expected in reference.items():
                    assert docs[key].dtype == expected.dtype, key
                    np.testing.assert_array_equal(docs[key], expected, err_msg=f'{tag}/{key}')
            sources[tag] = identity
            label = dict(run=tag, capture=capture_name, lm=lm)
            dest = out / tag
            dest.mkdir()
            base = probe_capture.load_model(provenance['model'])
            assert engine.fingerprint(base) == fingerprint
            assert (base.dim, base.span, base.vocab) == (mass.v.DIM, capture.nt.data.SPAN, vocab)
            arm = o.frozen_arm(base)
            torch.cuda.synchronize(device)
            started = perf_counter()
            weight = arm.model.lm_head.weight.detach().double()
            mean = weight.mean(0)
            torch.cuda.synchronize(device)
            weight_setup = dict(seconds=perf_counter() - started, diagnostic_fp64_weight_bytes=nbytes(weight),
                                centered_mean_bytes=nbytes(mean), centered_mean_vocab_rows=vocab)

            ce = rank_ce[..., :len(mass.PAIRS)]
            tune_words, _ = pools['tune']
            tune_records, tune_gains, tune_cost = replay_split(arm, source, arrays, tune_words, ce[tune], tune, device, weight, mean)
            thresholds, tune_actions = {}, []
            for method in METHODS:
                record = threshold_record(tune_records, method)
                threshold, candidates = history.tune_threshold(record, ce[tune])
                thresholds[method] = threshold
                tune_actions.append(history.apply_threshold(record, threshold))
                tuning.extend(dict(**label, method=method, **row) for row in candidates)
            np.savez_compressed(dest / 'tune_positions.npz', line=docs['line'][tune], index=docs['index'][tune],
                                actions=np.stack(tune_actions), gains=tune_gains, **tune_records)
            del tune_gains, tune_records, tune_actions

            words, ids = pools['test']
            coords = {key: docs[key][test] for key in ('line', 'index')}
            np.testing.assert_array_equal(ids, coords['index'])
            records, gains, test_cost = replay_split(arm, source, arrays, words, ce[test], test, device, weight, mean)
            assert engine.fingerprint(arm.model) == fingerprint
            assert all(not p.requires_grad and p.grad is None for p in arm.parameters())
            del arm, base, weight, mean

            ranks = arrays['ranks'][test]
            history_check = dict(ordered_support=records['ordered_support'], support=records['support'],
                                 donors=records['donors'][RULES.index('recent'):RULES.index('recent') + 1])
            archived, positions_sha = same.history_sites(u, history_root, archive, tag, coords, words[:, :-1], ranks,
                                                         ce[test], history_check, old_audit['thresholds'])
            actions = {'native': np.zeros(words[:, :-1].shape, dtype=np.uint8)}
            for method in METHODS:
                record = threshold_record(records, method)
                actions[method] = history.apply_threshold(record, thresholds[method])
                actions[method + '_all'] = np.where(record['confidence'] > 0, record['recommended'], 0)
            actions.update({p: archived[p]['action'] for p in same.ANCHORS})
            actions.update(fixed_controls(actions[PRIMARY]))
            for control in CONTROLS:
                np.testing.assert_array_equal(actions[control] != 0, actions[PRIMARY] != 0)
            np.savez_compressed(dest / 'test_positions.npz', **coords, ranks=ranks, policies=POLICIES,
                                actions=np.stack([actions[p] for p in POLICIES]), gains=gains, **records)

            group_path = u.ROOT / capture.sae_collect.EXTRA_CORPUS / 'groups.npy'
            group_sha = checked[str(group_path.parent)]['files'][group_path.name]
            assert u.sha(group_path) == group_sha == old_audit['groups_sha256']
            groups = np.load(group_path, mmap_mode='r', allow_pickle=False)
            assert groups.shape == (vocab,)
            target_groups = groups[words[:, 1:]]
            np.testing.assert_array_equal(target_groups <= 1, masks['common'])
            np.testing.assert_array_equal(target_groups > 1, masks['tail'])
            values, _, checks = history.archived_metrics(prior_root, prior, tag, coords, masks, counts, ranks,
                                                         arrays['feature_current'][test], target_groups, ce[test])
            started = perf_counter()
            sums, placement = score_documents(values, masks, actions)
            scoring_seconds = perf_counter() - started
            results.append(sums)
            placements.append(placement)
            model_rows.extend(summary_rows(label, sums, placement, counts, 1))
            np.savez_compressed(dest / 'document_sums.npz', **coords, counts=counts, policies=POLICIES,
                                buckets=nr.BUCKETS, metrics=METRICS, placement_fields=history.PLACEMENT,
                                sums=sums, placement=placement)
            audits[tag] = dict(**label, fingerprint=fingerprint, thresholds=thresholds, weight_setup=weight_setup,
                               tune=tune_cost, test=test_cost, prefix_audit_passed=True, scoring_seconds=scoring_seconds,
                               groups_sha256=group_sha, history_positions_sha256=positions_sha,
                               test_metrics_sha256=prior['files'][prior_name], prior_values=checks)
            history.write_model_complete(progress, tag)
            del source, arrays, rank_ce, ce, records, gains, values, actions

    assert captures == set(o.CAPTURES) and checked == archive['upstream'] == prior['upstream']
    sums = np.stack(results)
    pooled = list(summary_rows(dict(run='pooled', capture='pooled', lm='pooled'), sums.sum(axis=0),
                               np.stack(placements).sum(axis=0), counts, len(tags)))
    assert {row['n'] for row in model_rows if row['bucket'] == 'all'} == {N_TEST}
    assert {row['n'] for row in pooled if row['bucket'] == 'all'} == {524288}
    paired = list(paired_rows(sums, counts))
    lookup = {(row['policy'], row['bucket']): row for row in pooled}
    for row in paired:
        left, right = (lookup[row[key], row['bucket']] for key in ('policy', 'reference'))
        assert row['n'] == left['n'] == right['n'] and row['n_models'] == len(tags)
        if row['n']:
            metric = row['metric']
            np.testing.assert_allclose(row['point'], left[metric] - right[metric], atol=1e-12, rtol=1e-12)
    for filename, rows in (('model_summary', model_rows), ('pooled', pooled), ('tune', tuning), ('paired', paired)):
        nr.write_csv(out / f'{filename}.csv', rows)
    u.save(out / 'verification.json', audits)
    output_arrays = {path.relative_to(out).as_posix(): u.sha(path) for path in sorted(out.glob('*/*.npz'))}
    settings = dict(command=[sys.executable, *sys.argv], runs=tags, history=history_binding, prior=prior_binding,
                    split_ranges=capture.SPLITS, split_hashes=split_hashes, arrays=output_arrays,
                    batch_documents=BATCH, device=str(device), gpu=torch.cuda.get_device_name(device), threads=threads,
                    deterministic=True, tf32=False, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    python=sys.version, numpy=np.__version__, torch=str(torch.__version__), cuda=torch.version.cuda,
                    primary=PRIMARY, rules=RULES, signals=SIGNALS, methods=METHODS, policies=POLICIES,
                    metrics=METRICS, buckets=nr.BUCKETS, rank_pairs=mass.PAIRS, quantiles=history.QUANTILES,
                    retrieval='Same input token, same ordered native Top-2, strictly earlier in this document. Latest donor wins score ties. Suffix length counts the contiguous known input match ending at both positions. X and H use F10 features.',
                    gains='Gains are stored in donor rank order. Candidate hidden delta is swap minus native after final norm. Target uses the observed next-token row, centered subtracts the vocabulary mean, grad subtracts the native softmax expectation, exact uses archived rank CE differences.',
                    selection='Zero native gain wins ties, then donor rank 3. Transfer by expert ID. Confidence is the selected donor gain. Fit each threshold on full TUNE CE with F10 quantiles and abstention. All variants use positive donor gain.',
                    scoring='Read sealed F09 outcomes. The three controls switch exactly where tuned suffix_target switches. Uniform is the expected 50/50 outcome and expected hurt count. Hurt is a switch with greater total NLL than native.',
                    accounting='Native prefix timing includes dense preparation of all six FFN pair contents. Alternate expert and final-norm work is counted in expert-token and token evaluations. Head projections and the gradient vocabulary-to-hidden product have separate matrix MAC counts. The audit pass is itemized separately, and weights and transient retrieval storage are reported separately from scalar gains. These are routing experiment costs.',
                    bootstrap=dict(seed=f.SEED, draws=nr.DRAWS, unit='shared paired documents, fixed models',
                                   denominator='sampled model-token positions', sign='policy minus reference'),
                    axes=dict(actions=['policy_or_tuned_method', 'document', 'position'],
                              donors=['rule', 'document', 'position'], recommended=['method', 'document', 'position'],
                              confidence=['method', 'document', 'position'],
                              gains=['signal', 'document', 'position', 'donor_alternative_rank'],
                              sums=['policy', 'document', 'metric', 'bucket'],
                              placement=['policy', 'document', 'placement_field', 'bucket'],
                              counts=['document', 'bucket']),
                    action_codes=['native', 'rank3', 'rank4', 'uniform_expected'])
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
    u.seal(out, dict(kind='v5_ffn_compact', sources=sources, upstream=checked, history=history_binding,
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
