"""Replay causal H-donor FFN swaps with a top-k vocabulary normalizer."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import ffn_admit as admit
from ffn_same_recount import equal, member
from ffn_vectors import dot, swap_vectors


compact, history, same = admit.compact, admit.history, admit.same
mass, f, o, nr, capture = admit.mass, admit.f, admit.o, admit.nr, admit.capture
KS = (1, 4, 16, 64)
TOP = tuple(f'top{k}' for k in KS)
APPROX = (*TOP, 'linear16', 'wrong16')
SIGNALS = (*compact.SIGNALS, *APPROX)
METHODS = tuple(f'H_{signal}_sim' for signal in SIGNALS)
PRIMARY, EXACT, TARGET = 'H_top16_sim', admit.EXACT, admit.PRIMARY
CONTROLS = ('H_top16_sites_target', 'H_top16_sites_exact', 'H_top16_sites_rank3',
            'H_top16_sites_uniform', 'H_exact_sites_top16')
POLICIES = ('native', *METHODS, *CONTROLS)
METRICS, PLACEMENT = admit.METRICS, admit.PLACEMENT
STAGES = ('native_prefix_and_dense_pair_contents', 'native_ce_and_ranks', 'swap_vectors',
          'baseline_credit', 'shared_top64_and_controls')


def normalizers(logits, weight, delta, mean, ks, *, controls=False):
    """Return log-partition shifts using native logits and final-normalized deltas.

    Inputs have shapes [..., vocab], [vocab, dim], [..., alternative, dim]
    and [dim]. Each k retains that many rows. The rest uses the global row
    mean, with the mass of the actual omitted native probabilities.
    """
    logits, delta = logits.double(), delta.double()
    scores, ids = logits.topk(max(ks), dim=-1, sorted=True)
    # Sum the omitted logits directly. Subtracting top mass from one can
    # erase a small but nonzero rest that matters after a large logit shift.
    tail = logits.scatter(-1, ids, -torch.inf).logsumexp(-1)
    log_z = torch.logaddexp(scores.logsumexp(-1), tail)
    projected = delta @ weight[ids].transpose(-1, -2)
    mean_shift = dot(mean, delta)
    result = {}
    for k in ks:
        top_logp = scores[..., :k] - log_z[..., None]
        rest = tail if k == scores.shape[-1] else torch.logaddexp(tail, scores[..., k:].logsumexp(-1))
        rest_logp = rest - log_z
        weighted = projected[..., :k] + top_logp.unsqueeze(-2)
        result[f'top{k}'] = torch.logaddexp(weighted.logsumexp(-1), rest_logp[..., None] + mean_shift)
        if controls and k == 16:
            result['linear16'] = ((projected[..., :k] * top_logp.exp().unsqueeze(-2)).sum(-1)
                                  + rest_logp.exp()[..., None] * mean_shift)
            wrong = (ids[..., :k] + weight.shape[0] // 2) % weight.shape[0]
            wrong_shift = delta @ weight[wrong].transpose(-1, -2)
            result['wrong16'] = torch.logaddexp((wrong_shift + top_logp.unsqueeze(-2)).logsumexp(-1),
                                                rest_logp[..., None] + mean_shift)
    return result


def recommend(ranks, donor, sim, support, gains):
    """Select only on a strictly earlier observed answer and transfer by expert ID."""
    doc, query = np.nonzero(donor >= 0)
    past = donor[doc, query]
    assert (past < query).all()
    equal(ranks[doc, query, :2], ranks[doc, past, :2], 'ordered Top-2')
    scores = gains[:, doc, past]
    partner = ranks[doc, past, scores.argmax(-1) + 2]
    match = ranks[doc, query, 2:] == partner[..., None]
    assert (match.sum(-1) == 1).all()
    forced = np.zeros((len(gains), *donor.shape), dtype=np.uint8)
    voluntary = np.zeros_like(forced)
    forced[:, doc, query] = 1 + match.argmax(-1)
    voluntary[:, doc, query] = np.where(scores.max(-1) > 0, forced[:, doc, query], 0)
    return {policy: dict(recommended=action, confidence=sim, support=support)
            for policy, action in zip(METHODS, voluntary, strict=True)}, dict(zip(SIGNALS, forced, strict=True))


def fixed_sites(actions, forced):
    primary, exact = actions[PRIMARY] != 0, actions[EXACT] != 0
    return dict(zip(CONTROLS, (np.where(primary, forced['target'], 0), np.where(primary, forced['exact'], 0),
                               primary.astype(np.uint8), primary.astype(np.uint8) * same.UNIFORM,
                               np.where(exact, forced['top16'], 0)), strict=True))


def lazy_demand(donor, sim, support, threshold):
    """Count each qualified donor once per document before computing its gain."""
    if threshold is None:
        return dict(queries=0, unique_donors=0, extra_expert_positions=0)
    doc, query = np.nonzero((support > 0) & (sim >= threshold))
    past = donor[doc, query]
    assert ((past >= 0) & (past < query)).all()
    selected = np.zeros_like(donor, dtype=bool)
    selected[doc, past] = True
    unique = int(selected.sum())
    return dict(queries=len(doc), unique_donors=unique, extra_expert_positions=2 * unique)


def audit_prefix(ranks, donor, sim, support, gains, thresholds, stop):
    changed = gains.copy()
    changed[:, :, stop - 1:] = 1. - changed[:, :, stop - 1:, ::-1]
    prefix = ranks[:, :stop], donor[:, :stop], sim[:, :stop], support[:, :stop]
    original, forced = recommend(*prefix, gains[:, :, :stop])
    other, other_forced = recommend(*prefix, changed[:, :, :stop])
    for signal in SIGNALS:
        equal(forced[signal], other_forced[signal], signal)
    for policy in METHODS:
        equal(original[policy]['recommended'], other[policy]['recommended'], policy)
        equal(history.apply_threshold(original[policy], thresholds[policy]),
              history.apply_threshold(other[policy], thresholds[policy]), policy)


@torch.no_grad()
def native_batch(arm, words, weight, mean, mark):
    model = arm.model
    read = o.read_prefix(arm, words[:, :-1])
    mark()
    logits = read['logits']
    assert logits.dtype == model.lm_head.weight.dtype == torch.float32
    ranks = o.rank_order(read['feature_current'], read['chosen'])
    pair = o.pair_ids(read['chosen'])
    y = words[:, 1:]
    native = capture.nt.per_position_ce(logits, y)
    mark()
    z = swap_vectors(read, ranks, model.final_norm)
    pair_bytes = compact.nbytes(read['pair_contents'])
    del read
    mark()
    rows, delta, target = compact.target_terms(weight, y, z)
    baseline = torch.stack((target, compact.centered_gain(rows, delta, mean),
                            compact.gradient_gain(rows, delta, logits, weight)))
    mark()
    partition = normalizers(logits, weight, delta, mean, KS, controls=True)
    approx = torch.stack([target - partition[key] for key in APPROX])
    mark()
    return ranks, pair, native, baseline, approx, pair_bytes


def replay_split(arm, source, arrays, words, span, ce, archived, device, weight, mean):
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    clocks = np.zeros(len(STAGES))
    base_error = np.zeros(len(compact.SIGNALS) - 1)
    native_error = np.zeros(2)
    prefix_seconds = 0.
    pair_peak = 0
    approx_scores = np.empty((len(APPROX), *ce.shape[:2], 2), dtype=np.float64)
    for lo in range(span.start, span.stop, compact.BATCH):
        part = slice(lo, min(lo + compact.BATCH, span.stop))
        local = mass.v.local_part(part, span)
        batch = capture.nt.ids(words[local], device)
        marks = []

        def mark():
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            marks.append(event)

        mark()
        ranks, pair, native, baseline, approx, pair_bytes = native_batch(arm, batch, weight, mean, mark)
        marks[-1].synchronize()
        clocks += [a.elapsed_time(b) / 1000 for a, b in zip(marks[:-1], marks[1:], strict=True)]
        np.testing.assert_array_equal(ranks.cpu().numpy(), arrays['ranks'][part])
        np.testing.assert_array_equal(pair.cpu().numpy(), arrays['native_pair'][part])
        observed = native.cpu().numpy()
        native_error = np.maximum(native_error, [np.abs(observed - expected).max() for expected in
                                                 (source['arrays']['loss_native'][part], ce[local, :, 0])])
        base_error = np.maximum(base_error, np.abs(baseline.cpu().numpy() - archived[:3, local]).max(axis=(1, 2, 3)))
        approx_scores[:, local] = approx.cpu().numpy()
        pair_peak = max(pair_peak, pair_bytes)
        if lo == span.start:
            tick = perf_counter()
            stop = ce.shape[1] // 2
            changed = batch.clone()
            changed[:, stop:] = (changed[:, stop:] + 1) % weight.shape[0]
            other_ranks, other_pair, other_ce, other_base, other_approx, _ = native_batch(
                arm, changed, weight, mean, lambda: None)
            for actual, expected in ((other_ranks, ranks), (other_pair, pair)):
                torch.testing.assert_close(actual[:, :stop], expected[:, :stop], atol=0, rtol=0)
            torch.testing.assert_close(other_ce[:, :stop - 1], native[:, :stop - 1], atol=o.CE_ATOL, rtol=0)
            for actual, expected in ((other_base, baseline), (other_approx, approx)):
                torch.testing.assert_close(actual[:, :, :stop - 1], expected[:, :, :stop - 1], atol=mass.v.ATOL, rtol=0)
            prefix_seconds = perf_counter() - tick
    assert (native_error <= o.CE_ATOL).all(), native_error
    assert (base_error <= mass.v.ATOL).all(), base_error
    assert np.isfinite(approx_scores).all()
    n, (vocab, dim) = ce[..., 0].size, weight.shape
    audit = dict(positions=n, gpu_seconds=dict(zip(STAGES, clocks.tolist(), strict=True)),
                 wall_seconds=perf_counter() - started, prefix_audit_seconds=prefix_seconds,
                 native_ce_max_error=native_error.tolist(), f12_gain_max_error=dict(zip(compact.SIGNALS[:3], base_error.tolist(), strict=True)),
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(device), peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                 pair_contents_batch_peak_bytes=pair_peak, native_vocab_projection_mac=n * vocab * dim,
                 alternate_vocab_projection_mac=0, grad_vocab_to_hidden_mac=n * vocab * dim,
                 top_and_wrong_row_dot_mac=2 * n * (64 + 16) * dim, target_and_rest_mean_dot_mac=4 * n * dim,
                 additional_dense_expert_positions=2 * n, additional_final_norm_positions=2 * n)
    return np.concatenate((archived, approx_scores)), audit


def verify_admit_manifest(manifest, settings, tags, f10, bindings):
    assert manifest['kind'] == 'v5_ffn_admit' and settings == manifest['settings']
    assert set(settings['runs']) == set(tags) and len(settings['runs']) == len(tags)
    for key, binding in bindings.items():
        assert manifest[key] == settings[key] == binding
    assert manifest['sources'] == f10['sources'] and manifest['upstream'] == f10['upstream']
    assert settings['split_hashes'] == f10['settings']['split_hashes']
    assert settings['split_ranges'] == f10['settings']['split_ranges']
    assert settings['policies'] == list(admit.POLICIES)
    assert settings['methods'] == list(admit.METHODS) and settings['signal_order'] == list(compact.SIGNALS)
    assert settings['rank_pairs'] == [list(pair) for pair in mass.PAIRS]
    assert manifest['access_sha256'] == manifest['files']['access.json']
    for name, digest in settings['arrays'].items():
        assert manifest['files'][name] == digest
    for name, digest in manifest['code'].items():
        assert manifest['files']['src/' + Path(name).name] == digest


def open_admit(u, tag, tags, f10, bindings):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest, manifest = u.sha(path), u.read(path)
    u.check_files(root, manifest['files'])
    settings = u.read(member(u, root, manifest, 'settings.json'))
    verify_admit_manifest(manifest, settings, tags, f10, bindings)
    assert u.sha(path) == digest
    return root, manifest, dict(path=str(path), sha256=digest)


def array_member(u, root, manifest, name):
    assert manifest['settings']['arrays'][name] == manifest['files'][name]
    return member(u, root, manifest, name)


def load_split(u, archives, tag, split, coords, words, ranks, ce):
    f10_root, f10, f12_root, f12 = archives
    name = f'{tag}/{split}_positions.npz'
    labels = history.ACTIONS[:len(history.METHODS)] if split == 'tune' else history.ACTIONS
    with np.load(array_member(u, f10_root, f10, name), allow_pickle=False) as saved:
        for key, value in dict(**coords, methods=history.METHODS, policies=labels).items():
            equal(saved[key], value, key)
        h = history.METHODS.index('H')
        donor, sim, support, recommendation, same_input = (saved[key][h] for key in
            ('donor', 'confidence', 'support', 'recommended', 'same_input'))
        old_action = saved['actions'][labels.index('H_tuned')]
    with np.load(array_member(u, f12_root, f12, name), allow_pickle=False) as saved:
        for key, value in coords.items():
            equal(saved[key], value, key)
        if split == 'test':
            equal(saved['ranks'], ranks, 'F12 ranks')
            equal(saved['policies'], compact.POLICIES, 'F12 policies')
        gains = saved['gains']
    for value, dtype in ((donor, np.int16), (sim, np.float64), (support, np.uint16),
                         (recommendation, np.uint8), (same_input, np.bool_), (old_action, np.uint8)):
        assert value.shape == words.shape and value.dtype == dtype
    assert gains.shape == (len(compact.SIGNALS), *words.shape, 2) and gains.dtype == np.float64
    assert np.isfinite(gains).all()
    equal(gains[compact.SIGNALS.index('exact')], compact.exact_gain(ce), 'F12 exact')
    expected_support, suffix = admit.donor_context(words, ranks, donor[None])
    equal(support, expected_support, 'F10 H support')
    equal(same_input, suffix[0] > 0, 'F10 H same input')
    supported = support > 0
    assert np.isfinite(sim[supported]).all() and np.isneginf(sim[~supported]).all()
    return donor, sim, support, suffix, gains, recommendation, old_action


def verify_test_actions(u, root, manifest, tag, coords, actions, suffix):
    name = f'{tag}/test_actions.npz'
    with np.load(array_member(u, root, manifest, name), allow_pickle=False) as saved:
        for key, value in dict(**coords, policies=admit.POLICIES, views=admit.VIEWS).items():
            equal(saved[key], value, key)
        equal(saved['donor_suffix_length'][0], suffix[0], 'F13 H suffix')
        for signal in compact.SIGNALS:
            policy = f'H_{signal}_sim'
            equal(saved['actions'][admit.POLICIES.index(policy)], actions[policy], policy)
    return manifest['files'][name]


def summary_rows(label, sums, placement, counts, models):
    totals, events = sums.sum(1), placement.sum(1)
    for p, policy in enumerate(POLICIES):
        for b, bucket in enumerate(nr.BUCKETS):
            n = int(counts[:, b].sum()) * models
            row = dict(**label, population='full_test', policy=policy, bucket=bucket, n=n, n_models=models,
                       documents=int(np.count_nonzero(counts[:, b])))
            row.update({key: float(value) if key == 'hurt' else int(value)
                        for key, value in zip(PLACEMENT, events[p, :, b], strict=True)})
            for m, metric in enumerate(METRICS):
                total = totals[p, m, b]
                row[metric + '_sum'] = float(total)
                row[metric] = float(total / n) if n else None
                row['delta_vs_native_' + metric] = float((total - totals[0, m, b]) / n) if n else None
            yield row


def run(name, tags, admit_tag, compact_tag, history_tag, prior_tag, threads):
    import engine
    import probe_capture
    import universal as u

    names = (name, admit_tag, compact_tag, history_tag, prior_tag, *tags)
    assert len(set(names)) == len(names) and all(tag.isidentifier() and tag != 'pooled' for tag in names)
    assert len(tags) == 4 and set(tags) == set(mass.v.d.anchor.TAGS)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (*capture.nt.ASSETS, capture.sae_collect.EXTRA_CORPUS)
    flags = [part for asset in assets for part in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    code = compact.snapshot(u, out)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_ffn_normalizer.py'), Path(admit.__file__).resolve(),
                 Path(member.__code__.co_filename).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    prior_root, prior, b09 = history.archive_input(u, prior_tag, tags)
    f10_root, f10, b10 = same.open_history(u, history_tag, tags, prior, b09)
    f12_root, f12, b12 = admit.open_compact(u, compact_tag, tags, f10, b10, b09)
    bindings = dict(compact=b12, history=b10, prior=b09)
    f13_root, f13, b13 = open_admit(u, admit_tag, tags, f10, bindings)
    verified10 = u.read(member(u, f10_root, f10, 'verification.json'))
    verified12 = u.read(member(u, f12_root, f12, 'verification.json'))
    verified13 = u.read(member(u, f13_root, f13, 'verification.json'))
    bindings['admit'] = b13
    archives = f10_root, f10, f12_root, f12
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    checked, sources, audits = {}, {}, {}
    captures, lms, fingerprints = set(), set(), set()
    sums_by_model, placements, model_rows, tune_rows, cost_rows = [], [], [], [], []
    tune, test = f.SPLITS['tune'], mass.TEST
    split_hashes = f10['settings']['split_hashes']
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for tag in tags:
            source, arrays, rank_ce, identity = f.open_run(u, tag, checked)
            assert identity == f13['sources'][tag]
            mass.v.teacher.allocation.check_splits(source)
            assert (source['spans']['tune'], source['spans']['test']) == (tune, test)
            assert source['split_hashes'] == split_hashes and split_hashes['test'] == prior['settings']['split_sha256']
            pools, vocab = o.verified_pools(u, source, checked)
            provenance = source['provenance']
            capture_name = Path(provenance['path']).parent.name
            fingerprint, lm = (provenance['source'][key] for key in ('fingerprint', 'lm'))
            assert capture_name not in captures and lm not in lms and fingerprint not in fingerprints
            captures.add(capture_name)
            lms.add(lm)
            fingerprints.add(fingerprint)
            audit10, audit12, audit13 = (verified[tag] for verified in (verified10, verified12, verified13))
            assert audit10['prefix_audit_passed'] and audit12['prefix_audit_passed']
            assert fingerprint == audit10['model_sha256'] == audit12['fingerprint'] == audit13['fingerprint']
            docs = source['docs']
            if not sources:
                reference = docs
            else:
                for key in reference:
                    equal(docs[key], reference[key], key)
            sources[tag] = identity
            label = dict(run=tag, capture=capture_name, lm=lm)
            masks = {key: docs[key][test] for key in nr.BUCKETS}
            counts = np.stack([mask.sum(-1) for mask in masks.values()], axis=-1)
            assert masks['all'].shape == (512, 256) and masks['all'].all()
            base = probe_capture.load_model(provenance['model'])
            assert engine.fingerprint(base) == fingerprint
            assert (base.dim, base.span, base.vocab) == (mass.v.DIM, capture.nt.data.SPAN, vocab)
            arm = o.frozen_arm(base)
            del base
            torch.cuda.synchronize(device)
            tick = perf_counter()
            weight = arm.model.lm_head.weight.detach().double()
            mean = weight.mean(0)
            torch.cuda.synchronize(device)
            weight_setup = dict(seconds=perf_counter() - tick, weight_bytes=compact.nbytes(weight),
                                mean_bytes=compact.nbytes(mean), vocabulary_rows=vocab)
            ce = rank_ce[..., :len(mass.PAIRS)]
            dest = out / tag
            dest.mkdir()
            thresholds, split_audit = {}, {}
            for split, span in (('tune', tune), ('test', test)):
                coords = {key: docs[key][span] for key in ('line', 'index')}
                words, ids = pools[split]
                equal(ids, coords['index'], split + ' document IDs')
                ranks = arrays['ranks'][span]
                donor, sim, support, suffix, old, request, old_action = load_split(
                    u, archives, tag, split, coords, words[:, :-1], ranks, ce[span])
                gains, split_audit[split] = replay_split(arm, source, arrays, words, span, ce[span], old, device, weight, mean)
                tick = perf_counter()
                records, forced = recommend(ranks, donor, sim, support, gains)
                equal(records[EXACT]['recommended'], request, 'F10 H recommendation')
                if split == 'tune':
                    for policy in METHODS:
                        thresholds[policy], candidates = history.tune_threshold(records[policy], ce[span])
                        tune_rows.extend(dict(**label, policy=policy, **row) for row in candidates)
                    for signal in compact.SIGNALS:
                        policy = f'H_{signal}_sim'
                        assert thresholds[policy] == audit13['thresholds'][policy], policy
                    assert thresholds[EXACT] == audit10['thresholds']['H']
                actions = {p: history.apply_threshold(records[p], thresholds[p]) for p in METHODS}
                equal(actions[EXACT], old_action, f'{split} F10 H tuned action')
                sample = slice(0, compact.BATCH)
                audit_prefix(ranks[sample], donor[sample], sim[sample], support[sample], gains[:, sample],
                             thresholds, words.shape[1] // 2)
                split_audit[split]['decision_seconds_including_prefix_check'] = perf_counter() - tick
                primary = dict(donor=donor, support=support, cosine=sim, donor_suffix_length=suffix,
                               top16_gains=gains[SIGNALS.index('top16')], recommended=records[PRIMARY]['recommended'],
                               forced=forced['top16'], primary_action=actions[PRIMARY])
                if split == 'tune':
                    np.savez_compressed(dest / 'tune_positions.npz', **coords, **primary, policies=METHODS,
                                        actions=np.stack([actions[p] for p in METHODS]))
                else:
                    action_sha = verify_test_actions(u, f13_root, f13, tag, coords, actions, suffix)
                    actions['native'] = np.zeros_like(donor, dtype=np.uint8)
                    actions.update(fixed_sites(actions, forced))
                    np.savez_compressed(dest / 'test_actions.npz', **coords, **primary, ranks=ranks, policies=POLICIES,
                                        actions=np.stack([actions[p] for p in POLICIES]))
                    for signal in ('target', 'centered', *APPROX):
                        policy = f'H_{signal}_sim'
                        cost_rows.append(dict(**label, split='test', policy=policy, hypothetical=True,
                                              **lazy_demand(donor, sim, support, thresholds[policy])))
                del gains, old, records, forced, primary
            assert engine.fingerprint(arm.model) == fingerprint
            assert all(not p.requires_grad and p.grad is None for p in arm.parameters())
            del arm, weight, mean
            group_path = u.ROOT / capture.sae_collect.EXTRA_CORPUS / 'groups.npy'
            group_sha = checked[str(group_path.parent)]['files'][group_path.name]
            assert u.sha(group_path) == group_sha == audit10['groups_sha256'] == audit12['groups_sha256'] == audit13['groups_sha256']
            groups = np.load(group_path, mmap_mode='r', allow_pickle=False)
            assert groups.shape == (vocab,)
            target_groups = groups[words[:, 1:]]
            equal(target_groups <= 1, masks['common'], 'common targets')
            equal(target_groups > 1, masks['tail'], 'tail targets')
            value_sha = prior['files'][f'{tag}/test_metrics.npz']
            assert value_sha == audit10['test_metrics_sha256'] == audit12['test_metrics_sha256'] == audit13['test_metrics_sha256']
            values, _, checks = history.archived_metrics(prior_root, prior, tag, coords, masks, counts, ranks,
                                                         arrays['feature_current'][test], target_groups, ce[test])
            tick = perf_counter()
            sums, placement = admit.score_documents(values, masks, actions, suffix, POLICIES)
            scoring_seconds = perf_counter() - tick
            sums_by_model.append(sums)
            placements.append(placement)
            model_rows.extend(summary_rows(label, sums, placement, counts, 1))
            np.savez_compressed(dest / 'document_sums.npz', **coords, counts=counts, policies=POLICIES,
                                metrics=METRICS, placement_fields=PLACEMENT, buckets=nr.BUCKETS,
                                sums=sums, placement=placement)
            audits[tag] = dict(**label, fingerprint=fingerprint, thresholds=thresholds, splits=split_audit,
                               weight_setup=weight_setup, scoring_seconds=scoring_seconds, prior_values=checks,
                               groups_sha256=group_sha, f13_test_actions_sha256=action_sha, test_metrics_sha256=value_sha,
                               prefix_audit_passed=True)
            history.write_model_complete(progress, tag)
            del values, source, arrays, rank_ce, ce
    assert captures == set(o.CAPTURES) and checked == f13['upstream']
    models = len(tags)
    sums = np.stack(sums_by_model)
    pooled = list(summary_rows(dict(run='pooled', capture='pooled', lm='pooled'), sums.sum(0),
                               np.stack(placements).sum(0), counts, models))
    pairs = [(p, ref) for ref in ('native', EXACT, PRIMARY, TARGET) for p in POLICIES if p != ref]
    model_counts = np.broadcast_to(counts, (models, *counts.shape))
    paired = list(admit.paired_rows(sums, model_counts, POLICIES, pairs, 'full_test'))
    lookup = {(row['policy'], row['bucket']): row for row in pooled}
    for row in paired:
        left, right = (lookup[row[key], row['bucket']] for key in ('policy', 'reference'))
        assert row['n'] == left['n'] == right['n'] and row['n_models'] == models
        if row['n']:
            metric = row['metric']
            np.testing.assert_allclose(row['point'], left[metric] - right[metric], atol=1e-12, rtol=1e-12)
    for filename, rows in (('model_summary', model_rows), ('pooled', pooled), ('tune', tune_rows),
                           ('paired', paired), ('lazy_demand', cost_rows)):
        nr.write_csv(out / f'{filename}.csv', rows)
    u.save(out / 'verification.json', audits)
    outputs = {path.relative_to(out).as_posix(): u.sha(path) for path in sorted(out.glob('*/*.npz'))}
    settings = dict(command=[sys.executable, *sys.argv], runs=tags, **bindings, primary=PRIMARY, policies=POLICIES,
                    signals=SIGNALS, ks=KS, metrics=METRICS, buckets=nr.BUCKETS, rank_pairs=mass.PAIRS,
                    split_hashes=split_hashes, split_ranges=capture.SPLITS, arrays=outputs, threads=threads,
                    device=str(device), gpu=torch.cuda.get_device_name(device), batch_documents=compact.BATCH,
                    torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__, deterministic=True,
                    tf32=False, action_codes=['native', 'rank3', 'rank4', 'uniform_expected'],
                    allocation='Keep the archived H donor. A positive best gain proposes a swap, with donor rank 3 winning alternate ties. Use F10 quantiles and abstention on TUNE only. Fixed-site controls force their alternate on all parent swap positions.',
                    normalizer='Use native top-k log probabilities in FP64 and represent remaining native mass with the global mean vocabulary row. Linear16 uses the weighted first moment. Wrong16 retains the native probabilities and cyclically shifts the retrieved row IDs by half the vocabulary.',
                    eager='GPU times include one frozen native prefix and dense pair preparation, two alternate final norms, F12 baseline checks and one shared top64 calculation. Record mutation overhead separately. Row dot MACs exclude scalar reductions and allocation.',
                    lazy='Hypothetical TEST demand per policy with a within-document donor cache. Count each supported donor passing the fixed similarity threshold once, before reading any donor gain. Charge two extra expert evaluations per counted donor. No cross-document reuse.',
                    bootstrap=dict(seed=f.SEED, draws=nr.DRAWS, unit='shared paired documents with four fixed models',
                                   denominator='sampled model positions in the full TEST buckets', sign='policy minus reference'))
    u.save(out / 'settings.json', settings)
    for binding in (*bindings.values(), prior['baseline'], prior['teacher'], prior['direction']):
        mass.verify_binding(u, binding)
    for identity in sources.values():
        for binding in (identity, identity['source'], identity['source']['source']):
            mass.verify_binding(u, binding)
    nr.verify_upstream(u, checked, {})
    assert u.sha(receipt) == access
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_ffn_normalizer', **bindings, sources=sources, upstream=checked,
                     code=code, access_sha256=access, settings=settings))
    sealed = u.read(out / 'manifest.json')['files']
    assert all(sealed[key] == digest for key, digest in outputs.items())
    u.check_files(out, sealed)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    for name in ('admit', 'compact', 'history', 'prior'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.admit, args.compact, args.history, args.prior, args.threads)


if __name__ == '__main__':
    main()
