"""Validate the frozen F14 FFN policies on new DCLM documents."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import ffn_normalizer as normalizer


admit = normalizer.admit
compact, history, mass = normalizer.compact, normalizer.history, normalizer.mass
f, o, nr, capture = normalizer.f, normalizer.o, normalizer.nr, normalizer.capture
sae = capture.sae_collect
START, STOP, PREVIOUS_STOP = 297000, 299048, 283490
BATCH, SEED, DRAWS = 16, 121850, 10_000
SAME_ONLY, DIFFERENT_ONLY = 'H_top16_sameonly', 'H_top16_differentonly'
POLICIES = (*normalizer.POLICIES, SAME_ONLY, DIFFERENT_ONLY)
PLACEMENT = ('switched', 'hurt', 'same_input_switched', 'different_input_switched',
             'rank3', 'rank4', 'uniform')


def decisions(words, ranks, donor, cosine, support, gains, thresholds):
    records, forced = normalizer.recommend(ranks, donor, cosine, support, gains)
    actions = {'native': np.zeros_like(donor, dtype=np.uint8)}
    actions.update({p: history.apply_threshold(records[p], thresholds[p]) for p in normalizer.METHODS})
    actions.update(normalizer.fixed_sites(actions, forced))
    doc, query = np.nonzero(donor >= 0)
    same = np.zeros_like(donor, dtype=bool)
    same[doc, query] = words[doc, query] == words[doc, donor[doc, query]]
    primary = actions[normalizer.PRIMARY]
    actions[SAME_ONLY] = np.where(same, primary, 0)
    actions[DIFFERENT_ONLY] = np.where(same, 0, primary)
    np.testing.assert_array_equal(actions[SAME_ONLY] + actions[DIFFERENT_ONLY], primary)
    return actions, records, forced, same


def reduce_documents(ce, masks, actions, same):
    """Measure all policies on shared full-bucket denominators."""
    native = ce[..., 0]
    sums, placement = [], []
    for action in actions.values():
        uniform = action == normalizer.same.UNIFORM
        switched = action != 0
        left = history.select_ce(ce, np.where(uniform, 1, action))
        right = history.select_ce(ce, np.where(uniform, 2, action))
        np.testing.assert_array_equal(left[~switched], native[~switched])
        np.testing.assert_array_equal(right[~switched], native[~switched])
        selected = np.where(uniform, .5 * (left + right), left)
        hurt = .5 * ((left > native).astype(np.float64) + (right > native))
        sums.append(nr.document_sums(selected, masks))
        flags = np.stack((switched, hurt, switched & same, switched & ~same,
                          action == 1, action == 2, uniform))
        placement.append(nr.document_sums(flags, masks).transpose(1, 0, 2))
    return np.stack(sums), np.stack(placement)


def summaries(label, sums, placement, counts, models):
    totals, events = sums.sum(axis=1), placement.sum(axis=1)
    for p, policy in enumerate(POLICIES):
        for b, bucket in enumerate(nr.BUCKETS):
            n = int(counts[:, b].sum()) * models
            total = float(totals[p, b])
            yield dict(**label, policy=policy, bucket=bucket, n=n, n_models=models,
                       documents=int(np.count_nonzero(counts[:, b])), nll_sum=total,
                       nll=total / n if n else None,
                       delta_vs_native=float((total - totals[0, b]) / n) if n else None,
                       **{name: float(value) if name == 'hurt' else int(value)
                          for name, value in zip(PLACEMENT, events[p, :, b], strict=True)})


def bootstrap(delta, counts, *, draws=DRAWS):
    """Reuse each draw across models, buckets and policy contrasts."""
    rng = np.random.default_rng(SEED)
    docs, pairs, buckets = delta.shape
    draws_by_pair = np.full((draws, pairs, buckets), np.nan)
    for start in range(0, draws, 128):
        part = draws_by_pair[start:start + 128]
        indices = rng.integers(docs, size=(len(part), docs))
        weights = np.zeros(indices.shape, dtype=np.float64)
        np.add.at(weights, (np.arange(len(part))[:, None], indices), 1)
        denom = (weights @ counts)[:, None, :]
        numerator = (weights @ delta.reshape(docs, -1)).reshape(part.shape)
        np.divide(numerator, denom, out=part, where=denom > 0)
    for p in range(pairs):
        for b in range(buckets):
            n = int(counts[:, b].sum())
            values = draws_by_pair[:, p, b]
            values = values[np.isfinite(values)]
            bounds = np.percentile(values, [2.5, 97.5, 1.25, 98.75]) if len(values) else [None] * 4
            yield dict(n=n, point=float(delta[:, p, b].sum() / n) if n else None,
                       lower=bounds[0], upper=bounds[1], lower_975=bounds[2], upper_975=bounds[3],
                       seed=SEED, draws=draws, valid_draws=len(values))


def paired(sums, counts, models):
    primary = normalizer.PRIMARY
    pairs = tuple(dict.fromkeys([*((policy, 'native') for policy in POLICIES[1:]),
                                 *((primary, policy) for policy in POLICIES if policy != primary)]))
    delta = np.stack([sums[POLICIES.index(a)] - sums[POLICIES.index(b)] for a, b in pairs], axis=1)
    keys = ((a, b, bucket) for a, b in pairs for bucket in nr.BUCKETS)
    for (a, b, bucket), stat in zip(keys, bootstrap(delta, models * counts), strict=True):
        yield dict(policy=a, reference=b, bucket=bucket, metric='nll', n_models=models, **stat)


@torch.no_grad()
def read_batch(arm, words, weight, mean, *, all_gains=False):
    x, y = words[:, :-1], words[:, 1:]
    read = o.read_prefix(arm, x)
    feature = arm.encode(x).G.float().double()
    ranks = o.rank_order(read['feature_current'], read['chosen'])
    retrieved = history.donors(ranks, x, [('H', feature)])
    next(retrieved)
    next(retrieved)
    name, (cosine, donor, support) = next(retrieved)
    assert name == 'H'
    del retrieved, feature
    doc, query = torch.where(donor >= 0)
    demand = torch.zeros_like(donor, dtype=torch.bool)
    demand[doc, donor[doc, query]] = True
    use = torch.ones_like(demand) if all_gains else demand
    logits = read['logits']
    assert logits.dtype == arm.model.lm_head.weight.dtype == torch.float32
    measured = o.measure_pairs(arm, read, y)
    native_error = o.verify_native(measured, measured['native_ce'])['native_pair_vs_native']
    rank, pair, native, scores, losses = (measured[key].cpu().numpy() for key in
        ('ranks', 'native_pair', 'native_ce', 'feature_current', 'loss_pairs'))
    ce = f.rank_losses(losses, scores, rank, pair, native)[..., :3].astype(np.float64)
    exact = ce[..., :1] - ce[..., 1:]
    gains = np.full((len(normalizer.SIGNALS), *native.shape, 2), np.nan, dtype=np.float64)
    selected = use.cpu().numpy()
    if selected.any():
        z = normalizer.swap_vectors({key: read[key][use] for key in ('pair_contents', 'residual')},
                                    ranks[use], arm.model.final_norm)
        rows, delta, target = compact.target_terms(weight, y[use], z)
        selected_logits = logits[use]
        approx = normalizer.normalizers(selected_logits, weight, delta, mean, normalizer.KS, controls=True)
        values = dict(target=target, centered=compact.centered_gain(rows, delta, mean),
                      grad=compact.gradient_gain(rows, delta, selected_logits, weight),
                      **{key: target - approx[key] for key in normalizer.APPROX})
        for i, signal in enumerate(normalizer.SIGNALS):
            gains[i, selected] = exact[selected] if signal == 'exact' else values[signal].cpu().numpy()
        assert np.isfinite(gains[:, selected]).all()
    ce[..., 0] = native
    return dict(ranks=rank, native_pair=pair, native=native, ce=ce, exact=exact,
                donor=donor.cpu().numpy().astype(np.int16), cosine=cosine.cpu().numpy(),
                support=support.cpu().numpy().astype(np.uint16), gains=gains,
                gain_positions=int(selected.sum()), native_pair_ce_max_error=native_error)


def decide(words, block, thresholds):
    return decisions(words[:, :-1], *(block[key] for key in ('ranks', 'donor', 'cosine', 'support', 'gains')),
                     thresholds)


def prefix_audit(arm, tokens, words, original, actions, weight, mean, thresholds):
    stop = (tokens.shape[1] - 1) // 2
    changed = tokens.clone()
    changed[:, stop:] = (changed[:, stop:] + 1) % arm.model.vocab
    other = read_batch(arm, changed, weight, mean, all_gains=True)
    updated, _, _, _ = decide(changed.cpu().numpy(), other, thresholds)
    for key in ('ranks', 'native_pair', 'donor', 'support'):
        np.testing.assert_array_equal(other[key][:, :stop], original[key][:, :stop], err_msg=key)
    np.testing.assert_allclose(other['cosine'][:, :stop], original['cosine'][:, :stop], atol=1e-10, rtol=0)
    np.testing.assert_allclose(other['ce'][:, :stop - 1], original['ce'][:, :stop - 1], atol=o.CE_ATOL, rtol=0)
    # Only gains at positions strictly before the final retained query are visible.
    np.testing.assert_allclose(other['gains'][:, :, :stop - 1], original['gains'][:, :, :stop - 1],
                               atol=mass.v.ATOL, rtol=0)
    for policy in POLICIES:
        np.testing.assert_array_equal(updated[policy][:, :stop], actions[policy][:, :stop], err_msg=policy)
    history_args = (original[key] for key in ('ranks', 'donor', 'cosine', 'support', 'gains'))
    normalizer.audit_prefix(*history_args, thresholds, stop)
    assert words.shape == tuple(tokens.shape)
    return len(words) * stop


def open_f14(u, tag):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    binding = dict(path=str(path), sha256=u.sha(path))
    manifest = u.read(path)
    assert manifest['kind'] == 'v5_ffn_normalizer'
    settings = u.read(normalizer.member(u, root, manifest, 'settings.json'))
    assert settings == manifest['settings'] and manifest['access_sha256'] == manifest['files']['access.json']
    tags = settings['runs']
    assert len(tags) == len(set(tags)) == 4 and set(tags) == set(mass.v.d.anchor.TAGS) == manifest['sources'].keys()
    assert settings['policies'] == list(normalizer.POLICIES) and settings['signals'] == list(normalizer.SIGNALS)
    assert settings['ks'] == list(normalizer.KS) and settings['metrics'] == list(normalizer.METRICS)
    assert settings['buckets'] == list(nr.BUCKETS) and settings['rank_pairs'] == [list(pair) for pair in mass.PAIRS]
    assert tuple(mass.PAIRS) == tuple(f.PAIRS[:3])
    assert settings['split_ranges'] == {key: list(span) for key, span in capture.SPLITS.items()}
    for filename, digest in manifest['code'].items():
        assert manifest['files']['src/' + Path(filename).name] == digest
    for role in ('history', 'prior', 'compact', 'admit'):
        assert settings[role] == manifest[role]
        mass.verify_binding(u, manifest[role])
    audited = u.read(normalizer.member(u, root, manifest, 'verification.json'))
    upstream = {}
    for role in ('history', 'admit'):
        bound = Path(manifest[role]['path'])
        parent = u.read(bound)
        assert parent['sources'] == manifest['sources'] and parent['upstream'] == manifest['upstream']
        assert parent['settings']['split_hashes'] == settings['split_hashes']
        upstream[role] = u.read(normalizer.member(u, bound.parent, parent, 'verification.json'))
    for run in tags:
        audit = audited[run]
        thresholds = audit['thresholds']
        assert audit['prefix_audit_passed'] and set(thresholds) == set(normalizer.METHODS)
        assert all(value is None or np.isfinite(value) for value in thresholds.values())
        assert thresholds[normalizer.EXACT] == upstream['history'][run]['thresholds']['H']
        for signal in compact.SIGNALS:
            policy = f'H_{signal}_sim'
            assert thresholds[policy] == upstream['admit'][run]['thresholds'][policy]
    return root, manifest, binding, audited


def f14_array(u, root, manifest, run, name):
    return np.load(normalizer.array_member(u, root, manifest, f'{run}/{name}.npz'), allow_pickle=False)


def audit_old(u, root, manifest, tag, source, arrays, rank_ce, pools, arm, weight, mean, thresholds, device):
    started = perf_counter()
    old = mass.TEST.start
    test = slice(old, old + BATCH)
    words = pools['test'][0][:BATCH]
    coords = {key: source['docs'][key][test] for key in ('line', 'index')}
    measured = read_batch(arm, capture.nt.ids(words, device), weight, mean, all_gains=True)
    np.testing.assert_array_equal(measured['ranks'], arrays['ranks'][test])
    np.testing.assert_array_equal(measured['native_pair'], arrays['native_pair'][test])
    np.testing.assert_allclose(measured['native'], source['arrays']['loss_native'][test], atol=o.CE_ATOL, rtol=0)
    exact = compact.exact_gain(rank_ce[test, ..., :3])
    np.testing.assert_allclose(measured['exact'], exact, atol=2 * o.CE_ATOL, rtol=0)
    actions, records, forced, _ = decide(words, measured, thresholds)
    with f14_array(u, root, manifest, tag, 'test_actions') as saved:
        np.testing.assert_array_equal(saved['policies'], normalizer.POLICIES)
        for key, value in coords.items():
            normalizer.equal(saved[key][:BATCH], value, key)
        for key in ('ranks', 'donor', 'support'):
            normalizer.equal(saved[key][:BATCH], measured[key], key)
        np.testing.assert_allclose(measured['cosine'], saved['cosine'][:BATCH], atol=1e-10, rtol=0)
        top16 = measured['gains'][normalizer.SIGNALS.index('top16')]
        np.testing.assert_allclose(top16, saved['top16_gains'][:BATCH], atol=mass.v.ATOL, rtol=0)
        np.testing.assert_array_equal(saved['recommended'][:BATCH], records[normalizer.PRIMARY]['recommended'])
        np.testing.assert_array_equal(saved['forced'][:BATCH], forced['top16'])
        _, suffix = admit.donor_context(words[:, :-1], measured['ranks'], measured['donor'][None])
        normalizer.equal(saved['donor_suffix_length'][:, :BATCH], suffix, 'suffix')
        np.testing.assert_array_equal(saved['primary_action'][:BATCH], actions[normalizer.PRIMARY])
        np.testing.assert_array_equal(saved['actions'][:, :BATCH], np.stack([actions[p] for p in normalizer.POLICIES]))
    tune = f.SPLITS['tune']
    with f14_array(u, root, manifest, tag, 'tune_positions') as saved:
        for key in coords:
            normalizer.equal(saved[key], source['docs'][key][tune], key)
        np.testing.assert_array_equal(saved['policies'], normalizer.METHODS)
        primary = normalizer.METHODS.index(normalizer.PRIMARY)
        record = dict(recommended=saved['recommended'], confidence=saved['cosine'])
        np.testing.assert_array_equal(saved['actions'][primary],
                                      history.apply_threshold(record, thresholds[normalizer.PRIMARY]))
        np.testing.assert_array_equal(saved['primary_action'], saved['actions'][primary])
    return dict(documents=BATCH, actions_exact=True, lines=coords['line'].tolist(),
                native_pair_ce_max_error=measured['native_pair_ce_max_error'], seconds=perf_counter() - started)


def held_data(u, manifest):
    extra, old = (u.ROOT / name for name in (sae.EXTRA_CORPUS, sae.ORIGINAL_CORPUS))
    extra_path = extra / 'manifest.json'
    digest = u.sha(extra_path)
    corpus = u.read(extra_path)
    sae.verify_extra_manifest(corpus, digest)
    binding = manifest['upstream'][str(extra)]
    assert digest == binding['manifest_sha256']
    names = ('train.npy', 'train_index.npy', 'groups.npy')
    files = {name: corpus['files'][name] for name in names}
    assert all(files[name] == binding['files'][name] for name in names)
    assert files['groups.npy'] == manifest['upstream'][str(old)]['files']['groups.npy']
    u.check_files(extra, files)
    train, ids, groups = (np.load(extra / name, mmap_mode='r', allow_pickle=False) for name in names)
    prefix = corpus['ranges']['original_train']
    end = sae.EXTRA_TRAIN[0]
    assert u.digest(train[:end]) == prefix['rows_sha256'] and u.digest(ids[:end]) == prefix['index_sha256']
    prior = manifest['upstream'][str(old)]
    old_train, old_ids = (np.load(old / name, mmap_mode='r', allow_pickle=False) for name in names[:2])
    assert len(old_train) == len(old_ids) == end
    assert u.digest(old_train) == prefix['rows_sha256'] and u.digest(old_ids) == prefix['index_sha256']
    assert u.sha(old / 'manifest.json') == prior['manifest_sha256']
    assert sae.EXTRA_VALIDATION[0] <= PREVIOUS_STOP <= START < STOP <= sae.EXTRA_VALIDATION[1]
    words, index = train[START:STOP], ids[START:STOP]
    assert words.shape == (2048, 257) and words.dtype == np.uint16 and len(index) == len(words)
    retained, audit = sae.disjoint_documents(train[:PREVIOUS_STOP], ids[:PREVIOUS_STOP], {'held': (words, index)})
    np.testing.assert_array_equal(retained['held'], np.arange(len(words)), err_msg=str(audit))
    coords = dict(line=np.arange(START, STOP), index=index)
    masks = capture.nt.data.test_masks(words, groups, batch=BATCH)
    assert tuple(masks) == nr.BUCKETS and masks['all'].all()
    return words, groups, coords, masks, dict(manifest_sha256=digest, files=files, sha256=u.digest(words, index),
                                              disjointness=audit, preceding_stop=PREVIOUS_STOP)


def switch_records(words, coords, block, actions, same):
    """Save a single row per switched query with actions for every policy."""
    codes = np.stack([actions[p] for p in POLICIES], axis=-1)
    doc, query = np.nonzero((codes != 0).any(axis=-1))
    past = block['donor'][doc, query]
    assert ((0 <= past) & (past < query)).all()
    ranks, ce = block['ranks'], block['ce']
    current_ranks = ranks[doc, query]
    donor_ranks = ranks[doc, past]
    donor_gains = block['gains'][:, doc, past].transpose(1, 0, 2)
    # Predicted gains use the current alternatives' physical expert order.
    same_rank3 = current_ranks[:, 2] == donor_ranks[:, 2]
    predicted = np.where(same_rank3[:, None, None], donor_gains, donor_gains[..., ::-1])
    return dict(line=coords['line'][doc], index=coords['index'][doc], position=query.astype(np.uint16),
                donor_position=past, cosine=block['cosine'][doc, query], support=block['support'][doc, query],
                same_input=same[doc, query], donor_ranks=donor_ranks, current_ranks=current_ranks,
                action=codes[doc, query], donor_input=words[doc, past], donor_answer=words[doc, past + 1],
                current_input=words[doc, query], current_answer=words[doc, query + 1],
                actual_gain=ce[doc, query, :1] - ce[doc, query, 1:], predicted_gain=predicted)


def evaluate(arm, words, coords, masks, weight, mean, thresholds, dest, device):
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    sums, placements, forced_counts, switches = [], [], [], []
    demand = np.zeros((len(normalizer.METHODS), 3), dtype=np.int64)
    gpu_seconds = prefix_seconds = 0.
    gain_positions = prefix_positions = 0
    max_native_error = 0.
    for start in range(0, len(words), BATCH):
        part = slice(start, start + BATCH)
        tokens = capture.nt.ids(words[part], device)
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        block = read_batch(arm, tokens, weight, mean, all_gains=start == 0)
        end.record()
        end.synchronize()
        gpu_seconds += begin.elapsed_time(end) / 1000
        gain_positions += block['gain_positions']
        max_native_error = max(max_native_error, block['native_pair_ce_max_error'])
        actions, _, forced, same = decide(words[part], block, thresholds)
        if start == 0:
            tick = perf_counter()
            prefix_positions = prefix_audit(arm, tokens, words[part], block, actions, weight, mean, thresholds)
            prefix_seconds = perf_counter() - tick
        masks_part = {key: mask[part] for key, mask in masks.items()}
        measured, placement = reduce_documents(block['ce'], masks_part, actions, same)
        sums.append(measured)
        placements.append(placement)
        forced_counts.append(np.stack([nr.document_sums(np.stack([forced[s] == rank for s in normalizer.SIGNALS]), masks_part)
                                       for rank in (1, 2)], axis=-1))
        switches.append(switch_records(words[part], {key: value[part] for key, value in coords.items()}, block, actions, same))
        for i, policy in enumerate(normalizer.METHODS):
            info = normalizer.lazy_demand(block['donor'], block['cosine'], block['support'], thresholds[policy])
            demand[i] += [info[key] for key in ('queries', 'unique_donors', 'extra_expert_positions')]
    np.savez_compressed(dest / 'switches.npz', policies=POLICIES, signals=normalizer.SIGNALS,
                        **{key: np.concatenate([batch[key] for batch in switches]) for key in switches[0]})
    n, (vocab, dim) = len(words) * (words.shape[1] - 1), weight.shape
    timing = dict(positions=n, gpu_seconds=gpu_seconds, wall_seconds=perf_counter() - started,
                  prefix_audit_seconds=prefix_seconds, prefix_retained_positions=prefix_positions,
                  max_native_pair_ce_error=max_native_error, gain_positions=gain_positions,
                  dense_extra_expert_positions=2 * n, exact_extra_vocab_projection_positions=len(f.PAIRS) * n,
                  exact_extra_vocab_projection_mac=len(f.PAIRS) * n * vocab * dim,
                  native_vocab_projection_mac=n * vocab * dim, grad_vocab_to_hidden_mac=gain_positions * vocab * dim,
                  similarity_mac=n * (words.shape[1] - 1) * dim,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return (np.concatenate(sums, axis=1), np.concatenate(placements, axis=1),
            np.concatenate(forced_counts, axis=1), demand, timing)


def run(name, source_tag, threads):
    import engine
    import probe_capture
    import universal as u

    assert name.isidentifier() and source_tag.isidentifier() and name != source_tag
    assert BATCH == o.BATCH == capture.BATCH
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (*capture.nt.ASSETS, sae.EXTRA_CORPUS)
    flags = [part for asset in assets for part in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    code = compact.snapshot(u, out)
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_ffn_validate.py'), *(Path(module.__file__).resolve()
             for module in (normalizer, admit, sys.modules['ffn_vectors'], sys.modules['ffn_same_recount'])))
    for path in paths:
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    root, manifest, binding, audited = open_f14(u, source_tag)
    words, groups, coords, masks, data = held_data(u, manifest)
    counts = np.stack([masks[bucket].sum(-1) for bucket in nr.BUCKETS], axis=-1)
    np.savez_compressed(out / 'documents.npz', **coords, **masks, counts=counts, buckets=nr.BUCKETS)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    checked, sources, verification = {}, {}, {}
    captures, lms, fingerprints = set(), set(), set()
    model_rows, cost_rows, forced_rows = [], [], []
    pooled_sums = pooled_placement = pooled_forced = None
    tags = manifest['settings']['runs']
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for tag in tags:
            source, arrays, rank_ce, identity = f.open_run(u, tag, checked)
            assert identity == manifest['sources'][tag]
            mass.v.teacher.allocation.check_splits(source)
            assert source['spans'] == f.SPLITS and source['split_hashes'] == manifest['settings']['split_hashes']
            pools, vocab = o.verified_pools(u, source, checked)
            provenance = source['provenance']
            capture_name = Path(provenance['path']).parent.name
            fingerprint, lm = (provenance['source'][key] for key in ('fingerprint', 'lm'))
            assert capture_name not in captures and lm not in lms and fingerprint not in fingerprints
            captures.add(capture_name)
            lms.add(lm)
            fingerprints.add(fingerprint)
            audit = audited[tag]
            assert fingerprint == audit['fingerprint'] and (capture_name, lm) == (audit['capture'], audit['lm'])
            assert vocab == len(groups) and data['files']['groups.npy'] == audit['groups_sha256']
            base = probe_capture.load_model(provenance['model'])
            assert engine.fingerprint(base) == fingerprint
            assert (base.dim, base.span, base.vocab) == (mass.v.DIM, capture.nt.data.SPAN, vocab)
            arm = o.frozen_arm(base)
            del base
            weight = arm.model.lm_head.weight.detach().double()
            mean = weight.mean(0)
            thresholds = audit['thresholds']
            old = audit_old(u, root, manifest, tag, source, arrays, rank_ce, pools, arm, weight, mean, thresholds, device)
            del source, arrays, rank_ce, pools
            dest = out / tag
            dest.mkdir()
            sums, placement, forced, demand, timing = evaluate(arm, words, coords, masks, weight, mean, thresholds, dest, device)
            assert engine.fingerprint(arm.model) == fingerprint
            assert all(not p.requires_grad and p.grad is None for p in arm.parameters())
            del arm, weight, mean
            sources[tag] = identity
            label = dict(run=tag, capture=capture_name, lm=lm)
            verification[tag] = dict(**label, fingerprint=fingerprint, thresholds=thresholds, original_test=old, held=timing)
            np.savez_compressed(dest / 'document_sums.npz', **coords, policies=POLICIES, buckets=nr.BUCKETS,
                                sums=sums, counts=counts, placement=placement, placement_fields=PLACEMENT,
                                forced_counts=forced, forced_signals=normalizer.SIGNALS, forced_ranks=[3, 4])
            model_rows.extend(summaries(label, sums, placement, counts, 1))
            forced_rows.extend(forced_summary(tag, forced))
            for policy, (queries, donors, positions) in zip(normalizer.METHODS, demand, strict=True):
                cost_rows.append(dict(run=tag, policy=policy, qualified_queries=int(queries),
                                      unique_donors=int(donors), extra_expert_positions=int(positions)))
            if pooled_sums is None:
                pooled_sums, pooled_placement, pooled_forced = sums, placement, forced
            else:
                pooled_sums += sums
                pooled_placement += placement
                pooled_forced += forced
            history.write_model_complete(progress, tag)
    assert captures == set(o.CAPTURES) and checked == manifest['upstream']
    models = len(tags)
    pooled = list(summaries(dict(run='pooled', capture='pooled', lm='pooled'), pooled_sums,
                            pooled_placement, counts, models))
    forced_rows.extend(forced_summary('pooled', pooled_forced))
    for filename, rows in (('model_summary', model_rows), ('pooled', pooled), ('forced', forced_rows),
                           ('paired', list(paired(pooled_sums, counts, models))), ('lazy_demand', cost_rows)):
        nr.write_csv(out / f'{filename}.csv', rows)
    u.save(out / 'verification.json', verification)
    settings = dict(command=[sys.executable, *sys.argv], source=binding, runs=tags, rows=[START, STOP],
                    policies=POLICIES, signals=normalizer.SIGNALS, buckets=nr.BUCKETS, batch=BATCH, threads=threads,
                    device=str(device), gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                    torch=str(torch.__version__), numpy=np.__version__, tf32=False, deterministic=True, updates=0,
                    coordinates='Line is the zero-based corpus row. Position t predicts token t+1. Index is the original corpus record.',
                    switches='Action 0 uses current ranks 1 and 2. Actions 1 and 2 pair current rank 1 with rank 3 or 4. Action 3 averages both swap outcomes. Gain columns follow current alternate rank order. Predicted gains come from the donor and are mapped by expert ID.',
                    denominator='All positions in each original bucket. Both primary site masks return to native outside their subset.',
                    timing='GPU time includes the frozen prefix, separate H encode, retrieval, exact pair scoring and donor gains. Wall time includes reductions and switch export. The suffix audit is charged separately. Hypothetical demand counts each threshold-qualified donor once in its document before checking donor gain.',
                    bootstrap=dict(seed=SEED, draws=DRAWS, intervals=[.95, .975], unit='paired document shared across four fixed models',
                                   sign='policy minus reference'))
    u.save(out / 'settings.json', settings)
    for identity in sources.values():
        for parent in (identity, identity['source'], identity['source']['source']):
            mass.verify_binding(u, parent)
    nr.verify_upstream(u, checked, {})
    assert u.sha(Path(binding['path'])) == binding['sha256'] and u.sha(receipt) == access
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_ffn_validate', source=binding, sources=sources, upstream=checked, data=data,
                     code=code, access_sha256=access, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def forced_summary(tag, counts):
    totals = counts.sum(axis=1)
    for s, signal in enumerate(normalizer.SIGNALS):
        for b, bucket in enumerate(nr.BUCKETS):
            rank3, rank4 = totals[s, b]
            yield dict(run=tag, signal=signal, bucket=bucket, rank3=int(rank3), rank4=int(rank4),
                       supported=int(rank3 + rank4))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--source', required=True)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args(argv)
    return run(args.name, args.source, args.threads)


if __name__ == '__main__':
    main()
