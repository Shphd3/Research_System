"""Separate admission from partner selection on fixed causal F10 donors."""
import argparse
from itertools import islice
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import ffn_compact as compact
from ffn_same_recount import equal, member


history, same = compact.history, compact.same
mass, f, o, nr, capture = compact.mass, compact.f, compact.o, compact.nr, compact.capture
VIEWS = ('H', 'X')
SIGNALS, METRICS = compact.SIGNALS, compact.METRICS
PRIMARY, EXACT = 'H_target_sim', 'H_exact_sim'
METHODS = tuple(f'{v}_{s}_{a}' for v in VIEWS for s in SIGNALS for a in ('sim', 'gain')) + (
    'H_target_suffix', 'H_exact_suffix')
PRIMARY_CONTROLS = ('H_target_sim_rank3', 'H_target_sim_flipped', 'H_target_sim_uniform')
EXACT_CONTROLS = tuple('H_exact_sites_' + s for s in (*SIGNALS, 'uniform', 'rank3'))
PRIMARY_FORCED = ('H_target_sites_exact', 'H_target_sites_centered')
POLICIES = ('native', *METHODS, *PRIMARY_CONTROLS, *EXACT_CONTROLS, *PRIMARY_FORCED)
EXACT_SITE_POLICIES = (EXACT, *EXACT_CONTROLS)
PLACEMENT = (*history.PLACEMENT, 'same_input_switched', 'different_input_switched', 'suffix_tokens_switched')
SPLITS = ('tune', 'test')


def donor_context(words, ranks, donor):
    """Measure ordered-pair support and visible suffix length at fixed donors."""
    length = words.shape[1]
    positions = np.arange(length)
    support = np.empty(words.shape, dtype=np.uint16)
    suffix = np.zeros(donor.shape, dtype=np.uint16)
    for lo in range(0, len(words), history.BATCH):
        part = slice(lo, lo + history.BATCH)
        top = ranks[part, :, :2]
        eligible = (positions[:, None] > positions) & (top[:, :, None] == top[:, None, :]).all(-1)
        support[part] = eligible.sum(-1)
        equal_words = words[part, :, None] == words[part, None, :]
        lengths = same.suffix_lengths(equal_words)
        for indices, output in zip(donor[:, part], suffix[:, part], strict=True):
            assert np.array_equal(indices >= 0, support[part] > 0)
            assert (indices[support[part] == 0] == -1).all()
            doc, query = np.nonzero(indices >= 0)
            past = indices[doc, query]
            assert (past < query).all() and eligible[doc, query, past].all()
            output[doc, query] = lengths[doc, query, past]
    return support, suffix


def donor_partners(ranks, donor, gains):
    """Return voluntary and forced swaps, mapping donor ranks through expert ID."""
    doc, query = np.nonzero(donor >= 0)
    past = donor[doc, query]
    assert (past < query).all()
    np.testing.assert_array_equal(ranks[doc, query, :2], ranks[doc, past, :2])
    scores = gains[:, doc, past]
    best = scores.argmax(-1)
    top = scores.max(-1)
    partner = ranks[doc, past, best + 2]
    matching = ranks[doc, query, 2:] == partner[..., None]
    assert (matching.sum(-1) == 1).all()
    chosen = 1 + matching.argmax(-1)
    shape = (len(SIGNALS), *donor.shape)
    forced = np.zeros(shape, dtype=np.uint8)
    recommended = np.zeros_like(forced)
    confidence = np.zeros(shape, dtype=np.float64)
    forced[:, doc, query] = chosen
    recommended[:, doc, query] = np.where(top > 0, chosen, 0)
    confidence[:, doc, query] = np.maximum(top, 0.)
    return recommended, forced, confidence


def recommendations(words, ranks, donor, sim, gains):
    support, suffix = donor_context(words, ranks, donor)
    records, forced = {}, {}
    for i, view in enumerate(VIEWS):
        requested, forced[view], best = donor_partners(ranks, donor[i], gains)
        for j, signal in enumerate(SIGNALS):
            admissions = {'sim': sim[i], 'gain': best[j]}
            if view == 'H' and signal in ('target', 'exact'):
                admissions['suffix'] = suffix[i]
            for admission, confidence in admissions.items():
                key = f'{view}_{signal}_{admission}'
                records[key] = dict(recommended=requested[j], confidence=confidence, support=support)
    return records, forced, suffix


def audit_prefix(words, ranks, donor, sim, gains, stop):
    """Perturb data beyond the known prefix, including the last query's answer."""
    changed_words, changed_ranks, changed_gains = words.copy(), ranks.copy(), gains.copy()
    changed_words[:, stop:] ^= 1
    changed_ranks[:, stop:] = (changed_ranks[:, stop:] + 1) % f.EXPERTS
    changed_gains[:, :, stop - 1:] = 1. - changed_gains[:, :, stop - 1:, ::-1]
    original, forced, suffix = recommendations(words[:, :stop], ranks[:, :stop], donor[..., :stop],
                                                sim[..., :stop], gains[:, :, :stop])
    # Rebuild valid synthetic records for mutated suffix queries. The retained
    # F10 decisions remain pinned and no retained query can point into this suffix.
    changed_donor, changed_sim = donor.copy(), sim.copy()
    for query in range(stop, words.shape[1]):
        eligible = (changed_ranks[:, :query, :2] == changed_ranks[:, query:query + 1, :2]).all(-1)
        latest = np.where(eligible, np.arange(query), -1).max(-1)
        changed_donor[..., query] = latest
        changed_sim[..., query] = np.where(latest >= 0, 0., -np.inf)
    other, other_forced, other_suffix = recommendations(changed_words, changed_ranks, changed_donor,
                                                         changed_sim, changed_gains)
    np.testing.assert_array_equal(suffix, other_suffix[..., :stop])
    for view in VIEWS:
        np.testing.assert_array_equal(forced[view], other_forced[view][..., :stop])
    for policy in METHODS:
        for key, value in original[policy].items():
            np.testing.assert_array_equal(value, other[policy][key][..., :stop], err_msg=f'{policy}/{key}')


def fixed_sites(actions, forced):
    primary, exact = actions[PRIMARY], actions[EXACT]
    primary_sites, exact_sites = primary != 0, exact != 0
    controls = dict(zip(PRIMARY_CONTROLS, compact.fixed_controls(primary).values(), strict=True))
    for signal, action in zip(SIGNALS, forced['H'], strict=True):
        controls['H_exact_sites_' + signal] = np.where(exact_sites, action, 0)
    controls['H_exact_sites_uniform'] = exact_sites.astype(np.uint8) * same.UNIFORM
    controls['H_exact_sites_rank3'] = exact_sites.astype(np.uint8)
    for signal in ('exact', 'centered'):
        controls['H_target_sites_' + signal] = np.where(primary_sites, forced['H'][SIGNALS.index(signal)], 0)
    for policy, action in controls.items():
        sites = exact_sites if policy in EXACT_CONTROLS else primary_sites
        np.testing.assert_array_equal(action != 0, sites, err_msg=policy)
    np.testing.assert_array_equal(controls['H_exact_sites_exact'], exact)
    return controls


def load_split(u, archives, tag, split, coords, words, ranks, ce):
    inputs, manifests = archives
    name = f'{tag}/{split}_positions.npz'
    paths = {key: member(u, inputs[key], manifests[key], name) for key in ('history', 'compact')}
    for key in paths:
        manifest = manifests[key]
        assert manifest['settings']['arrays'][name] == manifest['files'][name]
    labels = history.ACTIONS[:len(history.METHODS)] if split == 'tune' else history.ACTIONS
    with np.load(paths['history'], allow_pickle=False) as saved:
        for key, value in dict(**coords, methods=history.METHODS, policies=labels).items():
            equal(saved[key], value, key)
        ix = [history.METHODS.index(view) for view in VIEWS]
        fields = {key: saved[key][ix] for key in ('donor', 'confidence', 'support', 'recommended', 'same_input')}
        old = saved['actions'][[labels.index(v + '_tuned') for v in VIEWS]]
    with np.load(paths['compact'], allow_pickle=False) as saved:
        for key, value in coords.items():
            equal(saved[key], value, key)
        if split == 'test':
            equal(saved['ranks'], ranks, 'F12 ranks')
            equal(saved['policies'], compact.POLICIES, 'F12 policies')
        gains = saved['gains']
    shape = (len(VIEWS), *words.shape)
    for field, dtype in (('donor', np.int16), ('confidence', np.float64), ('support', np.uint16),
                         ('recommended', np.uint8), ('same_input', np.bool_)):
        assert fields[field].shape == shape and fields[field].dtype == dtype, field
    assert old.shape == shape and old.dtype == np.uint8 and (old <= 2).all()
    assert gains.shape == (len(SIGNALS), *words.shape, 2) and gains.dtype == np.float64
    assert np.isfinite(gains).all()
    equal(gains[SIGNALS.index('exact')], compact.exact_gain(ce), 'F12 exact gains')
    supported = fields['donor'] >= 0
    sim = fields['confidence']
    assert np.isfinite(sim[supported]).all() and np.isneginf(sim[~supported]).all()
    started = perf_counter()
    records, forced, suffix = recommendations(words, ranks, fields['donor'], sim, gains)
    for i, view in enumerate(VIEWS):
        record = records[f'{view}_exact_sim']
        equal(record['recommended'], fields['recommended'][i], f'{view} F10 recommendation')
        equal(record['support'], fields['support'][i], f'{view} F10 support')
        equal(suffix[i] > 0, fields['same_input'][i], f'{view} F10 same input')
    b = slice(0, history.BATCH)
    audit_prefix(words[b], ranks[b], fields['donor'][:, b], sim[:, b], gains[:, b], words.shape[1] // 2)
    evidence = dict(files={key: manifests[key]['files'][name] for key in paths},
                    supported_positions={view: int(supported[i].sum()) for i, view in enumerate(VIEWS)},
                    gain_input_bytes=gains.nbytes, archived_donor_input_bytes=sum(a.nbytes for a in fields.values()),
                    suffix_equality_cells=words.size * words.shape[1],
                    decision_and_audit_seconds=perf_counter() - started)
    return records, forced, suffix, old, evidence


def score_documents(values, masks, actions, suffix, policies):
    """Reduce document totals and independently check outcomes from raw positions."""
    indices = [mass.METRICS.index(key) for key in METRICS]
    sums, placement = [], []
    for policy in policies:
        action = actions[policy]
        uniform = action == same.UNIFORM
        switched = action != 0
        if policy.endswith('_uniform'):
            weights = np.stack((2 * (~uniform), uniform, uniform), axis=-1) * (mass.PERMUTATIONS // 2)
            measured, events = history.score_documents(values, masks, weights=weights)
        else:
            measured, events = history.score_documents(values, masks, actions=action)
        left, right = (np.take_along_axis(values, np.where(uniform, rank, action)[..., None, None],
                                         axis=-2).squeeze(-2) for rank in (1, 2))
        raw = .5 * (left[..., indices] + right[..., indices])
        worse = .5 * ((left[..., 0] > values[..., 0, 0]).astype(np.float64) + (right[..., 0] > values[..., 0, 0]))
        # Controls share the H donor associated with their fixed sites.
        prefix = suffix[1 if policy.startswith('X_') else 0]
        flags = np.stack((switched & (prefix > 0), switched & (prefix == 0), switched * prefix))
        placement_by_doc = np.concatenate((events, nr.document_sums(flags, masks).transpose(1, 0, 2)), axis=1)
        measured = measured[:, indices]
        for i, bucket in enumerate(nr.BUCKETS):
            mask = masks[bucket]
            np.testing.assert_allclose(measured[:, :, i].sum(0), raw[mask].sum(0), atol=1e-12, rtol=1e-12)
            counts = [switched[mask].sum(), worse[mask].sum(), *flags[:, mask].sum(1)]
            np.testing.assert_array_equal(placement_by_doc[:, :, i].sum(0), counts)
        np.testing.assert_array_equal(placement_by_doc[:, 2:4].sum(1), placement_by_doc[:, 0])
        sums.append(measured)
        placement.append(placement_by_doc)
    return np.stack(sums), np.stack(placement)


def summary_rows(label, sums, placement, counts, models):
    totals, events, denominators = sums.sum(1), placement.sum(1), counts.sum(0) * models
    for p, policy in enumerate(POLICIES):
        for b, bucket in enumerate(nr.BUCKETS):
            n = int(denominators[b])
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


def exact_pairs():
    uniform = 'H_exact_sites_uniform'
    return (*((p, EXACT) for p in EXACT_CONTROLS), *((p, uniform) for p in EXACT_SITE_POLICIES if p != uniform))


def paired_rows(sums, model_counts, policies, pairs, population, *, draws=nr.DRAWS):
    models = len(sums)
    counts = model_counts.sum(0)
    pending = iter(dict.fromkeys(pairs))
    while batch := list(islice(pending, 4)):
        delta = np.concatenate([sums[:, policies.index(p)] - sums[:, policies.index(r)] for p, r in batch], axis=2)
        labels = (dict(population=population, policy=p, reference=r, metric=m, bucket=b)
                  for p, r in batch for m in METRICS for b in nr.BUCKETS)
        stats = nr.bootstrap(models * delta, counts, seed=f.SEED, draws=draws)
        yield from (dict(**label, **stat) for label, stat in zip(labels, stats, strict=True))


def open_compact(u, tag, tags, f10, history_binding, prior_binding):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_ffn_compact'
    u.check_files(root, manifest['files'])
    settings = u.read(root / 'settings.json')
    assert settings == manifest['settings']
    assert manifest['history'] == settings['history'] == history_binding
    assert manifest['prior'] == settings['prior'] == prior_binding
    assert manifest['sources'] == f10['sources'] and manifest['upstream'] == f10['upstream']
    assert set(settings['runs']) == set(tags) and len(settings['runs']) == len(tags)
    assert settings['split_ranges'] == f10['settings']['split_ranges']
    assert settings['split_hashes'] == f10['settings']['split_hashes']
    assert settings['signals'] == list(SIGNALS) and settings['rank_pairs'] == [list(pair) for pair in mass.PAIRS]
    assert settings['axes']['gains'] == ['signal', 'document', 'position', 'donor_alternative_rank']
    assert manifest['files']['access.json'] == manifest['access_sha256']
    for name, sha in manifest['code'].items():
        assert manifest['files']['src/' + Path(name).name] == sha
    for name, sha in settings['arrays'].items():
        assert manifest['files'][name] == sha
    assert u.sha(path) == digest
    return root, manifest, dict(path=str(path), sha256=digest)


def run(name, tags, compact_tag, history_tag, prior_tag, threads):
    import universal as u

    names = (name, compact_tag, history_tag, prior_tag, *tags)
    assert len(set(names)) == len(names) and all(tag.isidentifier() and tag != 'pooled' for tag in names)
    assert len(tags) == 4 and set(tags) == set(mass.v.d.anchor.TAGS)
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
    for path in (script, script.with_name('test_ffn_admit.py'), Path(member.__code__.co_filename).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    prior_root, prior, prior_binding = history.archive_input(u, prior_tag, tags)
    history_root, f10, history_binding = same.open_history(u, history_tag, tags, prior, prior_binding)
    compact_root, f12, compact_binding = open_compact(u, compact_tag, tags, f10, history_binding, prior_binding)
    archives = (dict(history=history_root, compact=compact_root), dict(history=f10, compact=f12))
    old = u.read(member(u, history_root, f10, 'verification.json'))
    compact_audit = u.read(member(u, compact_root, f12, 'verification.json'))
    split_hashes = f10['settings']['split_hashes']
    checked, sources, audits = {}, {}, {}
    captures, fingerprints, lms = set(), set(), set()
    model_rows, tuning, all_sums, all_placement, at_sites, site_counts = [], [], [], [], [], []
    spans = {'tune': f.SPLITS['tune'], 'test': mass.TEST}
    test = spans['test']
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for tag in tags:
            source, arrays, rank_ce, identity = f.open_run(u, tag, checked)
            assert identity == f10['sources'][tag] == prior['sources'][tag] == f12['sources'][tag]
            mass.v.teacher.allocation.check_splits(source)
            assert all(source['spans'][key] == span for key, span in spans.items())
            assert source['split_hashes'] == split_hashes and split_hashes['test'] == prior['settings']['split_sha256']
            pools, vocab = o.verified_pools(u, source, checked)
            provenance = source['provenance']
            capture_name = Path(provenance['path']).parent.name
            fingerprint, lm = (provenance['source'][key] for key in ('fingerprint', 'lm'))
            assert capture_name not in captures and fingerprint not in fingerprints and lm not in lms
            captures.add(capture_name)
            fingerprints.add(fingerprint)
            lms.add(lm)
            assert old[tag]['prefix_audit_passed'] and compact_audit[tag]['prefix_audit_passed']
            assert old[tag]['model_sha256'] == compact_audit[tag]['fingerprint'] == fingerprint
            docs = source['docs']
            if not sources:
                reference = docs
            else:
                for key in reference:
                    equal(docs[key], reference[key], key)
            sources[tag] = identity
            label = dict(run=tag, capture=capture_name, lm=lm)
            masks = {key: docs[key][test] for key in nr.BUCKETS}
            counts = np.stack([masks[b].sum(-1) for b in nr.BUCKETS], axis=-1)
            assert masks['all'].shape == (512, 256) and masks['all'].all()
            ce = rank_ce[..., :len(mass.PAIRS)]
            dest = out / tag
            dest.mkdir()
            thresholds, decisions = {}, {}
            for split in SPLITS:
                span = spans[split]
                coords = {key: docs[key][span] for key in ('line', 'index')}
                words, ids = pools[split]
                equal(ids, coords['index'], split + ' document IDs')
                ranks = arrays['ranks'][span]
                records, forced, suffix, archived, decisions[split] = load_split(
                    u, archives, tag, split, coords, words[:, :-1], ranks, ce[span])
                if split == 'tune':
                    started = perf_counter()
                    for policy in METHODS:
                        thresholds[policy], candidates = history.tune_threshold(records[policy], ce[span])
                        tuning.extend(dict(**label, policy=policy, **row) for row in candidates)
                    decisions[split]['threshold_seconds'] = perf_counter() - started
                    for view in VIEWS:
                        assert thresholds[f'{view}_exact_sim'] == old[tag]['thresholds'][view]
                actions = {p: history.apply_threshold(records[p], thresholds[p]) for p in METHODS}
                for i, view in enumerate(VIEWS):
                    equal(actions[f'{view}_exact_sim'], archived[i], f'{split}/{view} F10 tuned actions')
                if split == 'test':
                    actions['native'] = np.zeros(words[:, :-1].shape, dtype=np.uint8)
                    actions.update(fixed_sites(actions, forced))
                    np.savez_compressed(dest / 'test_actions.npz', **coords, policies=POLICIES, views=VIEWS,
                                        actions=np.stack([actions[p] for p in POLICIES]), donor_suffix_length=suffix)
            group_path = u.ROOT / capture.sae_collect.EXTRA_CORPUS / 'groups.npy'
            group_sha = checked[str(group_path.parent)]['files'][group_path.name]
            assert u.sha(group_path) == group_sha == old[tag]['groups_sha256'] == compact_audit[tag]['groups_sha256']
            groups = np.load(group_path, mmap_mode='r', allow_pickle=False)
            assert groups.shape == (vocab,)
            target_groups = groups[words[:, 1:]]
            equal(target_groups <= 1, masks['common'], 'common targets')
            equal(target_groups > 1, masks['tail'], 'tail targets')
            prior_member = f'{tag}/test_metrics.npz'
            assert prior['files'][prior_member] == old[tag]['test_metrics_sha256'] == compact_audit[tag]['test_metrics_sha256']
            values, _, checks = history.archived_metrics(prior_root, prior, tag, coords, masks, counts, ranks,
                                                         arrays['feature_current'][test], target_groups, ce[test])
            started = perf_counter()
            sums, placement = score_documents(values, masks, actions, suffix, POLICIES)
            restricted = {key: mask & (actions[EXACT] != 0) for key, mask in masks.items()}
            exact_counts = np.stack([restricted[key].sum(-1) for key in nr.BUCKETS], axis=-1)
            exact_sums, exact_placement = score_documents(values, restricted, actions, suffix, EXACT_SITE_POLICIES)
            scoring_seconds = perf_counter() - started
            np.testing.assert_array_equal(exact_placement[:, :, 0], np.broadcast_to(exact_counts, exact_placement[:, :, 0].shape))
            all_sums.append(sums)
            all_placement.append(placement)
            at_sites.append(exact_sums)
            site_counts.append(exact_counts)
            model_rows.extend(summary_rows(label, sums, placement, counts, 1))
            np.savez_compressed(dest / 'document_sums.npz', **coords, counts=counts, policies=POLICIES,
                                buckets=nr.BUCKETS, metrics=METRICS, placement_fields=PLACEMENT, sums=sums,
                                placement=placement, exact_site_policies=EXACT_SITE_POLICIES,
                                exact_site_sums=exact_sums, exact_site_counts=exact_counts)
            audits[tag] = dict(**label, fingerprint=fingerprint, thresholds=thresholds, splits=decisions,
                               scoring_seconds=scoring_seconds, prior_values=checks, groups_sha256=group_sha,
                               test_metrics_sha256=prior['files'][prior_member], executed_model_forward_mac=0,
                               executed_vocab_projection_mac=0, executed_cosine_mac=0)
            history.write_model_complete(progress, tag)
    assert captures == set(o.CAPTURES) and checked == f10['upstream'] == prior['upstream'] == f12['upstream']
    sums = np.stack(all_sums)
    models = len(tags)
    pooled = list(summary_rows(dict(run='pooled', capture='pooled', lm='pooled'), sums.sum(0),
                               np.stack(all_placement).sum(0), counts, models))
    assert {row['n'] for row in model_rows if row['bucket'] == 'all'} == {compact.N_TEST}
    assert {row['n'] for row in pooled if row['bucket'] == 'all'} == {524288}
    comparisons = [(p, r) for r in ('native', PRIMARY) for p in POLICIES if p != r]
    comparisons.extend(exact_pairs())
    full = list(paired_rows(sums, np.broadcast_to(counts, (models, *counts.shape)), POLICIES, comparisons, 'full_test'))
    lookup = {(row['policy'], row['bucket']): row for row in pooled}
    for row in full:
        p, r = (lookup[row[key], row['bucket']] for key in ('policy', 'reference'))
        assert row['n'] == p['n'] == r['n'] and row['n_models'] == models
        if row['n']:
            metric = row['metric']
            np.testing.assert_allclose(row['point'], p[metric] - r[metric], atol=1e-12, rtol=1e-12)
    site_sums, model_sites = np.stack(at_sites), np.stack(site_counts)
    paired_sites = list(paired_rows(site_sums, model_sites, EXACT_SITE_POLICIES, exact_pairs(), 'H_exact_sim_sites'))
    for row in paired_sites:
        assert row['n'] == int(model_sites[..., nr.BUCKETS.index(row['bucket'])].sum())
    for filename, rows in (('model_summary', model_rows), ('pooled', pooled), ('tune', tuning), ('paired', full + paired_sites)):
        nr.write_csv(out / f'{filename}.csv', rows)
    u.save(out / 'verification.json', audits)
    arrays = {path.relative_to(out).as_posix(): u.sha(path) for path in sorted(out.glob('*/*.npz'))}
    settings = dict(command=[sys.executable, *sys.argv], runs=tags, compact=compact_binding, history=history_binding,
                    prior=prior_binding, device='cpu', threads=threads, deterministic=True, torch=str(torch.__version__),
                    numpy=np.__version__, python=sys.version, primary=PRIMARY, policies=POLICIES, methods=METHODS,
                    signal_order=SIGNALS, rank_pairs=mass.PAIRS, split_ranges=capture.SPLITS, split_hashes=split_hashes,
                    buckets=nr.BUCKETS, metrics=METRICS, quantiles=history.QUANTILES, arrays=arrays,
                    admission='Reuse the exact F10 X or H donor and ordered Top-2 eligibility across signals. Admission uses archived cosine, best positive donor gain, or contiguous suffix length at that same donor. Equal suffix lengths receive the same confidence. Select each threshold on TUNE only with F10 quantiles and abstention.',
                    partner='Voluntary native wins zero-gain ties. A tie between alternates selects donor rank 3. Force policies choose the best alternate even when both gains are nonpositive, then map by expert ID. Uniform averages the two alternate outcomes and hurt indicators.',
                    suffix='Switch coverage for the suffix and cosine admissions is measured on TEST after each threshold is frozen on TUNE. Suffix length zero means different input at a supported donor.',
                    cost='No model, cosine retrieval or output head runs in F13. The input files bind archived F10 retrieval and F12 signal costs. F13 records CPU selection and scoring times and input payload sizes.',
                    action_codes=['native', 'rank3', 'rank4', 'uniform_expected'],
                    bootstrap=dict(seed=f.SEED, draws=nr.DRAWS, unit='shared paired documents with four fixed models',
                                   denominator='sampled model positions in the named population', sign='policy minus reference'))
    u.save(out / 'settings.json', settings)
    for binding in (compact_binding, history_binding, prior_binding, prior['baseline'], prior['teacher'], prior['direction']):
        mass.verify_binding(u, binding)
    for identity in sources.values():
        for binding in (identity, identity['source'], identity['source']['source']):
            mass.verify_binding(u, binding)
    nr.verify_upstream(u, checked, {})
    assert u.sha(receipt) == access
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_ffn_admit', sources=sources, upstream=checked, compact=compact_binding,
                     history=history_binding, prior=prior_binding, code=code, access_sha256=access, settings=settings))
    sealed = u.read(out / 'manifest.json')['files']
    assert all(sealed[key] == digest for key, digest in arrays.items())
    u.check_files(out, sealed)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--compact', required=True)
    parser.add_argument('--history', required=True)
    parser.add_argument('--prior', required=True)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.compact, args.history, args.prior, args.threads)


if __name__ == '__main__':
    main()
