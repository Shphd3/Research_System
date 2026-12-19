"""Decompose frozen FFN swap losses on the sealed F08 TEST positions."""
import argparse
from itertools import islice, permutations
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import ffn_vectors as v
import review_mass


f, o, nr, capture = v.f, v.o, v.nr, v.capture
TEST = v.SPLITS['test']
PAIRS, METRICS = v.d.PAIRS, review_mass.METRICS
ORIGINAL = ('native', 'vector_RX', 'actual_vector_RX', 'exact_vector', 'peer_direct', 'vector_RX_displaced', 'oracle')
MATCHED = ('vector_RX', 'actual_vector_RX', 'exact_vector', 'peer_direct')
PLACEBOS = tuple(policy + '_placebo' for policy in MATCHED)
POLICIES = (*ORIGINAL, *PLACEBOS)
NONDEPLOYABLE = (*PLACEBOS, *(policy for policy in ORIGINAL if policy in v.DIAGNOSTIC))
ORDERS = tuple(permutations(range(f.EXPERTS)))
QUARTILES, PERMUTATIONS = (.25, .5, .75), 32
N_BINS = len(ORDERS) * 16
RESUME_FILES = {
    'src/ffn_mass.py': 'ff4d8be858dbdc593ba0ad5c3754448817a1767b13dfc854bd32240c01d25d7a',
    'f03cap1/test_metrics.npz': 'ed65671fd7d7397adb6b83b0f4feb89b32555f950f59f0de4f09887ac2e3da94',
    'f03cap2/test_metrics.npz': '29f651aed9afe138838c7049cf64597798d6de167230e470a33c588119005ca4',
    'f03cap3/test_metrics.npz': '30870157498557136e381cbde8a846009e718594b4f9e161226149b4eac2c7c8',
}
RESUME_TAGS = ('f03cap1', 'f03cap2', 'f03cap3')


def strata(scores, ranks):
    """Use pooled TEST router scores per model, in archived native rank order."""
    ordered = np.take_along_axis(scores.astype(np.float64), ranks, axis=-1).reshape(-1, f.EXPERTS)
    gaps = ordered[:, :2] - ordered[:, 1:3]
    flat_ranks = ranks.reshape(-1, f.EXPERTS)
    rank_keys = np.ravel_multi_index(flat_ranks.T, (f.EXPERTS,) * f.EXPERTS)
    order_keys = np.ravel_multi_index(np.asarray(ORDERS).T, (f.EXPERTS,) * f.EXPERTS)
    order_ids = np.searchsorted(order_keys, rank_keys)
    assert np.array_equal(order_keys[order_ids], rank_keys)
    bins = np.empty(len(gaps), dtype=np.uint16)
    for order in np.unique(order_ids):
        keep = np.flatnonzero(order_ids == order)
        cuts = np.quantile(gaps[keep], QUARTILES, axis=0)
        first, second = (np.searchsorted(cuts[:, j], gaps[keep, j], side='right') for j in range(2))
        bins[keep] = 16 * order + 4 * first + second
    return bins.reshape(ranks.shape[:-1])


def donor_draws(bins, rng, draws):
    flat = bins.ravel()
    counts = np.bincount(flat, minlength=N_BINS)
    ordered = flat.argsort(kind='stable')
    blocks = np.split(ordered, counts.cumsum()[:-1])
    for _ in range(draws):
        donor = np.arange(len(flat))
        for block in blocks:
            if len(block) > 1:
                donor[block] = rng.permutation(block)
        yield donor


def matched_counts(bins, actions, *, draws=PERMUTATIONS):
    """Count received actions from shared permutations, before scoring any outcome."""
    flat = actions.reshape(len(actions), -1)
    positions = np.arange(bins.size)
    docs = positions // bins.shape[1]
    n_choices = len(PAIRS)
    offsets = n_choices * bins.ravel().astype(np.int64)

    def margins(choices):
        return np.stack([np.bincount(offsets + row, minlength=N_BINS * n_choices) for row in choices])

    expected = margins(flat)
    counts = np.zeros((*flat.shape, n_choices), dtype=np.int64)
    policy = np.arange(len(flat))[:, None]
    same_position = same_doc = 0
    same_action = np.zeros(len(flat), dtype=np.int64)
    for donor in donor_draws(bins, np.random.default_rng(f.SEED), draws):
        assigned = flat[:, donor]
        np.testing.assert_array_equal(margins(assigned), expected)
        counts[policy, positions, assigned] += 1
        same_position += np.count_nonzero(donor == positions)
        same_doc += np.count_nonzero(docs[donor] == docs)
        same_action += (assigned == flat).sum(-1)
    np.testing.assert_array_equal(counts.sum(-1), np.full(flat.shape, draws))
    sizes = np.bincount(bins.ravel(), minlength=N_BINS)
    denom = draws * len(positions)
    audit = dict(possible_bins=N_BINS, empty_bins=int((sizes == 0).sum()), singleton_bins=int((sizes == 1).sum()),
                 positions=len(positions), mean_same_position=same_position / denom, mean_same_document=same_doc / denom,
                 mean_same_action=(same_action / denom).tolist(), bin_sizes=sizes.tolist())
    return counts.reshape(*actions.shape, n_choices), audit


def open_baseline(u, tag, tags):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_ffn_vectors'
    u.check_files(root, manifest['files'])
    settings = u.read(root / 'settings.json')
    assert settings == manifest['settings'] and settings['scope'] == 'anchor'
    assert set(tags) == set(settings['runs']) == manifest['sources'].keys()
    assert settings['rank_pairs'] == [list(pair) for pair in PAIRS]
    assert settings['split_ranges'] == {name: list(span) for name, span in capture.SPLITS.items()}
    assert settings['policies'] == list(v.POLICIES) and settings['archived_policies'] == list(v.ARCHIVED)
    assert settings['diagnostic_policies'] == list(v.DIAGNOSTIC)
    assert manifest['files']['access.json'] == manifest['access_sha256']
    for name, sha in manifest['code'].items():
        assert manifest['files']['src/' + Path(name).name] == sha
    for name, sha in settings['arrays'].items():
        assert manifest['files'][name] == sha
    assert u.sha(path) == digest
    return root, manifest, dict(path=str(path), sha256=digest)


def action_member(root, manifest, tag):
    relative = f'{tag}/test_actions.npz'
    assert manifest['settings']['arrays'][relative] == manifest['files'][relative]
    return np.load(v.route.report.member(root, manifest, relative), allow_pickle=False)


def read_actions(root, manifest, direction_root, direction, tag, coords, ranks, shape):
    with action_member(root, manifest, tag) as archive:
        expected = dict(**coords, ranks=ranks, policies=v.POLICIES, rank_pairs=PAIRS,
                        donor=np.roll(np.arange(shape[0]), 1))
        for key, value in expected.items():
            np.testing.assert_array_equal(archive[key], value, err_msg=f'{tag}/{key}')
        actions, scores, ce = (archive[key] for key in ('actions', 'vector_RX_scores', 'rank_ce'))
    assert actions.dtype == np.uint8 and actions.shape == (len(v.POLICIES), *shape)
    assert (actions < len(PAIRS)).all()
    assert scores.shape == (*shape, len(PAIRS)) and np.isfinite(scores).all() and not scores[..., 0].any()
    selected = {policy: actions[v.POLICIES.index(policy)] for policy in ORIGINAL}
    assert not selected['native'].any()
    np.testing.assert_array_equal(selected['vector_RX'], scores.argmax(-1))
    np.testing.assert_array_equal(selected['vector_RX_displaced'], f.displace(selected['vector_RX']))
    with action_member(direction_root, direction, tag) as archive:
        for key in ('line', 'index', 'ranks', 'rank_pairs', 'donor'):
            np.testing.assert_array_equal(archive[key], expected[key], err_msg=f'{tag}/F07/{key}')
        np.testing.assert_array_equal(archive['policies'], v.d.POLICIES)
        old = archive['actions']
        assert old.dtype == np.uint8 and old.shape == (len(v.d.POLICIES), *shape)
        for policy in ('native', 'oracle', 'peer_direct'):
            np.testing.assert_array_equal(selected[policy], old[v.d.POLICIES.index(policy)])
    return selected, ce


def token_values(logits, target, common, common_ids, tail_ids):
    flat_logits, flat_target = logits.flatten(0, 1), target.flatten()
    return torch.cat([review_mass.token_metrics(z, y, common_ids, tail_ids, common[y]).T
                      for z, y in zip(flat_logits.split(review_mass.TOKEN_CHUNK),
                                      flat_target.split(review_mass.TOKEN_CHUNK), strict=True)]).reshape(*target.shape, len(METRICS))


def check_additivity(values):
    assert np.isfinite(values).all()
    error = np.abs(values[..., 0] - (values[..., 1] + values[..., 2]))
    np.testing.assert_allclose(values[..., 0], values[..., 1] + values[..., 2], atol=1e-10, rtol=1e-12)
    return float(error.max())


@torch.no_grad()
def replay(arm, words, groups, masks, source, arrays, ce, device):
    model = arm.model
    common = torch.as_tensor(groups <= 1, device=device)
    common_ids = common.nonzero(as_tuple=True)[0]
    tail_ids = (~common).nonzero(as_tuple=True)[0]
    assert common_ids.numel() and tail_ids.numel()
    metrics = np.empty((*ce.shape, len(METRICS)), dtype=np.float64)
    max_pair_ce = np.zeros(len(PAIRS))
    max_native_ce, max_native_pair_ce = 0., 0.
    gpu_seconds = np.zeros(2 + len(PAIRS))
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for part in v.route.parts(TEST):
        local = v.local_part(part, TEST)
        batch = capture.nt.ids(words[local], device)
        x, y = batch[:, :-1], batch[:, 1:]
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(gpu_seconds) + 1)]
        events[0].record()
        read = o.read_prefix(arm, x)
        events[1].record()
        ranks = o.rank_order(read['feature_current'], read['chosen'])
        native_pair = o.pair_ids(read['chosen'])
        anchors = v.anchor_ids(ranks)
        logits = read.pop('logits')
        assert logits.dtype == model.lm_head.weight.dtype == torch.float32
        native = capture.nt.per_position_ce(logits, y)
        del logits
        events[2].record()
        for j, ids in enumerate(anchors.unbind(-1)):
            content = read['pair_contents'].gather(-2, ids[..., None, None].expand(*ids.shape, 1, model.dim)).squeeze(-2)
            logits = model.lm_head(model.final_norm(read['residual'] + content))
            assert logits.dtype == torch.float32 and logits.shape == (*y.shape, len(groups))
            measured = token_values(logits, y, common, common_ids, tail_ids)
            events[j + 3].record()
            metrics[local, :, j] = measured.cpu().numpy()
            del content, logits, measured
        events[-1].synchronize()
        gpu_seconds += [a.elapsed_time(b) / 1000 for a, b in zip(events[:-1], events[1:], strict=True)]
        np.testing.assert_array_equal(ranks.cpu(), arrays['ranks'][part])
        np.testing.assert_array_equal(native_pair.cpu(), arrays['native_pair'][part])
        torch.testing.assert_close(anchors[..., 0], native_pair, atol=0, rtol=0)
        np.testing.assert_array_equal(common[y].cpu().numpy(), masks['common'][local])
        np.testing.assert_array_equal((~common[y]).cpu().numpy(), masks['tail'][local])
        native = native.cpu().numpy()
        max_native_ce = max(max_native_ce, float(np.abs(native - source['arrays']['loss_native'][part]).max()))
        max_native_pair_ce = max(max_native_pair_ce, float(np.abs(metrics[local, :, 0, 0] - native).max()))
        max_pair_ce = np.maximum(max_pair_ce, np.abs(metrics[local, ..., 0] - ce[local]).max(axis=(0, 1)))
        del read
    assert max_native_ce <= o.CE_ATOL and max_native_pair_ce <= o.CE_ATOL
    assert (max_pair_ce <= o.CE_ATOL).all(), max_pair_ce
    n = ce[..., 0].size
    labels = ('native_prefix_and_pair_contents', 'native_ce_and_rank_index', *(f'pair_{i}' for i in range(len(PAIRS))))
    audit = dict(positions=n, batches=len(words) // o.BATCH, max_native_ce_error=max_native_ce,
                 max_rank12_vs_native_ce_error=max_native_pair_ce, max_f03_ce_error=max_pair_ce.tolist(),
                 max_decomposition_error=check_additivity(metrics), wall_seconds=perf_counter() - started,
                 gpu_seconds=dict(zip(labels, gpu_seconds.tolist(), strict=True)),
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                 vocabulary_mac=dict(native=n * model.lm_head.weight.numel(),
                                     pair_replay_each=n * model.lm_head.weight.numel(),
                                     pair_replay_total=len(PAIRS) * n * model.lm_head.weight.numel()))
    return metrics, audit


def outcomes(values, actions, placebo_counts):
    """Reduce donor replicates to their within-position mean before document sums."""
    result = {policy: np.take_along_axis(values, action[..., None, None], axis=-2).squeeze(-2)
              for policy, action in actions.items()}
    for policy, counts in zip(PLACEBOS, placebo_counts, strict=True):
        result[policy] = (values * counts[..., None]).sum(axis=-2) / counts.sum(axis=-1)[..., None]
    return result


def document_sums(values, masks):
    return np.stack([nr.document_sums(np.moveaxis(values[policy], -1, 0), masks).transpose(1, 0, 2)
                     for policy in POLICIES])


def metric_members(coords, ranks, target_group, bins, actions, weights, counts):
    return dict(**coords, metrics=METRICS, rank_pairs=PAIRS, ranks=ranks, target_group=target_group,
                strata=bins, rank_orders=ORDERS, action_policies=ORIGINAL,
                actions=np.stack([actions[policy] for policy in ORIGINAL]), placebo_policies=PLACEBOS,
                placebo_counts=weights, policies=POLICIES, buckets=nr.BUCKETS, counts=counts)


def load_resumed_metrics(path, members, ce, actions, masks):
    """Revalidate every member of a pinned partial F09 output."""
    def check(name, actual, expected):
        expected = np.asarray(expected)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, (path, name)
        np.testing.assert_array_equal(actual, expected, err_msg=f'{path}/{name}')

    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == members.keys() | {'values', 'document_sums'}, path
        for name, expected in members.items():
            check(name, archive[name], expected)
        values = archive['values']
        assert values.dtype == np.float64 and values.shape == (*ce.shape, len(METRICS)), path
        additivity = check_additivity(values)
        hits = values[..., METRICS.index('within_acc')]
        assert ((hits == 0) | (hits == 1)).all(), path
        max_ce = np.abs(values[..., 0] - ce).max(axis=(0, 1))
        assert (max_ce <= o.CE_ATOL).all(), (path, max_ce)
        sums = document_sums(outcomes(values, actions, members['placebo_counts']), masks)
        check('document_sums', archive['document_sums'], sums)
    return values, sums, dict(max_decomposition_error=additivity, max_f03_ce_error=max_ce.tolist())


def summary_rows(identity, sums, counts, models):
    totals = sums.sum(axis=1)
    native = totals[POLICIES.index('native')]
    for i, policy in enumerate(POLICIES):
        for b, bucket in enumerate(nr.BUCKETS):
            n = int(counts[:, b].sum())
            denom = models * n
            row = dict(**identity, scope='anchor', policy=policy, bucket=bucket, n=n, n_models=models,
                       documents=int(np.count_nonzero(counts[:, b])), model_token_count=denom,
                       nondeployable=policy in NONDEPLOYABLE)
            for j, metric in enumerate(METRICS):
                total = totals[i, j, b]
                suffix = '' if metric == 'nll' else '_' + metric
                row.update({metric + '_sum': float(total), metric: float(total / denom) if denom else None,
                            'delta_vs_native' + suffix: float((total - native[j, b]) / denom) if denom else None})
            yield row


def paired_rows(sums, counts):
    pairs = iter((*((policy, 'native') for policy in POLICIES if policy != 'native'),
                  *zip(MATCHED, PLACEBOS, strict=True), ('vector_RX', 'vector_RX_displaced')))
    while batch := list(islice(pairs, 4)):
        delta = np.concatenate([sums[:, POLICIES.index(policy)] - sums[:, POLICIES.index(reference)]
                                for policy, reference in batch], axis=2)
        labels = (dict(scope='anchor', policy=policy, reference_scope='anchor', reference=reference, bucket=bucket, metric=metric)
                  for policy, reference in batch for metric in METRICS for bucket in nr.BUCKETS)
        yield from (dict(**label, **stat) for label, stat in
                    zip(labels, f.nr.bootstrap(delta, counts, seed=f.SEED, draws=f.DRAWS), strict=True))


def verify_binding(u, binding):
    path = Path(binding['path'])
    assert u.sha(path) == binding['sha256'], path
    u.check_files(path.parent, u.read(path)['files'])
    assert u.sha(path) == binding['sha256'], path


def run(name, tags, baseline, *, resume=None):
    import engine
    import probe_capture
    import universal as u

    names = (name, baseline, *tags)
    assert len(set(names)) == len(names) and all(tag.isidentifier() and tag != 'pooled' for tag in names)
    assert len(tags) == 4 and set(tags) == set(v.d.anchor.TAGS)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    assert o.BATCH == capture.BATCH == v.route.BATCH == 16 and TEST.stop - TEST.start == 512
    out = u.ROOT / 'analysis' / name
    resume_binding = None
    if resume is not None:
        assert (resume, baseline) == ('f09dev', 'f08dev') and name != resume
        assert set(tags) == {*RESUME_TAGS, 'f03cap4'}
        resume_root = (out.parent / resume).resolve(strict=True)
        assert out.resolve() != resume_root
        u.check_files(resume_root, RESUME_FILES)
        resume_binding = dict(path=str(resume_root), files=dict(RESUME_FILES))
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (*capture.nt.ASSETS, capture.sae_collect.EXTRA_CORPUS)
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    code = o.snapshot_sources(u, out)
    modules = (v, v.d, v.d.anchor, v.teacher, v.teacher.allocation, f, review_mass, sys.modules['v06_cost'])
    for path in (Path(__file__).resolve(), *(Path(m.__file__).resolve() for m in modules), u.REPO / 'tools/check_assets.py'):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    root, prior, baseline_binding = open_baseline(u, baseline, tags)
    teacher_tag, direction_tag = (Path(prior[key]['path']).parent.name for key in ('teacher', 'baseline'))
    _, teacher, teacher_binding = v.d.open_baseline(u, teacher_tag, tags)
    direction_root, direction, direction_binding = v.open_direction(u, direction_tag, tags, teacher_binding)
    assert (teacher_binding, direction_binding) == (prior['teacher'], prior['baseline'])
    assert prior['sources'] == direction['sources'] == teacher['sources']
    assert prior['upstream'] == direction['upstream'] == teacher['upstream']
    assert prior['settings']['split_hashes'] == direction['settings']['split_hashes'] == teacher['settings']['split_hashes']

    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    checked, sources, diagnostics = {}, {}, {}
    captures, fingerprints, lms = set(), set(), set()
    results, summaries = [], []
    for tag in tags:
        source, arrays, rank_ce, identity = f.open_run(u, tag, checked)
        v.teacher.allocation.check_splits(source)
        assert prior['sources'][tag] == identity
        assert prior['settings']['split_hashes'] == source['split_hashes']
        pools, vocab = o.verified_pools(u, source, checked)
        docs = source['docs']
        coords = {key: docs[key][TEST] for key in ('line', 'index')}
        masks = {key: docs[key][TEST] for key in nr.BUCKETS}
        if not sources:
            reference = dict(**coords, **masks)
            counts = np.stack([mask.sum(-1) for mask in masks.values()], axis=-1)
        else:
            for key, value in {**coords, **masks}.items():
                assert value.dtype == reference[key].dtype
                np.testing.assert_array_equal(value, reference[key], err_msg=f'{tag}/{key}')
        sources[tag] = identity
        provenance = source['provenance']
        capture_name = Path(provenance['path']).parent.name
        fingerprint, lm = (provenance['source'][key] for key in ('fingerprint', 'lm'))
        assert capture_name not in captures and fingerprint not in fingerprints and lm not in lms
        captures.add(capture_name)
        fingerprints.add(fingerprint)
        lms.add(lm)
        ranks = arrays['ranks'][TEST]
        actions, archived_ce = read_actions(root, prior, direction_root, direction, tag, coords, ranks, ranks.shape[:2])
        start = perf_counter()
        bins = strata(arrays['feature_current'][TEST], ranks)
        weights, matching = matched_counts(bins, np.stack([actions[policy] for policy in MATCHED]))
        matching['seconds'] = perf_counter() - start
        matching['mean_same_action'] = dict(zip(MATCHED, matching['mean_same_action'], strict=True))
        ce = rank_ce[TEST, ..., :len(PAIRS)]
        assert archived_ce.dtype == ce.dtype
        np.testing.assert_array_equal(archived_ce, ce)
        np.testing.assert_array_equal(actions['oracle'], ce.argmin(-1))
        extra = u.ROOT / capture.sae_collect.EXTRA_CORPUS
        groups_path = extra / 'groups.npy'
        groups_sha = checked[str(extra)]['files']['groups.npy']
        assert u.sha(groups_path) == groups_sha
        groups = np.load(groups_path, mmap_mode='r', allow_pickle=False)
        assert groups.shape == (vocab,)
        words, ids = pools['test']
        np.testing.assert_array_equal(ids, coords['index'])
        relative = f'{tag}/test_metrics.npz'
        target_group = groups[words[:, 1:]]
        members = metric_members(coords, ranks, target_group, bins, actions, weights, counts)
        if resume_binding is not None and tag in RESUME_TAGS:
            np.testing.assert_array_equal(target_group <= 1, masks['common'])
            np.testing.assert_array_equal(target_group > 1, masks['tail'])
            values, sums, audit = load_resumed_metrics(resume_root / relative, members, ce, actions, masks)
            n = ce[..., 0].size
            projection_mac = n * v.DIM * vocab
            audit.update(resumed=True, original_metrics_sha256=resume_binding['files'][relative],
                         positions=n, batches=len(words) // o.BATCH, wall_seconds=None, gpu_seconds=None,
                         peak_allocated_bytes=None, peak_reserved_bytes=None,
                         max_native_ce_error=None, max_rank12_vs_native_ce_error=None,
                         vocabulary_mac=dict(native=projection_mac, pair_replay_each=projection_mac,
                                             pair_replay_total=len(PAIRS) * projection_mac))
        else:
            base = probe_capture.load_model(provenance['model'])
            assert engine.fingerprint(base) == fingerprint
            assert (base.dim, base.span, base.vocab) == (v.DIM, capture.nt.data.SPAN, vocab)
            arm = o.frozen_arm(base)
            values, audit = replay(arm, words, groups, masks, source, arrays, ce, device)
            assert engine.fingerprint(arm.model) == fingerprint
            assert all(not p.requires_grad and p.grad is None for p in arm.parameters())
            del arm, base
            sums = document_sums(outcomes(values, actions, weights), masks)
        results.append(sums)
        label = dict(run=tag, capture=capture_name, lm=lm)
        summaries.extend(summary_rows(label, sums, counts, 1))
        (out / tag).mkdir()
        np.savez_compressed(out / relative, **members, values=values, document_sums=sums)
        diagnostics[tag] = dict(**label, replay=audit, matching=matching, groups_sha256=groups_sha,
                                split_sha256=source['split_hashes']['test'], output_sha256=u.sha(out / relative),
                                baseline_actions_sha256=prior['files'][f'{tag}/test_actions.npz'])
        del values, members, weights, source, arrays, rank_ce, ce
        print(f'{tag} complete', flush=True)

    assert captures == set(o.CAPTURES) and checked == prior['upstream']
    sums = np.stack(results)
    pooled = list(summary_rows(dict(run='pooled', capture='pooled', lm='pooled'), sums.sum(0), counts, len(tags)))
    for filename, rows in (('model_summary', summaries), ('pooled', pooled), ('paired', list(paired_rows(sums, counts)))):
        nr.write_csv(out / f'{filename}.csv', rows)
    u.save(out / 'diagnostics.json', diagnostics)
    for binding in (baseline_binding, teacher_binding, direction_binding, teacher['baseline']):
        verify_binding(u, binding)
    for identity in sources.values():
        for binding in (identity, identity['source'], identity['source']['source']):
            verify_binding(u, binding)
    nr.verify_upstream(u, checked, {})
    assert u.sha(receipt) == access
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    arrays = {f'{tag}/test_metrics.npz': audit['output_sha256'] for tag, audit in diagnostics.items()}
    settings = dict(command=[sys.executable, *sys.argv], runs=tags, baseline=baseline_binding, policies=POLICIES,
                    diagnostic_policies=NONDEPLOYABLE, rank_pairs=PAIRS, split='test',
                    split_range=capture.SPLITS['test'], split_sha256=prior['settings']['split_hashes']['test'],
                    metrics=METRICS, metric_axes=['document', 'position', 'rank_pair', 'metric'], arrays=arrays,
                    batch=o.BATCH, token_chunk=review_mass.TOKEN_CHUNK, ce_atol=o.CE_ATOL,
                    placebo=dict(draws=PERMUTATIONS, seed=f.SEED, quantiles=QUARTILES, possible_bins=N_BINS,
                                 design='Within each model, pool TEST positions by exact native rank order and independent gap quartiles. Use right-sided ties. Share each within-bin permutation across all four donor policies.',
                                 counts_axes=['placebo_policy', 'document', 'position', 'rank_pair']),
                    scoring='Common vocabulary IDs have groups <= 1. Decompose original next-token NLL into group mass and conditional NLL in FP64. Within accuracy uses the same bucket denominator.',
                    bootstrap=dict(seed=f.SEED, draws=f.DRAWS, unit='paired documents with fixed models',
                                   contrast='Policy minus reference after averaging placebo assignments by position'),
                    accounting='Vocabulary MACs count the native and three pair lm_head projections. Timings include native prefix and pair preparation, native checks, and each candidate projection and FP64 score. Pair timings can include transfer and synchronization gaps.',
                    dtype='float32', deterministic=True, tf32=False, torch=str(torch.__version__), numpy=np.__version__,
                    device=str(device), gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    manifest = dict(kind='v5_ffn_mass', baseline=baseline_binding, teacher=teacher_binding, direction=direction_binding,
                    sources=sources, upstream=checked, code=code, access_sha256=access, settings=settings)
    if resume_binding is not None:
        u.check_files(resume_root, resume_binding['files'])
        manifest['resume'] = settings['resume'] = resume_binding
    u.save(out / 'settings.json', settings)
    u.seal(out, manifest)
    sealed = u.read(out / 'manifest.json')['files']
    assert all(sealed[key] == digest for key, digest in arrays.items())
    u.check_files(out, sealed)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--resume', choices=('f09dev',))
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.baseline, resume=args.resume)


if __name__ == '__main__':
    main()
