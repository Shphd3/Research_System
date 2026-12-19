"""Separate vocabulary group mass and conditional NLL on sealed V19 runs."""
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

import v18_exchange as exchange


cost, trainer, report, nr, nt = exchange.cost, exchange.trainer, exchange.report, exchange.nr, exchange.nt
MIX, END, BATCH, LENGTH, DOCUMENTS = exchange.MIX, exchange.END, exchange.BATCH, exchange.LENGTH, exchange.DOCUMENTS
TRAIN_START, TEST_START = 227170, 283490
ARMS = ('s5', 'eqs7', 'vds7', 'rps7', 'nss7', 'nws7')
CONTROL = 'vds7'
STAGES = {'start': 0, 'mix': MIX, 'final': END}
METRICS = ('nll', 'group_nll', 'within_nll', 'tail_mass', 'accuracy', 'within_accuracy')
PARTITIONS = (('all', 'common', 'tail'), ('tail', 'tail_first', 'tail_seen'),
              ('tail_seen', 'tail_linked', 'tail_separate'))
CORPUS = 'inputs/dclm_extra'
POSITION_ATOL = exchange.exchange.POSITION_ATOL
IDENTITY_ATOL = 1e-10
POSITION_CHUNK = 256


def select_arms(arms):
    """Select the U16 comparison arms from the full archived design."""
    selected = {}
    for arm in arms:
        label = arm['label']
        if label in ARMS:
            assert label not in selected, ('duplicate U16 arm', label)
            selected[label] = arm
    assert selected.keys() == set(ARMS), ('missing U16 arms', set(ARMS) - selected.keys())
    for label, arm in selected.items():
        expected = ('shared', 'none') if label == 's5' else ('fused', 'prefix+scores')
        assert (arm['mode'], arm['view']) == expected, (label, expected)
    return selected


def vocabulary_partition(groups, vocab):
    """Bind every vocabulary ID to the archived frequency bin and review class."""
    assert groups.shape == (vocab,) and np.issubdtype(groups.dtype, np.integer)
    assert (groups >= 0).all()
    common = nt.data.review_mask(groups, review=True)
    np.testing.assert_array_equal(common, np.isin(groups, (0, 1)))
    np.testing.assert_array_equal(~common, groups >= 2)
    assert common.any() and (~common).any(), 'Both vocabulary classes must have support'
    return ~common


def validate_support(rows, tail, masks, counts):
    """Check the original all-position denominator and group membership."""
    target = rows[:, 1:]
    assert ((0 <= target) & (target < len(tail))).all()
    assert all(masks[name].shape == target.shape and masks[name].dtype == np.bool_ for name in nr.BUCKETS)
    assert masks['all'].all()
    np.testing.assert_array_equal(masks['tail'], tail[target])
    for whole, left, right in PARTITIONS:
        assert not (masks[left] & masks[right]).any(), whole
        np.testing.assert_array_equal(masks[whole], masks[left] | masks[right])
    np.testing.assert_array_equal(counts, np.stack([masks[key].sum(1) for key in nr.BUCKETS], axis=-1))


@torch.no_grad()
def decompose(logits, target, tail, classes):
    """Return one small FP64 tensor per position, in METRICS order."""
    assert logits.shape == (*target.shape, tail.numel())
    vocab = logits.shape[-1]
    flat_y = target.flatten()
    result = torch.empty((len(METRICS), flat_y.numel()), dtype=torch.float64, device=logits.device)
    for start in range(0, flat_y.numel(), POSITION_CHUNK):
        part = slice(start, start + POSITION_CHUNK)
        raw = logits.reshape(-1, vocab)[part].double()
        y = flat_y[part]
        maximum, prediction = raw.max(dim=-1)
        centered = raw - maximum[:, None]
        gold = centered.gather(-1, y[:, None]).squeeze(-1)
        full = centered.logsumexp(-1)
        masses, winners = [], []
        for ids in classes:
            members = raw.index_select(-1, ids)
            local_max, local_pick = members.max(dim=-1)
            masses.append((members - local_max[:, None]).logsumexp(-1) + (local_max - maximum))
            winners.append(ids[local_pick])
        common, rare = masses
        target_tail = tail[y]
        group = torch.where(target_tail, rare, common)
        group_top = torch.where(target_tail, winners[1], winners[0])
        normalizer = torch.logaddexp(common, rare)
        result[:, part] = torch.stack((full - gold, normalizer - group, group - gold,
                                       (rare - normalizer).exp(), prediction.eq(y), group_top.eq(y)))
    return result.reshape(len(METRICS), *target.shape)


def audit_batch(values, native):
    nll, group, within, mass, correct, within_correct = values
    assert np.isfinite(values).all() and np.isfinite(native).all()
    assert (0 <= mass).all() and (mass <= 1).all()
    assert (correct <= within_correct).all()
    np.testing.assert_allclose(nll, group + within, atol=IDENTITY_ATOL, rtol=0.)
    np.testing.assert_allclose(nll, native, atol=POSITION_ATOL, rtol=0.)
    return np.array([np.max(np.abs(nll - (group + within))), np.max(np.abs(nll - native))])


@torch.no_grad()
def measure(reader, held, masks, counts, tail, classes, archived, positions):
    device = held.device
    sums = np.empty((len(held), len(nr.BUCKETS), len(METRICS)), dtype=np.float64)
    maxima = np.zeros(2)
    position_max = document_max = 0.
    events = []
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    for start in range(0, len(held), BATCH):
        part = slice(start, start + BATCH)
        words = held[part]
        x, y = words[:, :-1], words[:, 1:]
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        pred = reader(x)
        end.record()
        events.append((begin, end))
        logits = pred['logits']
        assert logits.dtype == torch.float32 and logits.shape == (*y.shape, 1, tail.numel())
        native = cost.v06.scores(pred, y)['top1'].cpu().numpy()
        values = decompose(logits.squeeze(-2), y, tail, classes).cpu().numpy()
        del pred, logits
        maxima = np.maximum(maxima, audit_batch(values, native))
        batch_masks = {key: masks[key][part] for key in nr.BUCKETS}
        native_sums = nr.document_sums(native, batch_masks)
        if positions is not None:
            audit = exchange.exchange.audit_corner(native, native_sums, positions[part], archived[part], counts[part])
            position_max = max(position_max, audit['position_max_abs'])
        error = np.abs(native_sums - archived[part])
        assert (error <= POSITION_ATOL * counts[part] + IDENTITY_ATOL).all()
        document_max = max(document_max, float(error.max()))
        sums[part] = nr.document_sums(values, batch_masks).transpose(1, 2, 0)
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    nll, group, within = (sums[..., METRICS.index(key)] for key in METRICS[:3])
    residual = np.abs(nll - (group + within))
    assert (residual <= IDENTITY_ATOL * counts + IDENTITY_ATOL).all()
    assert not sums[counts == 0].any()
    for whole, left, right in PARTITIONS:
        parent, a, b = (nr.BUCKETS.index(key) for key in (whole, left, right))
        report.close(sums[:, parent], sums[:, a] + sums[:, b])
    return sums, dict(seconds=elapsed, forward_cuda_seconds=sum(a.elapsed_time(b) for a, b in events) / 1000,
                      batches=len(events), positions=held[:, 1:].numel(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                      decomposition_position_max_abs=float(maxima[0]), decomposition_document_max_abs=float(residual.max()),
                      decomposition_vs_native_position_max_abs=float(maxima[1]),
                      archived_position_max_abs=position_max if positions is not None else None,
                      archived_document_sum_max_abs=document_max)


def study_arm(u, engine, source, cfg, base, calibration, held, tail, classes, totals, emit):
    run_cfg, masks, counts = (source[key] for key in ('cfg', 'masks', 'counts'))
    label, view = cfg['label'], cfg['view']
    used = []

    def member(name):
        relative = f'{label}/{name}'
        used.append(relative)
        return report.member(source['root'], source['manifest'], relative)

    _, clocks, writing = report.trace_metrics(member('trace.csv'), run_cfg, cfg, totals)
    for name in ('budget.json', 'finish.json'):
        member(name)
    budget = report.budget_row(source['root'], source['manifest'], u, run_cfg, cfg, totals, clocks, writing,
                               dict(model=source['tag'], lm=run_cfg['lm']))
    finish = u.read(report.member(source['root'], source['manifest'], f'{label}/finish.json'))
    saved = report.read_documents(member('document_sums.npz'), run_cfg['eval_steps'], counts, masks, 1)
    recorded = nr.read_summary(member('summary.csv'))
    list(report.recount(recorded, run_cfg['eval_steps'], label, saved, source['native']['top1'][0],
                        counts, 1, totals, clocks, dict(model=source['tag'], lm=run_cfg['lm'])))
    archived = {stage: saved['top1'][run_cfg['eval_steps'].index(step)] for stage, step in STAGES.items()}
    with np.load(member('top1_positions.npz'), allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw['steps'], (MIX, END))
        positions = raw['top1']
    assert positions.shape == (2, DOCUMENTS, LENGTH) and positions.dtype == np.float32
    assert np.isfinite(positions).all() and (positions >= 0).all()
    report.close(nr.document_sums(positions, masks), np.stack([archived['mix'], archived['final']]))
    positions = dict(zip(('mix', 'final'), positions, strict=True))
    _, statistics, encoders = calibration
    arm, optimizer = trainer.build_arm(base, cfg, statistics, run_cfg['seed'])
    cost.verify_budget(arm, LENGTH, view, encoders, u.read(report.member(
        source['root'], source['manifest'], f'{label}/budget.json')))
    reader = exchange.exchange.FrozenReader(arm, view, calibration).eval()
    values, audit = [], {}
    for stage, step in STAGES.items():
        checkpoint = dict(fingerprint=engine.fingerprint(arm))
        if step:
            used.append(f'{label}/{stage}.pt')
            _, checkpoint = exchange.checkpoint(u, engine, source, cfg, arm, optimizer, stage, step,
                                                  totals, clocks, finish)
        sums, timing = measure(reader, held, masks, counts, tail, classes, archived[stage],
                               None if step == 0 else positions[stage])
        assert engine.fingerprint(arm) == checkpoint['fingerprint']
        values.append(sums)
        audit[stage] = dict(step=step, checkpoint=checkpoint, **timing)
        emit('stage_complete', run=source['tag'], arm=label, stage=stage, **audit[stage])
    return np.stack(values), dict(stages=audit, budget=budget,
                                  files={name: source['manifest']['files'][name] for name in used})


def summary_rows(identity, panel, counts, n_models):
    assert panel.shape == (len(ARMS), len(STAGES), *counts.shape, len(METRICS))
    denominators = counts.sum(0)
    for arm, block in zip(ARMS, panel.sum(axis=2), strict=True):
        for (stage, step), totals in zip(STAGES.items(), block, strict=True):
            for b, bucket in enumerate(nr.BUCKETS):
                n = int(denominators[b])
                fields = {}
                for key, value in zip(METRICS, totals[b], strict=True):
                    fields[f'{key}_sum'] = float(value)
                    fields[key] = float(value / n) if n else None
                yield dict(**identity, arm=arm, stage=stage, step=step, bucket=bucket, n=n,
                           documents=int(np.count_nonzero(counts[:, b])), n_models=n_models, **fields)


def contrasts(sums):
    base = sums[:, ARMS.index(CONTROL)]
    for arm, i in zip(ARMS, range(len(ARMS)), strict=True):
        start, mix, final = np.moveaxis(sums[:, i], 1, 0)
        for name, delta in (('mix_minus_start', mix - start), ('final_minus_mix', final - mix),
                            ('final_minus_start', final - start)):
            yield dict(arm=arm, reference_arm=arm, contrast=name), delta
        if arm != CONTROL:
            mix_delta, final_delta = mix - base[:, 1], final - base[:, 2]
            for name, delta in (('mix', mix_delta), ('final', final_delta),
                                ('extra_forgetting', final_delta - mix_delta)):
                yield dict(arm=arm, reference_arm=CONTROL, contrast=name), delta


def paired_rows(sums, counts, *, draws=nr.DRAWS):
    def entries():
        for key, block in contrasts(sums):
            for name, values in zip(METRICS, np.moveaxis(block, -1, 0), strict=True):
                yield dict(key, metric=name), values

    pending = entries()
    while batch := list(islice(pending, report.CONTRAST_BATCH)):
        labels, blocks = zip(*batch, strict=True)
        stats = nr.bootstrap(np.stack(blocks, axis=2), counts, seed=nr.SEED, draws=draws)
        keys = (dict(label, bucket=bucket) for label in labels for bucket in nr.BUCKETS)
        yield from (dict(key, **stat) for key, stat in zip(keys, stats, strict=True))


def run(name, tags):
    import engine
    import probe_capture
    import sae_collect
    import universal as u

    assert name.isidentifier() and len(tags) == len(set(tags)) == 4
    assert all(tag.isidentifier() and tag not in (name, 'pooled') for tag in tags)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    started = perf_counter()
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    flags = [arg for asset in (CORPUS, *nt.ASSETS[1:]) for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    hashes = exchange.exchange.copy_sources(u, out)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_v19_mass.py'), Path(exchange.__file__).resolve()):
        hashes[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)

    upstream = {}
    runs = [report.open_run(u, tag, upstream) for tag in tags]
    reference = runs[0]
    fingerprints = {reference['fingerprint']: reference['provenance']}
    for source in runs[1:]:
        report.check_pairing(reference, source, 'analyze', fingerprints)
        fingerprints[source['fingerprint']] = source['provenance']
    cfg, masks, counts = (reference[key] for key in ('cfg', 'masks', 'counts'))
    trainer.validate_config(cfg)
    assert sae_collect.corpus_path(cfg) == CORPUS
    fields = ('train_start', 'test_start', 'test_rows', 'batch', 'mix', 'review')
    assert tuple(cfg[key] for key in fields) == (TRAIN_START, TEST_START, DOCUMENTS, BATCH, MIX, END - MIX)
    assert nt.data.SPAN == LENGTH and masks['all'].shape == (DOCUMENTS, LENGTH)
    assert reference['stream']['train']['span'] == [TRAIN_START, TRAIN_START + BATCH * END]
    assert reference['stream']['test']['span'] == [TEST_START, TEST_START + DOCUMENTS]
    selected = select_arms(cfg['arms'])
    totals = report.audit_stream(u, cfg, reference['refs'], reference['stream'], masks)
    views = {arm['view'] for arm in selected.values()}
    pieces = {piece for view in views for piece in view.split('+')}
    root = u.ROOT / CORPUS
    train, index, groups = (np.load(root / f'{key}.npy', mmap_mode='r', allow_pickle=False)
                            for key in ('train', 'train_index', 'groups'))
    lo, hi = reference['stream']['test']['span']
    rows, ids = train[lo:hi], index[lo:hi]
    assert rows.shape == (DOCUMENTS, LENGTH + 1) and rows.dtype == np.uint16
    np.testing.assert_array_equal(ids, masks['index'])
    np.testing.assert_array_equal(masks['line'], np.arange(lo, hi))
    assert u.digest(rows, ids) == reference['stream']['test']['sha256']
    tail_mask = vocabulary_partition(groups, groups.size)
    validate_support(rows, tail_mask, masks, counts)

    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = nt.ids(rows, device)
    tail = torch.as_tensor(tail_mask, device=device)
    classes = tuple(torch.as_tensor(np.flatnonzero(mask), device=device) for mask in (~tail_mask, tail_mask))
    values, model_rows, diagnostics = [], [], {}
    with (out / 'progress.jsonl').open('x', buffering=1) as log:
        def emit(event, **fields):
            message = json.dumps(dict(event=event, **fields), allow_nan=False)
            log.write(message + '\n')
            print(message, flush=True)

        for source in runs:
            tag, model_cfg = source['tag'], source['cfg']
            asset_dir = out / 'assets' / tag
            asset_dir.mkdir(parents=True)
            corpus, sae, spec, inputs = sae_collect.assets(u, model_cfg, asset_dir)
            assert corpus == root and spec == source['model'] and inputs == source['refs']['inputs']
            base = probe_capture.load_model(spec)
            assert base.dim == base.hidden == base.span == LENGTH and base.vocab == tail.numel()
            assert engine.fingerprint(base) == source['fingerprint']
            feature_path = report.member(source['root'], source['manifest'], 'features.npz')
            assert u.sha(feature_path) == source['refs']['features_sha256']
            basis, statistics = cost.load_calibration(feature_path, views, device)
            encoders = nt.load_encoders(sae, spec, model_cfg, device, u) if pieces & trainer.DICTIONARY_VIEWS else {}
            panel, arm_audit = [], {}
            for label in ARMS:
                block, arm_audit[label] = study_arm(u, engine, source, selected[label], base,
                                                    (basis, statistics, encoders), held, tail, classes, totals, emit)
                panel.append(block)
            assert engine.fingerprint(base) == source['fingerprint']
            diagnostics[tag] = dict(base=spec, base_fingerprint=source['fingerprint'],
                                    features_sha256=source['refs']['features_sha256'], arms=arm_audit)
            del base, basis, statistics, encoders
            values.append(np.stack(panel))
            model_rows.extend(summary_rows(dict(model=tag, lm=model_cfg['lm']), values[-1], counts, 1))
        sums = np.stack(values)
        nr.write_csv(out / 'model.csv', model_rows)
        nr.write_csv(out / 'pooled.csv', list(summary_rows(dict(model='pooled', lm='pooled'), sums.mean(0), counts, len(tags))))
        nr.write_csv(out / 'paired.csv', list(paired_rows(sums, counts)))
        emit('bootstrap_complete', seed=nr.SEED, draws=nr.DRAWS)
    np.savez_compressed(out / 'document_sums.npz', sums=sums, counts=counts, line=masks['line'], index=ids,
                        model=tags, lm=[source['cfg']['lm'] for source in runs], arm=ARMS,
                        stage=tuple(STAGES), step=tuple(STAGES.values()), bucket=nr.BUCKETS, metric=METRICS)
    u.save(out / 'diagnostics.json', diagnostics)
    bins, bin_counts = np.unique(groups, return_counts=True)
    settings = dict(command=[sys.executable, *sys.argv], corpus=CORPUS, stream=reference['stream'], arms=selected,
                    stages=STAGES, batch=BATCH, length=LENGTH, documents=DOCUMENTS, position_chunk=POSITION_CHUNK,
                    vocabulary_bins={str(int(key)): int(count) for key, count in zip(bins, bin_counts, strict=True)},
                    vocabulary_groups_sha256=reference['refs']['inputs'][str(root)]['files']['groups.npy'],
                    scoring='Use native single-answer FP32 logits and FP64 logsumexp. Group NLL is the negative log probability of the gold group. Within NLL is the negative log probability of the gold token conditional on its group. Tail mass sums probability over all tail IDs regardless of the gold token. Restricted argmax uses the gold group for diagnosis only. Ties take the first vocabulary ID.',
                    support='Use the sealed masks and ordered held rows. All 256 shifted targets count, including EOS where present. The review supervision mask only defines the vocabulary classes. No held fitting or updates.',
                    parity='Check native position CE against the sealed positions at mix and final. Check native document sums at all three stages. No per-position archive is available at start.',
                    pooling='Average document sums over fixed models and divide by the shared number of target positions. Empty bucket means and intervals are blank.',
                    bootstrap=dict(seed=nr.SEED, draws=nr.DRAWS, batch=nr.DRAW_BATCH,
                                   unit='paired documents, identical draws across all contrasts and buckets, fixed models'),
                    contrast='Within-arm differences use later minus earlier. Cross-arm differences use arm minus vds7. Extra forgetting contrasts each arm’s final-minus-mix difference with vds7.',
                    sums_axes=['model', 'arm', 'stage', 'document', 'bucket', 'metric'],
                    position_atol=POSITION_ATOL, decomposition_atol=IDENTITY_ATOL,
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), deterministic=True, tf32=False, model_updates=0,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'settings.json', settings)
    for source in runs:
        parent = source['provenance']
        u.check_files(source['root'], source['manifest']['files'])
        assert u.sha(Path(parent['path'])) == parent['sha256']
    nr.verify_upstream(u, upstream, {})
    assert u.sha(receipt) == receipt_sha
    for filename, digest in hashes.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_v19_mass', runs={source['tag']: source['provenance'] for source in runs},
                     upstream=upstream, sources=hashes, access_sha256=receipt_sha, settings=settings,
                     elapsed_seconds=perf_counter() - started))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    args = parser.parse_args(argv)
    return run(args.name, args.runs)


if __name__ == '__main__':
    main()
