"""Recount T4 continuations and bootstrap paired held-out documents.

CLI: python v5/nat_report.py TAG RUN [RUN ...] [--pairs ARM:BASE ...]
The models are held fixed. Each bootstrap draw uses one document multiplicity
vector for every model, arm, time point and bucket.
"""
import argparse
import csv
from pathlib import Path
import shutil
import sys

import numpy as np


BUCKETS = ('all', 'common', 'tail', 'tail_first', 'tail_seen', 'tail_linked', 'tail_separate')
EXPOSURES = ('inputs', 'answers', 'tails', 'tail_targets_present', 'tail_inputs')
SEED, DRAWS, DRAW_BATCH = 121705, 4096, 32
STAGES = ('mix', 'final', 'final_minus_mix')


def csv_rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_masks(path, cfg):
    with np.load(path, allow_pickle=False) as archive:
        masks = {name: archive[name] for name in (*BUCKETS, 'line', 'index')}
    rows = cfg['test_rows']
    shape = masks['all'].shape
    assert len(shape) == 2 and shape[0] == rows and shape[1] > 0
    assert all(masks[name].shape == shape and masks[name].dtype == np.bool_ for name in BUCKETS)
    np.testing.assert_array_equal(masks['line'], np.arange(cfg['test_start'], cfg['test_start'] + rows))
    assert masks['index'].shape[0] == rows
    assert masks['all'].all()
    for parent, left, right in (('all', 'common', 'tail'), ('tail', 'tail_first', 'tail_seen'),
                                ('tail_seen', 'tail_linked', 'tail_separate')):
        assert not (masks[left] & masks[right]).any()
        np.testing.assert_array_equal(masks[parent], masks[left] | masks[right])
    return masks


def read_losses(path, steps, shape):
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['step'], steps)
        loss = archive['loss']
    assert loss.shape == (len(steps), *shape) and loss.dtype == np.float32
    assert np.isfinite(loss).all()
    return loss


def document_sums(loss, masks):
    """Return float64 loss sums indexed by step, document and bucket."""
    return np.stack([np.sum(loss, axis=-1, where=masks[name], dtype=np.float64) for name in BUCKETS], axis=-1)


def read_trace(path, cfg, positions):
    rows = csv_rows(path)
    mix, end = cfg['mix'], cfg['mix'] + cfg['review']
    assert [int(row['step']) for row in rows] == list(range(1, end + 1))
    counts = np.asarray([[int(row[key]) for key in EXPOSURES] for row in rows], dtype=np.int64)
    inputs, answers, tails, tail_present, tail_inputs = counts.T
    assert (inputs == cfg['batch'] * positions).all()
    assert ((tail_present >= 0) & (tail_present <= inputs) & (tail_inputs >= 0) & (tail_inputs <= inputs)).all()
    np.testing.assert_array_equal(answers[:mix], inputs[:mix])
    np.testing.assert_array_equal(answers[mix:], inputs[mix:] - tail_present[mix:])
    np.testing.assert_array_equal(tails[:mix], tail_present[:mix])
    assert (answers > 0).all() and not tails[mix:].any()
    assert [row['phase'] for row in rows] == ['mix'] * mix + ['review'] * cfg['review']
    totals = np.cumsum(counts, axis=0)
    logged = [[int(row[key + '_total']) for key in EXPOSURES] for row in rows]
    np.testing.assert_array_equal(totals, logged)
    clocks = np.asarray([[float(row[key]) for key in ('step_seconds', 'step_wall_seconds')] for row in rows])
    assert np.isfinite(clocks).all() and (clocks >= 0).all()
    return np.pad(totals, ((1, 0), (0, 0))), np.pad(np.cumsum(clocks, axis=0), ((1, 0), (0, 0)))


def read_summary(path):
    recorded = {}
    for row in csv_rows(path):
        key = row['arm'], int(row['step']), row['bucket']
        assert key not in recorded, key
        recorded[key] = row
    return recorded


def arm_metrics(identity, steps, mix, sums, counts, recorded, totals, clocks):
    """Recount the sealed CSV and return the recomputed per-position metrics."""
    denominator = counts.sum(0)
    numerators = sums.sum(axis=1)
    mix_index = steps.index(mix)
    for k, step in enumerate(steps):
        for column, bucket in enumerate(BUCKETS):
            key = identity['arm'], step, bucket
            old = recorded.pop(key)
            n = int(denominator[column])
            total = float(numerators[k, column])
            assert int(old['n']) == n, key
            np.testing.assert_allclose(float(old['nll_sum']), total, rtol=1e-12, atol=1e-12)
            nll = total / n if n else None
            if n:
                np.testing.assert_allclose(float(old['nll']), nll, rtol=1e-12, atol=1e-12)
            else:
                assert old['nll'] == '', key
            logged_totals = [int(old[name + '_total']) for name in EXPOSURES]
            np.testing.assert_array_equal(totals[step], logged_totals)
            np.testing.assert_allclose(float(old['optimizer_seconds']), clocks[step, 0], rtol=1e-12, atol=1e-12)
            wall = float(old['wall_seconds'])
            assert np.isfinite(wall) and wall >= 0
            yield dict(**identity, bucket=bucket, step=step, n=n, nll_sum=total, nll=nll,
                       delta_from_step0=float((total - numerators[0, column]) / n) if n else None,
                       delta_from_mix=float((total - numerators[mix_index, column]) / n) if n and step >= mix else None,
                       optimizer_seconds=float(clocks[step, 0]), train_wall_seconds=float(clocks[step, 1]),
                       elapsed_wall_seconds=wall,
                       **{name: int(value) for name, value in zip(EXPOSURES, totals[step], strict=True)})


def milestone(steps, means, mix, threshold):
    """Use consecutive scheduled evaluations and count every eligible slot."""
    values = dict(zip(steps, means, strict=True))
    baseline = values[0]
    eligible = [step for step in steps if 0 < step <= mix]
    qualifies = [baseline is not None and values[step] is not None and baseline - values[step] >= threshold
                 for step in eligible]
    first = confirm = None
    remaining = None
    for i in range(1, len(eligible)):
        if qualifies[i - 1] and qualifies[i]:
            first, confirm = eligible[i - 1:i + 1]
            remaining = all(qualifies[i + 1:])
            break
    return dict(first_step=first, confirm_step=confirm, qualifying_points=sum(qualifies),
                eligible_points=len(eligible), all_remaining_pass=remaining)


def milestones(doc_sums, counts, steps, mix, tags, lms, labels):
    panels = [(tag, lm, part) for tag, lm, part in zip(tags, lms, doc_sums, strict=True)]
    panels.append(('pooled', 'pooled', doc_sums.mean(axis=0)))
    n = counts.sum(0)
    for tag, lm, panel in panels:
        for label, part in zip(labels, panel, strict=True):
            totals = part.sum(axis=1)
            for j, bucket in enumerate(BUCKETS):
                means = (totals[:, j] / n[j]).tolist() if n[j] else [None] * len(steps)
                threshold = .001 if bucket in ('all', 'common') else .005
                yield dict(model=tag, lm=lm, arm=label, bucket=bucket, n=int(n[j]), threshold=threshold,
                           **milestone(steps, means, mix, threshold))


def comparison_pairs(labels, explicit):
    if explicit is None:
        assert 'es3' in labels, 'default comparisons require es3; supply --pairs for another design'
        pairs = [(label, 'es3') for label in labels if label != 'es3']
        pairs.extend([('r2', 'c2'), *(('rsae1', base) for base in ('hirandom1', 'hihidden1', 'rpca1', 'rscores1'))])
    else:
        pairs = [tuple(pair.split(':')) for pair in explicit]
    assert pairs and len(pairs) == len(set(pairs))
    for treated, base in pairs:
        assert treated != base and treated in labels and base in labels, (treated, base)
    return pairs


def bootstrap(doc_delta, counts, *, seed=SEED, draws=DRAWS, batch=DRAW_BATCH):
    """doc_delta is model × document × contrast × bucket, in loss sums."""
    models, docs, contrasts, buckets = doc_delta.shape
    assert counts.shape == (docs, buckets)
    total_n = counts.sum(0)
    model_delta = doc_delta.sum(axis=1)
    point = model_delta.mean(axis=0) / np.where(total_n > 0, total_n, np.nan)
    negatives = (model_delta < 0).sum(axis=0)
    matrix = np.ascontiguousarray(doc_delta.mean(axis=0).reshape(docs, contrasts * buckets))
    rng = np.random.default_rng(seed)
    ratios = np.empty((draws, contrasts, buckets), dtype=np.float64)
    for start in range(0, draws, batch):
        end = min(start + batch, draws)
        indices = rng.integers(docs, size=(end - start, docs))
        weights = np.stack([np.bincount(row, minlength=docs) for row in indices]).astype(np.float64)
        denominator = weights @ counts
        numerator = (weights @ matrix).reshape(end - start, contrasts, buckets)
        ratios[start:end] = numerator / np.where(denominator > 0, denominator, np.nan)[:, None, :]
    for contrast in range(contrasts):
        for j in range(buckets):
            column = ratios[:, contrast, j]
            valid = column[np.isfinite(column)]
            lower, upper = np.percentile(valid, (2.5, 97.5)).tolist() if valid.size else (None, None)
            yield dict(n_models=models, n_models_negative=int(negatives[contrast, j]), n=int(total_n[j]),
                       point=float(point[contrast, j]) if total_n[j] else None, lower=lower, upper=upper,
                       valid_draws=len(valid), draws=draws)


def paired_rows(sums, counts, labels, pairs, steps, mix):
    mix_index = steps.index(mix)
    models, _, _, docs, buckets = sums.shape
    contrasts = np.empty((models, docs, len(pairs) * len(STAGES), buckets), dtype=np.float64)
    metadata = []
    for i, (treated, base) in enumerate(pairs):
        left, right = (labels.index(label) for label in (treated, base))
        mix_delta = sums[:, left, mix_index] - sums[:, right, mix_index]
        final_delta = sums[:, left, -1] - sums[:, right, -1]
        for j, (name, delta) in enumerate(zip(STAGES, (mix_delta, final_delta, final_delta - mix_delta), strict=True)):
            contrasts[:, :, 3 * i + j] = delta
            metadata.extend(dict(treated=treated, base=base, stage=name, bucket=bucket) for bucket in BUCKETS)
    return [dict(meta, **stat) for meta, stat in zip(metadata, bootstrap(contrasts, counts), strict=True)]


def verify_upstream(u, inputs, checked):
    for location, identity in inputs.items():
        files = identity['files']
        prior_files = {}
        if location in checked:
            previous = checked[location]
            assert dict(previous, files=files) == identity, (location, 'manifest identity or schema differs')
            prior_files = previous['files']
            for name in prior_files.keys() & files.keys():
                assert prior_files[name] == files[name], (location, name, 'conflicting file hashes')
        root = Path(location)
        path = root / 'manifest.json'
        assert u.sha(path) == identity['manifest_sha256'], path
        manifest = u.read(path)
        new_files = {name: digest for name, digest in files.items() if name not in prior_files}
        for name, digest in new_files.items():
            assert manifest['files'][name] == digest, (location, name, 'file hash differs from manifest')
        u.check_files(root, new_files)
        assert u.sha(path) == identity['manifest_sha256'], path
        checked[location] = dict(identity, files=prior_files | new_files)


def run(tag, tags, explicit):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    assert tag.isidentifier() and tags and len(tags) == len(set(tags))
    assert all(name.isidentifier() and name != tag and name != 'pooled' for name in tags)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    upstream, sources, lms, fingerprints = {}, {}, [], set()
    metrics, budgets = [], []
    for m, name in enumerate(tags):
        root = u.ROOT / 'analysis' / name
        manifest_path = root / 'manifest.json'
        digest = u.sha(manifest_path)
        manifest = u.read(manifest_path)
        assert manifest['kind'] == 'v5_natural_qk_continuation'
        u.check_files(root, manifest['files'])
        assert u.sha(manifest_path) == digest

        def member(relative):
            assert relative in manifest['files'], relative
            return root / relative

        cfg = u.read(member('config.json'))
        references = u.read(member('references.json'))
        assert cfg == manifest['config'] and references == manifest['references']
        assert cfg['lm'] not in lms and references['base_fingerprint'] not in fingerprints
        lms.append(cfg['lm'])
        fingerprints.add(references['base_fingerprint'])
        verify_upstream(u, references['inputs'], upstream)
        assert references['stream_sha256'] == manifest['files']['stream.json']
        assert references['test_masks_sha256'] == manifest['files']['test_masks.npz']
        stream = u.read(member('stream.json'))
        masks = read_masks(member('test_masks.npz'), cfg)
        comparable = {key: value for key, value in cfg.items() if key != 'lm'}
        shape = masks['all'].shape
        if m == 0:
            design, reference_masks = comparable, masks
            common_streams = {key: stream[key] for key in ('train', 'test')}
            steps, mix, end = cfg['eval_steps'], cfg['mix'], cfg['mix'] + cfg['review']
            assert steps == sorted(set(steps)) and steps[0] == 0 and steps[-1] == end and mix in steps
            assert stream['train']['span'] == [cfg['train_start'], cfg['train_start'] + cfg['batch'] * end]
            assert stream['test']['span'] == [cfg['test_start'], cfg['test_start'] + shape[0]]
            labels = [arm['label'] for arm in cfg['arms']]
            assert len(labels) == len(set(labels)) > 0 and all(label.isidentifier() for label in labels)
            pairs = comparison_pairs(labels, explicit)
            counts = np.stack([masks[key].sum(axis=1) for key in BUCKETS], axis=-1)
            sums = np.empty((len(tags), len(labels), len(steps), shape[0], len(BUCKETS)), dtype=np.float64)
        else:
            assert comparable == design, name
            assert all(stream[key] == common_streams[key] for key in common_streams), name
            for key, mask in masks.items():
                np.testing.assert_array_equal(mask, reference_masks[key], err_msg=f'{name} {key}')
        native = read_losses(member('native_step0.npz'), [0], shape)[0]
        recorded = read_summary(member('summary.csv'))
        for a, label in enumerate(labels):
            key = f'{name}/{label}'
            loss = read_losses(member(label + '/losses.npz'), steps, shape)
            np.testing.assert_array_equal(loss[0], native, err_msg=key + ' native step 0')
            sums[m, a] = document_sums(loss, masks)
            del loss
            totals, clocks = read_trace(member(label + '/trace.csv'), cfg, shape[1])
            if m == a == 0:
                common_totals = totals
            else:
                np.testing.assert_array_equal(totals, common_totals, err_msg=key + ' training exposure')
            identity = dict(model=name, lm=cfg['lm'], arm=label)
            current = list(arm_metrics(identity, steps, mix, sums[m, a], counts, recorded, totals, clocks))
            metrics.extend(current)
            budget = u.read(member(label + '/budget.json'))
            finish = u.read(member(label + '/finish.json'))
            assert finish['reload_matches'] is True and finish['progress']['step'] == end
            full_wall = finish['wall_seconds']
            total_params = budget['base_total'] + budget['added'] + budget['dictionary_encoder']
            assert 0 < budget['nominal_active'] <= total_params and 0 < budget['trainable'] <= total_params
            for stage, step in (('mix', mix), ('final', end)):
                observed, = (row for row in current if row['step'] == step and row['bucket'] == 'all')
                elapsed = observed['elapsed_wall_seconds'] if stage == 'mix' else full_wall
                assert np.isfinite(elapsed) and elapsed >= observed['elapsed_wall_seconds']
                budgets.append(dict(**identity, stage=stage, step=step, native_step0_equal=True,
                                    base_total=budget['base_total'], added=budget['added'],
                                    dictionary_encoder=budget['dictionary_encoder'], total_params=total_params,
                                    nominal_active=budget['nominal_active'], trainable=budget['trainable'],
                                    optimizer_seconds=observed['optimizer_seconds'],
                                    train_wall_seconds=observed['train_wall_seconds'], elapsed_wall_seconds=elapsed,
                                    **{field: observed[field] for field in EXPOSURES}))
        assert not recorded, (name, 'extra summary points', tuple(recorded))
        sources[name] = dict(path=str(manifest_path), sha256=digest, lm=cfg['lm'],
                             base_fingerprint=references['base_fingerprint'])
        print(name, 'verified and recounted', flush=True)

    write_csv(out / 'metrics.csv', metrics)
    write_csv(out / 'budget.csv', budgets)
    write_csv(out / 'milestones.csv', list(milestones(sums, counts, steps, mix, tags, lms, labels)))
    write_csv(out / 'paired.csv', paired_rows(sums, counts, labels, pairs, steps, mix))
    np.savez_compressed(out / 'document_sums.npz', sums=sums, counts=counts, model=tags, lm=lms, arm=labels,
                        step=steps, bucket=BUCKETS, line=reference_masks['line'], index=reference_masks['index'])
    script = Path(__file__).resolve()
    code_sha = u.sha(script)
    shutil.copyfile(script, out / script.name)
    assert u.sha(out / script.name) == u.sha(script) == code_sha
    assert all(u.sha(Path(item['path'])) == item['sha256'] for item in sources.values())
    assert all(u.sha(Path(path) / 'manifest.json') == item['manifest_sha256'] for path, item in upstream.items())
    settings = dict(command=[sys.executable, *sys.argv], numpy=np.__version__, pairs=pairs,
                    bootstrap_seed=SEED, bootstrap_draws=DRAWS, draw_batch=DRAW_BATCH,
                    interval='95% percentile over paired document draws with positive bucket denominator; fixed observed models.',
                    contrast='Treated minus base. For final_minus_mix, contrast the change from mix to final.',
                    milestones='First two consecutive qualifying scheduled mix evaluations. Missing values fail. Remaining refers to later scheduled mix points and is undefined without confirmation.',
                    pooling='Mean document loss sum across models, divided after summing by the shared token count.',
                    sums_axes=['model', 'arm', 'step', 'document', 'bucket'], counts_axes=['document', 'bucket'])
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_natural_qk_report', sources=sources, upstream=upstream, streams=common_streams,
                     code_sha256=code_sha, design=design, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--pairs', nargs='+', metavar='ARM:BASE')
    args = parser.parse_args()
    run(args.tag, args.runs, args.pairs)
