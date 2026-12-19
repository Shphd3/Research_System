"""Separate frequency-group mass and conditional NLL at native E1 endpoints."""
import argparse
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import e1_report as report


trainer, nr, data, sae = report.trainer, report.nr, report.data, report.sae
STAGES = ('start', 'mix', 'final')
METRICS = ('nll', 'group_nll', 'within_nll', 'common_mass')
NOVELTY_METRICS = ('status_nll', 'choice_nll')
CONTRASTS = (('mix_minus_start', 1, 0), ('final_minus_mix', 2, 1), ('final_minus_start', 2, 0))
SEED, DRAWS = 121818, 4096
CHUNK = 256
CE_ATOL, CE_RTOL = 2e-5, 2e-6


def decompose(logits, target, common, classes):
    """Compute two-class NLL and exact within-class NLL in FP32 log space."""
    out = []
    flat = logits.flatten(0, 1)
    for batch, y in zip(flat.split(CHUNK), target.flatten().split(CHUNK), strict=True):
        batch = batch.float()
        gold = batch.gather(-1, y[:, None]).squeeze(-1)
        maxima, partitions = [], []
        for ids in classes:
            group = batch.index_select(-1, ids)
            maximum = group.amax(-1)
            maxima.append(maximum)
            partitions.append((group - maximum[:, None]).logsumexp(-1))
        cmax, rmax = maxima
        cz, rz = partitions
        # Difference of group log partitions, with a separate local origin for
        # each group. Even a negligible group retains its within-group odds.
        common_log_odds = (cmax - rmax) + (cz - rz)
        is_common = common[y]
        group_nll = F.softplus(torch.where(is_common, -common_log_odds, common_log_odds))
        within_nll = torch.where(is_common, cz + (cmax - gold), rz + (rmax - gold))
        native_nll = F.cross_entropy(batch, y, reduction='none')
        out.append(torch.stack((native_nll, group_nll, within_nll, common_log_odds.sigmoid())))
    return torch.cat(out, dim=1).reshape(len(METRICS), *target.shape)


def check_components(values):
    nll, group, within, mass = values
    assert np.isfinite(values).all() and (values >= 0.).all() and (mass <= 1.).all()
    np.testing.assert_allclose(group + within, nll, atol=CE_ATOL, rtol=CE_RTOL)
    return float(np.abs(group + within - nll).max())


def decompose_novelty(logits, x, target, common):
    """Split within-group NLL using each token's first input position."""
    batch, length, vocab = logits.shape
    positions = torch.arange(length, device=x.device)
    first = torch.full((batch, vocab), length, dtype=torch.long, device=x.device)
    first.scatter_reduce_(1, x, positions.expand_as(x), reduce='amin')
    flat = logits.flatten(0, 1)
    targets = target.flatten()
    blocks = []
    for start in range(0, len(flat), CHUNK):
        stop = start + CHUNK
        rows = torch.arange(start, min(stop, len(flat)), device=x.device)
        scores = flat[start:stop].float()
        y = targets[start:stop, None]
        visible = first[rows // length] <= (rows % length)[:, None]
        in_group = common == common[y]
        same_status = visible == visible.gather(1, y)
        selected = scores.masked_fill(~(in_group & same_status), -torch.inf)
        other = scores.masked_fill(~(in_group & ~same_status), -torch.inf)
        selected_max = selected.amax(-1, keepdim=True)
        # The gold token guarantees a nonempty selected set. An empty other set
        # has log mass -inf when centered at the selected maximum.
        other_max = other.amax(-1, keepdim=True)
        other_max = torch.where(other_max.isneginf(), selected_max, other_max)
        selected_z = (selected - selected_max).logsumexp(-1, keepdim=True)
        other_z = (other - other_max).logsumexp(-1, keepdim=True)
        status = F.softplus((other_max - selected_max) + (other_z - selected_z))
        choice = (selected_max - scores.gather(1, y)) + selected_z
        blocks.append(torch.cat((status, choice), dim=1))
    return torch.cat(blocks, dim=0).T.reshape(len(NOVELTY_METRICS), *target.shape)


def check_novelty(values, within):
    assert np.isfinite(values).all() and (values >= 0.).all()
    reconstructed = values.sum(axis=0)
    np.testing.assert_allclose(reconstructed, within, atol=CE_ATOL, rtol=CE_RTOL)
    return float(np.abs(reconstructed - within).max())


def stage_steps(cfg):
    return (0, cfg['mix'], cfg['mix'] + cfg['review'])


def load_checkpoint(arm, model, stage, step, progress):
    path = arm['root'] / f'{stage}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['config'] == arm['cfg'] and saved['references'] == arm['refs']
    assert saved['step'] == saved['data_cursor'] == step
    assert saved['tokens'] == progress['answers']
    for key, expected in progress.items():
        if key in report.TIMES:
            report.close(saved['progress'][key], expected)
        else:
            assert saved['progress'][key] == expected
    if stage == 'final':
        assert saved['progress'] == arm['finish']['progress']
    state = saved['model']
    reference = model.state_dict()
    assert state.keys() == reference.keys()
    for name, value in state.items():
        assert value.dtype == reference[name].dtype and torch.isfinite(value).all(), name
    model.load_state_dict(state, strict=True)
    del saved, state, reference


def measured_profile(model, held, batch, masks, common, *, initial, novelty=False, mass_routes=False):
    """One factual model call per held batch, with no probes or alternate heads."""
    classes = tuple(mask.nonzero(as_tuple=True)[0] for mask in (common, ~common))
    assert all(ids.numel() for ids in classes)
    sums, private, novelty_sums = [], [], []
    max_residual = novelty_residual = 0.
    tick = perf_counter()
    forward_options = dict(trace_choices=True) if mass_routes else {}
    with trainer.evaluating(model):
        for start in range(0, len(held), batch):
            words = held[start:start + batch]
            x, y = words[:, :-1], words[:, 1:]
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                out = model(x, **forward_options)
            logits = out['logits']
            if initial and start == 0:
                torch.testing.assert_close(logits, trainer.predict(model.base, x), atol=0., rtol=0.)
            values = decompose(logits, y, common, classes).cpu().numpy()
            max_residual = max(max_residual, check_components(values))
            current = {name: mask[start:start + batch] for name, mask in masks.items()}
            sums.append(nr.document_sums(values, current))
            if novelty:
                components = decompose_novelty(logits, x, y, common).cpu().numpy()
                novelty_residual = max(novelty_residual, check_novelty(components, values[2]))
                novelty_sums.append(nr.document_sums(components, current))
            if model.mode == 'split':
                chosen = out['mass_groups'] if mass_routes else out['route_probs'].argmax(-1)
                selected = (chosen != 0).cpu().numpy()
                private.append(nr.document_sums(selected, current).astype(np.int64))
            del out, logits, values
    timing = dict(wall_seconds=perf_counter() - tick, decomposition_max_abs=max_residual)
    result = np.concatenate(sums, axis=1), np.concatenate(private, axis=1) if private else None, timing
    if novelty:
        timing['novelty_max_abs'] = novelty_residual
        return (*result, np.concatenate(novelty_sums, axis=1))
    return result


def verify_nll(measured, archived, counts, levels, step):
    error = np.abs(measured - archived)
    assert np.all(error <= CE_ATOL * counts + CE_RTOL * np.abs(archived)), (step, float(error.max()))
    total = measured.sum(0)
    expected_total = np.array([levels[step, name]['nll_sum'] for name in nr.BUCKETS])
    assert np.all(np.abs(total - expected_total) <= CE_ATOL * counts.sum(0) + CE_RTOL * np.abs(expected_total)), step
    max_mean_error = 0.
    for b, bucket in enumerate(nr.BUCKETS):
        n = int(counts[:, b].sum())
        row = levels[step, bucket]
        assert row['n'] == n
        if n:
            np.testing.assert_allclose(total[b] / n, row['nll'], atol=CE_ATOL, rtol=CE_RTOL)
            max_mean_error = max(max_mean_error, abs(total[b] / n - row['nll']))
        else:
            assert row['nll'] is None
    return dict(max_document_nll_sum_error=float(error.max()), max_bucket_mean_error=float(max_mean_error))


def level_rows(identity, steps, sums, counts, common_counts):
    denominator = counts.sum(0)
    common = common_counts.sum(0)
    for i, (stage, step) in enumerate(zip(STAGES, steps, strict=True)):
        for b, bucket in enumerate(nr.BUCKETS):
            n = int(denominator[b])
            values = {f'{name}_sum': float(value) for name, value in zip(METRICS, sums[i, :, :, b].sum(1), strict=True)}
            yield dict(**identity, stage=stage, step=step, bucket=bucket, n=n, common_n=int(common[b]),
                       common_target_fraction=float(common[b] / n) if n else None, **values,
                       **{name: values[f'{name}_sum'] / n if n else None for name in METRICS})


def novelty_rows(levels, sums):
    totals = sums.sum(axis=2)
    keys = ('run', 'lm', 'mode', 'stage', 'step', 'bucket', 'n', 'nll', 'group_nll', 'within_nll')
    for level in levels:
        stage, bucket = STAGES.index(level['stage']), nr.BUCKETS.index(level['bucket'])
        status, choice = map(float, totals[stage, :, bucket])
        n = level['n']
        yield dict(**{key: level[key] for key in keys}, status_nll=status / n if n else None,
                   choice_nll=choice / n if n else None, status_nll_sum=status, choice_nll_sum=choice)


def paired_rows(identity, sums, counts, common_counts, *, draws=DRAWS):
    delta = np.concatenate([sums[after] - sums[before] for _, after, before in CONTRASTS], axis=0)
    labels = ((name, metric, bucket) for name, _, _ in CONTRASTS for metric in METRICS for bucket in nr.BUCKETS)
    statistics = nr.bootstrap(delta.transpose(1, 0, 2)[None], counts, seed=SEED, draws=draws)
    totals = delta.sum(1).ravel()
    common = dict(zip(nr.BUCKETS, common_counts.sum(0), strict=True))
    for (contrast, metric, bucket), total, stat in zip(labels, totals, statistics, strict=True):
        n = stat['n']
        yield dict(**identity, contrast=contrast, metric=metric, bucket=bucket, delta_sum=float(total),
                   common_target_fraction=float(common[bucket] / n) if n else None, seed=SEED, **stat)


def route_rows(identity, steps, private, counts):
    n = counts.sum(0)
    for stage, step, block in zip(STAGES, steps, private, strict=True):
        for layer, layer_counts in enumerate(block.sum(1)):
            for b, bucket in enumerate(nr.BUCKETS):
                picked = int(layer_counts[b])
                assert 0 <= picked <= n[b]
                yield dict(**identity, stage=stage, step=step, bucket=bucket, layer=layer, n=int(n[b]),
                           private_n=picked, private_fraction=float(picked / n[b]) if n[b] else None)


def snapshot_sources(out, u):
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    names = ('e1_model', 'e16_nested', 'engine', 'per_layer', 'pyramid', 'nat_train', 'universal', 'util')
    modules = (*[importlib.import_module(name) for name in names], trainer, trainer.e70_train, report, nr, data, sae)
    paths = (script, script.with_name('test_e1_retention.py'), script.with_name('test_e12_novelty.py'),
             script.with_name('test_e2e_corpus.py'), script.with_name('test_e16_route.py'),
             u.REPO / 'tools/check_assets.py',
             *(Path(m.__file__).resolve() for m in modules))
    hashes = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
    return hashes


def run(tag, tags, *, novelty=False):
    import engine
    import universal as u

    assert tag.isidentifier() and tags and len(tags) == len(set(tags))
    assert all(name.isidentifier() and name != tag for name in tags)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    corpus = report.requested_corpus(u, tags)
    assets = (corpus, sae.ORIGINAL_CORPUS, *report.requested_parents(u, tags), *(f'analysis/{name}' for name in tags))
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    code = snapshot_sources(out, u)
    arms = [report.open_arm(u, name) for name in tags]
    assert all(trainer.corpus_path(arm['cfg']) == corpus for arm in arms)
    checked = {}
    for arm in arms:
        arm['arch'] = report.verify_inputs(u, arm, checked)
    start, stop = arms[0]['stream']['test']['span']
    words, index, groups = report.load_corpus(u, arms[0])
    assert np.isin(groups, (0, 1)).any() and (groups >= 2).any() and (groups >= 0).all()
    words, index = words[start:stop], index[start:stop]
    line = np.arange(start, stop)
    held_identity = dict(span=[start, stop], sha256=u.digest(words, index))
    masks = data.test_masks(words, groups, batch=arms[0]['cfg']['batch'])
    counts = np.stack([masks[bucket].sum(-1) for bucket in nr.BUCKETS], axis=-1)
    common_counts = nr.document_sums(masks['common'], masks).astype(np.int64)
    np.savez_compressed(out / 'documents.npz', line=line, index=index, counts=counts, common_counts=common_counts,
                        buckets=nr.BUCKETS)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = trainer.ids(words, device)
    common = torch.as_tensor(groups <= 1, device=device)
    levels, changes, routes, checks, bindings = [], [], [], {}, {}
    novelty_levels = []
    novelty_options = dict(novelty=True) if novelty else {}
    for arm in arms:
        name, cfg, refs = arm['tag'], arm['cfg'], arm['refs']
        assert arm['stream']['test'] == held_identity and arm['arch']['vocab'] == len(groups)
        stream, train, vocabulary, arm_line, arm_index, arm_counts = report.shared_data(u, arm)
        assert stream['test'] == held_identity
        for actual, expected in ((vocabulary, groups), (arm_line, line), (arm_index, index), (arm_counts, counts)):
            np.testing.assert_array_equal(actual, expected)
        cumulative, _, _ = report.trace_audit(arm, arm['arch'], train, vocabulary)
        archive, curve = report.read_curve(arm, cumulative, line, index, counts)
        archived = {(row['step'], row['bucket']): row for row in curve}
        initial = {}
        base, optimizer, fingerprint = trainer.load_base(
            u, engine, cfg, initial, refs['inputs'][sae.ORIGINAL_CORPUS]['manifest_sha256'])
        parent = trainer.parent_asset(cfg)
        assert initial[parent] == refs['inputs'][parent] and fingerprint == refs['base_fingerprint']
        del optimizer
        model = trainer.build_model(base, cfg)
        model.eval().requires_grad_(False)
        identity = dict(run=name, lm=cfg['lm'], mode=cfg['mode'], advantage_scale=cfg.get('advantage_scale'))
        sums, private, novelty_sums = [], [], []
        steps = stage_steps(cfg)
        route_options = dict(mass_routes=True) if 'mass_rule' in cfg and cfg['mode'] == 'split' else {}
        checks[name] = {}
        for stage, step in zip(STAGES, steps, strict=True):
            if stage != 'start':
                load_checkpoint(arm, model, stage, step, cumulative[step])
            if stage == 'final':
                assert trainer.layer_fingerprints(base, engine) == arm['finish']['base_blocks_after']
            model_hash = engine.fingerprint(model)
            torch.cuda.reset_peak_memory_stats(device)
            block, selections, timing, *novelty_block = measured_profile(
                model, held, cfg['batch'], masks, common, initial=step == 0, **novelty_options, **route_options)
            novelty_sums.extend(novelty_block)
            assert engine.fingerprint(model) == model_hash
            expected = archive[cfg['eval_steps'].index(step)]
            audit = verify_nll(block[0], expected, counts, archived, step)
            checks[name][stage] = dict(step=step, model_fingerprint=model_hash, **audit, **timing,
                                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
            sums.append(block)
            if selections is not None:
                private.append(selections)
        sums = np.stack(sums)
        arrays = dict(sums=sums, metrics=METRICS, stages=STAGES, steps=steps)
        if private:
            arrays['private_counts'] = np.stack(private)
            routes.extend(route_rows(identity, steps, private, counts))
        run_levels = list(level_rows(identity, steps, sums, counts, common_counts))
        if novelty:
            arrays.update(novelty_sums=np.stack(novelty_sums), novelty_metrics=NOVELTY_METRICS)
            novelty_levels.extend(novelty_rows(run_levels, arrays['novelty_sums']))
        np.savez_compressed(out / f'{name}_document_sums.npz', **arrays)
        levels.extend(run_levels)
        changes.extend(paired_rows(identity, sums, counts, common_counts))
        path = arm['root'] / 'manifest.json'
        manifest = u.read(path)
        assert u.sha(path) == arm['manifest_sha256']
        u.check_files(arm['root'], manifest['files'])
        assert u.sha(path) == arm['manifest_sha256']
        bindings[name] = dict(path=str(path), sha256=arm['manifest_sha256'], config=cfg, references=refs,
                              config_sha256=manifest['files']['config.json'], checkpoints=arm['finish']['checkpoints'],
                              archived_documents_sha256=manifest['files']['document_sums.npz'],
                              archived_curves_sha256=manifest['files']['curves.csv'])
        print(name, 'retention endpoints verified', flush=True)
        del model, base
    nr.write_csv(out / 'levels.csv', levels)
    if novelty:
        nr.write_csv(out / 'novelty.csv', novelty_levels)
    nr.write_csv(out / 'paired.csv', changes)
    if routes:
        nr.write_csv(out / 'private_routes.csv', routes)
    u.save(out / 'verification.json', checks)
    settings = dict(command=[sys.executable, *sys.argv], runs=tags, metrics=METRICS, stages=STAGES,
                    buckets=nr.BUCKETS, held=held_identity, seed=SEED, draws=DRAWS, ce_atol=CE_ATOL, ce_rtol=CE_RTOL,
                    torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    numpy=np.__version__, autocast='bfloat16', scoring_dtype='float32', tf32=False, deterministic=True,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], training_updates=0,
                    classes='Vocabulary groups 0 and 1 are common. All groups 2 and above form one tail class. First and repeated buckets use the same tail normalizer.',
                    decomposition='Group NLL is the cost of choosing the gold frequency class. Within NLL is the cost of predicting the gold token conditional on that class. Common mass is the predicted probability of the common class on each evaluated prefix.',
                    routing='Private fraction counts the native Top1 choice at each layer. The denominator is the same bucket positions used for loss.',
                    pairing='Within-run later minus earlier. One paired draw resamples whole held documents, shared across metrics, buckets and runs. Each interval conditions on the fixed model.',
                    axes=dict(sums=['stage', 'metric', 'document', 'bucket'],
                              private_counts=['stage', 'layer', 'document', 'bucket'], counts=['document', 'bucket']))
    if novelty:
        settings['novelty'] = dict(
            metrics=NOVELTY_METRICS, sums_axes=['stage', 'novelty_metric', 'document', 'bucket'],
            scoring_dtype='float32', position_chunk=CHUNK, atol=CE_ATOL, rtol=CE_RTOL,
            max_absolute_addition_residual=max(stage['novelty_max_abs'] for arm in checks.values()
                                               for stage in arm.values()),
            definition='Within the gold frequency group, split vocabulary types by presence in the same '
                       'document through the current input token. Status NLL is the cost of the gold presence '
                       'status. Choice NLL is the cost of the gold token conditional on that status. Both '
                       'use the same native logits and bucket target counts as within-group NLL.')
    u.save(out / 'settings.json', settings)
    nr.verify_upstream(u, checked, {})
    for item in bindings.values():
        assert u.sha(Path(item['path'])) == item['sha256']
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    assert u.sha(receipt) == access
    u.seal(out, dict(kind='v5_e1_retention', settings=settings, sources=bindings, upstream=checked,
                     code=code, access_sha256=access))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--novelty', action='store_true', help='split within-group NLL by causal prefix presence')
    args = parser.parse_args(argv)
    return run(args.out, args.runs, novelty=args.novelty)


if __name__ == '__main__':
    main()
