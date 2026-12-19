"""Replay N10e and partition low-frequency target NLL by causal candidate set."""
import argparse
import csv
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

MODELS = ('ph_heads', 'ph_all', 'ph_heads_gg')
MODEL_INDEX = {'ph_heads_gg': 0, 'ph_heads': 2, 'ph_all': 3}
SEEDS = tuple(range(2841, 2846))
BUCKETS = ('tail_first', 'tail_seen', 'single', 'multi', 'hard', 'far_hard')
AGREEMENT_BUCKETS = ('all', 'tail_first', 'tail_seen', 'hard', 'far_hard')
MEASURES = ('A', 'B', 'C', 'nll', 'conditional_top1', 'conditional_top1_tied')
DOCS, LENGTH, BATCH, SCORE_BATCH = 8192, 256, 32, 4
DECOMP_TOL, REPLAY_MAE = 2e-5, .001
DRAWS, BOOT_SEED = 4000, 650251


def partition(logits, rows, low):
    """Score one document sub-batch. Only x_0 through x_t enter U at t."""
    x, y = rows[:, :-1], rows[:, 1:]
    docs, length = x.shape
    positions = torch.arange(length, device=x.device).expand_as(x)
    first = x.new_full((docs, low.numel()), length)
    first.scatter_reduce_(1, x, positions, reduce='amin', include_self=True)
    repeated = first.gather(1, y) <= positions
    low_target = low[y]
    low_input = low[x]
    distinct = (low_input & (first.gather(1, x) == positions)).cumsum(1)
    last_low_pos = positions.masked_fill(~low_input, -1).cummax(1).values
    last_low = x.gather(1, last_low_pos.clamp_min(0))
    recent = F.pad(x, (15, 0), value=-1).unfold(1, 16, 1)
    seen = low_target & repeated
    multi = seen & (distinct > 1)
    hard = multi & (last_low != y)
    panels = dict(tail_first=low_target & ~repeated, tail_seen=seen,
                  single=seen & (distinct == 1), multi=multi, hard=hard,
                  far_hard=hard & ~(recent == y.unsqueeze(-1)).any(-1))

    # Compute full-vocabulary CE independently, including common targets.
    nll = F.cross_entropy(logits.flatten(0, 1), y.reshape(-1), reduction='none').reshape_as(y)
    pred = logits.argmax(-1)
    doc, position = low_target.nonzero(as_tuple=True)
    low_ids = low.nonzero(as_tuple=True)[0]
    scores = logits[doc, position]
    scores = scores - scores.amax(-1, keepdim=True)
    low_scores = scores.index_select(1, low_ids)
    visible = first.index_select(1, low_ids).index_select(0, doc) <= position[:, None]
    candidates = visible == repeated[doc, position, None]
    restricted = low_scores.masked_fill(~candidates, -torch.inf)
    target = scores.gather(1, y[doc, position, None])
    log_z = scores.logsumexp(-1)
    log_l = low_scores.logsumexp(-1)
    log_u = restricted.logsumexp(-1)
    parts = torch.stack((log_z - log_l, log_l - log_u, log_u - target.squeeze(1)))
    top1 = ~(restricted > target).any(-1)
    tied = top1 & ((restricted == target).sum(-1) > 1)
    return dict(panels=panels, nll=nll, pred=pred, doc=doc, position=position,
                parts=parts, top1=top1, tied=tied)


def verify_partition(result):
    doc, pos = result['doc'], result['position']
    parts = result['parts']
    assert torch.isfinite(result['nll']).all() and torch.isfinite(parts).all(), 'nonfinite scores'
    error = (parts.sum(0) - result['nll'][doc, pos]).abs()
    assert (error < DECOMP_TOL).all(), 'decomposition differs from replayed CE'
    assert (parts[2, result['panels']['single'][doc, pos]] == 0).all(), 'nonzero single-candidate C'
    return error


def document_sums(result):
    """Return fixed [measure, bucket, doc] sums and [bucket, doc] denominators."""
    doc, pos = result['doc'], result['position']
    panels = torch.stack([result['panels'][key] for key in BUCKETS])
    totals = panels.sum(-1)
    values = torch.cat((result['parts'], result['nll'][doc, pos].unsqueeze(0),
                        result['top1'].unsqueeze(0), result['tied'].unsqueeze(0))).double()
    # Keep the document reduction order fixed on CPU, including on CUDA replay.
    members = panels[:, doc, pos].cpu().numpy()
    docs = doc.cpu().numpy()
    values = values.cpu().numpy()
    sums = np.zeros((len(MEASURES), len(BUCKETS), panels.shape[1]), dtype=np.float64)
    for i, value in enumerate(values):
        for j, mask in enumerate(members):
            np.add.at(sums[i, j], docs[mask], value[mask])
    return sums, totals.cpu().numpy()


def verify_counts(actual, reference):
    np.testing.assert_array_equal(actual, reference, err_msg='document denominators differ')


def replay_agreement(local_loss, local_pred, saved_loss, saved_pred, panels):
    delta = local_loss.astype(np.float64) - saved_loss
    absolute = np.abs(delta)
    rows = []
    for key in AGREEMENT_BUCKETS:
        mask = panels[key]
        n = int(mask.sum())
        error = absolute[mask]
        differences = int(np.count_nonzero(local_pred[mask] != saved_pred[mask]))
        mae = float(error.mean())
        mean_error = float(delta[mask].mean())
        rows.append(dict(bucket=key, n=n, max_abs_error=float(error.max()), mae=mae,
                         mean_error=mean_error, abs_mean_error=abs(mean_error),
                         pred_disagreements=differences, pred_disagreement_rate=differences / n,
                         verification_failed=mae >= REPLAY_MAE))
    return rows


def verify_files(folder, manifest, names, check_files):
    selected = {name: manifest['files'][name] for name in names}
    check_files(folder, selected)
    return selected


def load_model(folder, model, seed, input_hash, recipe, expected_sha, build, fingerprint, read):
    cfg = read(folder / 'config.json')
    metrics = read(folder / 'metrics.json')
    arch = cfg['arch']
    entry = recipe['models'][MODEL_INDEX[model]]
    assert cfg['label'] == entry['label'] == model and cfg['world'] == seed
    expected_arch = {**recipe['base'], **{key: value for key, value in entry.items() if key != 'label'}}
    assert all(arch[key] == value for key, value in expected_arch.items()), folder
    assert cfg['asset_hash'] == input_hash and cfg['batch'] == recipe['batch'] == BATCH
    assert cfg['task_config']['split'] == recipe['task_config']['split'] == 'eval'
    assert cfg['task_config']['rows'] == recipe['task_config']['rows'] == 65536
    state = torch.load(folder / 'final.pt', map_location='cpu', weights_only=False)
    assert state['config'] == cfg and state['step'] == 2048 and state['tokens'] == 16777216
    assert metrics['sha'] == expected_sha
    net = build(arch)
    net.load_state_dict(state['model'], strict=True)
    assert fingerprint(net) == metrics['final']
    return net.eval().requires_grad_(False).cuda(), metrics['final']


@torch.no_grad()
def replay(net, raw, low, reference, model, seed):
    device = low.device
    shape = (DOCS, LENGTH)
    local_loss = np.empty(shape, dtype=np.float32)
    local_pred = np.empty(shape, dtype=np.uint16)
    panels = {name: np.empty(shape, dtype=bool) for name in BUCKETS}
    counts = np.empty((len(BUCKETS), DOCS), dtype=np.int64)
    sums = np.empty((len(MEASURES), len(BUCKETS), DOCS), dtype=np.float64)
    started = monotonic()
    decomp_max = 0.
    torch.cuda.reset_peak_memory_stats(device)
    for start in range(0, DOCS, BATCH):
        batch = torch.as_tensor(raw[start:start + BATCH].astype(np.int64), device=device)
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            output = net(batch[:, :-1].contiguous(), last=False)
        logits = output['logits']
        assert logits.shape == (BATCH, LENGTH, low.numel())
        for offset in range(0, BATCH, SCORE_BATCH):
            block = slice(offset, offset + SCORE_BATCH)
            dest = slice(start + block.start, start + block.stop)
            result = partition(logits[block].float(), batch[block], low)
            error = verify_partition(result)
            if error.numel():
                decomp_max = max(decomp_max, error.max().item())
            local_loss[dest] = result['nll'].cpu().numpy()
            local_pred[dest] = result['pred'].cpu().numpy()
            for key in BUCKETS:
                panels[key][dest] = result['panels'][key].cpu().numpy()
            sums[..., dest], counts[..., dest] = document_sums(result)
            del result
        del logits, output
        done = start + BATCH
        if done % 512 == 0:
            print(model, seed, 'positions', done * LENGTH, 'wall_s', round(monotonic() - started, 1),
                  'peak_cuda_bytes', torch.cuda.max_memory_allocated(device), flush=True)
    for key in ('tail_first', 'tail_seen'):
        np.testing.assert_array_equal(panels[key], reference[key], err_msg=key)
    np.testing.assert_array_equal(panels['single'] | panels['multi'], panels['tail_seen'])
    np.testing.assert_array_equal(panels['single'] & panels['multi'], False)
    verify_counts(counts, np.stack([panels[key].sum(1) for key in BUCKETS]))
    panels['all'] = reference['all']
    return local_loss, local_pred, panels, counts, sums, decomp_max


def interval_rows(values, counts, measures, buckets, boot):
    model_values = values[:, :, None]
    # The zero model receives the same document centering as the three real models.
    boot_values = np.concatenate((model_values, np.zeros_like(model_values[:1])), axis=0)
    draws = boot(boot_values, counts, k=DRAWS, seed=BOOT_SEED, device='cpu')[:, 0]
    absolute_draws = draws[:3].astype(np.float64) - draws[3].astype(np.float64)
    n = counts.sum(1)
    per_seed = values.sum(-1) / n
    assert np.isfinite(draws).all() and np.isfinite(per_seed).all()
    absolute, paired = [], []

    def append(rows, info, sample, sampled):
        for i, measure in enumerate(measures):
            for j, bucket in enumerate(buckets):
                a, b, c, d = np.quantile(sampled[i, j], [.0125, .025, .975, .9875])
                seeds = dict(zip(SEEDS, sample[:, i, j], strict=True))
                rows.append(dict(**info, bucket=bucket, measure=measure, n=int(n[j]),
                                 estimate=float(sample[:, i, j].mean()), lo95=float(b), hi95=float(c),
                                 lo97_5=float(a), hi97_5=float(d),
                                 **{f'seed_{seed}': float(value) for seed, value in seeds.items()}))

    for i, model in enumerate(MODELS):
        append(absolute, dict(model=model), per_seed[i], absolute_draws[i])
    for i, model in enumerate(MODELS[1:], 1):
        append(paired, dict(plus=MODELS[0], minus=model), per_seed[0] - per_seed[i], draws[0] - draws[i])
    return absolute, paired


def csv_rows(path, rows):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(tag):
    import universal as u
    import engine
    import per_layer
    import real_results
    import text_verify

    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True)
    receipt = (out / 'access.json').resolve()
    subprocess.run([sys.executable, str(u.REPO / 'tools/check_assets.py'), '--strict',
                    '--asset', 'um1217_inputs_dclm', '--asset', 'ce1216_text',
                    '--asset', 'um1217_remote_n10e_results', '--output', str(receipt)],
                   cwd=u.REPO, check=True)
    data = u.ROOT / 'inputs/dclm'
    archive = u.ROOT / 'remote/n10e/results'
    data_manifest, archive_manifest = (directory / 'manifest.json' for directory in (data, archive))
    data_hash, archive_hash = u.sha(data_manifest), u.sha(archive_manifest)
    cfg_names = ('config.json', 'metrics.json', 'final.pt', 'tail_2048.npz')
    runs = {(model, seed): Path('train') / f'{seed}_base_{MODEL_INDEX[model]:02d}_{model}'
            for model in MODELS for seed in SEEDS}
    data_files = verify_files(data, u.read(data_manifest), ('eval.npy', 'groups.npy'), u.check_files)
    archive_files = verify_files(archive, u.read(archive_manifest),
                                 [str(folder / name) for folder in runs.values() for name in cfg_names],
                                 u.check_files)
    recipe_path = u.HERE / 'recipes/n10e.json'
    release_recipe = archive.parent / 'release/n10e.json'
    recipe_hash = u.sha(recipe_path)
    assert recipe_hash == u.sha(release_recipe), 'local recipe differs from the N10e release'
    recipe = u.read(recipe_path)
    assert tuple(recipe['worlds']) == SEEDS and recipe['doses'] == ['base'] and recipe['data'] == 'dclm'
    raw = np.load(data / 'eval.npy', mmap_mode='r')
    groups = np.load(data / 'groups.npy')
    assert raw.shape == (DOCS, LENGTH + 1) and raw.dtype == np.uint16
    reference = text_verify.masks(raw, groups)
    reference_counts = np.stack([reference[key].sum(1) for key in ('tail_first', 'tail_seen')])
    verify_counts(reference_counts.sum(1), np.array([338456, 81685]))
    torch.set_num_threads(1)
    device = torch.device('cuda', torch.cuda.current_device())
    low = torch.as_tensor(groups >= 2, device=device)
    source_paths = [Path(__file__).resolve(), *(Path(module.__file__).resolve()
                    for module in (u, engine, per_layer, real_results, text_verify))]
    sources = {str(path): u.sha(path) for path in source_paths}
    sources.update({str(recipe_path): recipe_hash, str(release_recipe): recipe_hash})
    per_layer_path = str(Path(per_layer.__file__).resolve())
    model_classes = {}
    environment = dict(command=[sys.executable, *sys.argv], python=platform.python_version(),
                       torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                       device=str(device), gpu=torch.cuda.get_device_name(device),
                       capability=list(torch.cuda.get_device_capability(device)),
                       memory_bytes=torch.cuda.get_device_properties(device).total_memory,
                       matmul_precision=torch.get_float32_matmul_precision(), threads=torch.get_num_threads(),
                       autocast='bfloat16', scores='float32', model_batch=BATCH, score_batch=SCORE_BATCH,
                       per_layer_source=dict(path=per_layer_path, sha256=sources[per_layer_path]),
                       model_classes=model_classes)
    agreement, checks, model_sums, model_nll, remote_nll = [], [], [], [], []
    count_reference = None
    for model in MODELS:
        seed_sums, seed_nll, seed_remote = [], [], []
        for seed in SEEDS:
            rel = runs[model, seed]
            folder = archive / rel
            net, initial = load_model(folder, model, seed, data_hash, recipe,
                                      archive_files[str(rel / 'final.pt')], engine.build, engine.fingerprint, u.read)
            cls = type(net)
            class_path = str(Path(sys.modules[cls.__module__].__file__).resolve())
            if class_path not in sources:
                sources[class_path] = u.sha(Path(class_path))
            model_classes[str(rel)] = dict(module=cls.__module__, class_name=cls.__qualname__,
                                           path=class_path, sha256=sources[class_path])
            with np.load(folder / 'tail_2048.npz') as stored:
                saved_loss, saved_pred = stored['loss'], stored['pred']
            assert saved_loss.shape == saved_pred.shape == (DOCS, LENGTH)
            assert saved_loss.dtype == np.float32 and saved_pred.dtype == np.uint16
            assert np.isfinite(saved_loss).all() and (saved_loss >= 0).all() and (saved_pred < len(groups)).all()
            local_loss, local_pred, panels, counts, sums, decomp_error = replay(net, raw, low, reference, model, seed)
            assert engine.fingerprint(net.cpu()) == initial
            verify_counts(counts[:2], reference_counts)
            if count_reference is None:
                count_reference = counts
                reference_panels = panels
            else:
                verify_counts(counts, count_reference)
                for key in BUCKETS:
                    np.testing.assert_array_equal(panels[key], reference_panels[key], err_msg=key)
            agreement.extend(dict(model=model, seed=seed, **row) for row in
                             replay_agreement(local_loss, local_pred, saved_loss, saved_pred, panels))
            checks.append(dict(model=model, seed=seed, fingerprint=initial, max_decomposition_error=decomp_error))
            seed_sums.append(sums)
            seed_nll.append(local_loss.sum(axis=1, dtype=np.float64))
            seed_remote.append(saved_loss.sum(axis=1, dtype=np.float64))
            del net
        model_sums.append(seed_sums)
        model_nll.append(seed_nll)
        remote_nll.append(seed_remote)

    assert u.sha(data_manifest) == data_hash and u.sha(archive_manifest) == archive_hash
    u.check_files(data, data_files)
    u.check_files(archive, archive_files)
    assert all(u.sha(Path(path)) == value for path, value in sources.items())
    values = np.asarray(model_sums)
    overall = np.asarray(model_nll)
    archived_overall = np.asarray(remote_nll)
    overall_counts = reference['all'].sum(1, keepdims=False)[None]
    np.savez_compressed(out / 'per_document.npz', models=MODELS, seeds=SEEDS, buckets=BUCKETS,
                        measures=MEASURES, counts=count_reference, sums=values, all_counts=overall_counts,
                        all_nll=overall, archived_all_nll=archived_overall)
    status = 'verification_failed' if any(row['verification_failed'] for row in agreement) else 'verified'
    csv_rows(out / 'replay_agreement.csv', agreement)
    u.save(out / 'verification.json', dict(status=status, checkpoint_checks=checks,
                                           decomposition_tolerance=DECOMP_TOL, replay_mae_limit=REPLAY_MAE))
    summary, contrasts = interval_rows(values, count_reference, MEASURES, BUCKETS, real_results.boot)
    csv_rows(out / 'summary.csv', summary)
    csv_rows(out / 'contrasts.csv', contrasts)
    totals = np.stack((overall, archived_overall), axis=2)[:, :, :, None, :]
    total_rows, total_diff = interval_rows(totals, overall_counts, ('replayed_nll', 'archived_nll'), ('all',), real_results.boot)
    csv_rows(out / 'overall.csv', total_rows)
    csv_rows(out / 'overall_contrasts.csv', total_diff)
    u.save(out / 'environment.json', environment)
    shutil.copyfile(__file__, out / 'loss_partition.py')
    u.seal(out, dict(status=status, input_manifest=data_hash, checkpoint_manifest=archive_hash,
                     input_files=data_files, checkpoint_files=archive_files, sources=sources,
                     models=list(MODELS), seeds=list(SEEDS), split='eval', positions=DOCS * LENGTH,
                     bootstrap=dict(draws=DRAWS, seed=BOOT_SEED, device='cpu',
                                    paired_units=['model_seed', 'document'], confidence=[.95, .975])))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    print(out, status, flush=True)
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    if main(parser.parse_args().tag) == 'verification_failed':
        sys.exit(1)
