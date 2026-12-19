"""Localize V18 review damage by exchanging frozen Q/K and routing parameters."""
import argparse
from itertools import islice
import json
from math import comb
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import v15_exchange as exchange


cost, trainer, report, nr, nt = exchange.cost, exchange.trainer, exchange.report, exchange.nr, exchange.nt
MIX, END, BATCH, LENGTH, DOCUMENTS = exchange.MIX, exchange.END, exchange.BATCH, exchange.LENGTH, exchange.DOCUMENTS
TRAIN_START, TEST_START = 224098, 281442
TREATED, CONTROL = 'rps7', 'vds7'
ARMS = (TREATED, CONTROL)
GROUPS = ('q_gain', 'k_gain', 'gate', 'B', 'D', 'theta')
ARM_GROUPS = {TREATED: GROUPS, CONTROL: GROUPS[:-1]}
STAGES = {'mix': MIX, 'final': END}
COALITIONS = {arm: tuple(f'swap_{mask:0{len(groups)}b}' for mask in range(1 << len(groups)))
              for arm, groups in ARM_GROUPS.items()}
ABLATIONS = tuple(f'{stage}_{kind}' for stage in STAGES for kind in ('zero_theta', 'copied_v15'))


def split_weights(weights, groups):
    expected = set(exchange.WEIGHTS) | (set() if 'theta' not in groups else {'theta'})
    assert weights.keys() == expected
    q, k = weights['delta'].chunk(2, dim=-1)
    return dict(q_gain=q, k_gain=k, **{key: value for key, value in weights.items() if key != 'delta'})


def merge_weights(weights):
    delta = torch.cat((weights['q_gain'], weights['k_gain']), dim=-1)
    return dict(delta=delta, **{key: value for key, value in weights.items() if key not in ('q_gain', 'k_gain')})


def exchange_weights(mix, final, groups, mask):
    keys = {group: ('gate.weight', 'gate.bias') if group == 'gate' else (group,) for group in groups}
    blocks = {key: (final if mask & (1 << bit) else mix)[key]
              for bit, group in enumerate(groups) for key in keys[group]}
    return merge_weights(blocks)


def theta_controls(weights):
    plain = {key: value for key, value in weights.items() if key != 'theta'}
    return dict(zero_theta=dict(plain, theta=torch.zeros_like(weights['theta'])), copied_v15=plain)


def shapley(values, groups):
    """Decompose final minus mix separately for each document and bucket."""
    n = len(groups)
    values = np.asarray(values, dtype=np.float64)
    assert len(values) == 1 << n
    result = np.zeros((n, *values.shape[1:]), dtype=np.float64)
    for bit in range(n):
        flag = 1 << bit
        for mask in range(len(values)):
            if not mask & flag:
                result[bit] += (values[mask | flag] - values[mask]) / (n * comb(n - 1, mask.bit_count()))
    np.testing.assert_allclose(result.sum(axis=0), values[-1] - values[0], atol=1e-10, rtol=1e-12)
    return result


def contrasts(values, attribution, controls):
    """Emit model-by-document loss sums with a common sign convention."""
    for arm in ARMS:
        panel = values[arm]
        last = panel.shape[1] - 1
        yield (arm, 'final_minus_mix'), panel[:, last] - panel[:, 0]
        for bit, group in enumerate(ARM_GROUPS[arm]):
            flag = 1 << bit
            yield (arm, f'shapley_{group}'), attribution[arm][:, bit]
            yield (arm, f'add_at_mix_{group}'), panel[:, flag] - panel[:, 0]
            yield (arm, f'rollback_at_final_{group}'), panel[:, last ^ flag] - panel[:, last]
    left, right = (values[arm] for arm in ARMS)
    mix, final = left[:, 0] - right[:, 0], left[:, -1] - right[:, -1]
    cross = f'{TREATED}_minus_{CONTROL}'
    yield (cross, 'mix'), mix
    yield (cross, 'final'), final
    yield (cross, 'extra_forgetting'), final - mix
    a, b = (attribution[arm] for arm in ARMS)
    difference = a.copy()
    difference[:, :len(ARM_GROUPS[CONTROL])] -= b
    np.testing.assert_allclose(difference.sum(axis=1), final - mix, atol=1e-10, rtol=1e-12)
    for bit, group in enumerate(GROUPS):
        yield (cross, f'shapley_{group}'), difference[:, bit]
    for stage, index in (('mix', 0), ('final', -1)):
        zero, copied = (controls[f'{stage}_{kind}'] for kind in ('zero_theta', 'copied_v15'))
        yield (TREATED, f'{stage}_zero_theta_minus_native'), zero - left[:, index]
        yield (TREATED, f'{stage}_copied_v15_minus_native'), copied - left[:, index]
        yield (TREATED, f'{stage}_zero_theta_minus_copied_v15'), zero - copied
        yield (cross, f'{stage}_zero_theta_minus_{CONTROL}'), zero - right[:, index]
        yield (cross, f'{stage}_copied_v15_minus_{CONTROL}'), copied - right[:, index]
    for kind in ('zero_theta', 'copied_v15'):
        removal_change = controls[f'final_{kind}'] - controls[f'mix_{kind}']
        yield (cross, f'{kind}_extra_forgetting'), removal_change - (right[:, -1] - right[:, 0])


def paired_rows(values, attribution, controls, counts, *, draws=nr.DRAWS):
    pending = iter(contrasts(values, attribution, controls))
    while batch := list(islice(pending, report.CONTRAST_BATCH)):
        labels, blocks = zip(*batch, strict=True)
        stats = nr.bootstrap(np.stack(blocks, axis=2), counts, seed=nr.SEED, draws=draws)
        keys = (dict(arm=arm, contrast=contrast, bucket=bucket)
                for arm, contrast in labels for bucket in nr.BUCKETS)
        yield from (dict(**key, **stat) for key, stat in zip(keys, stats, strict=True))


def checkpoint(u, engine, source, cfg, arm, optimizer, stage, step, totals, clocks, finish):
    filename = f'{stage}.pt'
    relative = f"{cfg['label']}/{filename}"
    path = report.member(source['root'], source['manifest'], relative)
    digest = source['manifest']['files'][relative]
    assert u.sha(path) == digest == finish['checkpoints'][filename]
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert (saved['config'], saved['arm'], saved['references']) == (source['cfg'], cfg, source['refs'])
    progress = saved['progress']
    expected = dict.fromkeys(cfg['lr'], step)
    assert progress['step'] == step and progress['group_steps'] == expected
    np.testing.assert_array_equal([progress[key] for key in nr.EXPOSURES], totals[step])
    report.close(progress['optimizer_seconds'], clocks[step, 0])
    if step == END:
        assert progress == finish['progress']
    trainer.restore_checkpoint(arm, optimizer, saved)
    trainer.group_clocks(optimizer, expected)
    trainer.assert_checkpoint_equal(engine.snapshot(trainer.checkpoint_state(arm, optimizer)), saved)
    weights = {name: value.detach().clone() for name, value in nt.trainables(arm).items()}
    assert all(torch.isfinite(value).all() for value in weights.values())
    if cfg['label'] == TREATED:
        assert weights['theta'].shape == (4,)
    return weights, dict(sha256=digest, progress=progress, fingerprint=engine.fingerprint(arm))


@torch.no_grad()
def compare_theta_paths(reader, plain_reader, weights, held, masks):
    """Compare rounded forwards directly, retaining small CE arrays only."""
    states = theta_controls(weights)
    starts = perf_counter()
    losses = {name: [] for name in states}
    maxima = dict(logits=0., top1_nll=0.)
    sums = dict(logits=0., top1_nll=0.)
    elements = dict(logits=0, top1_nll=0)
    torch.cuda.reset_peak_memory_stats(held.device)
    for words in held.split(BATCH):
        x, y = words[:, :-1], words[:, 1:]
        left = exchange.call_reader(reader, states['zero_theta'], x)
        right = exchange.call_reader(plain_reader, states['copied_v15'], x)
        ce_left, ce_right = (cost.v06.scores(pred, y)['top1'] for pred in (left, right))
        for name, first, second in (('logits', left['logits'], right['logits']), ('top1_nll', ce_left, ce_right)):
            assert first.dtype == second.dtype == torch.float32
            difference = (first - second).abs()
            assert torch.isfinite(difference).all()
            maxima[name] = max(maxima[name], float(difference.max()))
            sums[name] += float(difference.sum(dtype=torch.float64))
            elements[name] += difference.numel()
        losses['zero_theta'].append(ce_left.cpu().numpy())
        losses['copied_v15'].append(ce_right.cpu().numpy())
        del left, right, first, second, difference
    torch.cuda.synchronize(held.device)
    document_sums = {name: nr.document_sums(np.concatenate(parts), masks) for name, parts in losses.items()}
    return document_sums, dict(seconds=perf_counter() - starts,
                               peak_allocated_bytes=torch.cuda.max_memory_allocated(held.device),
                               peak_reserved_bytes=torch.cuda.max_memory_reserved(held.device),
                               comparison={name: dict(max_abs=maxima[name], mean_abs=sums[name] / elements[name],
                                                      n=elements[name]) for name in maxima})


def study_arm(u, engine, source, cfg, base, calibration, held, totals, emit):
    run_cfg, masks, counts = (source[key] for key in ('cfg', 'masks', 'counts'))
    label, view = cfg['label'], cfg['view']
    groups = ARM_GROUPS[label]
    _, statistics, encoders = calibration
    assert cfg.keys() == (trainer.V18_FIELDS if label == TREATED else trainer.V15_FIELDS)
    assert (cfg['compatibility'], cfg['query_power']) == ('relative', 2)
    if label == TREATED:
        assert cfg['pair_route'] == 'past'

    def member(name):
        return report.member(source['root'], source['manifest'], f'{label}/{name}')

    _, clocks, writing = report.trace_metrics(member('trace.csv'), run_cfg, cfg, totals)
    report.budget_row(source['root'], source['manifest'], u, run_cfg, cfg, totals, clocks, writing,
                      dict(run=source['tag'], lm=run_cfg['lm']))
    finish = u.read(member('finish.json'))
    arm, optimizer = trainer.build_arm(base, cfg, statistics, run_cfg['seed'])
    weights, checkpoints = {}, {}
    for stage, step in STAGES.items():
        weights[stage], checkpoints[stage] = checkpoint(u, engine, source, cfg, arm, optimizer, stage, step,
                                                         totals, clocks, finish)
    del optimizer
    budget = cost.verify_budget(arm, LENGTH, view, encoders, u.read(member('budget.json')))
    reader = exchange.FrozenReader(arm, view, calibration).eval().requires_grad_(False)
    archived = report.read_documents(member('document_sums.npz'), run_cfg['eval_steps'], counts, masks, 1)['top1']
    archived = archived[[run_cfg['eval_steps'].index(step) for step in STAGES.values()]]
    with np.load(member('top1_positions.npz'), allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw['steps'], (MIX, END))
        positions = raw['top1']
    assert positions.shape == (2, DOCUMENTS, LENGTH) and positions.dtype == np.float32
    report.close(nr.document_sums(positions, masks), archived)
    mix, final = (split_weights(weights[stage], groups) for stage in STAGES)
    names = COALITIONS[label]
    last = len(names) - 1
    values = np.empty((len(names), *counts.shape), dtype=np.float64)
    timing, corners = {}, {}
    # Verify the intact endpoints before evaluating any hybrid.
    for mask in (0, last, *range(1, last)):
        name = names[mask]
        state = exchange_weights(mix, final, groups, mask)
        loss, values[mask], timing[name] = exchange.measure(reader, state, held, masks, engine)
        if mask in (0, last):
            index = int(mask == last)
            corners[tuple(STAGES)[index]] = exchange.audit_corner(loss, values[mask], positions[index], archived[index], counts)
        emit('condition_complete', run=source['tag'], arm=label, condition=name, **timing[name])
    ablations, comparison = {}, {}
    if label == TREATED:
        plain_cfg = {key: value for key, value in cfg.items() if key != 'pair_route'}
        plain = trainer.build_attention_arm(base, plain_cfg, statistics, run_cfg['seed'])
        plain_reader = exchange.FrozenReader(plain, view, calibration).eval().requires_grad_(False)
        plain_fingerprint = engine.fingerprint(plain)
        for stage in STAGES:
            sums, comparison[stage] = compare_theta_paths(reader, plain_reader, weights[stage], held, masks)
            ablations.update({f'{stage}_{name}': value for name, value in sums.items()})
            emit('theta_controls_complete', run=source['tag'], arm=label, stage=stage, **comparison[stage])
        assert engine.fingerprint(plain) == plain_fingerprint
    assert engine.fingerprint(arm) == checkpoints['final']['fingerprint']
    return values, ablations, dict(checkpoints=checkpoints, corners=corners, conditions=timing,
                                   theta_comparison=comparison, budget=budget)


def summary_rows(identity, values, controls, counts, models):
    for arm in ARMS:
        panel = values[arm]
        items = list(zip(COALITIONS[arm], panel, strict=True))
        if arm == TREATED:
            items.extend((name, controls[name]) for name in ABLATIONS)
        for condition, block in items:
            for b, bucket in enumerate(nr.BUCKETS):
                n = int(counts[:, b].sum())
                total = float(block[:, b].sum())
                yield dict(**identity, arm=arm, condition=condition, bucket=bucket, n=n, n_models=models,
                           nll_sum=total, nll=total / n if n else None,
                           delta_vs_mix=float((total - panel[0, :, b].sum()) / n) if n else None)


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
    corpus = sae_collect.EXTRA_CORPUS
    preflight = {sae_collect.corpus_path(u.read(u.ROOT / 'analysis' / tag / 'config.json')) for tag in tags}
    assert preflight == {corpus}
    flags = [arg for asset in (corpus, *nt.ASSETS[1:]) for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    hashes = exchange.copy_sources(u, out)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_v18_exchange.py')):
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
    assert sae_collect.corpus_path(cfg) == corpus
    fields = ('train_start', 'test_start', 'test_rows', 'batch', 'mix', 'review')
    assert tuple(cfg[key] for key in fields) == (TRAIN_START, TEST_START, DOCUMENTS, BATCH, MIX, END - MIX)
    assert nt.data.SPAN == LENGTH and masks['all'].shape == (DOCUMENTS, LENGTH)
    assert reference['stream']['train']['span'] == [TRAIN_START, TRAIN_START + BATCH * END]
    assert reference['stream']['test']['span'] == [TEST_START, TEST_START + DOCUMENTS]
    totals = report.audit_stream(u, cfg, reference['refs'], reference['stream'], masks)
    corpus_root = u.ROOT / corpus
    train, index, vocab_groups = (np.load(corpus_root / f'{field}.npy', mmap_mode='r', allow_pickle=False)
                                  for field in ('train', 'train_index', 'groups'))
    lo, hi = reference['stream']['test']['span']
    rows, ids = train[lo:hi], index[lo:hi]
    assert rows.shape == (DOCUMENTS, LENGTH + 1) and rows.dtype == np.uint16
    np.testing.assert_array_equal(ids, masks['index'])
    np.testing.assert_array_equal(masks['line'], np.arange(lo, hi))
    assert u.digest(rows, ids) == reference['stream']['test']['sha256']
    selected = {arm['label']: arm for arm in cfg['arms'] if arm['label'] in ARMS}
    assert selected.keys() == set(ARMS)
    views = {arm['view'] for arm in selected.values()}
    pieces = {piece for view in views for piece in view.split('+')}
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = nt.ids(rows, device)
    values = {arm: [] for arm in ARMS}
    controls = {name: [] for name in ABLATIONS}
    model_rows, diagnostics = [], {}
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        def emit(event, **fields):
            line = json.dumps(dict(event=event, **fields), allow_nan=False)
            progress.write(line + '\n')
            print(line, flush=True)

        for source in runs:
            tag, model_cfg = source['tag'], source['cfg']
            asset_dir = out / 'assets' / tag
            asset_dir.mkdir(parents=True)
            dclm, sae_dir, spec, inputs = sae_collect.assets(u, model_cfg, asset_dir)
            assert dclm == corpus_root and spec == source['model'] and inputs == source['refs']['inputs']
            base = probe_capture.load_model(spec).eval().requires_grad_(False)
            assert engine.fingerprint(base) == source['fingerprint'] and vocab_groups.shape == (base.vocab,)
            feature_path = report.member(source['root'], source['manifest'], 'features.npz')
            assert u.sha(feature_path) == source['refs']['features_sha256']
            basis, statistics = cost.load_calibration(feature_path, views, device)
            encoders = nt.load_encoders(sae_dir, spec, model_cfg, device, u) if pieces & trainer.DICTIONARY_VIEWS else {}
            diagnostics[tag] = {}
            held_sums, held_controls = {}, {}
            for arm in ARMS:
                held_sums[arm], ablations, diagnostics[tag][arm] = study_arm(
                    u, engine, source, selected[arm], base, (basis, statistics, encoders), held, totals, emit)
                values[arm].append(held_sums[arm])
                held_controls.update(ablations)
            assert engine.fingerprint(base) == source['fingerprint']
            del base, basis, statistics, encoders
            for condition in ABLATIONS:
                controls[condition].append(held_controls[condition])
            model_rows.extend(summary_rows(dict(model=tag, lm=model_cfg['lm']), held_sums, held_controls, counts, 1))
        values = {arm: np.stack(blocks) for arm, blocks in values.items()}
        controls = {name: np.stack(blocks) for name, blocks in controls.items()}
        attribution = {arm: np.moveaxis(shapley(np.moveaxis(values[arm], 1, 0), ARM_GROUPS[arm]), 0, 1)
                       for arm in ARMS}
        nr.write_csv(out / 'model_summary.csv', model_rows)
        pooled = summary_rows(dict(model='pooled', lm='pooled'), {arm: block.mean(0) for arm, block in values.items()},
                              {name: block.mean(0) for name, block in controls.items()}, counts, len(tags))
        nr.write_csv(out / 'pooled.csv', list(pooled))
        nr.write_csv(out / 'paired.csv', list(paired_rows(values, attribution, controls, counts)))
        emit('bootstrap_complete', seed=nr.SEED, draws=nr.DRAWS)
    for arm in ARMS:
        np.savez_compressed(out / f'{arm}_document_sums.npz', sums=values[arm], shapley=attribution[arm],
                            conditions=COALITIONS[arm], groups=ARM_GROUPS[arm], buckets=nr.BUCKETS, model=tags,
                            lm=[source['cfg']['lm'] for source in runs], line=masks['line'], index=masks['index'],
                            **(controls if arm == TREATED else {}))
    np.savez_compressed(out / 'test_masks.npz', counts=counts, **masks)
    u.save(out / 'diagnostics.json', diagnostics)
    settings = dict(command=[sys.executable, *sys.argv], corpus=corpus, stream=reference['stream'], arms=ARMS,
                    stages=STAGES, groups=ARM_GROUPS, coalitions=COALITIONS, theta_controls=ABLATIONS,
                    mask_order='Low to high bit follows the groups for that arm. Set bits read final tensors.',
                    representation='Q gain is the first half of the native delta. K gain is the second half. Gate weight and bias move together.',
                    theta='Zero theta in the V18 path or copy those same endpoint tensors into the V15 architecture with the original rps7 calibration. Record FP32 logit and CE differences without imposing corner tolerance on this comparison.',
                    scoring='Original live FP32 Top1 and exact held masks. FP64 document sums. Corner parity uses the V15 endpoint audit.',
                    contrast='Additions are hybrid minus mix. Rollbacks are hybrid minus final. Cross-arm effects are rps7 minus vds7. Extra forgetting is the final difference minus the mix difference. Vds7 has zero theta attribution.',
                    bootstrap=dict(seed=nr.SEED, draws=nr.DRAWS, batch=nr.DRAW_BATCH, unit='shared paired documents, fixed models',
                                   denominator='shared token count per bucket after averaging model loss sums'),
                    sums_axes=['model', 'condition', 'document', 'bucket'],
                    shapley_axes=['model', 'group', 'document', 'bucket'], theta_axes=['model', 'document', 'bucket'],
                    batch=BATCH, position_atol=exchange.POSITION_ATOL, torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    dtype='float32', deterministic=True, tf32=False, model_updates=0,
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
    u.seal(out, dict(kind='v5_v18_exchange', runs={source['tag']: source['provenance'] for source in runs},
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
