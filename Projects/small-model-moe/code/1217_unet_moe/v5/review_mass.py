"""Decompose deployed token loss on the original sealed review holdout."""
import argparse
import importlib
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import numpy as np
import torch

from v06_cost import load_calibration, nr, nt, report, trainer, v06


BATCH, TOKEN_CHUNK = 16, 256
REPLAY_ATOL = 5e-6
METRICS = ('nll', 'group_nll', 'within_nll', 'within_acc')
CHANGES = (('final', 'mix'), ('mix', 'native'), ('final', 'native'))


def token_metrics(logits, target, common_ids, tail_ids, is_common):
    """Return three losses and the conditional Top1 hit in target order.

    Vocabulary index lists are in ascending order, so argmax breaks ties by
    the lower vocabulary index. Center each group's logsumexp at its own max.
    """
    logits = logits.double()
    gold = logits.gather(-1, target[..., None]).squeeze(-1)

    def group(ids):
        values = logits.index_select(-1, ids)
        maximum, best = values.max(dim=-1)
        log_norm = (values - maximum[..., None]).logsumexp(-1)
        return maximum, log_norm, ids[best]

    common_max, common_norm, common_best = group(common_ids)
    tail_max, tail_norm, tail_best = group(tail_ids)
    own_max = torch.where(is_common, common_max, tail_max)
    own_norm = torch.where(is_common, common_norm, tail_norm)
    other_max = torch.where(is_common, tail_max, common_max)
    other_norm = torch.where(is_common, tail_norm, common_norm)
    delta = (other_max - own_max) + (other_norm - own_norm)
    group_nll = torch.logaddexp(delta, torch.zeros_like(delta))
    within_nll = (own_max - gold) + own_norm
    maximum = torch.maximum(common_max, tail_max)
    nll = (maximum - gold) + (logits - maximum[..., None]).logsumexp(-1)
    correct = torch.where(is_common, common_best, tail_best) == target
    return torch.stack((nll, group_nll, within_nll, correct))


@torch.no_grad()
def score_panel(forward, held, masks, groups, device):
    common = torch.as_tensor(groups <= 1, device=device)
    common_ids = common.nonzero(as_tuple=True)[0]
    tail_ids = (~common).nonzero(as_tuple=True)[0]
    assert common_ids.numel() and tail_ids.numel()
    parts = []
    for start in range(0, len(held), BATCH):
        part = slice(start, start + BATCH)
        words = nt.ids(held[part], device)
        target = words[:, 1:]
        logits = forward(words[:, :-1])
        assert logits.dtype == torch.float32 and logits.shape == (*target.shape, len(groups))
        flat_logits, flat_target = logits.flatten(0, 1), target.flatten()
        values = torch.cat([token_metrics(z, y, common_ids, tail_ids, common[y])
                            for z, y in zip(flat_logits.split(TOKEN_CHUNK), flat_target.split(TOKEN_CHUNK),
                                            strict=True)], dim=1)
        replay_nll = -logits.log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
        local = {bucket: masks[bucket][part] for bucket in nr.BUCKETS}
        values = values.reshape(len(METRICS), *target.shape)
        parts.append(nr.document_sums(torch.cat((values, replay_nll.unsqueeze(0))).cpu().numpy(), local))
    sums = np.concatenate(parts, axis=1)
    assert np.isfinite(sums).all()
    np.testing.assert_allclose(sums[0], sums[1] + sums[2], rtol=1e-12, atol=1e-10)
    return sums[:-1], sums[-1]


def verify_top1(actual, archived, counts, logged, label, step, routes):
    """Check document-bucket mean error and bind archived sums to their CSV rows."""
    assert actual.shape == archived.shape == counts.shape
    populated = counts > 0
    error = np.abs(actual[populated] - archived[populated]) / counts[populated]
    maximum = float(error.max())
    assert maximum <= REPLAY_ATOL, (label, step, maximum)
    assert not actual[~populated].any()
    bucket_errors = {}
    for j, bucket in enumerate(nr.BUCKETS):
        row = logged[label, step, bucket]
        n = int(counts[:, j].sum())
        assert int(row['n']) == n and int(row['documents']) == np.count_nonzero(counts[:, j])
        report.route_metrics(row, routes, n)
        total = archived[:, j].sum()
        report.close(float(row['top1_nll_sum']), total)
        if n:
            report.close(float(row['top1_nll']), total / n)
            bucket_errors[bucket] = float((actual[:, j].sum() - total) / n)
        else:
            assert row['top1_nll'] == ''
    return dict(max_abs_document_bucket_mean_error=maximum, bucket_mean_errors=bucket_errors)


def member(source, name):
    return report.member(source['root'], source['manifest'], name)


def load_stage(u, source, arm_cfg, base, statistics, stage, step, finish, totals, clocks, group_steps):
    name = f'{stage}.pt'
    relative = f"{arm_cfg['label']}/{name}"
    path = member(source, relative)
    digest = source['manifest']['files'][relative]
    assert u.sha(path) == digest == finish['checkpoints'][name]
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg, refs = source['cfg'], source['refs']
    assert (saved['config'], saved['arm'], saved['references']) == (cfg, arm_cfg, refs)
    progress = saved['progress']
    assert progress['step'] == step and progress['group_steps'] == group_steps
    np.testing.assert_array_equal([progress[key] for key in nr.EXPOSURES], totals[step])
    report.close(progress['optimizer_seconds'], clocks[step, 0])
    if stage == 'final':
        assert progress == finish['progress']
    arm, optimizer = trainer.build_arm(base, arm_cfg, statistics, cfg['seed'])
    trainer.restore_checkpoint(arm, optimizer, saved)
    trainer.group_clocks(optimizer, group_steps)
    return arm.eval().requires_grad_(False), digest


def score_arm(u, engine, source, arm_cfg, base, basis, statistics, encoders, held, groups, totals, run_summary, device):
    label, view, mode = (arm_cfg[key] for key in ('label', 'view', 'mode'))
    cfg, counts, masks = source['cfg'], source['counts'], source['masks']
    routes = v06.ROUTES if mode in v06.INDEPENDENT else 1
    archived = report.read_documents(member(source, f'{label}/document_sums.npz'), cfg['eval_steps'],
                                     counts, masks, routes)['top1']
    logged = nr.read_summary(member(source, f'{label}/summary.csv'))
    trace_path = member(source, f'{label}/trace.csv')
    _, clocks, _ = report.trace_metrics(trace_path, cfg, arm_cfg, totals)
    trace = nr.csv_rows(trace_path)
    finish = u.read(member(source, f'{label}/finish.json'))
    assert finish['reload_matches'] is True
    results, verification = {}, {}
    for stage, step in (('mix', cfg['mix']), ('final', cfg['mix'] + cfg['review'])):
        skips = sum(row['gain_skipped'] == 'True' for row in trace[:step])
        group_steps = {name: step - skips if name == 'gain' else step for name in arm_cfg['lr']}
        arm, digest = load_stage(u, source, arm_cfg, base, statistics, stage, step, finish, totals, clocks, group_steps)
        fingerprint = engine.fingerprint(arm)

        def forward(x):
            return arm.top1(*trainer.make_features(arm, x, view, basis, statistics, encoders))

        sums, replay_nll = score_panel(forward, held, masks, groups, device)
        assert engine.fingerprint(arm) == fingerprint
        for bucket in nr.BUCKETS:
            key = label, step, bucket
            assert logged[key] == run_summary[key]
        audit = verify_top1(replay_nll, archived[cfg['eval_steps'].index(step)], counts, logged, label, step, routes)
        results[label, stage] = sums
        verification[stage] = dict(step=step, checkpoint_sha256=digest, arm_fingerprint=fingerprint, routes=routes, **audit)
        del arm
    return results, verification


def summary_rows(identity, panels, counts, steps):
    for (arm, stage), sums in panels.items():
        for j, bucket in enumerate(nr.BUCKETS):
            n = int(counts[:, j].sum())
            numerators = sums[:, :, j].sum(axis=1)
            yield dict(**identity, arm=arm, stage=stage, step=steps[stage], bucket=bucket, n=n,
                       documents=int(np.count_nonzero(counts[:, j])),
                       **{name: float(value / n) if n else None
                          for name, value in zip(METRICS, numerators, strict=True)})


def paired_rows(panels, labels, pairs, counts, draws):
    """Each panel value has axes [model, metric, document, bucket]."""
    def change(label, later, earlier):
        right = ('native', 'native') if earlier == 'native' else (label, earlier)
        return panels[label, later] - panels[right]

    for arm, base in [(label, None) for label in labels] + list(pairs):
        for later, earlier in CHANGES:
            delta = change(arm, later, earlier)
            if base is not None:
                delta -= change(base, later, earlier)
            boot = nr.bootstrap(delta.transpose(0, 2, 1, 3), counts, seed=nr.SEED, draws=draws)
            keys = ((metric, bucket) for metric in METRICS for bucket in nr.BUCKETS)
            for (metric, bucket), result in zip(keys, boot, strict=True):
                yield dict(arm=arm, base=base, contrast=f'{later}_minus_{earlier}', metric=metric, bucket=bucket,
                           **result)


def copy_sources(u, out):
    names = ('v06_cost', 'v06_train', 'v06_report', 'v06', 'v07', 'v08', 'ffn_credit', 'v06_signals',
             'nat_train', 'nat_data', 'nat_report', 'nat_gain', 'universal', 'util', 'engine', 'probe_capture',
             'per_layer', 'pyramid', 'joint_query', 'phase_layout', 'sae_collect', 'sae_step', 'topk_sae',
             'pair_response', 'text_verify')
    paths = [Path(__file__).resolve(), *(Path(importlib.import_module(name).__file__).resolve() for name in names)]
    assert len({path.name for path in paths}) == len(paths)
    dest = out / 'src'
    dest.mkdir()
    hashes = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, dest / path.name)
    return hashes


def run(args):
    import engine
    import probe_capture
    import sae_collect
    import universal as u

    assert all(name.isidentifier() for name in (args.name, *args.runs, *args.arms))
    assert len(args.runs) == len(set(args.runs)) == 4 and args.name not in args.runs and 'pooled' not in args.runs
    assert len(args.arms) == len(set(args.arms)) > 0 and args.draws > 0
    pairs = nr.comparison_pairs(args.arms, args.pairs) if args.pairs is not None else []
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    flags = [field for asset in nt.ASSETS for field in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    upstream = {}
    runs = [report.open_run(u, name, upstream) for name in args.runs]
    reference = runs[0]
    fingerprints = {reference['fingerprint']: reference['provenance']}
    for source in runs[1:]:
        report.check_pairing(reference, source, 'analyze', fingerprints)
        fingerprints[source['fingerprint']] = source['provenance']
    cfg, masks, counts = reference['cfg'], reference['masks'], reference['counts']
    selected = {arm['label']: arm for arm in cfg['arms']}
    arm_cfgs = [selected[label] for label in args.arms]
    totals = report.audit_stream(u, cfg, reference['refs'], reference['stream'], masks)
    dclm_root = u.ROOT / 'inputs/dclm'
    lo, hi = reference['stream']['test']['span']
    held = np.load(dclm_root / 'train.npy', mmap_mode='r', allow_pickle=False)[lo:hi]
    groups = np.load(dclm_root / 'groups.npy', mmap_mode='r', allow_pickle=False)
    assert u.digest(held, masks['index']) == reference['stream']['test']['sha256']
    hashes = copy_sources(u, out)

    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg['seed'])
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    views = {arm['view'] for arm in arm_cfgs}
    pieces = {piece for view in views for piece in view.split('+')}
    steps = dict(native=0, mix=cfg['mix'], final=cfg['mix'] + cfg['review'])
    model_rows, by_model, verification = [], [], {}
    for source in runs:
        tag, source_cfg = source['tag'], source['cfg']
        asset_dir = out / 'assets' / tag
        asset_dir.mkdir(parents=True)
        dclm, sae_dir, spec, inputs = sae_collect.assets(u, source_cfg, asset_dir)
        assert dclm == dclm_root and spec == source['model'] and inputs == source['refs']['inputs']
        base = probe_capture.load_model(spec).eval().requires_grad_(False)
        assert engine.fingerprint(base) == source['fingerprint'] and groups.shape == (base.vocab,)
        basis, statistics = load_calibration(member(source, 'features.npz'), views, device)
        encoders = nt.load_encoders(sae_dir, spec, source_cfg, device, u) if pieces & trainer.DICTIONARY_VIEWS else {}
        logged = nr.read_summary(member(source, 'summary.csv'))
        native, replay_nll = score_panel(lambda x: base(x)['logits'], held, masks, groups, device)
        audit = verify_top1(replay_nll, source['native']['top1'][0], counts, logged, 'native', 0, 1)
        verification[tag] = {'native': dict(step=0, routes=1, **audit)}
        panel = {('native', 'native'): native}
        for arm_cfg in arm_cfgs:
            measured, audit = score_arm(u, engine, source, arm_cfg, base, basis, statistics, encoders,
                                        held, groups, totals, logged, device)
            panel.update(measured)
            verification[tag][arm_cfg['label']] = audit
        assert engine.fingerprint(base) == source['fingerprint']
        del base, encoders
        by_model.append(panel)
        model_rows.extend(summary_rows(dict(model=tag, lm=source_cfg['lm'], n_models=1), panel, counts, steps))

    panels = {key: np.stack([panel[key] for panel in by_model]) for key in by_model[0]}
    pooled = {key: sums.mean(axis=0) for key, sums in panels.items()}
    nr.write_csv(out / 'model_summary.csv', model_rows)
    nr.write_csv(out / 'summary.csv', list(summary_rows(dict(model='pooled', lm='pooled', n_models=4), pooled, counts, steps)))
    nr.write_csv(out / 'paired.csv', list(paired_rows(panels, args.arms, pairs, counts, args.draws)))
    np.savez_compressed(out / 'document_sums.npz', sums=np.stack(list(panels.values()), axis=1),
                        model=args.runs, lm=[source['cfg']['lm'] for source in runs],
                        arm=[arm for arm, _ in panels], stage=[stage for _, stage in panels],
                        step=[steps[stage] for _, stage in panels], metrics=METRICS, buckets=nr.BUCKETS,
                        counts=counts, line=masks['line'], index=masks['index'])
    u.save(out / 'verification.json', verification)
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], numpy=np.__version__, torch=str(torch.__version__),
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device), deterministic=True, tf32=False,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], batch=BATCH, stream=reference['stream'],
                    stages=steps, pairs=pairs, replay_document_bucket_atol=REPLAY_ATOL,
                    bootstrap_seed=nr.SEED, bootstrap_draws=args.draws, bootstrap_batch=nr.DRAW_BATCH,
                    bootstrap='Fixed LMs. Average document sums across LMs, resample the same documents for every comparison, and divide by the sampled bucket token count. Percentile 95% intervals omit zero-support draws.',
                    contrasts='Later minus earlier. Each requested arm pair subtracts the control change from the treated change.',
                    scoring='Deployed FP32 logits. Float64 logsumexp separates the true target group mass from conditional token probability. Common means group ID <= 1. Conditional Top1 breaks ties by lowest token ID. Targets and groups enter only after inference.',
                    replay_check='Archived Top1 is checked using FP32 log-softmax and answer gather. Reported NLL and its decomposition use independent Float64 reductions.',
                    sums_axes=['model', 'arm_stage', 'metric', 'document', 'bucket'],
                    within_acc='The within_acc document sum is a correct-answer count. CSV values divide by the same bucket token count as NLL.')
    u.save(out / 'settings.json', settings)
    for source in runs:
        path = Path(source['provenance']['path'])
        assert u.sha(path) == source['provenance']['sha256']
        u.check_files(source['root'], source['manifest']['files'])
        assert u.sha(path) == source['provenance']['sha256']
    nr.verify_upstream(u, upstream, {})
    assert u.sha(receipt) == receipt_sha
    for name, digest in hashes.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_review_mass', runs={item['tag']: item['provenance'] for item in runs},
                     upstream=upstream, access_sha256=receipt_sha, sources=hashes, settings=settings,
                     verification=verification))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--runs', nargs=4, required=True)
    parser.add_argument('--arms', nargs='+', required=True)
    parser.add_argument('--pairs', nargs='+', metavar='ARM:BASE')
    parser.add_argument('--draws', type=int, default=nr.DRAWS)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
