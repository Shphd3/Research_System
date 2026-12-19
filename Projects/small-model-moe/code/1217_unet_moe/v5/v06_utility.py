"""Measure held-out private-route utility with a frozen four-route v06 arm.

Each batch encodes its prefix once. Prediction features pay for a separate
public last-layer read through the vocabulary head. The four-route read is
for offline scoring. Feature tensors stay in memory. Only TEST outcomes,
actions, document aggregates and document coordinates are archived.
"""
import argparse
from dataclasses import dataclass
import importlib
from itertools import chain
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nat_report as nr
import v06
import v06_report as report
import v06_signals as signals
import v06_train as trainer


nt = trainer.nt
VIEWS = ('prefix', 'match', 'prediction', 'hidden', 'pca', 'scores', 'sae', 'random')
FAMILIES = tuple((view,) for view in VIEWS) + tuple(('prefix', view) for view in VIEWS[1:]) + (
    ('prefix', 'match', 'prediction'), ('prefix', 'match', 'sae'), ('prefix', 'match', 'random'),
)
ALPHAS = (0.0001, 0.01, 1.0)
SPLITS = ('fit', 'dev', 'test')
REFERENCES = ('public', 'fit_fixed', 'prefix')
DISK_BYTES = 35_000_000


def fit_positions(documents, length, stride, seed):
    """Independently sample one coordinate per document and stride block."""
    assert 1 <= stride <= length
    starts = np.arange(0, length, stride)
    widths = np.minimum(stride, length - starts)
    rng = np.random.default_rng(seed)
    return starts + rng.integers(widths, size=(documents, len(starts)))


def document_splits(u, train, index, source, start, sizes, disjoint_documents):
    cfg = source['cfg']
    forbidden = {'reserved': (0, nt.data.RESERVED_END),
                 'train': (cfg['train_start'], cfg['train_start'] + cfg['batch'] * (cfg['mix'] + cfg['review'])),
                 'test': (cfg['test_start'], cfg['test_start'] + cfg['test_rows'])}
    for name in ('train', 'test'):
        lo, hi = forbidden[name]
        assert source['stream'][name] == dict(span=[lo, hi], sha256=u.digest(train[lo:hi], index[lo:hi]))
    np.testing.assert_array_equal(index[slice(*forbidden['test'])], source['masks']['index'])
    assert source['stream']['reserved_span'] == list(forbidden['reserved'])
    boundaries = start + np.cumsum((0, *sizes))
    spans = dict(zip(SPLITS, zip(boundaries[:-1].tolist(), boundaries[1:].tolist()), strict=True))
    end = int(boundaries[-1])
    assert end <= len(train) == len(index)
    assert all(end <= lo or hi <= start for lo, hi in forbidden.values()), (spans, forbidden)
    pools = {name: (train[lo:hi], index[lo:hi]) for name, (lo, hi) in spans.items()}
    reserved_rows = chain.from_iterable(train[lo:hi] for lo, hi in forbidden.values())
    reserved_index = chain.from_iterable(index[lo:hi] for lo, hi in forbidden.values())
    kept, audit = disjoint_documents(reserved_rows, reserved_index, pools)
    for name, (lo, hi) in spans.items():
        np.testing.assert_array_equal(kept[name], np.arange(hi - lo), err_msg=f'{name}: {audit[name]}')
    return pools, spans, forbidden, audit


@dataclass(frozen=True)
class Panel:
    features: dict
    ce: torch.Tensor
    prior: torch.Tensor
    log_gate: torch.Tensor


@torch.no_grad()
def extract(arm, view, rows, basis, statistics, encoders, batch, device, positions=None):
    """Encode full causal inputs. Keep only sampled FIT coordinates on the host."""
    length = rows.shape[1] - 1 if positions is None else positions.shape[1]
    shape = (len(rows), length)
    ce = torch.empty((*shape, v06.ROUTES), dtype=torch.float32)
    prior = torch.empty(shape, dtype=torch.uint8)
    log_gate = torch.empty_like(ce)
    features, names = {}, {}
    for start in range(0, len(rows), batch):
        part = slice(start, start + batch)
        words = nt.ids(rows[part], device)
        ctx, gate_inputs = trainer.make_features(arm, words[:, :-1], view, basis, statistics, encoders)
        pred = arm.predict(ctx, gate_inputs)
        route = v06._route_indices(pred['log_gate'])
        if positions is None:
            def take(value):
                return value
        else:
            coordinates = torch.as_tensor(positions[part], device=device)
            documents = torch.arange(len(words), device=device)[:, None]

            def take(value):
                return value[documents, coordinates]

        ce[part] = -v06._answer_log_probs(take(pred['logits']), take(words[:, 1:])).cpu()
        prior[part] = take(route).cpu()
        log_gate[part] = take(pred['log_gate']).cpu()
        del pred
        public = arm._read(ctx.F, ctx.G, ctx.skip, arm._value(ctx))
        extracted = signals.causal_views(arm, ctx, basis, encoders, public, VIEWS)
        for key, (value, columns) in extracted.items():
            if key not in features:
                features[key] = torch.empty((*shape, len(columns)), dtype=torch.float32)
                names[key] = columns
            features[key][part] = take(value).cpu()
        del public, extracted
    assert torch.isfinite(ce).all()
    return Panel(features, ce, prior, log_gate), names


def feature_block(features, family, part, device, donors=None):
    values = [features[family[0]][part].to(device=device, dtype=torch.float64)]
    auxiliary = part if donors is None else donors[part]
    values.extend(features[key][auxiliary].to(device=device, dtype=torch.float64) for key in family[1:])
    return torch.cat(values, dim=-1) if len(values) > 1 else values[0]


def document_batches(documents, batch):
    return (slice(start, min(start + batch, documents)) for start in range(0, documents, batch))


def private_delta(ce):
    ce = ce.double()
    return ce[..., 1:] - ce[..., :1]


@dataclass(frozen=True)
class Ridge:
    mean: torch.Tensor
    scale: torch.Tensor
    intercept: torch.Tensor
    weight: torch.Tensor

    def predict(self, features):
        return (features - self.mean) / self.scale @ self.weight + self.intercept


def fit_candidates(fit, family, batch, device):
    """Fit on FIT only. The intercept is unpenalized and lambda is N times alpha."""
    width = sum(fit.features[name].shape[-1] for name in family)
    kwargs = dict(device=device, dtype=torch.float64)
    total = torch.zeros(width, **kwargs)
    n = fit.ce[..., 0].numel()
    intercept = private_delta(fit.ce).mean((0, 1)).to(device)
    for part in document_batches(len(fit.ce), batch):
        x = feature_block(fit.features, family, part, device).flatten(0, 1)
        total += x.sum(0)
    mean = total / n
    gram = torch.zeros((width, width), **kwargs)
    cross = torch.zeros((width, v06.ROUTES - 1), **kwargs)
    for part in document_batches(len(fit.ce), batch):
        x = feature_block(fit.features, family, part, device).flatten(0, 1) - mean
        delta = private_delta(fit.ce[part]).flatten(0, 1).to(device) - intercept
        gram.addmm_(x.T, x)
        cross.addmm_(x.T, delta)
    scale = (gram.diagonal() / n).sqrt()
    scale = torch.where(scale == 0, 1., scale)
    gram = gram / scale[:, None] / scale
    cross = cross / scale[:, None]
    eye = torch.eye(width, **kwargs)
    return {alpha: Ridge(mean, scale, intercept, torch.linalg.solve(gram + (n * alpha) * eye, cross))
            for alpha in ALPHAS}


def infer(models, features, family, batch, device, *, donors=None):
    """Predict three private-minus-public deltas and select among four routes.

    When donors are supplied, the first feature block stays in its own document.
    Each other block comes from the same donor at the identical position.
    """
    shape = features[family[0]].shape[:2]
    predictions = {alpha: torch.empty((*shape, v06.ROUTES - 1), dtype=torch.float64) for alpha in models}
    actions = {alpha: torch.empty(shape, dtype=torch.uint8) for alpha in models}
    for part in document_batches(shape[0], batch):
        x = feature_block(features, family, part, device, donors)
        for alpha, ridge in models.items():
            delta = ridge.predict(x)
            predictions[alpha][part] = delta.cpu()
            actions[alpha][part] = torch.cat((torch.zeros_like(delta[..., :1]), delta), dim=-1).argmin(-1).cpu()
    return predictions, actions


def route_loss(ce, actions):
    return ce.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)


def choose_alpha(actions, dev_ce):
    scores = {alpha: float(route_loss(dev_ce, choice).double().mean()) for alpha, choice in actions.items()}
    return min(scores, key=lambda alpha: (scores[alpha], alpha)), scores


def action_controls(actions, seed):
    permuted, donors = signals.shuffle_documents(actions, seed)
    swap = torch.tensor([0, 2, 3, 1], dtype=torch.uint8, device=actions.device)
    return {'policy': actions, 'swap': swap[actions.long()], 'permuted': permuted}, donors


def donor_order(documents, seed):
    return signals.shuffle_documents(torch.arange(documents), seed)[1]


def regression_mse(prediction, ce):
    return float((prediction - private_delta(ce)).square().mean())


def evaluate_policies(fit, dev, test, batch, device, seed):
    best_fixed = int(fit.ce.double().mean((0, 1)).argmin())
    actions, mixtures, diagnostics, coefficients = {}, {}, [], {}
    shape = test.ce.shape[:2]
    for name, expert in [('public', 0), *((f'fixed_{r}', r) for r in range(1, v06.ROUTES)), ('fit_fixed', best_fixed)]:
        actions[name, 'policy'] = torch.full(shape, expert, dtype=torch.uint8)
    controls, donors = action_controls(test.prior, seed)
    actions.update({('prior_top1', variant): action for variant, action in controls.items()})
    actions['oracle', 'policy'] = test.ce.argmin(-1).to(torch.uint8)
    mixtures['prior_soft', 'policy'] = (-(test.log_gate - test.ce).logsumexp(-1), test.log_gate.exp())
    static = private_delta(fit.ce).mean((0, 1))
    dev_static, test_static = (regression_mse(static, panel.ce) for panel in (dev, test))
    for family in FAMILIES:
        name = '+'.join(family)
        candidates = fit_candidates(fit, family, batch, device)
        prediction, choices = infer(candidates, dev.features, family, batch, device)
        chosen, dev_ce = choose_alpha(choices, dev.ce)
        selected = {chosen: candidates[chosen]}
        held_prediction, held_choices = infer(selected, test.features, family, batch, device)
        controls, _ = action_controls(held_choices[chosen], seed)
        if len(family) > 1:
            _, ablated = infer(selected, test.features, family, batch, device, donors=donors)
            controls['aux_permuted'] = ablated[chosen]
        actions.update({(name, variant): action for variant, action in controls.items()})
        for alpha in ALPHAS:
            diagnostics.append(dict(method=name, alpha=alpha, ridge_lambda=alpha * fit.ce[..., 0].numel(),
                                    selected=alpha == chosen, dev_deployed_nll=dev_ce[alpha],
                                    dev_mse=regression_mse(prediction[alpha], dev.ce), dev_static_mse=dev_static,
                                    test_mse=regression_mse(held_prediction[chosen], test.ce) if alpha == chosen else None,
                                    test_static_mse=test_static if alpha == chosen else None))
        ridge = selected[chosen]
        for key in ('mean', 'scale', 'intercept', 'weight'):
            coefficients[f'{name}/{key}'] = getattr(ridge, key).cpu().numpy()
    return actions, mixtures, diagnostics, coefficients, donors, best_fixed


def document_results(ce, actions, mixtures, masks):
    counts = np.stack([masks[key].sum(-1) for key in nr.BUCKETS], axis=-1)
    sums, loads = {}, {}
    for case, choice in actions.items():
        sums[case] = nr.document_sums(route_loss(ce, choice).numpy(), masks)
        loads[case] = np.stack([nr.document_sums((choice == r).numpy(), masks) for r in range(v06.ROUTES)], axis=-1)
    for case, (loss, probability) in mixtures.items():
        sums[case] = nr.document_sums(loss.numpy(), masks)
        loads[case] = np.stack([nr.document_sums(probability[..., r].numpy(), masks) for r in range(v06.ROUTES)], axis=-1)
    return counts, sums, loads


def bootstrap_means(sums, counts, draws, seed=nr.SEED):
    """Share each sampled document multiplicity across all methods and buckets."""
    docs, buckets = counts.shape
    matrix = np.ascontiguousarray(np.stack(tuple(sums.values()), axis=1).reshape(docs, -1))
    rng = np.random.default_rng(seed)
    result = np.empty((draws, len(sums), buckets))
    for lo in range(0, draws, nr.DRAW_BATCH):
        hi = min(lo + nr.DRAW_BATCH, draws)
        sampled = rng.integers(docs, size=(hi - lo, docs))
        weights = np.stack([np.bincount(row, minlength=docs) for row in sampled]).astype(np.float64)
        denominator = weights @ counts
        numerator = (weights @ matrix).reshape(hi - lo, len(sums), buckets)
        result[lo:hi] = numerator / np.where(denominator > 0, denominator, np.nan)[:, None, :]
    return result


def report_rows(sums, loads, counts, draws):
    cases = list(sums)
    index = {case: i for i, case in enumerate(cases)}
    totals = np.stack([sums[case].sum(0) for case in cases])
    n = counts.sum(0)
    means = totals / np.where(n > 0, n, np.nan)
    boot = bootstrap_means(sums, counts, draws)
    summary, paired = [], []

    def contrast(bucket, terms):
        indices, signs = zip(*[(index[case], sign) for case, sign in terms], strict=True)
        point = float(np.asarray(signs) @ means[list(indices), bucket]) if n[bucket] else None
        samples = boot[:, list(indices), bucket] @ np.asarray(signs)
        valid = samples[np.isfinite(samples)]
        low, high = np.percentile(valid, (2.5, 97.5)).tolist() if len(valid) else (None, None)
        return point, low, high, len(valid)

    for case in cases:
        method, variant = case
        i = index[case]
        route_loads = loads[case].sum(0)
        for b, bucket in enumerate(nr.BUCKETS):
            row = dict(method=method, variant=variant, bucket=bucket, n=int(n[b]),
                       documents=int(np.count_nonzero(counts[:, b])), nll_sum=float(totals[i, b]),
                       nll=float(means[i, b]) if n[b] else None, nondeployable=method == 'oracle',
                       load_kind='prior_probability' if method == 'prior_soft' else 'assignments')
            for route in range(v06.ROUTES):
                load = float(route_loads[b, route]) if method == 'prior_soft' else int(route_loads[b, route])
                row[f'load_{route}'] = load
                row[f'load_fraction_{route}'] = load / n[b] if n[b] else None
            for reference in REFERENCES:
                point, low, high, valid = contrast(b, ((case, 1), ((reference, 'policy'), -1)))
                row[f'delta_vs_{reference}'] = point
                row[f'lower_vs_{reference}'] = low
                row[f'upper_vs_{reference}'] = high
                row[f'valid_draws_vs_{reference}'] = valid
            summary.append(row)
            if variant != 'policy':
                continue
            for control in ('swap', 'permuted', 'aux_permuted'):
                other = method, control
                if other not in index:
                    continue
                terms = ((case, 1), (other, -1))
                comparisons = [('policy_minus_control', terms)]
                if method != 'prefix' and ('prefix', control) in index:
                    comparisons.append(('interaction_vs_prefix', (*terms, (('prefix', 'policy'), -1), (('prefix', control), 1))))
                for comparison, signed in comparisons:
                    point, low, high, valid = contrast(b, signed)
                    paired.append(dict(method=method, control=control, comparison=comparison, bucket=bucket,
                                       n=int(n[b]), point=point, lower=low, upper=high, valid_draws=valid, draws=draws))
    return summary, paired


def load_arm(u, source, arm_label, base, device):
    cfg, refs = source['cfg'], source['refs']
    arm_cfg, = (arm for arm in cfg['arms'] if arm['label'] == arm_label)
    assert arm_cfg['mode'] in v06.INDEPENDENT
    root, manifest = source['root'], source['manifest']
    path = report.member(root, manifest, f'{arm_label}/mix.pt')
    finish = u.read(report.member(root, manifest, f'{arm_label}/finish.json'))
    digest = manifest['files'][f'{arm_label}/mix.pt']
    assert u.sha(path) == digest == finish['checkpoints']['mix.pt']
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert (saved['config'], saved['arm'], saved['references'], saved['progress']['step']) == (cfg, arm_cfg, refs, cfg['mix'])
    calibration = report.member(root, manifest, 'features.npz')
    with np.load(calibration, allow_pickle=False) as archive:
        basis = tuple(torch.as_tensor(archive[key], device=device) for key in ('pca_center', 'pca_vectors'))
        view = arm_cfg['view']
        statistics = {} if view == 'none' else {
            view: tuple(torch.as_tensor(archive[f'{view}_{key}'], device=device) for key in ('mean', 'scale')),
        }
    arm, optimizer = trainer.build_arm(base, arm_cfg, statistics, cfg['seed'])
    trainer.restore_checkpoint(arm, optimizer, saved)
    return arm.eval().requires_grad_(False), arm_cfg, basis, statistics, digest


def run(args):
    import engine
    import probe_capture
    import sae_collect
    import universal as u

    assert all(name.isidentifier() for name in (args.name, args.run, args.arm)) and args.name != args.run
    assert args.fit > 0 and args.dev > 0 and args.test >= 2 and args.batch > 0 and args.draws > 0
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    flags = [arg for asset in nt.ASSETS for arg in ('--asset', u.registry_id(asset))]
    receipt = out / 'access.json'
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access_sha = u.sha(receipt)
    upstream = {}
    source = report.open_run(u, args.run, upstream)
    cfg = source['cfg']
    dclm, sae_dir, model_spec, inputs = sae_collect.assets(u, cfg, out)
    assert source['model'] == model_spec
    nr.verify_upstream(u, inputs, upstream)
    modules = ('universal', 'util', 'engine', 'probe_capture', 'per_layer', 'pyramid', 'joint_query',
               'phase_layout', 'nat_data', 'nat_train', 'nat_report', 'nat_gain', 'sae_collect',
               'sae_step', 'topk_sae', 'v06', 'v06_train', 'v06_report', 'v06_signals')
    paths = [Path(__file__).resolve(), *(Path(importlib.import_module(name).__file__).resolve() for name in modules)]
    src = out / 'src'
    src.mkdir()
    hashes = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)

    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    base = probe_capture.load_model(model_spec)
    assert engine.fingerprint(base) == source['fingerprint']
    arm, arm_cfg, basis, statistics, mix_sha = load_arm(u, source, args.arm, base, device)
    arm_fingerprint = engine.fingerprint(arm)
    del base
    encoders = nt.load_encoders(sae_dir, model_spec, cfg, device, u)
    train, index, groups = (np.load(dclm / name, mmap_mode='r', allow_pickle=False)
                            for name in ('train.npy', 'train_index.npy', 'groups.npy'))
    sizes = args.fit, args.dev, args.test
    pools, spans, forbidden, audit = document_splits(u, train, index, source, args.start, sizes,
                                                    sae_collect.disjoint_documents)
    positions = fit_positions(args.fit, train.shape[1] - 1, args.stride, args.seed)
    panels = {}
    for split in SPLITS:
        panels[split], columns = extract(arm, arm_cfg['view'], pools[split][0], basis, statistics,
                                         encoders, args.batch, device, positions if split == 'fit' else None)
    actions, mixtures, diagnostics, coefficients, donors, best_fixed = evaluate_policies(
        panels['fit'], panels['dev'], panels['test'], args.batch, device, args.seed)
    held_ce = panels['test'].ce
    del panels
    held, held_index = pools['test']
    masks = nt.data.test_masks(held, groups, batch=args.batch)
    counts, sums, loads = document_results(held_ce, actions, mixtures, masks)
    summary, paired = report_rows(sums, loads, counts, args.draws)
    nr.write_csv(out / 'summary.csv', summary)
    nr.write_csv(out / 'paired.csv', paired)
    nr.write_csv(out / 'ridge.csv', diagnostics)
    line = np.arange(*spans['test'])
    np.savez_compressed(out / 'test.npz', line=line, index=held_index, route_ce=held_ce.numpy(),
                        action_cases=np.asarray(list(actions)), actions=np.stack([a.numpy() for a in actions.values()]),
                        donors=donors.numpy())
    np.savez_compressed(out / 'document_sums.npz', line=line, index=held_index, cases=np.asarray(list(sums)),
                        buckets=nr.BUCKETS, counts=counts, sums=np.stack(list(sums.values())),
                        loads=np.stack([loads[case] for case in sums]))
    np.savez_compressed(out / 'ridge_coefficients.npz', **coefficients)
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], spans=spans, forbidden=forbidden,
                    disjointness=audit, split_sha256={name: u.digest(*pool) for name, pool in pools.items()},
                    fit_positions_sha256=u.digest(positions), fit_positions=int(positions.size),
                    families={'+'.join(family): family for family in FAMILIES}, columns=columns, best_fit_route=best_fixed,
                    fit='Independent uniform position in each stride block per document, including a partial last block.',
                    selection='Minimum all-position DEV Top1 NLL, then smaller alpha. TEST is scored with frozen coefficients.',
                    regression_mse='Unweighted mean over evaluated positions and three private-minus-public outcomes. Static predicts the FIT means.',
                    public_prediction_cost='An extra public last-layer read from cached context, including V/O, native MoE and vocabulary projection.',
                    controls='Action permutation uses a common seeded donor cycle at equal positions. Auxiliary permutation keeps prefix and moves all auxiliary views jointly. Swap maps 1 to 2 to 3 to 1.',
                    bootstrap=dict(seed=nr.SEED, draws=args.draws, batch=nr.DRAW_BATCH, numpy=np.__version__,
                                   recipe='default_rng(seed).integers(documents, size=(batch_draws, documents)), in test.npz document order. Shared draws across all methods and buckets.',
                                   interval='Paired document percentile 95%. Each draw divides by its sampled token count. Zero-support draws are excluded.'),
                    gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), dtype='float32',
                    ridge_dtype='float64', tf32=False, deterministic=True,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'settings.json', settings)
    assert engine.fingerprint(arm) == arm_fingerprint
    manifest_path = Path(source['provenance']['path'])
    assert u.sha(manifest_path) == source['provenance']['sha256']
    u.check_files(source['root'], source['manifest']['files'])
    nr.verify_upstream(u, upstream, {})
    assert u.sha(receipt) == access_sha
    assert all(u.sha(path) == u.sha(src / path.name) == hashes[str(path)] for path in paths)
    u.seal(out, dict(kind='v5_v06_route_utility', source=source['provenance'], model=model_spec, arm=arm_cfg,
                     mix_sha256=mix_sha, arm_fingerprint=arm_fingerprint, upstream=upstream,
                     access_sha256=access_sha, sources=hashes, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    assert sum(path.stat().st_size for path in out.rglob('*') if path.is_file()) <= DISK_BYTES


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('name', 'run', 'arm'):
        cli.add_argument(field)
    for field, default in (('start', 184200), ('fit', 2048), ('dev', 512), ('test', 1024),
                           ('stride', 8), ('seed', 712), ('batch', 16), ('draws', 4096)):
        cli.add_argument('--' + field, type=int, default=default)
    run(cli.parse_args())
