"""Audit how static category priors and within-category choice explain E99 CE."""
import argparse
import csv
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

import e99_train as train
import e99_fork as fork


u, e70, engine = train.u, train.e70, train.engine
ARMS = ('e99base', 'e99late', 'e99same', 'e99null', 'e99layer', 'e99early')
REMIXES = ('mean', 'swap', 'abc', 'permute', 'freq')
CALIBRATION_ROWS = 2048
SCORE_ROWS = 4
METRICS = train.METRICS
CLASSES = train.CLASSES


def class_masks(x, tail):
    a, c = fork.causal_masks(x, tail)
    return a, tail & ~(a | c), c, (~tail).expand_as(a)


def remix(left, right, masks, rule, perm):
    """Reuse factual branch logits. Mask classification never uses the target."""
    assert rule in REMIXES
    left, right = left.float(), right.float()
    mean = .5 * left + .5 * right
    if rule == 'mean':
        return mean
    a, b, c, _ = masks
    if rule == 'freq':
        return torch.where(a | b | c, left, mean)
    if rule == 'swap':
        a, c = c, a
    elif rule == 'permute':
        a, c = a.index_select(-1, perm), c.index_select(-1, perm)
    return torch.where(a, left, torch.where(c, right, mean))


def score(logits, y, masks):
    """Return [doc, position, metric], log category mass and gold class IDs."""
    with torch.autocast(logits.device.type, enabled=False):
        logits = logits.float()
        centered = logits - logits.amax(-1, keepdim=True)
        normalizer = centered.logsumexp(-1, keepdim=True)
        target = y.unsqueeze(-1)
        gold = centered.gather(-1, target)
        member = torch.cat([mask.gather(-1, target) for mask in masks], dim=-1)
        category = member.to(torch.int64).argmax(-1)
        assert bool((member.sum(-1) == 1).all())
        partition = torch.stack([centered.masked_fill(~mask, -torch.inf).logsumexp(-1)
                                 for mask in masks], dim=-1)
        log_p = partition - normalizer
        gold_log_p = log_p.gather(-1, category.unsqueeze(-1)).squeeze(-1)
        gold_mask = masks[0] & member[..., 0:1]
        for i in range(1, len(CLASSES)):
            gold_mask = gold_mask | (masks[i] & member[..., i:i + 1])
        within = (centered - gold).masked_fill(~gold_mask, -torch.inf).logsumexp(-1)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction='none').reshape_as(y)
        return torch.stack((ce, -gold_log_p, within), dim=-1), log_p, category


def verify_scores(values, log_p, category):
    assert np.isfinite(values).all() and np.all(np.isfinite(log_p) | np.isneginf(log_p))
    gold = np.take_along_axis(log_p, category[..., None], axis=-1)[..., 0]
    assert np.isfinite(gold).all()
    np.testing.assert_allclose(np.exp(log_p).sum(-1), 1., atol=1e-6, rtol=0.)
    np.testing.assert_array_equal(values[..., 1], -gold)
    np.testing.assert_allclose(values[..., 1:].sum(-1), values[..., 0], atol=2e-5, rtol=2e-6)


def bias_objective(beta, log_p, category, ce_mean):
    from scipy.special import logsumexp

    bias = np.r_[beta, 0.]
    shifted = log_p + bias
    denominator = logsumexp(shifted, axis=1)
    fitted_mass = np.exp(shifted - denominator[:, None]).mean(axis=0)
    observed = np.bincount(category, minlength=len(CLASSES)) / len(category)
    return float(ce_mean + np.mean(denominator - bias[category])), (fitted_mass - observed)[:3]


def fit_bias(log_p, category, ce):
    """Fit the three free offsets from calibration rows only. D is the reference."""
    from scipy.optimize import minimize

    mass = np.asarray(log_p, dtype=np.float64).reshape(-1, len(CLASSES))
    gold = np.asarray(category, dtype=np.int64).ravel()
    ce_mean = np.mean(ce, dtype=np.float64)
    initial = np.zeros(3, dtype=np.float64)
    args = (mass, gold, ce_mean)
    raw, _ = bias_objective(initial, *args)
    result = minimize(bias_objective, initial, args=args, jac=True, method='L-BFGS-B',
                      options={'ftol': 1e-15, 'gtol': 1e-10})
    grad_max = float(np.max(np.abs(result.jac)))
    assert result.success and grad_max <= 1e-7 and result.fun <= raw + 1e-12, result.message
    return np.r_[result.x, 0.], dict(converged=bool(result.success), iterations=int(result.nit),
                                    gradient=result.jac.tolist(), gradient_max_abs=grad_max,
                                    training_positions=len(gold), raw_objective=raw,
                                    corrected_objective=float(result.fun))


def compose(class_nll, within):
    return np.stack((class_nll + within, class_nll, within), axis=-1)


def corrected(values, log_p, category, bias):
    from scipy.special import logsumexp

    shifted = log_p.astype(np.float64) + bias
    updated_log_p = shifted - logsumexp(shifted, axis=-1, keepdims=True)
    gold = np.take_along_axis(updated_log_p, category[..., None], axis=-1)[..., 0]
    class_nll = -gold
    ce = values[..., 0].astype(np.float64) + class_nll - values[..., 1].astype(np.float64)
    result = np.stack((ce, class_nll, values[..., 2]), axis=-1)
    np.testing.assert_allclose(result[..., 1:].sum(-1), ce, atol=2e-5, rtol=2e-6)
    return result


@torch.no_grad()
def replay(model, words, tail, spec, perm, *, interventions=(), batch=e70.BATCH, bf16=True):
    """Score a split with one factual forward per batch and optional logit-only remixes."""
    device = tail.device
    collected = {name: [] for name in ('raw', *interventions)}
    probabilities, categories = [], []
    for start in range(0, len(words), batch):
        ids = torch.as_tensor(words[start:start + batch].astype(np.int64), device=device)
        x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            if spec['rule'] == 'shared':
                assert not interventions
                output = model(x)
            else:
                output = fork.fork_forward(model, x, spec['layer'], tail, spec['rule'], perm, details=True)
        for offset in range(0, len(ids), SCORE_ROWS):
            part = slice(offset, offset + SCORE_ROWS)
            masks = class_masks(x[part], tail)
            values, log_p, gold = score(output['logits'][part], y[part], masks)
            collected['raw'].append(values.cpu().numpy())
            probabilities.append(log_p.cpu().numpy())
            categories.append(gold.cpu().numpy())
            for rule in interventions:
                logits = remix(output['left_logits'][part], output['right_logits'][part], masks, rule, perm)
                values, _, _ = score(logits, y[part], masks)
                collected[rule].append(values.cpu().numpy())
        del output
    traces = {name: np.concatenate(parts) for name, parts in collected.items()}
    log_p, category = np.concatenate(probabilities), np.concatenate(categories)
    verify_scores(traces['raw'], log_p, category)
    for name in interventions:
        values = traces[name]
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values[..., 1:].sum(-1), values[..., 0], atol=2e-5, rtol=2e-6)
        if name == spec['rule']:
            np.testing.assert_array_equal(values, traces['raw'])
    return traces, log_p, category


def compare_archive(path, actual, category, masks):
    with np.load(path, allow_pickle=False) as saved:
        for key, expected in dict(step=train.END, gold_class=category, metric_names=METRICS,
                                  class_names=CLASSES, mask_names=tuple(masks),
                                  masks=np.stack(list(masks.values()))).items():
            np.testing.assert_array_equal(saved[key], expected, err_msg=key)
        recorded = saved['values']
    np.testing.assert_array_equal(actual[..., 0], recorded[..., 0], err_msg=str(path))
    np.testing.assert_allclose(actual[..., 1:], recorded[..., 1:], atol=2e-5, rtol=2e-6)
    return recorded[..., 1].copy(), float(np.abs(actual[..., 1:] - recorded[..., 1:]).max())


def metric_rows(arm, traces, masks):
    for rule, values in traces.items():
        for bucket, mask in masks.items():
            n = int(mask.sum())
            means = values[mask].mean(0, dtype=np.float64).tolist() if n else [None] * len(METRICS)
            yield dict(arm=arm, condition=rule, bucket='overall' if bucket == 'all' else bucket,
                       n=n, **dict(zip(METRICS, means, strict=True)))


def run(tag):
    import e99_fork
    import per_layer
    import pyramid
    import util

    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    out.mkdir(exist_ok=False)
    code = e70.snapshot(out, u, (train, e99_fork, train.nat_data, engine, per_layer, pyramid, u, util))
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e99_prior.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    sources, parents, fits, rows = {}, {}, {}, []
    baseline_class = None
    anchor = None
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    for arm in ARMS:
        root = u.ROOT / 'analysis' / arm
        files = ('final.pt', 'dev_2048.npz', 'config.json', 'settings.json', 'finish.json')
        manifest, binding = train.open_seal(root, files)
        sources[arm] = binding
        assert manifest['kind'] == 'v5_e99_fork_train'
        settings, finish = (u.read(root / name) for name in ('settings.json', 'finish.json'))
        assert settings == manifest['settings'] and finish == manifest['finish']
        spec = settings['fork']
        assert (spec['rule'] == 'shared') == (arm == 'e99base') and not spec['pilot']
        assert finish['end'] == train.END
        digest = binding['files']['final.pt']
        final = finish['checkpoints']['final.pt']
        assert (final['step'], final['tokens'], final['sha256']) == (train.END, train.END * train.TOKENS_PER_STEP, digest)
        cfg, _, _, stream, upstream = train.parent_inputs(spec)
        assert cfg == u.read(root / 'config.json') and stream == settings['stream']
        assert upstream == manifest['sources']
        parents[arm] = upstream
        corpus = Path(upstream['corpus']['path'])
        order_path = Path(upstream['parent']['path']) / 'row_order.npy'
        order = np.load(order_path, allow_pickle=False)
        words, held, groups, dev_index = (np.load(corpus / name, mmap_mode='r', allow_pickle=False)
                                          for name in ('train.npy', 'dev.npy', 'groups.npy', 'dev_index.npy'))
        ordered, held = train.ordered_documents(words, held, groups, order, stream)
        calibration = ordered[-CALIBRATION_ROWS:]
        dev_index = dev_index[:e70.DEV_ROWS]
        masks = train.nat_data.test_masks(held, groups, batch=e70.BATCH)
        panel = dict(train_sha256=stream['train_sha256'], dev_sha256=stream['dev_sha256'],
                     calibration_sha256=u.digest(calibration), groups_sha256=u.digest(groups),
                     dev_index_sha256=u.digest(dev_index), row_order_sha256=stream['row_order_sha256'])
        if anchor is None:
            anchor = panel
        assert panel == anchor
        del ordered
        model, optimizer, payload = train.load_checkpoint(root / 'final.pt', sha256=digest)
        assert payload['fork_config'] == spec and payload['config'] == cfg and payload['step'] == train.END
        tail = torch.as_tensor(groups >= 2, device=device)
        perm = fork.make_perm(tail, spec['perm_seed'])
        if spec['rule'] == 'permute':
            torch.testing.assert_close(payload['perm'], perm.cpu(), atol=0, rtol=0)
        else:
            assert payload['perm'] is None
        del optimizer, payload
        model.eval()
        before = engine.fingerprint(model)
        cal, cal_log_p, cal_gold = replay(model, calibration, tail, spec, perm, bf16=cfg['bf16'])
        assert engine.fingerprint(model) == before
        bias, fit = fit_bias(cal_log_p, cal_gold, cal['raw'][..., 0])
        dev, dev_log_p, dev_gold = replay(model, held, tail, spec, perm,
                                          interventions=() if spec['rule'] == 'shared' else REMIXES, bf16=cfg['bf16'])
        assert engine.fingerprint(model) == before
        archived_class, archive_error = compare_archive(root / 'dev_2048.npz', dev['raw'], dev_gold, masks)
        if arm == 'e99base':
            baseline_class = archived_class
        dev['bias_corrected'] = corrected(dev['raw'], dev_log_p, dev_gold, bias)
        dev['base_class_model_within'] = compose(baseline_class.astype(np.float64), dev['raw'][..., 2])
        fits[arm] = dict(bias=dict(zip(CLASSES, bias.tolist(), strict=True)), fit=fit, fingerprint=before,
                         raw_ce_archive_exact=True, class_and_within_archive_max_abs=archive_error,
                         calibration_empty_class_slots=np.isneginf(cal_log_p).sum((0, 1)).tolist(),
                         dev_empty_class_slots=np.isneginf(dev_log_p).sum((0, 1)).tolist())
        np.savez_compressed(out / f'{arm}_calibration.npz', values=cal['raw'], log_p=cal_log_p, gold_class=cal_gold,
                            stream_row=np.arange(e70.ROWS - CALIBRATION_ROWS, e70.ROWS),
                            source_row=order[-CALIBRATION_ROWS:], position=np.arange(e70.SPAN),
                            metric_names=METRICS, class_names=CLASSES, bias=bias)
        np.savez_compressed(out / f'{arm}_dev.npz', values=np.stack(list(dev.values())), conditions=tuple(dev),
                            log_p=dev_log_p, gold_class=dev_gold, document=np.arange(len(held)), index=dev_index,
                            position=np.arange(e70.SPAN), metric_names=METRICS, class_names=CLASSES, bias=bias,
                            permutation=perm.cpu().numpy(), mask_names=tuple(masks), masks=np.stack(list(masks.values())))
        rows.extend(metric_rows(arm, dev, masks))
        print(arm, 'sealed DEV CE verified', fit['gradient_max_abs'], flush=True)
        del model, cal, dev
    with (out / 'metrics.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for binding in (*sources.values(), *(item for upstream in parents.values() for item in upstream.values())):
        train.check_binding(binding)
    for name, digest in code.items():
        assert u.sha(Path(name)) == u.sha(out / 'src' / Path(name).name) == digest
    settings = dict(command=sys.orig_argv, arms=ARMS, step=train.END, batch=e70.BATCH,
                    calibration_stream_rows=[e70.ROWS - CALIBRATION_ROWS, e70.ROWS], held_documents=e70.DEV_ROWS,
                    precision='BF16 model autocast, FP32 category statistics, FP64 bias fitting',
                    empty_classes='Use minus infinity for log category mass. The gold category is always finite.',
                    intervention='Only factual branch logits are computed. DEV remixes reuse these logits. Frequency uses left for all tail and mean for common.',
                    hybrid='Analytical sum of the sealed shared model gold-category NLL and each factual model within-category NLL.',
                    axes=dict(calibration_values=['document', 'position', 'metric'],
                              dev_values=['condition', 'document', 'position', 'metric'],
                              log_p=['document', 'position', 'category']), log_p_condition='raw')
    receipt = dict(settings=settings, panel=anchor, sources=sources, parents=parents, code=code, fits=fits, metrics=rows)
    u.save(out / 'results.json', receipt)
    u.seal(out, dict(kind='v5_e99_prior', **receipt))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    return run(parser.parse_args(argv).tag)


if __name__ == '__main__':
    main()
