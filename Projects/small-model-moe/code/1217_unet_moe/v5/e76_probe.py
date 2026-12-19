"""Measure gate and correction interventions at sealed E76 mix checkpoints."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

import e53_intervene as sealed
import e76_focus


report, trainer, nr = sealed.report, sealed.trainer, sealed.nr
POLICIES = ('factual', 'equal', 'reverse', 'start', 'off', 'reverse_q', 'reverse_k')
BUCKETS = ('all', 'common', 'tail_first', 'tail_seen', 'B', 'C')
GATE_CHANNELS = ('g', 'g_start', 'g_minus_start', 'abs_g_minus_start')


def bucket_masks(archived):
    """Use the sealed causal partition of seen tail targets."""
    return {name: archived[name] for name in BUCKETS[:4]} | {
        'B': archived['tail_separate'], 'C': archived['tail_linked'],
    }


def bucket_document_sums(loss, masks):
    """Sum per-position loss by document in E76 bucket order."""
    return np.stack([np.sum(loss, axis=-1, where=masks[name], dtype=np.float64)
                     for name in BUCKETS], axis=-1)


def predict_policy(model, tokens, focus, initial, policy):
    assert not model.training
    original_gate = e76_focus.gate_probability
    original_projection = focus.projection.forward
    observed = []

    def gate(z, mass, cue, w, u, v, b):
        actual = original_gate(z, mass, cue, w, u, v, b)
        start = original_gate(z, mass, cue, **initial) if policy in ('factual', 'start') else None
        observed.append((actual, start))
        if policy == 'equal':
            return torch.full_like(actual, .5)
        if policy == 'reverse':
            return 1. - actual
        if policy == 'start':
            return start
        return actual

    def intervene_projection(z):
        projected = original_projection(z)
        if policy == 'off':
            return torch.zeros_like(projected)
        dq0, dk0, dq1, dk1 = projected.chunk(4, dim=-1)
        if policy == 'reverse_q':
            return torch.cat((dq1, dk0, dq0, dk1), dim=-1)
        return torch.cat((dq0, dk1, dq1, dk0), dim=-1)

    projection = (patch.object(focus.projection, 'forward', intervene_projection)
                  if policy in ('off', 'reverse_q', 'reverse_k') else nullcontext())
    with patch.object(e76_focus, 'gate_probability', gate), projection:
        logits = trainer.predict(model, tokens)
    (actual, start), = observed
    return logits, (actual, start)


def evaluate_policy(model, held, batch_size, focus, initial, policy):
    losses, observations = [], []
    with trainer.evaluating(model):
        for words in held.split(batch_size):
            logits, (actual, start) = predict_policy(model, words[:, :-1], focus, initial, policy)
            losses.append(trainer.per_position_ce(logits.float(), words[:, 1:]).cpu().numpy())
            if policy == 'factual':
                actual, start = actual.double(), start.double()
                delta = actual - start
                observations.append(torch.stack((actual, start, delta, delta.abs())).cpu().numpy())
    return np.concatenate(losses), np.concatenate(observations, axis=1) if policy == 'factual' else None


def gate_moments(values, masks, counts):
    """Store document sums and squared deviations from each document mean."""
    sums = np.stack([np.where(mask, values, 0.).sum(-1) for mask in masks.values()], axis=-1)
    m2 = []
    for index, mask in enumerate(masks.values()):
        n = counts[:, index]
        means = np.divide(sums[..., index], n, out=np.zeros_like(sums[..., index]), where=n > 0)
        m2.append(np.where(mask, (values - means[..., None]) ** 2, 0.).sum(-1))
    return sums, np.stack(m2, axis=-1)


def gate_rows(run, counts, sums, m2):
    for bucket, per_doc, s, centered in zip(BUCKETS, counts.T, sums.transpose(2, 0, 1),
                                            m2.transpose(2, 0, 1), strict=True):
        n = int(per_doc.sum())
        row = dict(run=run, bucket=bucket, n=n)
        present = per_doc > 0
        for key, totals, corrections in zip(GATE_CHANNELS, s, centered, strict=True):
            mean = float(totals.sum() / n) if n else None
            if n:
                local_mean = totals[present] / per_doc[present]
                variance = (corrections.sum() + np.sum(per_doc[present] * (local_mean - mean) ** 2)) / n
                std = float(np.sqrt(variance))
            else:
                std = None
            row.update({f'{key}_mean': mean, f'{key}_std': std})
        yield row


def branch_rows(run, focus):
    q0, k0, q1, k1 = focus.projection.weight.detach().cpu().double().chunk(4, dim=0)
    for part, left, right in (('Q', q0, q1), ('K', k0, k1)):
        a, b = (float(value.norm()) for value in (left, right))
        gap = float((left - right).norm())
        yield dict(run=run, projection=part, branch0_norm=a, branch1_norm=b, difference_norm=gap,
                   cosine=float((left * right).sum()) / (a * b) if a and b else None,
                   difference_over_mean_norm=gap / ((a + b) / 2.) if a + b else None)


def verify_state(model, before):
    actual = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    trainer.verify_tree(actual, before)


def evaluate_arm(u, engine, arm, out, device):
    run, cfg = arm['tag'], arm['cfg']
    dev = trainer.E2E_RANGES['e2e_dev'] if cfg['corpus'] == 'dclm_e2e' else report.sae.EXTRA_DEV
    start, stop = arm['stream']['test']['span']
    assert dev[0] <= start < stop <= dev[1], 'E76 probe requires the sealed DEV split'
    words, index, line, archived_masks, archived_counts = sealed.original_documents(u, arm)
    masks = bucket_masks(archived_masks)
    counts = np.stack([mask.sum(-1) for mask in masks.values()], axis=-1)
    np.testing.assert_array_equal(counts[:, 3], counts[:, 4] + counts[:, 5])
    held = trainer.ids(words, device)
    active, binding = sealed.e36_deploy.load_mix(u, engine, arm)
    active.requires_grad_(False)
    fingerprint = engine.fingerprint(active)
    before = {name: value.detach().to(device='cpu', copy=True) for name, value in active.state_dict().items()}
    spec = cfg['focus']
    focus = active.adapters[spec['layer']].focus
    initial = {name: value.to(device) for name, value in e76_focus.initial_coefficients(spec['gate'], active.base.dim).items()}

    factual, values = evaluate_policy(active, held, cfg['batch'], focus, initial, 'factual')
    factual_error = sealed.verify_normal(arm, nr.document_sums(factual, archived_masks), archived_counts, line, index)
    assert np.isfinite(values).all()
    gate_sum, gate_m2 = gate_moments(values, masks, counts)
    panels = [bucket_document_sums(factual, masks)]
    for policy in POLICIES[1:]:
        losses, _ = evaluate_policy(active, held, cfg['batch'], focus, initial, policy)
        panels.append(bucket_document_sums(losses, masks))
    sums = np.stack(panels)
    assert np.isfinite(sums).all() and (sums >= 0.).all() and not sums[:, counts == 0].any()
    assert engine.fingerprint(active) == fingerprint
    verify_state(active, before)

    destination = out / run
    destination.mkdir()
    np.savez_compressed(destination / 'sums.npz', policies=POLICIES, buckets=BUCKETS, gate_channels=GATE_CHANNELS,
                        sums=sums, counts=counts, gate_sum=gate_sum, gate_m2=gate_m2, line=line, index=index)
    levels = []
    for policy, panel in zip(POLICIES, sums, strict=True):
        totals = panel.sum(axis=0)
        deltas = (panel - sums[0]).sum(axis=0)
        for bucket, n, total, delta in zip(BUCKETS, counts.sum(0), totals, deltas, strict=True):
            levels.append(dict(run=run, policy=policy, bucket=bucket, n=int(n),
                               nll=float(total / n) if n else None,
                               delta_nll=float(delta / n) if n else None))
    path = arm['root'] / 'manifest.json'
    manifest = u.read(path)
    files = {name: manifest['files'][name] for name in ('mix.pt', 'stream.json', 'document_sums.npz')}
    u.check_files(arm['root'], files)
    assert u.sha(path) == arm['manifest_sha256']
    source = dict(manifest=str(path), manifest_sha256=arm['manifest_sha256'], files=files, config=cfg,
                  references=arm['refs'], test=arm['stream']['test'], mix_fingerprint=fingerprint,
                  factual_max_abs_document_nll_sum_error=factual_error, **binding)
    return levels, list(gate_rows(run, counts, gate_sum, gate_m2)), list(branch_rows(run, focus)), source


def run(tag, tags):
    import engine
    import universal as u

    assert tag.isidentifier() and tags and len(tags) == len(set(tags))
    assert all(name.isidentifier() and name != tag for name in tags)
    configs = {name: u.read(u.ROOT / 'analysis' / name / 'config.json') for name in tags}
    assets = dict.fromkeys((report.sae.ORIGINAL_CORPUS,))
    for name, cfg in configs.items():
        trainer.validate_config(cfg)
        assert 'focus' in cfg, name
        assets.update(dict.fromkeys((f'analysis/{name}', trainer.parent_asset(cfg), trainer.corpus_path(cfg))))
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    registry = {asset: u.registry_id(asset) for asset in assets}
    flags = [part for asset in registry.values() for part in ('--asset', asset)]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    code = sealed.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e76_probe.py'), Path(sealed.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    levels, gates, branches = [], [], []
    upstream, sources = {}, {}
    for name, cfg in configs.items():
        arm = report.open_arm(u, name)
        assert arm['cfg'] == cfg
        report.verify_inputs(u, arm, upstream)
        rows, stats, weights, sources[name] = evaluate_arm(u, engine, arm, out, device)
        levels.extend(rows)
        gates.extend(stats)
        branches.extend(weights)
    for name, rows in (('per_model', levels), ('gate', gates), ('branches', branches)):
        nr.write_csv(out / f'{name}.csv', rows)
    nr.verify_upstream(u, upstream, {})
    for item in sources.values():
        path = Path(item['manifest'])
        u.check_files(path.parent, item['files'])
        assert u.sha(path) == item['manifest_sha256']
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    assert u.sha(receipt) == access
    settings = dict(command=[sys.executable, *sys.argv], output=tag, runs=list(tags), python=sys.version,
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), device=str(device), autocast='bfloat16',
                    deterministic=True, tf32=False, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    checkpoint='mix.pt', training_updates=0, policies=POLICIES,
                    policy_definition=dict(factual='Sealed evaluation forward', equal='Set g to 0.5',
                                           reverse='Use 1-g', start='Evaluate the initial gate on current inputs',
                                           off='Zero only the four private QK projection outputs',
                                           reverse_q='Swap the two Q correction outputs. Keep factual g and K.',
                                           reverse_k='Swap the two K correction outputs. Keep factual g and Q.'),
                    buckets=dict(B='Seen tail target with no earlier transition from the current input',
                                 C='Seen tail target with an earlier transition from the current input'),
                    delta='Policy minus factual in nats per target. Positive values favor the factual forward.',
                    gate='Measure factual g and the initial gate on the same factual Q inputs. Report population '
                         'standard deviations. The gate receives only causal features.',
                    axes=dict(sums=['policy', 'document', 'bucket'], counts=['document', 'bucket'],
                              gate_sum=['gate_channel', 'document', 'bucket'],
                              gate_m2=['gate_channel', 'document', 'bucket']))
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_e76_probe', settings=settings, sources=sources, upstream=upstream,
                     registry=registry, code=code, access_sha256=access))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('arms', nargs='+')
    args = parser.parse_args(argv)
    return run(args.out, args.arms)


if __name__ == '__main__':
    main()
