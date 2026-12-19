"""Audit exact-ID and different-ID retrieval at sealed E53 and E54 mix checkpoints."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from e1_model import PRECISION_GATES, _disable_autocast
import e32_sparse as sparse
import e36_deploy


report, trainer, nr = e36_deploy.report, e36_deploy.trainer, e36_deploy.nr
data = trainer.data
POLICIES = ('normal', 'same', 'different', 'off', 'winner', 'full')
GATES = ('soft_bind', 'soft_detach', *PRECISION_GATES)
POLICY_DEFINITION = dict(
    normal='Use the sealed evaluation rule and the original match.',
    same='Keep same-ID predecessor weights and move all removed mass to the null slot.',
    different='Keep different-ID predecessor weights and move all removed mass to the null slot.',
    off='Move all real-slot mass to the null slot.',
    winner='Place the original real-slot mass on the highest-probability real slot.',
    full='Use the original match and the training read strength in evaluation.',
)


def same_ids(tokens):
    return tokens.unsqueeze(-1).eq(tokens.unsqueeze(-2))


def intervene_match(match, embeddings, tokens, policy):
    p, mass, _ = match
    if policy == 'off':
        return torch.zeros_like(p), torch.zeros_like(mass), torch.zeros_like(mass)
    if policy == 'winner':
        kept = torch.zeros_like(p).scatter(-1, p.argmax(-1, keepdim=True), mass.unsqueeze(-1))
    else:
        same = same_ids(tokens)
        kept = p.masked_fill(~same if policy == 'same' else same, 0.)
    with _disable_autocast(embeddings.device):
        # The first row and column have no left neighbors. Reduce before padding.
        left = F.normalize(embeddings[:, :-1].float(), dim=-1)
        left_sim = torch.bmm(left, left.transpose(1, 2))
        cue = F.pad((kept[:, 1:, 1:] * left_sim).sum(-1), (1, 0))
    return kept, kept.sum(-1), cue


def match_statistics(match, tokens):
    p, mass, _ = match
    different = ~same_ids(tokens)
    peak, at = p.max(-1, keepdim=True)
    different_winner = different.gather(-1, at).squeeze(-1) & mass.gt(0)
    return torch.stack((mass, p.masked_fill(~different, 0.).sum(-1), peak.squeeze(-1), different_winner), dim=-1)


def predict_policy(active, tokens, policy):
    assert not active.training
    rule = active.reuse_gate
    site = 'precision_match' if rule in PRECISION_GATES else 'soft_match'
    match_fn, read_fn = getattr(sparse, site), sparse.soft_read
    observed = []

    def matched(embeddings, past, rule, *args):
        assert past == 0
        match = match_fn(embeddings, past, rule, *args)
        observed.append(match_statistics(match, tokens) if policy == 'normal' else None)
        if policy in ('normal', 'full'):
            return match
        return intervene_match(match, embeddings, tokens, policy)

    def full_read(*args, training):
        return read_fn(*args, training=True)

    read_context = patch.object(sparse, 'soft_read', full_read) if policy == 'full' else nullcontext()
    with patch.object(sparse, site, matched), read_context:
        logits = trainer.predict(active, tokens)
    stats, = observed
    return logits, stats


def evaluate_policy(active, held, batch_size, masks, policy):
    losses, observations = [], []
    with trainer.evaluating(active):
        for words in held.split(batch_size):
            logits, stats = predict_policy(active, words[:, :-1], policy)
            losses.append(trainer.per_position_ce(logits.float(), words[:, 1:]).cpu().numpy())
            if policy == 'normal':
                observations.append(stats.cpu().numpy())
    sums = nr.document_sums(np.concatenate(losses), masks)
    diagnostics = []
    if policy == 'normal':
        observations = np.concatenate(observations)
        for bucket in data.BUCKETS:
            selected = observations[masks[bucket]]
            n = len(selected)
            totals = selected.sum(axis=0, dtype=np.float64)
            diagnostics.append(dict(bucket=bucket, n=n, mean_mass=float(totals[0] / n) if n else None,
                                    mean_different_id_mass=float(totals[1] / n) if n else None,
                                    mean_peak_probability=float(totals[2] / n) if n else None,
                                    different_id_real_winner_count=int(totals[3])))
    return sums, diagnostics


def original_documents(u, arm):
    cfg = arm['cfg']
    words, index, vocab_groups = report.load_corpus(u, arm)
    reserved_end = trainer.corpus_reserved_end(cfg)
    pools, spans, dedup = data.select_documents(words, index, cfg, reserved_end=reserved_end)
    identity = {name: dict(span=list(spans[name]), sha256=u.digest(*pair)) for name, pair in pools.items()}
    identity.update(deduplication=dedup, reserved_end=reserved_end)
    assert identity == arm['stream']
    held, held_index = pools['test']
    masks = data.test_masks(held, vocab_groups, batch=cfg['batch'])
    counts = np.stack([masks[bucket].sum(-1) for bucket in data.BUCKETS], axis=-1)
    return held, held_index, np.arange(*spans['test']), masks, counts


def verify_normal(arm, sums, counts, line, index):
    cfg = arm['cfg']
    steps = cfg['eval_steps']
    with np.load(arm['root'] / 'document_sums.npz', allow_pickle=False) as saved:
        for key, expected in dict(steps=steps, buckets=data.BUCKETS, counts=counts, line=line, index=index).items():
            np.testing.assert_array_equal(saved[key], expected, err_msg=key)
        archived = saved['sums']
        assert archived.shape == (len(steps), *counts.shape)
        expected = archived[steps.index(cfg['mix'])]
        report.close(sums, expected)
        return float(np.abs(sums - expected).max())


def snapshot(out, u):
    code = trainer.snapshot_sources(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e53_intervene.py'), script.with_name('test_e1_model.py'),
                 Path(report.__file__).resolve(), Path(e36_deploy.__file__).resolve(),
                 Path(e36_deploy.deploy.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def evaluate_arm(u, engine, arm, out, device):
    started = perf_counter()
    run, cfg = arm['tag'], arm['cfg']
    words, index, line, masks, counts = original_documents(u, arm)
    held = trainer.ids(words, device)
    tick = perf_counter()
    active, binding = e36_deploy.load_mix(u, engine, arm)
    fingerprint = engine.fingerprint(active)
    load_seconds = perf_counter() - tick
    levels, panels, timings = [], [], {}
    denominators = counts.sum(axis=0)
    for policy in POLICIES:
        tick = perf_counter()
        sums, diagnostics = evaluate_policy(active, held, cfg['batch'], masks, policy)
        timings[policy] = perf_counter() - tick
        assert sums.shape == counts.shape and np.isfinite(sums).all()
        assert not sums[counts == 0].any()
        if policy == 'normal':
            max_abs = verify_normal(arm, sums, counts, line, index)
            assert [row['n'] for row in diagnostics] == denominators.tolist()
            normal_rows = [dict(run=run, **row) for row in diagnostics]
        panels.append(sums)
        for bucket, n, total in zip(data.BUCKETS, denominators, sums.sum(axis=0), strict=True):
            levels.append(dict(run=run, policy=policy, bucket=bucket, n=int(n), nll=float(total / n) if n else None))
    assert engine.fingerprint(active) == fingerprint
    manifest_path = arm['root'] / 'manifest.json'
    assert u.sha(manifest_path) == arm['manifest_sha256']
    manifest = u.read(manifest_path)
    files = {name: manifest['files'][name] for name in ('mix.pt', 'stream.json', 'document_sums.npz')}
    u.check_files(arm['root'], files)
    destination = out / run
    destination.mkdir()
    np.savez_compressed(destination / 'sums.npz', run=run, policies=POLICIES, buckets=data.BUCKETS,
                        sums_axes=('policy', 'document', 'bucket'), counts_axes=('document', 'bucket'),
                        sums=np.stack(panels), counts=counts, line=line, index=index)
    source = dict(manifest=str(manifest_path), manifest_sha256=arm['manifest_sha256'], files=files, config=cfg,
                  references=arm['refs'], test=arm['stream']['test'], mix_fingerprint=fingerprint,
                  load_wall_seconds=load_seconds, policy_wall_seconds=timings,
                  normal_max_abs_document_nll_sum_error=max_abs, wall_seconds=perf_counter() - started, **binding)
    return levels, normal_rows, source


def run(tag, tags):
    import engine
    import universal as u

    assert tag.isidentifier() and tags and len(tags) == len(set(tags))
    assert all(name.isidentifier() and name != tag for name in tags)
    started = perf_counter()
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    code = snapshot(out, u)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    sources, upstream, registry = {}, {}, {}
    levels, diagnostics = [], []
    for name in tags:
        asset = f'analysis/{name}'
        registry[asset] = u.registry_id(asset)
        arm = report.open_arm(u, name)
        cfg = arm['cfg']
        assert cfg['mode'] == 'continuous' and cfg['ffn_execution'] == 'selected' and cfg['reuse_gate'] in GATES
        for path in arm['refs']['inputs']:
            if path not in registry:
                registry[path] = u.registry_id(path)
        report.verify_inputs(u, arm, upstream)
        rows, stats, sources[name] = evaluate_arm(u, engine, arm, out, device)
        levels.extend(rows)
        diagnostics.extend(stats)
    nr.write_csv(out / 'per_model.csv', levels)
    nr.write_csv(out / 'normal_match.csv', diagnostics)
    nr.verify_upstream(u, upstream, {})
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    device=str(device), precision='bfloat16', deterministic=True, tf32=False,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], training_updates=0,
                    policies=POLICIES, policy_definition=POLICY_DEFINITION, checkpoint='mix',
                    diagnostics='Bucket masks score the original target positions. All positions in each bucket '
                                'enter the means, including the empty first row. The real-slot winner is '
                                'the original real-slot argmax at positions with positive real mass.')
    summary = dict(settings=settings, sources=sources, code=code, upstream=upstream, registry=registry,
                   wall_seconds=perf_counter() - started)
    u.save(out / 'summary.json', summary)
    u.seal(out, dict(kind='v5_e53_intervene', **summary))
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
