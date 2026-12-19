"""Separate E29 partner choice from mixture weights at one sealed mix checkpoint."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

import e1_model
import e1_retention as retention
import e19_joint
import e27_replay as e27


report, trainer, nr = e27.report, e27.trainer, e27.nr
DRAWS, SEED = e27.DRAWS, e27.SEED
ARMS = ('factual', 'off', 'weights_only', 'choice_only')


def routing_world(kind, native_scores, native_top, scores, top):
    return {
        'factual': (scores, top),
        'off': (native_scores, native_top),
        'weights_only': (scores, native_top),
        'choice_only': (native_scores, top),
    }[kind]


def changed_pair(native_top, top):
    return native_top.sort(dim=-1).values.ne(top.sort(dim=-1).values).any(dim=-1)


def replay_pass(model, held, batch, kind):
    assert model.reuse_gate == 'ffn_pair_read' and model.gate_signal is None
    depth = model.base.depth
    assert depth == 3
    original = e1_model.pair_routing
    losses, changes = [], []
    with trainer.evaluating(model):
        for words in held.split(batch):
            x, y = words[:, :-1], words[:, 1:]
            calls, current = 0, []

            def route(native_scores, features, values, gate, rule):
                nonlocal calls
                assert calls < depth and gate is model.adapters[calls] and rule == 'ffn_pair_read'
                assert native_scores.shape == (*x.shape, model.base.experts)
                calls += 1
                scores, top = original(native_scores, features, values, gate, rule)
                native_top = native_scores.topk(2, dim=-1, sorted=False).indices
                if kind == 'factual':
                    current.append(changed_pair(native_top, top))
                return routing_world(kind, native_scores, native_top, scores, top)

            with patch.object(e1_model, 'pair_routing', route):
                logits = trainer.predict(model, x)
            assert calls == depth
            losses.append(trainer.per_position_ce(logits.float(), y).cpu().numpy())
            if kind == 'factual':
                changes.append(torch.stack(current).cpu().numpy())
    return np.concatenate(losses), np.concatenate(changes, axis=1) if kind == 'factual' else None


def replay_sums(model, held, batch, masks, archived):
    losses, changed = replay_pass(model, held, batch, 'factual')
    factual = nr.document_sums(losses, masks)
    np.testing.assert_array_equal(factual, archived, err_msg='factual mix document sums')
    sums = [factual]
    for kind in ARMS[1:]:
        losses, _ = replay_pass(model, held, batch, kind)
        sums.append(nr.document_sums(losses, masks))
    assert masks['all'].all()
    changed_counts = np.stack([nr.document_sums(layer, masks) for layer in changed]).astype(np.int64)
    return np.stack(sums), changed_counts


def tables(identity, sums, counts, changed):
    buckets = nr.BUCKETS
    totals = counts.sum(axis=0)
    assert ((0 <= changed) & (changed <= counts)).all()
    for whole, left, right in (('all', 'common', 'tail'), ('tail', 'tail_first', 'tail_seen'),
                               ('tail_seen', 'tail_linked', 'tail_separate')):
        w, a, b = map(buckets.index, (whole, left, right))
        np.testing.assert_array_equal(counts[:, w], counts[:, a] + counts[:, b])
        np.testing.assert_array_equal(changed[..., w], changed[..., a] + changed[..., b])
    levels = [dict(**identity, arm=kind, bucket=bucket, n=int(n), nll_sum=float(total),
                   nll=float(total / n) if n else None)
              for kind, values in zip(ARMS, sums.sum(axis=1), strict=True)
              for bucket, n, total in zip(buckets, totals, values, strict=True)]
    differences = (sums[1:] - sums[:1]).transpose(1, 0, 2)[None]
    stats = nr.bootstrap(differences, counts, seed=SEED, draws=DRAWS)
    keys = ((kind, bucket) for kind in ARMS[1:] for bucket in buckets)
    paired = [dict(**identity, arm=kind, reference='factual', bucket=bucket, seed=SEED, **row)
              for (kind, bucket), row in zip(keys, stats, strict=True)]
    routes = [dict(**identity, layer=layer, bucket=bucket, n=int(n), changed_n=int(total),
                   changed_fraction=float(total / n) if n else None)
              for layer, values in enumerate(changed.sum(axis=1))
              for bucket, n, total in zip(buckets, totals, values, strict=True)]
    return dict(levels=levels, paired=paired, routes=routes)


def run(tag, out_tag):
    import engine
    import universal as u

    assert tag.isidentifier() and out_tag.isidentifier() and tag != out_tag
    out = u.ROOT / 'analysis' / out_tag
    out.mkdir(parents=True, exist_ok=False)
    access = out / 'access.json'
    corpus = report.requested_corpus(u, [tag])
    assets = (corpus, report.sae.ORIGINAL_CORPUS, trainer.N8E, f'analysis/{tag}')
    flags = [flag for asset in assets for flag in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(access.resolve())],
                   cwd=u.REPO, check=True)
    access_hash = u.sha(access)
    code = retention.snapshot_sources(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e29_replay.py'), script.with_name('test_e1_model.py'),
                 Path(e27.__file__).resolve(), Path(e19_joint.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)

    arm = report.open_arm(u, tag)
    cfg, refs = arm['cfg'], arm['refs']
    assert cfg['reuse_gate'] == 'ffn_pair_read'
    upstream = {}
    arch = report.verify_inputs(u, arm, upstream)
    stream, _, groups, line, index, counts = report.shared_data(u, arm)
    start, stop = stream['test']['span']
    dev_start, dev_stop = (trainer.E2E_RANGES['e2e_dev'] if corpus == trainer.E2E_CORPUS else report.sae.EXTRA_DEV)
    assert dev_start <= start < stop <= dev_stop, 'E29 replay requires development documents'
    words, raw_index, _ = report.load_corpus(u, arm)
    words = words[start:stop]
    np.testing.assert_array_equal(raw_index[start:stop], index)
    assert u.digest(words, index) == stream['test']['sha256'] and len(groups) == arch['vocab']
    batch = cfg['batch']
    masks = report.data.test_masks(words, groups, batch=batch)
    np.testing.assert_array_equal(np.stack([masks[bucket].sum(-1) for bucket in nr.BUCKETS], axis=-1), counts)
    path = arm['root'] / 'manifest.json'
    manifest = u.read(path)
    assert u.sha(path) == arm['manifest_sha256']
    files = {name: manifest['files'][name] for name in ('mix.pt', 'document_sums.npz', 'curves.csv')}
    expected = e27.archived_mix(arm, line, index, counts)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    initial = {}
    base, optimizer, fingerprint = trainer.load_base(
        u, engine, cfg, initial, refs['inputs'][report.sae.ORIGINAL_CORPUS]['manifest_sha256'])
    assert initial[trainer.N8E] == refs['inputs'][trainer.N8E] and fingerprint == refs['base_fingerprint']
    del optimizer
    model = trainer.build_model(base, cfg).eval().requires_grad_(False)
    step = cfg['mix']
    retention.load_checkpoint(arm, model, 'mix', step, e27.mix_progress(arm))
    mix_fingerprint = engine.fingerprint(model)
    sums, changed = replay_sums(model, trainer.ids(words, device), batch, masks, expected)
    assert engine.fingerprint(model) == mix_fingerprint
    assert np.isfinite(sums).all() and (sums >= 0.).all() and not sums[:, counts == 0].any()
    for name, rows in tables(dict(run=tag, lm=cfg['lm'], step=step), sums, counts, changed).items():
        nr.write_csv(out / f'{name}.csv', rows)
    np.savez_compressed(out / 'document_sums.npz', sums=sums, changed=changed, counts=counts, line=line, index=index,
                        arms=ARMS, buckets=nr.BUCKETS, layers=np.arange(model.base.depth), step=step)

    settings = dict(command=[sys.executable, *sys.argv], run=tag, config=cfg, step=step, arms=ARMS,
                    torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    autocast='bfloat16', tf32=False, deterministic=True,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], training_updates=0,
                    seed=SEED, draws=DRAWS, interval=.95,
                    factual='Corrected scores and corrected pair. Exact archived document NLL sums in all buckets.',
                    off='Native scores and native pair.', weights_only='Corrected scores and native pair.',
                    choice_only='Native scores and corrected pair.',
                    replay='Offline attribution across all three layers. Recompute both score and pair definitions from each world’s current activations.',
                    routing='Factual positions whose unordered Top-2 set differs from the native set on the same activation. Use the same bucket targets as for loss.',
                    pairing='Intervention minus factual. Resample paired whole documents and divide by the resampled target count. Intervals condition on this checkpoint.')
    u.save(out / 'settings.json', settings)
    nr.verify_upstream(u, upstream, {})
    u.check_files(arm['root'], files)
    assert u.sha(path) == arm['manifest_sha256'] and u.sha(access) == access_hash
    for filename, digest in code.items():
        source = Path(filename)
        assert u.sha(source) == u.sha(out / 'src' / source.name) == digest
    source = dict(path=str(path), manifest_sha256=arm['manifest_sha256'], files=files, references=refs,
                  mix_fingerprint=mix_fingerprint)
    u.seal(out, dict(kind='v5_e29_replay', settings=settings, sources={tag: source}, upstream=upstream,
                     code=code, stream=stream, access_sha256=access_hash))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('out')
    args = parser.parse_args(argv)
    return run(args.run, args.out)


if __name__ == '__main__':
    main()
