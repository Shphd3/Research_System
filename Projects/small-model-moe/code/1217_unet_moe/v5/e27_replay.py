"""Replay frozen query gates at sealed E1 mix checkpoints."""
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
import e1_report as report
import e1_retention as retention
from e19_joint import BUCKETS, DRAWS, SEED


trainer, nr = report.trainer, report.nr
ARMS = ('factual', 'off', 'rotate')


def replay_pass(model, held, batch, kind, *, factual=None):
    """Use one full forward per batch and intercept only query scaling."""
    assert kind in ARMS and (kind == 'factual') == (factual is None)
    assert model.reuse_gate == 'query' and model.gate_signal is None
    assert model.base.depth == 3
    original = e1_model.scale_reuse_heads
    batches = held.split(batch)
    if factual is not None:
        assert len(factual) == len(batches)
    losses, captured = [], []
    with trainer.evaluating(model):
        for i, words in enumerate(batches):
            x, y = words[:, :-1], words[:, 1:]
            docs, length = x.shape
            heads = model.base.heads
            assert docs > 1, 'rotation requires a different document in every batch'
            shifts = []
            calls = 0
            if factual is not None:
                assert len(factual[i]) == model.base.depth

            def scale(query, shift):
                nonlocal calls
                assert calls < model.base.depth, (kind, i, calls)
                assert query.shape == (docs, heads, length, model.base.head_dim)
                assert shift.shape == (docs, length, heads) and shift.dtype == torch.float32
                if kind == 'factual':
                    shifts.append(shift.detach().to(device='cpu', copy=True))
                else:
                    saved = factual[i][calls]
                    assert saved.device.type == 'cpu' and saved.shape == shift.shape and saved.dtype == shift.dtype
                    replacement = torch.zeros_like(saved) if kind == 'off' else saved.roll(1, dims=0)
                    shift = replacement.to(query.device)
                calls += 1
                return original(query, shift)

            with patch.object(e1_model, 'scale_reuse_heads', scale):
                logits = trainer.predict(model, x)
            assert calls == model.base.depth, (kind, i, calls)
            losses.append(trainer.per_position_ce(logits.float(), y).cpu().numpy())
            if kind == 'factual':
                captured.append(tuple(shifts))
    return np.concatenate(losses), tuple(captured)


def replay_sums(model, held, batch, masks, archived):
    losses, factual = replay_pass(model, held, batch, 'factual')
    native = nr.document_sums(losses, masks)
    np.testing.assert_array_equal(native, archived, err_msg='factual mix document sums')
    sums = [native]
    for kind in ARMS[1:]:
        losses, _ = replay_pass(model, held, batch, kind, factual=factual)
        sums.append(nr.document_sums(losses, masks))
    return np.stack(sums)


def level_rows(identity, sums, counts):
    for kind, totals in zip(ARMS, sums.sum(axis=1), strict=True):
        for bucket, n, numerator in zip(BUCKETS, counts.sum(axis=0), totals, strict=True):
            yield dict(**identity, arm=kind, bucket=bucket, n=int(n), nll_sum=float(numerator),
                       nll=float(numerator / n) if n else None)


def paired_rows(panel, counts):
    differences = (panel[:, 1:] - panel[:, :1]).transpose(0, 2, 1, 3)
    statistics = nr.bootstrap(differences, counts, seed=SEED, draws=DRAWS)
    keys = ((kind, bucket) for kind in ARMS[1:] for bucket in BUCKETS)
    for (kind, bucket), row in zip(keys, statistics, strict=True):
        yield dict(arm=kind, reference='factual', bucket=bucket, seed=SEED, **row)


def mix_progress(arm):
    cfg = arm['cfg']
    step = cfg['mix']
    row, = (row for row in nr.csv_rows(arm['root'] / 'curves.csv')
            if int(row['step']) == step and row['bucket'] == 'all')
    counts = {key: int(row[key]) for key in (*report.COUNTERS, 'base_steps')}
    return dict(step=step, **counts, **{key: float(row[key]) for key in report.TIMES})


def archived_mix(arm, line, index, counts):
    cfg = arm['cfg']
    with np.load(arm['root'] / 'document_sums.npz', allow_pickle=False) as raw:
        for name, expected in dict(line=line, index=index, counts=counts, buckets=nr.BUCKETS,
                                   steps=cfg['eval_steps']).items():
            np.testing.assert_array_equal(raw[name], expected, err_msg=name)
        sums = raw['sums']
    assert sums.shape == (len(cfg['eval_steps']), *counts.shape) and sums.dtype == np.float64
    return sums[cfg['eval_steps'].index(cfg['mix'])].copy()


def run(out_tag, tags):
    import engine
    import universal as u

    assert out_tag.isidentifier() and len(tags) >= 2 and len(tags) == len(set(tags))
    assert all(tag.isidentifier() and tag != out_tag for tag in tags)
    out = u.ROOT / 'analysis' / out_tag
    out.mkdir(parents=True, exist_ok=False)
    corpus = report.requested_corpus(u, tags)
    assets = (corpus, report.sae.ORIGINAL_CORPUS, trainer.N8E, *(f'analysis/{tag}' for tag in tags))
    flags = [flag for asset in assets for flag in ('--asset', u.registry_id(asset))]
    access = out / 'access.json'
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(access.resolve())],
                   cwd=u.REPO, check=True)
    access_hash = u.sha(access)
    arms = [report.open_arm(u, tag) for tag in tags]
    assert len({arm['cfg']['lm'] for arm in arms}) == len(arms)
    assert len({arm['refs']['base_fingerprint'] for arm in arms}) == len(arms)
    cfg = arms[0]['cfg']
    assert cfg['mode'] == 'continuous' and cfg['reuse_gate'] == 'query' and 'gate_signal' not in cfg
    column = {key: value for key, value in cfg.items() if key not in ('lm', 'seed')}
    upstream = {}
    for arm in arms:
        assert {key: value for key, value in arm['cfg'].items() if key not in ('lm', 'seed')} == column
        assert arm['refs']['inputs'][corpus] == arms[0]['refs']['inputs'][corpus]
        arm['arch'] = report.verify_inputs(u, arm, upstream)
        assert arm['arch'] == arms[0]['arch']

    stream, _, vocab_groups, line, index, counts = report.shared_data(u, arms[0])
    start, stop = stream['test']['span']
    words, _, _ = report.load_corpus(u, arms[0])
    words = words[start:stop]
    assert u.digest(words, index) == stream['test']['sha256']
    batch = cfg['batch']
    masks = report.data.test_masks(words, vocab_groups, batch=batch)
    np.testing.assert_array_equal(np.stack([masks[key].sum(-1) for key in nr.BUCKETS], axis=-1), counts)
    columns = [nr.BUCKETS.index(bucket) for bucket in BUCKETS]

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = trainer.ids(words, device)
    panel, levels, sources = [], [], {}
    for arm in arms:
        tag, cfg, refs = arm['tag'], arm['cfg'], arm['refs']
        identity, _, vocab, arm_line, arm_index, arm_counts = report.shared_data(u, arm)
        assert identity == stream
        for actual, expected in ((vocab, vocab_groups), (arm_line, line), (arm_index, index), (arm_counts, counts)):
            np.testing.assert_array_equal(actual, expected)
        path = arm['root'] / 'manifest.json'
        manifest = u.read(path)
        assert u.sha(path) == arm['manifest_sha256']
        bindings = {name: manifest['files'][name] for name in ('mix.pt', 'document_sums.npz', 'curves.csv')}
        start_binding = {}
        base, optimizer, fingerprint = trainer.load_base(
            u, engine, cfg, start_binding, refs['inputs'][report.sae.ORIGINAL_CORPUS]['manifest_sha256'])
        assert start_binding[trainer.N8E] == refs['inputs'][trainer.N8E] and fingerprint == refs['base_fingerprint']
        del optimizer
        model = trainer.build_model(base, cfg).eval().requires_grad_(False)
        progress = mix_progress(arm)
        retention.load_checkpoint(arm, model, 'mix', cfg['mix'], progress)
        checkpoint_fingerprint = engine.fingerprint(model)
        expected = archived_mix(arm, line, index, counts)
        sums = replay_sums(model, held, batch, masks, expected)
        assert engine.fingerprint(model) == checkpoint_fingerprint
        assert np.isfinite(sums).all() and (sums >= 0.).all() and not sums[:, counts == 0].any()
        u.check_files(arm['root'], bindings)
        assert u.sha(path) == arm['manifest_sha256']
        sources[tag] = dict(path=str(path), manifest_sha256=arm['manifest_sha256'], files=bindings,
                            config=cfg, references=refs, mix_fingerprint=checkpoint_fingerprint)
        levels.extend(level_rows(dict(run=tag, lm=cfg['lm'], step=cfg['mix']), sums[..., columns], counts[:, columns]))
        panel.append(sums)
        del model, base

    panel = np.stack(panel)
    nr.write_csv(out / 'levels.csv', levels)
    nr.write_csv(out / 'paired.csv', list(paired_rows(panel[..., columns], counts[:, columns])))
    np.savez_compressed(out / 'document_sums.npz', sums=panel, counts=counts, line=line, index=index,
                        runs=tags, arms=ARMS, buckets=nr.BUCKETS)
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e27_replay.py'), u.REPO / 'tools/check_assets.py',
             *(Path(module.__file__).resolve() for module in (e1_model, report, trainer, retention, nr, engine)))
    code = {}
    for path in paths:
        digest = u.sha(path)
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == digest
        code[path.name] = digest
    settings = dict(runs=tags, arms=ARMS, step=cfg['mix'], batch=batch, layers=3, buckets=BUCKETS,
                    torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    autocast='bfloat16', tf32=False, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    deterministic=True, training_updates=0, seed=SEED, draws=DRAWS, interval=.95,
                    factual='Require exact document NLL sums for every archived bucket at mix.',
                    intervention='Offline attribution. Off uses zero shift. Rotate uses the previous document in '
                                 'the same factual batch with wraparound, preserving layer, position and head. '
                                 'Each replay recomputes recipient activations with the intervened queries.',
                    pairing='Intervention minus factual. Equal weights for fixed starts. Whole held documents '
                            'are paired and resampled together across starts, with target-weighted bucket means.')
    u.save(out / 'settings.json', settings)
    nr.verify_upstream(u, upstream, {})
    for record in sources.values():
        assert u.sha(Path(record['path'])) == record['manifest_sha256']
    assert u.sha(access) == access_hash
    u.seal(out, dict(kind='v5_e27_replay', settings=settings, sources=sources, upstream=upstream, code=code,
                     stream=stream, access_sha256=access_hash))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('runs', nargs='+')
    args = parser.parse_args(argv)
    return run(args.out, args.runs)


if __name__ == '__main__':
    main()
