"""Confirm native half-strength recall on a second locked DCLM slice."""
import argparse
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import e43_eval as e43


trainer, data, nr = e43.trainer, e43.data, e43.nr
report, joint = e43.report, e43.joint
START, STOP, BATCH = 592738, 594786, 16
FINAL_STEP = 1088
POLICIES = ('f', 's', 'h', 'half')
STAGES = ('mix', 'review')
EFFECTS = (*STAGES, 'review_increment')
CONTRASTS = (('h', 'f'), ('half', 'f'), ('half', 's'), ('half', 'h'))


def locked_documents(u, groups):
    base = groups[0][0]
    corpus = trainer.corpus_path(base['cfg'])
    binding = base['refs']['inputs'][corpus]
    train, index, vocab_groups = report.load_corpus(u, base)
    words, held_index = train[START:STOP], index[START:STOP]
    kept, independent = data.disjoint_documents(train[:START], index[:START], {'test': (words, held_index)})
    assert len(kept['test']) == STOP - START, independent['test']
    by_model = {}
    for arms in groups:
        arm = arms[0]
        cfg = dict(arm['cfg'], test_start=START, test_rows=STOP - START)
        assert trainer.corpus_path(cfg) == corpus and arm['refs']['inputs'][corpus] == binding
        trainer.validate_corpus(cfg)
        reserved_end = trainer.corpus_reserved_end(cfg)
        pools, spans, dedup = data.select_documents(train, index, cfg, reserved_end=reserved_end)
        assert spans['test'] == (START, STOP)
        assert dict(span=list(spans['train']), sha256=u.digest(*pools['train'])) == arm['stream']['train']
        assert reserved_end == arm['stream']['reserved_end']
        by_model[cfg['lm']] = dedup
    identity = dict(corpus=corpus, binding=binding, span=[START, STOP], sha256=u.digest(words, held_index),
                    deduplication=by_model, independence=dict(against=[0, START], audit=independent))
    return words, held_index, vocab_groups, identity


def load_final(u, active, arm):
    path = arm['root'] / 'final.pt'
    finish, cfg = arm['finish'], arm['cfg']
    digest = finish['checkpoints']['final.pt']
    assert u.sha(path) == digest
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['config'] == cfg and saved['references'] == arm['refs']
    progress = saved['progress']
    assert progress == finish['progress']
    assert saved['step'] == saved['data_cursor'] == progress['step'] == cfg['mix'] + cfg['review'] == FINAL_STEP
    assert saved['tokens'] == progress['answers'] and progress['base_steps'] == trainer.PARENT_STEPS + FINAL_STEP
    active.load_state_dict(saved['model'], strict=True)
    assert u.sha(path) == digest
    return digest


def half_model(active, cfg):
    half = trainer.build_model(active.base, dict(cfg, reuse_gate='rec_half')).eval()
    half.load_state_dict(active.state_dict(), strict=True)
    return half


@torch.no_grad()
def verify_half(active, half, x):
    with e43.deployment_policy('half'):
        expected = trainer.predict(active, x)
    trainer.verify_tree(trainer.predict(half, x), expected)


def paired_rows(sums, counts):
    means = sums.mean(axis=0)
    effects = np.stack((means[:, 0], means[:, 1], means[:, 1] - means[:, 0]), axis=2)
    with patch.object(joint, 'BUCKETS', data.BUCKETS), patch.object(joint, 'EFFECTS', EFFECTS):
        for policy, reference in CONTRASTS:
            actual, baseline = (effects[POLICIES.index(name)] for name in (policy, reference))
            for row in joint.paired_statistics(actual, baseline, counts, draws=joint.DRAWS, seed=joint.SEED):
                yield dict(run=policy, reference=reference, **row)


def snapshot(out, u):
    code = e43.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e44_eval.py'), Path(e43.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run():
    import engine
    import universal as u

    started = perf_counter()
    out = u.ROOT / 'analysis' / 'e44confirm'
    out.mkdir(parents=True, exist_ok=False)
    code = snapshot(out, u)
    checked = {}
    groups = e43.load_groups(u, checked)
    words, held_index, vocab_groups, identity = locked_documents(u, groups)
    masks = data.test_masks(words, vocab_groups, batch=BATCH)
    counts = np.stack([masks[bucket].sum(axis=1) for bucket in data.BUCKETS], axis=-1)
    denominators = counts.sum(axis=0)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = trainer.ids(words, device)
    first_x = held[:BATCH, :-1]
    levels, panels, lms, timings = [], [], [], []
    sources = {}
    for arms in groups:
        lm = arms[0]['cfg']['lm']
        lms.append(lm)
        measured = {policy: [] for policy in POLICIES}
        for arm, policy in zip(arms, POLICIES[:3], strict=True):
            active, binding = e43.e36_deploy.load_mix(u, engine, arm)
            fingerprints = {}
            for stage in STAGES:
                if stage == 'review':
                    final_sha = load_final(u, active, arm)
                fingerprints[stage] = engine.fingerprint(active)
                models = [(policy, active)]
                if policy == 'h':
                    half = half_model(active, arm['cfg'])
                    verify_half(active, half, first_x)
                    models.append(('half', half))
                for name, deployed in models:
                    tick = perf_counter()
                    rows, sums, _ = trainer.evaluate(deployed, held, BATCH, masks)
                    seconds = perf_counter() - tick
                    assert sums.shape == counts.shape and np.isfinite(sums).all()
                    report.close(sums.sum(axis=0), [row['nll_sum'] for row in rows])
                    for row, bucket, n in zip(rows, data.BUCKETS, denominators, strict=True):
                        assert row['bucket'] == bucket and row['n'] == n
                        levels.append(dict(lm=lm, policy=name, effect=stage, bucket=bucket, n=int(n), nll=row['nll']))
                    measured[name].append(sums)
                    timings.append(dict(lm=lm, policy=name, effect=stage, tag=arm['tag'], wall_seconds=seconds))
                    print(f"{lm} {name} {stage} nll={rows[0]['nll']:.6f} seconds={seconds:.2f}", flush=True)
                assert engine.fingerprint(active) == fingerprints[stage]
                if policy == 'h':
                    del half
                del models, deployed
            del active
            manifest = arm['root'] / 'manifest.json'
            assert u.sha(manifest) == arm['manifest_sha256']
            sources[arm['tag']] = dict(manifest=str(manifest), manifest_sha256=arm['manifest_sha256'],
                                       config=arm['cfg'], references=arm['refs'], stream=arm['stream'],
                                       model_fingerprints=fingerprints, final_sha256=final_sha, **binding)
        block = np.stack([measured[policy] for policy in POLICIES])
        panels.append(block)
        increments = (block[:, 1] - block[:, 0]).sum(axis=1)
        for policy, values in zip(POLICIES, increments, strict=True):
            for bucket, n, value in zip(data.BUCKETS, denominators, values, strict=True):
                levels.append(dict(lm=lm, policy=policy, effect='review_increment', bucket=bucket, n=int(n),
                                   nll=float(value / n) if n else None))
    sums = np.stack(panels)
    nr.write_csv(out / 'per_model.csv', levels)
    nr.write_csv(out / 'paired.csv', list(paired_rows(sums, counts)))
    np.savez_compressed(out / 'sums.npz', sums=sums, counts=counts, line=np.arange(START, STOP), index=held_index,
                        held_sha256=identity['sha256'], lms=lms, policies=POLICIES, stages=STAGES, buckets=data.BUCKETS)
    nr.verify_upstream(u, checked, {})
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=[sys.executable, *sys.argv], batch=BATCH, torch=str(torch.__version__), python=sys.version,
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    device=str(device), precision='bfloat16', tf32=False, deterministic=True,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], lms=lms, policies=POLICIES, stages=STAGES,
                    effects=EFFECTS, contrasts=CONTRASTS, draws=joint.DRAWS, seed=joint.SEED, training_updates=0,
                    policy_definition=dict(f='Native standard checkpoint.', s='Native query_seen checkpoint.',
                                           h='Native rec_head checkpoint.', half='Native rec_half on h weights.'),
                    review='Review is the final checkpoint. Review increment is final minus mix on the same texts.',
                    pairing='Average document sums over four fixed models before paired document resampling.',
                    first_batch_half_exact=True, axes=['lm', 'policy', 'stage', 'document', 'bucket'])
    u.save(out / 'summary.json', dict(settings=settings, held=identity, sources=sources, upstream=checked,
                                     code=code, timings=timings, wall_seconds=perf_counter() - started))
    return out


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    return run()


if __name__ == '__main__':
    main()
