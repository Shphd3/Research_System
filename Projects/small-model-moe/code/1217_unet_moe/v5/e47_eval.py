"""Compare dynamic and constant recall gates on locked DCLM text."""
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

import e36_deploy
import e43_eval as e43
import e46_eval as e46


trainer, data, nr = e43.trainer, e43.data, e43.nr
report, joint = e43.report, e43.joint
START, STOP, BATCH = 597858, 599906, e43.BATCH
POLICIES = ('f', 'half', 'bias', 'bias_half')
CONTRASTS = (('half', 'f'), ('half', 'bias_half'), ('half', 'bias'),
             ('bias_half', 'f'), ('bias', 'f'), ('bias_half', 'bias'))


def load_groups(u, checked):
    groups = []
    for version in e43.VERSIONS:
        tags = (f'e45v{version}f', f'e45v{version}h', f'e47v{version}b')
        arms = tuple(report.open_arm(u, tag) for tag in tags)
        base = arms[0]
        for arm in arms:
            report.verify_inputs(u, arm, checked)
            joint.same_design(base, arm)
            cfg = arm['cfg']
            assert cfg['corpus'] == 'dclm_e2e' and cfg['batch'] == BATCH
            assert cfg['ffn_execution'] == 'selected'
            for key in ('corpus', 'train_start', 'test_start', 'test_rows', 'lr', 'seed',
                        'row_source', 'row_scope', 'row_scale', 'mix_credit', 'mix_extra'):
                assert cfg[key] == base['cfg'][key], (arm['tag'], key)
        f, half, bias = (arm['cfg'] for arm in arms)
        assert f['mode'] == 'standard' and 'reuse_gate' not in f
        assert (half['mode'], half['reuse_gate']) == ('continuous', 'rec_half')
        assert (bias['mode'], bias['reuse_gate']) == ('continuous', 'rec_bias')
        assert bias['adapter_lr'] == half['adapter_lr']
        groups.append(arms)
    assert len({arms[0]['cfg']['lm'] for arms in groups}) == len(e43.VERSIONS)
    assert len({arms[0]['refs']['base_fingerprint'] for arms in groups}) == len(e43.VERSIONS)
    return groups


def locked_documents(u, groups):
    with patch.object(e46, 'START', START), patch.object(e46, 'STOP', STOP):
        return e46.locked_documents(u, groups)


def paired_rows(sums, counts):
    with patch.object(e46, 'POLICIES', POLICIES), patch.object(e46, 'CONTRASTS', CONTRASTS):
        return list(e46.paired_rows(sums, counts))


def snapshot(out, u):
    code = e46.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e47_eval.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run():
    import engine
    import universal as u

    started = perf_counter()
    out = u.ROOT / 'analysis' / 'e47static'
    out.mkdir(parents=True, exist_ok=False)
    code = snapshot(out, u)
    checked = {}
    groups = load_groups(u, checked)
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
    levels, panels, lms, timings = [], [], [], []
    sources = {}
    for arms in groups:
        lm = arms[0]['cfg']['lm']
        lms.append(lm)
        block = []
        for arm, policies in zip(arms, (('f',), ('half',), ('bias', 'bias_half')), strict=True):
            tag = arm['tag']
            tick = perf_counter()
            active, binding = e36_deploy.load_mix(u, engine, arm)
            load_seconds = perf_counter() - tick
            fingerprint = engine.fingerprint(active)
            for policy in policies:
                tick = perf_counter()
                with e46.half_read() if policy == 'bias_half' else nullcontext():
                    rows, sums, _ = trainer.evaluate(active, held, BATCH, masks)
                seconds = perf_counter() - tick
                assert sums.shape == counts.shape and np.isfinite(sums).all()
                report.close(sums.sum(axis=0), [row['nll_sum'] for row in rows])
                for row, bucket, n in zip(rows, data.BUCKETS, denominators, strict=True):
                    assert row['bucket'] == bucket and row['n'] == n
                    levels.append(dict(lm=lm, policy=policy, bucket=bucket, n=int(n), nll=row['nll']))
                block.append(sums)
                timings.append(dict(lm=lm, policy=policy, tag=tag, wall_seconds=seconds))
                print(f"{lm} {policy} nll={rows[0]['nll']:.6f} seconds={seconds:.2f}", flush=True)
            assert engine.fingerprint(active) == fingerprint
            del active
            manifest = arm['root'] / 'manifest.json'
            assert u.sha(manifest) == arm['manifest_sha256']
            sources[tag] = dict(manifest=str(manifest), manifest_sha256=arm['manifest_sha256'],
                                config=arm['cfg'], references=arm['refs'], stream=arm['stream'], policies=policies,
                                model_fingerprint=fingerprint, load_wall_seconds=load_seconds, **binding)
        panels.append(np.stack(block))
    sums = np.stack(panels)
    np.savez_compressed(out / 'sums.npz', sums=sums, counts=counts, line=np.arange(START, STOP),
                        index=held_index, lms=lms, policies=POLICIES, buckets=data.BUCKETS)
    nr.write_csv(out / 'per_model.csv', levels)
    nr.write_csv(out / 'paired.csv', paired_rows(sums, counts))
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=[sys.executable, *sys.argv], batch=BATCH, precision='bfloat16', tf32=False,
                    deterministic=True, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    python=sys.version, torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), device=str(device), lms=lms, policies=POLICIES,
                    axes=['lm', 'policy', 'document', 'bucket'], effect='mix', training_updates=0,
                    policy_definition=dict(f='Native standard checkpoint with selected FFN.',
                                           half='Native rec_half checkpoint.', bias='Native rec_bias checkpoint.',
                                           bias_half='Rec_bias with FP32 alpha halved before the read mix.'),
                    contrasts=CONTRASTS, draws=joint.DRAWS, seed=joint.SEED, interval=.95)
    u.save(out / 'summary.json', dict(settings=settings, held=identity, sources=sources, upstream=checked,
                                     code=code, timings=timings, wall_seconds=perf_counter() - started))
    return out


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    return run()


if __name__ == '__main__':
    main()
