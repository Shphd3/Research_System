"""Separate dynamic recall allocation from gains retained after training."""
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

import e32_sparse as sparse
import e36_deploy
import e40_recall as recall
import e46_eval as e46
import e47_eval as e47
from e1_model import _disable_autocast, prior_gate_features


trainer, data, nr = e47.trainer, e47.data, e47.nr
report, joint = e47.report, e47.joint
START, STOP, BATCH = 600930, 601954, e47.BATCH
CAL_START, CAL_STOP = 391010, 391522
POLICIES = ('f', 'half', 'mean', 'off', 'bias_half', 'bias_off')
CONTRASTS = (('half', 'f'), ('half', 'bias_half'), ('half', 'mean'), ('half', 'off'),
             ('mean', 'f'), ('off', 'f'), ('off', 'bias_off'), ('bias_half', 'bias_off'), ('bias_off', 'f'))


def locked_documents(u, groups):
    with patch.object(e47, 'START', START), patch.object(e47, 'STOP', STOP):
        return e47.locked_documents(u, groups)


def calibration_documents(u, groups):
    base = groups[0][0]
    train, index, _ = report.load_corpus(u, base)
    for arms in groups:
        lo, hi = arms[0]['stream']['train']['span']
        mix_stop = lo + BATCH * arms[0]['cfg']['mix']
        assert lo <= CAL_START < CAL_STOP <= mix_stop <= hi, arms[0]['tag']
    words, documents = train[CAL_START:CAL_STOP], index[CAL_START:CAL_STOP]
    return words[:, :-1], dict(span=[CAL_START, CAL_STOP], sha256=u.digest(words, documents))


def calibrate(active, tokens):
    """Measure pre-scale alpha during ordinary evaluation on training inputs."""
    gates = tuple(active.adapters)
    layers = {gate: i for i, gate in enumerate(gates)}
    totals = torch.zeros((len(gates), gates[0].out_features), device=tokens.device, dtype=torch.float64)
    counts = torch.zeros(len(gates), device=tokens.device, dtype=torch.long)
    native_read = sparse.recall_read

    def observe(attention, values, normalized, gate, rule, positions, valid, **options):
        layer = layers[gate]
        with _disable_autocast(normalized.device):
            alpha = recall.recall_alpha(prior_gate_features(normalized), gate)
            totals[layer] += alpha.masked_fill(~valid.unsqueeze(-1), 0.).sum((0, 1), dtype=torch.float64)
            counts[layer] += valid.sum()
        return native_read(attention, values, normalized, gate, rule, positions, valid, **options)

    with trainer.evaluating(active), patch.object(sparse, 'recall_read', observe):
        for batch in tokens.split(BATCH):
            trainer.predict(active, batch)
    assert (counts > 0).all()
    means = (totals / counts.unsqueeze(-1)).float()
    return dict(zip(gates, means.unbind(0), strict=True)), dict(
        mean_alpha=means.tolist(), valid_positions_per_layer=counts.tolist())


def deployment_policy(policy, means):
    if policy == 'bias_half':
        return e46.half_read()
    if policy == 'mean':
        def mean_alpha(features, gate):
            return means[gate].expand(*features.shape[:-1], gate.out_features)

        return patch.object(recall, 'recall_alpha', mean_alpha)
    if policy in ('off', 'bias_off'):
        def zero_alpha(features, gate):
            return features.new_zeros((*features.shape[:-1], gate.out_features))

        return patch.object(recall, 'recall_alpha', zero_alpha)
    return nullcontext()


def snapshot(out, u):
    code = e47.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e49_eval.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run():
    import engine
    import universal as u

    started = perf_counter()
    out = u.ROOT / 'analysis' / 'e49phase'
    out.mkdir(parents=True, exist_ok=False)
    code = snapshot(out, u)
    checked = {}
    groups = e47.load_groups(u, checked)
    words, held_index, vocab_groups, identity = locked_documents(u, groups)
    cal_words, cal_identity = calibration_documents(u, groups)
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
    calibration = trainer.ids(cal_words, device)
    levels, panels, lms, timings = [], [], [], []
    sources, calibration_by_model = {}, {}
    for arms in groups:
        lm = arms[0]['cfg']['lm']
        lms.append(lm)
        block = []
        for arm, policies in zip(arms, (('f',), ('half', 'mean', 'off'), ('bias_half', 'bias_off')), strict=True):
            tag = arm['tag']
            tick = perf_counter()
            active, binding = e36_deploy.load_mix(u, engine, arm)
            load_seconds = perf_counter() - tick
            fingerprint = engine.fingerprint(active)
            means = None
            if policies[0] == 'half':
                tick = perf_counter()
                means, stats = calibrate(active, calibration)
                calibration_by_model[lm] = dict(tag=tag, wall_seconds=perf_counter() - tick, **stats)
            for policy in policies:
                tick = perf_counter()
                with deployment_policy(policy, means):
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
            del active, means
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
    with patch.object(e47, 'POLICIES', POLICIES), patch.object(e47, 'CONTRASTS', CONTRASTS):
        nr.write_csv(out / 'paired.csv', e47.paired_rows(sums, counts))
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=[sys.executable, *sys.argv], batch=BATCH, precision='bfloat16', tf32=False,
                    deterministic=True, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    python=sys.version, torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), device=str(device), lms=lms, policies=POLICIES,
                    axes=['lm', 'policy', 'document', 'bucket'], effect='mix', training_updates=0,
                    policy_definition=dict(f='Native standard checkpoint with selected FFN.',
                                           half='Native rec_half checkpoint.',
                                           mean='Rec_half with fixed per-layer, per-head calibrated alpha before native halving.',
                                           off='Rec_half weights with zero recall alpha.',
                                           bias_half='Rec_bias with FP32 alpha halved before the read mix.',
                                           bias_off='Rec_bias weights with zero recall alpha.'),
                    calibration='Equal weight per valid input position. Means precede the native eval multiplier.',
                    contrasts=CONTRASTS, draws=joint.DRAWS, seed=joint.SEED, interval=.95)
    u.save(out / 'summary.json', dict(settings=settings, held=identity, sources=sources, upstream=checked,
                                     calibration=dict(identity=cal_identity, by_model=calibration_by_model),
                                     code=code, timings=timings, wall_seconds=perf_counter() - started))
    return out


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    return run()


if __name__ == '__main__':
    main()
