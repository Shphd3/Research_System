"""Evaluate six fixed deployment policies on the locked DCLM document slice."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import e1_report as report
import e19_joint as joint
import e32_deploy
import e32_sparse as sparse
import e36_deploy
import e40_recall as recall
from e1_model import _disable_autocast, prior_gate_features


trainer, data, nr = report.trainer, report.data, report.nr
START, STOP, BATCH = 590690, 592738, 16
VERSIONS = (2, 3, 4, 5)
POLICIES = ('f', 's', 'h', 'off', 'half', 'context')
CONTRASTS = tuple((policy, ref) for policy in POLICIES[2:] for ref in ('f', 's')) + (
    ('off', 'h'), ('half', 'h'), ('context', 'h'), ('context', 'half'))


def left_match(prefix, past, positions, valid):
    current = torch.arange(past, prefix.shape[1], device=prefix.device)
    prior_left = prefix.gather(-1, (positions - 2).clamp_min(0))
    current_left = prefix.gather(-1, (current - 1).clamp_min(0).expand_as(positions))
    return valid & positions.ge(2) & current.ge(2) & prior_left.eq(current_left)


def scaled_read(attention, values, normalized, gate, positions, valid, scale):
    with _disable_autocast(attention.device):
        index = positions[:, None, :, None].expand(-1, values.shape[1], -1, values.shape[-1])
        recalled = values.gather(-2, index).float()
        alpha = recall.recall_alpha(prior_gate_features(normalized), gate)
        alpha = (alpha * scale).masked_fill(~valid.unsqueeze(-1), 0.)
        alpha = alpha.transpose(1, 2).unsqueeze(-1)
        read = attention.float()
        return (read + alpha * (recalled - read)).to(attention.dtype)


@contextmanager
def deployment_policy(policy):
    if policy in ('f', 's', 'h'):
        yield
        return
    scale = {'off': 0., 'half': .5, 'context': .5}[policy]
    native_positions = sparse.recall_positions

    def record_positions(prefix, past, rule):
        nonlocal scale
        positions, valid = native_positions(prefix, past, rule)
        scale = .5 + .5 * left_match(prefix, past, positions, valid).float().unsqueeze(-1)
        return positions, valid

    def read(attention, values, normalized, gate, rule, positions, valid):
        assert rule == 'rec_head'
        return scaled_read(attention, values, normalized, gate, positions, valid, scale)

    with patch.object(sparse, 'recall_read', read):
        if policy == 'context':
            with patch.object(sparse, 'recall_positions', record_positions):
                yield
        else:
            yield


def load_groups(u, checked):
    groups = []
    for version in VERSIONS:
        tags = (f'e30v{version}f', f'e30v{version}s', f'e40v{version}h')
        arms = tuple(report.open_arm(u, tag) for tag in tags)
        base = arms[0]
        for arm in arms:
            report.verify_inputs(u, arm, checked)
            joint.same_design(base, arm)
            for key in ('seed', 'lr', 'row_source', 'row_scope', 'row_scale', 'mix_credit', 'mix_extra'):
                assert arm['cfg'][key] == base['cfg'][key], (arm['tag'], key)
        f, s, h = (arm['cfg'] for arm in arms)
        assert f['mode'] == 'standard' and 'reuse_gate' not in f and 'ffn_execution' not in f
        assert s['mode'] == 'continuous' and s['reuse_gate'] == 'query_seen' and 'ffn_execution' not in s
        assert h['mode'] == 'continuous' and h['reuse_gate'] == 'rec_head' and h['ffn_execution'] == 'selected'
        assert f['batch'] == BATCH and f['corpus'] == 'dclm_e2e'
        groups.append(arms)
    assert len({arms[0]['cfg']['lm'] for arms in groups}) == len(VERSIONS)
    assert len({arms[0]['refs']['base_fingerprint'] for arms in groups}) == len(VERSIONS)
    return groups


def locked_documents(u, groups):
    base = groups[0][0]
    corpus = trainer.corpus_path(base['cfg'])
    binding = base['refs']['inputs'][corpus]
    train, index, vocab_groups = report.load_corpus(u, base)
    words, held_index = train[START:STOP], index[START:STOP]
    assert words.shape == (STOP - START, data.SPAN + 1)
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


def paired_rows(sums, counts):
    means = sums.mean(axis=0)
    with patch.object(joint, 'BUCKETS', data.BUCKETS), patch.object(joint, 'EFFECTS', ('mix',)):
        for policy, ref in CONTRASTS:
            actual = means[POLICIES.index(policy), :, None, :]
            reference = means[POLICIES.index(ref), :, None, :]
            for row in joint.paired_statistics(actual, reference, counts, draws=joint.DRAWS, seed=joint.SEED):
                yield dict(run=policy, reference=ref, **row)


def snapshot(out, u):
    code = trainer.snapshot_sources(out, u)
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e43_eval.py'),
             *(Path(module.__file__).resolve() for module in (report, joint, e36_deploy, e32_deploy)))
    for path in paths:
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run():
    import engine
    import universal as u

    started = perf_counter()
    out = u.ROOT / 'analysis' / 'e43fresh'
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
    levels, measured, lms, sources, timings = [], [], [], {}, []
    for arms in groups:
        lm = arms[0]['cfg']['lm']
        lms.append(lm)
        block = []
        for arm, policies in zip(arms, (('f',), ('s',), POLICIES[2:]), strict=True):
            active, binding = e36_deploy.load_mix(u, engine, arm)
            fingerprint = engine.fingerprint(active)
            for policy in policies:
                tick = perf_counter()
                with deployment_policy(policy):
                    rows, sums, _ = trainer.evaluate(active, held, BATCH, masks)
                seconds = perf_counter() - tick
                assert sums.shape == counts.shape and np.isfinite(sums).all()
                report.close(sums.sum(axis=0), [row['nll_sum'] for row in rows])
                for row, bucket, count in zip(rows, data.BUCKETS, denominators, strict=True):
                    assert row['bucket'] == bucket and row['n'] == count
                    levels.append(dict(lm=lm, policy=policy, bucket=bucket, n=int(count), nll=row['nll']))
                block.append(sums)
                timings.append(dict(lm=lm, policy=policy, tag=arm['tag'], wall_seconds=seconds))
                print(f"{lm} {policy} nll={rows[0]['nll']:.6f} seconds={seconds:.2f}", flush=True)
            assert engine.fingerprint(active) == fingerprint
            del active
            manifest = arm['root'] / 'manifest.json'
            assert u.sha(manifest) == arm['manifest_sha256']
            u.check_files(arm['root'], {'mix.pt': binding['mix_sha256']})
            sources[arm['tag']] = dict(manifest=str(manifest), manifest_sha256=arm['manifest_sha256'],
                                       config=arm['cfg'], references=arm['refs'], stream=arm['stream'],
                                       policies=policies, model_fingerprint=fingerprint, **binding)
        measured.append(np.stack(block))
    sums = np.stack(measured)
    nr.write_csv(out / 'per_model.csv', levels)
    nr.write_csv(out / 'paired.csv', list(paired_rows(sums, counts)))
    np.savez_compressed(out / 'document_sums.npz', sums=sums, counts=counts, line=np.arange(START, STOP),
                        index=held_index, lms=lms, policies=POLICIES, buckets=data.BUCKETS)
    nr.verify_upstream(u, checked, {})
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=[sys.executable, *sys.argv], batch=BATCH, precision='bfloat16', tf32=False,
                    deterministic=True, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    python=sys.version, torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), device=str(device), lms=lms, policies=POLICIES,
                    axes=['lm', 'policy', 'document', 'bucket'], training_updates=0,
                    policy_definition=dict(f='Native standard checkpoint.', s='Native query_seen checkpoint.',
                                           h='Native rec_head checkpoint.', off='Use zero recall alpha on h.',
                                           half='Use half recall alpha on h.',
                                           context='Use full recall alpha on h when both left neighbors exist, '
                                                   't is at least two and their token IDs match. Use half otherwise.'),
                    pairing='Average per-document loss sums over the four fixed models. Bootstrap paired documents '
                            'with common draws across contrasts and divide by the resampled target counts.',
                    draws=joint.DRAWS, seed=joint.SEED, interval=.95)
    u.save(out / 'summary.json', dict(settings=settings, held=identity, sources=sources, upstream=checked,
                                     code=code, timings=timings, wall_seconds=perf_counter() - started))
    return out


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    return run()


if __name__ == '__main__':
    main()
