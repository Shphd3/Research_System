"""Compare context matching and half-strength recall on locked DCLM text."""
import argparse
from functools import partial
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import e32_sparse as sparse
import e40_recall as recall
import e43_eval as e43
import e44_eval as e44


trainer, data, nr = e43.trainer, e43.data, e43.nr
report, joint = e43.report, e43.joint
START, STOP, BATCH = 595810, 597858, e43.BATCH
POLICIES = ('f', 's', 'h', 'half', 'match', 'match_half')
CONTRASTS = (('h', 'f'), ('half', 'f'), ('match', 'f'), ('match_half', 'f'),
             ('match_half', 's'), ('match_half', 'half'), ('match_half', 'match'),
             ('half', 's'), ('match', 'h'), ('half', 'h'))


def half_read():
    return patch.object(sparse, 'recall_read', partial(recall.recall_read, alpha_scale=.5))


def load_groups(u, checked):
    groups = e43.load_groups(u, checked)
    result = []
    for version, arms in zip(e43.VERSIONS, groups, strict=True):
        head = arms[2]
        match = report.open_arm(u, f'e42v{version}h')
        report.verify_inputs(u, match, checked)
        joint.same_design(head, match)
        cfg = match['cfg']
        assert (cfg['mode'], cfg['reuse_gate'], cfg['ffn_execution']) == ('continuous', 'rec_match', 'selected')
        for key in ('lr', 'adapter_lr', 'row_source', 'row_scope', 'row_scale', 'mix_credit', 'mix_extra', 'seed'):
            assert cfg[key] == head['cfg'][key], (match['tag'], key)
        result.append((*arms, match))
    return result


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


def paired_rows(sums, counts):
    with patch.object(e43, 'POLICIES', POLICIES), patch.object(e43, 'CONTRASTS', CONTRASTS):
        yield from e43.paired_rows(sums, counts)


def snapshot(out, u):
    code = e44.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e46_eval.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run():
    import engine
    import universal as u

    started = perf_counter()
    out = u.ROOT / 'analysis' / 'e46factor'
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

    def measure(active, lm, policy, tag):
        tick = perf_counter()
        rows, sums, _ = trainer.evaluate(active, held, BATCH, masks)
        seconds = perf_counter() - tick
        assert sums.shape == counts.shape and np.isfinite(sums).all()
        report.close(sums.sum(axis=0), [row['nll_sum'] for row in rows])
        for row, bucket, n in zip(rows, data.BUCKETS, denominators, strict=True):
            assert row['bucket'] == bucket and row['n'] == n
            levels.append(dict(lm=lm, policy=policy, bucket=bucket, n=int(n), nll=row['nll']))
        timings.append(dict(lm=lm, policy=policy, tag=tag, wall_seconds=seconds))
        print(f"{lm} {policy} nll={rows[0]['nll']:.6f} seconds={seconds:.2f}", flush=True)
        return sums

    for arms in groups:
        lm = arms[0]['cfg']['lm']
        lms.append(lm)
        measured = {}
        for arm, policy in zip(arms, ('f', 's', 'h', 'match'), strict=True):
            tag = arm['tag']
            tick = perf_counter()
            active, binding = e43.e36_deploy.load_mix(u, engine, arm)
            load_seconds = perf_counter() - tick
            fingerprint = engine.fingerprint(active)
            measured[policy] = measure(active, lm, policy, tag)
            if policy == 'h':
                half = e44.half_model(active, arm['cfg'])
                measured['half'] = measure(half, lm, 'half', tag)
                del half
            elif policy == 'match':
                with half_read():
                    measured['match_half'] = measure(active, lm, 'match_half', tag)
            assert engine.fingerprint(active) == fingerprint
            del active
            manifest = arm['root'] / 'manifest.json'
            assert u.sha(manifest) == arm['manifest_sha256']
            sources[tag] = dict(manifest=str(manifest), manifest_sha256=arm['manifest_sha256'],
                                config=arm['cfg'], references=arm['refs'], stream=arm['stream'],
                                model_fingerprint=fingerprint, load_wall_seconds=load_seconds, **binding)
        panels.append(np.stack([measured[policy] for policy in POLICIES]))
    sums = np.stack(panels)
    np.savez_compressed(out / 'sums.npz', sums=sums, counts=counts, line=np.arange(START, STOP),
                        index=held_index, lms=lms, policies=POLICIES, buckets=data.BUCKETS)
    nr.write_csv(out / 'per_model.csv', levels)
    nr.write_csv(out / 'paired.csv', list(paired_rows(sums, counts)))
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=[sys.executable, *sys.argv], batch=BATCH, precision='bfloat16', tf32=False,
                    deterministic=True, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    python=sys.version, torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), device=str(device), lms=lms, policies=POLICIES,
                    axes=['lm', 'policy', 'document', 'bucket'], effect='mix', training_updates=0,
                    policy_definition=dict(f='Native standard checkpoint.', s='Native query_seen checkpoint.',
                                           h='Native rec_head checkpoint.', half='Native rec_half on h weights.',
                                           match='Native rec_match checkpoint.',
                                           match_half='Rec_match with FP32 alpha halved before the read mix.'),
                    contrasts=CONTRASTS, draws=joint.DRAWS, seed=joint.SEED, interval=.95)
    u.save(out / 'summary.json', dict(settings=settings, held=identity, sources=sources, upstream=checked,
                                     code=code, timings=timings, wall_seconds=perf_counter() - started))
    return out


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    return run()


if __name__ == '__main__':
    main()
