"""Compare adaptive selection and frozen expert swaps at the E50 mix endpoint."""
import argparse
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import e19_joint as joint
import e27_replay as e27
import e32_sparse as sparse
import e36_deploy
import e43_eval as e43
from e1_model import _disable_autocast
from e50_feature import feature_scores, selected_feature_inputs


report, trainer, data, nr = e43.report, e43.trainer, e43.data, e43.nr
STEP, ROWS = 1024, 1024
ARMS = (('p', 'e50p', 'feat_pair', 'feat_fixed', 'p_native', 'p_swap'),
        ('w', 'e50w', 'feat_fixed', 'feat_pair', 'w_new', 'w_swap'))
POLICIES = ('p', 'w', 'p_native', 'w_new', 'p_swap', 'w_swap')
CONTRASTS = (('p', 'w'), ('p', 'p_native'), ('p', 'p_swap'), ('w_new', 'w'), ('w_swap', 'w'))


class Slots(NamedTuple):
    routes: torch.Tensor
    weights: torch.Tensor
    alternative: torch.Tensor


def align_slots(routes, alternative):
    """Keep shared experts in place and fill vacant slots in score order."""
    shared = routes.unsqueeze(-1).eq(alternative.unsqueeze(-2))
    keep = shared.any(-1)
    skip_first = shared.any(-2)[..., :1].long()
    vacancy = (~keep).long().cumsum(-1).sub(1).clamp_min(0)
    replacement = alternative.gather(-1, vacancy + skip_first)
    return torch.where(keep, routes, replacement)


def native_scores(layer, x):
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    router = layer.router.weight.to(dtype)
    return F.linear(x.to(dtype), router), router


def capture(model, x, alternate, predict):
    """Capture actual slots and alternative ranks on the same factual activations."""
    original = sparse.sparse_ffn
    layers = iter(model.base.layers)
    traced = []

    def record(layer, hidden, gate, rule, *, residual, read):
        assert layer is next(layers)
        result = original(layer, hidden, gate, rule, residual=residual, read=read)
        with _disable_autocast(hidden.device):
            native, router = native_scores(layer, hidden)
            ranking = native if alternate == 'feat_fixed' else feature_scores(
                native, router, residual, read, gate, alternate)[0]
            top, primary = sparse.primary_expert(ranking)
            alternative = torch.cat((primary, sparse.partner_of(top, primary)), dim=-1)
        traced.append(Slots(result[3], result[4], alternative))
        return result

    with patch.object(sparse, 'sparse_ffn', record):
        logits = predict(model, x)
    assert len(traced) == model.base.depth
    return logits, Slots(*(torch.stack(block) for block in zip(*traced, strict=True)))


def replay_logits(model, x, routes, weights, predict):
    """Recompute selected inputs from live activations with frozen slot assignments."""
    layers = iter(zip(model.base.layers, routes, weights, strict=True))
    calls = 0

    def frozen_ffn(layer, hidden, gate, rule, *, residual, read):
        nonlocal calls
        expected_layer, ids, mixture = next(layers)
        assert layer is expected_layer
        calls += 1
        with _disable_autocast(hidden.device):
            native, router = native_scores(layer, hidden)
            _, feature = feature_scores(native, router, residual, read, gate, rule)
            inputs = selected_feature_inputs(hidden, ids, feature)
        values, counts = sparse.dispatch(layer, inputs, ids, per_slot=True)
        with _disable_autocast(hidden.device):
            loads = native.new_tensor(counts) / (2 * hidden.shape[0] * hidden.shape[1])
            aux = float(layer.experts) * (loads * native.softmax(-1).mean((0, 1))).sum()
        output = (values * mixture.unsqueeze(-1).to(values.dtype)).sum(-2)
        return output, aux, loads, ids, mixture, (counts,)

    with patch.object(sparse, 'sparse_ffn', frozen_ffn):
        logits = predict(model, x)
    assert calls == len(routes) == model.base.depth
    return logits


def membership_stats(routes, swapped, weights):
    replaced = routes.ne(swapped)
    per_token = replaced.sum(-1)
    return (per_token.ne(0).sum((1, 2)), per_token.sum((1, 2)), per_token.eq(2).sum((1, 2)),
            weights.masked_fill(~replaced, 0.).sum((1, 2, 3), dtype=torch.float64))


def measure(model, held, batch, masks, archived, alternate):
    predict = trainer.predict
    saved = []

    def record(active, x):
        logits, slots = capture(active, x, alternate, predict)
        restored = replay_logits(active, x, slots.routes, slots.weights, predict)
        assert logits.dtype == restored.dtype
        assert torch.equal(logits.contiguous().view(torch.uint8), restored.contiguous().view(torch.uint8)), len(saved)
        saved.append(Slots(*(tensor.cpu() for tensor in slots)))
        return logits

    with patch.object(trainer, 'predict', record):
        _, factual, _ = trainer.evaluate(model, held, batch, masks)
    np.testing.assert_array_equal(factual, archived, err_msg='factual mix document sums')
    with patch.object(model, 'reuse_gate', alternate):
        _, live, _ = trainer.evaluate(model, held, batch, masks)
    batches = iter(zip(held.split(batch), saved, strict=True))
    stats = []

    def swap(active, x):
        words, slots = next(batches)
        assert torch.equal(x, words[:, :-1])
        ids = align_slots(slots.routes, slots.alternative)
        stats.append(membership_stats(slots.routes, ids, slots.weights))
        return replay_logits(active, x, ids.to(x.device), slots.weights.to(x.device), predict)

    with patch.object(trainer, 'predict', swap):
        _, frozen, _ = trainer.evaluate(model, held, batch, masks)
    assert len(stats) == len(saved)
    changes, replacements, doubles, mass = (torch.stack(field).sum(0).tolist()
                                            for field in zip(*stats, strict=True))
    routing = [dict(layer=i, n=held[:, :-1].numel(), changed_n=changed, replaced_slots=slots,
                    double_swap_n=double, replacement_weight_sum=weight)
               for i, (changed, slots, double, weight) in enumerate(zip(changes, replacements, doubles, mass, strict=True))]
    return (factual, live, frozen), routing


def paired_rows(sums, counts):
    with patch.object(joint, 'BUCKETS', data.BUCKETS), patch.object(joint, 'EFFECTS', ('mix',)):
        for policy, reference in CONTRASTS:
            actual, baseline = (sums[POLICIES.index(name), :, None, :] for name in (policy, reference))
            for row in joint.paired_statistics(actual, baseline, counts, draws=joint.DRAWS, seed=joint.SEED):
                yield dict(run=policy, reference=reference, **row)


def snapshot(out, u):
    code = e43.snapshot(out, u)
    script = Path(__file__).resolve()
    for name in ('e50_replay.py', 'test_e50_replay.py', 'e27_replay.py', 'e1_retention.py'):
        path = script.with_name(name)
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / name)
    return code


def run():
    import engine
    import universal as u

    started = perf_counter()
    out = u.ROOT / 'analysis' / 'e50replay'
    out.mkdir(parents=True, exist_ok=False)
    code = snapshot(out, u)
    arms = [report.open_arm(u, tag) for _, tag, *_ in ARMS]
    p, w = arms
    joint.same_design(p, w)
    assert dict(p['cfg'], reuse_gate='feat_fixed') == w['cfg']
    checked = {}
    for arm, (_, _, rule, *_) in zip(arms, ARMS, strict=True):
        cfg = arm['cfg']
        assert (cfg['mode'], cfg['reuse_gate'], cfg['ffn_execution']) == ('continuous', rule, 'selected')
        assert cfg['mix'] == STEP and cfg['test_rows'] == ROWS
        report.verify_inputs(u, arm, checked)
    cfg = p['cfg']
    batch = cfg['batch']
    train, corpus_index, groups = report.load_corpus(u, p)
    reserved_end = trainer.corpus_reserved_end(cfg)
    pools, spans, dedup = data.select_documents(train, corpus_index, cfg, reserved_end=reserved_end)
    stream = {name: dict(span=list(spans[name]), sha256=u.digest(*pair)) for name, pair in pools.items()}
    stream.update(deduplication=dedup, reserved_end=reserved_end)
    assert stream == p['stream']
    words, index = pools['test']
    line = np.arange(*spans['test'])
    masks = data.test_masks(words, groups, batch=batch)
    counts = np.stack([masks[name].sum(-1) for name in data.BUCKETS], axis=-1)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = trainer.ids(words, device)
    measured, sources, routing = {}, {}, {}
    for arm, (label, tag, _, alternate, live, frozen) in zip(arms, ARMS, strict=True):
        tick = perf_counter()
        manifest_path = arm['root'] / 'manifest.json'
        assert u.sha(manifest_path) == arm['manifest_sha256']
        manifest = u.read(manifest_path)
        files = {name: manifest['files'][name] for name in ('mix.pt', 'document_sums.npz', 'config.json', 'stream.json')}
        archived = e27.archived_mix(arm, line, index, counts)
        active, binding = e36_deploy.load_mix(u, engine, arm)
        fingerprint = engine.fingerprint(active)
        blocks, routing[frozen] = measure(active, held, batch, masks, archived, alternate)
        measured.update(zip((label, live, frozen), blocks, strict=True))
        assert engine.fingerprint(active) == fingerprint
        del active
        u.check_files(arm['root'], files)
        assert u.sha(manifest_path) == arm['manifest_sha256']
        sources[tag] = dict(manifest=str(manifest_path), manifest_sha256=arm['manifest_sha256'], files=files,
                            config=arm['cfg'], references=arm['refs'], model_fingerprint=fingerprint,
                            wall_seconds=perf_counter() - tick, **binding)
        print(tag, 'archived sums and identity replay verified', flush=True)
    sums = np.stack([measured[name] for name in POLICIES])
    assert np.isfinite(sums).all() and (sums >= 0.).all() and not sums[:, counts == 0].any()
    levels = [dict(lm=cfg['lm'], policy=policy, bucket=bucket, n=int(n), nll=float(total / n) if n else None)
              for policy, totals in zip(POLICIES, sums.sum(1), strict=True)
              for bucket, n, total in zip(data.BUCKETS, counts.sum(0), totals, strict=True)]
    nr.write_csv(out / 'per_model.csv', levels)
    nr.write_csv(out / 'paired.csv', list(paired_rows(sums, counts)))
    np.savez_compressed(out / 'sums.npz', sums=sums, counts=counts, line=line, index=index,
                        buckets=data.BUCKETS, policies=POLICIES)
    nr.verify_upstream(u, checked, {})
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=[sys.executable, *sys.argv], step=STEP, batch=batch, torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    precision='bfloat16', tf32=False, deterministic=True, training_updates=0,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], policies=POLICIES, contrasts=CONTRASTS,
                    seed=joint.SEED, draws=joint.DRAWS, identity_replay_bitwise=True,
                    live='Rank anew in every layer. Mix selected experts with softmax of corrected scores.',
                    frozen='Freeze alternative membership from factual activations and keep factual slot weights. '
                           'Keep shared IDs in their original slots. Recompute corrected inputs on the replay state.',
                    routing='N counts all input positions per layer. Changed counts positions with a membership swap. '
                            'Replacement weight sum counts the factual coefficient in each replaced slot.')
    u.save(out / 'summary.json', dict(settings=settings, stream=stream, sources=sources, upstream=checked,
                                     routing=routing, code=code, wall_seconds=perf_counter() - started))
    return out


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    return run()


if __name__ == '__main__':
    main()
