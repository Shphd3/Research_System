"""Compare demand scaling policies on a sealed need_post mix checkpoint."""
import argparse
from itertools import islice
import math
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from e1_model import _disable_autocast, prior_gate_features
import e19_joint as joint
import e32_sparse as sparse
import e36_deploy as deploy
from e53_match import recalled_values
import e53_intervene as intervene
import e66_delivery as delivery
from e67_demand import demand_features


report, trainer, nr = deploy.report, deploy.trainer, deploy.nr
CALIBRATION_ROWS = 1024
POLICIES = ('p', 'p_replay', 'soft_detach', 'full', 'half', 'mean', 'fit', 'roll', 'sharp', 'flip')


def policy_scale(policy, logit, p, constants, layer):
    if policy in ('mean', 'fit'):
        return p.new_full(p.shape, constants[policy][layer])
    if policy in ('full', 'half'):
        return p.new_full(p.shape, 1. if policy == 'full' else .5)
    if policy == 'roll':
        return p.roll(1, dims=0)
    if policy == 'sharp':
        return (4. * logit).sigmoid()
    if policy == 'flip':
        return (-logit).sigmoid()
    assert policy == 'p_replay'
    return p


def patch_read(model, policy, constants, observe=None):
    original = sparse.demand_read
    layers = {gate: layer for layer, gate in enumerate(model.adapters)}

    def read_policy(attention, values, normalized, gate, rule, match, *, training):
        assert not training and rule == 'need_post'
        probabilities, mass, cue = match
        layer = layers[gate]
        with _disable_autocast(attention.device):
            read = attention.float()
            recalled = recalled_values(attention, values, probabilities, successor=True)
            features = prior_gate_features(normalized)
            weight = gate.weight.float()
            head_logit = F.linear(features, weight[:, :-1].contiguous(), gate.bias.float())
            head_logit = head_logit + (cue.unsqueeze(-1) * math.sqrt(normalized.shape[-1])) * weight[:, -1]
            gain = (.5 * head_logit.tanh()).transpose(1, 2).unsqueeze(-1)
            delta = gain * (recalled - mass[:, None, :, None] * read)
            inputs = demand_features(normalized, read, recalled, probabilities, mass, cue)
            logit = F.linear(inputs, gate.demand.weight.float(), gate.demand.bias.float()).squeeze(-1)
            p = logit.sigmoid()
            scale = policy_scale(policy, logit, p, constants, layer)
            output = (read + scale[:, None, :, None] * delta).to(attention.dtype)
        if policy == 'p_replay':
            expected = original(attention, values, normalized, gate, rule, match, training=training)
            assert torch.equal(output, expected), layer
        if observe is not None:
            energy = delta.double().square().sum(dim=(1, 3))
            observe(layer, p, energy)
        return output

    return patch.object(sparse, 'demand_read', read_policy)


def collect(model):
    batches = [[] for _ in model.adapters]

    def observe(layer, p, energy):
        batches[layer].append(torch.stack((p.double(), energy)).cpu().numpy())

    return batches, observe


def calibration_inputs(train, groups, cfg):
    batch = cfg['batch']
    assert cfg['mix'] * batch >= CALIBRATION_ROWS, 'need 1024 mix rows for calibration'
    updates = trainer.data.updates(train, groups, cfg)
    visible = np.concatenate([x for _, x, _, _, _ in islice(updates, CALIBRATION_ROWS // batch)])
    assert visible.shape == (CALIBRATION_ROWS, trainer.data.SPAN)
    return visible


def fit_constants(batches):
    mean, fit, energy_sums = [], [], []
    for samples in batches:
        p, energy = np.concatenate(samples, axis=1)
        denominator = float(energy.sum())
        assert denominator > 0., 'fit is undefined for a layer with zero correction energy'
        mean.append(float(p.mean()))
        fit.append(float((p * energy).sum() / denominator))
        energy_sums.append(denominator)
    return dict(mean=mean, fit=fit, energy_sums=energy_sums)


def calibrate(model, visible, batch):
    samples, observe = collect(model)
    with trainer.evaluating(model), patch_read(model, 'p_replay', None, observe):
        for x in visible.split(batch):
            trainer.predict(model, x)
    assert all(sum(part.shape[1] for part in layer) == len(visible) for layer in samples)
    return fit_constants(samples)


def demand_rows(samples, masks, counts):
    for layer, batches in enumerate(samples):
        p, energy = np.concatenate(batches, axis=1)
        for bucket, n in zip(nr.BUCKETS, counts.sum(axis=0), strict=True):
            mask = masks[bucket]
            selected, weights = p[mask], energy[mask]
            assert len(selected) == n
            denominator = float(weights.sum())
            yield dict(layer=layer, bucket=bucket, n=int(n), p_mean=float(selected.mean()) if n else None,
                       p_std=float(selected.std()) if n else None, energy_sum=denominator,
                       nonzero_energy_n=int(np.count_nonzero(weights)),
                       energy_weighted_p=float((selected * weights).sum() / denominator) if denominator else None)


def paired_rows(measured, counts):
    with patch.object(joint, 'BUCKETS', nr.BUCKETS), patch.object(joint, 'EFFECTS', ('mix_endpoint',)):
        for policy in POLICIES[1:]:
            actual = measured['p'][:, None, :]
            baseline = measured[policy][:, None, :]
            for row in joint.paired_statistics(actual, baseline, counts):
                yield dict(run='p', reference=policy, **row)


def verify_shared_state(post, reference):
    state, expected = post.state_dict(), reference.state_dict()
    demand = {f'adapters.{i}.demand.{key}' for i in range(len(post.adapters)) for key in ('weight', 'bias')}
    assert state.keys() == expected.keys() | demand and demand.isdisjoint(expected)
    for name, original in expected.items():
        value = state[name]
        assert (value.dtype, value.shape) == (original.dtype, original.shape), name
        assert torch.equal(value.flatten().contiguous().view(torch.uint8),
                           original.flatten().contiguous().view(torch.uint8)), name


def evaluate_policies(post, reference, held, batch, masks, constants):
    measured = {}
    original = sparse.demand_read
    _, measured['p'], _ = trainer.evaluate(post, held, batch, masks)
    _, reference_sums, _ = trainer.evaluate(reference, held, batch, masks)
    samples, observe = collect(post)
    for policy in POLICIES[1:]:
        if policy == 'soft_detach':
            measured[policy] = reference_sums
            continue
        with patch_read(post, policy, constants, observe if policy == 'p_replay' else None):
            _, measured[policy], _ = trainer.evaluate(post, held, batch, masks)
    assert sparse.demand_read is original
    np.testing.assert_array_equal(measured['p_replay'], measured['p'], err_msg='p replay')
    np.testing.assert_array_equal(measured['half'], reference_sums, err_msg='half vs soft_detach')
    return measured, samples


def run(tag, post_tag, reference_tag):
    import engine
    import universal as u

    names = (tag, post_tag, reference_tag)
    assert len(set(names)) == 3 and all(name.isidentifier() for name in names)
    post, reference = [report.open_arm(u, name) for name in names[1:]]
    cfg = post['cfg']
    assert (cfg['mode'], cfg['ffn_execution'], cfg['reuse_gate'], cfg['batch']) == (
        'continuous', 'selected', 'need_post', 16)
    assert dict(cfg, reuse_gate='soft_detach') == reference['cfg']
    joint.same_design(post, reference)
    upstream = {}
    assert report.verify_inputs(u, post, upstream) == report.verify_inputs(u, reference, upstream)
    assert delivery.training_coordinates(post) == delivery.training_coordinates(reference)
    stream, train, groups, shared_line, shared_index, shared_counts = report.shared_data(u, post)
    words, index, line, masks, counts = intervene.original_documents(u, post)
    for actual, expected in ((line, shared_line), (index, shared_index), (counts, shared_counts)):
        np.testing.assert_array_equal(actual, expected)
    visible = calibration_inputs(train, groups, cfg)
    assert trainer.data.SPAN == 256 and words.shape[1] == 257

    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    code = delivery.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e67_control.py'), Path(joint.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    post_model, post_binding = deploy.load_mix(u, engine, post)
    reference_model, reference_binding = deploy.load_mix(u, engine, reference)
    verify_shared_state(post_model, reference_model)
    arms = ((post, post_model, post_binding, 'p'), (reference, reference_model, reference_binding, 'soft_detach'))
    fingerprints = [engine.fingerprint(model) for _, model, _, _ in arms]
    batch = cfg['batch']
    constants = calibrate(post_model, trainer.ids(visible, device), batch)
    held = trainer.ids(words, device)
    measured, samples = evaluate_policies(post_model, reference_model, held, batch, masks, constants)
    sources, starts = {}, []
    for (arm, model, binding, policy), fingerprint in zip(arms, fingerprints, strict=True):
        assert engine.fingerprint(model) == fingerprint and not model.training
        error = intervene.verify_normal(arm, measured[policy], counts, line, index)
        with np.load(arm['root'] / 'document_sums.npz', allow_pickle=False) as archive:
            starts.append(archive['sums'][0])
        path = arm['root'] / 'manifest.json'
        manifest = u.read(path)
        files = {key: manifest['files'][key] for key in ('mix.pt', 'trace.csv', 'document_sums.npz', 'stream.json')}
        u.check_files(arm['root'], files)
        assert u.sha(path) == arm['manifest_sha256']
        sources[arm['tag']] = dict(manifest=str(path), manifest_sha256=arm['manifest_sha256'], files=files,
                                   config=arm['cfg'], references=arm['refs'], mix_fingerprint=fingerprint,
                                   archived_max_abs_error=error, **binding)
    np.testing.assert_array_equal(*starts, err_msg='step zero document sums')

    sums = np.stack([measured[policy] for policy in POLICIES])
    assert np.isfinite(sums).all() and (sums >= 0.).all() and not sums[:, counts == 0].any()
    np.savez_compressed(out / 'document_sums.npz', policies=POLICIES, buckets=nr.BUCKETS,
                        sums=sums, counts=counts, line=line, index=index, paired_delta=sums[:1] - sums)
    levels = [dict(policy=policy, bucket=bucket, n=int(n), nll_sum=float(total),
                   nll=float(total / n) if n else None)
              for policy, totals in zip(POLICIES, sums.sum(axis=1), strict=True)
              for bucket, total, n in zip(nr.BUCKETS, totals, counts.sum(axis=0), strict=True)]
    nr.write_csv(out / 'summary.csv', levels)
    nr.write_csv(out / 'paired.csv', list(paired_rows(measured, counts)))
    nr.write_csv(out / 'demand.csv', list(demand_rows(samples, masks, counts)))
    calibration = dict(**constants, rows=CALIBRATION_ROWS, positions_per_layer=int(visible.size),
                       stream_row_offsets=[0, CALIBRATION_ROWS], visible_sha256=u.digest(visible),
                       train_stream=stream['train'], stream_sha256=post['refs']['stream_sha256'])
    u.save(out / 'calibration.json', calibration)
    settings = dict(command=sys.orig_argv, runs=list(names[1:]), policies=POLICIES, batch=batch, span=256,
                    step=cfg['mix'], stream=stream, precision='bfloat16', deterministic=True, tf32=False,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], torch=str(torch.__version__),
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device), training_updates=0,
                    p_statistics='Population mean and standard deviation over all scored bucket positions. '
                                 'Energy is squared FP64 norm of the unscaled correction over heads and channels.',
                    roll='At each live layer roll p by +1 across rows within the current batch at fixed positions. '
                         'Subsequent layers see the intervened residual stream. Batch-only counterfactual. '
                         'Never deploy this policy.',
                    pairing='p minus policy. Pair whole documents with the original target counts. Roll couples rows '
                            'within evaluation batches, which the document resampling does not model.',
                    draws=joint.DRAWS, seed=joint.SEED, document_sums_axes=['policy', 'document', 'bucket'])
    u.save(out / 'settings.json', settings)
    nr.verify_upstream(u, upstream, {})
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_e67_control', settings=settings, calibration=calibration,
                     sources=sources, upstream=upstream, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('post')
    parser.add_argument('reference')
    args = parser.parse_args(argv)
    return run(args.tag, args.post, args.reference)


if __name__ == '__main__':
    main()
