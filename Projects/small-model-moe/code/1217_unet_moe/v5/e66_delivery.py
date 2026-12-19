"""Measure E66 dispatch changes and transplant routers into the native mix model."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from e1_model import _disable_autocast, primary_expert
import e32_sparse as sparse
import e36_deploy as deploy
import e53_intervene as intervene


report, trainer, nr = deploy.report, deploy.trainer, deploy.nr
ROUTE_FIELDS = ('positions', 'pair_changed', 'primary_changed', 'both_replaced', 'removed_weight_sum')


def router_weights(model):
    return tuple(layer.router.weight for layer in model.base.layers)


@contextmanager
def use_routers(model, replacements):
    pairs = tuple(zip(router_weights(model), replacements, strict=True))
    with torch.no_grad():
        originals = [parameter.detach().clone() for parameter, _ in pairs]
    try:
        with torch.no_grad():
            for parameter, replacement in pairs:
                parameter.copy_(replacement)
        yield
    finally:
        with torch.no_grad():
            for (parameter, _), original in zip(pairs, originals, strict=True):
                parameter.copy_(original)


def ordered_top2(x, weight):
    with _disable_autocast(x.device):
        scores = F.linear(x.float(), weight.float())
        top, primary = primary_expert(scores)
        return torch.cat((primary, sparse.partner_of(top, primary)), dim=-1)


def routing_totals(native, alternate, weights, masks):
    """Sum position counts and removed native coefficient mass over each bucket."""
    removed = ~native.unsqueeze(-1).eq(alternate.unsqueeze(-2)).any(-1)
    fields = torch.stack((torch.ones_like(removed[..., 0]), removed.any(-1),
                          native[..., 0].ne(alternate[..., 0]), removed.all(-1),
                          weights.masked_fill(~removed, 0.).sum(-1).double()))
    return (fields[:, None] * masks[None]).sum(dim=(-2, -1), dtype=torch.float64).T


def measure_fixed_inputs(model, held, batch, masks, candidates):
    """Count alternate decisions on the inputs of one factual baseline evaluation."""
    layers = {layer: i for i, layer in enumerate(model.base.layers)}
    mask_tensor = torch.as_tensor(np.stack([masks[key] for key in nr.BUCKETS]), device=held.device)
    totals = torch.zeros(len(candidates), len(layers), len(nr.BUCKETS), len(ROUTE_FIELDS),
                         dtype=torch.float64, device=held.device)
    predict, ffn = trainer.predict, sparse.sparse_ffn
    offset, visited = 0, []

    def observe(layer, x, gate, rule, **kwargs):
        assert gate is rule is None
        i = layers[layer]
        visited.append(i)
        result = ffn(layer, x, gate, rule, **kwargs)
        routes, weights = result[3:5]
        assert torch.equal(ordered_top2(x, layer.router.weight), routes), i
        selected = mask_tensor[:, offset:offset + len(x)]
        for j, routers in enumerate(candidates.values()):
            alternate = ordered_top2(x, routers[i])
            totals[j, i] += routing_totals(routes, alternate, weights, selected)
        return result

    def observed_predict(active, x):
        nonlocal offset
        visited.clear()
        with patch.object(sparse, 'sparse_ffn', observe):
            logits = predict(active, x)
        assert visited == list(range(len(layers)))
        offset += len(x)
        return logits

    with patch.object(trainer, 'predict', observed_predict):
        _, sums, _ = trainer.evaluate(model, held, batch, masks)
    assert offset == len(held)
    return sums, totals.cpu().numpy()


def routing_rows(reference, names, totals, counts):
    n = counts.sum(axis=0)
    for run, layers in zip(names, totals, strict=True):
        for layer, values in enumerate(layers):
            np.testing.assert_array_equal(values[:, 0], n)
            for bucket, (positions, pair, primary, both, mass) in zip(nr.BUCKETS, values, strict=True):
                yield dict(run=run, reference=reference, layer=layer, bucket=bucket, positions=int(positions),
                           pair_changed=int(pair), primary_changed=int(primary), both_replaced=int(both),
                           removed_weight_sum=float(mass), pair_change_rate=float(pair / positions) if positions else None,
                           primary_change_rate=float(primary / positions) if positions else None,
                           both_replaced_rate=float(both / positions) if positions else None,
                           removed_weight_per_position=float(mass / positions) if positions else None)


def loss_rows(reference, measured, counts):
    baseline = measured[reference]
    for run, sums in measured.items():
        totals = sums.sum(axis=0)
        deltas = (sums - baseline).sum(axis=0)
        for bucket, n, total, base, delta in zip(nr.BUCKETS, counts.sum(axis=0), totals,
                                                  baseline.sum(axis=0), deltas, strict=True):
            yield dict(run=run, reference=reference, bucket=bucket, n=int(n), nll_sum=float(total),
                       reference_nll_sum=float(base), delta_nll_sum=float(delta),
                       nll=float(total / n) if n else None, reference_nll=float(base / n) if n else None,
                       delta_nats=float(delta / n) if n else None)


def design(arms):
    native = arms[0]
    allowed = trainer.FIELDS | trainer.PROJECTION_SCALES | {'ffn_execution', 'ffn_velocity'}
    common = native['cfg']
    assert 'ffn_velocity' not in common
    for arm in arms:
        cfg = arm['cfg']
        assert (cfg['mode'], cfg['ffn_execution']) == ('standard', 'selected') and cfg.keys() <= allowed
        assert {key: value for key, value in cfg.items() if key != 'ffn_velocity'} == common
        assert arm['refs'] == native['refs'] and arm['stream'] == native['stream']
        assert {key: arm['budget'][key] for key in report.PARAMETERS} == {
            key: native['budget'][key] for key in report.PARAMETERS}
    assert {arm['cfg']['ffn_velocity'] for arm in arms[1:]} == set(trainer.e66_velocity.METHODS)
    return common


def training_coordinates(arm):
    rows = nr.csv_rows(arm['root'] / 'trace.csv')
    cfg = arm['cfg']
    assert len(rows) == cfg['mix'] + cfg['review']
    fields = ('step', 'phase', 'base_steps', *nr.EXPOSURES, *(f'{key}_total' for key in nr.EXPOSURES))
    for step, row in enumerate(rows, 1):
        assert int(row['step']) == step and int(row['base_steps']) == trainer.PARENT_STEPS + step
        assert row['phase'] == ('mix' if step <= cfg['mix'] else 'review')
    return [tuple(row[key] for key in fields) for row in rows]


def snapshot(out, u):
    code = trainer.snapshot_sources(out, u)
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e66_delivery.py'),
             *(Path(module.__file__).resolve() for module in (intervene, deploy, deploy.deploy, report)))
    for path in paths:
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run(tag, tags):
    import engine
    import universal as u

    assert tag.isidentifier() and len(tags) == 1 + len(trainer.e66_velocity.METHODS)
    assert len(set((tag, *tags))) == len(tags) + 1 and all(name.isidentifier() for name in tags)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(exist_ok=False)
    arms = [report.open_arm(u, name) for name in tags]
    cfg = design(arms)
    native = arms[0]
    upstream = {}
    arch = report.verify_inputs(u, native, upstream)
    assert arch['depth'] == 3 and arch['experts'] == trainer.e66_velocity.EXPERTS
    for arm in arms[1:]:
        assert report.verify_inputs(u, arm, upstream) == arch
    coordinates = training_coordinates(native)
    words, index, line, masks, counts = intervene.original_documents(u, native)
    code = snapshot(out, u)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = trainer.ids(words, device)
    batch = cfg['batch']
    sources, routers, factual = {}, {}, {}
    for arm in arms:
        name = arm['tag']
        if arm is not native:
            assert training_coordinates(arm) == coordinates, name
        path = arm['root'] / 'manifest.json'
        assert u.sha(path) == arm['manifest_sha256']
        files = u.read(path)['files']
        active, binding = deploy.load_mix(u, engine, arm)
        fingerprint = engine.fingerprint(active)
        _, sums, _ = trainer.evaluate(active, held, batch, masks)
        error = intervene.verify_normal(arm, sums, counts, line, index)
        with np.load(arm['root'] / 'document_sums.npz', allow_pickle=False) as archived:
            first = archived['sums'][0]
        if arm is native:
            model, native_fingerprint, start = active, fingerprint, first
        else:
            np.testing.assert_array_equal(first, start, err_msg=name)
        factual[name] = sums
        routers[name] = tuple(weight.detach().clone() for weight in router_weights(active))
        assert engine.fingerprint(active) == fingerprint
        sources[name] = dict(manifest=str(path), manifest_sha256=arm['manifest_sha256'], config=arm['cfg'],
                             references=arm['refs'], mix_fingerprint=fingerprint, **binding,
                             document_sums_sha256=files['document_sums.npz'], trace_sha256=files['trace.csv'],
                             router_weights_sha256=u.digest(*(w.cpu().numpy() for w in routers[name])),
                             normal_max_abs_document_nll_sum_error=error)
        del active

    reference = tags[0]
    with use_routers(model, routers[reference]):
        identity, totals = measure_fixed_inputs(model, held, batch, masks, routers)
    np.testing.assert_array_equal(identity, factual[reference], err_msg='native self-transplant')
    assert not totals[0, ..., 1:].any() and engine.fingerprint(model) == native_fingerprint
    measured = {reference: identity}
    for name in tags[1:]:
        with use_routers(model, routers[name]):
            _, measured[name], _ = trainer.evaluate(model, held, batch, masks)
        assert engine.fingerprint(model) == native_fingerprint, name
    nr.write_csv(out / 'routing.csv', list(routing_rows(reference, tags, totals, counts)))
    nr.write_csv(out / 'summary.csv', list(loss_rows(reference, measured, counts)))
    np.savez_compressed(out / 'document_sums.npz', runs=tags, buckets=nr.BUCKETS, counts=counts, line=line,
                        index=index, factual=np.stack([factual[name] for name in tags]),
                        transplanted=np.stack([measured[name] for name in tags]))

    for item in sources.values():
        assert u.sha(Path(item['manifest'])) == item['manifest_sha256']
    nr.verify_upstream(u, upstream, {})
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=sys.orig_argv, reference=reference, runs=tags, step=cfg['mix'], batch=batch,
                    training_updates=0, torch=str(torch.__version__), cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), precision='bfloat16', router_precision='float32',
                    deterministic=True, tf32=False, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    stream=native['stream'], position_masks_sha256={key: u.digest(mask) for key, mask in masks.items()},
                    routing='Compare physical routers on the same factual native norm2 inputs. Pairs are unordered. '
                            'Primary uses native dispatch order. Removed mass sums original coefficients of experts '
                            'absent from the alternate pair. Buckets label the target at each routing position.',
                    transplant='Run a normal full forward with all donor router weights installed together in the '
                               'native mix model. Report donor-router minus native NLL on identical targets.',
                    document_sums_axes=['run', 'document', 'bucket'])
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_e66_delivery', settings=settings, sources=sources, upstream=upstream, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('arms', nargs='+')
    args = parser.parse_args(argv)
    return run(args.tag, args.arms)


if __name__ == '__main__':
    main()
