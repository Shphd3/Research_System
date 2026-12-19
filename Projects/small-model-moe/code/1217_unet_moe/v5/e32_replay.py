"""Replay frozen expert slots at the sealed e32sr mix checkpoint."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import torch

import e1_report as report
import e1_retention as retention
import e27_replay as e27
import e32_sparse as sparse
from e19_joint import DRAWS, SEED


trainer, nr = report.trainer, report.nr
ARMS = ('factual', 'native_partner', 'native_weight', 'native_both')


class Slots(NamedTuple):
    routes: torch.Tensor
    weights: torch.Tensor
    native_routes: torch.Tensor
    native_weights: torch.Tensor

    def for_arm(self, arm):
        return {
            'factual': (self.routes, self.weights),
            'native_partner': (self.native_routes, self.weights),
            'native_weight': (self.routes, self.native_weights),
            'native_both': (self.native_routes, self.native_weights),
        }[arm]


def capture(model, x):
    """Record primary-first slots from one unmodified sparse forward."""
    original = sparse.route_from_primary
    layers = []

    def record(native, native_top, primary, features, value, gate, rule):
        scores, top = original(native, native_top, primary, features, value, gate, rule)
        routes = torch.cat((primary, sparse.partner_of(top, primary)), dim=-1)
        native_routes = torch.cat((primary, sparse.partner_of(native_top, primary)), dim=-1)
        layers.append(Slots(routes, scores.gather(-1, routes).softmax(dim=-1),
                            native_routes, native.gather(-1, native_routes).softmax(dim=-1)))
        return scores, top

    with patch.object(sparse, 'route_from_primary', record):
        logits = sparse.forward(model, x)['logits']
    assert len(layers) == model.base.depth
    return logits, Slots(*(torch.stack(tensors) for tensors in zip(*layers, strict=True)))


def replay_logits(model, x, slots, arm):
    routes, weights = slots.for_arm(arm)
    layers = iter(zip(model.base.layers, routes, weights, strict=True))

    def frozen_ffn(layer, hidden, gate, rule):
        expected_layer, ids, mixture = next(layers)
        assert layer is expected_layer
        first, first_counts = sparse.dispatch(layer, hidden, ids[..., :1])
        second, second_counts = sparse.dispatch(layer, hidden, ids[..., 1:])
        values = torch.cat((first, second), dim=-2)
        output = (values * mixture.to(values.dtype).unsqueeze(-1)).sum(dim=-2)
        counts = [a + b for a, b in zip(first_counts, second_counts, strict=True)]
        loads = mixture.new_tensor(counts) / (2 * hidden.shape[0] * hidden.shape[1])
        # The offline logits use frozen weights. No live router balance is defined.
        aux = mixture.new_full((), float('nan'))
        return output, aux, loads, ids, mixture, (first_counts, second_counts)

    with patch.object(sparse, 'sparse_ffn', frozen_ffn):
        return sparse.forward(model, x)['logits']


def replay_sums(model, held, batch, masks, archived):
    batches = held.split(batch)
    factual, recorded = [], []
    with trainer.evaluating(model):
        for words in batches:
            x, y = words[:, :-1], words[:, 1:]
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                logits, slots = capture(model, x)
                replayed = replay_logits(model, x, slots, 'factual')
            torch.testing.assert_close(replayed, logits, atol=0., rtol=0.)
            factual.append(trainer.per_position_ce(logits.float(), y).cpu().numpy())
            recorded.append(Slots(*(tensor.cpu() for tensor in slots)))

        baseline = nr.document_sums(np.concatenate(factual), masks)
        np.testing.assert_array_equal(baseline, archived, err_msg='factual mix document sums')
        losses = {arm: [] for arm in ARMS[1:]}
        for words, saved in zip(batches, recorded, strict=True):
            x, y = words[:, :-1], words[:, 1:]
            slots = Slots(*(tensor.to(x.device) for tensor in saved))
            for arm in ARMS[1:]:
                with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                    logits = replay_logits(model, x, slots, arm)
                losses[arm].append(trainer.per_position_ce(logits.float(), y).cpu().numpy())

    sums = np.stack((baseline, *(nr.document_sums(np.concatenate(losses[arm]), masks) for arm in ARMS[1:])))
    slots = Slots(*(torch.cat(tensors, dim=1) for tensors in zip(*recorded, strict=True)))
    switched = slots.routes[..., 1].ne(slots.native_routes[..., 1]).numpy()
    changed = np.stack([nr.document_sums(layer, masks) for layer in switched]).astype(np.int64)
    return sums, changed, slots


def tables(identity, sums, counts, changed):
    totals = counts.sum(0)
    levels = [dict(**identity, arm=arm, bucket=bucket, n=int(n), nll_sum=float(total),
                   nll=float(total / n) if n else None)
              for arm, values in zip(ARMS, sums.sum(axis=1), strict=True)
              for bucket, n, total in zip(nr.BUCKETS, totals, values, strict=True)]
    differences = (sums[1:] - sums[0]).transpose(1, 0, 2)[None]
    stats = nr.bootstrap(differences, counts, seed=SEED, draws=DRAWS)
    keys = ((arm, bucket) for arm in ARMS[1:] for bucket in nr.BUCKETS)
    paired = [dict(**identity, arm=arm, reference='factual', bucket=bucket, seed=SEED, **row)
              for (arm, bucket), row in zip(keys, stats, strict=True)]
    assert ((0 <= changed) & (changed <= counts)).all()
    routes = [dict(**identity, layer=layer, bucket=bucket, n=int(n), changed_n=int(count),
                   changed_fraction=float(count / n) if n else None)
              for layer, values in enumerate(changed.sum(1))
              for bucket, n, count in zip(nr.BUCKETS, totals, values, strict=True)]
    return dict(levels=levels, paired=paired, routes=routes)


def run(tag, out_tag):
    import engine
    import universal as u

    assert tag == 'e32sr' and out_tag.isidentifier() and out_tag != tag
    out = u.ROOT / 'analysis' / out_tag
    out.mkdir(parents=True, exist_ok=False)
    access = out / 'access.json'
    corpus = report.requested_corpus(u, [tag])
    assets = (corpus, report.sae.ORIGINAL_CORPUS, trainer.N8E, f'analysis/{tag}')
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(access.resolve())],
                   cwd=u.REPO, check=True)
    access_hash = u.sha(access)
    code = trainer.snapshot_sources(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e32_replay.py'), Path(e27.__file__).resolve(),
                 Path(retention.__file__).resolve(), Path(report.__file__).resolve(), script.with_name('e19_joint.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)

    arm = report.open_arm(u, tag)
    cfg, refs = arm['cfg'], arm['refs']
    assert trainer.corpus_path(cfg) == corpus
    assert (cfg['mode'], cfg['reuse_gate'], cfg['ffn_execution']) == ('continuous', 'ffn_relative_read', 'selected')
    upstream = {}
    report.verify_inputs(u, arm, upstream)
    stream, _, groups, line, index, counts = report.shared_data(u, arm)
    start, stop = stream['test']['span']
    words, raw_index, _ = report.load_corpus(u, arm)
    words = words[start:stop]
    np.testing.assert_array_equal(raw_index[start:stop], index)
    assert u.digest(words, index) == stream['test']['sha256']
    batch, step = cfg['batch'], cfg['mix']
    masks = report.data.test_masks(words, groups, batch=batch)
    np.testing.assert_array_equal(np.stack([masks[name].sum(-1) for name in nr.BUCKETS], axis=-1), counts)
    path = arm['root'] / 'manifest.json'
    manifest = u.read(path)
    assert u.sha(path) == arm['manifest_sha256']
    files = {name: manifest['files'][name] for name in ('mix.pt', 'document_sums.npz', 'curves.csv', 'stream.json')}
    archived = e27.archived_mix(arm, line, index, counts)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    initial = {}
    base, optimizer, start_fingerprint = trainer.load_base(
        u, engine, cfg, initial, refs['inputs'][report.sae.ORIGINAL_CORPUS]['manifest_sha256'])
    assert initial[trainer.N8E] == refs['inputs'][trainer.N8E] and start_fingerprint == refs['base_fingerprint']
    del optimizer
    model = trainer.build_model(base, cfg).eval().requires_grad_(False)
    retention.load_checkpoint(arm, model, 'mix', step, e27.mix_progress(arm))
    fingerprint = engine.fingerprint(model)
    sums, changed, slots = replay_sums(model, trainer.ids(words, device), batch, masks, archived)
    assert engine.fingerprint(model) == fingerprint
    assert np.isfinite(sums).all() and (sums >= 0.).all() and not sums[:, counts == 0].any()
    for filename, rows in tables(dict(run=tag, lm=cfg['lm'], step=step), sums, counts, changed).items():
        nr.write_csv(out / f'{filename}.csv', rows)
    np.savez_compressed(out / 'document_sums.npz', sums=sums, changed=changed, counts=counts, line=line, index=index,
                        arms=ARMS, buckets=nr.BUCKETS, layers=np.arange(model.base.depth), step=step)
    np.savez_compressed(out / 'slots.npz', line=line, index=index,
                        **{name: tensor.numpy() for name, tensor in zip(Slots._fields, slots, strict=True)})

    settings = dict(command=[sys.executable, *sys.argv], run=tag, config=cfg, step=step, arms=ARMS,
                    torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    autocast='bfloat16', tf32=False, deterministic=True,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], training_updates=0,
                    seed=SEED, draws=DRAWS, interval=.95,
                    slots=dict(axes=['layer', 'document', 'position', 'slot'], order=['primary', 'partner']),
                    factual='Require exact replay logits and exact sealed mix document loss sums.',
                    native_partner='Use native expert IDs with the factual primary and partner weights by slot.',
                    native_weight='Use factual expert IDs with native primary and partner weights by slot.',
                    native_both='Use native expert IDs and native weights by slot.',
                    routing='All slots come from the original sparse activations. Every replay recomputes hidden states and dispatches each frozen slot once per layer. Route counts compare factual and native partner IDs on the same original activation.',
                    pairing='Intervention minus factual. Resample paired whole documents and divide by the resampled bucket target count.',
                    scope='Offline attribution at a fixed checkpoint. Measures the effect of frozen-slot interventions on held-out loss.')
    u.save(out / 'settings.json', settings)
    nr.verify_upstream(u, upstream, {})
    u.check_files(arm['root'], files)
    assert u.sha(path) == arm['manifest_sha256'] and u.sha(access) == access_hash
    for filename, digest in code.items():
        source = Path(filename)
        assert u.sha(source) == u.sha(out / 'src' / source.name) == digest
    source = dict(path=str(path), manifest_sha256=arm['manifest_sha256'], files=files, references=refs,
                  start_fingerprint=start_fingerprint, mix_fingerprint=fingerprint)
    u.seal(out, dict(kind='v5_e32_replay', settings=settings, sources={tag: source}, upstream=upstream,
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
