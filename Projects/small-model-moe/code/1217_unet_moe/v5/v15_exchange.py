"""Localize review-time changes with frozen V15 checkpoint exchanges."""
import argparse
import importlib
from itertools import islice
import json
from math import comb
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import v06_cost as cost


trainer, report, nr, nt = cost.trainer, cost.report, cost.nr, cost.nt
V15 = trainer.v10.V15
MIX, END, BATCH, LENGTH, DOCUMENTS = 128, 192, 16, 256, 2048
ARMS = {'vps7': 'past', 'vds7': 'relative'}
GROUPS = {'gain': ('delta',), 'gate': ('gate.weight', 'gate.bias'), 'context': ('B',), 'content': ('D',)}
WEIGHTS = tuple(key for keys in GROUPS.values() for key in keys)
FULL = (1 << len(GROUPS)) - 1
ABLATIONS = ('no_D', 'wrong_word', 'lag2')
CORNERS = {'mix': 0, 'final': FULL}
CONDITIONS = tuple(f'swap_{mask:04b}' for mask in range(FULL + 1)) + tuple(
    f'{stage}_{ablation}' for stage in CORNERS for ablation in ABLATIONS)
POSITION_ATOL = 1e-5


class ContentControl(V15):
    """Change content compatibility while retaining the original gate and relation."""

    def __init__(self, base, width, cfg, seed, control):
        super().__init__(base, width, compatibility=cfg['compatibility'], query_power=cfg['query_power'],
                         seed=seed, p0=cfg['p0'])
        self.control = control

    @torch.no_grad()
    def _token_energy(self, ctx):
        if self.control != 'wrong_word':
            return super()._token_energy(ctx)
        model = self.model
        wrong = (ctx.tokens + model.vocab // 2) % model.vocab
        query = F.normalize(model.final_norm(ctx.skip), dim=-1)
        readout = F.normalize(model.lm_head.weight[wrong], dim=-1)
        return model.dim ** .5 * (query @ readout.transpose(-1, -2))

    def _compatibility_relation(self, ctx, relation):
        if self.control != 'lag2':
            return super()._compatibility_relation(ctx, relation)
        energy = self._token_energy(ctx)
        past = energy.diagonal(offset=2, dim1=-2, dim2=-1).unsqueeze(-2)
        current = energy[..., 2:]
        signal = past if self.compatibility == 'past' else current - past
        return torch.cat((torch.zeros_like(relation[..., :2]), relation[..., 2:] * signal), dim=-1)


class FrozenReader(nn.Module):
    def __init__(self, arm, view, calibration):
        super().__init__()
        self.arm, self.view, self.calibration = arm, view, calibration

    def forward(self, tokens):
        return trainer.predict(self.arm, tokens, self.view, *self.calibration)


def exchange_weights(mix, final, mask):
    assert mix.keys() == final.keys() == set(WEIGHTS)
    return {key: endpoint[key] for bit, keys in enumerate(GROUPS.values())
            for endpoint in (final if mask & (1 << bit) else mix,) for key in keys}


def call_reader(reader, weights, tokens):
    overrides = {f'arm.{name}': value for name, value in weights.items()}
    return torch.func.functional_call(reader, overrides, (tokens,))


def shapley(coalitions):
    """Attribute FINAL minus MIX for each document and bucket in FP64."""
    values = np.asarray(coalitions, dtype=np.float64)
    assert len(values) == FULL + 1
    n = len(GROUPS)
    contributions = np.zeros((n, *values.shape[1:]), dtype=np.float64)
    for bit in range(n):
        flag = 1 << bit
        for mask in range(FULL + 1):
            if not mask & flag:
                weight = 1 / (n * comb(n - 1, mask.bit_count()))
                contributions[bit] += weight * (values[mask | flag] - values[mask])
    np.testing.assert_allclose(contributions.sum(0), values[FULL] - values[0], atol=1e-10, rtol=1e-12)
    return contributions


def contrasts(sums, attribution, arms):
    for i, arm in enumerate(arms):
        values = sums[:, i]
        yield (arm, 'final_minus_mix'), values[:, FULL] - values[:, 0]
        for bit, group in enumerate(GROUPS):
            flag = 1 << bit
            yield (arm, f'shapley_{group}'), attribution[:, i, bit]
            yield (arm, f'add_at_mix_{group}'), values[:, flag] - values[:, 0]
            yield (arm, f'rollback_at_final_{group}'), values[:, FULL ^ flag] - values[:, FULL]
        for stage, mask in CORNERS.items():
            for ablation in ABLATIONS:
                key = f'{stage}_{ablation}'
                yield (arm, key), values[:, CONDITIONS.index(key)] - values[:, mask]


def paired_rows(sums, attribution, arms, counts, *, draws=4096):
    pending = iter(contrasts(sums, attribution, arms))
    while batch := list(islice(pending, report.CONTRAST_BATCH)):
        labels, blocks = zip(*batch, strict=True)
        stats = nr.bootstrap(np.stack(blocks, axis=2), counts, seed=nr.SEED, draws=draws)
        keys = (dict(arm=arm, contrast=contrast, bucket=bucket)
                for arm, contrast in labels for bucket in nr.BUCKETS)
        yield from (dict(**key, **stat) for key, stat in zip(keys, stats, strict=True))


def archived_checkpoint(u, engine, source, arm_cfg, reader, optimizer, filename, step, totals, clocks, finish):
    relative = f"{arm_cfg['label']}/{filename}"
    path = report.member(source['root'], source['manifest'], relative)
    digest = source['manifest']['files'][relative]
    assert u.sha(path) == digest == finish['checkpoints'][filename]
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert (saved['config'], saved['arm'], saved['references']) == (source['cfg'], arm_cfg, source['refs'])
    progress = saved['progress']
    expected = dict.fromkeys(arm_cfg['lr'], step)
    assert progress['step'] == step and progress['group_steps'] == expected
    np.testing.assert_array_equal([progress[key] for key in nr.EXPOSURES], totals[step])
    report.close(progress['optimizer_seconds'], clocks[step, 0])
    if step == END:
        assert progress == finish['progress']
    assert saved['weights'].keys() == set(WEIGHTS)
    trainer.restore_checkpoint(reader, optimizer, saved)
    trainer.group_clocks(optimizer, expected)
    trainer.assert_checkpoint_equal(engine.snapshot(trainer.checkpoint_state(reader, optimizer)), saved)
    weights = {key: value.detach().clone() for key, value in nt.trainables(reader).items()}
    return weights, dict(sha256=digest, progress=progress, fingerprint=engine.fingerprint(reader))


@torch.no_grad()
def measure(reader, weights, held, masks, engine):
    before = engine.fingerprint(reader.arm)
    torch.cuda.reset_peak_memory_stats(held.device)
    start = perf_counter()
    loss = trainer.evaluate(lambda tokens: call_reader(reader, weights, tokens), held, BATCH)['top1']
    torch.cuda.synchronize(held.device)
    diagnostics = dict(seconds=perf_counter() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated(held.device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(held.device))
    assert loss.shape == masks['all'].shape and loss.dtype == np.float32 and np.isfinite(loss).all()
    assert engine.fingerprint(reader.arm) == before
    return loss, nr.document_sums(loss, masks), diagnostics


def audit_corner(loss, sums, expected, archived, counts):
    np.testing.assert_allclose(loss, expected, atol=POSITION_ATOL, rtol=0)
    error = np.abs(sums - archived)
    assert (error <= POSITION_ATOL * counts + 1e-10).all()
    return dict(position_max_abs=float(np.max(np.abs(loss - expected))), document_sum_max_abs=float(error.max()))


def study_arm(u, engine, source, arm_cfg, base, calibration, held, totals, emit):
    cfg, masks, counts = (source[key] for key in ('cfg', 'masks', 'counts'))
    label, view = arm_cfg['label'], arm_cfg['view']
    basis, statistics, encoders = calibration
    assert arm_cfg.keys() == trainer.V15_FIELDS and arm_cfg['compatibility'] == ARMS[label]

    def member(name):
        return report.member(source['root'], source['manifest'], f'{label}/{name}')

    _, clocks, writing = report.trace_metrics(member('trace.csv'), cfg, arm_cfg, totals)
    report.budget_row(source['root'], source['manifest'], u, cfg, arm_cfg, totals, clocks, writing,
                      dict(run=source['tag'], lm=cfg['lm']))
    finish = u.read(member('finish.json'))
    arm, optimizer = trainer.build_arm(base, arm_cfg, statistics, cfg['seed'])
    weights, checkpoints = {}, {}
    for stage, step in (('mix', MIX), ('final', END)):
        weights[stage], checkpoints[stage] = archived_checkpoint(
            u, engine, source, arm_cfg, arm, optimizer, f'{stage}.pt', step, totals, clocks, finish)
    del optimizer
    cost.verify_budget(arm, LENGTH, view, encoders, u.read(member('budget.json')))
    reader = FrozenReader(arm, view, calibration).eval().requires_grad_(False)
    assert engine.fingerprint(arm) == checkpoints['final']['fingerprint']

    archived = report.read_documents(member('document_sums.npz'), cfg['eval_steps'], counts, masks, 1)['top1']
    archived = archived[[cfg['eval_steps'].index(step) for step in (MIX, END)]]
    with np.load(member('top1_positions.npz'), allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw['steps'], (MIX, END))
        positions = raw['top1']
    assert positions.shape == (2, DOCUMENTS, LENGTH) and positions.dtype == np.float32
    report.close(nr.document_sums(positions, masks), archived)

    result, diagnostics, verification = [], {}, {}

    def record(name, model, state, corner=None):
        position_loss, sums, timing = measure(model, state, held, masks, engine)
        result.append(sums)
        diagnostics[name] = timing
        if corner is not None:
            verification[name] = audit_corner(position_loss, sums, positions[corner], archived[corner], counts)
        emit('condition_complete', run=source['tag'], arm=label, condition=name, **timing)

    for mask in range(FULL + 1):
        state = exchange_weights(weights['mix'], weights['final'], mask)
        record(CONDITIONS[mask], reader, state, 0 if mask == 0 else 1 if mask == FULL else None)
    for stage, state in weights.items():
        for control in ABLATIONS:
            name = f'{stage}_{control}'
            if control == 'no_D':
                record(name, reader, dict(state, D=torch.zeros_like(state['D'])))
            else:
                width = statistics[view][0].numel()
                alternate = ContentControl(base, width, arm_cfg, cfg['seed'], control)
                control_reader = FrozenReader(alternate, view, calibration).eval().requires_grad_(False)
                record(name, control_reader, state)
                del control_reader, alternate
    assert engine.fingerprint(arm) == checkpoints['final']['fingerprint']
    return np.stack(result), dict(checkpoints=checkpoints, corners=verification, conditions=diagnostics)


def summary_rows(identity, values, arms, counts, n_models):
    for arm, panel in zip(arms, values, strict=True):
        totals = panel.sum(axis=1)
        for i, condition in enumerate(CONDITIONS):
            for b, bucket in enumerate(nr.BUCKETS):
                n = int(counts[:, b].sum())
                total = float(totals[i, b])
                yield dict(**identity, arm=arm, condition=condition, bucket=bucket, n=n, n_models=n_models,
                           nll_sum=total, nll=total / n if n else None,
                           delta_vs_mix=float((total - totals[0, b]) / n) if n else None)


def copy_sources(u, out):
    modules = ('v06_cost', 'v06', 'v07', 'v08', 'v09', 'v10', 'v06_signals', 'ffn_credit', 'ffn_residual',
               'v06_train', 'v06_report', 'nat_train', 'nat_data', 'nat_report', 'nat_gain', 'universal',
               'util', 'sae_collect', 'sae_step', 'per_layer', 'pyramid', 'phase_layout', 'joint_query',
               'engine', 'probe_capture', 'pair_response', 'text_verify', 'topk_sae', 'telemetry')
    paths = [Path(__file__).resolve(), *(Path(importlib.import_module(name).__file__).resolve() for name in modules),
             u.REPO / 'tools/check_assets.py']
    src = out / 'src'
    src.mkdir()
    hashes = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
    return hashes


def run(name, tags, arms):
    import engine
    import probe_capture
    import sae_collect
    import universal as u

    assert name.isidentifier() and len(tags) == len(set(tags)) == 4
    assert all(tag.isidentifier() and tag not in (name, 'pooled') for tag in tags)
    assert len(arms) == len(set(arms)) > 0 and set(arms) <= ARMS.keys()
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    preflight = {sae_collect.corpus_path(u.read(u.ROOT / 'analysis' / tag / 'config.json')) for tag in tags}
    assert preflight == {'inputs/dclm_extra'}
    corpus, = preflight
    flags = [arg for asset in (corpus, *nt.ASSETS[1:]) for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    hashes = copy_sources(u, out)
    upstream = {}
    runs = [report.open_run(u, tag, upstream) for tag in tags]
    reference = runs[0]
    fingerprints = {reference['fingerprint']: reference['provenance']}
    for source in runs[1:]:
        report.check_pairing(reference, source, 'analyze', fingerprints)
        fingerprints[source['fingerprint']] = source['provenance']
    cfg, masks, counts = (reference[key] for key in ('cfg', 'masks', 'counts'))
    assert sae_collect.corpus_path(cfg) == corpus
    assert (cfg['mix'], cfg['mix'] + cfg['review'], cfg['batch'], cfg['test_rows']) == (MIX, END, BATCH, DOCUMENTS)
    assert nt.data.SPAN == LENGTH and masks['all'].shape == (DOCUMENTS, LENGTH)
    assert MIX in cfg['eval_steps']
    totals = report.audit_stream(u, cfg, reference['refs'], reference['stream'], masks)
    corpus_root = u.ROOT / corpus
    train, index, groups = (np.load(corpus_root / f'{field}.npy', mmap_mode='r', allow_pickle=False)
                            for field in ('train', 'train_index', 'groups'))
    lo, hi = reference['stream']['test']['span']
    held_rows, held_index = train[lo:hi], index[lo:hi]
    assert held_rows.shape == (DOCUMENTS, LENGTH + 1) and held_rows.dtype == np.uint16
    np.testing.assert_array_equal(held_index, masks['index'])
    np.testing.assert_array_equal(masks['line'], np.arange(lo, hi))
    assert u.digest(held_rows, held_index) == reference['stream']['test']['sha256']

    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = nt.ids(held_rows, device)
    arm_cfgs = {arm['label']: arm for arm in cfg['arms']}
    views = {arm_cfgs[arm]['view'] for arm in arms}
    pieces = {part for view in views for part in view.split('+')}
    values, rows, diagnostics = [], [], {}
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        def emit(event, **fields):
            line = json.dumps(dict(event=event, **fields), allow_nan=False)
            progress.write(line + '\n')
            print(line, flush=True)

        for source in runs:
            tag, model_cfg = source['tag'], source['cfg']
            asset_dir = out / 'assets' / tag
            asset_dir.mkdir(parents=True)
            dclm, sae_dir, spec, inputs = sae_collect.assets(u, model_cfg, asset_dir)
            assert dclm == corpus_root and spec == source['model'] and inputs == source['refs']['inputs']
            base = probe_capture.load_model(spec).eval().requires_grad_(False)
            assert engine.fingerprint(base) == source['fingerprint'] and groups.shape == (base.vocab,)
            calibration = report.member(source['root'], source['manifest'], 'features.npz')
            basis, statistics = cost.load_calibration(calibration, views, device)
            encoders = nt.load_encoders(sae_dir, spec, model_cfg, device, u) if pieces & trainer.DICTIONARY_VIEWS else {}
            panel, diagnostics[tag] = [], {}
            for label in arms:
                sums, diagnostics[tag][label] = study_arm(u, engine, source, arm_cfgs[label], base,
                                                          (basis, statistics, encoders), held, totals, emit)
                panel.append(sums)
            assert engine.fingerprint(base) == source['fingerprint']
            del base, encoders, basis, statistics
            values.append(np.stack(panel))
            rows.extend(summary_rows(dict(model=tag, lm=model_cfg['lm']), values[-1], arms, counts, 1))
        sums = np.stack(values)
        attribution = np.moveaxis(shapley(np.moveaxis(sums[:, :, :FULL + 1], 2, 0)), 0, 2)
        nr.write_csv(out / 'model_summary.csv', rows)
        nr.write_csv(out / 'pooled.csv', list(summary_rows(dict(model='pooled', lm='pooled'), sums.mean(0), arms, counts, len(tags))))
        nr.write_csv(out / 'paired.csv', list(paired_rows(sums, attribution, arms, counts)))
        emit('bootstrap_complete', seed=nr.SEED, draws=4096)
    np.savez_compressed(out / 'document_sums.npz', sums=sums, shapley=attribution, counts=counts,
                        model=tags, lm=[source['cfg']['lm'] for source in runs], arms=arms, conditions=CONDITIONS,
                        groups=tuple(GROUPS), buckets=nr.BUCKETS, line=masks['line'], index=masks['index'])
    u.save(out / 'diagnostics.json', diagnostics)
    settings = dict(command=[sys.executable, *sys.argv], corpus=corpus, stream=reference['stream'], arms=arms,
                    stages=dict(mix=MIX, final=END), groups=GROUPS, conditions=CONDITIONS,
                    coalition_order='Integer mask with gain, gate, context, content from least to most significant bit. A set bit uses FINAL weights.',
                    scoring='Original FP32 trainer.evaluate Top1 with archived calibration, followed by FP64 document sums over the original held masks.',
                    ablations='Zero D, offset the visible vocabulary lookup by half the vocabulary, or use E[j-2,j] and zero the first two evidence columns of the D term. Preserve B, query power and the context relation.',
                    contrasts='FINAL minus MIX, additions minus MIX, rollbacks minus FINAL, and content controls minus their intact stage. Shapley values decompose the full change for each document and bucket.',
                    scope='Local functional comparisons at frozen checkpoints. No optimizer update or counterfactual training.',
                    axes=['model', 'arm', 'condition', 'document', 'bucket'], shapley_axes=['model', 'arm', 'group', 'document', 'bucket'],
                    bootstrap=dict(seed=nr.SEED, draws=4096, batch=nr.DRAW_BATCH, unit='paired document, fixed models'),
                    position_atol=POSITION_ATOL, batch=BATCH, torch=str(torch.__version__), numpy=np.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device), deterministic=True, tf32=False,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'settings.json', settings)
    for source in runs:
        provenance = source['provenance']
        assert u.sha(Path(provenance['path'])) == provenance['sha256']
        u.check_files(source['root'], source['manifest']['files'])
        assert u.sha(Path(provenance['path'])) == provenance['sha256']
    nr.verify_upstream(u, upstream, {})
    assert u.sha(receipt) == receipt_sha
    for filename, digest in hashes.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_v15_exchange', runs={source['tag']: source['provenance'] for source in runs},
                     upstream=upstream, sources=hashes, access_sha256=receipt_sha, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--arms', nargs='+', choices=tuple(ARMS), required=True)
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.arms)


if __name__ == '__main__':
    main()
