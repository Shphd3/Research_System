"""Measure cross-document transfer from one local Q write at a sealed E76 mix checkpoint."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import e1_report as report
import e76_focus


trainer, data, nr = report.trainer, report.data, report.nr
START, STOP = 450000, 451024
BATCH, BLOCKS, MIX = 16, 32, 1024
LAYER, HEAD = 4, 3
WRITE_NORM = .03
GRAD_ATOL, GRAD_RTOL = 2e-7, 2e-5
POLICIES = ('factual', 'shuffle', 'equal', 'reverse', 'oracle')
CONDITIONS = ('unwritten', 'adam_zero', *(f'adam_{p}' for p in POLICIES),
              *(f'norm_{p}' for p in POLICIES))


def validate_arm(cfg):
    trainer.validate_config(cfg)
    assert (cfg['lm'], cfg['corpus'], cfg['reuse_gate'], cfg['batch'], cfg['mix']) == (
        'e70a2', 'dclm_e2e', 'soft_detach', BATCH, MIX)
    focus = cfg['focus']
    assert (focus['layer'], focus['head']) == (LAYER, HEAD) and focus['gate'] in ('fixed', 'learn')
    start = cfg['test_start']
    lo, hi = trainer.E2E_RANGES['e2e_dev']
    assert lo <= start < start + cfg['test_rows'] <= hi


def select_blocks(u, arm):
    cfg = arm['cfg']
    words, index, groups = report.load_corpus(u, arm)
    reserved = trainer.corpus_reserved_end(cfg)
    pools, spans, dedup = data.select_documents(words, index, cfg, reserved_end=reserved)
    original = {name: dict(span=list(spans[name]), sha256=u.digest(*pair)) for name, pair in pools.items()}
    assert dict(original, deduplication=dedup, reserved_end=reserved) == arm['stream']
    lo, hi = trainer.E2E_RANGES['e2e_train']
    assert lo <= START < STOP <= hi
    assert all(STOP <= start or stop <= START for start, stop in spans.values())
    assert STOP - START == 2 * BLOCKS * BATCH
    middle = START + BLOCKS * BATCH
    sides = {'source': (START, middle), 'target': (middle, STOP)}
    samples = {name: (words[a:b], index[a:b]) for name, (a, b) in sides.items()}
    prior_words, prior_index = (np.concatenate(parts, axis=0) for parts in zip(*pools.values(), strict=True))
    kept, original_audit = report.sae.disjoint_documents(prior_words, prior_index, samples)
    for name in sides:
        np.testing.assert_array_equal(kept[name], np.arange(BLOCKS * BATCH))
    kept, pairing_audit = report.sae.disjoint_documents(*samples['source'], {'target': samples['target']})
    np.testing.assert_array_equal(kept['target'], np.arange(BLOCKS * BATCH))
    identity = {name: dict(span=list(bounds), sha256=u.digest(*samples[name])) for name, bounds in sides.items()}
    audit = dict(against_original_train_review_and_dev=original_audit, target_against_source=pairing_audit)
    return samples, groups, identity, audit


def load_mix(u, engine, arm, arch):
    cfg, refs = arm['cfg'], arm['refs']
    path = arm['root'] / 'mix.pt'
    digest = arm['finish']['checkpoints'][path.name]
    assert u.sha(path) == digest
    saved = torch.load(path, map_location='cpu', weights_only=False)
    progress = saved['progress']
    assert saved['config'] == cfg and saved['references'] == refs
    assert saved['step'] == saved['data_cursor'] == progress['step'] == MIX
    assert saved['tokens'] == progress['answers'] == MIX * BATCH * data.SPAN
    assert progress['base_steps'] == trainer.PARENT_STEPS + MIX
    model = trainer.build_model(engine.build(arch), cfg).train()
    model.load_state_dict(saved['model'], strict=True)
    adapters = trainer.adapter_optimizer(model, cfg['adapter_lr'])
    adapters.load_state_dict(saved['adapter_optimizer'])
    assert progress['adapter_steps'] == [MIX] * model.base.depth
    for group in adapters.param_groups:
        trainer.clock(adapters, group['params'], MIX)
    focus = model.adapters[LAYER].focus
    group = adapters.param_groups[LAYER]
    assert group['layer'] == LAYER and any(p is focus.projection.weight for p in group['params'])
    model.requires_grad_(False)
    focus.projection.weight.requires_grad_(True)
    assert u.sha(path) == digest
    return model, focus, adapters, group, digest


def q_blocks(weight):
    return weight.unflatten(0, (4, -1))[::2]


def policy_weights(g, x, y):
    echo = trainer.echo_mask(x, y).unsqueeze(-1)
    return dict(factual=g, shuffle=g.roll(1, dims=0), equal=torch.full_like(g, .5),
                reverse=1. - g, oracle=torch.where(echo, .88, .12))


def q_gradient(z, error, p):
    features = z.flatten(0, 1)
    return torch.stack(tuple((part * error).flatten(0, 1).T @ features for part in (1. - p, p)))


def token_loss(model, x, y, reduction):
    logits = model(x)['logits']
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction=reduction)


def source_gradients(model, focus, x, y):
    """Capture the factual read and reconstruct branch gradients from its one backward."""
    projections, gates = [], []
    gate_probability = e76_focus.gate_probability

    def record_projection(module, inputs, output):
        z, = inputs
        projections.append((z.detach(), output))

    def record_gate(*args):
        g = gate_probability(*args)
        gates.append(g.detach().unsqueeze(-1))
        return g

    with (focus.projection.register_forward_hook(record_projection),
          patch.object(e76_focus, 'gate_probability', record_gate)):
        ce = token_loss(model, x, y, 'mean')
    (z, projected), = projections
    g, = gates
    assert g.shape == (*x.shape, 1)
    assert z.dtype == projected.dtype == g.dtype == torch.float32
    d_output, d_weight = torch.autograd.grad(ce, (projected, focus.projection.weight))
    dq0, _, dq1, _ = d_output.chunk(4, dim=-1)
    error = dq0 + dq1
    total = error.flatten(0, 1).T @ z.flatten(0, 1)
    weights = policy_weights(g, x, y)
    gradients = {name: q_gradient(z, error, p) for name, p in weights.items()}
    native = q_blocks(d_weight)
    torch.testing.assert_close(gradients['factual'], native, atol=GRAD_ATOL, rtol=GRAD_RTOL)
    for gradient in gradients.values():
        torch.testing.assert_close(gradient.sum(dim=0), total, atol=GRAD_ATOL, rtol=GRAD_RTOL)
    allocation = {name: (float((1. - p.double()).sum()), float(p.double().sum())) for name, p in weights.items()}
    report.close(allocation['factual'], allocation['shuffle'])
    diagnostics = dict(source_ce=float(ce.detach()), source_n=x.numel(), correction_scale=focus.scale,
                       factual_grad_max_abs_error=float((gradients['factual'] - native).abs().max()),
                       factual_grad_max_abs=float(native.abs().max()), factual_grad_norm=float(native.norm()),
                       summed_grad_norm=float(total.norm()))
    return gradients, allocation, total, diagnostics


def adam_q(weight, q_grad, optimizer_group, state):
    """Take an independent AdamW step, then retain only the written rows."""
    candidate = torch.nn.Parameter(weight.detach().clone())
    options = {key: deepcopy(value) for key, value in optimizer_group.items() if key != 'params'}
    optimizer = torch.optim.AdamW([dict(params=[candidate], **options)])
    optimizer.state[candidate] = deepcopy(state)
    candidate.grad = torch.zeros_like(candidate)
    q_blocks(candidate.grad).copy_(q_grad)
    optimizer.step()
    return q_blocks(candidate.detach()).clone()


def norm_q(weight, gradient):
    norm = gradient.norm()
    if norm == 0:
        return q_blocks(weight).clone()
    return q_blocks(weight) - WRITE_NORM * (gradient / norm)


@torch.no_grad()
def target_sums(model, weight, original, replacement, x, y, masks):
    try:
        q_blocks(weight).copy_(replacement)
        loss = token_loss(model, x, y, 'none').reshape_as(y)
        return nr.document_sums(loss.numpy(), masks)
    finally:
        weight.copy_(original)
        trainer.verify_tree(weight.detach(), original)


def measure_block(model, focus, group, state, source, target, masks):
    gradients, allocation, total, checks = source_gradients(model, focus, *source)
    weight = focus.projection.weight
    original = weight.detach().clone()
    initial = q_blocks(original)
    x, y = target
    with torch.no_grad():
        unwritten = nr.document_sums(token_loss(model, x, y, 'none').reshape_as(y).numpy(), masks)
    zero = adam_q(original, torch.zeros_like(initial), group, state)
    panels = {'unwritten': unwritten, 'adam_zero': target_sums(model, weight, original, zero, x, y, masks)}
    rows = []
    for policy, grad in gradients.items():
        adam = adam_q(original, grad, group, state)
        fixed = norm_q(original, grad)
        panels[f'adam_{policy}'] = target_sums(model, weight, original, adam, x, y, masks)
        panels[f'norm_{policy}'] = target_sums(model, weight, original, fixed, x, y, masks)
        mass0, mass1 = allocation[policy]
        rows.append(dict(policy=policy, **checks, q0_allocation_mass=mass0, q1_allocation_mass=mass1,
                         q0_grad_norm=float(grad[0].norm()), q1_grad_norm=float(grad[1].norm()),
                         summed_grad_max_abs_error=float((grad.sum(dim=0) - total).abs().max()),
                         adam_displacement_norm=float((adam - initial).norm()),
                         adam_zero_displacement_norm=float((zero - initial).norm()),
                         adam_displacement_from_zero_norm=float((adam - zero).norm()),
                         fixed_displacement_norm=float((fixed - initial).norm())))
    return np.stack([panels[key] for key in CONDITIONS]), rows


def bucket_counts(masks):
    return np.stack([masks[key].sum(-1) for key in nr.BUCKETS], axis=-1)


def level_rows(run, sums, counts):
    """Pool actual document sums over the original target counts."""
    totals = dict(zip(CONDITIONS, sums.sum(axis=(0, 2)), strict=True))
    for condition, observed in totals.items():
        method = condition.split('_', 1)[0]
        control = 'adam_zero' if method == 'adam' else 'unwritten'
        shuffle = f'{method}_shuffle' if method in ('adam', 'norm') else None
        for i, (bucket, n) in enumerate(zip(nr.BUCKETS, counts.sum(axis=(0, 1)), strict=True)):
            absolute = observed[i]
            yield dict(run=run, condition=condition, bucket=bucket, n=int(n), nll_sum=float(absolute),
                       nll=float(absolute / n) if n else None, reference=control,
                       gain_vs_reference=float((totals[control][i] - absolute) / n) if n else None,
                       gain_vs_unwritten=float((totals['unwritten'][i] - absolute) / n) if n else None,
                       gain_vs_shuffle=float((totals[shuffle][i] - absolute) / n) if n and shuffle else None)


def evaluate_arm(u, engine, arm, arch, out):
    samples, groups, identity, isolation = select_blocks(u, arm)
    (source_words, source_index), (target_words, target_index) = samples.values()
    masks = data.test_masks(target_words, groups, batch=BATCH)
    counts = bucket_counts(masks).reshape(BLOCKS, BATCH, len(nr.BUCKETS))
    assert (counts[..., 0] == data.SPAN).all()
    model, focus, optimizer, group, digest = load_mix(u, engine, arm, arch)
    state = optimizer.state[focus.projection.weight]
    before = deepcopy(model.state_dict())
    optimizer_before = deepcopy(optimizer.state_dict())
    fingerprint = engine.fingerprint(model)
    device = torch.device('cpu')
    source = trainer.ids(source_words, device).reshape(BLOCKS, BATCH, data.SPAN + 1)
    target = trainer.ids(target_words, device).reshape_as(source)
    panels, diagnostics = [], []
    for block, (src, dst) in enumerate(zip(source, target, strict=True)):
        part = slice(block * BATCH, (block + 1) * BATCH)
        block_masks = {key: mask[part] for key, mask in masks.items()}
        panel, rows = measure_block(model, focus, group, state, (src[:, :-1], src[:, 1:]),
                                    (dst[:, :-1], dst[:, 1:]), block_masks)
        panels.append(panel)
        diagnostics.extend(dict(run=arm['tag'], block=block, target_n=int(counts[block, :, 0].sum()), **row)
                           for row in rows)
    trainer.verify_tree(model.state_dict(), before)
    trainer.verify_tree(optimizer.state_dict(), optimizer_before)
    assert engine.fingerprint(model) == fingerprint
    sums = np.stack(panels)
    assert sums.dtype == np.float64 and sums.shape == (BLOCKS, len(CONDITIONS), BATCH, len(nr.BUCKETS))
    assert np.isfinite(sums).all() and (sums >= 0.).all()
    assert not np.where(counts[:, None] == 0, sums, 0.).any()
    destination = out / arm['tag']
    destination.mkdir()
    side_lines = {f'{name}_line': np.arange(*record['span']).reshape(BLOCKS, BATCH)
                  for name, record in identity.items()}
    arrays = dict(sums=sums, counts=counts, conditions=CONDITIONS, buckets=nr.BUCKETS,
                  block=np.arange(BLOCKS), **side_lines,
                  source_index=source_index.reshape(BLOCKS, BATCH, *source_index.shape[1:]),
                  target_index=target_index.reshape(BLOCKS, BATCH, *target_index.shape[1:]),
                  sums_axes=('block', 'condition', 'document', 'bucket'),
                  counts_axes=('block', 'document', 'bucket'))
    path = destination / 'sums.npz'
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        for key, value in arrays.items():
            np.testing.assert_array_equal(saved[key], value, err_msg=key)
    manifest = arm['root'] / 'manifest.json'
    binding = dict(path=str(manifest), manifest_sha256=arm['manifest_sha256'],
                   files={'mix.pt': digest, 'stream.json': arm['refs']['stream_sha256']},
                   config=arm['cfg'], references=arm['refs'], original_stream=arm['stream'],
                   mix_fingerprint=fingerprint, samples=identity, isolation=isolation,
                   source_batches=BLOCKS, source_backwards=BLOCKS, target_forwards=BLOCKS * len(CONDITIONS))
    return list(level_rows(arm['tag'], sums, counts)), diagnostics, binding


def run(tag, tags):
    import engine
    import universal as u

    assert tag.isidentifier() and tags and len(tags) == len(set(tags))
    assert all(name.isidentifier() and name != tag for name in tags)
    configs = {name: u.read(u.ROOT / 'analysis' / name / 'config.json') for name in tags}
    for cfg in configs.values():
        validate_arm(cfg)
    assets = dict.fromkeys((trainer.E2E_CORPUS, report.sae.ORIGINAL_CORPUS,
                            *(trainer.parent_asset(cfg) for cfg in configs.values()),
                            *(f'analysis/{name}' for name in tags)))
    registry = {asset: u.registry_id(asset) for asset in assets}
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    flags = [item for asset in registry.values() for item in ('--asset', asset)]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    code = trainer.snapshot_sources(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e78_write.py'), Path(report.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)

    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    levels, diagnostics, sources, upstream = [], [], {}, {}
    for name, cfg in configs.items():
        arm = report.open_arm(u, name)
        assert arm['cfg'] == cfg
        arch = report.verify_inputs(u, arm, upstream)
        rows, block_rows, sources[name] = evaluate_arm(u, engine, arm, arch, out)
        levels.extend(rows)
        diagnostics.extend(block_rows)
    first = sources[tags[0]]
    for source in sources.values():
        assert source['samples'] == first['samples']
        assert source['references']['base_fingerprint'] == first['references']['base_fingerprint']
        path = Path(source['path'])
        u.check_files(path.parent, source['files'])
        assert u.sha(path) == source['manifest_sha256']
    nr.write_csv(out / 'per_model.csv', levels)
    nr.write_csv(out / 'blocks.csv', diagnostics)
    nr.verify_upstream(u, upstream, {})
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    assert u.sha(receipt) == access
    settings = dict(command=[sys.executable, *sys.argv], runs=list(tags), device='cpu', precision='float32',
                    torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
                    deterministic=True, checkpoint='mix.pt', persistent_updates=0, layer=LAYER, head=HEAD,
                    batch=BATCH, blocks=BLOCKS, positions_per_document=data.SPAN,
                    source_targets_per_model=BLOCKS * BATCH * data.SPAN,
                    target_targets_per_condition_per_model=BLOCKS * BATCH * data.SPAN,
                    samples=first['samples'], conditions=list(CONDITIONS), buckets=list(nr.BUCKETS),
                    gradient_atol=GRAD_ATOL, gradient_rtol=GRAD_RTOL, fixed_write_norm=WRITE_NORM,
                    forward='Training-strength factual E59 and E76 forward. Every target uses its original read gate.',
                    source_loss='Mean full-vocabulary CE over every source position. One backward per block.',
                    policy=dict(factual='Factual source gate', shuffle='Roll the source gate by one document',
                                equal='Use 0.5', reverse='Use 1-g',
                                oracle='Use 0.88 for source echo labels and 0.12 otherwise. Candidate only.'),
                    write='Reset weights and moments to mix for each local unclipped AdamW step. Give K zero '
                          'gradient and apply only the resulting Q rows. Fixed-length writes use the joint Q '
                          'gradient and preserve the original weights for an exactly zero gradient.',
                    gain='Reference NLL minus candidate NLL, divided by the same bucket count. AdamW uses its '
                         'zero-gradient step as the primary reference. Fixed-length uses unwritten. Shuffle '
                         'comparisons use the same update rule. Empty buckets have undefined means.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_e78_write', settings=settings, sources=sources, upstream=upstream,
                     registry=registry, code=code, access_sha256=access))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('arms', nargs='+')
    args = parser.parse_args(argv)
    return run(args.out, args.arms)


if __name__ == '__main__':
    main()
