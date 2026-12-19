"""Capture causal prefix features from a sealed six-layer E70 checkpoint."""
import argparse
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import e71_summary as summary


CALIBRATION_DOCS = 8192
POSITIONS_PER_DOC = 8
DRAW_SEED = 71219
BATCH = 32
LAYER = 4


def draw_positions(documents, span, *, per_doc=POSITIONS_PER_DOC, seed=DRAW_SEED):
    rng = np.random.default_rng(seed)
    return np.stack([np.sort(rng.choice(span - 16, per_doc, replace=False)) + 16
                     for _ in range(documents)])


def prefix_fields(x, pos):
    """Compute prefix-only features for x[B,T] and selected positions pos[B,Q]."""
    t = torch.arange(x.shape[1], device=x.device)
    rows = torch.arange(len(x), device=x.device)[:, None]
    current = x[rows, pos]
    previous = (t < pos[..., None]) & (x[:, None] == current[..., None])
    visible = t <= pos[..., None]
    successor = F.pad(x[:, None, :-1] == current[..., None], (1, 0), value=False) & visible
    strict = successor & (t < pos[..., None])
    left = x[rows, (pos - 1).clamp_min(0)]
    pair = (pos[..., None] > 0) & previous[..., 1:] & (x[:, None, :-1] == left[..., None])
    sorted_successors = x[:, None].expand_as(successor).masked_fill(~successor, -1).sort(dim=-1).values
    new_token = F.pad(sorted_successors.diff(dim=-1) != 0, (1, 0), value=True)

    def distance(mask, locations):
        last = torch.where(mask, locations, -1).amax(dim=-1)
        return torch.where(last >= 0, pos - last, -1)

    fields = dict(token=current, pos=pos, prior_x_count=previous.sum(dim=-1),
                  prior_x_distance=distance(previous, t), prior_pair_count=pair.sum(dim=-1),
                  prior_pair_distance=distance(pair, t[1:]),
                  successor_types=(new_token & (sorted_successors >= 0)).sum(dim=-1),
                  opportunity=successor.sum(dim=-1), opportunity_strict=strict.sum(dim=-1),
                  uniform=successor.sum(dim=-1).float() / (pos + 1),
                  uniform_strict=strict.sum(dim=-1).float() / (pos + 1))
    return fields, visible, successor, strict


def head_reads(layer, z, pos, phase, visible, successor, strict):
    """Replay selected native RoPE queries. The [B,H,Q,T] weights are transient."""
    from per_layer import _apply_rotary

    rows = torch.arange(len(z), device=z.device)[:, None]

    def heads(projection):
        return projection(z).unflatten(-1, (layer.heads, layer.head_dim)).transpose(1, 2)

    q = _apply_rotary(heads(layer.attn.q_proj), *phase).transpose(1, 2)[rows, pos].transpose(1, 2)
    k = _apply_rotary(heads(layer.attn.k_proj), *phase)
    v = heads(layer.attn.v_proj)
    scores = (q @ k.transpose(-1, -2)) * layer.head_dim ** -.5
    p = scores.masked_fill(~visible[:, None], -torch.inf).softmax(dim=-1)
    read = p @ v
    peak, argmax = p.max(dim=-1)
    self_slot = pos[:, None, :, None].expand_as(argmax.unsqueeze(-1))
    stats = dict(successor_mass=(p * successor[:, None]).sum(dim=-1),
                 successor_mass_strict=(p * strict[:, None]).sum(dim=-1),
                 top1_successor=successor[:, None].expand_as(p).gather(-1, argmax[..., None]).squeeze(-1),
                 top1_successor_strict=strict[:, None].expand_as(p).gather(-1, argmax[..., None]).squeeze(-1),
                 attention_max=peak, attention_entropy=torch.special.entr(p).sum(dim=-1),
                 attention_self=p.gather(-1, self_slot).squeeze(-1),
                 query_norm=q.norm(dim=-1), head_output_norm=read.norm(dim=-1))
    return {name: value.transpose(1, 2) for name, value in stats.items()}, read.transpose(1, 2).flatten(-2)


@torch.no_grad()
def capture_batch(model, x, pos, vocab_groups, *, capture_layer=LAYER, verify=False):
    """Return [B,Q,...] features and optional per-layer native read discrepancies."""
    rows = torch.arange(len(x), device=x.device)[:, None]
    fields, visible, successor, strict = prefix_fields(x, pos)
    fields['frequency_group'] = vocab_groups[fields['token']]
    phase = model._rope_cos[:x.shape[1]], model._rope_sin[:x.shape[1]]
    heads, errors = [], []
    with torch.autocast(device_type=x.device.type, enabled=False):
        h = model.tok_emb(x)
        for i, layer in enumerate(model.layers):
            z = layer.norm1(h)
            stats, merged = head_reads(layer, z, pos, phase, visible, successor, strict)
            heads.append(stats)
            observed = []

            def take_read(_module, _args, output):
                observed.append(output[rows, pos])

            handle = layer.attn.o_proj.register_forward_hook(take_read) if verify or i == capture_layer else None
            try:
                next_h, _, _, _, scores, _ = layer(h, model.topk, None, rotary=phase)
            finally:
                if handle is not None:
                    handle.remove()
            if verify:
                projected = layer.attn.o_proj(merged)
                torch.testing.assert_close(projected, observed[0], atol=1e-5, rtol=3e-5)
                errors.append((projected - observed[0]).abs().max().item())
            if i == capture_layer:
                read = observed[0]
                fields.update(z=z[rows, pos], read=read, post=layer.norm2(h[rows, pos] + read),
                              router_scores=scores[rows, pos])
            h = next_h
    fields.update({name: torch.stack([layer[name] for layer in heads], dim=2) for name in heads[0]})
    return fields, errors


def capture(model, x, pos, line, vocab_groups, batch=BATCH):
    """Batch documents and flatten only the document and query axes."""
    device = model.tok_emb.weight.device
    chunks, check = [], []
    for start in range(0, len(x), batch):
        part = slice(start, start + batch)
        words, positions = (torch.as_tensor(a[part], dtype=torch.long, device=device) for a in (x, pos))
        fields, errors = capture_batch(model, words, positions, vocab_groups, verify=start == 0)
        if start == 0:
            check = errors
        chunks.append({name: value.flatten(0, 1).cpu().numpy() for name, value in fields.items()})
    result = {name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]}
    result['line'] = np.repeat(line, pos.shape[1])
    np.testing.assert_array_equal(result['pos'], pos.ravel())
    row = np.arange(len(x))[:, None]
    np.testing.assert_array_equal(result['token'], x[row, pos].ravel())
    assert all(np.isfinite(value).all() for value in result.values())
    return result, check


def head_summary(data):
    """Aggregate over calibration queries with an opportunity for each definition."""
    result = {}
    for suffix, label in (('', 'through_query'), ('_strict', 'strict_history')):
        keep = data['opportunity' + suffix] > 0
        mass = data['successor_mass' + suffix][keep]
        uniform = data['uniform' + suffix][keep]
        result[label] = dict(n=int(keep.sum()), all_queries=len(keep),
                             mean_mass=mass.mean(axis=0, dtype=np.float64).tolist(),
                             mean_uniform=float(uniform.mean(dtype=np.float64)),
                             mass_above_uniform=(mass - uniform[:, None, None]).mean(axis=0, dtype=np.float64).tolist(),
                             top1_hit_rate=data['top1_successor' + suffix][keep].mean(axis=0).tolist())
    return result


def load_panel(u, tag):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == 'v5_e71_direct' and manifest['row_order'] == 'block, kind, sample'
    files = {name: manifest['files'][name] for name in ('config.json', 'target.npz', 'source.npz')}
    u.check_files(root, files)
    config = u.read(root / 'config.json')
    assert config == manifest['config'] and config['fold'] in (0, 1)
    summary.verify_inputs(u, u.ROOT, config, manifest['inputs'])
    # Read only target feature inputs and document identity, never gold labels.
    with np.load(root / 'target.npz', allow_pickle=False) as archive:
        panel = {name: archive[name] for name in ('x', 'pos', 'line', 'index', 'block', 'kind', 'sample')}
    summary.panel_shape(panel, 6 * (1 - config['fold']))
    assert u.sha(path) == digest
    return config, panel, dict(path=str(root), manifest_sha256=digest, files=files,
                               inputs=manifest['inputs'], code=manifest['code'])


def run(tag, panel_tags, seeds):
    import engine
    import per_layer
    import pyramid
    import universal as u

    started = time.monotonic()
    assert tag.isidentifier() and panel_tags and len(panel_tags) == len(set(panel_tags))
    assert all(name.isidentifier() and name not in (tag, 'calibration') for name in panel_tags)
    assert len(seeds) == len(set(seeds))
    loaded = {name: load_panel(u, name) for name in panel_tags}
    config, _, first = loaded[panel_tags[0]]
    cfg = config['checkpoint_config']
    for other, _, binding in loaded.values():
        assert all(other[key] == config[key] for key in ('parent', 'step', 'tokens', 'checkpoint_fingerprint',
                                                        'checkpoint_config'))
        assert binding['inputs'] == first['inputs']
    all_lines = np.concatenate([panel['line'] for _, panel, _ in loaded.values()])
    assert np.unique(all_lines).size == len(all_lines), 'target panels reuse a corpus line'
    corpus = first['inputs']['corpus']
    corpus_root = Path(corpus['path'])
    names = ('train.npy', 'train_index.npy', 'groups.npy')
    u.check_files(corpus_root, {name: corpus['files'][name] for name in names})
    train, index, groups = (np.load(corpus_root / name, mmap_mode='r', allow_pickle=False) for name in names)
    span = cfg['arch']['span']
    assert train.shape == (205666, span + 1) and len(index) == len(train)
    assert groups.shape == (cfg['arch']['vocab'],)
    assert (all_lines >= 65536).all()
    for _, panel, _ in loaded.values():
        line, pos = panel['line'], panel['pos']
        visible = np.arange(span) <= pos[:, None]
        np.testing.assert_array_equal(panel['index'], index[line])
        np.testing.assert_array_equal(panel['x'], np.where(visible, train[line, :span], 0))

    parent = first['inputs']['parent']
    parent_root = Path(parent['path'])
    step = config['step']
    checkpoint = f'train/{"final.pt" if step == summary.STEPS[-1] else f"step{step}.pt"}'
    u.check_files(parent_root, {checkpoint: parent['files'][checkpoint]})
    modules = [engine, per_layer, pyramid, summary, u]
    for module in (engine, per_layer, pyramid):
        path = Path(module.__file__).resolve()
        assert u.sha(path) == parent['files'][f'src/{path.name}']
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda', torch.cuda.current_device())
    saved = torch.load(parent_root / checkpoint, map_location='cpu', weights_only=False)
    assert saved['config'] == cfg and saved['step'] == saved['data_cursor'] == step
    assert saved['tokens'] == config['tokens'] and saved['coordinate'] == config['coordinate']
    model = engine.build(cfg['arch']).to(device).eval().requires_grad_(False)
    model.load_state_dict(saved['model'], strict=True)
    del saved
    assert (model.depth, model.heads, model.dim) == (6, 4, 256)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    fingerprint = engine.fingerprint(model)
    assert fingerprint == config['checkpoint_fingerprint']
    vocab_groups = torch.as_tensor(groups.copy(), device=device)

    out = u.ROOT / 'analysis' / tag
    out.mkdir(exist_ok=False)
    torch.cuda.reset_peak_memory_stats(device)
    calibration, error = capture(model, train[:CALIBRATION_DOCS, :span], draw_positions(CALIBRATION_DOCS, span),
                                 np.arange(CALIBRATION_DOCS), vocab_groups)
    assert len(calibration['z']) == CALIBRATION_DOCS * POSITIONS_PER_DOC
    np.savez_compressed(out / 'calibration.npz', **calibration)
    u.save(out / 'calibration_heads.json', head_summary(calibration))
    checks, captured = {'calibration': error}, {}
    for name, (_, panel, _) in loaded.items():
        data, checks[name] = capture(model, panel['x'], panel['pos'][:, None], panel['line'], vocab_groups)
        captured[name] = data
        np.savez_compressed(out / f'{name}.npz', **data)
    assert engine.fingerprint(model) == fingerprint
    forward_seconds = time.monotonic() - started
    forward_peak = torch.cuda.max_memory_allocated(device)
    del model

    inputs = {name: binding for name, (_, _, binding) in loaded.items()}
    provenance = dict(checkpoint=dict(parent=config['parent'], step=step, fingerprint=fingerprint,
                                      sha256=parent['files'][checkpoint]),
                      calibration_sha256=u.sha(out / 'calibration.npz'), hook='l4.norm1',
                      train_line_range=[0, CALIBRATION_DOCS], draw_seed=DRAW_SEED,
                      corpus_manifest_sha256=corpus['manifest_sha256'],
                      panels={name: u.sha(out / f'{name}.npz') for name in panel_tags})
    dictionaries = {}
    if seeds:
        import e74_dictionary

        modules.extend(e74_dictionary.source_modules())
        torch.cuda.reset_peak_memory_stats(device)
        dictionaries = e74_dictionary.fit_dictionaries(u, out, calibration, captured, seeds, device, provenance)
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e74_capture.py'), *(Path(m.__file__).resolve() for m in modules))
    code = {}
    for path in paths:
        code[path.name] = u.sha(path)
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == code[path.name]
    for binding in inputs.values():
        assert u.sha(Path(binding['path']) / 'manifest.json') == binding['manifest_sha256']
    for binding in first['inputs'].values():
        assert u.sha(Path(binding['path']) / 'manifest.json') == binding['manifest_sha256']
    u.save(out / 'finish.json', dict(seconds=time.monotonic() - started, capture_seconds=forward_seconds,
                                    capture_peak_allocated_bytes=forward_peak,
                                    dictionary_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if seeds else None,
                                    device=str(device), gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                                    torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                                    native_o_max_abs_by_layer=checks, dictionaries=dictionaries))
    settings = dict(command=sys.orig_argv, batch=BATCH, panels=list(panel_tags), seeds=list(seeds),
                    calibration_positions_per_document=POSITIONS_PER_DOC, calibration_position_range=[16, span],
                    layer=LAYER, precision='FP32 without TF32', checkpoint_config=cfg)
    u.save(out / 'config.json', settings)
    u.save(out / 'schema.json', dict(
        arrays={name: dict(shape=list(value.shape), dtype=str(value.dtype)) for name, value in calibration.items()},
        axes='Rows are document-major then query-major. Attention arrays are [row, layer, head].',
        panels='Each panel retains sealed target row order and omits next-token labels.',
        prefix='Prior x and identical ending two-token prefix require an endpoint before pos. Missing distance is -1.',
        opportunity='Count positions 1 <= s <= pos with x[s-1] == x[pos]. Strict requires s < pos. '
                    'Both uniform baselines divide by pos+1. Successor types count unique visible successor tokens.',
        attention='Selected rotated q and visible rotated k use native scale 1/sqrt(head_dim). '
                  'Strict statistics use the original softmax with a strict hit mask. Entropy is in nats.',
        features=dict(z='Selected norm1(h), available before this layer reads.',
                      read='Native O projection of the attention output at the selected position.',
                      post='norm2(h + read) at the selected position.',
                      router_scores='Native router logits before Top-2. Read, post and scores follow this layer’s attention.')))
    u.seal(out, dict(kind='v5_e74_capture', config=settings, inputs=inputs, provenance=provenance, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--panels', nargs='+', required=True)
    parser.add_argument('--sae-seeds', nargs='*', type=int, default=())
    args = parser.parse_args(argv)
    return run(args.tag, args.panels, args.sae_seeds)


if __name__ == '__main__':
    main()
