"""Measure native attention reads and FFN increments on sealed visible prefixes."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

import engine
import universal as u
from per_layer import _apply_rotary


PANELS = ('e113', 'e115')
PARENT = 'e70a2'
REFERENCE = 'e121fit'
CHECKPOINT = 'train/final.pt'
PARENT_CONFIG = 'train/config.json'
ROWS, SPAN, BATCH, MATCH_LAYER = 1024, 96, 32, 4
ATOL_REFERENCE = 5.e-5
FEATURES = ('self_v', 'read_v', 'diff_v', 'ffn_in', 'ffn_out', 'prior_in',
            'spread', 'leverage', 'self_prob', 'q_energy', 'router')


def _read_heads(layer, z, phase):
    def heads(projection):
        return projection(z).unflatten(-1, (layer.heads, layer.head_dim)).transpose(1, 2)

    q = _apply_rotary(heads(layer.attn.q_proj), *phase)[:, :, -1:]
    k = _apply_rotary(heads(layer.attn.k_proj), *phase)
    v = heads(layer.attn.v_proj)
    scale = layer.head_dim ** -.5
    # Every key is visible to the last query in the supplied prefix.
    p = ((q @ k.transpose(-1, -2)) * scale).softmax(dim=-1)
    read = (p @ v).squeeze(-2)
    centered = v - read.unsqueeze(-2)
    mass = p.squeeze(-2)
    distance_sq = centered.square().sum(dim=-1)
    jacobian = ((centered * mass.unsqueeze(-1)).transpose(-1, -2) @ k) * scale
    local = v[:, :, -1]
    return dict(self_v=local.flatten(-2), read_v=read.flatten(-2), diff_v=(read - local).flatten(-2),
                spread=(mass * distance_sq).sum(-1), leverage=(mass.square() * distance_sq).sum(-1),
                self_prob=mass[..., -1], q_energy=jacobian.square().sum(dim=(-2, -1)))


@torch.no_grad()
def measure(layer, h, phase, topk):
    """Return one native layer output and last-position measurements without changing the layer.

    z, read and post are the E74 comparison coordinates. o_max_abs records
    the per-row discrepancy between the replayed and native O projections.
    """
    with torch.autocast(h.device.type, enabled=False):
        z = layer.norm1(h)
        metrics = _read_heads(layer, z, phase)
        observed = []

        def capture_o(_module, _args, output):
            observed.append(output[:, -1])

        with layer.attn.o_proj.register_forward_hook(capture_o):
            h_next, _, _, router, _, _ = layer(h, topk, None, rotary=phase)
        native_o, = observed
        projected = layer.attn.o_proj(metrics['read_v'].unsqueeze(1)).squeeze(1)
        torch.testing.assert_close(projected, native_o, atol=1.e-5, rtol=3.e-5)
        previous = h[:, -1]
        post = layer.norm2(previous + projected)
        metrics.update(ffn_in=post, ffn_out=h_next[:, -1] - previous - projected,
                       prior_in=layer.norm2(previous), router=router[:, -1], z=z[:, -1],
                       read=native_o, post=layer.norm2(previous + native_o),
                       o_max_abs=(projected - native_o).abs().amax(dim=-1))
    return h_next, metrics


@torch.no_grad()
def capture_batch(model, x):
    """Return row-aligned measurements and the E74 coordinates for layer five."""
    phase = model._rope_cos[:x.shape[1]], model._rope_sin[:x.shape[1]]
    with torch.autocast(x.device.type, enabled=False):
        h = model.tok_emb(x)
        layers = []
        for layer in model.layers:
            h, fields = measure(layer, h, phase, model.topk)
            layers.append(fields)
        arrays = {key: torch.stack([layer[key] for layer in layers], dim=1) for key in FEATURES}
        final_h = model.final_norm(h[:, -1])
        arrays.update(final_h=final_h, probs=model.lm_head(final_h).softmax(dim=-1))
    reference = {key: layers[MATCH_LAYER][key] for key in ('z', 'read', 'post')}
    errors = torch.stack([layer['o_max_abs'].amax() for layer in layers])
    return arrays, reference, errors


def read_panel(pairs_path, reference_path):
    """Open only prefix inputs and reference feature coordinates."""
    with np.load(pairs_path, allow_pickle=False) as pairs, np.load(reference_path, allow_pickle=False) as ref:
        x = pairs['prefixes'].reshape(ROWS, SPAN)
        line = pairs['source_row'].ravel()
        assert line.shape == (ROWS,)
        np.testing.assert_array_equal(line, ref['line'])
        return x, line, {key: ref[key] for key in ('z', 'read', 'post')}


def capture_panel(model, x, expected):
    device = model.tok_emb.weight.device
    chunks, read_errors = [], []
    reference_errors = {key: 0. for key in expected}
    for start in range(0, len(x), BATCH):
        rows = slice(start, start + BATCH)
        words = torch.as_tensor(x[rows], dtype=torch.long, device=device)
        arrays, reference, errors = capture_batch(model, words)
        chunks.append({key: value.cpu().numpy() for key, value in arrays.items()})
        read_errors.append(errors.cpu().numpy())
        for key, value in reference.items():
            actual, target = value.cpu().numpy(), expected[key][rows]
            assert actual.shape == target.shape
            error = float(np.max(np.abs(actual - target)))
            assert error < ATOL_REFERENCE, (key, start, error)
            reference_errors[key] = max(reference_errors[key], error)
    result = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
    assert all(np.isfinite(value).all() for value in result.values())
    return result, dict(reference_max_abs=reference_errors,
                        native_o_max_abs_by_layer=np.max(read_errors, axis=0).tolist())


def open_seal(root, names):
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    files = {name: manifest['files'][name] for name in names}
    u.check_files(root, files)
    assert u.sha(path) == digest
    return manifest, dict(path=str(root), manifest_sha256=digest, files=files)


def snapshot_code(out):
    import events
    import per_layer
    import pyramid
    import telemetry
    import terms
    import util

    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    modules = (engine, events, per_layer, pyramid, telemetry, terms, u, util)
    paths = (script, script.with_name('test_e151_readout.py'),
             *(Path(module.__file__).resolve() for module in modules))
    code = {}
    for path in paths:
        code[path.name] = u.sha(path)
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == code[path.name]
    return code


def run(tag):
    assert tag.isidentifier()
    root = u.ROOT / 'analysis'
    out = root / tag
    assert not out.exists(), out
    parent_root, reference_root = root / PARENT, root / REFERENCE
    parent, parent_binding = open_seal(parent_root, (CHECKPOINT, PARENT_CONFIG))
    fit, fit_binding = open_seal(reference_root, tuple(f'{name}.npz' for name in PANELS))
    checkpoint_sha = parent_binding['files'][CHECKPOINT]
    assert fit['provenance']['checkpoint']['sha256'] == checkpoint_sha
    cfg = u.read(parent_root / PARENT_CONFIG)
    assert parent['kind'] == 'v5_e70_train' and parent['config'] == cfg
    stage = parent['stages'][-1]
    assert (stage['checkpoint'], stage['config'], stage['sha']) == (CHECKPOINT, PARENT_CONFIG, checkpoint_sha)
    saved = torch.load(parent_root / CHECKPOINT, weights_only=False, map_location='cpu')
    assert saved['config'] == cfg and saved['step'] == saved['data_cursor'] == stage['step'] == 2048
    assert saved['tokens'] == stage['tokens'] and saved['coordinate'] == 'completed_optimizer_updates'
    model = engine.build(cfg['arch']).cuda().eval().requires_grad_(False)
    model.load_state_dict(saved['model'], strict=True)
    del saved
    assert (model.depth, model.dim, model.heads, model.experts, model.vocab, model.topk) == (6, 256, 4, 4, 8192, 2)
    assert model.rotary_layers == 'rrrrrr' and model.balance == 'aux'
    assert all(param.dtype == torch.float32 for param in model.parameters())
    fingerprint = engine.fingerprint(model)
    assert fingerprint == stage['fingerprint']

    out.mkdir(exist_ok=False)
    code = snapshot_code(out)
    checks, panels = {}, {}
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for name in PANELS:
            pairs_path = root / name / 'pairs.npz'
            panels[name] = dict(path=str(pairs_path), sha256=u.sha(pairs_path))
            x, line, expected = read_panel(pairs_path, reference_root / f'{name}.npz')
            arrays, checks[name] = capture_panel(model, x, expected)
            np.savez_compressed(out / f'{name}.npz', **arrays, line=line,
                                row=np.arange(ROWS), pos=np.full(ROWS, SPAN - 1, dtype=np.int64))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    assert engine.fingerprint(model) == fingerprint
    for binding in (parent_binding, fit_binding):
        folder = Path(binding['path'])
        u.check_files(folder, binding['files'])
        assert u.sha(folder / 'manifest.json') == binding['manifest_sha256']
    for record in panels.values():
        assert u.sha(Path(record['path'])) == record['sha256']
    settings = dict(command=sys.orig_argv, checkpoint_config=cfg, checkpoint_sha256=checkpoint_sha,
                    fingerprint=fingerprint, panels=list(PANELS), rows=ROWS, batch=BATCH,
                    visible_position=SPAN - 1, reference_layer=MATCH_LAYER,
                    reference_max_abs_limit=ATOL_REFERENCE, precision='FP32, CUDA matmul TF32 disabled')
    inputs = dict(parent=parent_binding, reference=fit_binding, pairs=panels)
    u.save(out / 'config.json', settings)
    u.save(out / 'finish.json', checks)
    u.seal(out, dict(kind='v5_e151_readout', config=settings, inputs=inputs, code=code, finish=checks))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    return run(parser.parse_args(argv).tag)


if __name__ == '__main__':
    main()
