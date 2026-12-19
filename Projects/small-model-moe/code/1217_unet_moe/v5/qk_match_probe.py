"""Probe row retrieval from frozen native Q/K projections on the paired V5 stream."""
import argparse
from contextlib import ExitStack
from functools import partial
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import qk_bridge_run as bridge


data, qr, standard, report = bridge.data, bridge.qr, bridge.standard, bridge.report
CALIBRATION_BATCHES, CAPTURE_BATCH, GRAM_BATCH = 16, 64, 512
PREFIXES = (12, 48, 192, 384)
RIDGE, SEED_OFFSET = .01, 220070
LAYERS, HEADS, WIDTH, ROWS = 3, 4, 16, 4
FUNCTIONS = tuple(range(len(data.FUNCTIONS)))
BASES = ('response', 'wrong', 'random', 'raw', 'aligned_random', 'weight')
BANDS = {'full': slice(None), 'first4': slice(4), 'last4': slice(-4, None)}
DISPATCH = {'true': (0, 1, 2, 3), 'private_cycle': (0, 2, 3, 1),
            'private_reverse_cycle': (0, 3, 1, 2), 'public_only': (0, 0, 0, 0)}


def stream_slices(training):
    x, y, group, _ = training
    assert x.shape == (data.STEPS, data.BATCH, standard.SPAN)
    assert y.shape == group.shape == x.shape[:2]
    mixed = slice(data.WARM, data.WARM + PREFIXES[-1])
    assert mixed.stop == qr.JOINT
    return x[:CALIBRATION_BATCHES].flatten(0, 1), (x[mixed], y[mixed], group[mixed])


@torch.no_grad()
def capture(model, words, *, verify=False, role_control=False):
    """Hook the actual linear outputs without changing any layer's return value."""
    queries, keys = [[] for _ in model.layers], [[] for _ in model.layers]
    device = model.tok_emb.weight.device

    def collect(sink, _, __, output):
        assert output.dtype == torch.float32 and output.shape == (len(batch), ROWS + 1, HEADS * WIDTH)
        sink.append(output.detach())

    blocks = []
    for batch in words.split(CAPTURE_BATCH):
        batch = batch.to(device)
        with ExitStack() as hooks:
            for layer, q, k in zip(model.layers, queries, keys, strict=True):
                hooks.enter_context(layer.attn.q_proj.register_forward_hook(partial(collect, q)))
                hooks.enter_context(layer.attn.k_proj.register_forward_hook(partial(collect, k)))
            logits = model(batch, last=True)['logits']
        if verify:
            torch.testing.assert_close(logits, model(batch, last=True)['logits'], atol=0., rtol=0.)
            verify = False
        q = torch.stack([values.pop()[:, -1] for values in queries], dim=1)
        k = torch.stack([values.pop()[:, :ROWS] for values in keys], dim=2)
        assert all(not values for values in (*queries, *keys))
        q = q.reshape(len(batch), LAYERS, HEADS, WIDTH).cpu()
        k = k.reshape(len(batch), ROWS, LAYERS, HEADS, WIDTH).cpu()
        assert torch.isfinite(q).all() and torch.isfinite(k).all()
        if role_control:
            first = model.layers[0]
            isolated = F.embedding(batch[:, [40, 37]], model.tok_emb.weight)
            role_q = first.attn.q_proj(first.norm1(isolated)).reshape(len(batch), 2, HEADS, WIDTH).cpu().double()
            role = torch.einsum('nahd,nrhd->nrah', role_q, center_keys(k.double())[:, :, 0]) / math.sqrt(WIDTH)
            assert torch.isfinite(role).all()
            blocks.append((q, k, role.flatten(2)))
        else:
            blocks.append((q, k))
    return tuple(torch.cat(parts) for parts in zip(*blocks, strict=True))


def center_keys(k):
    return k - k.mean(dim=1, keepdim=True)


def head_scores(q, k):
    return torch.einsum('nlhd,nrlhd->nrlh', q, k) / math.sqrt(q.shape[-1])


def response_matrix(q, k, *, roll=0):
    centered = center_keys(k)
    weights = head_scores(q, k).softmax(dim=1)
    response = torch.einsum('nrlh,nrlhd->nlhd', weights, centered)
    return torch.einsum('nlhi,nlhj->lhij', q, response.roll(roll, dims=0)) / len(q)


def weight_basis(wq, wk):
    """Express the SVD of each input-space matcher in native projected coordinates."""
    left_weight = wq.transpose(-1, -2)
    right_weight = wk.transpose(-1, -2)
    matcher = left_weight @ wk
    left, singular, right_t = torch.linalg.svd(matcher, full_matrices=False)
    d = wq.shape[-2]
    root = singular[..., :d].sqrt().unsqueeze(-2)
    left_factor = left[..., :d] * root
    right_factor = right_t.transpose(-1, -2)[..., :d] * root
    u = torch.linalg.pinv(left_weight) @ left_factor
    v = torch.linalg.pinv(right_weight) @ right_factor
    reconstructed = (left_weight @ u) @ (right_weight @ v).transpose(-1, -2)
    identity = torch.eye(d, dtype=wq.dtype).expand_as(u)
    torch.testing.assert_close(u @ v.transpose(-1, -2), identity, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(reconstructed, matcher, atol=1e-9, rtol=1e-9)
    return u, v, singular[..., :d]


def haar(shape, rng):
    q, r = torch.linalg.qr(torch.randn(shape, dtype=torch.float64, generator=rng))
    return q * r.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)


def build_bases(q, k, wq, wk, world):
    bases, spectra = {}, {}
    for name, roll in (('response', 0), ('wrong', 1)):
        u, s, vt = torch.linalg.svd(response_matrix(q, k, roll=roll))
        bases[name] = u, vt.transpose(-1, -2)
        spectra[name] = s
    rng = torch.Generator(device='cpu').manual_seed(world + SEED_OFFSET)
    shape = bases['response'][0].shape
    bases['random'] = haar(shape, rng), haar(shape, rng)
    eye = torch.eye(q.shape[-1], dtype=q.dtype).expand(shape)
    bases['raw'] = eye, eye
    rotation = haar(shape, rng)
    bases['aligned_random'] = rotation, rotation
    u, v, spectra['weight'] = weight_basis(wq, wk)
    bases['weight'] = u, v
    expected = head_scores(q, center_keys(k))
    torch.testing.assert_close(expected, center_keys(head_scores(q, k)), atol=1e-10, rtol=1e-10)
    for name in ('raw', 'aligned_random', 'weight'):
        torch.testing.assert_close(components(q, center_keys(k), bases[name]).sum(dim=-1),
                                   expected, atol=1e-9, rtol=1e-9)
    return bases, spectra


def components(q, centered, basis):
    u, v = basis
    q_rot = torch.einsum('nlhd,lhdf->nlhf', q, u)
    k_rot = torch.einsum('nrlhd,lhdf->nrlhf', centered, v)
    return q_rot.unsqueeze(1) * k_rot / math.sqrt(q.shape[-1])


def observed_targets(x, y):
    """Center the noisy observed color match within its four candidate rows."""
    colors = data.records(x)[2] - 55
    matches = colors == y.unsqueeze(-1)
    assert (matches.sum(-1) <= 1).all()
    target = matches.double()
    return center_keys(target), matches.any(dim=-1)


def ridge_solution(gram, rhs):
    """Solve on one global RMS scale and return coefficients in raw units."""
    scale_squared = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    weights = torch.zeros_like(rhs)
    nonzero = scale_squared > 0
    scale = scale_squared[nonzero]
    eye = torch.eye(gram.shape[-1], dtype=gram.dtype)
    if nonzero.any():
        weights[nonzero] = torch.linalg.solve(gram[nonzero] / scale[:, None, None] + RIDGE * eye,
                                              rhs[nonzero] / scale[:, None])
    return weights, RIDGE * scale_squared


def fit_prefixes(make_features, target, group, matched, *, prefixes=PREFIXES, batch_size=data.BATCH):
    """Reuse each incremental Gram contribution in every later prefix."""
    width = make_features(slice(0, 1)).shape[-1]
    gram = torch.zeros(len(FUNCTIONS), width, width, dtype=torch.float64)
    rhs = torch.zeros(len(FUNCTIONS), width, dtype=torch.float64)
    total = torch.zeros(len(FUNCTIONS), dtype=torch.long)
    effective = torch.zeros_like(total)
    begin = 0
    for batches in prefixes:
        stop = batches * batch_size
        for start in range(begin, stop, GRAM_BATCH):
            part = slice(start, min(start + GRAM_BATCH, stop))
            features = make_features(part)
            for e in FUNCTIONS:
                use = group[part] == e
                x = features[use].flatten(0, 1).contiguous()
                y = target[part][use].flatten()
                gram[e].addmm_(x.T, x)
                rhs[e].addmv_(x.T, y)
                total[e] += use.sum()
                effective[e] += (use & matched[part]).sum()
        assert total.sum() == stop
        weights, penalty = ridge_solution(gram, rhs)
        yield batches, weights, penalty, total.clone(), effective.clone()
        begin = stop


def feature_view(block, basis, bands, part):
    q, k, _ = block
    full = components(q[part].double(), center_keys(k[part].double()), basis)
    return {name: full[..., BANDS[name]].flatten(2).contiguous() for name in bands}


def score_rows(world, method, batches, panel, test, predicted, position):
    counts = (predicted == position).sum(dim=1)
    n = position.shape[1]
    accuracy = counts.double() / n
    for e in FUNCTIONS:
        yield dict(world=world, method=method, k=batches, panel=panel, test=test, e=e,
                   n=n, correct=int(counts[e]), accuracy=float(accuracy[e]))
    for label, value in (('rare_macro', accuracy[1:].mean()), ('rare_min', accuracy[1:].min())):
        yield dict(world=world, method=method, k=batches, panel=panel, test=test, e=label,
                   n=3 * n if label == 'rare_macro' else n,
                   correct=int(counts[1:].sum() if label == 'rare_macro' else counts[1:].min()), accuracy=float(value))


def evaluate_features(world, method, fits, panel_features, positions):
    for batches, weights in fits:
        for panel, features in panel_features.items():
            scores = features @ weights.T
            examples = torch.arange(len(FUNCTIONS))
            for test, dispatch in DISPATCH.items():
                picked = scores[examples, :, :, torch.tensor(dispatch)].argmax(dim=-1)
                yield from score_rows(world, method, batches, panel, test, picked, positions[panel])


def run_world(out, u, model, training, panels, world):
    calibration, (mixed_x, y, group) = stream_slices(training)
    assert len(calibration) == 1024
    q, k = capture(model, calibration, verify=True)
    projections = []
    for name in ('q_proj', 'k_proj'):
        native = [getattr(layer.attn, name) for layer in model.layers]
        assert all(projection.bias is None for projection in native)
        projections.append(torch.stack([projection.weight.detach().cpu().double().reshape(HEADS, WIDTH, model.dim)
                                        for projection in native]))
    bases, spectra = build_bases(q.double(), k.double(), *projections, world)
    dest = out / f'w{world}'
    dest.mkdir()
    np.savez_compressed(dest / 'bases.npz', methods=BASES,
                        U=torch.stack([bases[name][0] for name in BASES]).numpy(),
                        V=torch.stack([bases[name][1] for name in BASES]).numpy(),
                        **{name + '_singular_values': value.numpy() for name, value in spectra.items()})
    target, matched = observed_targets(mixed_x.flatten(0, 1), y.flatten())
    group = group.flatten()
    mixed = capture(model, mixed_x.flatten(0, 1), role_control=True)
    panel_blocks = {name: capture(model, panels[name]['x'].flatten(0, 1), role_control=True) for name in qr.PANELS}
    positions = {name: torch.as_tensor(panels[name]['pos']) for name in qr.PANELS}
    rows, fit_rows, coefficients = [], [], {}
    for name, (pq, pk, _) in panel_blocks.items():
        scores = head_scores(pq.double(), pk.double()).reshape(len(FUNCTIONS), data.EVAL_ROWS, ROWS, LAYERS, HEADS)
        picked = scores.argmax(dim=2)
        for layer in range(LAYERS):
            for head in range(HEADS):
                rows.extend(score_rows(world, f'native_l{layer}_h{head}', 0, name, 'native_head',
                                       picked[:, :, layer, head], positions[name]))

    def fit_and_score(method, train_features, evaluation):
        fits = []
        for batches, weights, penalty, total, effective in fit_prefixes(train_features, target, group, matched):
            fits.append((batches, weights))
            for e in FUNCTIONS:
                fit_rows.append(dict(world=world, method=method, k=batches, e=e, features=weights.shape[-1],
                                     train_examples=int(total[e]), effective_train_examples=int(effective[e]),
                                     ridge_lambda=float(penalty[e])))
        coefficients[method] = torch.stack([weights for _, weights in fits]).numpy()
        shaped = {name: value.reshape(len(FUNCTIONS), data.EVAL_ROWS, ROWS, -1)
                  for name, value in evaluation.items()}
        rows.extend(evaluate_features(world, method, fits, shaped, positions))

    def dot(block, part):
        q, k, _ = block
        return head_scores(q[part].double(), center_keys(k[part].double())).flatten(2)

    for method, transform in (('head_dot', dot), ('role_control', lambda block, part: block[2][part])):
        fit_and_score(method, partial(transform, mixed),
                      {name: transform(block, slice(None)) for name, block in panel_blocks.items()})
    for method, basis in bases.items():
        panels_by_band = {name: feature_view(block, basis, BANDS, slice(None)) for name, block in panel_blocks.items()}
        # Generate the full-width training features once per basis and reuse them across bands and prefixes.
        full = torch.cat([feature_view(mixed, basis, ('full',), slice(start, start + GRAM_BATCH))['full']
                          for start in range(0, len(target), GRAM_BATCH)])
        full = full.unflatten(-1, (LAYERS, HEADS, WIDTH))
        for name, band in BANDS.items():
            def train_features(part):
                return full[part, ..., band].flatten(2)

            fit_and_score(f'{method}_{name}', train_features,
                          {panel: views[name] for panel, views in panels_by_band.items()})
        del full, panels_by_band
    np.savez_compressed(dest / 'readouts.npz', k=PREFIXES, **coefficients)
    return rows, fit_rows, dict(world=world, calibration_examples=len(calibration),
                                calibration_sha256=u.digest(calibration.numpy()),
                                capture_logit_parity=True)


def snapshot(out, u):
    script = Path(__file__).resolve()
    modules = (bridge, bridge.qk_bridge, bridge.evidence, bridge.prior, standard, standard.qk_rows,
               qr, qr.core, data, report, u, sys.modules['util'], sys.modules['per_layer'], sys.modules['pyramid'])
    paths = (script, script.with_name('test_qk_match_probe.py'),
             *(Path(module.__file__).resolve() for module in modules), u.REPO / 'tools/check_assets.py')
    src = out / 'src'
    src.mkdir()
    hashes = {}
    for path in paths:
        hashes[str(path)] = u.sha(path)
        shutil.copyfile(path, src / path.name)
    return hashes


def run(args):
    import universal as u

    started = perf_counter()
    assert all(name.isidentifier() for name in (args.tag, args.warm_run, args.warm_label))
    assert len(args.worlds) == len(set(args.worlds)) and args.threads > 0
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    out = u.ROOT / 'analysis' / args.tag
    out.mkdir(parents=True, exist_ok=False)
    warm_rel = 'v5/' + args.warm_run
    bridge.check_assets(out, u, [u.registry_id(warm_rel)], 'source_access.json')
    warm = bridge.Archive(u, warm_rel)
    assert warm.manifest['kind'] == 'v5_qk_run'
    mother = warm.read('config.json')
    standard.validate_config(mother)
    assert mother['graph'] is True and mother['bf16'] is True
    arm, = (row for row in mother['arms'] if row['label'] == args.warm_label)
    arch = standard.architecture(arm)
    assert arm['layout'] == 'rows'
    assert (arch['depth'], arch['heads'], arch['dim'], arch['span'], arch['experts'], arch['topk'], arch['balance']) == (
        LAYERS, HEADS, HEADS * WIDTH, ROWS + 1, 4, 2, 'aux')
    assert arch['rotary'] is False and arch['first_window'] is None and arch['match'] == 'gg'
    corpus_rel = 'inputs/' + mother['data']
    bridge.check_assets(out, u, [u.registry_id(corpus_rel)], 'data_access.json')
    corpus = bridge.Archive(u, corpus_rel)
    assert corpus.manifest['kind'] == 'v5_qk_evidence'
    assert warm.manifest['data_asset'] == corpus.asset and warm.manifest['data_manifest_sha256'] == corpus.manifest_sha
    assert (warm.manifest['steps'], warm.manifest['tokens_per_arm']) == (data.STEPS, data.STEPS * data.BATCH)
    assert warm.manifest['panel_order'] == list(qr.PANELS)
    fields = ('span', 'vocab', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
    assert tuple(corpus.manifest[key] for key in fields) == (standard.SPAN, data.VOCAB, data.BATCH, data.WARM,
                                                           data.MIX, data.REVIEW, data.EVAL_ROWS, data.NOISE)
    index = {record['world']: record for record in corpus.manifest['records']}
    assert len(index) == len(corpus.manifest['records']) and index.keys() == set(corpus.manifest['worlds'])
    assert set(args.worlds) <= index.keys() & set(mother['worlds'])
    receipts = {name: u.sha(out / name) for name in ('source_access.json', 'data_access.json')}
    hashes = snapshot(out, u)
    settings = dict(command=[sys.executable, *sys.argv], options=vars(args), architecture=arch,
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                    capture_batch=CAPTURE_BATCH, gram_batch=GRAM_BATCH, model_dtype='float32', analysis_dtype='float64',
                    tf32=False, model_updates=0, calibration_batch_range=[0, CALIBRATION_BATCHES],
                    mixed_batch_range=[data.WARM, qr.JOINT], fit_prefixes=PREFIXES,
                    bases=BASES, seed_offset=SEED_OFFSET, dispatch=DISPATCH, ridge=RIDGE,
                    target='Centered indicator of the noisy observed color among the four rows. Missing colors contribute zero target and still enter the Gram matrix.',
                    weighting='Fit one intercept-free ridge per function. Divide all columns by a shared RMS scale within its fit, with the equivalent raw penalty 0.01 times trace(Gram) divided by width.',
                    features='Component methods compare equal widths within each band. Head dot retains 12 native scores. The separate role control uses isolated alias and item token embeddings with first-layer native norm1 and Q projection, and dots them with captured centered first-layer keys. Ties select the first row.',
                    axes=dict(U=['method', 'layer', 'head', 'projected_coordinate', 'component'],
                              V=['method', 'layer', 'head', 'projected_coordinate', 'component'],
                              readouts=['prefix', 'function', 'feature']))
    u.save(out / 'settings.json', settings)
    scores, fits, records = [], [], []
    for world in args.worlds:
        tick = perf_counter()
        item = index[world]
        filename = f'w{world}.npz'
        assert item['file'] == filename and item['sha'] == corpus.manifest['files'][filename]
        training, panels, stream = qr.read_world(corpus.file(filename), item['sha'], u)
        expected = dict(world=world, seed=world + mother['seed_offset'], data=mother['data'],
                        data_manifest_sha256=corpus.manifest_sha, data_file_sha256=item['sha'], stream_sha256=stream)
        model, _, checkpoint = bridge.load_warm(warm, expected, arm, device)
        model.eval().requires_grad_(False)
        rows, fit_rows, evidence = run_world(out, u, model, training, panels, world)
        assert qr.weights_hash(model) == checkpoint['warm_sha256']
        scores.extend(rows)
        fits.extend(fit_rows)
        records.append(dict(**evidence, warm=checkpoint, stream_sha256=stream, data_file_sha256=item['sha'],
                            seconds=perf_counter() - tick))
        print(world, 'probe complete', flush=True)
    report.write_csv(out / 'accuracy.csv', scores)
    report.write_csv(out / 'fits.csv', fits)
    for archive in (warm, corpus):
        archive.verify()
    for path, digest in hashes.items():
        assert u.sha(Path(path)) == u.sha(out / 'src' / Path(path).name) == digest
    u.check_files(out, receipts)
    inputs = dict(warm=warm.identity(), data=corpus.identity())
    u.save(out / 'inputs.json', inputs)
    u.seal(out, dict(id=u.registry_id('analysis/' + args.tag), kind='v5_qk_match_probe', settings=settings,
                     inputs=inputs, sources=hashes, access_sha256=receipts, records=records,
                     elapsed_seconds=perf_counter() - started))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--warm-run', required=True)
    parser.add_argument('--warm-label', required=True)
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
