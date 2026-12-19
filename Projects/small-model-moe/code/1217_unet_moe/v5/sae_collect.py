"""Collect finite-update transfer data from independent DCLM documents."""
import argparse
from dataclasses import fields
import importlib
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sae_step
from pair_response import choose_pair, responses

SPLITS = {'fit': ('dev', 0, 4096), 'source': ('eval', 2048, 5120),
          'target': ('eval', 5120, 8192)}
CONFIG_FIELDS = {'lm', 'seed', 'hook', 'm', 'n', 'draw', 'groups', 'etas'}
FIRST_POS = 16
WIDTH = 1024
BATCH = 32


def identity(row, entry):
    return (entry['text'].tobytes(), entry['tokens'].tobytes(),
            (entry['shard'].item(), entry['line'].item()), row.tobytes())


def disjoint_documents(train, train_index, pools):
    """Retain the first eligible row by fit, source, target and original line order."""
    seen = tuple(set() for _ in range(4))
    for row, entry in zip(train, train_index, strict=True):
        for key, keys in zip(identity(row, entry), seen, strict=True):
            keys.add(key)
    kept, audit = {}, {}
    prior = tuple(keys.copy() for keys in seen)
    for split, (rows, index) in pools.items():
        eligible = []
        overlap = np.zeros(4, dtype=np.int64)
        train_overlap = 0
        for i, (row, entry) in enumerate(zip(rows, index, strict=True)):
            keys = identity(row, entry)
            hits = [key in known for key, known in zip(keys, seen, strict=True)]
            if any(hits):
                overlap += hits
                train_overlap += any(key in known for key, known in zip(keys, prior, strict=True))
                continue
            eligible.append(i)
            for key, known in zip(keys, seen, strict=True):
                known.add(key)
        kept[split] = np.asarray(eligible, dtype=np.int64)
        audit[split] = dict(input=len(rows), retained=len(eligible), excluded=len(rows) - len(eligible),
                            train_overlap=train_overlap, matches=dict(zip(
                                ('text', 'tokens', 'shard_line', 'row'), overlap.tolist(), strict=True)))
    return kept, audit


@torch.no_grad()
def scan(stepper, sae, rows, hook, batch_size=BATCH):
    """Keep only sparse codes at eligible positions, using the native early layers."""
    model = stepper.model
    layer_number = {'F': 0, 'G': 1}[hook]
    indices, values = [], []
    with sae_step._fp32(stepper.device):
        for begin in range(0, len(rows), batch_size):
            prefix = torch.as_tensor(rows[begin:begin + batch_size, :-1].astype(np.int64),
                                     device=stepper.device)
            length = prefix.shape[1]
            rotary = model._rope_cos[:length], model._rope_sin[:length]
            h = model.tok_emb(prefix)
            for number in range(layer_number + 1):
                local = model._local[:length, :length] if number == 0 and model.first_window else None
                phase = rotary if model.rotary_layers[number] == 'r' else None
                h = model.layers[number](h, model.topk, None, local_mask=local, rotary=phase)[0]
            idx, val = sae.encode(model.layers[-1].norm1(h[:, FIRST_POS:]))
            indices.append(idx.cpu().numpy().astype(np.uint16))
            values.append(val.cpu().numpy())
    idx, val = np.concatenate(indices), np.concatenate(values)
    assert np.isfinite(val).all()
    return idx, val


def document_frequency(idx, values, width):
    docs, positions, slots = np.nonzero(values[..., :4] > 0)
    ids = idx[docs, positions, slots].astype(np.int64)
    return np.bincount(np.unique(docs * width + ids) % width, minlength=width)


def select_features(frequency, count, first=17, last=272):
    order = np.lexsort((np.arange(len(frequency)), -frequency))
    rank = np.rint(np.linspace(first, last, count)).astype(np.int64)
    return order[rank - 1], rank


def sample_positions(idx, val, features, frequency, n, rng, split):
    """Sample distinct documents, then one positive Top-4 position per document."""
    selected = np.empty((len(features), n, 2), dtype=np.int64)
    strengths = np.empty((len(features), n), dtype=np.float32)
    used = np.zeros(len(idx), dtype=bool)
    lookup = {feature: i for i, feature in enumerate(features)}
    by_feature = [[] for _ in features]
    doc, pos, slot = np.nonzero(val[..., :4] > 0)
    for d, p, s, feature in zip(doc, pos, slot, idx[doc, pos, slot], strict=True):
        if feature in lookup:
            by_feature[lookup[feature]].append((d, p, s))
    for i in np.lexsort((features, frequency[features])):
        entries = np.asarray(by_feature[i], dtype=np.int64).reshape(-1, 3)
        entries = entries[~used[entries[:, 0]]]
        docs, starts, counts = np.unique(entries[:, 0], return_index=True, return_counts=True)
        assert len(docs) >= n, (split, int(features[i]), len(docs), n)
        chosen = rng.choice(len(docs), n, replace=False)
        picks = entries[starts[chosen] + rng.integers(counts[chosen])]
        d, p, s = picks.T
        used[d] = True
        selected[i, :, 0] = d
        selected[i, :, 1] = p + FIRST_POS
        strengths[i] = val[d, p, s]
    return selected.reshape(-1, 2), strengths.reshape(-1)


def cooccurrence(idx, val, features, width):
    """Count positive Top-16 coactivation per position over all eligible dev rows."""
    lookup = np.full(width, -1, dtype=np.int64)
    lookup[features] = np.arange(len(features))
    gram = np.zeros((len(features), len(features)), dtype=np.int64)
    for start in range(0, len(idx), BATCH):
        ids = lookup[idx[start:start + BATCH].reshape(-1, idx.shape[-1])]
        values = val[start:start + BATCH].reshape(ids.shape)
        row, slot = np.nonzero((ids >= 0) & (values > 0))
        active = np.zeros((len(ids), len(features)), dtype=np.float64)
        active[row, ids[row, slot]] = 1
        gram += (active.T @ active).astype(np.int64)
    return gram, idx.shape[0] * idx.shape[1]


def merge_cache(parts):
    columns = []
    for field in fields(sae_step.Cache):
        values = [getattr(part, field.name) for part in parts]
        columns.append(None if values[0] is None else torch.cat(values))
    return sae_step.Cache(*columns)


def _array(tensor):
    return tensor.detach().cpu().numpy()


def selected_split(stepper, sae, random, rows, index, line, picks, strengths, features, n, hook,
                   counts, buckets, *, pairs):
    doc, pos = picks.T
    tokens = rows[doc].astype(np.int64)
    feature = np.repeat(features, n)
    offsets = np.arange(len(doc))
    current, target = tokens[offsets, pos], tokens[offsets, pos + 1]
    earlier = np.arange(tokens.shape[1])[None, :] < pos[:, None]
    repeated = ((tokens == current[:, None]) & earlier).any(1)
    target_seen = ((tokens == target[:, None]) & (np.arange(tokens.shape[1])[None, :] <= pos[:, None])).any(1)
    arrays = dict(feature=feature, sample=np.tile(np.arange(n), len(features)), line=line[doc], index=index[doc],
                  pos=pos, activation=strengths, token=current, target=target, token_count=counts[current],
                  target_count=counts[target], token_bucket=buckets[current], target_bucket=buckets[target],
                  token_repeated=repeated, target_in_prefix=target_seen)
    chunks, caches = [], []
    for start in range(0, len(tokens), BATCH):
        block = slice(start, start + BATCH)
        words = torch.as_tensor(tokens[block], device=stepper.device)
        p = torch.as_tensor(pos[block], device=stepper.device)
        cache = stepper.cache(words, p)
        caches.append(cache)
        read = stepper.read(cache)
        with torch.no_grad(), sae_step._fp32(stepper.device):
            h = getattr(cache, hook)
            ids, values = sae.encode(h)
            random_ids, random_values = random.encode(h)
            ids_selected = torch.as_tensor(feature[block], device=h.device)
            # Recompute the day's selected feature independently of Top-K tie order.
            exact = ((h - sae.b_dec) * sae.encoder[ids_selected]).sum(-1) + sae.b_enc[ids_selected]
            scanned = torch.as_tensor(strengths[block], device=h.device)
            torch.testing.assert_close(exact, scanned, atol=1e-5, rtol=2e-5)
            edge = values[:, 3]
            assert ((exact > 0) & (exact >= edge - (1e-5 + 2e-5 * edge.abs()))).all()
            row = {name: read[name] for name in ('X', 'scores', 'pair', 'nll', 'margin')}
            row.update(F=cache.F, G=cache.G, sae_idx=ids, sae_values=values, random_idx=random_ids,
                       random_values=random_values, activation_check=exact)
            if pairs:
                losses, pair = responses(stepper.model, read['h'], read['X'], read['scores'], cache.target)
                torch.testing.assert_close(pair, read['pair'], atol=0, rtol=0)
                torch.testing.assert_close(losses.gather(1, pair[:, None]).squeeze(1), read['nll'],
                                           atol=3e-5, rtol=2e-6)
                row['pair_nll'] = losses
        chunks.append({key: _array(value) for key, value in row.items()})
    arrays.update({key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]})
    return arrays, merge_cache(caches), tokens


def calibrate(stepper, cache, words, groups):
    """Compare at least eight fit positions to the full FP32 model and its gradients."""
    model = stepper.model
    b = torch.arange(len(cache), device=stepper.device)
    names = {group: [name.removeprefix('last.') for name in stepper.groups[group]] for group in groups}
    last = model.layers[-1]
    result = stepper.read(cache)
    with torch.no_grad(), sae_step._fp32(stepper.device):
        trace = model(words[:, :-1], trace=True)
        logits = trace['logits'][b, cache.pos]
        scores = trace['scores'][b, cache.pos, -1]
        losses = F.cross_entropy(logits, cache.target, reduction='none')
        pairs = choose_pair(scores)
        metrics = dict(samples=len(cache), pair_mismatch=int((pairs != result['pair']).sum()),
                       max_logit_error=float((logits - result['logits']).abs().max()),
                       max_nll_error=float((losses - result['nll']).abs().max()),
                       min_native_margin=float((scores.sort(descending=True).values[:, 1:3].diff().abs()).min()),
                       gradients={})
        passed = bool(torch.allclose(result['logits'], logits, atol=1e-4, rtol=3e-5)
                      and torch.allclose(result['nll'], losses, atol=1e-4, rtol=3e-5)
                      and metrics['pair_mismatch'] == 0)
    del trace, logits
    for group, group_names in names.items():
        full_names = ['layers.2.' + name for name in group_names]
        leaves = {full: last.get_parameter(name).detach().requires_grad_()
                  for full, name in zip(full_names, group_names, strict=True)}
        with torch.enable_grad(), sae_step._fp32(stepper.device):
            original = torch.func.functional_call(model, leaves, (words[:, :-1],))['logits'][b, cache.pos]
            grad = torch.autograd.grad(F.cross_entropy(original, cache.target), tuple(leaves.values()))
        measured = stepper.gradient(cache, group)
        reconstructed = tuple(value * measured.grad_norm for value in measured.values)
        norm = sae_step._norm(grad)
        error = sae_step._norm(a - b for a, b in zip(grad, reconstructed, strict=True))
        close = bool(error <= 1e-7 + 5e-4 * norm)
        metrics['gradients'][group] = dict(norm=float(norm), error=float(error), passed=close)
        passed &= close
    return dict(metrics, passed=passed)


def feature_gradients(stepper, cache, group, m, n):
    return tuple(stepper.gradient(cache[i * n:(i + 1) * n], group, batch_size=BATCH) for i in range(m))


def measure_group(stepper, fit, source, target, group, m, n, etas):
    fit_directions = feature_gradients(stepper, fit, group, m, n)
    fit_norm = torch.stack([d.grad_norm for d in fit_directions])
    with sae_step._fp32(stepper.device):
        matrix = torch.stack([torch.cat([part.flatten() for part in d.values]) for d in fit_directions])
        cosine = matrix @ matrix.T
    del matrix, fit_directions
    directions = feature_gradients(stepper, source, group, m, n)
    results = stepper.sweep(target, directions, etas, batch_size=BATCH)
    self_gain = torch.stack([
        stepper.sweep(source[i * n:(i + 1) * n], (direction,), etas, batch_size=BATCH)['improvement'][0]
        for i, direction in enumerate(directions)
    ])
    parameters = tuple(stepper._parameters(group).values())
    return dict(**{name: _array(value) for name, value in results.items()},
                fit_grad_norm=_array(fit_norm), fit_cosine=_array(cosine),
                source_grad_norm=_array(torch.stack([d.grad_norm for d in directions])),
                source_self_improvement=_array(self_gain), parameter_count=sum(p.numel() for p in parameters),
                parameter_norm=_array(sae_step._norm(parameters)), parameter_names=np.asarray(stepper.groups[group]),
                etas=np.asarray(etas))


ORIGINAL_CORPUS = 'inputs/dclm'
EXTRA_CORPUS = 'inputs/dclm_extra'
EXTRA_CORPUS_ID = 'um1217_inputs_dclm_extra'
EXTRA_CORPUS_SHA256 = '6a097a169e9eddc83bc9049de8e84eb97f8552f131e337cfdb4fe0a5f013d46b'
EXTRA_TRAIN = (205666, 254818)
EXTRA_DEV = (254818, 271202)
EXTRA_VALIDATION = (271202, 303970)


def corpus_path(cfg):
    if 'corpus' not in cfg:
        return ORIGINAL_CORPUS
    assert cfg['corpus'] == 'dclm_extra', 'invalid V06 corpus'
    return EXTRA_CORPUS


def validate_corpus(cfg):
    if corpus_path(cfg) == EXTRA_CORPUS:
        train_start, test_start = cfg['train_start'], cfg['test_start']
        train_stop = train_start + cfg['batch'] * (cfg['mix'] + cfg['review'])
        test_stop = test_start + cfg['test_rows']
        assert EXTRA_TRAIN[0] <= train_start < train_stop <= EXTRA_TRAIN[1], 'outside continuation training split'
        assert any(lo <= test_start < test_stop <= hi for lo, hi in (EXTRA_DEV, EXTRA_VALIDATION)), (
            'test must fit within development or locked validation')


def corpus_reserved_end(cfg, original_end):
    return EXTRA_TRAIN[0] if corpus_path(cfg) == EXTRA_CORPUS else original_end


def verify_extra_manifest(manifest, digest):
    assert digest == EXTRA_CORPUS_SHA256, 'wrong dclm_extra manifest SHA256'
    assert (manifest['id'], manifest['kind']) == (EXTRA_CORPUS_ID, 'natural')
    expected = {'original_train': (0, EXTRA_TRAIN[0]),
                'fresh_train': (EXTRA_TRAIN[0], EXTRA_DEV[1]), 'fresh_test': EXTRA_VALIDATION}
    ranges = manifest['ranges']
    assert ranges.keys() == expected.keys()
    assert {name: (item['start'], item['stop']) for name, item in ranges.items()} == expected


def bind_run_corpus(u, cfg, inputs):
    """Bind the declared corpus to the run's sealed input ledger."""
    path = corpus_path(cfg)
    if path == EXTRA_CORPUS:
        validate_corpus(cfg)
        root = u.ROOT / path
        assert str(u.ROOT / ORIGINAL_CORPUS) not in inputs, 'mixed corpus identities'
        assert str(root) in inputs, 'missing declared dclm_extra input'
        assert inputs[str(root)]['manifest_sha256'] == EXTRA_CORPUS_SHA256, 'wrong dclm_extra manifest SHA256'
        return root
    assert str(u.ROOT / EXTRA_CORPUS) not in inputs, 'dclm_extra input requires explicit corpus'
    return u.ROOT / path


def assets(u, cfg, out):
    """Bind every consumed input file to its owning sealed manifest."""
    root = u.ROOT
    corpus = corpus_path(cfg)
    dclm = root / corpus
    n10 = root / 'remote/n10e/results'
    n11 = root / 'remote/n11a/results'
    identity_log = {}

    def checked(root, names):
        manifest_path = root / 'manifest.json'
        manifest = u.read(manifest_path)
        files = {name: manifest['files'][name] for name in names}
        u.check_files(root, files)
        digest = u.sha(manifest_path)
        if corpus == EXTRA_CORPUS and root == dclm:
            verify_extra_manifest(manifest, digest)
        entry = identity_log.setdefault(str(root), dict(manifest_sha256=digest, files={}))
        entry['files'].update(files)

    checked(dclm, [f'{split}{suffix}.npy' for split in ('train', 'dev', 'eval') for suffix in ('', '_index')]
            + ['counts.npy', 'groups.npy'])
    lm_dir = n11 / 'train' / cfg['lm']
    source_path = lm_dir / 'source.json'
    sae_dir = lm_dir / f"s{cfg['seed']}" / cfg['hook']
    checked(n11, [str(path.relative_to(n11)) for path in (source_path, *(sae_dir / f for f in
                                                                        ('final.pt', 'config.json', 'metrics.json')))])
    model = u.read(source_path)['model']
    model_dir = root / model['root']
    wanted = sorted(set(model['hashes']) | {'config.json', 'metrics.json', 'final.pt'})
    checked(n10, [str((model_dir / name).relative_to(n10)) for name in wanted])
    u.save(out / 'inputs.json', identity_log)
    return dclm, sae_dir, model, identity_log


def run(tag, config_path):
    import universal as u
    import engine
    import probe_capture
    from topk_sae import TopKSAE

    started = time.monotonic()
    cfg = u.read(config_path)
    assert cfg.keys() == CONFIG_FIELDS
    assert Path(tag).name == tag and tag not in ('', '.', '..')
    assert cfg['hook'] in ('F', 'G') and 1 <= cfg['m'] <= 256 and cfg['n'] > 0
    assert cfg['groups'] and len(set(cfg['groups'])) == len(cfg['groups']) and set(cfg['groups']) <= sae_step.GROUPS.keys()
    assert cfg['etas'] and all(np.isfinite(eta) and eta >= 0 for eta in cfg['etas'])
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    u.save(out / 'config.json', cfg)
    src = out / 'src'
    src.mkdir()
    modules = ('universal', 'util', 'engine', 'per_layer', 'pyramid', 'probe_capture', 'pair_response',
               'topk_sae', 'sae_step', 'joint_query', 'phase_layout')
    paths = [Path(__file__), *(Path(importlib.import_module(name).__file__) for name in modules)]
    sources = {str(path.resolve()): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == sources[str(path.resolve())]
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    u.save(out / 'environment.json', dict(argv=sys.argv, python=sys.version, torch=str(torch.__version__),
           cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), numpy=np.__version__,
           cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], sources=sources))
    dclm, sae_dir, model_spec, inputs = assets(u, cfg, out)
    model = probe_capture.load_model(model_spec)
    fingerprint = engine.fingerprint(model)
    u.save(out / 'model.json', dict(source=model_spec, fingerprint=fingerprint))
    stepper = sae_step.Stepper(model)
    saved = torch.load(sae_dir / 'final.pt', map_location='cpu', weights_only=False)
    assert saved['config'] == u.read(sae_dir / 'config.json')
    assert u.read(sae_dir / 'metrics.json')['checkpoint'] == u.sha(sae_dir / 'final.pt')
    provenance = saved['config']['provenance']
    assert provenance['source'] == model_spec and provenance['hook'] == cfg['hook']
    assert saved['config']['seed'] == cfg['seed']
    sae = TopKSAE(256, WIDTH, 16)
    sae.load_state_dict(saved['model'], strict=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg['seed'])
        random = TopKSAE(256, WIDTH, 16, sae.b_dec)
    sae = sae.to(stepper.device).eval().requires_grad_(False)
    random = random.to(stepper.device).eval().requires_grad_(False)
    del saved

    def array(name):
        return np.load(dclm / (name + '.npy'), mmap_mode='r', allow_pickle=False)

    counts, buckets = array('counts'), array('groups')
    assert counts.shape == buckets.shape == (8192,)
    train, train_index = array('train')[:65536], array('train_index')[:65536]
    assert train.shape == (65536, 257) and len(train_index) == len(train)
    pools = {split: (array(panel)[lo:hi], array(panel + '_index')[lo:hi])
             for split, (panel, lo, hi) in SPLITS.items()}
    for split, (rows, index) in pools.items():
        _, lo, hi = SPLITS[split]
        assert rows.shape == (hi - lo, 257) and rows.dtype == np.uint16 and len(index) == len(rows)
    kept, audit = disjoint_documents(train, train_index, pools)
    u.save(out / 'exclusions.json', audit)
    del train, train_index

    caches = {}
    for number, (split, (rows, index)) in enumerate(pools.items()):
        retained = kept[split]
        rows, index = rows[retained], index[retained]
        idx, val = scan(stepper, sae, rows, cfg['hook'])
        if split == 'fit':
            frequency = document_frequency(idx, val, WIDTH)
            features, rank = select_features(frequency, cfg['m'])
            gram, position_count = cooccurrence(idx, val, features, WIDTH)
            np.savez(out / 'meta.npz', feature=features, rank=rank, dev_document_frequency=frequency,
                     dev_document_count=len(rows), dev_position_count=position_count, dev_top16_gram=gram,
                     encoder=_array(sae.encoder), decoder=_array(sae.decoder), b_dec=_array(sae.b_dec),
                     b_enc=_array(sae.b_enc), random_encoder=_array(random.encoder),
                     random_decoder=_array(random.decoder), m=cfg['m'], n=cfg['n'], first_pos=FIRST_POS)
        rng = np.random.default_rng(np.random.SeedSequence([cfg['draw'], number]))
        picks, strengths = sample_positions(idx, val, features, frequency, cfg['n'], rng, split)
        del idx, val
        arrays, caches[split], words = selected_split(
            stepper, sae, random, rows, index, retained + SPLITS[split][1], picks, strengths,
            features, cfg['n'], cfg['hook'], counts, buckets, pairs=split == 'fit')
        np.savez(out / (split + '.npz'), **arrays)
        if split == 'fit':
            take = np.rint(np.linspace(0, len(words) - 1, 12)).astype(np.int64)
            assert len(np.unique(take)) >= 8
            select = torch.as_tensor(take, device=stepper.device)
            report = calibrate(stepper, caches[split][select], torch.as_tensor(words[take], device=stepper.device),
                               cfg['groups'])
            u.save(out / 'calibration.json', dict(report, fit_indices=take.tolist()))
            assert report['passed'], report
        del arrays, words

    timings = {}
    for group in cfg['groups']:
        begin = time.monotonic()
        result = measure_group(stepper, caches['fit'], caches['source'], caches['target'], group,
                               cfg['m'], cfg['n'], cfg['etas'])
        np.savez(out / (group + '.npz'), **result)
        timings[group] = time.monotonic() - begin
        print(group, timings[group], flush=True)
    del caches
    assert engine.fingerprint(model) == fingerprint
    u.save(out / 'finish.json', dict(seconds=time.monotonic() - started, group_seconds=timings,
           peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
           fingerprint=fingerprint))
    u.save(out / 'schema.json', dict(
        sample_order='feature-major, then sampled document', line='zero-based row within original DCLM dev or eval NPY',
        model_features='F and G are the final norm1 applied to early-layer outputs, X is the final norm2 output',
        cooccurrence='Integer position Gram across positive dev Top-16, diagonal marginals use dev_position_count',
        fit_cosine='Float32 cosine of unit fit gradients, zero directions have zero dot products',
        split_arrays='Leading axis [m*n]; activations, states, scores, NLL and SAE values float32; IDs are integer',
        pair_nll='Fit only, float32 [m*n,6], pair_response.PAIRS order',
        group_arrays='improvement, pair, switched, margin [m,eta,m*n]; applied_norm [m,eta]; before and baseline fields [m*n]',
        source_self_improvement='Float32 [m,eta,n], evaluating each direction on its own source documents',
        repeated='token_repeated checks positions strictly before pos; target_in_prefix checks through pos'))
    u.seal(out, dict(kind='v5_sae_step_transfer', config=cfg, inputs=inputs, fingerprint=fingerprint))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('config', type=Path)
    args = cli.parse_args()
    run(args.tag, args.config)
