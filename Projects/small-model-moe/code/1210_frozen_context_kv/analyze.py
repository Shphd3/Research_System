"""Measure frozen layer readouts and causal K/V pooling on M2D2 N8."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from native import NativeForward, load_model, pooled_attention, repeated_block_mean


BASE = Path('/data/250010109/model_cache/Qwen3-0.6B-Base-official')
PANEL = Path('/data/250010109/MoE_Router/experiments/20260920_sae_representation_21b_audit/data/N8_v1')
SEED = 121010
LENS_STATES = (0, 4, 14, 24, 28)
PATCH_LAYERS = (3, 13, 23)


def write_rows(path, rows):
    with path.open('w') as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _sha256(f)


def _sha256(f):
    digest = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def read_panel(path, n, rng):
    by_category = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            by_category.setdefault(row['category'], []).append(row)
    rows = [group[i] for _, group in sorted(by_category.items())
            for i in rng.choice(len(group), n, replace=False)]
    rows = [rows[i] for i in rng.permutation(len(rows))]
    assert len({row['text_sha256'] for row in rows}) == len(rows)
    return rows, np.array([row['input_ids'] for row in rows], dtype='int64')


def lexical_positions(ids, token_ids, quota, rng):
    rows, positions, labels = [], [], []
    for label, token in enumerate(token_ids):
        eligible = np.tile(np.arange(ids.shape[1]) >= 16, (len(ids), 1)) & (ids == token)
        docs = rng.permutation(np.flatnonzero(eligible.any(axis=1)))[:quota]
        for doc in docs:
            rows.append(doc)
            positions.append(rng.choice(np.flatnonzero(eligible[doc])))
            labels.append(label)
    return tuple(np.array(x) for x in (rows, positions, labels))


def lexical_targets(train, tokenizer):
    counts = np.bincount(train[:, 16:].flatten())
    return [i for i in np.argsort(-counts) if tokenizer.decode([int(i)]).strip().isascii()
            and tokenizer.decode([int(i)]).strip().isalpha()][:12]


class Moments:
    def __init__(self, dim):
        self.total = torch.zeros(dim, dtype=torch.float64, device='cuda')
        self.gram = torch.zeros((dim, dim), dtype=torch.float64, device='cuda')
        self.n = 0

    def add(self, rows):
        rows = rows.reshape(-1, rows.shape[-1]).float()
        self.gram += rows.T @ rows
        self.total += rows.sum(dim=0, dtype=torch.float64)
        self.n += len(rows)

    def report(self, centered):
        matrix = self.gram
        if centered:
            matrix = matrix - torch.outer(self.total, self.total) / self.n
        e = torch.linalg.eigvalsh(matrix).clamp_min(0).flip(0).cpu().numpy()
        shares = e / e.sum()
        return {
            'n': self.n, 'pc1_share': float(shares[0]),
            'effective_rank': float(np.exp(-(shares * np.log(shares.clip(1e-300))).sum())),
            'rank_90': int(np.searchsorted(shares.cumsum(), .9) + 1),
        }, np.sqrt(e)


def representation_comparison(x, sample, lags):
    x = x.float()
    centered = x - x[:, 16:].mean(dim=(0, 1), keepdim=True)
    statistics = []
    for data in (x, centered):
        reference = data[:, sample]
        for lag in lags:
            delayed = data[:, sample + lag]
            statistics.extend((F.cosine_similarity(reference, delayed).mean(),
                               F.cosine_similarity(reference, delayed.roll(1, dims=0)).mean()))
    return torch.stack(statistics).reshape(2, len(lags), 2).cpu().numpy()


def ridge_predict(train, target, test, classes):
    train = torch.as_tensor(np.asarray(train), device='cuda', dtype=torch.float32)
    test = torch.as_tensor(np.asarray(test), device='cuda', dtype=torch.float32)
    train = F.normalize(train, dim=-1)
    test = F.normalize(test, dim=-1)
    center = train.mean(0)
    train = train - center
    gram = (train.T @ train).double()
    penalty = 10 * gram.trace() / train.shape[1]
    if penalty <= 0:
        label = np.bincount(target).argmax()
        return np.full(len(test), label)
    gram.diagonal().add_(penalty)
    onehot = F.one_hot(torch.as_tensor(target, device='cuda'), classes).float()
    bias = onehot.mean(0)
    coef = torch.linalg.solve(gram, (train.T @ (onehot - bias)).double()).float()
    return ((test - center) @ coef + bias).argmax(dim=-1).cpu().numpy()


def next_nll(model, hidden, labels):
    return F.cross_entropy(model.lm_head(hidden).flatten(0, 1).float(), labels.flatten(),
                           reduction='none').view_as(labels).cpu().numpy()


def bag_of_tokens(train, train_end, target, test, test_end):
    positions = np.arange(train.shape[1])
    train_visible = positions <= np.asarray(train_end)[:, None]
    test_visible = positions <= np.asarray(test_end)[:, None]
    vocabulary = max(train.max(), test.max()) + 1
    counts = np.stack([
        np.bincount(train[(target == label)[:, None] & train_visible], minlength=vocabulary) + .1
        for label in range(target.max() + 1)
    ])
    logp = np.log(counts / counts.sum(1, keepdims=True))
    return (logp[:, test] * test_visible).sum(-1).argmax(0)


def bootstrap_rows(values, rng):
    draws = rng.integers(len(values), size=(2000, len(values)))
    return float(values.mean()), *map(float, np.quantile(values[draws].mean(axis=1), [.025, .975]))


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    rng = np.random.default_rng(SEED)
    tokenizer_path = args.model / 'tokenizer.json'
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    manifest = json.loads((args.panel / 'manifest.json').read_text())
    assert sha256(tokenizer_path) == manifest['tokenizer_json_sha256'], 'N8 tokenizer identity changed'
    train_rows, train = read_panel(args.panel / 'fit.jsonl', args.fit, rng)
    test_rows, test = read_panel(args.panel / 'test.jsonl', args.test, rng)
    assert not {row['text_sha256'] for row in train_rows} & {row['text_sha256'] for row in test_rows}
    assert train.shape[1] == test.shape[1] == 256
    write_rows(args.output / 'natural_records.csv', [
        {k: row[k] for k in ('sample_id', 'source_group_id', 'category', 'split', 'text_sha256')}
        for row in train_rows + test_rows
    ])
    topic_labels = sorted({row['category'] for row in train_rows})
    broad_labels = sorted({label.split('.')[0] for label in topic_labels})
    token_ids = lexical_targets(train, tokenizer)
    the = tokenizer.encode(' the', add_special_tokens=False).ids[0]
    states = len(LENS_STATES)  # only the final LM head replay uses this subset
    model, implementation = load_model(args.model)
    config = model.config
    layers = config.num_hidden_layers
    d_kv = config.num_key_value_heads * config.head_dim
    scale = config.head_dim ** -.5
    modes = ('K', 'V', 'KV')
    qpos = torch.tensor([63, 127, 191, 255], device='cuda')
    lens_pos = torch.arange(119, 248, 8, device='cuda')
    sample = torch.arange(16, 128, 4, device='cuda')
    lags = (1, 8, 32, 128)
    moments = {kind: [Moments(dim) for _ in range(count)] for kind, dim, count in (
        ('H', config.hidden_size, layers + 1), ('H_no_first', config.hidden_size, layers + 1),
        ('K_rotary', d_kv, layers), ('V', d_kv, layers),
    )}
    geometry_batches = {'H': [], 'K': [], 'V': []}
    attn_statistics = []
    patch_rows = []
    lens_rows = []
    probe_rows = []
    patch_data = {}
    feature = {}
    targets = {}
    topic_prefixes = {}
    parity = []
    with NativeForward(model, implementation, capture_hidden=True) as reader:
        for split, ids, records, quota in (('fit', train, train_rows, args.fit),
                                         ('test', test, test_rows, args.test)):
            lex_doc, lex_pos, lex_label = lexical_positions(ids, token_ids, quota, rng)
            # A second topic probe fixes the currently observed token to " the".
            the_pos = np.argmin(np.where((ids == the) & (np.arange(256) >= 64),
                                         np.abs(np.arange(256) - 160), 1000), axis=1)
            has_the = the_pos >= 64
            topic_prefixes[split] = {
                'early': (ids, np.full(len(ids), 31)), 'late': (ids, np.full(len(ids), 223)),
                'fixed_the': (ids[has_the], the_pos[has_the]),
            }
            narrow = np.array([topic_labels.index(a['category']) for a in records])
            broad = np.array([broad_labels.index(a['category'].split('.')[0]) for a in records])
            targets[split] = {'lexical': lex_label}
            for name, subset in (('early', slice(None)), ('late', slice(None)), ('fixed_the', has_the)):
                targets[split][f'category_{name}'] = narrow[subset]
                targets[split][f'field_{name}'] = broad[subset]
            feature[split] = {name: [[] for _ in range(layers + 1)] for name in (
                'lexical', 'early', 'late', 'fixed_the',
            )}
            reader.capture_qkv = split == 'test'
            for s in range(0, len(ids), args.batch):
                e = min(s + args.batch, len(ids))
                selected = (lex_doc >= s) & (lex_doc < e)
                if s == 0:
                    # Batch traversal changes the order of the sampled token readout.
                    lex_order = np.argsort(lex_doc // args.batch, kind='stable')
                    targets[split]['lexical'] = lex_label[lex_order]
                batch = torch.as_tensor(ids[s:e], device='cuda')
                final = reader.forward(batch)
                h_sims = []
                for layer, h in reader.hidden.items():
                    feature[split]['lexical'][layer].append(h[lex_doc[selected] - s, lex_pos[selected]].float().cpu().numpy())
                    feature[split]['early'][layer].append(h[:, 31].float().cpu().numpy())
                    feature[split]['late'][layer].append(h[:, 223].float().cpu().numpy())
                    ix = np.flatnonzero(has_the[s:e])
                    feature[split]['fixed_the'][layer].append(h[ix, the_pos[s:e][ix]].float().cpu().numpy())
                    if split == 'test':
                        reduce = h[:, ::16]
                        moments['H'][layer].add(reduce)
                        moments['H_no_first'][layer].add(reduce[:, 1:])
                        h_sims.append(representation_comparison(h, sample, lags))
                if split == 'fit':
                    continue
                geometry_batches['H'].append((e - s, np.stack(h_sims)))
                for kind in ('K', 'V'):
                    geometry_batches[kind].append((e - s, np.stack([
                        representation_comparison(reader.qkv[layer][1 if kind == 'K' else 2]
                                                  .transpose(1, 2).flatten(2), sample, lags)
                        for layer in range(layers)
                    ])))
                layer_rows = []
                for layer, (q, k, v) in reader.qkv.items():
                    for name, data in (('K_rotary', k), ('V', v)):
                        moments[name][layer].add(data[:, :, ::16].transpose(1, 2).flatten(2))
                    pre = reader.pre_keys[layer]
                    baseline, p = pooled_attention(q, k, v, pre, reader.rope, qpos, 1, '', scale)
                    energy = baseline.square().sum()
                    source = torch.arange(batch.shape[1], device=q.device)
                    entropy = -(p * p.clamp_min(1e-30).log()).sum(dim=-1)
                    remote = (p * (source < qpos[:, None] - 31)).sum(dim=-1)
                    for size in (2, 4, 8):
                        slot = source >= 8
                        errors = []
                        for value in (pre, v):
                            actual = value[:, :, slot].float()
                            shared = repeated_block_mean(value, size)[:, :, slot]
                            errors.extend(((actual - shared).square().sum().item(), actual.square().sum().item()))
                        for mode in modes:
                            approx, _ = pooled_attention(q, k, v, pre, reader.rope, qpos, size, mode, scale)
                            layer_rows.append((layer, size, mode, (approx - baseline).square().sum().item(),
                                               energy.item(), entropy.sum().item(), remote.sum().item(),
                                               entropy.numel(), *errors))
                attn_statistics.extend(layer_rows)
                if s < args.patch * len(topic_labels):
                    labels = batch[:, lens_pos + 1]
                    for h in LENS_STATES:
                        hidden = final if h == layers else model.model.norm(reader.hidden[h][:, lens_pos])
                        if h == layers:
                            hidden = final[:, lens_pos]
                        lens_rows.append((h, next_nll(model, hidden, labels)))
                if (s // args.batch) % 8 == 0:
                    print(f'M2D2 test {e}/{len(ids)}: layer and pooling profile', flush=True)

        # Final-NLL interventions on a category-balanced evaluation subset.
        chosen = [i for label in topic_labels for i in
                  [j for j, record in enumerate(test_rows) if record['category'] == label][:args.patch]]
        reader.capture_hidden = False
        reader.capture_qkv = False
        for s in range(0, len(chosen), args.batch):
            batch = torch.as_tensor(test[chosen[s:s + args.batch]], device='cuda')
            reference = reader.forward(batch)
            labels = batch[:, lens_pos + 1]
            native = next_nll(model, reference[:, lens_pos], labels)
            for layer in PATCH_LAYERS:
                for size, mode in ((1, 'KV'), *((4, mode) for mode in modes)):
                    reader.patch = layer, size, mode
                    changed = reader.forward(batch)
                    measured = next_nll(model, changed[:, lens_pos], labels)
                    delta = (measured - native).mean(axis=1)
                    patch_data.setdefault((layer, size, mode), []).append(delta)
                    if size == 1:
                        parity.append(torch.linalg.vector_norm(changed.float() - reference.float()).item()
                                      / torch.linalg.vector_norm(reference.float()).item())
            reader.patch = None
        if max(parity) > .03:
            raise ValueError(f'Uncompressed replay differs from SDPA: {max(parity)}')

    for (layer, size, mode), deltas in patch_data.items():
        values = np.concatenate(deltas)
        mean, lo, hi = bootstrap_rows(values, rng)
        replay = np.concatenate(patch_data[layer, 1, 'KV'])
        matched, matched_lo, matched_hi = bootstrap_rows(values - replay, rng)
        patch_rows.append(dict(layer=layer, block_width=size, mode=mode, records=len(values),
                               targets=len(values) * len(lens_pos), delta_nll=mean, lo=lo, hi=hi,
                               delta_vs_replay=matched, replay_lo=matched_lo, replay_hi=matched_hi))
    write_rows(args.output / 'frozen_nll.csv', patch_rows)
    np.savez_compressed(args.output / 'frozen_nll_by_record.npz', sample_ids=[test_rows[i]['sample_id'] for i in chosen],
                        **{f'L{layer}_B{b}_{mode}': np.concatenate(parts)
                           for (layer, b, mode), parts in patch_data.items()})
    assert len(lens_rows) % states == 0
    write_rows(args.output / 'logit_lens.csv', [dict(
        state=i, targets=sum(a.size for h, a in lens_rows if h == i),
        nll=float(np.concatenate([a.flatten() for h, a in lens_rows if h == i]).mean()),
    ) for i in LENS_STATES])

    spectra, spec_rows = {}, []
    for name, states in moments.items():
        for layer, entry in enumerate(states):
            for centered in (False, True):
                row, spectrum = entry.report(centered)
                spec_rows.append(dict(kind=name, level=layer, centered=int(centered), **row))
                spectra[f'{name}_{layer}_{int(centered)}'] = spectrum
    write_rows(args.output / 'spectrum_summary.csv', spec_rows)
    np.savez_compressed(args.output / 'singular_values.npz', **spectra)

    sim_rows = []
    for kind, batches in geometry_batches.items():
        value = np.average(np.stack([array for _, array in batches]), axis=0, weights=[n for n, _ in batches])
        for layer, row in enumerate(value):
            for centered, stat in enumerate(row):
                for distance, values in zip(lags, stat):
                    sim_rows.append(dict(kind=kind, level=layer, centered=centered, distance=distance,
                                         within=float(values[0]), cross_record=float(values[1])))
    write_rows(args.output / 'position_similarity.csv', sim_rows)

    kv_groups = {}
    for layer, size, mode, *values in attn_statistics:
        kv_groups.setdefault((layer, size, mode), []).append(values)
    kv_rows = []
    for (layer, size, mode), rows in kv_groups.items():
        err, energy, ent, remote, n, k_err, k_en, v_err, v_en = np.sum(rows, axis=0)
        kv_rows.append(dict(layer=layer, block_width=size, mode=mode, head_queries=int(n),
                            relative_output_rmse=float(np.sqrt(err / energy)), avg_entropy=float(ent / n),
                            far_mass=float(remote / n), key_block_rmse=float(np.sqrt(k_err / k_en)),
                            value_block_rmse=float(np.sqrt(v_err / v_en))))
    write_rows(args.output / 'kv_pooling.csv', kv_rows)

    for split in feature:
        for name, layers_data in feature[split].items():
            feature[split][name] = [np.concatenate(batches) for batches in layers_data]
    for task, y_test in targets['test'].items():
        name = task.split('_', 1)[-1]
        y_train = targets['fit'][task]
        if name in topic_prefixes['fit']:
            pred = bag_of_tokens(*topic_prefixes['fit'][name], y_train, *topic_prefixes['test'][name])
            probe_rows.append(dict(task=task, state='bag', fit=len(y_train), test=len(y_test),
                                   accuracy=float((pred == y_test).mean()),
                                   balanced_accuracy=float(np.mean([
                                       (pred[y_test == label] == label).mean() for label in np.unique(y_test)
                                   ]))))
        for layer, (tr, te) in enumerate(zip(feature['fit'][name], feature['test'][name])):
            assert len(tr) == len(y_train) and len(te) == len(y_test)
            pred = ridge_predict(tr, y_train, te, int(y_train.max() + 1))
            probe_rows.append(dict(task=task, state=layer, fit=len(tr), test=len(te),
                                   accuracy=float((pred == y_test).mean()),
                                   balanced_accuracy=float(np.mean([
                                       (pred[y_test == label] == label).mean() for label in np.unique(y_test)
                                   ]))))
    write_rows(args.output / 'readouts.csv', probe_rows)
    kernels = []
    for x in feature['test']['late']:
        x = x.astype(np.float64) - x.astype(np.float64).mean(0)
        k = (x @ x.T).ravel()
        kernels.append(k / np.linalg.norm(k))
    kernels = np.stack(kernels)
    np.savetxt(args.output / 'linear_cka_at_223.csv', kernels @ kernels.T, delimiter=',')
    info = dict(model=str(args.model), model_sha256=sha256(args.model / 'model.safetensors'),
                tokenizer_sha256=sha256(tokenizer_path), torch=torch.__version__,
                transformers=__import__('transformers').__version__, gpu=torch.cuda.get_device_name(),
                n_fit=len(train), n_test=len(test), n_context=256, seed=SEED, batch=args.batch,
                patch_layers=PATCH_LAYERS, patch_records=len(chosen), padding_tokens=0,
                max_uncompressed_replay_hidden_error=max(parity),
                lexical_tokens={int(x): tokenizer.decode([int(x)]) for x in token_ids},
                seconds=time.monotonic() - start)
    (args.output / 'natural_receipt.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, default=BASE)
    parser.add_argument('--panel', type=Path, default=PANEL)
    parser.add_argument('--fit', type=int, default=96, help='Fit records per N8 category')
    parser.add_argument('--test', type=int, default=64, help='Test records per N8 category')
    parser.add_argument('--patch', type=int, default=8, help='Patched test records per N8 category')
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)
