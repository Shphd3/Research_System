"""Build nested DCLM panels with paired native-tokenizer SAE activations."""

import argparse
import fcntl
import hashlib
import importlib.util
import io
import json
from itertools import islice
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import zstandard

from extract import CACHE, DOCS, MODEL, OUT, SAE, SAE35, SOURCE


MODEL35 = SOURCE / '1127_hier_teacher_50b/runtime/model'
OLD_SAMPLING = SOURCE / '1126_qwen_dclm_last_scaling'
SPLITS = ('build', 'replicate', 'fresh')
MEDIUM = {'build': 1536, 'replicate': 1536, 'fresh': 1200}
LARGE = {'build': 8192, 'replicate': 4096, 'fresh': 3072, 'fresh_independent': 1536}
PILOT = {'build': 768, 'replicate': 768, 'fresh': 640}
SEED = 12031204
LENGTH = 64


def sha(bytes_data):
    return hashlib.sha256(bytes_data).hexdigest()


def token_fingerprint(indices):
    return sha(np.asarray(indices, dtype='<i4').tobytes())


def write_npz(path, **kwargs):
    temp = path.with_suffix('.tmp.npz')
    np.savez(temp, **kwargs)
    temp.replace(path)


def metadata_path(path):
    return path / 'extraction_manifest.json'


def source_sha(path):
    with path.open('rb') as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(16 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def make_candidates(rows):
    samples = np.load(OLD_SAMPLING / 'split.npz')
    taken = set()
    order = np.random.default_rng(SEED)
    pools = {'build': order.permutation(samples['build']),
             'replicate': order.permutation(samples['build']),
             'fresh': order.permutation(samples['test']),
             'fresh_independent': order.permutation(
                 np.setdiff1d(np.arange(len(rows)), np.r_[samples['build'], samples['test']]))}
    candidates = {}
    for name in SPLITS:
        pilot_docs = np.load(OUT / f'input_{name}.npz')['docs']
        candidates[name] = list(map(int, pilot_docs))
        taken.update(candidates[name])
    candidates['fresh_independent'] = []
    for name, pool in pools.items():
        needed = LARGE[name] - len(candidates[name])
        margin = min(len(pool), max(needed + 384, int(needed * 1.15)))
        pick = list(islice((int(i) for i in pool if i not in taken and rows[i][2] >= LENGTH), margin))
        taken.update(pick)
        candidates[name].extend(pick)
    return candidates


def read_paired_tokens(rows, candidates, old_tokens):
    source_paths = list(map(Path, json.loads((DOCS / 'sources.json').read_text())))
    want = [{} for _ in source_paths]
    for docs in candidates.values():
        for raw_id in docs:
            source, row, *_ = rows[raw_id]
            want[source][row] = raw_id
    dclm_tokens = {}
    tokenizers = [Tokenizer.from_file(str(model / 'tokenizer.json')) for model in (MODEL, MODEL35)]
    for tokenizer in tokenizers:
        tokenizer.enable_truncation(max_length=LENGTH)
    for path, wanted in zip(source_paths, want):
        texts = {}
        limit = max(wanted)
        with path.open('rb') as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
            for line_no, line in enumerate(io.BufferedReader(stream)):
                if line_no in wanted:
                    texts[wanted[line_no]] = json.loads(line)['text']
                if line_no >= limit:
                    break
        assert len(texts) == len(wanted), (path, len(texts), len(wanted))
        by_model = [tokenizer.encode_batch(list(texts.values()), add_special_tokens=False)
                    for tokenizer in tokenizers]
        retro = np.asarray([e.ids for e in by_model[1]], dtype=np.int32)
        assert np.array_equal(old_tokens[list(texts), :LENGTH], retro), path
        dclm_tokens.update({doc: (a.ids, b.ids, sha(texts[doc].encode()))
                            for doc, a, b in zip(texts, *by_model)
                            if len(a.ids) == len(b.ids) == LENGTH})
        print('Original documents and token identities checked:', path.name, len(texts), flush=True)
    return dclm_tokens, source_paths


def prepare():
    with (DOCS / 'docs.jsonl').open() as handle:
        rows = [json.loads(l) for l in handle]
    original = np.load(DOCS / 'tokens.npy', mmap_mode='r')
    candidates = make_candidates(rows)
    tokens, sources = read_paired_tokens(rows, candidates, original)
    seen = [set() for _ in range(3)]
    selected = {}
    manifest = {}
    # Commit pilot identities before considering any extension candidates.
    for name in LARGE:
        picked = candidates[name][:PILOT.get(name, 0)]
        for doc in picked:
            a, b, raw = tokens[doc]
            hashes = (token_fingerprint(a), token_fingerprint(b), raw)
            assert not any(h in s for h, s in zip(hashes, seen))
            for h, s in zip(hashes, seen):
                s.add(h)
        selected[name] = picked.copy()
    for name, size in LARGE.items():
        for doc in candidates[name][PILOT.get(name, 0):]:
            if doc not in tokens:
                continue
            a, b, raw = tokens[doc]
            hashes = (token_fingerprint(a), token_fingerprint(b), raw)
            if any(h in s for h, s in zip(hashes, seen)):
                continue
            for h, s in zip(hashes, seen):
                s.add(h)
            selected[name].append(doc)
            if len(selected[name]) == size:
                break
        assert len(selected[name]) == size, (name, len(selected[name]), size)
        docs = np.asarray(selected[name], dtype=np.int64)
        by_model = [np.asarray([tokens[d][m] for d in docs], dtype=np.int32) for m in (0, 1)]
        if name in PILOT:
            frozen = np.load(OUT / f'input_{name}.npz')
            assert np.array_equal(frozen['docs'], docs[:PILOT[name]])
            assert np.array_equal(frozen['ids3'], by_model[0][:PILOT[name]])
        provenance = [{'doc': int(doc), 'source': int(rows[doc][0]), 'row': int(rows[doc][1]),
                       'qwen3_prefix_sha256': token_fingerprint(tokens[doc][0]),
                       'qwen35_prefix_sha256': token_fingerprint(tokens[doc][1]),
                       'text_sha256': tokens[doc][2]} for doc in docs]
        for scale, sizes in (('scale_1536', MEDIUM), ('scale_8192', LARGE)):
            if name not in sizes:
                continue
            n = sizes[name]
            dest = OUT / scale
            dest.mkdir(exist_ok=True)
            write_npz(dest / f'input_{name}.npz', docs=docs[:n], ids3=by_model[0][:n], ids35=by_model[1][:n])
            manifest.setdefault(scale, {})[name] = provenance[:n]
        print('Paired originals selected:', name, len(docs), flush=True)
    for scale, splits in manifest.items():
        dest = OUT / scale
        metadata = {'seed': SEED, 'tokens_per_document': LENGTH,
                    'sources': [{'path': str(p), 'bytes': p.stat().st_size} for p in sources],
                    'qwen3_tokenizer_sha256': source_sha(MODEL / 'tokenizer.json'),
                    'qwen35_tokenizer_sha256': source_sha(MODEL35 / 'tokenizer.json'),
                    'splits': splits}
        temp = metadata_path(dest).with_suffix('.tmp')
        temp.write_text(json.dumps(metadata, indent=2) + '\n')
        temp.replace(metadata_path(dest))


def mute_incompatible_plugins():
    find = importlib.util.find_spec
    skip = {'torchvision', 'torchaudio', 'librosa', 'flash_attn', 'flash_attn_2_cuda',
            'apex', 'accelerate', 'causal_conv1d', 'fla'}
    importlib.util.find_spec = lambda name, *args, **kwargs: (
        None if name.split('.')[0] in skip else find(name, *args, **kwargs))


def qwen3_encoder():
    import torch
    from safetensors.torch import load_file
    from transformers import Qwen3Config, Qwen3Model

    weights = torch.load(SAE, map_location='cpu', weights_only=True)['state_dict']
    w = weights['encoder.weight'].to('cuda', torch.float32)
    b = weights['encoder.bias'].to('cuda', torch.float32)
    config = Qwen3Config.from_pretrained(MODEL)
    config._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = Qwen3Model(config)
    tensors = {k.removeprefix('model.'): v for k, v in load_file(MODEL / 'model.safetensors').items()
               if k.startswith('model.')}
    model.load_state_dict(tensors, strict=True, assign=True)
    model.rotary_emb = type(model.rotary_emb)(config=config, device='cuda')
    model.to('cuda').eval()
    captured = []
    model.layers[27].mlp.register_forward_pre_hook(lambda _, args: captured.append(args[0]))

    def encode(ids):
        model(input_ids=ids, use_cache=False)
        h, = captured
        captured.clear()
        return torch.nn.functional.linear(h.float(), w, b).relu().topk(32, sorted=True)

    return encode


def qwen35_encoder():
    import torch
    from safetensors import safe_open
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel

    config = Qwen3_5TextConfig(**json.loads((MODEL35 / 'config.json').read_text())['text_config'])
    config._attn_implementation = 'eager'
    config.use_cache = False
    with torch.device('meta'):
        model = Qwen3_5TextModel(config)
    model.eval()
    rot = type(model.rotary_emb)(config=config, device='cuda')
    prefix = 'model.language_model.'
    weight_map = json.loads((MODEL35 / 'model.safetensors.index.json').read_text())['weight_map']
    for layer_id, layer in enumerate(model.layers):
        names = {key: prefix + f'layers.{layer_id}.' + key for key in layer.state_dict()}
        names_by_file = {}
        for key, full in names.items():
            names_by_file.setdefault(weight_map[full], {})[key] = full
        tensors = {}
        for filename, names in names_by_file.items():
            with safe_open(MODEL35 / filename, framework='pt') as source:
                tensors.update({key: source.get_tensor(full).cuda() for key, full in names.items()})
        layer.load_state_dict(tensors, strict=True, assign=True)
    embed_key = prefix + 'embed_tokens.weight'
    with safe_open(MODEL35 / weight_map[embed_key], framework='pt') as source:
        emb = source.get_tensor(embed_key).cuda()
    sae = torch.load(SAE35, map_location='cpu', weights_only=True)
    w = sae['W_enc'].to('cuda', torch.float32)
    b = sae['b_enc'].to('cuda', torch.float32)
    pos = torch.arange(LENGTH, device='cuda')
    mask = torch.triu(torch.full((LENGTH, LENGTH), -float('inf'), device='cuda', dtype=emb.dtype), 1)[None, None]

    def encode(ids):
        h = torch.nn.functional.embedding(ids, emb)
        pid = pos[None, None].expand(3, len(ids), -1)
        r = rot(h, pid)
        for layer in model.layers:
            h = layer(h, position_embeddings=r, position_ids=pid[0],
                      attention_mask=mask if layer.layer_type == 'full_attention' else None)
        return torch.nn.functional.linear(h.float(), w, b).relu().topk(50, sorted=True)

    return encode


def compare_replay(encode, model, batch):
    import torch

    reference = np.load(OUT / f'{model}_build.npz')
    tokens = np.load(OUT / 'scale_1536' / 'input_build.npz')['ids3' if model == 'qwen3' else 'ids35']
    n = min(batch, 16)
    v, j = encode(torch.as_tensor(tokens[:n], device='cuda', dtype=torch.long))
    target_sets = [set(a) for a in reference['j'][:n].reshape(-1, j.shape[-1])]
    candidate_sets = [set(a) for a in j.cpu().numpy().reshape(-1, j.shape[-1])]
    overlap = np.mean([len(a & b)/j.shape[-1] for a, b in zip(target_sets, candidate_sets)])
    values = reference['v'][:n]
    relative = np.linalg.norm(v.float().cpu().numpy() - values)/max(1e-20, np.linalg.norm(values))
    assert overlap >= .975 and relative < .03, (model, overlap, relative)
    stats = {'documents': n, 'mean_topk_set_fraction': float(overlap),
             'sorted_coefficients_relative_l2': float(relative), 'torch': torch.__version__}
    (OUT / f'{model}_scaled_runtime_replay.json').write_text(json.dumps(stats, indent=2) + '\n')
    print('Runtime replay:', model, stats, flush=True)


def replay_frozen_pilot(encode, batch):
    import torch

    dest = OUT / 'qwen35_uniform_pilot_replay'
    dest.mkdir(exist_ok=True)
    summary = {}
    for split in SPLITS:
        with np.load(OUT / 'scale_1536' / f'input_{split}.npz') as inputs:
            docs = inputs['docs'][:PILOT[split]]
            native = inputs['ids35'][:PILOT[split]]
        with np.load(OUT / f'qwen35_{split}.npz') as frozen:
            assert np.array_equal(docs, frozen['docs'])
            old_j, old_v = frozen['j'], frozen['v']
        indices, coeffs = [], []
        for start in range(0, len(docs), batch):
            ids = torch.as_tensor(native[start:start+batch], device='cuda', dtype=torch.long)
            v, j = encode(ids)
            assert torch.isfinite(v).all()
            indices.append(j.cpu().numpy().astype(np.uint16))
            coeffs.append(v.cpu().numpy().astype(np.float32))
        j, v = np.concatenate(indices), np.concatenate(coeffs)
        overlap = 0
        for i in range(0, len(docs), batch):
            overlap += int((j[i:i+batch, :, :, None] == old_j[i:i+batch, :, None, :]).any(axis=-1).sum())
        summary[split] = {'documents': len(docs), 'positions': len(docs)*LENGTH,
                          'mean_topk_overlap': overlap / j.size,
                          'sorted_coefficients_relative_l2': float(np.linalg.norm(v-old_v)/np.linalg.norm(old_v))}
        write_npz(dest / f'qwen35_{split}.npz', docs=docs, j=j, v=v)
    decoder = dest / 'qwen35_decoder.npy'
    if not decoder.exists():
        decoder.symlink_to(OUT / decoder.name)
    (dest / 'replay_comparison.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('All-pilot replay:', summary, flush=True)


def extract_model(model, scales, batch, replay=False):
    import torch

    torch.set_num_threads(2)
    mute_incompatible_plugins()
    encode = qwen3_encoder() if model == 'qwen3' else qwen35_encoder()
    with torch.inference_mode():
        compare_replay(encode, model, batch)
        if replay:
            replay_frozen_pilot(encode, batch)
            return
        prev = OUT
        for scale in scales:
            dest = OUT / scale
            if not metadata_path(dest).is_file():
                raise FileNotFoundError(metadata_path(dest))
            for name in (MEDIUM if scale == 'scale_1536' else LARGE):
                source = np.load(dest / f'input_{name}.npz')
                docs = source['docs']
                path = dest / f'{model}_{name}.npz'
                if path.is_file():
                    assert np.array_equal(np.load(path)['docs'], docs)
                    continue
                old_path = prev / path.name
                cached = np.load(old_path) if old_path.is_file() else None
                old_count = len(cached['docs']) if cached is not None else 0
                if cached is not None:
                    assert np.array_equal(cached['docs'], docs[:old_count])
                indices = [cached['j']] if cached is not None else []
                coeffs = [cached['v']] if cached is not None else []
                key = 'ids3' if model == 'qwen3' else 'ids35'
                for start in range(old_count, len(docs), batch):
                    ids = torch.as_tensor(source[key][start:start+batch], device='cuda', dtype=torch.long)
                    v, j = encode(ids)
                    assert torch.isfinite(v).all(), (model, name, start)
                    indices.append(j.cpu().numpy().astype(np.uint16))
                    coeffs.append(v.cpu().numpy().astype(np.float32))
                write_npz(path, docs=docs, j=np.concatenate(indices), v=np.concatenate(coeffs))
                print('Completed:', scale, model, name, len(docs), flush=True)
            decoder = dest / f'{model}_decoder.npy'
            if not decoder.exists():
                decoder.symlink_to(OUT / decoder.name)
            prev = dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--model', choices=('qwen3', 'qwen35'))
    parser.add_argument('--scales', nargs='+', choices=('scale_1536', 'scale_8192'),
                        default=('scale_1536', 'scale_8192'))
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--replay-frozen-pilot', action='store_true')
    args = parser.parse_args()
    if args.replay_frozen_pilot and args.model != 'qwen35':
        parser.error('--replay-frozen-pilot requires --model qwen35')
    if args.prepare:
        prepare()
    if args.model:
        with (OUT / 'gpu.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            extract_model(args.model, args.scales, args.batch, args.replay_frozen_pilot)


if __name__ == '__main__':
    main()
