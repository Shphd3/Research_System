"""Pair old Qwen3.5 activations to fresh Qwen3 activations by original DCLM document."""
import fcntl
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer
import zstandard

SOURCE = Path('/data/250010109/MoE_Router/experiments')
CACHE = SOURCE / '1126_sae_feature_clusters'
DOCS = SOURCE / '1126_qwen_dclm_tree'
MODEL = Path('/data/250010109/model_cache/Qwen3-0.6B-Base-official')
SAE = SOURCE / '20260903_a15_13_e16_dclm_final_layer_sae/runs/full-20260903T150734Z/sae_full_final.pt'
SAE35 = Path('/mnt/bucket/109_cache_dir/model_cache/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50/layer23.sae.pt')
OUT = SOURCE / '1203_qwen_representation_hypothesis'


def sha(a):
    return hashlib.sha256(a).hexdigest()


def sample():
    with (DOCS / 'docs.jsonl').open() as f:
        rows = [json.loads(line) for line in f]
    old = np.load(DOCS / 'tokens.npy', mmap_mode='r')
    tokenizer = Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
    tokenizer.enable_truncation(max_length=64)
    selected = {}
    need = [{}, {}, {}]
    for name in ('build', 'replicate', 'fresh'):
        cache = np.load(CACHE / f'qwen_{name}.npz')
        docs = cache['doc']
        selected[name] = (docs, cache['j'], cache['v'])
        for doc in docs:
            source, line, length, _ = rows[doc]
            if length >= 64:
                need[source][line] = doc
    native = {}
    sources = json.loads((DOCS / 'sources.json').read_text())
    for source, requested in zip(sources, need):
        print('Reading original text', source, len(requested), flush=True)
        max_requested = max(requested)
        with open(source, 'rb') as f, zstandard.ZstdDecompressor().stream_reader(f) as z:
            raw = {}
            for i, line in enumerate(io.BufferedReader(z)):
                if i in requested:
                    raw[requested[i]] = json.loads(line)['text']
                if i == max_requested:
                    break
        ids = tokenizer.encode_batch(list(raw.values()), add_special_tokens=False)
        native.update({doc: e.ids for doc, e in zip(raw, ids) if len(e.ids) == 64})
    seen = [set(), set()]
    generator = np.random.default_rng(1203)
    for name, (docs, j, v) in selected.items():
        picks = []
        want = 640 if name == 'fresh' else 768
        for i in generator.permutation(len(docs)):
            doc = docs[i]
            if doc not in native:
                continue
            ids3 = np.asarray(native[doc], dtype=np.int32)
            fingerprints = sha(ids3.tobytes()), sha(old[doc, :64].tobytes())
            if any(f in bucket for f, bucket in zip(fingerprints, seen)):
                continue
            for f, bucket in zip(fingerprints, seen):
                bucket.add(f)
            picks.append(i)
            if len(picks) == want:
                break
        assert len(picks) == want
        ids3 = np.stack([native[doc] for doc in docs[picks]])
        np.savez(OUT / f'input_{name}.npz', docs=docs[picks], ids3=ids3)
        np.savez(OUT / f'qwen35_{name}.npz', docs=docs[picks], j=j[picks], v=v[picks])
        print(name, len(picks), flush=True)


@torch.inference_mode()
def extract():
    # The container includes unrelated CUDA plugins with a different Torch ABI.
    find = importlib.util.find_spec
    skip = {'torchvision', 'torchaudio', 'librosa', 'flash_attn', 'apex', 'accelerate'}
    importlib.util.find_spec = lambda name, *a, **k: (
        None if name.split('.')[0] in skip else find(name, *a, **k))
    from safetensors.torch import load_file
    from transformers import Qwen3Config, Qwen3Model

    torch.set_num_threads(2)
    checkpoint = torch.load(SAE, map_location='cpu', weights_only=True)
    s = checkpoint['state_dict']
    w = s['encoder.weight'].to('cuda', torch.float32)
    b = s['encoder.bias'].to('cuda', torch.float32)
    np.save(OUT / 'qwen3_decoder.npy', s['decoder.weight'].T.float().numpy())
    del checkpoint, s
    s35 = torch.load(SAE35, map_location='cpu', weights_only=True)
    dec35 = next(s35[key] for key in ('W_dec', 'decoder.weight') if key in s35)
    np.save(OUT / 'qwen35_decoder.npy', (dec35 if len(dec35) == 32768 else dec35.T).float().numpy())
    del s35, dec35

    config = Qwen3Config.from_pretrained(MODEL)
    config._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = Qwen3Model(config)
    weights = {k.removeprefix('model.'): v for k, v in load_file(MODEL / 'model.safetensors').items()
               if k.startswith('model.')}
    model.load_state_dict(weights, strict=True, assign=True)
    del weights
    # Build the small derived rotary buffers on the actual device.
    rot = type(model.rotary_emb)
    model.rotary_emb = rot(config=config, device='cuda')
    model.to('cuda').eval()
    captured = []
    hook = model.layers[27].mlp.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    for name in ('build', 'replicate', 'fresh'):
        data = np.load(OUT / f'input_{name}.npz')
        chunks = []
        for ids in torch.as_tensor(data['ids3'], device='cuda').split(16):
            model(input_ids=ids, use_cache=False)
            h, = captured
            captured.clear()
            v, j = torch.nn.functional.linear(h.float(), w, b).relu().topk(32, sorted=True)
            assert torch.isfinite(v).all()
            chunks.append((j.cpu().numpy().astype(np.uint16), v.cpu().numpy()))
        np.savez(OUT / f'qwen3_{name}.npz', docs=data['docs'],
                 j=np.concatenate([j for j, _ in chunks]), v=np.concatenate([v for _, v in chunks]))
        print('Qwen3 SAE', name, len(data['docs']), flush=True)
    hook.remove()


if __name__ == '__main__':
    if '--sample' in sys.argv:
        sample()
    if '--extract' in sys.argv:
        with (OUT / 'gpu.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            extract()
