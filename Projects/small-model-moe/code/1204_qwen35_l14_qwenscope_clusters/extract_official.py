"""Measure official Qwen-Scope L14 on the frozen Qwen3.5 text panel."""
import argparse
import csv
import fcntl
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / '1204_attention_cluster_hypothesis'))
from attention_inputs import assemble, hide_unavailable_extensions, qk_after_projection
import attention_inputs as native


OLD = Path('/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis')
OUT = OLD.parent / '1204_qwen35_l14_qwenscope_clusters'
MODEL = Path('/mnt/bucket/109_cache_dir/model_cache/Qwen/Qwen3.5-2B-Base')
SAE = MODEL.parent / 'SAE-Res-Qwen3.5-2B-Base-W32K-L0_50'
LOCK = Path('/tmp/rs_1204_qwen35_l14_qwenscope_gpu.lock')
SPLITS = {'build': 16384, 'replicate': 4096, 'fresh': 16384}
LENGTH, WIDTH, LATENTS, TOP = 64, 2048, 32768, 50


def json_save(path, value):
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    fingerprint = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1 << 21), b''):
            fingerprint.update(part)
    return fingerprint.hexdigest()


def input_roster():
    with (OLD / 'documents.csv').open() as stream:
        roster = {split: [] for split in SPLITS}
        for row in csv.DictReader(stream):
            if row['split'] in roster:
                roster[row['split']].append(row)
    panel = json.loads((OLD / 'panel.json').read_text())
    assert panel['tokens'] == LENGTH and panel['ids_include_one_extra_target']
    data = {}
    for split, n in SPLITS.items():
        paths = OLD / f'input_{split}.npz'
        with np.load(paths) as inputs:
            docs, tokens = inputs['docs'], inputs['qwen35']
        rows = sorted(roster[split], key=lambda row: int(row['position']))
        assert len(rows) == len(np.unique(docs)) == panel['splits'][split] == n
        assert list(range(n)) == [int(row['position']) for row in rows]
        assert np.array_equal(docs, [int(row['doc']) for row in rows])
        assert tokens.shape == (n, LENGTH + 1)
        for row, ids in zip(rows, tokens):
            hash64 = hashlib.sha256(np.asarray(ids[:LENGTH], dtype='<i4').tobytes()).hexdigest()
            assert hash64 == row['qwen35_sha256']
        data[split] = docs, tokens
    all_docs = np.concatenate([pair[0] for pair in data.values()])
    assert len(np.unique(all_docs)) == len(all_docs)
    return data


def open_sae():
    shape = {'W_enc': (LATENTS, WIDTH), 'W_dec': (WIDTH, LATENTS),
             'b_enc': (LATENTS,), 'b_dec': (WIDTH,)}
    config = json.loads((SAE / 'config.json').read_text())
    assert (config['d_model'], config['d_sae'], config['k'], config['hook_point']) == (WIDTH, LATENTS, TOP, 'resid_post')
    path = SAE / 'layer14.sae.pt'
    weights = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    assert set(weights) == set(shape)
    for name, array in weights.items():
        assert array.dtype == torch.float32 and array.shape == shape[name]
    return weights


@torch.inference_mode()
def operator_bundle(layer, rotary_args, native_norm, mask):
    attn = layer.self_attn
    head_dim = attn.head_dim
    key_heads = attn.k_proj.weight.shape[0] // head_dim
    heads = attn.q_proj.weight.shape[0] // (2 * head_dim)
    assert attn.q_proj.bias is None and attn.k_proj.bias is None
    input_norm = layer.input_layernorm
    input_eps = float(input_norm.eps if hasattr(input_norm, 'eps') else input_norm.variance_epsilon)
    input_gamma = input_norm.weight.float() + 1
    wq = attn.q_proj.weight.float().reshape(heads, 2 * head_dim, WIDTH)[:, :head_dim].reshape(heads * head_dim, WIDTH)
    wk = attn.k_proj.weight.float()
    gq = attn.q_norm.weight.float() + 1
    gk = attn.k_norm.weight.float() + 1
    eps = float(attn.q_norm.eps if hasattr(attn.q_norm, 'eps') else attn.q_norm.variance_epsilon)
    cos, sin = [k[:1, None].float().contiguous() for k in rotary_args]
    q, k = qk_after_projection(native_norm.float(), wq, wk, gq, gk, eps, heads, key_heads, cos, sin)
    logits = (q @ k.transpose(-1, -2)) * attn.scaling
    recon = (logits + mask).softmax(-1)
    _, truth = attn(native_norm, position_embeddings=rotary_args, attention_mask=mask, output_attentions=True)
    error = (recon - truth.float()).abs()
    tv = .5 * error.sum(dim=-1)
    parity = dict(weight_mean_tv=float(tv.mean()), weight_p95_tv=float(torch.quantile(tv.flatten(), .95)),
                  weight_worst_query_tv=float(tv.max()), weight_max_error=float(error.max()),
                  finite=bool(torch.isfinite(logits).all()), documents=native_norm.shape[0],
                  actual_head_count=heads, key_head_count=key_heads, head_dim=head_dim)
    assert parity['weight_mean_tv'] < .01 and parity['finite'], parity
    payload = dict(wq=wq, wk=wk, q_gamma=gq, k_gamma=gk, cos=cos, sin=sin, eps=eps, heads=heads, keys=key_heads,
                   dim=head_dim, scale=float(attn.scaling), input_gamma=input_gamma, input_eps=input_eps,
                   arm='qwen35', layer=15, site='layers[14] resid_post captured before layers[15] input RMSNorm')
    return payload, parity


def stages(root, split, count):
    def make(tag, dtype, shape):
        path = root / f'{tag}_{split}.npy'
        tmp = path.with_suffix('.tmp.npy')
        return (np.lib.format.open_memmap(tmp, mode='w+', dtype=dtype, shape=shape), tmp, path)
    return (make('h', np.float32, (count, LENGTH, WIDTH)), make('rms', np.float32, (count, LENGTH)),
            make('activation_feature', np.uint16, (count, LENGTH, TOP)),
            make('activation_value', np.float32, (count, LENGTH, TOP)))


@torch.inference_mode()
def run(batch, max_docs, requested_splits):
    import transformers
    native.MODEL35 = MODEL
    arm_root = OUT / 'qwen35'
    arm_root.mkdir(parents=True, exist_ok=True)
    config, layers, rope, embedding = assemble('qwen35', 15)
    assert layers[15].layer_type == 'full_attention' and layers[14].layer_type == 'linear_attention'
    corpus = input_roster()
    state = open_sae()
    enc, bias = state['W_enc'].cuda(), state['b_enc'].cuda()
    decoder = state['W_dec'].T.contiguous().cuda()
    decoder_bias = state['b_dec'].cuda()
    decoder_norm = decoder.norm(dim=1)
    norm_quantile = decoder_norm.quantile(torch.tensor([0.,.01,.5,.99,1.], device='cuda')).cpu().tolist()
    assert bool(torch.isfinite(decoder_norm).all()) and bool((decoder_norm > 0).all())
    decoder_path = OUT / 'qwen35_decoder.npy'
    if decoder_path.exists():
        np.testing.assert_array_equal(np.load(decoder_path, mmap_mode='r'), decoder.cpu().numpy())
    else:
        np.save(decoder_path, decoder.cpu().numpy())
    position = torch.arange(LENGTH, device='cuda')
    blocked = torch.triu(torch.ones(LENGTH, LENGTH, device='cuda', dtype=torch.bool), diagonal=1)
    mask = torch.zeros_like(blocked, dtype=embedding.dtype).masked_fill(blocked, -torch.inf)[None, None]
    input_norm = layers[15].input_layernorm
    input_eps = float(input_norm.eps if hasattr(input_norm, 'eps') else input_norm.variance_epsilon)
    input_gamma = input_norm.weight.float() + 1
    parity_ready = False
    receipt = dict(model_path=str(MODEL), official_sae_path=str(SAE / 'layer14.sae.pt'),
                   torch=torch.__version__, transformers=transformers.__version__,
                   device=torch.cuda.get_device_name(), model_native_dtype=str(embedding.dtype),
                   sae_matrix_dtype='float32; TF32 disabled', checkpoint_sha256=digest(SAE / 'layer14.sae.pt'),
                   tokenizer_sha256=digest(MODEL / 'tokenizer.json'), model_config_sha256=digest(MODEL / 'config.json'),
                   panel_sha256=digest(OLD / 'panel.json'), manifest_sha256=digest(OLD / 'documents.csv'),
                   source_split_token_ids=str(OLD), source='Qwen3.5 model.layers[14] forward output / layers[15] pre-RMSNorm input',
                   residual_disk_dtype='float32, exact widening of native BF16',
                   layer15_type=layers[15].layer_type, d_model=WIDTH, d_sae=LATENTS, top_k=TOP,
                   decoder_column_norm_mean=float(decoder_norm.mean()), decoder_column_norm_std=float(decoder_norm.std()),
                   decoder_column_norm_quantiles=dict(zip(('min','p01','p50','p99','max'), norm_quantile)), splits={})
    receipt_path = arm_root / 'extraction.json'
    if receipt_path.exists():
        existing = json.loads(receipt_path.read_text())
        assert all(existing[key] == receipt[key] for key in receipt if key != 'splits'), 'Source identity changed'
        receipt['splits'].update(existing['splits'])
    for split in requested_splits:
        documents, tokens = corpus[split]
        if max_docs:
            documents, tokens = documents[:max_docs], tokens[:max_docs]
        tic = perf_counter()
        n = len(documents)
        (h, h_tmp, h_path), (rms, rms_tmp, rms_path), (idx, idx_tmp, _), (val, val_tmp, _) = stages(arm_root, split, n)
        sum_h = torch.zeros(WIDTH, device='cuda', dtype=torch.float64)
        square_h = sum_error = 0.
        zeros = negatives = 0
        min_act = torch.tensor(float('inf'), device='cuda')
        norm_scale_error = decomp_error = 0.
        tested_roles = 0
        for start in range(0, n, batch):
            at = slice(start, start + batch)
            current = torch.as_tensor(tokens[at, :LENGTH], device='cuda', dtype=torch.long)
            hidden = torch.nn.functional.embedding(current, embedding)
            pos_ids = position[None].expand(len(hidden), -1)
            rota = rope(hidden, pos_ids[None].expand(3, -1, -1))
            for layer in layers[:15]:
                hidden = layer(hidden, position_embeddings=rota, position_ids=pos_ids,
                               attention_mask=mask if layer.layer_type=='full_attention' else None)
            residual = hidden.float()
            inverse = torch.rsqrt(residual.square().mean(dim=-1) + input_eps)
            native_norm = input_norm(hidden)
            replay32 = residual * inverse[..., None] * input_gamma
            scale_error = float((replay32.to(hidden.dtype) - native_norm).abs().max())
            assert scale_error == 0., scale_error
            norm_scale_error = max(norm_scale_error, scale_error)
            if not parity_ready:
                payload, parity = operator_bundle(layers[15], rota, native_norm, mask)
                payload.update(decoder_bias=decoder_bias, sae_top_k=TOP,
                               input_formula='(residual.float() * inverse_rms[...,None] * input_gamma).to(bfloat16)')
                payload = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in payload.items()}
                operator_path = arm_root / 'attention_operator.pt'
                if operator_path.exists():
                    recorded = torch.load(operator_path, map_location='cpu', weights_only=True)
                    for name, value in payload.items():
                        assert torch.equal(value, recorded[name]) if isinstance(value, torch.Tensor) else value == recorded[name], name
                    json_save(arm_root / f'native_parity_{split}.json', parity)
                else:
                    torch.save(payload, operator_path)
                    json_save(arm_root / 'native_parity.json', parity)
                print('native parity', parity, flush=True)
                parity_ready = True
            vals, ids = torch.nn.functional.linear(residual, enc, bias).topk(TOP, dim=-1)
            negatives += int((vals < 0).sum())
            zeros += int((vals == 0).sum())
            min_act = torch.minimum(min_act, vals.min())
            sum_h += residual.sum((0,1), dtype=torch.float64)
            square_h += float(residual.square().sum(dtype=torch.float64))
            for h_slice, s_ids, s_vals, s_inv, s_norm in zip(residual.split(4), ids.split(4), vals.split(4),
                                                           inverse.split(4), native_norm.split(4)):
                recon = (decoder[s_ids] * s_vals[..., None]).sum(dim=-2) + decoder_bias
                remainder = h_slice - recon
                sum_error += float(remainder.square().sum(dtype=torch.float64))
                if start == 0:
                    factor = s_inv[..., None] * input_gamma
                    a = recon * factor
                    # Include the precision difference of native BF16 cast in the residual term.
                    r = remainder * factor + (s_norm.float() - h_slice * factor)
                    decomp_error = max(decomp_error, float((a + r - s_norm.float()).abs().max()))
                    tested_roles += h_slice.shape[0] * LENGTH
            h[at] = residual.cpu().numpy()
            rms[at] = inverse.cpu().numpy()
            idx[at] = ids.cpu().numpy().astype(np.uint16, copy=False)
            val[at] = vals.cpu().numpy()
            if start % (batch * 32) == 0:
                print(split, start, '/', n, 'negative coefficients so far', negatives, 'seconds', round(perf_counter() - tic,1), flush=True)
        denominator = square_h - float(sum_h.square().sum()) / (n * LENGTH)
        assert denominator > 0 and decomp_error <= 2e-5 and tested_roles > 0, (denominator,decomp_error,tested_roles)
        for a in (h,rms,idx,val):
            a.flush()
        event_path = OUT / f'qwen35_{split}.npz'
        event_tmp = event_path.with_suffix('.tmp.npz')
        np.savez(event_tmp, docs=documents, j=idx, v=val)
        del a, h, rms, idx, val
        h_tmp.replace(h_path)
        rms_tmp.replace(rms_path)
        idx_tmp.unlink()
        val_tmp.unlink()
        event_tmp.replace(event_path)
        results = dict(documents=n, positions=n*LENGTH, sae_centered_variance_explained=1.-sum_error/denominator,
                       sse_reconstruction=sum_error, sst_centered=denominator, min_coefficient=float(min_act),
                       negative_topk_values=negatives, zero_topk_values=zeros, tested_input_decomposition_positions=tested_roles,
                       native_input_rms_replay_max_abs_error=norm_scale_error,
                       rms_decomposition_max_abs_error=decomp_error, elapsed_seconds=perf_counter()-tic)
        receipt['splits'][split] = results
        json_save(receipt_path, receipt)
        print(split, 'done', results, flush=True)


if __name__ == '__main__':
    argparse_parser = argparse.ArgumentParser(description=__doc__)
    argparse_parser.add_argument('--batch', type=int, default=64)
    argparse_parser.add_argument('--max-docs', type=int, help='Use only in a separate smoke directory')
    argparse_parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    argparse_parser.add_argument('--output', type=Path, default=OUT)
    args = argparse_parser.parse_args()
    if args.max_docs and args.output == OUT:
        argparse_parser.error('--max-docs needs a separate --output to protect the registered data')
    OUT = args.output
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    hide_unavailable_extensions()
    with LOCK.open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        run(args.batch, args.max_docs, args.splits)
