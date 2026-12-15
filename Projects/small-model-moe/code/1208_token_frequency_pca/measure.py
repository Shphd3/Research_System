"""Frozen Qwen3.5 activation spectra, using disjoint packed document prefixes."""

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
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / '1204_attention_cluster_hypothesis'))
import attention_inputs as native
from panel import OUT as PANEL, SPLITS, key

RECORD = ROOT / 'research/small-model-moe/main/explore/1208_token_frequency_pca'
RUN = PANEL.parent / '1208_qwen35_token_frequency_pca'
MODEL = Path('/mnt/bucket/109_cache_dir/model_cache/Qwen/Qwen3.5-2B-Base')
LOCK = Path('/tmp/rs_1204_qwen35_l14_qwenscope_gpu.lock')
FIT = ('sae_fit', 'sae_dev', 'build')
TEST = ('fresh', 'replicate')
LAYERS = (3, 11, 23)
SITES = ('attention_out', 'mlp_in')
FREQUENCY = ('Unseen', '1–4', '5–19', '20–99', '100–999', '≥1,000')
ACTIVATION = ('<0.25', '0.25–0.5', '0.5–1', '1–2', '2–4', '≥4')
EDGES = (0.25, 0.5, 1, 2, 4)
DOC_TOKENS, PACK, WIDTH, K = 64, 4, 2048, 5
SEED = 120812


def csv_save(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def inputs(smoke):
    with (PANEL / 'documents.csv').open(newline='') as stream:
        manifest = list(csv.DictReader(stream))
    assert len({r['text_sha256'] for r in manifest}) == sum(SPLITS.values())
    assert len({r['qwen35_sha256'] for r in manifest}) == len(manifest)
    all_ids, tokens = [], {}
    for split in (*FIT, *TEST):
        with np.load(PANEL / f'input_{split}.npz') as file:
            ids, array = file['docs'], file['qwen35']
        roster = sorted((r for r in manifest if r['split'] == split), key=lambda r: int(r['position']))
        assert array.shape == (SPLITS[split], DOC_TOKENS+1)
        assert np.array_equal(ids, [int(r['doc']) for r in roster])
        assert all(key(row) == r['qwen35_sha256'] for row,r in zip(array, roster))
        all_ids.extend(ids.tolist())
        tokens[split] = array[:128 if smoke else len(ids), :DOC_TOKENS]
    assert len(set(all_ids)) == len(all_ids)
    return tokens


def packed(tokens, eos):
    assert len(tokens) % PACK == 0
    rows = np.c_[tokens, np.full(len(tokens), eos, dtype=tokens.dtype)]
    return rows.reshape(-1, PACK*(DOC_TOKENS+1))


class Spectrum:
    def __init__(self):
        self.total = torch.zeros(WIDTH, dtype=torch.float64, device='cuda')
        self.gram = torch.zeros((WIDTH, WIDTH), dtype=torch.float64, device='cuda')
        self.n = 0

    def update(self, x):
        self.total += x.sum(dim=0, dtype=torch.float64)
        self.gram += x.T @ x
        self.n += len(x)

    def solve(self, components=K):
        mu = (self.total / self.n).cpu().numpy()
        cov = (self.gram / self.n).cpu().numpy() - np.outer(mu, mu)
        trace = np.trace(cov)
        values, basis = eigh(cov, subset_by_index=(WIDTH-components, WIDTH-1), driver='evr')
        values, basis = values[::-1], basis[:, ::-1]
        assert np.all(values > 0)
        np.testing.assert_allclose(basis.T @ basis, np.eye(components), atol=1e-9)
        np.testing.assert_allclose(cov @ basis, basis*values, atol=1e-7, rtol=1e-7)
        # Anchor sign at the largest absolute coordinate for the signed readout.
        basis = basis * np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(components)])
        return mu, basis, values, trace, self.n


class Distribution:
    def __init__(self):
        self.bins = np.zeros((len(FREQUENCY), K, len(ACTIVATION)), np.int64)
        self.n = np.zeros(len(FREQUENCY), np.int64)
        self.signed = np.zeros((len(FREQUENCY), K, 3), np.float64)

    def update(self, scores, labels):
        bucket = np.searchsorted(EDGES, np.abs(scores), side='right')
        indexes = (labels[:, None]*K + np.arange(K))*len(ACTIVATION) + bucket
        self.bins += np.bincount(indexes.ravel(), minlength=self.bins.size).reshape(self.bins.shape)
        self.n += np.bincount(labels, minlength=len(self.n))
        for comp in range(K):
            for stat, weights in enumerate((scores[:,comp], scores[:,comp]**2, scores[:,comp]>0)):
                self.signed[:,comp,stat] += np.bincount(labels, weights=weights, minlength=len(self.n))


def forward(layers, rope, embed, ids, cache, sites=SITES):
    hidden = embed[ids]
    position = torch.arange(ids.shape[1], device=ids.device).expand(len(ids), -1)
    rotary = rope(hidden, position[None].expand(3, -1, -1))
    causal = torch.full((ids.shape[1], ids.shape[1]), float('-inf'), dtype=embed.dtype, device=ids.device).triu(1)
    for i, layer in enumerate(layers):
        hidden = layer(hidden, position_embeddings=rotary, position_ids=position,
                       attention_mask=causal[None, None] if layer.layer_type == 'full_attention' else None)
        if i in LAYERS:
            assert all((i, site) in cache for site in sites)


def no_separator(x):
    return x.reshape(-1, DOC_TOKENS+1, WIDTH)[:, :DOC_TOKENS].reshape(-1, WIDTH).float()


@torch.inference_mode()
def main(batch, smoke, resume_basis, signed=False, attention_input=False):
    native.hide_unavailable_extensions()
    from transformers import __version__ as transformers_version

    output = RUN / 'signed_pc8' if signed else RUN
    selected_sites = SITES
    if attention_input:
        assert signed
        output = RUN / 'attention_input_signed_pc8'
        selected_sites = ('attention_in',)
    if smoke:
        output = output / 'smoke'
    components = 8 if signed else K
    output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    tic = perf_counter()
    tokens = inputs(smoke)
    seed = np.random.default_rng(SEED)
    discovery = np.concatenate([tokens[s] for s in FIT])
    discovery = discovery[seed.permutation(len(discovery))]
    counts = np.bincount(discovery.ravel())
    native.MODEL35 = MODEL
    config, layers, rope, embed = native.assemble('qwen35', max(LAYERS))
    assert embed.dtype == torch.bfloat16 and config.hidden_size == WIDTH
    print('Model loaded', torch.cuda.get_device_name(), 'fit/test documents',
          len(discovery), sum(len(tokens[s]) for s in TEST), flush=True)
    cache, observers = {}, []
    sites = [(layer,site) for layer in LAYERS for site in selected_sites]
    for i in LAYERS:
        if attention_input:
            observers.append(layers[i].self_attn.register_forward_pre_hook(
                lambda _module, _args, kwargs, pos=i: cache.__setitem__((pos,'attention_in'),kwargs['hidden_states']),
                with_kwargs=True))
        else:
            observers.append(layers[i].self_attn.register_forward_hook(
                lambda _module, _args, result, pos=i: cache.__setitem__((pos,'attention_out'), result[0])))
            observers.append(layers[i].mlp.register_forward_pre_hook(
                lambda _module, args, pos=i: cache.__setitem__((pos,'mlp_in'), args[0])))
    if resume_basis:
        with np.load(output/'pca_bases.npz') as stored:
            np.testing.assert_array_equal(stored['fit_counts'], counts)
            solutions = {site: tuple(stored[f'{key}_{site[0]}_{site[1]}'] for key in ('mu','basis','values','trace','n'))
                         for site in sites}
    else:
        spectra = {site:Spectrum() for site in sites}
        fit_rows = packed(discovery, config.eos_token_id)
        for step, block in enumerate(np.array_split(fit_rows, np.arange(batch,len(fit_rows),batch))):
            forward(layers, rope, embed, torch.as_tensor(block,device='cuda',dtype=torch.long), cache, selected_sites)
            for site, x in cache.items():
                spectra[site].update(no_separator(x))
            cache.clear()
            if step % 16 == 0:
                torch.cuda.synchronize()
                print('fit', min((step+1)*batch,len(fit_rows)), '/', len(fit_rows),
                      'elapsed', round(perf_counter()-tic,1), flush=True)
        solutions = {site:spectra[site].solve(components) for site in sites}
        saved = {f'{key}_{site[0]}_{site[1]}': value for site, sol in solutions.items()
                 for key, value in zip(('mu','basis','values','trace','n'), sol)}
        np.savez(output/'pca_bases.npz', fit_counts=counts, **saved)
        print('all PCA bases saved', flush=True)
    assert all(int(sol[-1]) == discovery.size for sol in solutions.values())
    assert all(len(sol[2]) == components for sol in solutions.values())
    expanded = [dict(layer=i, site=site, pc=j+1, eigenvalue=sol[2][j],
                     singular_value=np.sqrt(sol[2][j]*sol[4]), explained_variance=sol[2][j]/sol[3],
                     fit_tokens=sol[4]) for (i,site),sol in solutions.items() for j in range(components)]
    csv_save(output/'pca_spectrum.csv', expanded)
    operators = {site:(torch.tensor(sol[0], device='cuda', dtype=torch.float32),
                       torch.tensor(sol[1] if signed else sol[1] / np.sqrt(sol[2]),
                                    device='cuda', dtype=torch.float32))
                 for site,sol in solutions.items()}
    counts = np.pad(counts, (0, embed.shape[0]-len(counts)))
    distributions = {}
    evaluated_ids = {}
    if signed:
        from signed_distributions import collect_signed

        n_evaluated = sum(tokens[split].size for split in TEST)
        heldout_labels = np.empty(n_evaluated, dtype=np.int8)
        signed_scores = {site:np.empty((n_evaluated,components),dtype=np.float32) for site in sites}
        cursor = 0
    for split in TEST:
        table = tokens[split][seed.permutation(len(tokens[split]))]
        rows = packed(table, config.eos_token_id)
        for stage in (() if signed else ('all', 'trimmed')):
            for site in sites:
                distributions[split,stage,site] = Distribution()
        for step, block in enumerate(np.array_split(rows, np.arange(batch,len(rows),batch))):
            text = block.reshape(-1, DOC_TOKENS+1)[:, :DOC_TOKENS].ravel()
            labels = np.searchsorted([1,5,20,100,1000], counts[text], side='right')
            if signed:
                window = slice(cursor,cursor+len(text))
                heldout_labels[window] = labels
            else:
                core = np.tile((np.arange(DOC_TOKENS)>=4) & (np.arange(DOC_TOKENS)<DOC_TOKENS-4), len(text)//DOC_TOKENS)
            forward(layers, rope, embed, torch.as_tensor(block,device='cuda',dtype=torch.long), cache, selected_sites)
            for site, x in cache.items():
                mu, op = operators[site]
                x = (no_separator(x) - mu) @ op
                scores = x.cpu().numpy()
                assert np.isfinite(scores).all()
                if signed:
                    signed_scores[site][window] = scores
                else:
                    distributions[split,'all',site].update(scores, labels)
                    distributions[split,'trimmed',site].update(scores[core], labels[core])
            cache.clear()
            if signed:
                cursor += len(text)
            if step % 16 == 0:
                print(split,min((step+1)*batch,len(rows)),'/',len(rows),'elapsed',round(perf_counter()-tic,1),flush=True)
        evaluated_ids[split] = [(int(np.count_nonzero(np.searchsorted([1,5,20,100,1000],counts[np.unique(table)],side='right')==band)))
                                for band in range(len(FREQUENCY))]
    if signed:
        assert cursor == len(heldout_labels)
        histogram, quantiles = collect_signed(signed_scores, heldout_labels, solutions, FREQUENCY)
        csv_save(output/'signed_histogram.csv',histogram)
        csv_save(output/'signed_quantiles.csv',quantiles)
    for scope in (() if signed else ('all', 'trimmed')):
        for site in sites:
            combined = Distribution()
            for split in TEST:
                src = distributions[split,scope,site]
                combined.bins += src.bins
                combined.n += src.n
                combined.signed += src.signed
            distributions['pooled',scope,site] = combined
    histogram = []
    for (split,scope,(i,site)),dist in (() if signed else distributions.items()):
        assert np.all(dist.bins.sum(axis=-1)==dist.n[:,None])
        for b,frequency in enumerate(FREQUENCY):
            n = int(dist.n[b])
            for j in range(K):
                for value,name in enumerate(ACTIVATION):
                    count = int(dist.bins[b,j,value])
                    histogram.append(dict(layer=i,site=site,split=split,scope=scope,pc=j+1,frequency_bin=frequency,
                                          activation_bin=name,activation_order_high_to_low=len(ACTIVATION)-value,
                                          tokens=n,count=count,fraction=count/n if n else None,
                                          mean_signed_z=dist.signed[b,j,0]/n if n else None,
                                          mean_z_squared=dist.signed[b,j,1]/n if n else None,
                                          positive_fraction=dist.signed[b,j,2]/n if n else None))
    if not signed:
        csv_save(output/'activation_frequency.csv',histogram)
    for handle in observers:
        handle.remove()
    manifest = dict(model=str(MODEL), device=torch.cuda.get_device_name(), torch=torch.__version__,
                    transformers=transformers_version, layers=LAYERS, sites=selected_sites, pack_documents=PACK,
                    batch=batch, seed=SEED, documents={s:len(lo) for s,lo in tokens.items()},
                    components=components, signed_projections=signed,
                    fit_tokens=discovery.size, test_tokens=sum(tokens[s].size for s in TEST),
                    per_split_types_by_frequency=evaluated_ids, seconds=perf_counter()-tic,
                    manifest_sha256=hashlib.sha256((PANEL/'documents.csv').read_bytes()).hexdigest(),
                    spectrum='FP32 Gram products (TF32 off), accumulated and diagonalized in FP64')
    (output/'receipt.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('complete',json.dumps(manifest),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=int,default=24)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume-basis',action='store_true')
    parser.add_argument('--signed',action='store_true',help='Retain eight directions and measure raw signed projections')
    parser.add_argument('--attention-input',action='store_true',help='Measure the eight directions at the Attention input only')
    opts = parser.parse_args()
    assert opts.batch > 0
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX if opts.attention_input else (fcntl.LOCK_EX|fcntl.LOCK_NB))
        main(opts.batch,opts.smoke,opts.resume_basis,opts.signed or opts.attention_input,opts.attention_input)
