"""Measure all covariance eigenvalues on the original discovery and held-out panels."""

import argparse
import fcntl
import json
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import eigvalsh

from measure import (DOC_TOKENS, FIT, LAYERS, LOCK, MODEL, RUN, SEED, SITES, TEST, WIDTH,
                     Spectrum, csv_save, forward, inputs, native, no_separator, packed)


def save_spectrum(output, split, spectra):
    rows = []
    for (layer, site), fit in spectra.items():
        mean = fit.total / fit.n
        covariance = (fit.gram / fit.n - torch.outer(mean, mean)).cpu().numpy()
        values = eigvalsh(covariance, check_finite=True, driver='evd')[::-1]
        tolerance = WIDTH * np.finfo(values.dtype).eps * values[0]
        assert len(values) == WIDTH and values[-1] >= -tolerance, (split, layer, site, values[-1], tolerance)
        np.testing.assert_allclose(np.trace(covariance), values.sum(), rtol=1e-9)
        print(split, layer, site, 'numerical rank', int((values > tolerance).sum()),
              'smallest eigenvalue', values[-1], 'tolerance', tolerance, flush=True)
        for rank, value in enumerate(values, 1):
            rows.append(dict(split=split, layer=layer, site=site, rank=rank, eigenvalue=value,
                             positive_resolved=value > tolerance, resolution_tolerance=tolerance,
                             explained_variance=max(value, 0)/values.sum(), tokens=fit.n))
    csv_save(output / f'{split}_spectrum.csv', rows)


@torch.inference_mode()
def run(batch):
    output = RUN / 'full_spectrum_fit'
    output.mkdir(parents=True, exist_ok=True)
    native.hide_unavailable_extensions()
    native.MODEL35 = MODEL
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    data = inputs(False)
    start = perf_counter()
    config, layers, rope, embed = native.assemble('qwen35',max(LAYERS))
    assert embed.dtype == torch.bfloat16 and config.hidden_size == WIDTH
    cache, observers = {}, []
    sites = [(layer,site) for layer in LAYERS for site in SITES]
    for i in LAYERS:
        observers.append(layers[i].self_attn.register_forward_hook(
            lambda _module, _args, result, pos=i: cache.__setitem__((pos,'attention_out'), result[0])))
        observers.append(layers[i].mlp.register_forward_pre_hook(
            lambda _module, args, pos=i: cache.__setitem__((pos,'mlp_in'), args[0])))
    rng = np.random.default_rng(SEED)
    for label, splits in [('fit', FIT), ('heldout', TEST)]:
        spectra = {site:Spectrum() for site in sites}
        for names in (splits,) if label == 'fit' else [(s,) for s in splits]:
            data_part = np.concatenate([data[s] for s in names])
            rows = packed(data_part[rng.permutation(len(data_part))],config.eos_token_id)
            for i in range(0,len(rows),batch):
                block = rows[i:i+batch]
                forward(layers,rope,embed,torch.as_tensor(block,device='cuda',dtype=torch.long),cache)
                for site,x in cache.items():
                    spectra[site].update(no_separator(x).double())
                cache.clear()
                if i%(batch*64)==0:
                    torch.cuda.synchronize()
                    print(label, names, i+len(block), len(rows), round(perf_counter()-start,1), flush=True)
        assert all(s.n == sum(len(data[x]) for x in splits)*DOC_TOKENS for s in spectra.values())
        save_spectrum(output,label,spectra)
    for handle in observers:
        handle.remove()
    (output/'receipt.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(), model=str(MODEL),
        fit_documents=sum(len(data[x]) for x in FIT), heldout_documents=sum(len(data[x]) for x in TEST), 
        fit_tokens=sum(data[x].size for x in FIT), heldout_tokens=sum(data[x].size for x in TEST),
        seconds=perf_counter()-start,batch=batch,seed=SEED,gram_dtype='float64'),indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=int,default=24)
    config = parser.parse_args()
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(config.batch)
