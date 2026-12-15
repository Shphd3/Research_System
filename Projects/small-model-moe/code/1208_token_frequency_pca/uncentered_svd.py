"""Measure the exact SVD spectrum of frozen token activations without centering."""

import argparse
import fcntl
import json
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import eigh, eigvalsh

from measure import (FIT, LAYERS, LOCK, MODEL, RUN, SEED, TEST, WIDTH, Spectrum,
                     csv_save, forward, inputs, native, no_separator, packed)


SITES = ('attention_in', 'attention_out', 'mlp_in')
OUTPUT = RUN / 'uncentered_svd'


def checked_spectrum(matrix, values):
    tolerance = WIDTH * np.finfo(values.dtype).eps * values[-1]
    assert values[0] >= -tolerance, (values[0], tolerance)
    np.testing.assert_allclose(values.sum(), np.trace(matrix), rtol=1e-9)
    return np.maximum(values[::-1], 0)


def solve(moment, full_centered):
    second = (moment.gram / moment.n).cpu().numpy()
    mean = (moment.total / moment.n).cpu().numpy()
    values, vectors = eigh(second, driver='evd')
    values = checked_spectrum(second, values)
    centered = second - np.outer(mean, mean)
    if full_centered:
        centered_values = checked_spectrum(centered, eigvalsh(centered, driver='evd'))
    else:
        centered_values = eigvalsh(centered, subset_by_index=(WIDTH-2, WIDTH-1), driver='evr')[::-1]

    leading = vectors[:, -1]
    mean_on_leading = float((mean @ leading)**2)
    np.testing.assert_allclose(leading @ centered @ leading + mean_on_leading, values[0], rtol=1e-9)
    assert values[0] >= centered_values[0] - 1e-9 * values[0]
    trace = values.sum()
    return values, centered_values, dict(
        raw_top1_energy=values[0]/trace, raw_top8_energy=values[:8].sum()/trace,
        raw_sigma1_over_sigma2=np.sqrt(values[0]/values[1]),
        centered_top1_energy=centered_values[0]/np.trace(centered),
        centered_sigma1_over_sigma2=np.sqrt(centered_values[0]/centered_values[1]),
        mean_share_total=(mean @ mean)/trace, mean_share_leading=mean_on_leading/values[0],
    )


@torch.inference_mode()
def run(batch, smoke):
    output = OUTPUT / 'smoke' if smoke else OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    native.hide_unavailable_extensions()
    native.MODEL35 = MODEL
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    clock = perf_counter()
    data = inputs(smoke)
    layer_types = json.loads((MODEL/'config.json').read_text())['text_config']['layer_types']
    config, layers, rope, embed = native.assemble('qwen35', len(layer_types)-1)
    assert embed.dtype == torch.bfloat16 and config.hidden_size == WIDTH
    moments = {(i, site): Spectrum() for i in range(len(layers)) for site in SITES}

    batch_sites = set()

    def collect(tensor, layer, site):
        key = (layer, site)
        assert key not in batch_sites
        moments[key].update(no_separator(tensor).double())
        batch_sites.add(key)

    hooks = []
    for i, layer in enumerate(layers):
        mixer = layer.self_attn if layer.layer_type == 'full_attention' else layer.linear_attn
        hooks.append(mixer.register_forward_pre_hook(
            lambda _module, _args, kwargs, pos=i: collect(kwargs['hidden_states'], pos, 'attention_in'),
            with_kwargs=True))
        hooks.append(mixer.register_forward_hook(
            lambda _module, _args, result, pos=i: collect(
                result[0] if isinstance(result, tuple) else result, pos, 'attention_out')))
        hooks.append(layer.mlp.register_forward_pre_hook(
            lambda _module, args, pos=i: collect(args[0], pos, 'mlp_in')))

    rng = np.random.default_rng(SEED)
    # Replay the previous held-out packing, including the advancement over discovery documents.
    rng.permutation(sum(len(data[s]) for s in FIT))
    for name in TEST:
        rows = packed(data[name][rng.permutation(len(data[name]))], config.eos_token_id)
        for start in range(0, len(rows), batch):
            block = rows[start:start+batch]
            forward(layers, rope, embed, torch.as_tensor(block, device='cuda', dtype=torch.long), {}, sites=())
            assert len(batch_sites) == len(moments)
            batch_sites.clear()
            if start % (batch*16) == 0:
                torch.cuda.synchronize()
                print(name, start+len(block), '/', len(rows), round(perf_counter()-clock, 1), flush=True)
    for hook in hooks:
        hook.remove()
    tokens = sum(data[name].size for name in TEST)
    assert all(moment.n == tokens for moment in moments.values())

    # Persist each solved layer progressively, including the same centered controls as the prior plot.
    spectra, stats = [], []
    for (layer, site), moment in moments.items():
        values, centered, summary = solve(moment, full_centered=layer in LAYERS)
        key = dict(layer=layer, layer_type=layer_types[layer], site=site)
        stats.append(dict(**key, **summary, tokens=tokens))
        for mode, sequence in [('uncentered', values), ('centered', centered)]:
            spectra.extend(dict(**key, mode=mode, rank=rank, sigma=np.sqrt(tokens*value),
                                squared_sigma_per_token=value)
                           for rank, value in enumerate(sequence, start=1))
        print('solved', layer, site, 'first direction', round(summary['raw_top1_energy'], 4),
              'time', round(perf_counter()-clock, 1), flush=True)
        if site == 'mlp_in':
            csv_save(output/'layer_summary.csv', stats)
    csv_save(output/'spectrum.csv', spectra)
    (output/'receipt.json').write_text(json.dumps(dict(
        model=str(MODEL), device=torch.cuda.get_device_name(), torch=torch.__version__,
        sources={name:len(data[name]) for name in TEST}, tokens=tokens, batch=batch, seed=SEED,
        gram_dtype='float64', seconds=perf_counter()-clock), indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--smoke', action='store_true')
    config = parser.parse_args()
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(config.batch, config.smoke)
