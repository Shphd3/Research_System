"""Fit reconstruction dictionaries on E74 calibration activations only."""
import time

import numpy as np
import torch

import sae_fit
import topk_sae


PARAMETERS = dict(width=1024, k=16, batch=512, epochs=4, lr=.001)
RANDOM_OFFSET = 71219


def source_modules():
    import sys

    return sys.modules[__name__], sae_fit, topk_sae


@torch.no_grad()
def encode(dictionary, states):
    indices, values = zip(*(dictionary.encode(batch) for batch in states.split(4096)), strict=True)
    return torch.cat(indices).cpu().numpy().astype(np.uint16), torch.cat(values).cpu().numpy()


def fit_dictionaries(u, out, calibration, panels, seeds, device, provenance):
    states = torch.as_tensor(calibration['z'], device=device)
    assert states.shape == (65536, 256) and states.dtype == torch.float32
    variance = (states - states.mean(dim=0)).square().mean().item()
    source = dict(provenance, activation_sha256=sae_fit.fingerprint(states),
                  objective='Reconstruct frozen norm1 activations from calibration positions only')
    encoded = {'calibration': calibration, **panels}
    reports = {}
    for seed in seeds:
        start = time.monotonic()
        directory = out / f'sae_{seed}'
        dictionary = sae_fit.fit(states, directory, seed, provenance=source, **PARAMETERS)
        random_seed = seed + RANDOM_OFFSET
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(random_seed)
            control = topk_sae.TopKSAE(dictionary.dim, dictionary.width, dictionary.k, dictionary.b_dec)
        control = control.to(device).eval().requires_grad_(False)
        torch.testing.assert_close(control.b_dec, dictionary.b_dec, atol=0, rtol=0)
        path = directory / 'random.pt'
        torch.save(dict(model={name: value.cpu() for name, value in control.state_dict().items()},
                        seed=random_seed, shape=dict(dim=dictionary.dim, width=dictionary.width, k=dictionary.k),
                        center_checkpoint_sha256=u.sha(directory / 'final.pt')), path)
        usage, quality = {}, {}
        for kind, net in (('sae', dictionary), ('random', control)):
            stats, counts, mass = sae_fit.check(net, states)
            quality[kind] = dict(stats, explained_variance=1 - stats['fvu'], mse=stats['fvu'] * variance)
            usage.update({f'{kind}_count': counts.cpu().numpy(), f'{kind}_mass': mass.cpu().numpy(),
                          f'{kind}_frequency': counts.cpu().numpy() / len(states)})
        np.savez_compressed(directory / 'usage.npz', **usage)
        for name, data in encoded.items():
            x = states if name == 'calibration' else torch.as_tensor(data['z'], device=device)
            sae_idx, sae_value = encode(dictionary, x)
            random_idx, random_value = encode(control, x)
            np.savez_compressed(directory / f'{name}_codes.npz', line=data['line'], pos=data['pos'], sae_idx=sae_idx,
                                sae_value=sae_value, random_idx=random_idx, random_value=random_value)
        metrics = u.read(directory / 'metrics.json')
        assert metrics['config']['provenance'] == source and metrics['config']['sha'] == source['activation_sha256']
        assert metrics['checkpoint'] == u.sha(directory / 'final.pt')
        reports[str(seed)] = dict(seed=seed, random_seed=random_seed, quality=quality, fit=metrics,
                                  random_sha256=u.sha(path), seconds=time.monotonic() - start)
        u.save(directory / 'evaluation.json', reports[str(seed)])
    return reports
